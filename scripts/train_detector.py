"""Leave-one-task-out failure detector on a build_dataset.py table.

Port of intervention_probe (branch `experimentation`):
  model + training   Model/run_failure_horizon.py --sigma: MLP (Linear-BN-GELU-Dropout 0.5) -> 1 logit,
                     BCE with pos_weight on a Gaussian label exp(-(t-f)^2 / 2 sigma^2) around the failure
                     time f, failed episodes trained up to f + 3 sigma, successes negative; AdamW lr 3e-4,
                     wd 1e-3, cosine schedule, batch 256; best epoch by validation frame F1.
  evaluation         Model/run_hidden_causal_feature_power_additive.py: scores only count while the gripper
                     has moved within the last 3 s (gate); alarm = first gated row with
                     score >= c + a * (1 + t - gate_start)^(-b), with (a, b, c) searched for validation
                     accuracy (broad grid + 2 local refinements) and frozen for the held-out task.
                     Correct = alarm within +-k of f (in 15 Hz steps), or no alarm and no failure.

Changes for RoboLab:
  - No gate by default: every row may alarm, with t measured from the episode start. Knocks happen with
    the gripper still, so the gate hid them. `--gate` restores it on one [0, 1] gripper coordinate
    (epsilon 0.125 = LIBERO's 0.005 on a 0.04 m range).
  - Near misses are masked (+-mask s): those rows are left out of the loss and cannot raise an alarm.
  - Episodes without a timed failure (`no_event`) and episodes excluded by review are left out and counted.
  - `--drop-kinds KIND ...`: also leave out (from training, validation and test) episodes whose failure is of
    these kinds, e.g. knock.
  - `--events`: train on every reviewed event (build_dataset.py's event_steps: kept failures and near misses)
    instead of the failure alone. The target (gaussian or horizon) is taken around each event, every row is
    trained on (post-failure rows too), rows within +-`--near-miss-mask` s of mask_steps are masked unless
    that close to an event, and near misses the review rejected are ordinary negatives. no_event and excluded
    episodes join training. Failure metrics are unchanged.
  - Event metrics (whenever the data has event_steps, so also for failure-only training, on the same held-out
    success / failure episodes, rows near mask_steps masked), at a constant threshold chosen on validation for event F1: event recall (an alarm starts in the
    primary window, or within +-1 s, of each event), onset precision and false alarms per minute (alarm
    onsets with no event within +-2 s), and the event frame AUROC (rows within +-1 s of an event vs rows more
    than 2 s from every event). Also the first-alarm metrics with the episode's first event in place of the
    failure (`first_event`: a success with a kept near miss is a positive), thresholds searched again for it.
  - Primary metric `--window BEFORE AFTER` (default 2 0): an alarm from f - 2 s to f is correct, i.e. a
    warning up to 2 s before the failure. Thresholds (and the regression cap) are chosen on validation for
    it; the +-k s tolerances are also reported. All targets are scored against the failure time f.
  - `--target`:
    - `gaussian`: optionally centred at f - `--shift` s.
    - `interval`: the Gaussian stretched to a plateau of 1 from f to the failure step (with `--anchor
      intervention`, the whole stretch from the intervention to the failure; otherwise the same as gaussian).
    - `horizon`: label 1 when the failure is within `--horizon` s (run_failure_horizon.py's horizon mode).
    - `regression`: predict seconds to failure, capped at T. Successes are T throughout, and rows after
      the failure are not trained on. Huber loss; the best epoch is by validation MAE. T is chosen per
      fold from `--ttf-max` on validation. Alarm = the prediction stays <= tau for N rows in a row, with
      tau (0.01 T grid) and N chosen on validation.
  - `--context K`: each input is the last K rows' features, concatenated (3 rows = 1 s of history).
  - `--calibrate N` (loto): N successful episodes of the held-out task are used for calibration and not tested.
    With --novelty, each task's novelty references become the other tasks' training successes plus N of its own
    successes (the N calibration episodes for the held-out task), as at deployment. `--cal-mode none`: nothing
    else. `--cal-mode shift`: each task's logit scores are shifted so the CAL_Q quantile of its reference success rows
    (validation successes; the N episodes for the held-out task) equals that of the training tasks' together;
    thresholds are then searched as usual. `--cal-mode conformal`: a constant threshold from the N episodes alone,
    the ceil((N+1)(1 - alpha))-th smallest of their per-episode maximum scores (split conformal on the episode
    maximum: a new success alarms with probability <= alpha), with no search.
  - `--fixed-threshold T`: alarm at the first row with score >= T; no search.
  - `--novelty PREFIX ...`: per fold, add one input per prefix: log mean distance to the `--novelty-k` nearest
    success rows of training episodes, in a `--novelty-dims` PCA of those (standardized) columns. Training rows
    are cross-fitted (5 groups of training episodes; each group against the other groups' successes); validation
    and test rows are compared with every training success.
  - `--ensemble N`: N models per fold with different seeds; their scores are averaged.
  - `--model gru|tcn`: a causal sequence model over the episode so far (per-row projection, then a GRU
    or a 3-layer dilated causal TCN, then a per-step logit). Trained on whole episodes with the same
    per-row target and mask; the best epoch is by validation frame F1. Alarms are evaluated as for the MLP.
  - `--persist N ...`: debounce. An alarm needs N rows above threshold in a row. N is chosen on validation
    together with (a, b, c).
  - `--per-task-threshold`: search (a, b, c) and N separately for each task, on that task's validation episodes.
  - Also reported, independent of the threshold: frame / early / episode AUROC of the scores (score_quality).
    The validation accuracy and F1 at the chosen thresholds are reported for choosing between configurations
    without looking at the held-out task.

    third_party/RoboLab/.venv/bin/python scripts/train_detector.py --data data/dataset.npz --out output/detector/run1
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FPS = 15
POWER_B = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
B_ZERO_LADDER = (0.0, 0.025, 0.05, 0.1, 0.2)
B_MAX = 16.0
LOCAL_AC_STEPS = (0.02, 0.01)
CAL_Q = 0.95   # --cal-mode shift: quantile of success-row logits aligned across tasks


# ---------------------------------------------------------------- model and training

def mlp(in_dim, hidden, dropout):
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
        prev = h
    return nn.Sequential(*layers, nn.Linear(prev, 1))


def frame_f1(logits, y, step=0.02):
    """Best F1 over thresholds on sigmoid scores; soft targets binarized at 0.5 (as the original)."""
    p, t = torch.sigmoid(logits).numpy(), (y >= 0.5).numpy()
    best = 0.0
    for thr in np.arange(0.0, 1.0 + 1e-9, step):
        pred = p >= thr
        tp, fp, fn = (pred & t).sum(), (pred & ~t).sum(), (~pred & t).sum()
        best = max(best, 2 * tp / max(2 * tp + fp + fn, 1))
    return best


def train(Xtr, ytr, Xva, yva, args, device, regression=False, tmax=None):
    """Classification: BCE with pos_weight, best epoch by validation frame F1.
    Regression (y = seconds to failure): Huber loss (1 s), best epoch by validation MAE. With
    args.balance, rows below the cap get the total weight of the rows at the cap."""
    model = mlp(Xtr.shape[1], args.hidden, 0.5).to(device)
    w = torch.ones_like(ytr)
    if regression:
        huber = nn.HuberLoss(delta=1.0, reduction="none")
        below = ytr < tmax
        if args.balance and below.any():
            w[below] = (~below).sum() / below.sum()
        crit = lambda out, y, wb: (huber(out, y) * wb).sum() / wb.sum()
    else:
        pos = float(ytr.sum())
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(ytr) - pos) / max(pos, 1e-6)], device=device))
        crit = lambda out, y, wb: bce(out, y)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = DataLoader(TensorDataset(Xtr, ytr, w), batch_size=256, shuffle=True, drop_last=True)  # BN needs >1 row
    best, best_state = -float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb, wb in loader:
            opt.zero_grad(set_to_none=True)
            crit(model(xb.to(device)).squeeze(1), yb.to(device), wb.to(device)).backward()
            opt.step()
        sched.step()
        out = predict(model, Xva, device, logits=True)
        score = -float((out - yva).abs().mean()) if regression else frame_f1(out, yva)
        if score > best + 1e-5:
            best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"    epoch {epoch:2d} val {'MAE (s)' if regression else 'frame F1'} {abs(score):.4f}")
    model.load_state_dict(best_state)
    return model, abs(best)


@torch.no_grad()
def novelty(V, train_eps, ep, episodes, args, rng, device, own=None):
    """(N,) log mean distance to the k nearest training-success rows of other episodes; see --novelty.
    own (task -> success episodes): each task's rows are compared with the other tasks' training successes plus
    only its own listed episodes (never the row's own episode)."""
    trr = np.isin(ep, train_eps)
    mu, sd = V[trr].mean(0), V[trr].std(0).clamp_min(1e-6)
    _, _, basis = torch.pca_lowrank((V[trr][::5] - mu) / sd, q=args.novelty_dims, center=False)
    Z = ((V - mu) / sd) @ basis
    succ = np.isin(ep, [i for i in train_eps if episodes[i]["outcome"] == "success"])
    group = dict(zip(rng.permutation(train_eps), np.arange(len(train_eps)) % 5))

    def knn(rows, ref):
        R = Z[torch.from_numpy(ref).to(device)]
        q = Z[torch.from_numpy(rows).to(device)]
        return torch.cat([torch.cdist(z, R).topk(args.novelty_k, largest=False).values.mean(1) for z in q.split(4096)])

    out = torch.zeros(len(ep), device=device)
    if own is not None:
        task = np.array([episodes[i]["task"] for i in ep])
        for t, R in own.items():
            ref, rows_t = succ & (task != t) | np.isin(ep, R), task == t
            out[torch.from_numpy(rows_t & ~np.isin(ep, R)).to(device)] = knn(rows_t & ~np.isin(ep, R), ref)
            for i in R:
                out[torch.from_numpy(ep == i).to(device)] = knn(ep == i, ref & (ep != i))
        return torch.log(out + 1e-6).cpu()
    out[torch.from_numpy(~trr).to(device)] = knn(~trr, succ)
    for g in range(5):
        r = np.isin(ep, [i for i in train_eps if group[i] == g])
        out[torch.from_numpy(r).to(device)] = knn(r, succ & ~r)
    return torch.log(out + 1e-6).cpu()


def calibrate_shift(scores, ep, episodes, val, cal):
    """--cal-mode shift (see above); returns shifted scores."""
    s = np.clip(scores, 1e-6, 1 - 1e-6)
    lg = np.log(s) - np.log1p(-s)
    ref = {}
    for i in [i for i in val if episodes[i]["outcome"] == "success"] + cal:
        ref.setdefault(episodes[i]["task"], []).append(i)
    held = episodes[cal[0]]["task"]
    q_all = np.quantile(lg[np.isin(ep, [i for t, r in ref.items() if t != held for i in r])], CAL_Q)
    out = scores.copy()
    for t, r in ref.items():
        rows = np.isin(ep, [i for i, e in enumerate(episodes) if e["task"] == t])
        out[rows] = 1 / (1 + np.exp(-(lg[rows] - np.quantile(lg[np.isin(ep, r)], CAL_Q) + q_all)))
    return out


@torch.no_grad()
def predict(model, X, device, logits=False):
    model.eval()
    out = torch.cat([model(X[i:i + 8192].to(device)).squeeze(1).cpu() for i in range(0, len(X), 8192)])
    return out if logits else torch.sigmoid(out).numpy()


class SeqNet(nn.Module):
    """Causal sequence model: per-row projection, then a GRU or a dilated causal TCN, then a per-step logit."""

    def __init__(self, d_in, kind, width, hidden, dropout):
        super().__init__()
        self.kind = kind
        self.inp = nn.Sequential(nn.Dropout(0.2), nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))
        if kind == "gru":
            self.core = nn.GRU(width, hidden, batch_first=True)
        else:  # 3 causal conv layers, kernel 3, dilation 1/2/4: 15 rows (5 s) of receptive field
            self.core = nn.ModuleList(nn.Conv1d(width if i == 0 else hidden, hidden, 3, dilation=2 ** i) for i in range(3))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):  # (B, T, d_in) -> (B, T)
        h = self.inp(x)
        if self.kind == "gru":
            h, _ = self.core(h)
        else:
            h = h.transpose(1, 2)
            for conv in self.core:
                h = torch.relu(conv(nn.functional.pad(h, (conv.dilation[0] * 2, 0))))  # left pad = causal
            h = h.transpose(1, 2)
        return self.head(h).squeeze(-1)


def train_seq(Xn, y, weight, train_eps, val_eps, pred_eps, ep_rows, args, device):
    """Train a SeqNet on whole episodes. weight: per-row loss weight (0 = not trained on, e.g. after the
    failure or near a near miss). Best epoch by validation frame F1. Returns {episode: per-row scores}."""
    pos = float((y * weight).sum())
    pos_w = (float(weight.sum()) - pos) / max(pos, 1e-6)
    model = SeqNet(Xn.shape[1], args.model, args.seq_width, args.seq_hidden, args.seq_dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.seq_lr, weight_decay=1e-2)

    def batch(eps):
        L = max(len(ep_rows[i]) for i in eps)
        xb = torch.zeros(len(eps), L, Xn.shape[1]); yb = torch.zeros(len(eps), L); wb = torch.zeros(len(eps), L)
        for j, i in enumerate(eps):
            r = ep_rows[i]
            xb[j, :len(r)], yb[j, :len(r)], wb[j, :len(r)] = Xn[r], torch.from_numpy(y[r]), torch.from_numpy(weight[r])
        return xb.to(device), yb.to(device), wb.to(device)

    @torch.no_grad()
    def scores(eps):
        model.eval()
        out = {}
        for k in range(0, len(eps), 64):
            xb, _, _ = batch(eps[k:k + 64])
            p = torch.sigmoid(model(xb)).cpu().numpy()
            for j, i in enumerate(eps[k:k + 64]):
                out[i] = p[j, :len(ep_rows[i])]
        return out

    rng = np.random.default_rng(int(torch.initial_seed()) % 2**32)
    vrows = np.concatenate([ep_rows[i] for i in val_eps])
    vmask = weight[vrows] > 0
    best, best_state = -1.0, None
    for epoch in range(args.seq_epochs):
        model.train()
        order = rng.permutation(train_eps)
        for k in range(0, len(order), args.seq_batch):
            xb, yb, wb = batch(list(order[k:k + args.seq_batch]))
            logit = model(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, yb, weight=wb * (1 + (pos_w - 1) * yb), reduction="sum") / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sv = scores(val_eps)
        p = np.concatenate([sv[i] for i in val_eps])[vmask]
        f1 = frame_f1(torch.logit(torch.from_numpy(p).clamp(1e-6, 1 - 1e-6)), torch.from_numpy(y[vrows][vmask]))
        if f1 > best + 1e-5:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return scores(pred_eps), best


# ---------------------------------------------------------------- evaluation

def gate(t, grip, eps, tail):
    """(enabled, rel): rows inside a gripper-activity interval, and time since that interval opened.
    A row opens or extends an interval [t, t + tail] when the gripper moved >= eps since the previous row."""
    enabled, rel = np.zeros(len(t), bool), np.zeros(len(t))
    intervals = []
    for i in np.flatnonzero(np.abs(np.diff(grip)) >= eps) + 1:
        end = min(t[i] + tail, t[-1])
        if intervals and t[i] <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], end)
        else:
            intervals.append([t[i], end])
    for s, e in intervals:
        inside = (t >= s) & (t <= e)
        enabled |= inside
        rel[inside] = t[inside] - s
    return enabled, rel


def broad_candidates():
    cands = set()
    for c in np.arange(0.0, 1.0 + 1e-9, 0.1):
        for a in np.arange(0.0, 1.0 - c + 1e-9, 0.1):
            for b in POWER_B:
                cands.add(canonical((a, b, c)))
    cands |= {canonical((0.0, 0.0, thr)) for thr in np.arange(0.0, 1.0 + 1e-9, 0.02)}
    return sorted(p for p in cands if valid(p))


def local_candidates(center, step):
    a0, b0, c0 = center
    offs = (-2 * step, -step, 0.0, step, 2 * step)
    bs = B_ZERO_LADDER if b0 == 0.0 else tuple(min(B_MAX, b0 * f) for f in (0.5, 0.75, 1, 1.5, 2))
    cands = {canonical((a0 + da, b, c0 + dc)) for da in offs for dc in offs for b in bs}
    return sorted(p for p in cands | {canonical(center)} if valid(p))


def canonical(p):
    a, b, c = (round(float(v), 8) for v in p)
    return (a, 0.0 if a == 0.0 else b, c)


def valid(p):
    a, b, c = p
    return a >= 0 and b >= 0 and c >= 0 and a + c <= 1 + 1e-10


def persistent(hit, n):
    """hit[..., i] for the i-th row only if the last n rows (inclusive) all hit (debounce)."""
    if n == 1:
        return hit
    cs = np.cumsum(hit, axis=-1)
    window = cs - np.concatenate([np.zeros_like(cs[..., :n]), cs[..., :-n]], axis=-1)
    return window >= n


def alarms(curves, cands, n=1):
    """First alarm step per (episode, candidate) with n-row persistence; -1 for none.
    Also the mean in-gate threshold per candidate."""
    P = np.asarray(cands)
    out = np.full((len(curves), len(P)), -1)
    th_sum, th_n = np.zeros(len(P)), 0
    for i, c in enumerate(curves):
        th = P[:, 2, None] + P[:, 0, None] * np.power(1.0 + c["rel"][None], -P[:, 1, None])
        hit = persistent((c["score"][None] >= th) & c["enabled"][None], n)
        any_hit = hit.any(1)
        out[i, any_hit] = c["step"][hit.argmax(1)[any_hit]]
        th_sum += th[:, c["enabled"]].sum(1)
        th_n += int(c["enabled"].sum())
    return out, th_sum / max(th_n, 1)


def outcomes(alarm, fail, k):
    """'tp'/'tn'/'fp'/'fn' per episode; alarm/fail are steps (-1 = none). k: tolerance in s, either
    symmetric (+-k) or a window (before, after): correct if f - before <= alarm <= f + after."""
    lo, hi = (k, k) if np.isscalar(k) else k
    has_a, has_f = alarm >= 0, fail >= 0
    near = (alarm >= fail - round(lo * FPS)) & (alarm <= fail + round(hi * FPS))
    return np.where(has_a & has_f & near, "tp", np.where(~has_a & ~has_f, "tn", np.where(has_a, "fp", "fn")))


def metrics(labels):
    n = {k: int((labels == k).sum()) for k in ("tp", "tn", "fp", "fn")}
    tot = max(sum(n.values()), 1)
    return {**n, "accuracy": (n["tp"] + n["tn"]) / tot, "f1": 2 * n["tp"] / max(2 * n["tp"] + n["fp"] + n["fn"], 1)}


def search_constant(curves, k, persist):
    """Constant threshold c (0.01 grid) and persistence n with the best validation accuracy
    (ties: F1, higher threshold, smaller n)."""
    fail = np.array([c["fail"] for c in curves])
    rows = []
    cands = [(0.0, 0.0, round(c, 2)) for c in np.arange(0.01, 1.0, 0.01)]
    for n in persist:
        al, _ = alarms(curves, cands, n)
        rows += [{"params": p, "persist": n, **metrics(outcomes(al[:, j], fail, k))} for j, p in enumerate(cands)]
    return max(rows, key=lambda r: (r["accuracy"], r["f1"], r["params"][2], -r["persist"]))


def search(curves, k, persist=(1,)):
    """Threshold (a, b, c) and persistence n with the best validation accuracy (ties: F1, higher
    thresholds, smaller parameters, smaller n)."""
    fail = np.array([c["fail"] for c in curves])

    def rows(cands, n):
        al, mean_th = alarms(curves, cands, n)
        return [{"params": p, "persist": n, "mean_theta": mean_th[j], **metrics(outcomes(al[:, j], fail, k))}
                for j, p in enumerate(cands)]

    key = lambda r: (r["accuracy"], r["f1"], r["mean_theta"], *(-v for v in r["params"]), -r["persist"])
    overall = None
    for n in persist:
        seen = set(cands := broad_candidates())
        best = max(rows(cands, n), key=key)
        for step in LOCAL_AC_STEPS:
            new = [p for p in local_candidates(best["params"], step) if p not in seen]
            seen.update(new)
            best = max([best, *(rows(new, n) if new else [])], key=key)
        overall = best if overall is None else max(overall, best, key=key)
    return overall


def first_alarm(c, params, n=1):
    a, b, cc = params
    hit = persistent(c["enabled"] & (c["score"] >= cc + a * np.power(1.0 + c["rel"], -b)), n)
    idx = np.flatnonzero(hit)
    return int(c["step"][idx[0]]) if len(idx) else -1


def auroc(pos, neg):
    """P(score of a positive > score of a negative), ties counted half (rank statistic)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    x = np.concatenate([pos, neg])
    r = np.empty(len(x))
    r[x.argsort()] = np.arange(1, len(x) + 1)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / counts)[inv]  # average ranks over ties
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score_quality(tc):
    """Threshold-free checks on held-out curves, against the true failure step f:
    frame   rows within +-1 s of f vs other rows (rows after f + 3 s dropped)
    early   rows 2 to 0.5 s before f vs rows of successful episodes
    episode max score over the episode, failed vs successful episodes."""
    near, other, early, succ, ep_f, ep_s = [], [], [], [], [], []
    for c in tc:
        s, st, f = c["score"][c["unmasked"]], c["step"][c["unmasked"]], c["f_true"]
        if f < 0:
            succ.append(s); ep_s.append(c["score"].max())
            other.append(s)
            continue
        keep = st <= f + 3 * FPS
        n = np.abs(st - f) <= FPS
        near.append(s[keep & n]); other.append(s[keep & ~n])
        early.append(s[(st >= f - 2 * FPS) & (st <= f - FPS // 2)])
        ep_f.append(c["score"].max())
    cat = lambda xs: np.concatenate(xs) if xs else np.array([])
    return {"frame_auroc": auroc(cat(near), cat(other)), "early_auroc": auroc(cat(early), cat(succ)),
            "episode_auroc": auroc(ep_f, ep_s)}


def event_metrics(curves, thr, n, window):
    """Alarm stream (score >= constant thr for n rows in a row) vs every event of the episodes (see --events).
    An event is detected when an alarm starts (onset) within the window, or within +-1 s, of it; an onset with
    no event within +-2 s is a false alarm. Returns counts, so folds can be pooled."""
    lo, hi = round(window[0] * FPS), round(window[1] * FPS)
    hit_w = hit_k = n_ev = false = n_on = 0
    minutes, near, far, leads = 0.0, [], [], []
    for c in curves:
        st, ev = c["step"], np.asarray(c["events"])
        alarm = persistent(c["enabled"] & (c["score"] >= thr), n)
        on = st[alarm & ~np.r_[False, alarm[:-1]]]
        for e in ev:
            in_w = on[(on >= e - lo) & (on <= e + hi)]
            hit_w += bool(len(in_w))
            hit_k += bool((np.abs(on - e) <= FPS).any())
            if len(in_w):
                leads.append(float(e - in_w[0]) / FPS)   # s of warning before the event (first onset in the window)
        n_ev += len(ev)
        n_on += len(on)
        false += int(sum(not len(ev) or np.abs(ev - o).min() > 2 * FPS for o in on))
        minutes += (st[-1] - st[0]) / FPS / 60
        d = np.abs(st[:, None] - ev[None]).min(1) if len(ev) else np.full(len(st), np.inf)
        near.append(c["score"][c["unmasked"] & (d <= FPS)]); far.append(c["score"][c["unmasked"] & (d > 2 * FPS)])
    return {"events": n_ev, "hit_window": hit_w, "hit_k1": hit_k, "onsets": n_on, "false_alarms": false, "minutes": minutes,
            "event_frame_auroc": auroc(np.concatenate(near), np.concatenate(far)), "leads_s": leads}


def event_f1(m):
    """F1 of window recall and onset precision (onsets that are not false alarms)."""
    r, p = m["hit_window"] / max(m["events"], 1), 1 - m["false_alarms"] / max(m["onsets"], 1)
    return 2 * r * p / max(r + p, 1e-9) if m["onsets"] else 0.0


def search_event_threshold(curves, window, persist):
    """Constant threshold (0.02 grid) and persistence with the best validation event F1 (ties: higher threshold)."""
    cands = [(event_f1(event_metrics(curves, t, n, window)), t, -n) for n in persist for t in np.arange(0.02, 1.0, 0.02)]
    f1, t, n = max(cands)
    return round(float(t), 2), -n, f1


# ---------------------------------------------------------------- driver

def with_history(X, ep, k):
    """Concatenate each row's features with those of the k - 1 rows before it in the same episode
    (the episode's first row repeats at the start). Rows of an episode are contiguous."""
    if k <= 1:
        return X
    idx = np.arange(len(ep))
    start = np.maximum.accumulate(np.where(np.r_[True, ep[1:] != ep[:-1]], idx, 0))
    return torch.cat([X[np.maximum(idx - j, start)] for j in reversed(range(k))], dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/dataset.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", help="default: every task in the data")
    p.add_argument("--drop-kinds", nargs="*", default=[], help="leave out episodes whose failure is of these kinds")
    p.add_argument("--split", choices=["loto", "episodes"], default="loto",
                   help="loto: hold out each task; episodes: 5-fold CV over episodes, stratified by task and outcome")
    p.add_argument("--window", type=float, nargs=2, default=[2.0, 0.0], metavar=("BEFORE", "AFTER"),
                   help="primary metric: an alarm from f - BEFORE to f + AFTER s is correct; thresholds and "
                        "the regression cap are chosen for it")
    p.add_argument("--ks", type=float, nargs="*", default=[0.5, 1.0, 2.0], help="also report +-k s tolerances")
    p.add_argument("--target", choices=["gaussian", "interval", "horizon", "regression"], default="gaussian",
                   help="gaussian: bump centred --shift s before the failure; interval: the same bump stretched to "
                        "1 from f to the failure step (with --anchor intervention: the whole stretch from the "
                        "intervention to the failure); horizon: 1 if the failure is within --horizon s; regression: seconds to failure capped at --ttf-max (alarm when the prediction "
                        "stays below a validation-chosen time). All are scored against the failure time f.")
    p.add_argument("--sigma", type=float, default=1.0, help="s, width of the Gaussian label")
    p.add_argument("--shift", type=float, default=0.0, help="s; centre the Gaussian label at f - shift")
    p.add_argument("--anchor", choices=["failure", "intervention"], default="failure",
                   help="f = the failure step, or the intervention step (build_dataset.py --interventions); "
                        "both the target and the alarm windows are relative to f")
    p.add_argument("--horizon", type=float, default=2.0, help="s, for --target horizon")
    p.add_argument("--balance", action="store_true",
                   help="regression: weight rows below the cap so they total the rows at the cap")
    p.add_argument("--ttf-max", type=float, nargs="+", default=[5.0, 10.0],
                   help="s; regression cap candidates, one chosen per fold on validation")
    p.add_argument("--features", nargs="*", default=None,
                   help="keep only feature columns whose name starts with one of these prefixes (default: all)")
    p.add_argument("--context", type=int, default=1, help="rows of history per input (1 = current row only; 3 = 1 s)")
    p.add_argument("--novelty", nargs="*", default=[], help="feature prefixes, each giving a novelty input (see above)")
    p.add_argument("--novelty-dims", type=int, default=32)
    p.add_argument("--novelty-k", type=int, default=5)
    p.add_argument("--ensemble", type=int, default=1, help="models per fold, scores averaged")
    p.add_argument("--model", choices=["mlp", "gru", "tcn"], default="mlp",
                   help="mlp: one row at a time; gru / tcn: causal sequence model over the episode so far")
    p.add_argument("--seq-width", type=int, default=256, help="sequence models: per-row projection width")
    p.add_argument("--seq-hidden", type=int, default=128, help="sequence models: GRU / TCN width")
    p.add_argument("--seq-dropout", type=float, default=0.3)
    p.add_argument("--seq-lr", type=float, default=1e-3)
    p.add_argument("--seq-epochs", type=int, default=40)
    p.add_argument("--seq-batch", type=int, default=16, help="episodes per batch")
    p.add_argument("--norm", choices=["global", "task", "episode"], default="global",
                   help="task: standardize features within each task (no labels used); episode: subtract the mean of "
                        "the episode's first second of features (causal after 1 s); then train-set z-scoring as usual")
    p.add_argument("--persist", type=int, nargs="+", default=[1],
                   help="candidate debounce lengths (rows above threshold in a row); chosen on validation")
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--near-miss-mask", type=float, default=1.0,
                   help="s around each near miss (with --events: around each mask step); 0 = no masking")
    p.add_argument("--events", action="store_true", help="train on every reviewed event, not only the failure")
    p.add_argument("--per-task-threshold", action="store_true",
                   help="failure metrics: search each task's threshold on that task's validation episodes")
    p.add_argument("--calibrate", type=int, default=0, help="loto: successful episodes of the held-out task used to "
                   "calibrate it (not tested); see above")
    p.add_argument("--cal-mode", choices=["none", "shift", "conformal"], default="shift",
                   help="none: the episodes only serve as --novelty references")
    p.add_argument("--cal-alpha", type=float, default=0.1, help="conformal: false-alarm rate allowed on successes")
    p.add_argument("--fixed-threshold", type=float, help="alarm at this constant score, no threshold search")
    p.add_argument("--gate", action="store_true", help="only let rows alarm within 3 s of gripper motion (paper)")
    p.add_argument("--gate-eps", type=float, default=0.125)
    p.add_argument("--gate-tail", type=float, default=3.0)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(args.data)
    episodes = json.loads(str(d["episodes"]))
    ep, step, grip = d["episode"], d["step"], d["gripper"]
    X = torch.from_numpy(d["X"])
    names = d["feature_names"].astype(str)
    nov_src = {pf: torch.from_numpy(d["X"][:, np.char.startswith(names, pf)]).to(device) for pf in args.novelty}
    if args.features:
        keep = [j for j, n in enumerate(d["feature_names"]) if str(n).startswith(tuple(args.features))]
        X = X[:, keep]
        print(f"features: {len(keep)} columns with prefixes {args.features}")
    if args.norm == "task":
        ok = np.array([e["outcome"] != "excluded" for e in episodes])[ep]   # excluded = incl. sim blowups (NaN, inf, 1e18)
        for t in {e["task"] for e in episodes}:
            r = np.isin(ep, [i for i, e in enumerate(episodes) if e["task"] == t])
            X[r] = (X[r] - X[r & ok].mean(0)) / X[r & ok].std(0).clamp_min(1e-6)
    elif args.norm == "episode":
        idx = np.arange(len(ep))
        start = np.maximum.accumulate(np.where(np.r_[True, ep[1:] != ep[:-1]], idx, 0))
        base = (X[start] + X[np.minimum(start + 1, len(ep) - 1)] + X[np.minimum(start + 2, len(ep) - 1)]) / 3
        X = torch.cat([X, X - base], dim=1)
    X = with_history(X, ep, args.context)
    tasks = args.tasks or sorted({e["task"] for e in episodes})
    dropped = lambda e: e["outcome"] == "failure" and e["failure_kind"] in args.drop_kinds
    use = [i for i, e in enumerate(episodes) if e["task"] in tasks and e["outcome"] in ("success", "failure") and not dropped(e)]
    skipped = {t: {**{o: sum(e["task"] == t and e["outcome"] == o for e in episodes) for o in ("no_event", "excluded")},
                   "dropped_kind": sum(e["task"] == t and dropped(e) for e in episodes)} for t in tasks}
    anchor = "intervention_step" if args.anchor == "intervention" else "failure_step"
    fail_ep = np.array([e[anchor] if e["outcome"] == "failure" else
                        -1 if e["failure_step"] is None else e["failure_step"] for e in episodes])
    f_row = fail_ep[ep]
    end_row = np.maximum(f_row, np.array([-1 if e["failure_step"] is None else e["failure_step"] for e in episodes])[ep])
    regression = args.target == "regression"
    assert not (regression and args.model != "mlp"), "regression is only implemented for the MLP"
    assert not (args.calibrate and args.split != "loto"), "--calibrate is for --split loto"
    assert not ((args.calibrate or args.fixed_threshold is not None) and args.per_task_threshold)
    assert not (args.events and args.target in ("regression", "interval")), "--events supports the gaussian and horizon targets"
    # episodes that may be trained on; only `use` (success / failure) is scored on failure metrics
    has_events = "event_steps" in episodes[0]   # reviewed events: event metrics, with or without --events
    pool_eps = [i for i, e in enumerate(episodes) if e["task"] in tasks and not dropped(e)] if args.events else use
    ep_rows = {i: np.flatnonzero(ep == i) for i in pool_eps}
    if has_events:
        y_ev, ev_dist = np.zeros(len(ep), np.float32), np.full(len(ep), np.inf)
        for i, r in ep_rows.items():
            for s in episodes[i]["event_steps"]:
                ev_dist[r] = np.minimum(ev_dist[r], np.abs(step[r] - s))
                if args.target == "gaussian":
                    g = np.exp(-((step[r] - s + round(args.shift * FPS)) / (args.sigma * FPS)) ** 2 / 2)
                else:
                    g = (s >= step[r]) & (s - step[r] <= round(args.horizon * FPS))
                y_ev[r] = np.maximum(y_ev[r], g)
    windows = {f"w{args.window[0]:g}-{args.window[1]:g}": tuple(args.window), **{f"k{k:g}": k for k in args.ks}}
    primary = next(iter(windows))

    def labels(tmax=None):
        """(per-row target, rows that may be trained on before masking)."""
        if args.events:
            return y_ev, np.ones(len(ep), bool)
        if args.target in ("gaussian", "interval"):
            sig, c = args.sigma * FPS, f_row - round(args.shift * FPS)
            end = np.maximum(c, end_row) if args.target == "interval" else c
            d = np.maximum(c - step, 0) + np.maximum(step - end, 0)    # steps outside [c, end]
            return (np.where(f_row >= 0, np.exp(-(d / sig) ** 2 / 2), 0.0).astype(np.float32),
                    (f_row < 0) | (step <= end + 3 * sig))
        if args.target == "horizon":
            return ((f_row >= 0) & (f_row - step <= round(args.horizon * FPS))).astype(np.float32), (f_row < 0) | (step <= f_row)
        # regression: seconds to failure, capped at tmax; successes are tmax throughout
        return (np.where(f_row >= 0, np.clip((f_row - step) / FPS, 0, tmax), tmax).astype(np.float32),
                (f_row < 0) | (step <= f_row))

    ev_masked = np.zeros(len(ep), bool)   # reviewed masks: --events training, and every event evaluation
    if has_events and args.near_miss_mask > 0:
        for i, r in ep_rows.items():
            for s in episodes[i]["mask_steps"]:
                ev_masked[r] |= np.abs(step[r] - s) <= args.near_miss_mask * FPS
        ev_masked &= ev_dist > args.near_miss_mask * FPS
    masked = np.zeros(len(ep), bool)
    if args.events:
        masked = ev_masked
    elif args.near_miss_mask > 0:
        for i, e in enumerate(episodes):
            rows = ep == i
            for s in e["near_miss_steps"]:
                masked[rows] |= np.abs(step[rows] - s) <= args.near_miss_mask * FPS

    # first-alarm metrics also scored against the episode's first event (failure or kept near miss)
    first_ev = np.array([min(e.get("event_steps", []), default=-1) for e in episodes])

    def curves(idx, scores, masked=masked, target=fail_ep):
        out = []
        for i in idx:
            rows = np.flatnonzero(ep == i)
            t = step[rows] / FPS
            if args.gate:
                enabled, rel = gate(t, grip[rows], args.gate_eps, args.gate_tail)
            else:
                enabled, rel = np.ones(len(rows), bool), t - t[0]
            out.append({"ep": i, "step": step[rows], "score": scores[rows], "fail": target[i], "f_true": target[i],
                        "enabled": enabled & ~masked[rows], "unmasked": ~masked[rows], "rel": rel,
                        "events": episodes[i].get("event_steps", [])})
        return out

    def pick(vc, k):
        return search_constant(vc, k, args.persist) if regression else search(vc, k, args.persist)

    results = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "tasks": tasks, "left_out": skipped, "seeds": {}}
    correct = {m: {} for m in windows}   # metric -> {episode: [correct per seed]}
    per_episode = []
    test_scores = {s: np.full(len(ep), np.nan, np.float32) for s in args.seeds}  # held-out scores per row
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        seed_res = {}
        if args.split == "loto":
            fold_of = {i: episodes[i]["task"] for i in pool_eps}
            fold_ids = tasks
        else:
            fold_of = {}
            for t in tasks:
                for o in ("success", "failure", "no_event", "excluded"):
                    g = [i for i in pool_eps if episodes[i]["task"] == t and episodes[i]["outcome"] == o]
                    if g:
                        rng.shuffle(g)
                        fold_of.update({i: f"cv{j % 5}" for j, i in enumerate(g)})
            fold_ids = [f"cv{f}" for f in range(5)]
        scored = set(use)
        for held in fold_ids:
            test = [i for i in use if fold_of[i] == held]
            cal = []
            if args.calibrate:
                succ = [i for i in test if episodes[i]["outcome"] == "success"]
                cal = sorted(np.random.default_rng([seed, len(succ)]).choice(succ, args.calibrate, replace=False).tolist())
                test = [i for i in test if i not in cal]
            test_all = [i for i in pool_eps if fold_of[i] == held]   # = test without --events
            pool = [i for i in pool_eps if fold_of[i] != held]
            val = []
            for t in sorted({episodes[i]["task"] for i in pool}):
                for failed in (False, True):
                    g = [i for i in pool if i in scored and episodes[i]["task"] == t and (episodes[i]["outcome"] == "failure") == failed]
                    rng.shuffle(g)
                    val += g[:round(args.val_frac * len(g))]
            train_eps = sorted(set(pool) - set(val))
            rows = np.isin(ep, val + test_all)
            print(f"seed {seed} fold {held}: train {len(train_eps)} eps, val {len(val)} eps, test {len(test)} eps"
                  + (f" (+{len(test_all) - len(test)} without a failure time, trained on only)" if args.events else ""))
            chosen = None
            torch.manual_seed(seed)
            nov_rng = np.random.default_rng([seed, len(train_eps)])
            own = None
            if cal and nov_src:   # references as at deployment: other tasks' successes + calibrate-many of the task's own
                own = {episodes[cal[0]]["task"]: cal}
                for t in {episodes[i]["task"] for i in train_eps}:
                    g = [i for i in train_eps if episodes[i]["task"] == t and episodes[i]["outcome"] == "success"]
                    own[t] = nov_rng.choice(g, min(args.calibrate, len(g)), replace=False).tolist()
            Xf = torch.cat([X] + [novelty(V, train_eps, ep, episodes, args, nov_rng, device, own)[:, None] for V in nov_src.values()], 1) if nov_src else X
            for tmax in (args.ttf_max if regression else [None]):
                y, in_time = labels(tmax)
                tr = np.isin(ep, train_eps) & in_time & ~masked
                va = np.isin(ep, val) & in_time & ~masked
                mean, std = Xf[tr].mean(0), Xf[tr].std(0).clamp_min(1e-6)
                Xn = (Xf - mean) / std
                out, fits = 0.0, []
                for e in range(args.ensemble):
                    torch.manual_seed(seed * 1000 + e)
                    if args.model == "mlp":
                        model, fit = train(Xn[tr], torch.from_numpy(y[tr]), Xn[va], torch.from_numpy(y[va]), args, device, regression, tmax)
                        o = predict(model, Xn[rows], device, logits=regression)
                    else:
                        sc, fit = train_seq(Xn, y, (in_time & ~masked).astype(np.float32), train_eps, val, val + test_all, ep_rows, args, device)
                        full = np.zeros(len(ep), np.float32)
                        for i, v in sc.items():
                            full[ep_rows[i]] = v
                        o = full[rows]
                    out = out + (o.numpy() if regression else o) / args.ensemble
                    fits.append(fit)
                scores = np.zeros(len(ep), np.float32)
                # regression: score = 1 - predicted time to failure / tmax, so higher = failure sooner
                scores[rows] = 1 - np.clip(out, 0, tmax) / tmax if regression else out
                vc = curves(val, scores)
                sel = search_constant(vc, windows[primary], args.persist)["accuracy"] if regression else 0.0
                if regression:
                    print(f"  tmax {tmax}: val MAE {np.mean(fits):.3f} s, val accuracy ({primary}) {sel:.3f}")
                if chosen is None or sel > chosen[0]:
                    chosen = (sel, tmax, scores, vc, float(np.mean(fits)))
            _, tmax, scores, vc, val_fit = chosen
            fixed = args.fixed_threshold
            if cal and args.cal_mode == "shift":
                scores = calibrate_shift(scores, ep, episodes, val, cal)
                vc = curves(val, scores)
            elif cal and args.cal_mode == "conformal":
                mx = np.sort([c["score"][c["enabled"]].max() for c in curves(cal, scores)])
                fixed = float(mx[min(int(np.ceil((len(cal) + 1) * (1 - args.cal_alpha))), len(cal)) - 1]) + 1e-6
            test_rows = np.isin(ep, test_all)
            test_scores[seed][test_rows] = scores[test_rows]
            tc = curves(test, scores)
            fold = {"train_episodes": len(train_eps), "val_episodes": len(val), "test_episodes": len(test),
                    "val_fit": val_fit, "ttf_max": tmax, "never_alarm_accuracy": float(np.mean([c["fail"] < 0 for c in tc]))}
            task_of = lambda c: episodes[c["ep"]]["task"] if args.per_task_threshold else ""
            for m, k in windows.items():
                if fixed is None:
                    best = pick(vc, k)
                else:
                    al = np.array([first_alarm(c, (0.0, 0.0, fixed)) for c in vc])
                    best = {"params": (0.0, 0.0, fixed), "persist": 1, **metrics(outcomes(al, np.array([c["fail"] for c in vc]), k))}
                per = {t: pick([c for c in vc if task_of(c) == t], k) for t in {task_of(c) for c in tc}} \
                    if args.per_task_threshold else {"": best}
                al = np.array([first_alarm(c, per[task_of(c)]["params"], per[task_of(c)]["persist"]) for c in tc])
                lab = outcomes(al, np.array([c["fail"] for c in tc]), k)
                fold[m] = {"params": best["params"], "persist": best["persist"],
                           **({"task_params": {t: b["params"] for t, b in per.items()}} if args.per_task_threshold else {}),
                           "val_accuracy": best["accuracy"], "val_f1": best["f1"],
                           **({"alarm_below_s": round((1 - best["params"][2]) * tmax, 3)} if regression else {}),
                           **metrics(lab)}
                for c, a, l in zip(tc, al, lab):
                    correct[m].setdefault(c["ep"], []).append(l in ("tp", "tn"))
                    f = int(c["f_true"])
                    per_episode.append({"seed": seed, "metric": m, "fold": held, "task": episodes[c["ep"]]["task"],
                                        "folder": episodes[c["ep"]]["folder"], "run": episodes[c["ep"]]["run"],
                                        "failure_step": f, "failure_kind": episodes[c["ep"]]["failure_kind"],
                                        "alarm_step": int(a), "label": l, "lead_s": (f - a) / FPS if f >= 0 and a >= 0 else ""})
                print(f"  {m}: test acc {fold[m]['accuracy']:.3f} F1 {fold[m]['f1']:.3f} (val acc {best['accuracy']:.3f}; "
                      f"never-alarm {fold['never_alarm_accuracy']:.3f}); params {best['params']}, persist {best['persist']}")
            fold["score_quality"] = score_quality(tc)
            print(f"  scores: {fold['score_quality']}")
            if has_events:
                thr, n, vf1 = search_event_threshold(curves(val, scores, ev_masked), windows[primary], args.persist)
                em = event_metrics(curves(test, scores, ev_masked), thr, n, windows[primary])
                fold["event_metrics"] = {**em, "threshold": thr, "persist": n, "val_event_f1": vf1, "event_f1": event_f1(em)}
                print(f"  events (thr {thr}, val F1 {vf1:.3f}): {em['hit_window']}/{em['events']} in window, {em['hit_k1']} "
                      f"within +-1 s; {em['false_alarms']}/{em['onsets']} onsets false, {em['false_alarms'] / em['minutes']:.2f}/min; "
                      f"event F1 {event_f1(em):.3f}; event frame AUROC {em['event_frame_auroc']:.3f}")
                fvc, ftc = curves(val, scores, ev_masked, first_ev), curves(test, scores, ev_masked, first_ev)
                fold["first_event"] = {"never_alarm_accuracy": float(np.mean([c["fail"] < 0 for c in ftc]))}
                for m, k in windows.items():
                    best = pick(fvc, k)
                    al = np.array([first_alarm(c, best["params"], best["persist"]) for c in ftc])
                    fold["first_event"][m] = {"params": best["params"], "persist": best["persist"],
                                              **metrics(outcomes(al, np.array([c["fail"] for c in ftc]), k))}
                print("  first event: " + ", ".join(f"{m} acc {fold['first_event'][m]['accuracy']:.3f} F1 "
                                                     f"{fold['first_event'][m]['f1']:.3f}" for m in windows))
            seed_res[held] = fold
        results["seeds"][seed] = seed_res

    rng = np.random.default_rng(0)
    summary = {"primary_metric": primary}
    folds_all = [f for s in results["seeds"].values() for f in s.values()]
    for m in windows:
        ids = sorted(correct[m])
        rows_m = [r for r in per_episode if r["metric"] == m]
        per_seed = [np.mean([r["label"] in ("tp", "tn") for r in rows_m if r["seed"] == s]) for s in args.seeds]
        ep_mean = np.array([np.mean(correct[m][i]) for i in ids])
        boot = [ep_mean[rng.integers(0, len(ids), len(ids))].mean() for _ in range(args.bootstrap)]
        leads = [r["lead_s"] for r in rows_m if r["lead_s"] != ""]
        f1s = [metrics(np.array([r["label"] for r in rows_m if r["seed"] == s]))["f1"] for s in args.seeds]
        summary[m] = {"test_accuracy_mean_over_seeds": float(np.mean(per_seed)), "test_accuracy_std_over_seeds": float(np.std(per_seed)),
                      "test_accuracy_bootstrap95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                      "test_f1_mean_over_seeds": float(np.mean(f1s)), "test_f1_std_over_seeds": float(np.std(f1s)),
                      "val_accuracy_mean": float(np.mean([f[m]["val_accuracy"] for f in folds_all])),
                      "val_f1_mean": float(np.mean([f[m]["val_f1"] for f in folds_all])),
                      "median_lead_s": float(np.median(leads)) if leads else None,
                      "alarm_at_or_before_failure": float(np.mean([l >= 0 for l in leads])) if leads else None}
    summary["score_quality_mean_over_folds_and_seeds"] = {
        q: float(np.nanmean([f["score_quality"][q] for f in folds_all])) for q in ("frame_auroc", "early_auroc", "episode_auroc")}
    if has_events:  # pooled over folds within a seed, then mean over seeds
        keys = ("events", "hit_window", "hit_k1", "onsets", "false_alarms", "minutes")
        pooled = [{k: sum(f["event_metrics"][k] for f in s.values()) for k in keys} for s in results["seeds"].values()]
        summary["events"] = {
            "events_per_seed": pooled[0]["events"],
            "recall_window": float(np.mean([p["hit_window"] / p["events"] for p in pooled])),
            "recall_k1": float(np.mean([p["hit_k1"] / p["events"] for p in pooled])),
            "onset_precision": float(np.mean([1 - p["false_alarms"] / max(p["onsets"], 1) for p in pooled])),
            "event_f1": float(np.mean([event_f1(p) for p in pooled])),
            "false_alarms_per_min": float(np.mean([p["false_alarms"] / p["minutes"] for p in pooled])),
            # warning time of detected events (window), all folds and seeds; rows are 1/3 s apart
            "median_lead_s": float(np.median(leads := [l for f in folds_all for l in f["event_metrics"]["leads_s"]])),
            "lead_gt0": float(np.mean([l > 0 for l in leads])),
            "lead_ge1s": float(np.mean([l >= 1 for l in leads])),
            "event_frame_auroc": float(np.nanmean([f["event_metrics"]["event_frame_auroc"] for f in folds_all]))}
        summary["first_event"] = {"never_alarm_accuracy": float(np.mean([first_ev[i] < 0 for i in use]))}
        for m in windows:  # pooled over folds within a seed, then mean over seeds
            pooled = [metrics(np.repeat(["tp", "tn", "fp", "fn"], [sum(f["first_event"][m][k] for f in s.values())
                                                                   for k in ("tp", "tn", "fp", "fn")]))
                      for s in results["seeds"].values()]
            summary["first_event"][m] = {q: float(np.mean([r[q] for r in pooled])) for q in ("accuracy", "f1")}
    summary["never_alarm_accuracy"] = float(np.mean([episodes[i]["outcome"] == "success" for i in use]))
    summary["episodes"] = len(use)
    results["summary"] = summary
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    np.savez(args.out / "test_scores.npz", seeds=np.array(args.seeds), scores=np.stack([test_scores[s] for s in args.seeds]))
    with open(args.out / "per_episode.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_episode[0]))
        w.writeheader()
        w.writerows(per_episode)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
