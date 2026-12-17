"""Failure detector on a build_dataset.py / build_real_dataset.py table, tested on held-out tasks (--split loto) or
in 5-fold cross-validation over episodes (--split episodes, stratified by task and outcome).

Target per row: 1 from the anchor (intervention step, or failure step with --anchor failure) to the failure step,
decaying as a Gaussian (sigma s) outside it. Failed episodes are trained up to the failure + 3 sigma, successes are 0,
and rows within --near-miss-mask s of a near miss are left out of training and cannot alarm.
Model: MLP (Linear-BN-GELU-Dropout 0.5), BCE with pos_weight, AdamW (lr 3e-4, wd 1e-3), cosine schedule, batch 256,
best epoch by validation frame F1; --ensemble models per fold, scores averaged. Features are z-scored on the
training rows. Validation: 15% of each training task's successes and failures.
Alarm: the first row with score >= c + a (1 + t)^-b (t = s since the episode start), with (a, b, c) searched on
validation for accuracy (ties: F1, higher threshold), separately for each tolerance k. An episode is correct if its
first alarm is within +-k s of the anchor, or if it has no failure and no alarm.

Writes results.json (args, per-seed per-fold metrics, summary), per_episode.csv (first alarm of every test episode,
per seed and k) and test_scores.npz (held-out score of every row, per seed).

    third_party/RoboLab/.venv/bin/python scripts/train_detector.py --data data/real_cup3_nonear.npz \
        --out output/detector/real_cup3/nonear_ks --split episodes --seeds 42 43 44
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


def mlp(in_dim, hidden, dropout):
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
        prev = h
    return nn.Sequential(*layers, nn.Linear(prev, 1))


def frame_f1(logits, y, step=0.02):
    """Best F1 over thresholds on sigmoid scores, targets binarized at 0.5."""
    p, t = torch.sigmoid(logits).numpy(), (y >= 0.5).numpy()
    best = 0.0
    for thr in np.arange(0.0, 1.0 + 1e-9, step):
        pred = p >= thr
        tp, fp, fn = (pred & t).sum(), (pred & ~t).sum(), (~pred & t).sum()
        best = max(best, 2 * tp / max(2 * tp + fp + fn, 1))
    return best


def train(Xtr, ytr, Xva, yva, args, device):
    model = mlp(Xtr.shape[1], args.hidden, 0.5).to(device)
    pos = float(ytr.sum())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(ytr) - pos) / max(pos, 1e-6)], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=256, shuffle=True, drop_last=True)  # BN needs > 1 row
    best, best_state = -float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            bce(model(xb.to(device)).squeeze(1), yb.to(device)).backward()
            opt.step()
        sched.step()
        score = frame_f1(predict(model, Xva, device, logits=True), yva)
        if score > best + 1e-5:
            best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"    epoch {epoch:2d} val frame F1 {score:.4f}")
    model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def predict(model, X, device, logits=False):
    model.eval()
    out = torch.cat([model(X[i:i + 8192].to(device)).squeeze(1).cpu() for i in range(0, len(X), 8192)])
    return out if logits else torch.sigmoid(out).numpy()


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


def alarms(curves, cands):
    """First alarm step per (episode, candidate), -1 for none, and the mean threshold per candidate."""
    P = np.asarray(cands)
    out = np.full((len(curves), len(P)), -1)
    th_sum, th_n = np.zeros(len(P)), 0
    for i, c in enumerate(curves):
        th = P[:, 2, None] + P[:, 0, None] * np.power(1.0 + c["rel"][None], -P[:, 1, None])
        hit = (c["score"][None] >= th) & c["enabled"][None]
        any_hit = hit.any(1)
        out[i, any_hit] = c["step"][hit.argmax(1)[any_hit]]
        th_sum += th[:, c["enabled"]].sum(1)
        th_n += int(c["enabled"].sum())
    return out, th_sum / max(th_n, 1)


def outcomes(alarm, fail, k):
    """'tp' / 'tn' / 'fp' / 'fn' per episode; alarm and fail are steps (-1 = none), k the tolerance in s."""
    has_a, has_f = alarm >= 0, fail >= 0
    near = (alarm >= fail - round(k * FPS)) & (alarm <= fail + round(k * FPS))
    return np.where(has_a & has_f & near, "tp", np.where(~has_a & ~has_f, "tn", np.where(has_a, "fp", "fn")))


def metrics(labels):
    n = {k: int((labels == k).sum()) for k in ("tp", "tn", "fp", "fn")}
    tot = max(sum(n.values()), 1)
    return {**n, "accuracy": (n["tp"] + n["tn"]) / tot, "f1": 2 * n["tp"] / max(2 * n["tp"] + n["fp"] + n["fn"], 1)}


def search(curves, k):
    """Threshold (a, b, c) with the best validation accuracy (ties: F1, higher thresholds, smaller parameters):
    a broad grid, then two local refinements."""
    fail = np.array([c["fail"] for c in curves])

    def rows(cands):
        al, mean_th = alarms(curves, cands)
        return [{"params": p, "mean_theta": mean_th[j], **metrics(outcomes(al[:, j], fail, k))} for j, p in enumerate(cands)]

    key = lambda r: (r["accuracy"], r["f1"], r["mean_theta"], *(-v for v in r["params"]))
    seen = set(cands := broad_candidates())
    best = max(rows(cands), key=key)
    for step in LOCAL_AC_STEPS:
        new = [p for p in local_candidates(best["params"], step) if p not in seen]
        seen.update(new)
        best = max([best, *(rows(new) if new else [])], key=key)
    return best


def first_alarm(c, params):
    a, b, cc = params
    idx = np.flatnonzero(c["enabled"] & (c["score"] >= cc + a * np.power(1.0 + c["rel"], -b)))
    return int(c["step"][idx[0]]) if len(idx) else -1


def auroc(pos, neg):
    """P(score of a positive > score of a negative), ties counted half."""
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
    """Threshold-free checks against the anchor f: frame (rows within +-1 s of f vs other rows up to f + 3 s),
    early (rows 2 to 0.5 s before f vs success rows) and episode (max score, failures vs successes) AUROC."""
    near, other, early, succ, ep_f, ep_s = [], [], [], [], [], []
    for c in tc:
        s, st, f = c["score"][c["unmasked"]], c["step"][c["unmasked"]], c["fail"]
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", help="default: every task in the data")
    p.add_argument("--drop-kinds", nargs="*", default=[], help="leave out episodes whose failure is of these kinds")
    p.add_argument("--split", choices=["loto", "episodes"], default="loto")
    p.add_argument("--ks", type=float, nargs="+", default=[0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3],
                   help="tolerances (s) to search thresholds for and report")
    p.add_argument("--anchor", choices=["intervention", "failure"], default="intervention")
    p.add_argument("--sigma", type=float, default=0.5, help="s, Gaussian decay of the target")
    p.add_argument("--features", nargs="*", help="keep only feature columns starting with these prefixes (default: all)")
    p.add_argument("--ensemble", type=int, default=5, help="models per fold, scores averaged")
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--near-miss-mask", type=float, default=1.0, help="s around each near miss; 0 = no masking")
    p.add_argument("--val-frac", type=float, default=0.15)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(args.data)
    episodes = json.loads(str(d["episodes"]))
    ep, step = d["episode"], d["step"]
    X = torch.from_numpy(d["X"])
    if args.features:
        keep = [j for j, n in enumerate(d["feature_names"]) if str(n).startswith(tuple(args.features))]
        X = X[:, keep]
        print(f"features: {len(keep)} columns with prefixes {args.features}")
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
    windows = {f"k{k:g}": k for k in args.ks}

    sig = args.sigma * FPS
    d_out = np.maximum(f_row - step, 0) + np.maximum(step - end_row, 0)    # steps outside [anchor, failure]
    y = np.where(f_row >= 0, np.exp(-(d_out / sig) ** 2 / 2), 0.0).astype(np.float32)
    in_time = (f_row < 0) | (step <= end_row + 3 * sig)
    masked = np.zeros(len(ep), bool)
    if args.near_miss_mask > 0:
        for i, e in enumerate(episodes):
            rows = ep == i
            for s in e["near_miss_steps"]:
                masked[rows] |= np.abs(step[rows] - s) <= args.near_miss_mask * FPS

    def curves(idx, scores):
        out = []
        for i in idx:
            rows = np.flatnonzero(ep == i)
            t = step[rows] / FPS
            out.append({"ep": i, "step": step[rows], "score": scores[rows], "fail": fail_ep[i],
                        "enabled": ~masked[rows], "unmasked": ~masked[rows], "rel": t - t[0]})
        return out

    results = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "tasks": tasks, "left_out": skipped, "seeds": {}}
    per_episode = []
    test_scores = {s: np.full(len(ep), np.nan, np.float32) for s in args.seeds}
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        seed_res = {}
        if args.split == "loto":
            fold_of = {i: episodes[i]["task"] for i in use}
            fold_ids = tasks
        else:
            fold_of = {}
            for t in tasks:
                for o in ("success", "failure", "no_event", "excluded"):
                    g = [i for i in use if episodes[i]["task"] == t and episodes[i]["outcome"] == o]
                    if g:
                        rng.shuffle(g)
                        fold_of.update({i: f"cv{j % 5}" for j, i in enumerate(g)})
            fold_ids = [f"cv{f}" for f in range(5)]
        for held in fold_ids:
            test = [i for i in use if fold_of[i] == held]
            pool = [i for i in use if fold_of[i] != held]
            val = []
            for t in sorted({episodes[i]["task"] for i in pool}):
                for failed in (False, True):
                    g = [i for i in pool if episodes[i]["task"] == t and (episodes[i]["outcome"] == "failure") == failed]
                    rng.shuffle(g)
                    val += g[:round(args.val_frac * len(g))]
            train_eps = sorted(set(pool) - set(val))
            rows = np.isin(ep, val + test)
            print(f"seed {seed} fold {held}: train {len(train_eps)} eps, val {len(val)} eps, test {len(test)} eps")
            tr = np.isin(ep, train_eps) & in_time & ~masked
            va = np.isin(ep, val) & in_time & ~masked
            mean, std = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6)
            Xn = (X - mean) / std
            out, fits = 0.0, []
            for e in range(args.ensemble):
                torch.manual_seed(seed * 1000 + e)
                model, fit = train(Xn[tr], torch.from_numpy(y[tr]), Xn[va], torch.from_numpy(y[va]), args, device)
                out = out + predict(model, Xn[rows], device) / args.ensemble
                fits.append(fit)
            scores = np.zeros(len(ep), np.float32)
            scores[rows] = out
            vc = curves(val, scores)
            test_rows = np.isin(ep, test)
            test_scores[seed][test_rows] = scores[test_rows]
            tc = curves(test, scores)
            fold = {"train_episodes": len(train_eps), "val_episodes": len(val), "test_episodes": len(test),
                    "val_fit": float(np.mean(fits)), "never_alarm_accuracy": float(np.mean([c["fail"] < 0 for c in tc]))}
            for m, k in windows.items():
                best = search(vc, k)
                al = np.array([first_alarm(c, best["params"]) for c in tc])
                lab = outcomes(al, np.array([c["fail"] for c in tc]), k)
                fold[m] = {"params": best["params"], "val_accuracy": best["accuracy"], "val_f1": best["f1"], **metrics(lab)}
                for c, a, l in zip(tc, al, lab):
                    f = int(c["fail"])
                    per_episode.append({"seed": seed, "metric": m, "fold": held, "task": episodes[c["ep"]]["task"],
                                        "folder": episodes[c["ep"]]["folder"], "run": episodes[c["ep"]]["run"],
                                        "failure_step": f, "failure_kind": episodes[c["ep"]]["failure_kind"],
                                        "alarm_step": int(a), "label": l, "lead_s": (f - a) / FPS if f >= 0 and a >= 0 else ""})
                print(f"  {m}: test acc {fold[m]['accuracy']:.3f} F1 {fold[m]['f1']:.3f} (val acc {best['accuracy']:.3f}; "
                      f"never-alarm {fold['never_alarm_accuracy']:.3f}); params {best['params']}")
            fold["score_quality"] = score_quality(tc)
            print(f"  scores: {fold['score_quality']}")
            seed_res[held] = fold
        results["seeds"][seed] = seed_res

    summary = {}
    folds_all = [f for s in results["seeds"].values() for f in s.values()]
    for m in windows:
        rows_m = [r for r in per_episode if r["metric"] == m]
        per_seed = [np.mean([r["label"] in ("tp", "tn") for r in rows_m if r["seed"] == s]) for s in args.seeds]
        leads = [r["lead_s"] for r in rows_m if r["lead_s"] != ""]
        f1s = [metrics(np.array([r["label"] for r in rows_m if r["seed"] == s]))["f1"] for s in args.seeds]
        summary[m] = {"test_accuracy_mean_over_seeds": float(np.mean(per_seed)), "test_accuracy_std_over_seeds": float(np.std(per_seed)),
                      "test_f1_mean_over_seeds": float(np.mean(f1s)), "test_f1_std_over_seeds": float(np.std(f1s)),
                      "val_accuracy_mean": float(np.mean([f[m]["val_accuracy"] for f in folds_all])),
                      "val_f1_mean": float(np.mean([f[m]["val_f1"] for f in folds_all])),
                      "median_lead_s": float(np.median(leads)) if leads else None,
                      "alarm_at_or_before_failure": float(np.mean([l >= 0 for l in leads])) if leads else None}
    summary["score_quality_mean_over_folds_and_seeds"] = {
        q: float(np.nanmean([f["score_quality"][q] for f in folds_all])) for q in ("frame_auroc", "early_auroc", "episode_auroc")}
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
