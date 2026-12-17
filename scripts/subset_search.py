"""Leave-one-task-out (LOTO) accuracy / F1 for every subset of tasks x every subset of failure kinds.

A LOTO fold's model depends only on its training tasks T and the failure kinds K kept (validation and the
threshold come from T), so one model per (T, K) serves every subset S = T + {held-out task}. This trains each
(T, K) once (|T| = 1..n-1, every non-empty K) and saves, for every episode of every task outside T, its first
alarm step at the +-k s thresholds. subset_scores.py then scores any S as the pooled held-out episodes of its
folds, as train_detector.py --split loto --tasks S --drop-kinds (kinds not in K) would.

Same model, target and alarm rule as the best setup (train_detector.py --anchor intervention --target interval
--sigma 0.5 --ensemble E): interval target from the intervention to the failure, near misses masked +-1 s,
global z-scoring on the training rows, MLP [1024, 512, 256], 10 epochs, best epoch by validation frame F1,
power-law threshold searched on validation (15% of each training task's successes and failures) for accuracy.
Differences from train_detector.py (for speed): batches are drawn on the GPU and the validation split and seeds
come from (seed, T, K) instead of one stream over the folds, so numbers match it in distribution, not exactly.

    third_party/RoboLab/.venv/bin/python scripts/subset_search.py --data data/dataset_9task216_plus_pp.npz \
        --out output/detector/subsets/search_s42.npz --seed 42
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_detector import FPS, first_alarm, frame_f1, mlp, search

KINDS = ("release", "slip", "wrong_object", "knock")


def fit(X, y, tr, va, hidden, epochs, seed):
    """train_detector.train with GPU-resident batches: BCE with pos_weight, AdamW, cosine, best epoch by val F1."""
    torch.manual_seed(seed)
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    model = mlp(X.shape[1], hidden, 0.5).to(X.device)
    pos = float(ytr.sum())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(ytr) - pos) / max(pos, 1e-6)], device=X.device))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr), device=X.device)
        for i in range(0, len(perm) - 255, 256):   # drop_last
            b = perm[i:i + 256]
            opt.zero_grad(set_to_none=True)
            bce(model(Xtr[b]).squeeze(1), ytr[b]).backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            f1 = frame_f1(torch.cat([model(Xva[i:i + 8192]).squeeze(1) for i in range(0, len(Xva), 8192)]).cpu(), yva.cpu())
        if f1 > best + 1e-5:
            best, state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--ks", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many models (timing)")
    args = ap.parse_args()
    dev = torch.device("cuda")

    d = np.load(args.data)
    E = json.loads(str(d["episodes"]))
    ep, step = d["episode"], d["step"]
    tasks = sorted({e["task"] for e in E})
    use = np.array([e["outcome"] == "success" or (e["outcome"] == "failure" and e["failure_kind"] in KINDS) for e in E])
    keep = use[ep]                                   # only rows of scored episodes go to the GPU
    ep, step = ep[keep], step[keep]
    X = torch.from_numpy(d["X"][keep]).to(dev)
    print(f"{len(ep)} rows x {X.shape[1]} on the GPU, {use.sum()} episodes", flush=True)

    # interval target from the intervention to the failure (train_detector labels() with --anchor intervention)
    f_ep = np.array([e["intervention_step"] if e["outcome"] == "failure" else -1 for e in E])
    end_ep = np.array([e["failure_step"] if e["outcome"] == "failure" else -1 for e in E])
    f_row, end_row = f_ep[ep], np.maximum(f_ep, end_ep)[ep]
    sig = args.sigma * FPS
    dist = np.maximum(f_row - step, 0) + np.maximum(step - end_row, 0)
    y = torch.from_numpy(np.where(f_row >= 0, np.exp(-(dist / sig) ** 2 / 2), 0).astype(np.float32)).to(dev)
    in_time = (f_row < 0) | (step <= end_row + 3 * sig)
    masked = np.zeros(len(ep), bool)
    for i, e in enumerate(E):
        if e["near_miss_steps"]:
            r = ep == i
            for s in e["near_miss_steps"]:
                masked[r] |= np.abs(step[r] - s) <= FPS
    rows_of = {i: np.flatnonzero(ep == i) for i in np.flatnonzero(use)}
    kind_of = np.array([KINDS.index(e["failure_kind"]) if e["outcome"] == "failure" and e["failure_kind"] in KINDS else -1
                        for e in E])
    task_of = np.array([tasks.index(e["task"]) for e in E])

    def curve(i, score):
        r = rows_of[i]
        return {"step": step[r], "score": score[r], "fail": f_ep[i], "enabled": ~masked[r], "rel": (step[r] - step[r][0]) / FPS}

    kind_sets = [K for n in range(1, len(KINDS) + 1) for K in itertools.combinations(range(len(KINDS)), n)]
    train_sets = [T for n in range(1, len(tasks)) for T in itertools.combinations(range(len(tasks)), n)]
    alarm = np.full((len(kind_sets), len(train_sets), len(args.ks), len(E)), -2, np.int16)   # -2 = not scored
    t0, n_done = time.time(), 0
    for ki, K in enumerate(kind_sets):
        in_K = use & ((kind_of < 0) | np.isin(kind_of, K))     # successes + failures of the kept kinds
        for ti, T in enumerate(train_sets):
            pool = np.flatnonzero(in_K & np.isin(task_of, T))
            rng = np.random.default_rng([args.seed, ki, ti])
            val = []
            for t in T:
                for failed in (False, True):
                    g = [i for i in pool if task_of[i] == t and (f_ep[i] >= 0) == failed]
                    rng.shuffle(g)
                    val += g[:round(args.val_frac * len(g))]
            train_eps = np.setdiff1d(pool, val)
            tr = np.isin(ep, train_eps) & in_time & ~masked
            va = np.isin(ep, val) & in_time & ~masked
            mean, std = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6)
            test = np.flatnonzero(in_K & ~np.isin(task_of, T))
            need = np.isin(ep, np.r_[val, test])
            need_t = torch.from_numpy(np.flatnonzero(need)).to(dev)
            score = np.zeros(len(ep), np.float32)
            Xn = (X - mean) / std
            for m in range(args.ensemble):
                model = fit(Xn, y, torch.from_numpy(np.flatnonzero(tr)).to(dev), torch.from_numpy(np.flatnonzero(va)).to(dev),
                            args.hidden, args.epochs, args.seed * 1000 + m + 7919 * (ki * len(train_sets) + ti))
                with torch.no_grad():
                    out = torch.cat([torch.sigmoid(model(Xn[need_t[i:i + 8192]]).squeeze(1)) for i in range(0, len(need_t), 8192)])
                score[need] += out.cpu().numpy() / args.ensemble
            del Xn
            vc = [curve(i, score) for i in val]
            for kk, k in enumerate(args.ks):
                p = search(vc, k)["params"]
                for i in test:
                    alarm[ki, ti, kk, i] = first_alarm(curve(i, score), p)
            n_done += 1
            if n_done % 25 == 0 or n_done == args.limit:
                el = time.time() - t0
                print(f"{n_done}/{len(kind_sets) * len(train_sets)} models, {el / 60:.1f} min, "
                      f"eta {el / n_done * (len(kind_sets) * len(train_sets) - n_done) / 3600:.1f} h", flush=True)
            if n_done == args.limit:
                return
        args.out.parent.mkdir(parents=True, exist_ok=True)   # checkpoint after each kind set
        np.savez(args.out, alarm=alarm, kind_sets=np.array([sum(1 << k for k in K) for K in kind_sets]),
                 train_sets=np.array([sum(1 << t for t in T) for T in train_sets]), ks=np.array(args.ks),
                 tasks=np.array(tasks), kinds=np.array(KINDS), done_kind_sets=ki + 1, fail=f_ep,
                 task_of=task_of, kind_of=kind_of, args=json.dumps({k: str(v) for k, v in vars(args).items()}))


if __name__ == "__main__":
    main()
