"""Score every (task subset S, failure kinds K) from subset_search.py's saved alarms, as LOTO over S.

For each S (>= --min-tasks tasks) and K, the held-out episodes of each task h in S are scored by the model
trained on S - {h} with kinds K, pooled over S: accuracy and F1 at +-k s (correct = alarm within k of the
intervention step, or no alarm in a success), the never-alarm accuracy, and the fewest failures any task in S
has. With several search files (seeds), the alarms of each file are scored and the metrics averaged.

CSV columns (one row per (S, K), sorted by --rank): episode-level tp (first alarm within +-k of t_int),
tn (success, no alarm), fp (any other alarm), fn (failure, no alarm); precision tp/(tp+fp); recall tp/(tp+fn)
as in the paper; on_time tp/failures; success_false_alarm = alarmed successes / successes; balanced =
(tn/successes + tp/failures)/2; never_alarm = successes/episodes; acc_lift = accuracy - never_alarm;
eps_<task> / fails_<task> = held-out episodes / failures of each task (0 = task not in S).

Selection check (--splits N): split each task's episodes into random halves A / B, pick the best (S, K) on A,
read its score on B; the mean A - B gap over N splits is the optimism of picking the best of all combinations.

    third_party/RoboLab/.venv/bin/python scripts/subset_scores.py output/detector/subsets/search_s42.npz \
        output/detector/subsets/search_s43.npz --out output/detector/subsets/all_combinations.csv --rank balanced
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from train_detector import FPS


def counts(alarm, fail, k):
    """tp, tn, fp, fn per episode (one-hot rows), as train_detector.outcomes."""
    has_a, has_f = alarm >= 0, fail >= 0
    near = np.abs(alarm - fail) <= round(k * FPS)
    tp = has_a & has_f & near
    tn = ~has_a & ~has_f
    return np.stack([tp, tn, has_a & ~tp, ~has_a & has_f], 1)   # fp = alarm not tp, fn = no alarm in a failure


def acc_f1(c):
    tp, tn, fp, fn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    return (tp + tn) / np.maximum(c.sum(-1), 1), 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def balanced(c, failed):
    """mean of the success no-alarm rate and the failure on-time rate (c summed per class)."""
    return (c[..., 1] / np.maximum((~failed).sum(), 1) + c[..., 0] / np.maximum(failed.sum(), 1)) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("search", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--min-tasks", type=int, default=3)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--rank", default="mean_acc_f1", choices=["mean_acc_f1", "f1", "accuracy", "balanced", "acc_lift"])
    args = ap.parse_args()
    Z = [np.load(f) for f in args.search]
    z = Z[0]
    A = [x["alarm"] for x in Z]   # load once: NpzFile decompresses the whole array on every access
    tasks, kinds = list(z["tasks"]), list(z["kinds"])
    fail, task_of, kind_of = z["fail"], z["task_of"], z["kind_of"]
    ti_of = {int(m): i for i, m in enumerate(z["train_sets"])}
    kk = list(z["ks"]).index(args.k)
    done = min(int(x["done_kind_sets"]) for x in Z)
    subsets = [S for n in range(args.min_tasks, len(tasks) + 1) for S in itertools.combinations(range(len(tasks)), n)]
    # per (seed, K, task h, train set S - h): count matrix of h's held-out episodes, per episode (for the splits)
    rows, C = [], []      # C[i]: (seeds, episodes, 4) counts of combination i's held-out episodes
    for ki in range(done):
        kmask = int(z["kind_sets"][ki])
        K = [kinds[j] for j in range(len(kinds)) if kmask >> j & 1]
        for S in subsets:
            eps, per_seed = [], []
            for h in S:
                ti = ti_of[sum(1 << t for t in S if t != h)]
                e = np.flatnonzero((A[0][ki, ti, kk] > -2) & (task_of == h))
                eps.append((ti, e))
            ep_all = np.concatenate([e for _, e in eps])
            per_seed = np.stack([np.concatenate([counts(a[ki, ti, kk, e].astype(int), fail[e], args.k) for ti, e in eps])
                                 for a in A])
            C.append(per_seed)
            c = per_seed.sum(1).astype(float)          # (seeds, 4) pooled tp, tn, fp, fn
            acc, f1 = acc_f1(c)
            bal = balanced(c, fail[ep_all] >= 0)
            nf = [int((fail[e] >= 0).sum()) for _, e in eps]
            ns = len(ep_all) - sum(nf)
            tp, tn, fp, fn = c.T
            rows.append({"tasks": " ".join(tasks[t] for t in S), "n_tasks": len(S), "kinds": " ".join(K),
                         **{f"uses_{kd}": int(kd in K) for kd in kinds},
                         "episodes": len(ep_all), "successes": ns, "failures": sum(nf), "min_task_failures": min(nf),
                         "never_alarm": float(np.mean(fail[ep_all] < 0)),
                         "accuracy": float(acc.mean()), "f1": float(f1.mean()),
                         "precision": float(np.mean(tp / np.maximum(tp + fp, 1))),
                         "recall": float(np.mean(tp / np.maximum(tp + fn, 1))),          # paper: alarmed failures not on time are fp, not fn
                         "on_time": float(np.mean(tp / max(sum(nf), 1))),               # failures alarmed within +-k
                         "success_false_alarm": float(np.mean(1 - tn / max(ns, 1))),
                         "balanced": float(bal.mean()), "mean_acc_f1": float((acc.mean() + f1.mean()) / 2),
                         "acc_lift": float(acc.mean() - np.mean(fail[ep_all] < 0)),
                         "tp": float(tp.mean()), "tn": float(tn.mean()), "fp": float(fp.mean()), "fn": float(fn.mean()),
                         **{f"accuracy_seed{j}": float(a) for j, a in enumerate(acc)},
                         **{f"f1_seed{j}": float(a) for j, a in enumerate(f1)},
                         **{f"eps_{t}": 0 for t in tasks}, **{f"fails_{t}": 0 for t in tasks},   # tasks not in S: 0
                         **{f"eps_{tasks[h]}": len(e) for h, (_, e) in zip(S, eps)},
                         **{f"fails_{tasks[h]}": int((fail[e] >= 0).sum()) for h, (_, e) in zip(S, eps)},
                         "_eps": ep_all})
    print(f"{len(rows)} combinations ({done} kind sets x {len(subsets)} task subsets), {len(Z)} seed file(s)")

    # selection optimism: pick the best on half A of each task's episodes, score it on half B
    rng = np.random.default_rng(0)
    gaps, picks, sa_best, sb_best = [], [], [], []
    for _ in range(args.splits):
        half = rng.random(len(fail)) < 0.5
        sa, sb = [], []
        for r, c in zip(rows, C):
            a = half[r["_eps"]]
            for part, out in ((a, sa), (~a, sb)):
                cs = c[:, part].sum(1).astype(float)
                ac, f = acc_f1(cs)
                b = balanced(cs, fail[r["_eps"][part]] >= 0)
                out.append({"mean_acc_f1": (ac.mean() + f.mean()) / 2, "f1": f.mean(), "accuracy": ac.mean(), "balanced": b.mean(),
                            "acc_lift": ac.mean() - np.mean(fail[r["_eps"][part]] < 0)}[args.rank])
        best = int(np.argmax(sa))
        gaps.append(sa[best] - sb[best]); sa_best.append(sa[best]); sb_best.append(sb[best])
        picks.append(best)
    print(f"best on A scores {np.mean(sa_best):.3f} on A, {np.mean(sb_best):.3f} on B")
    print(f"selection optimism of the best ({args.rank}), over {args.splits} half splits: "
          f"mean gap A - B {np.mean(gaps):+.3f} (sd {np.std(gaps):.3f}); "
          f"{len(set(picks))} distinct picks")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in rows[0] if k != "_eps"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(sorted(({k: r[k] for k in keys} for r in rows), key=lambda r: -r[args.rank]))
    rs = sorted(rows, key=lambda r: -r[args.rank])
    fmt = lambda r: (f"  acc {r['accuracy']:.3f} F1 {r['f1']:.3f} bal {r['balanced']:.3f} never {r['never_alarm']:.3f} eps {r['episodes']} "
                     f"fails {r['failures']} (min/task {r['min_task_failures']}) | {r['kinds']} | {r['tasks']}")
    print("top 15 overall:")
    for r in rs[:15]:
        print(fmt(r))
    print("best per number of tasks:")
    for n in range(args.min_tasks, len(tasks) + 1):
        print(n, fmt(next(r for r in rs if r["n_tasks"] == n)))
    print("best per kind set (all 9 tasks):")
    for r in rs:
        if r["n_tasks"] == len(tasks):
            print(fmt(r))


if __name__ == "__main__":
    main()
