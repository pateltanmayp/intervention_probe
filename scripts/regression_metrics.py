"""Early-warning metrics of any train_detector.py run, from its held-out scores (test_scores.npz).

True time to failure (TTF) per row: (f - step) / 15 s, capped at T, for rows of failed episodes up to f;
T for every row of a success. Rows after f and rows within --near-miss-mask s of a near miss are left
out (as in training). The score is a risk (higher = failure sooner) for every target; for --target
regression it is 1 - clip(pred, 0, T) / T, so the predicted TTF is T * (1 - score) and T is the run's cap.
Reported per seed, then averaged:
    rank metrics (any target), on failure rows with TTF < T:
        Spearman correlation of risk with -TTF, and the mean score in bins of true TTF
        phase-matched AUROC: rows lo..hi s before a failure vs rows of successes lo..hi s before their end
            (the successful placement), ranked by risk (0.5 = no early signal)
        success rows: mean score
    regression runs only: MAE and bias (mean prediction - truth) on those failure rows, MAE in the TTF
        bins, MAE on success rows and their share predicted below 2 s and 5 s, MAE per task

    third_party/RoboLab/.venv/bin/python scripts/regression_metrics.py output/detector/<run> --data data/dataset.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

FPS = 15
BINS = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10)]
PHASE = [(0, 1), (1, 2), (2, 3), (3, 5)]


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def auroc(pos, neg):
    """P(score of a random pos > score of a random neg), ties counted half."""
    r = np.empty(len(pos) + len(neg))
    allv = np.r_[pos, neg]
    order = np.argsort(allv, kind="stable")
    r[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):          # average ranks of ties
        t = allv == v
        if t.sum() > 1:
            r[t] = r[t].mean()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cap", type=float, default=10.0, help="T for non-regression runs (s)")
    p.add_argument("--near-miss-mask", type=float, default=1.0)
    args = p.parse_args()
    res = json.load(open(args.run / "results.json"))
    regression = res["args"]["target"] == "regression"
    if regression:
        assert len(res["args"]["ttf_max"]) == 1, "needs a fixed cap (one --ttf-max value)"
    T = res["args"]["ttf_max"][0] if regression else args.cap
    d = np.load(args.data)
    episodes, ep, step = json.loads(str(d["episodes"])), d["episode"], d["step"]
    z = np.load(args.run / "test_scores.npz")
    f_row = np.array([-1 if e["failure_step"] is None else e["failure_step"] for e in episodes])[ep]
    task = np.array([e["task"] for e in episodes])[ep]
    end_row = np.array([e["steps"] for e in episodes])[ep]
    masked = np.zeros(len(ep), bool)
    for i, e in enumerate(episodes):
        r = np.flatnonzero(ep == i)
        for s in e["near_miss_steps"]:
            masked[r] |= np.abs(step[r] - s) <= args.near_miss_mask * FPS
    fail = f_row >= 0
    truth = np.where(fail, np.clip((f_row - step) / FPS, 0, T), T)
    ttf, tts = (f_row - step) / FPS, (end_row - step) / FPS
    per_seed = []
    for risk in z["scores"]:
        ok = ~np.isnan(risk) & ~masked & (~fail | (step <= f_row))
        fr, sr = ok & fail & (truth < T), ok & ~fail
        m = {"failure_rows": int(fr.sum()), "success_rows": int(sr.sum()),
             "spearman": float(np.corrcoef(rank(risk[fr]), rank(-truth[fr]))[0, 1]),
             "success_mean_score": float(risk[sr].mean()),
             "phase_matched_auroc": {f"{lo}-{hi}s": auroc(risk[ok & fail & (ttf >= lo) & (ttf < hi)],
                                                          risk[ok & ~fail & (tts >= lo) & (tts < hi)]) for lo, hi in PHASE}}
        bins = [fr & (truth >= lo) & (truth < hi) for lo, hi in BINS]
        m["bin_mean_score"] = {f"{lo}-{hi}s": float(risk[b].mean()) for (lo, hi), b in zip(BINS, bins)}
        if regression:
            pred = T * (1 - risk)
            e = np.abs(pred - truth)
            m.update({"failure_mae": float(e[fr].mean()), "failure_bias": float((pred - truth)[fr].mean()),
                      "bin_mae": {f"{lo}-{hi}s": float(e[b].mean()) for (lo, hi), b in zip(BINS, bins)},
                      "bin_mean_pred": {f"{lo}-{hi}s": float(pred[b].mean()) for (lo, hi), b in zip(BINS, bins)},
                      "success_mae": float(e[sr].mean()),
                      "success_below_2s": float((pred[sr] < 2).mean()), "success_below_5s": float((pred[sr] < 5).mean()),
                      "task_failure_mae": {t: float(e[fr & (task == t)].mean()) for t in sorted(set(task[fr]))}})
        per_seed.append(m)
    mean = lambda k, sub=None: float(np.mean([s[k] if sub is None else s[k][sub] for s in per_seed]))
    out = {"target": res["args"]["target"], "cap_s": T, "seeds": res["args"]["seeds"], "per_seed": per_seed,
           "mean": {k: ({sk: mean(k, sk) for sk in v} if isinstance(v, dict) else mean(k)) for k, v in per_seed[0].items()}}
    json.dump(out, open(args.run / "regression_metrics.json", "w"), indent=1)
    m = out["mean"]
    print(f"{args.run}: target {out['target']}, cap {T} s, mean of {len(per_seed)} seeds")
    print(f"  failure rows (TTF < {T} s, n={m['failure_rows']:.0f}): Spearman {m['spearman']:.3f}"
          + (f", MAE {m['failure_mae']:.2f} s, bias {m['failure_bias']:+.2f} s" if regression else ""))
    print("  phase-matched AUROC: " + "  ".join(f"{k} {v:.3f}" for k, v in m["phase_matched_auroc"].items()))
    print("  mean score by true TTF: " + "  ".join(f"{k} {v:.3f}" for k, v in m["bin_mean_score"].items())
          + f"  | successes {m['success_mean_score']:.3f}")
    if regression:
        print("  by true TTF: " + "  ".join(f"{k} MAE {m['bin_mae'][k]:.2f} (pred {m['bin_mean_pred'][k]:.2f})" for k in m["bin_mae"]))
        print(f"  success rows (n={m['success_rows']:.0f}): MAE {m['success_mae']:.2f} s, "
              f"predicted < 2 s {m['success_below_2s']:.3f}, < 5 s {m['success_below_5s']:.3f}")
        print("  per task failure MAE: " + "  ".join(f"{t[:7]} {v:.2f}" for t, v in m["task_failure_mae"].items()))


if __name__ == "__main__":
    main()
