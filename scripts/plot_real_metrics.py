"""Real-robot paper figures from train_detector.py runs (per_episode.csv) on the cup data, thresholds tuned for each
tolerance k on validation (the runs need --ks covering PAPER_K):

  paper_accuracy_f1_v2.pdf/png      accuracy and F1 vs k (mean over seeds, band = min-max), never-alert accuracy
  paper_failure_outcomes_v2.pdf/png where each failure's first alarm falls: on time (within +-k of t_int), early,
                                    late but before the failure, after the failure, none
  paper_numbers.csv                 the plotted values

Metrics as train_detector.py: tp = failure with an on-time first alarm, tn = success with no alarm, fn = failure
with no alarm, fp = any other alarm; accuracy (tp + tn) / episodes, F1 2 tp / (2 tp + fp + fn).

    third_party/RoboLab/.venv/bin/python scripts/plot_real_metrics.py output/detector/real_cup3/nonear_ks \
        output/detector/real_cup3/nonear_ks_s2 --data data/real_cup3_nonear.npz --out output/figures/real_cup3_nonear
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

from paper_layout import paper_axes

FPS = 15
PAPER_K = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
CATS = ["on time", "early (> k before t_int)", "late, before failure", "after failure", "no alarm"]
COLS = ["tab:green", "tab:orange", "gold", "tab:red", "k"]


def rates(alarm, f, k):
    """Accuracy and F1 of one seed's episodes; alarm / f in steps (-1 = none / success)."""
    fail, has_a = f >= 0, alarm >= 0
    tp = (fail & has_a & (np.abs(alarm - f) <= round(k * FPS))).sum()
    tn = (~fail & ~has_a).sum()
    fn = (fail & ~has_a).sum()
    fp = len(f) - tp - tn - fn
    return {"accuracy": (tp + tn) / len(f), "F1": 2 * tp / max(2 * tp + fp + fn, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    E = json.loads(str(np.load(args.data)["episodes"]))
    t_fail = {e["run"]: e["failure_step"] for e in E if e["outcome"] == "failure"}
    rows = [dict(r, seed=f"{run.name}/{r['seed']}") for run in args.runs for r in csv.DictReader(open(run / "per_episode.csv"))]
    seeds = sorted({r["seed"] for r in rows})

    def alarms(k):   # seed -> (runs, alarm steps, t_int steps) at tolerance k
        out = {}
        for s in seeds:
            x = [r for r in rows if r["seed"] == s and r["metric"] == f"k{k:g}"]
            out[s] = ([r["run"] for r in x], np.array([int(r["alarm_step"]) for r in x]), np.array([int(r["failure_step"]) for r in x]))
        return out

    assert all(any(r["metric"] == f"k{k:g}" for r in rows) for k in PAPER_K), f"the runs need --ks {PAPER_K}"
    never = np.mean(next(iter(alarms(1).values()))[2] < 0)
    share = {c: [] for c in CATS}   # share of failures per first-alarm category at each k, mean over seeds
    for k in PAPER_K:
        per = {c: [] for c in CATS}
        for runs, a, f in alarms(k).values():
            m = f >= 0
            tf = np.array([t_fail[r] for r, ok in zip(runs, m) if ok])
            a, f = a[m], f[m]
            on = (a >= 0) & (np.abs(a - f) <= round(k * FPS))
            per[CATS[0]].append(on.mean())
            per[CATS[1]].append(((a >= 0) & (a < f - round(k * FPS))).mean())
            per[CATS[2]].append((~on & (a > f) & (a <= tf)).mean())
            per[CATS[3]].append((a > tf).mean() - (on & (a > tf)).mean())
            per[CATS[4]].append((a < 0).mean())
        for c in CATS:
            share[c].append(np.mean(per[c]))

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42})
    # page sizes and axes positions are those of the figures as cropped in the paper; text sizes match at print size
    fig, ax = paper_axes((223.2, 194.4), 46.46, 213.48, 23.64, 126.26)
    for n, col, mk in (("accuracy", "tab:blue", "o"), ("F1", "tab:orange", "s")):
        v = np.array([[rates(a, f, k)[n] for _, a, f in alarms(k).values()] for k in PAPER_K])
        ax.plot(PAPER_K, v.mean(1), marker=mk, ms=4, color=col, label={"accuracy": "Accuracy", "F1": "F1"}[n])
        ax.fill_between(PAPER_K, v.min(1), v.max(1), color=col, alpha=0.2, lw=0)
    ax.axhline(never, color="k", ls="--", lw=1, label="Never-Alert (Baseline) Accuracy")
    ax.set_xticks(PAPER_K)
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=9.9)
    ax.set_xlabel("Tolerance $ϵ$ (s)", fontsize=9.9)
    ax.set_ylabel("Score", fontsize=9.9)
    ax.set_title("Accuracy and F1 vs. Tolerance", fontsize=12.2, pad=5)
    ax.grid(alpha=0.3)
    h, l = ax.get_legend_handles_labels()   # the sim figure's order, read down the columns, level with the bar legend
    ax.legend([h[2], h[0], h[1]], [l[2], l[0], l[1]], loc="upper center", bbox_to_anchor=(0.39, 0), ncol=2,
              frameon=False, columnspacing=0.8, handlelength=1.2, fontsize=10.1,
              bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-26.3, units="points"))
    for ext in ("pdf", "png"):
        plt.savefig(args.out / f"paper_accuracy_f1_v2.{ext}", dpi=300)
    plt.close()

    nice = ["On Time", "Early", "Late (Before Failure)", "After Failure", "No Alarm"]
    fig, ax = paper_axes((243.261, 182.818), 41.28, 223.44, 21.12, 115.92)
    bottom = np.zeros(len(PAPER_K))
    for c, name, col in zip(CATS, nice, COLS):
        ax.bar(PAPER_K, share[c], 0.35, bottom=bottom, color=col, label=name)
        bottom += np.array(share[c])
    ax.set_xticks(PAPER_K)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Tolerance $ϵ$ (s)")
    ax.set_ylabel("Fraction of Failures")
    ax.set_title("First Alarm of Each Failure", fontsize=11.2, pad=5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.43, 0), ncol=3, frameon=False, fontsize=9.2, columnspacing=0.4,
              handlelength=0.8, handletextpad=0.4, bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-24.3, units="points"))
    for ext in ("pdf", "png"):
        plt.savefig(args.out / f"paper_failure_outcomes_v2.{ext}", dpi=300)
    plt.close()

    with open(args.out / "paper_numbers.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "accuracy", "f1"] + CATS)
        for j, k in enumerate(PAPER_K):
            per = [rates(a, f, k) for _, a, f in alarms(k).values()]
            w.writerow([k, round(float(np.mean([p["accuracy"] for p in per])), 4), round(float(np.mean([p["F1"] for p in per])), 4)]
                       + [round(float(share[c][j]), 4) for c in CATS])
    print(f"wrote {args.out}: {len(seeds)} seeds, {sum(e['outcome'] == 'failure' for e in E)} failures of {len(E)} episodes")


if __name__ == "__main__":
    main()
