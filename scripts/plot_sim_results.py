"""Paper figure and summary tables for the sim leave-one-task-out (LOTO) runs.

Uses loto_task_table.py's numbers (metrics per seed, mean and sd over seeds; pooled = micro: tp / tn / fp / fn
summed over every held-out episode of every task within a seed, then the metric, then the mean over seeds).

    paper_sim_tasks_v2.pdf/png accuracy and F1 per held-out task at +-PLOT_K s (error bars: sd over seeds), with the
                              pooled result as a separate group; black ticks on the accuracy bars = never-alarm accuracy of each group
    sim_summary.csv           pooled metrics at each --ks tolerance
    sim_tasks_by_k.csv        per-task accuracy and F1 at each --ks tolerance

    third_party/RoboLab/.venv/bin/python scripts/plot_sim_results.py output/detector/sim5_final/seeds54_56 \
        output/detector/sim5_final/seeds57_59 --out output/figures/sim5_final
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from loto_task_table import load, task_table
from paper_layout import fit, page_figure, rect

PAGE_PT, INK_PT = (318.311, 187.129), (7.32, 6.84, 6.96, 9.36)   # v1 page (w, h) and white margins (l, r, t, b) in the paper
METRICS = ["accuracy", "f1", "precision", "recall", "on_time", "balanced", "success_false_alarm", "never_alarm"]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--ks", type=float, nargs="+", default=[0.5, 1, 2, 3])
    ap.add_argument("--plot-k", type=float, default=1.0)
    ap.add_argument("--data", type=Path, help="default: the runs' --data")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a, tasks, seeds, E, rows = load(args.runs, args.data)
    T = {k: task_table(a, tasks, seeds, E, rows, k)[0] for k in sorted(set(args.ks) | {args.plot_k})}

    summary = [{"k": k, "seeds": len(seeds), "episodes": t[-1]["episodes"], "successes": t[-1]["successes"],
                "failures": t[-1]["failures"], **{f"{m}{s}": t[-1][m + s] for m in METRICS for s in ("", "_sd")}}
               for k, t in T.items() if k in args.ks]
    write_csv(args.out / "sim_summary.csv", summary)
    write_csv(args.out / "sim_tasks_by_k.csv", [{"k": k, "task": r["task"], **{f"{m}{s}": r[m + s] for m in
                                                ("accuracy", "f1", "balanced", "never_alarm") for s in ("", "_sd")}}
                                               for k, t in T.items() if k in args.ks for r in t])
    print(f"{len(seeds)} seeds, {summary[0]['episodes']} episodes; pooled (micro) over held-out tasks:")
    for r in summary:
        print(f"  k {r['k']:g}: " + "  ".join(f"{m} {r[m]:.3f}" for m in METRICS))

    # per-task accuracy and F1, pooled as a separate group after a gap
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif"],   # Liberation Serif: Times New Roman metrics
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})   # Times-style math; embed TrueType, not Type 3
    t = T[args.plot_k]
    n = len(t) - 1                                  # tasks; t[-1] is the pooled row
    x = np.r_[np.arange(n), n + 0.4]
    w = 0.36
    fig, ax = page_figure(PAGE_PT)
    for j, (m, name, col) in enumerate((("accuracy", "Accuracy", "tab:blue"), ("f1", "F1", "tab:orange"))):
        ax.bar(x + (j - 0.5) * w, [r[m] for r in t], w, yerr=[r[m + "_sd"] for r in t], color=col, label=name,
               error_kw={"lw": 0.8, "capsize": 1.5})
    ax.hlines([r["never_alarm"] for r in t], x - w, x, color="k", lw=1.2, label="Never-Alert (Baseline) Accuracy")   # over the accuracy bar only
    ax.axvline(n - 0.3, ymax=0.84, color="0.6", lw=0.8, ls=":")   # stops below the legend
    ax.set_xticks(x)
    ax.set_xticklabels([r["task"] for r in t[:-1]] + ["Pooled"], rotation=20, ha="right", rotation_mode="anchor")
    ax.get_xticklabels()[-1].set_weight("bold")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_ylabel("Score")
    ax.set_title(f"Held-Out Task Performance ($ϵ = {args.plot_k:g}$ s)", fontsize=11, pad=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", ncol=3, frameon=False, handlelength=1.2, columnspacing=0.8, fontsize=9.1,
              borderaxespad=0.1)   # printed the size of the real-figure legends; close to the top, clear of the 1.00 line
    fit(fig, lambda *e: ax.set_position(rect(PAGE_PT, *e)), PAGE_PT, INK_PT)
    for ext in ("pdf", "png"):
        plt.savefig(args.out / f"paper_sim_tasks_v2.{ext}", dpi=300)
    plt.close()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
