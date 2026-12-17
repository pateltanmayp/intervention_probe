"""Plots of a train_detector.py run's held-out alarms (per_episode.csv, test_scores.npz) on the real-robot cup data.

Episode outcome at tolerance k (train_detector.outcomes): the first alarm a of a failed episode is on time if
|a - t_int| <= k; a success is correct with no alarm. tp = on-time failure, tn = quiet success, fn = failure with
no alarm, fp = any other alarm (in a success, or a mistimed alarm in a failure).
These are intervention_probe's definitions (Utility/online_calibration.py counts_to_metrics), which
train_detector.py copies:
    accuracy  (tp + tn) / episodes
    precision tp / (tp + fp)   (on-time alarms / episodes with an alarm)
    recall    tp / (tp + fn)   (a mistimed alarm in a failure is an fp, so it is not in this denominator)
    F1        2 tp / (2 tp + fp + fn) = harmonic mean of that precision and recall
Also plotted:
    on-time   tp / failures    (a failure whose first alarm is mistimed counts as missed)
    balanced  (tn / successes + tp / failures) / 2
Every metric is computed per seed and averaged; bands are the min-max over seeds. Alarms can only happen at policy
calls (0.6 s apart on the real robot) and the labels mostly fall on call boundaries too, so the metrics move in
steps of about 0.6 s of tolerance.

  metrics_vs_tolerance.png   the metrics for k = 0.5 ... 3 s: left, thresholds re-tuned for each k on validation
                             (the run needs --ks with that grid); right, the k = 1 s alarms graded at each k.
  failure_outcomes.png       where the first alarm of each failure falls (k = 1 s alarms), at each tolerance:
                             on time, early, late but before the failure, after the failure, none; and the
                             share of successes with a false alarm.
  alarm_timeline.png         every failure (first seed), aligned at the failure (release over the wrong plate):
                             t_int and the first alarm, sorted by the label's lead time.
  lead_cdf.png               share of failures warned at least x s before the failure (k = 1 s alarms, all
                             seeds), next to the same curve for t_int (an alarm exactly at t_int).
  paper_accuracy_f1_v2.pdf/png, paper_failure_outcomes_v2.pdf/png, paper_numbers.csv
                             accuracy and F1, and the failure-alarm breakdown, at k = 0.5, 1, ..., 3 s with the
                             threshold tuned for each k (single-column size).
  score_aligned.png          mean held-out score around t_int and t_fail in failures, and around the release
                             of successes (the same phase), median and quartiles over episodes.

    third_party/RoboLab/.venv/bin/python scripts/plot_real_metrics.py output/detector/real_cup3/nonear_ks \
        output/detector/real_cup3/nonear_ks_s2 --data data/real_cup3_nonear.npz \
        --labels labels/cup_in_plate_plates_farther_apart_full_nonear.json --out output/figures/real_cup3_nonear
"""
import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

FPS = 15
warnings.filterwarnings("ignore", "All-NaN slice")   # score_aligned: times past every episode's end
GRID = np.round(np.arange(0.5, 3.01, 0.25), 2)
PAPER_K = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def paper_axes(page, left, right, top, bottom):
    """Figure of a fixed page size (w, h in pt) with one axes whose edges are at fixed pt from the page's top-left
    corner, so neither the page size nor the layout depends on the fonts (the paper crops these pages)."""
    fig = plt.figure(figsize=(page[0] / 72, page[1] / 72))
    ax = fig.add_axes([left / page[0], 1 - bottom / page[1], (right - left) / page[0], (bottom - top) / page[1]])
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def rates(alarm, f, k):
    """Metrics of one seed's episodes; alarm / f in steps (-1 = none / success)."""
    fail, has_a = f >= 0, alarm >= 0
    tp = (fail & has_a & (np.abs(alarm - f) <= round(k * FPS))).sum()
    tn = (~fail & ~has_a).sum()
    fn = (fail & ~has_a).sum()
    fp = len(f) - tp - tn - fn
    return {"accuracy": (tp + tn) / len(f), "F1": 2 * tp / max(2 * tp + fp + fn, 1), "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "on-time": tp / fail.sum(), "balanced": (tn / (~fail).sum() + tp / fail.sum()) / 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="for the release time of successes")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = np.load(args.data)
    E = json.loads(str(d["episodes"]))
    t_fail = {e["run"]: e["failure_step"] for e in E if e["outcome"] == "failure"}
    rows = [dict(r, seed=f"{run.name}/{r['seed']}") for run in args.runs for r in csv.DictReader(open(run / "per_episode.csv"))]
    seeds = sorted({r["seed"] for r in rows})

    def alarms(metric):   # seed -> (runs, alarm steps, t_int steps)
        out = {}
        for s in seeds:
            x = [r for r in rows if r["seed"] == s and r["metric"] == metric]
            out[s] = ([r["run"] for r in x], np.array([int(r["alarm_step"]) for r in x]), np.array([int(r["failure_step"]) for r in x]))
        return out

    k1 = alarms("k1")
    never = np.mean(next(iter(k1.values()))[2] < 0)
    have = [k for k in GRID if any(r["metric"] == f"k{k:g}" for r in rows)]
    names = ["accuracy", "F1", "precision", "recall", "on-time", "balanced"]

    # 1. metrics vs tolerance
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, title, ks, src in ((axs[0], "threshold re-tuned for each tolerance", have, lambda k: alarms(f"k{k:g}")),
                               (axs[1], "fixed alarms (threshold tuned for 1 s)", list(GRID), lambda k: k1)):
        M = {n: [] for n in names}
        for k in ks:
            per = [rates(a, f, k) for _, a, f in src(k).values()]
            for n in names:
                M[n].append([p[n] for p in per])
        for n in names:
            v = np.array(M[n])
            ax.plot(ks, v.mean(1), marker="o", ms=3, label=n)
            ax.fill_between(ks, v.min(1), v.max(1), alpha=0.2)
        ax.axhline(never, color="k", ls="--", lw=1, label="never-alarm accuracy")
        ax.axvline(1, color="0.7", lw=0.8)
        ax.set_xlabel("tolerance k (s): alarm within +-k of t_int")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("held-out score")
    axs[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out / "metrics_vs_tolerance.png", dpi=150)
    plt.close()
    with open(args.out / "metrics_vs_tolerance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["thresholds", "k"] + names)
        for mode, ks, src in (("retuned", have, lambda k: alarms(f"k{k:g}")), ("fixed_k1", list(GRID), lambda k: k1)):
            for k in ks:
                per = [rates(a, f, k) for _, a, f in src(k).values()]
                w.writerow([mode, k] + [round(float(np.mean([p[n] for p in per])), 4) for n in names])

    # 2. where each failure's first alarm falls (k = 1 s alarms)
    cats = ["on time", "early (> k before t_int)", "late, before failure", "after failure", "no alarm"]
    cols = ["tab:green", "tab:orange", "gold", "tab:red", "k"]

    def outcome_shares(src, ks):
        """Share of failures per category at each tolerance k (alarms src(k)), mean over seeds."""
        share = {c: [] for c in cats}
        for k in ks:
            per = {c: [] for c in cats}
            for runs, a, f in src(k).values():
                m = f >= 0
                tf = np.array([t_fail[r] for r, ok in zip(runs, m) if ok])
                a, f = a[m], f[m]
                on = (a >= 0) & (np.abs(a - f) <= round(k * FPS))
                per[cats[0]].append(on.mean())
                per[cats[1]].append(((a >= 0) & (a < f - round(k * FPS))).mean())
                per[cats[2]].append((~on & (a > f) & (a <= tf)).mean())
                per[cats[3]].append((a > tf).mean() - (on & (a > tf)).mean())
                per[cats[4]].append((a < 0).mean())
            for c in cats:
                share[c].append(np.mean(per[c]))
        return share

    share = outcome_shares(lambda k: k1, GRID)
    fa = np.mean([(a[f < 0] >= 0).mean() for _, a, f in k1.values()])
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(GRID))
    for c, col in zip(cats, cols):
        ax.bar(GRID, share[c], 0.2, bottom=bottom, color=col, label=c)
        bottom += np.array(share[c])
    ax.set_xlabel("tolerance k (s)")
    ax.set_ylabel("share of failed episodes")
    ax.set_title(f"first alarm of each failure (1 s threshold); successes with a false alarm: {fa:.1%}", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(args.out / "failure_outcomes.png", dpi=150)
    plt.close()

    # 3. timeline of every failure, first seed, aligned at the failure
    runs, a, f = next(iter(k1.values()))
    idx = [i for i in range(len(runs)) if f[i] >= 0]
    tf = np.array([t_fail[runs[i]] for i in idx])
    ti, al = f[idx], a[idx]
    order = np.argsort(tf - ti)
    fig, ax = plt.subplots(figsize=(7, 9))
    for y, j in enumerate(order):
        ax.plot([(ti[j] - tf[j]) / FPS, 0], [y, y], color="0.85", lw=1)
        if al[j] >= 0:
            on = abs(al[j] - ti[j]) <= FPS
            ax.plot((al[j] - tf[j]) / FPS, y, "o", ms=3, color="tab:green" if on else "tab:orange" if al[j] < ti[j] else "tab:red")
    ax.plot((ti[order] - tf[order]) / FPS, np.arange(len(order)), "|", color="b", ms=4, label="t_int (label)")
    ax.plot([], [], "o", color="tab:green", label="first alarm within 1 s of t_int")
    ax.plot([], [], "o", color="tab:orange", label="first alarm > 1 s early")
    ax.plot([], [], "o", color="tab:red", label="first alarm > 1 s late")
    ax.axvline(0, color="r", label="failure (release over pink)")
    ax.set_xlabel("time relative to the failure (s)")
    ax.set_ylabel("failed episodes, sorted by label lead time")
    ax.set_xlim(-10, 3)
    ax.legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.savefig(args.out / "alarm_timeline.png", dpi=150)
    plt.close()

    # 4. warning time before the failure
    xs = np.linspace(0, 8, 161)
    lead, lead_int = [], []
    for runs, a, f in k1.values():
        for r, ai, fi in zip(runs, a, f):
            if fi >= 0:
                lead.append((t_fail[r] - ai) / FPS if ai >= 0 else -np.inf)
                lead_int.append((t_fail[r] - fi) / FPS)
    lead, lead_int = np.array(lead), np.array(lead_int)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, [(lead >= x).mean() for x in xs], label="first alarm")
    ax.plot(xs, [(lead_int >= x).mean() for x in xs], "--", label="t_int (label)")
    ax.set_xlabel("x (s)")
    ax.set_ylabel("share of failures warned >= x s before the failure")
    ax.set_title(f"alarm before the failure: {(lead > 0).mean():.1%}; median warning {np.median(lead[np.isfinite(lead)]):.1f} s "
                 f"(t_int: {np.median(lead_int):.1f} s)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(args.out / "lead_cdf.png", dpi=150)
    plt.close()

    # 5. held-out score around the events (mean over seeds per row)
    sc = np.nanmean(np.concatenate([np.load(run / "test_scores.npz")["scores"] for run in args.runs]), 0)
    ep, step = d["episode"], d["step"]
    L = json.loads(args.labels.read_text())
    rel = np.arange(-8, 3.01, 0.2)

    def aligned(i, at):   # score of episode i interpolated at times rel around step `at`
        r = ep == i
        return np.interp(rel, (step[r] - at) / FPS, sc[r], left=np.nan, right=np.nan)

    curves = {"failures, aligned at t_int": [], "failures, aligned at t_fail": [], "successes, aligned at the release": []}
    for i, e in enumerate(E):
        if e["outcome"] == "failure":
            curves["failures, aligned at t_int"].append(aligned(i, e["intervention_step"]))
            curves["failures, aligned at t_fail"].append(aligned(i, e["failure_step"]))
        else:
            curves["successes, aligned at the release"].append(aligned(i, round(L[e["run"]]["releases"][-1]["t"] * FPS)))
    fig, ax = plt.subplots(figsize=(7, 4))
    for (name, c), col in zip(curves.items(), ("b", "r", "g")):
        c = np.array(c)
        ax.plot(rel, np.nanmedian(c, 0), color=col, label=f"{name} (n={len(c)})")
        ax.fill_between(rel, np.nanpercentile(c, 25, 0), np.nanpercentile(c, 75, 0), color=col, alpha=0.15)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("time relative to the event (s)")
    ax.set_ylabel("held-out detector score")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out / "score_aligned.png", dpi=150)
    plt.close()
    # 6. paper figures: thresholds tuned for each k on validation (the run needs --ks with PAPER_K)
    assert set(PAPER_K) <= set(have), f"the runs need --ks {' '.join(f'{k:g}' for k in PAPER_K)}"
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8, "font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif"],   # Liberation Serif: Times New Roman metrics
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})   # Times-style math; embed TrueType, not Type 3
    tuned = lambda k: alarms(f"k{k:g}")
    # pages and axes as in the paper's v1 figures; the accuracy axes end level with the bar axes beside them
    fig, ax = paper_axes((223.2, 194.4), 46.46, 213.48, 23.64, 126.26)
    for n, col, mk in (("accuracy", "tab:blue", "o"), ("F1", "tab:orange", "s")):
        v = np.array([[rates(a, f, k)[n] for _, a, f in tuned(k).values()] for k in PAPER_K])
        ax.plot(PAPER_K, v.mean(1), marker=mk, ms=4, color=col, label={"accuracy": "Accuracy", "F1": "F1"}[n])
        ax.fill_between(PAPER_K, v.min(1), v.max(1), color=col, alpha=0.2, lw=0)
    ax.axhline(never, color="k", ls="--", lw=1, label="Never-Alert (Baseline) Accuracy")
    ax.set_xticks(PAPER_K)
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    big = 1.1   # title, axis labels and tick labels 1.2x the defaults above (legend unchanged)
    ax.tick_params(labelsize=9 * big)
    ax.set_xlabel("Tolerance $ϵ$ (s)", fontsize=9 * big)
    ax.set_ylabel("Score", fontsize=9 * big)
    ax.set_title("Accuracy and F1 vs. Tolerance", fontsize=12.2, pad=5)   # printed the size of the bar plot title
    ax.grid(alpha=0.3)
    h, l = ax.get_legend_handles_labels()   # sim figure's order, read down the columns like the bar legend, level with it
    ax.legend([h[2], h[0], h[1]], [l[2], l[0], l[1]], loc="upper center", bbox_to_anchor=(0.39, 0), ncol=2,
              frameon=False, columnspacing=0.8, handlelength=1.2, fontsize=10.1,   # printed the size of the bar legend
              bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-26.3, units="points"))
    for ext in ("pdf", "png"):
        plt.savefig(args.out / f"paper_accuracy_f1_v2.{ext}", dpi=300)
    plt.close()
    share = outcome_shares(tuned, PAPER_K)
    nice = ["On Time", "Early", "Late (Before Failure)", "After Failure", "No Alarm"]
    fig, ax = paper_axes((243.261, 182.818), 41.28, 223.44, 21.12, 115.92)
    bottom = np.zeros(len(PAPER_K))
    for c, name, col in zip(cats, nice, cols):
        ax.bar(PAPER_K, share[c], 0.35, bottom=bottom, color=col, label=name)
        bottom += np.array(share[c])
    ax.set_xticks(PAPER_K)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Tolerance $ϵ$ (s)")
    ax.set_ylabel("Fraction of Failures")
    ax.set_title("First Alarm of Each Failure", fontsize=11.2, pad=5)   # printed the size of the sim title
    ax.legend(loc="upper center", bbox_to_anchor=(0.43, 0), ncol=3, frameon=False, fontsize=9.2, columnspacing=0.4,
              handlelength=0.8, handletextpad=0.4,   # tight, to fit the page width
              bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-24.3, units="points"))   # fixed gap below the axes
    for ext in ("pdf", "png"):
        plt.savefig(args.out / f"paper_failure_outcomes_v2.{ext}", dpi=300)
    plt.close()
    with open(args.out / "paper_numbers.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "accuracy", "f1"] + cats)
        for j, k in enumerate(PAPER_K):
            per = [rates(a, f, k) for _, a, f in tuned(k).values()]
            w.writerow([k, round(float(np.mean([p["accuracy"] for p in per])), 4), round(float(np.mean([p["F1"] for p in per])), 4)]
                       + [round(float(share[c][j]), 4) for c in cats])
    print(f"wrote {args.out}: {len(seeds)} seeds, {len(runs)} episodes ({len(idx)} failures); "
          f"tolerances re-tuned: {have}")


if __name__ == "__main__":
    main()
