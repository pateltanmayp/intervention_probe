#!/usr/bin/env python3
"""Validation-calibrated (frozen threshold) evaluation — deterministic rebuild.

This is the reproducible replacement for ``run_hidden_val_calibrated.py``. The
science is unchanged: sweep one threshold per leave-one-task-out fold on that
fold's validation episodes, freeze it, and apply it to the held-out task. What
changes is where the scores come from and what is guaranteed about the output.

Why this exists
---------------
The original script trains 10 fold models and evaluates them in a single
process, so its published numbers cannot be regenerated — the weights were
never saved, and the training path used cuDNN autotuning, TF32, and AMP, none
of which are bit-reproducible. Re-running it produces *different* numbers with
no way to tell drift from noise.

This version treats the per-episode score curves as a **frozen, content-hashed
input artifact** and does zero training. Everything downstream is integer and
float arithmetic over those curves, so the result is bit-exact on any machine,
today or later. ``--verify`` re-runs the computation and diffs the artifacts.

Parity with the online-calibration ``static`` baseline
------------------------------------------------------
``static`` in ``run_hidden_online_calibrated.py`` *is* this protocol — a frozen
validation-swept threshold — so the two must agree exactly, not approximately.
That is enforced two ways:

1. **Shared inputs.** Both read the same ``score_curves.pt``. No retraining, so
   no opportunity for the two experiments to drift onto different models.
2. **Shared code.** The sweep and labeling call ``sweep_static_threshold`` and
   ``fp_subtype`` from ``online_calibration`` — the same functions the online
   run calls. Parity is structural, not a reimplementation that happens to
   agree today and silently diverges after the next edit.

The result is then checked against the online run's recorded ``static`` block
on every count and metric. A mismatch is a hard failure (exit 2), because a
silently-diverged baseline is worse than no baseline.

The warm-start objective must match the online run's ``warm_start_objective``
(``accuracy``) for the numbers to line up. ``f1`` — what the legacy script
used — is also computed and reported, since it is the historically published
variant, but it is not the parity target.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Utility.online_calibration import (
    EpisodeCurve,
    counts_to_metrics,
    fp_subtype,
    grid_accuracy,
    grid_counts,
    grid_f1,
    stack_episode_grid,
    sweep_static_threshold,
)
from intervention_mlp.Utility.reproducibility import (
    PNG_STABLE_METADATA,
    env_fingerprint,
    hash_json_obj,
    hash_score_curves,
    sha256_file,
    write_json_stable,
)

DEFAULT_CURVES = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "online_fine_tuning"
    / "online_calibrated_1frame_soft"
    / "score_curves.pt"
)
DEFAULT_ONLINE_SUMMARY = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "online_fine_tuning"
    / "online_calibrated_1frame_soft"
    / "summary.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "val_calibrated_1frame_soft"
)

# The objective the online run swept its warm start under. Parity only holds
# when this experiment sweeps the same one.
PARITY_OBJECTIVE = "accuracy"
PARITY_K = 1.0

OBJECTIVES = ("accuracy", "f1")


# --------------------------------------------------------------------------- #
# Core evaluation — pure, deterministic, no RNG
# --------------------------------------------------------------------------- #
def evaluate_frozen(
    fold_curves: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    thresholds: np.ndarray,
    *,
    k: float,
    objective: str,
) -> dict[str, Any]:
    """Sweep θ per fold on validation, freeze it, score the held-out task.

    Deterministic by construction: no sampling, no arrival order, no tie-break
    that depends on anything but the threshold grid's fixed ordering.
    """
    pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pooled_fp = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    per_task: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []

    for label, val_curves, test_curves in fold_curves:
        best = sweep_static_threshold(val_curves, thresholds, k=k, objective=objective)
        theta = float(best["threshold"])

        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        subtypes = {
            "tp": 0, "fn": 0, "tn": 0,
            "fp_no_human": 0, "fp_early": 0, "fp_late": 0,
        }
        for ep in test_curves:
            model_t = ep.first_positive(theta)
            sub = fp_subtype(human_t=ep.human_first_sec, model_t=model_t, k=k)
            cell = "fp" if sub.startswith("fp") else sub
            counts[cell] += 1
            subtypes[sub] += 1
            episode_rows.append(
                {
                    "episode": ep.name,
                    "fold": label,
                    "task": ep.task,
                    "threshold": theta,
                    "human_first_sec": ep.human_first_sec,
                    "model_first_sec": model_t,
                    "label": cell.upper(),
                    "subtype": sub,
                    "correct": cell in ("tp", "tn"),
                }
            )

        for key in pooled:
            pooled[key] += counts[key]
        for key in pooled_fp:
            pooled_fp[key] += subtypes[key]

        per_task.append(
            {
                "fold": label,
                "task": int(label.replace("task", "")) if label.startswith("task") else None,
                "num_episodes": len(test_curves),
                "threshold": theta,
                "val_score_at_threshold": float(best[objective]),
                "fp_split": subtypes,
                **counts_to_metrics(counts),
            }
        )

    return {
        "objective": objective,
        "k": k,
        "pooled": counts_to_metrics(pooled),
        "pooled_fp_split": pooled_fp,
        "per_task": per_task,
        "thresholds": {r["fold"]: r["threshold"] for r in per_task},
        "episodes": episode_rows,
    }


def validation_sweep_table(
    fold_curves: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    thresholds: np.ndarray,
    *,
    k: float,
) -> dict[str, dict[str, list[float]]]:
    """Per-fold validation accuracy/F1 across the whole threshold grid (for plots)."""
    table: dict[str, dict[str, list[float]]] = {}
    for label, val_curves, _ in fold_curves:
        model_times, human_times = stack_episode_grid(val_curves, thresholds)
        counts = grid_counts(model_times, human_times, k=k)
        table[label] = {
            "accuracy": [float(v) for v in grid_accuracy(counts)],
            "f1": [float(v) for v in grid_f1(counts)],
        }
    return table


# --------------------------------------------------------------------------- #
# Parity gate against the online-calibration static baseline
# --------------------------------------------------------------------------- #
def check_parity(
    result: dict[str, Any],
    online_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compare this frozen-threshold result to the online run's ``static`` block.

    The online run pools counts over ``arrival_orders`` permutations. Static has
    no order dependence (θ never moves), so those pooled counts are exactly this
    experiment's counts times the permutation count — an exact integer relation,
    checked as such rather than with a tolerance.
    """
    static = online_summary["results"]["static"]
    n_perm = int(
        online_summary.get("protocol", {}).get("arrival_orders")
        or round(static["pooled"]["n"] / max(result["pooled"]["n"], 1))
    )

    mine = result["pooled"]
    theirs = static["pooled"]

    checks: list[dict[str, Any]] = []

    for cell in ("TP", "FP", "FN", "TN", "n"):
        expected = theirs[cell] / n_perm
        checks.append(
            {
                "field": f"count.{cell}",
                "this_run": mine[cell],
                "online_static": expected,
                "match": float(mine[cell]) == float(expected),
            }
        )

    for metric in ("accuracy", "precision", "recall", "f1"):
        delta = abs(float(mine[metric]) - float(theirs[metric]))
        checks.append(
            {
                "field": f"metric.{metric}",
                "this_run": float(mine[metric]),
                "online_static": float(theirs[metric]),
                "abs_delta": delta,
                # Same arithmetic on the same inputs: only float-assoc noise is
                # admissible, so the bar is exactness-modulo-representation.
                "match": delta <= 1e-12,
            }
        )

    for agg, field in (("accuracy_mean", "accuracy"), ("f1_mean", "f1")):
        delta = abs(float(static[agg]) - float(mine[field]))
        checks.append(
            {
                "field": f"aggregate.{agg}",
                "this_run": float(mine[field]),
                "online_static": float(static[agg]),
                "abs_delta": delta,
                "match": delta <= 1e-12,
            }
        )

    # Per-fold agreement, not just the pooled total. Pooled counts can match by
    # cancellation — two folds off by one in opposite directions sum correctly —
    # so the pooled check alone would not catch a genuinely diverged fold.
    per_fold = static.get("per_fold_accuracy") or {}
    if per_fold:
        mine_per_fold = {r["fold"]: float(r["accuracy"]) for r in result["per_task"]}
        for fold in sorted(per_fold):
            delta = abs(float(per_fold[fold]) - mine_per_fold.get(fold, float("nan")))
            checks.append(
                {
                    "field": f"per_fold_accuracy.{fold}",
                    "this_run": mine_per_fold.get(fold),
                    "online_static": float(per_fold[fold]),
                    "abs_delta": delta,
                    "match": delta <= 1e-9,
                }
            )

    warm = online_summary.get("warm_start_thresholds") or {}
    if warm:
        same = {kk: float(vv) for kk, vv in warm.items()} == {
            kk: float(vv) for kk, vv in result["thresholds"].items()
        }
        checks.append(
            {
                "field": "warm_start_thresholds",
                "this_run": result["thresholds"],
                "online_static": warm,
                "match": same,
            }
        )

    failures = [c for c in checks if not c["match"]]
    return {
        "passed": not failures,
        "n_permutations_in_online_run": n_perm,
        "objective": result["objective"],
        "k": result["k"],
        "checks": checks,
        "failures": failures,
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
# Dense per-bar value labels alias badly when scaled down for slides or print;
# 300 keeps them legible. Matches PLOT_DPI in run_hidden_online_calibrated.py.
PLOT_DPI = 300


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=PLOT_DPI, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def plot_confusion(result: dict[str, Any], path: Path, *, title: str) -> None:
    cm = result["pooled"]
    fp_split = result["pooled_fp_split"]
    fp_no_intervention = int(fp_split["fp_no_human"])
    fp_early = int(fp_split["fp_early"])
    fp_late = int(fp_split["fp_late"])
    assert fp_no_intervention + fp_early + fp_late == int(cm["FP"])
    mat = np.array([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1], ["intervene", "no intervention"])
    ax.set_yticks([0, 1], ["intervene", "no intervention"])
    ax.set_xlabel("Model")
    ax.set_ylabel("Ground truth")
    cell_text = {
        (0, 0): f"TP\n{cm['TP']}",
        (0, 1): f"FN\n{cm['FN']}",
        (1, 0): (
            f"FP\n{cm['FP']}\n"
            f"no intervention: {fp_no_intervention}\n"
            f"early: {fp_early}\n"
            f"late: {fp_late}"
        ),
        (1, 1): f"TN\n{cm['TN']}",
    }
    for (i, j), text in cell_text.items():
        ax.text(
            j, i, text, ha="center", va="center",
            # The top-right FN cell uses a light shade in these matrices.
            color="black" if (i, j) == (0, 1) or mat[i, j] <= mat.max() * 0.65 else "white",
            fontsize=11 if (i, j) == (1, 0) else 15, fontweight="bold",
        )
    wrapped_title = "\n".join(textwrap.wrap(title, width=62))
    ax.set_title(
        f"{wrapped_title}\nacc={cm['accuracy']:.4f}  P={cm['precision']:.4f}  "
        f"R={cm['recall']:.4f}  F1={cm['f1']:.4f}"
    )
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, path)


ACC_COLOR = "#4c78a8"
F1_COLOR = "#f58518"


def plot_per_task(
    result: dict[str, Any],
    path: Path,
    *,
    k: float,
    baseline_pooled: dict[str, Any] | None = None,
) -> None:
    """Per-fold accuracy/F1 with episode-pooled current and baseline summaries.

    Summary bars are episode-pooled aggregates, never unweighted task averages.
    """
    rows = result["per_task"]
    labels = [r["fold"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    f1 = [r["f1"] for r in rows]
    thr = [r["threshold"] for r in rows]

    n = len(rows)
    x = np.arange(n, dtype=float)
    x_pooled = n + 0.6  # gap so the aggregate does not read as another fold
    x_baseline = x_pooled + 1.15
    w = 0.38

    fig, ax = plt.subplots(figsize=(13.2, 5.8))

    # Per-fold: solid.
    ax.bar(x - w / 2, acc, w, color=ACC_COLOR, edgecolor="black",
           linewidth=0.6, label="accuracy (per task)")
    ax.bar(x + w / 2, f1, w, color=F1_COLOR, edgecolor="black",
           linewidth=0.6, label="F1 (per task)")

    # Pooled: same hues, hatched and lightened.
    p_acc = float(result["pooled"]["accuracy"])
    p_f1 = float(result["pooled"]["f1"])
    ax.bar(x_pooled - w / 2, p_acc, w, color=ACC_COLOR, edgecolor="black",
           linewidth=1.0, alpha=1.0, hatch="///", zorder=3,
           label=f"accuracy (pooled) = {p_acc:.4f}")
    ax.bar(x_pooled + w / 2, p_f1, w, color=F1_COLOR, edgecolor="black",
           linewidth=1.0, alpha=1.0, hatch="///", zorder=3,
           label=f"F1 (pooled) = {p_f1:.4f}")

    if baseline_pooled is not None:
        b_acc = float(baseline_pooled["accuracy"])
        b_f1 = float(baseline_pooled["f1"])
        ax.bar(x_baseline - w / 2, b_acc, w, color=ACC_COLOR, edgecolor="black",
               linewidth=1.0, alpha=0.3, hatch="///")
        ax.bar(x_baseline + w / 2, b_f1, w, color=F1_COLOR, edgecolor="black",
               linewidth=1.0, alpha=0.3, hatch="///")

    ax.axvline(n - 0.2, color="#999", linestyle="--", linewidth=1.0)

    # A zero-height bar is indistinguishable from missing data, so name it.
    for xi, va, vf in zip(x, acc, f1):
        ax.text(xi - w / 2, va + 0.015, f"{va:.2f}", ha="center", fontsize=7.5)
        if vf > 0:
            ax.text(xi + w / 2, vf + 0.015, f"{vf:.2f}", ha="center", fontsize=7.5)
        else:
            ax.text(xi + w / 2, 0.015, "0.00\n(TP=0)", ha="center", va="bottom",
                    fontsize=7.0, color="#b03030", fontweight="bold")
    # Pooled accuracy and F1 differ by <0.01, so labels stacked at bar height
    # would overlap; stagger them and anchor each outward over its own bar.
    ax.text(x_pooled - w / 2, p_acc + 0.015, f"{p_acc:.4f}", ha="right",
            fontsize=8.0, fontweight="bold", color=ACC_COLOR)
    ax.text(x_pooled + w / 2, p_f1 + 0.075, f"{p_f1:.4f}", ha="left",
            fontsize=8.0, fontweight="bold", color="#b3610f")
    ax.annotate(
        "", xy=(x_pooled + w / 2, p_f1 + 0.005),
        xytext=(x_pooled + w / 2 + 0.10, p_f1 + 0.072),
        arrowprops=dict(arrowstyle="-", color="#b3610f", linewidth=0.8),
    )
    summary_positions = [x_pooled]
    summary_labels = ["CURRENT\nPOOLED"]
    if baseline_pooled is not None:
        ax.text(x_baseline - w / 2, b_acc + 0.015, f"{b_acc:.4f}", ha="right",
                fontsize=8.0, fontweight="bold", color=ACC_COLOR)
        ax.text(x_baseline + w / 2, b_f1 + 0.015, f"{b_f1:.4f}", ha="left",
                fontsize=8.0, fontweight="bold", color="#b3610f")
        delta_pp = 100.0 * (p_acc - b_acc)
        delta_f1_pp = 100.0 * (p_f1 - b_f1)
        ax.text(
            (x_pooled + x_baseline) / 2,
            0.88,
            f"accuracy {delta_pp:+.2f} pp\nF1 {delta_f1_pp:+.2f} pp",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#237a3b" if delta_pp >= 0 else "#b03030",
        )
        summary_positions.append(x_baseline)
        summary_labels.append("ORIGINAL\nBASELINE")

    for xi, t in zip(x, thr):
        ax.text(xi, 1.05, f"θ={t:.2f}", ha="center", fontsize=7.5, color="#444")

    ax.set_xticks(
        list(x) + summary_positions,
        labels + summary_labels, rotation=30, ha="right",
    )
    for tick in ax.get_xticklabels()[-len(summary_positions):]:
        tick.set_fontweight("bold")
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Episode-level score")
    ax.set_title(
        f"Frozen validation-calibrated threshold, leave-one-task-out (k=±{k:g}s)\n"
        f"per-fold θ swept on that fold's validation episodes, objective="
        f"{result['objective']}"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", fontsize=8, ncol=4, framealpha=0.95)
    fig.tight_layout()
    _save(fig, path)


def plot_threshold_sweep(
    table: dict[str, dict[str, list[float]]],
    thresholds: np.ndarray,
    result: dict[str, Any],
    path: Path,
    *,
    k: float,
) -> None:
    objective = result["objective"]
    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    cmap = plt.get_cmap("tab10")
    for i, (label, curves) in enumerate(sorted(table.items())):
        ax.plot(thresholds, curves[objective], linewidth=1.2, alpha=0.75,
                color=cmap(i % 10), label=label)
        chosen = result["thresholds"][label]
        j = int(np.argmin(np.abs(thresholds - chosen)))
        ax.plot([chosen], [curves[objective][j]], marker="o", markersize=6,
                color=cmap(i % 10), markeredgecolor="black", markeredgewidth=0.6)
    ax.set_xlabel("Threshold θ")
    ax.set_ylabel(f"Validation {objective} (k=±{k:g}s)")
    ax.set_title(
        f"Per-fold validation threshold sweep — markers show the frozen θ\n"
        f"θ is chosen on validation only; the held-out task never influences it"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    fig.tight_layout()
    _save(fig, path)


def plot_parity(
    result: dict[str, Any],
    online_summary: dict[str, Any],
    parity: dict[str, Any],
    path: Path,
) -> None:
    """Side-by-side proof that this run and the online ``static`` baseline agree."""
    static = online_summary["results"]["static"]["pooled"]
    mine = result["pooled"]
    metrics = ["accuracy", "precision", "recall", "f1"]
    a = [float(mine[m]) for m in metrics]
    b = [float(static[m]) for m in metrics]

    x = np.arange(len(metrics), dtype=float)
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.bar(x - w / 2, a, w, color="#4c78a8", edgecolor="black", linewidth=0.7,
           label="val-calibrated (this run)")
    ax.bar(x + w / 2, b, w, color="#8c8c8c", edgecolor="black", linewidth=0.7,
           alpha=0.65, hatch="\\\\", label="online-calibration `static`")
    for xi, va, vb in zip(x, a, b):
        ax.text(xi - w / 2, va + 0.012, f"{va:.4f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, vb + 0.012, f"{vb:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x, [m.upper() for m in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(f"Pooled episode-level score (k=±{result['k']:g}s)")
    status = "PASS — exact match" if parity["passed"] else "FAIL — diverged"
    ax.set_title(
        f"Parity check vs online-calibration `static` baseline: {status}\n"
        f"same score curves, same sweep code, objective={result['objective']}"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--curves", type=Path, default=DEFAULT_CURVES,
                   help="Frozen score-curve cache (shared with the online run).")
    p.add_argument("--online-summary", type=Path, default=DEFAULT_ONLINE_SUMMARY,
                   help="Online-calibration summary.json holding the static baseline.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--expect-curves-sha256", type=str, default=None,
                   help="Pin the input curves; abort if the content hash differs.")
    p.add_argument("--verify", action="store_true",
                   help="Recompute and diff against existing artifacts; write nothing.")
    p.add_argument("--allow-parity-failure", action="store_true",
                   help="Report a parity mismatch without failing (diagnosis only).")
    args = p.parse_args()

    out: Path = args.output_dir
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)

    # ---------------- Frozen input ----------------
    if not args.curves.is_file():
        print(f"ERROR: score curves not found: {args.curves}", file=sys.stderr)
        return 2
    cache = torch.load(args.curves, weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    file_hash = sha256_file(args.curves)

    print(f"Score curves      : {args.curves}")
    print(f"  content sha256  : {curves_hash}")
    print(f"  file    sha256  : {file_hash}")

    if args.expect_curves_sha256 and args.expect_curves_sha256 != curves_hash:
        print(
            f"ERROR: curve content hash mismatch.\n"
            f"  expected {args.expect_curves_sha256}\n"
            f"  actual   {curves_hash}\n"
            f"The frozen inputs changed; results are not comparable.",
            file=sys.stderr,
        )
        return 2

    fold_curves = [
        (
            f"task{f['held_out_task']}",
            curves_from_json(f["val"]),
            curves_from_json(f["test"]),
        )
        for f in cache["folds"]
    ]
    n_test = sum(len(t) for _, _, t in fold_curves)
    n_val = sum(len(v) for _, v, _ in fold_curves)
    print(f"Folds             : {len(fold_curves)} "
          f"({n_test} held-out episodes, {n_val} validation episodes)")

    # ---------------- Evaluate ----------------
    results: dict[str, dict[str, Any]] = {}
    for k in args.ks:
        for objective in OBJECTIVES:
            res = evaluate_frozen(fold_curves, thresholds, k=k, objective=objective)
            results[f"k{k:g}_{objective}"] = res
            tag = "  <- parity target" if (
                k == PARITY_K and objective == PARITY_OBJECTIVE
            ) else ""
            pooled = res["pooled"]
            print(
                f"  k=±{k:<4g} objective={objective:<8s} "
                f"acc={pooled['accuracy']:.4f} F1={pooled['f1']:.4f} "
                f"(TP={pooled['TP']} FP={pooled['FP']} "
                f"FN={pooled['FN']} TN={pooled['TN']}){tag}"
            )

    primary = results[f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]

    # ---------------- Parity gate ----------------
    parity: dict[str, Any] = {"passed": None, "reason": "online summary not found"}
    if args.online_summary.is_file():
        online_summary = json.loads(args.online_summary.read_text(encoding="utf-8"))
        parity = check_parity(primary, online_summary)
        if parity["passed"]:
            print(
                f"\nPARITY PASS — matches online-calibration `static` exactly "
                f"({len(parity['checks'])} checks)"
            )
        else:
            print(f"\nPARITY FAIL — {len(parity['failures'])} mismatched field(s):",
                  file=sys.stderr)
            for f in parity["failures"]:
                print(f"    {f['field']}: this={f['this_run']} "
                      f"online={f['online_static']}", file=sys.stderr)
    else:
        online_summary = None
        print(f"\nWARNING: {args.online_summary} not found; parity unchecked.",
              file=sys.stderr)

    # ---------------- Assemble results ----------------
    sweep_tables = {
        f"k{k:g}": validation_sweep_table(fold_curves, thresholds, k=k)
        for k in args.ks
    }

    core = {
        "protocol": {
            "method": "frozen validation-calibrated threshold, leave-one-task-out",
            "threshold_rule": (
                "per fold, θ maximizing the objective over the validation "
                "episodes of that fold; frozen and applied to the held-out task"
            ),
            "scoring": "full video (no post-intervention truncation)",
            "determinism": (
                "no training, no RNG, no arrival order — pure function of the "
                "frozen score curves and the threshold grid"
            ),
            "threshold_grid": {
                "start": 0.0, "stop": 1.0, "step": args.thr_step,
                "n": len(thresholds),
            },
            "tolerances_k_sec": list(args.ks),
            "objectives": list(OBJECTIVES),
            "parity_target": {
                "k": PARITY_K,
                "objective": PARITY_OBJECTIVE,
                "against": "online_calibrated_1frame_soft summary.json results.static",
            },
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": file_hash,
            "model_config": cache.get("config"),
            "window_sec": cache.get("window_sec"),
            "num_folds": len(fold_curves),
            "num_heldout_episodes": n_test,
            "num_validation_episodes": n_val,
        },
        "headline": {
            "k": PARITY_K,
            "objective": PARITY_OBJECTIVE,
            **{kk: vv for kk, vv in primary["pooled"].items()},
            "thresholds": primary["thresholds"],
        },
        "results": {
            key: {kk: vv for kk, vv in res.items() if kk != "episodes"}
            for key, res in results.items()
        },
        "validation_sweeps": sweep_tables,
        "per_episode": {key: res["episodes"] for key, res in results.items()},
    }
    core_hash = hash_json_obj(core)

    # ---------------- Verify mode ----------------
    if args.verify:
        prior_path = out / "results.json"
        if not prior_path.is_file():
            print(f"ERROR: nothing to verify against: {prior_path}", file=sys.stderr)
            return 2
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        prior_hash = hash_json_obj(
            {kk: vv for kk, vv in prior.items() if kk != "_meta"}
        )
        ok = prior_hash == core_hash
        print(f"\nVerify: recomputed={core_hash[:16]}  stored={prior_hash[:16]}  "
              f"{'MATCH' if ok else 'DIFFER'}")
        if not ok:
            return 3
        return 0 if (parity.get("passed") is not False) else 2

    # ---------------- Write artifacts ----------------
    out.mkdir(parents=True, exist_ok=True)
    core["_meta"] = {"content_sha256": core_hash}
    results_hash = write_json_stable(out / "results.json", core)

    manifest = {
        "experiment": "hidden_mlp_val_calibrated_deterministic",
        "reproduce": {
            "command": (
                "python -m intervention_mlp.Model.run_hidden_val_calibrated_repro "
                f"--expect-curves-sha256 {curves_hash}"
            ),
            "verify": (
                "python -m intervention_mlp.Model.run_hidden_val_calibrated_repro "
                "--verify"
            ),
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": file_hash,
            "online_summary": str(args.online_summary),
            "online_summary_sha256": (
                sha256_file(args.online_summary)
                if args.online_summary.is_file() else None
            ),
        },
        "outputs": {
            "results.json": results_hash,
            "results_content_sha256_excluding_meta": core_hash,
        },
        "parity_vs_online_static": parity,
        "environment": env_fingerprint(),
        "determinism_notes": [
            "Evaluation performs no training and draws no random numbers; "
            "given identical input curves it is bit-exact on any machine.",
            "Input curves are pinned by content hash, not by re-derivation — "
            "retraining would produce different weights and is not reproducible.",
            "results.json is written with sorted keys and stable float repr, so "
            "an unchanged result yields a byte-identical file.",
            "Every artifact except generated_utc is byte-stable across runs; "
            "stable_content_sha256 below covers this manifest minus that field.",
        ],
    }
    # Hash before stamping the time, so the digest covers only reproducible
    # content — otherwise the manifest could never confirm its own stability.
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_stable(out / "repro_manifest.json", manifest)

    # ---------------- Plots ----------------
    plot_confusion(
        primary, out / "episode_confusion_matrix.png",
        title=(
            f"Frozen validation-calibrated threshold — pooled held-out "
            f"(k=±{PARITY_K:g}s, objective={PARITY_OBJECTIVE})"
        ),
    )
    plot_per_task(primary, out / "per_task_metrics.png", k=PARITY_K)
    plot_threshold_sweep(
        sweep_tables[f"k{PARITY_K:g}"], thresholds, primary,
        out / "val_threshold_sweep.png", k=PARITY_K,
    )
    if online_summary is not None:
        plot_parity(
            primary, online_summary, parity,
            out / "parity_vs_online_static.png",
        )
    for k in args.ks:
        if k == PARITY_K:
            continue
        plot_confusion(
            results[f"k{k:g}_{PARITY_OBJECTIVE}"],
            out / f"episode_confusion_matrix_k{k:g}s.png",
            title=(
                f"Frozen validation-calibrated threshold — pooled held-out "
                f"(k=±{k:g}s, objective={PARITY_OBJECTIVE})"
            ),
        )

    print(f"\nWrote artifacts -> {out}")
    print(f"  results.json content sha256 : {core_hash}")

    if parity.get("passed") is False and not args.allow_parity_failure:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
