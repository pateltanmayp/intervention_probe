#!/usr/bin/env python3
"""Deterministic gripper-DAMPED validation-calibrated HiddenMLP evaluation.

No model is trained.  Instead of masking scores outside the active-3s gripper
gates (the ``-inf`` hard gate of the active_3s baseline), out-of-gate scores
are multiplied by a dampening ratio ``p``: ``p=0`` reproduces masking exactly
(for any threshold > 0) and ``p=1`` reproduces the ungated full-video
pipeline.  Two protocols are reported:

1. Global p sweep — for every ``p`` on a fixed grid, the standard per-fold
   validation threshold sweep is run and the frozen thresholds are applied to
   the held-out tasks.  Each row is an honest validation-calibrated result for
   that fixed ``p``.
2. Joint selection (headline) — per fold, ``(theta, p)`` are selected jointly
   on gated validation episodes, frozen, and applied to the held-out task.

Ties in the joint selection prefer smaller ``p`` (closer to masking) and then
the lower threshold, matching the constant-threshold pipeline's convention.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    EXPECTED_CURVES_HASH,
    build_gated_folds,
    gate_summary,
)
from intervention_mlp.Model.run_hidden_val_calibrated_repro import (
    OBJECTIVES,
    PARITY_K,
    PARITY_OBJECTIVE,
    evaluate_frozen,
    plot_confusion,
)
from intervention_mlp.Utility.gripper_activity import (
    gate_episode_curve,
    run_internal_assertions,
    times_in_intervals,
)
from intervention_mlp.Utility.online_calibration import (
    EpisodeCurve,
    counts_to_metrics,
    fp_subtype,
    grid_accuracy,
    grid_counts,
    grid_f1,
    stack_episode_grid,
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
    / "experiments/HiddenMLP/online_fine_tuning/"
    "online_calibrated_1frame_soft/score_curves.pt"
)
DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
DEFAULT_MASKING = (
    REPO_ROOT / "experiments/HiddenMLP/val_calibrated_1frame_soft_gripper_active_3s"
)
DEFAULT_UNGATED = REPO_ROOT / "experiments/HiddenMLP/val_calibrated_1frame_soft"
DEFAULT_ADDITIVE = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/val_calibrated_1frame_soft_gripper_damped_active_3s"
)
P_GRID = tuple(round(0.05 * i, 2) for i in range(21))

Fold = tuple[str, list[EpisodeCurve], list[EpisodeCurve]]


def dampen_episode_curve(
    curve: EpisodeCurve,
    intervals: Sequence[tuple[float, float]],
    p: float,
) -> EpisodeCurve:
    """Scale out-of-gate scores by ``p`` instead of disabling them."""
    mask = times_in_intervals(curve.times + curve.window_sec, intervals)
    scores = np.where(mask, curve.scores, curve.scores * float(p))
    return EpisodeCurve(
        name=curve.name,
        times=curve.times.copy(),
        scores=scores,
        human_first_sec=curve.human_first_sec,
        window_sec=curve.window_sec,
        task=curve.task,
    )


def dampen_folds(
    folds: Sequence[Fold],
    gates: dict[str, list[tuple[float, float]]],
    p: float,
) -> list[Fold]:
    return [
        (
            label,
            [dampen_episode_curve(curve, gates[curve.name], p) for curve in val],
            [dampen_episode_curve(curve, gates[curve.name], p) for curve in test],
        )
        for label, val, test in folds
    ]


def joint_select(
    val_by_p: dict[float, list[EpisodeCurve]],
    thresholds: np.ndarray,
    *,
    k: float,
    objective: str,
) -> dict[str, Any]:
    """Best (theta, p) on validation; ties prefer smaller p then lower theta."""
    best: dict[str, Any] | None = None
    best_key: tuple[float, float, float] | None = None
    for p in P_GRID:
        model_times, human_times = stack_episode_grid(val_by_p[p], thresholds)
        counts = grid_counts(model_times, human_times, k=k)
        acc = grid_accuracy(counts)
        f1 = grid_f1(counts)
        obj = acc if objective == "accuracy" else f1
        for index, theta in enumerate(thresholds):
            key = (float(obj[index]), -float(p), -float(theta))
            if best_key is None or key > best_key:
                best_key = key
                best = {
                    "p": float(p),
                    "threshold": float(theta),
                    "validation_metrics": {
                        "accuracy": float(acc[index]),
                        "f1": float(f1[index]),
                    },
                    "val_score": float(obj[index]),
                }
    assert best is not None
    return best


def evaluate_joint(
    folds: Sequence[Fold],
    gates: dict[str, list[tuple[float, float]]],
    val_by_fold_p: dict[str, dict[float, list[EpisodeCurve]]],
    test_by_fold_p: dict[str, dict[float, list[EpisodeCurve]]],
    thresholds: np.ndarray,
    *,
    k: float,
    objective: str,
) -> dict[str, Any]:
    pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pooled_fp = {
        "tp": 0,
        "fn": 0,
        "tn": 0,
        "fp_no_human": 0,
        "fp_early": 0,
        "fp_late": 0,
    }
    per_task: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    out_of_gate_detections = 0
    for label, val, test in folds:
        assert {ep.name for ep in val}.isdisjoint({ep.name for ep in test})
        best = joint_select(val_by_fold_p[label], thresholds, k=k, objective=objective)
        p, theta = best["p"], best["threshold"]
        damped_test = test_by_fold_p[label][p]
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        subtypes = {key: 0 for key in pooled_fp}
        fold_out_of_gate = 0
        for episode in damped_test:
            model_t = episode.first_positive(theta)
            subtype = fp_subtype(human_t=episode.human_first_sec, model_t=model_t, k=k)
            cell = "fp" if subtype.startswith("fp") else subtype
            counts[cell] += 1
            subtypes[subtype] += 1
            intervals = gates[episode.name]
            in_gate = (
                None
                if model_t is None
                else bool(times_in_intervals(np.asarray([model_t]), intervals)[0])
            )
            if in_gate is False:
                fold_out_of_gate += 1
            episodes.append(
                {
                    "episode": episode.name,
                    "fold": label,
                    "task": episode.task,
                    "gating": "damped",
                    "dampening_p": p,
                    "threshold": theta,
                    "human_first_sec": episode.human_first_sec,
                    "model_first_sec": model_t,
                    "detection_in_gate": in_gate,
                    "gate_intervals_sec": [[a, b] for a, b in intervals],
                    "label": cell.upper(),
                    "subtype": subtype,
                    "correct": cell in ("tp", "tn"),
                }
            )
        out_of_gate_detections += fold_out_of_gate
        for key in pooled:
            pooled[key] += counts[key]
        for key in pooled_fp:
            pooled_fp[key] += subtypes[key]
        per_task.append(
            {
                "fold": label,
                "task": int(label.removeprefix("task")),
                "num_episodes": len(test),
                "dampening_p": p,
                "threshold": theta,
                "validation_metrics": best["validation_metrics"],
                "val_score_at_selection": best["val_score"],
                "out_of_gate_detections": fold_out_of_gate,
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
        "parameters": {
            row["fold"]: {"threshold": row["threshold"], "p": row["dampening_p"]}
            for row in per_task
        },
        "out_of_gate_detections": out_of_gate_detections,
        "episodes": episodes,
    }


def internal_assertions(
    folds: Sequence[Fold],
    gates: dict[str, list[tuple[float, float]]],
) -> dict[str, Any]:
    checked = 0
    # Synthetic: out-of-gate score 0.9 damped by p=0.5 crosses 0.4 but not 0.5.
    synthetic = EpisodeCurve(
        name="damp_check",
        times=np.asarray([0.0, 1.0, 2.0, 3.0]),
        scores=np.asarray([0.9, 0.1, 0.2, 0.6]),
        human_first_sec=None,
    )
    intervals = [(2.0, 3.0)]
    damped = dampen_episode_curve(synthetic, intervals, 0.5)
    assert list(damped.scores) == [0.45, 0.05, 0.2, 0.6]
    assert damped.first_positive(0.4) == 0.0
    assert damped.first_positive(0.5) == 3.0
    # p=0 with a positive threshold reproduces the -inf masked gate.
    masked = gate_episode_curve(synthetic, intervals)
    zero = dampen_episode_curve(synthetic, intervals, 0.0)
    for threshold in (0.1, 0.3, 0.6, 0.7, 1.0):
        assert zero.first_positive(threshold) == masked.first_positive(threshold)
    checked += 7

    grid = np.round(np.arange(0.02, 1.0 + 1e-9, 0.02), 6)
    for label, val, test in folds:
        for episode in (*val, *test):
            eps_intervals = gates[episode.name]
            masked = gate_episode_curve(episode, eps_intervals)
            zero = dampen_episode_curve(episode, eps_intervals, 0.0)
            identity = dampen_episode_curve(episode, eps_intervals, 1.0)
            for threshold in grid:
                thr = float(threshold)
                assert zero.first_positive(thr) == masked.first_positive(thr)
                assert identity.first_positive(thr) == episode.first_positive(thr)
                checked += 2
    return {
        "passed": True,
        "p0_equals_masking_for_positive_thresholds": True,
        "p1_equals_ungated_curves": True,
        "queries": checked,
    }


def endpoint_check(
    p_rows: dict[str, dict[str, Any]],
    reference: dict[str, Any],
    *,
    name: str,
) -> dict[str, Any]:
    """Every stored k/objective combo must match the reference experiment."""
    combos = 0
    for key, row in p_rows.items():
        ref = reference["results"][key]
        for field in ("TP", "FP", "FN", "TN"):
            assert int(row["pooled"][field]) == int(ref["pooled"][field]), (
                f"{name} {key} {field}: {row['pooled'][field]} != {ref['pooled'][field]}"
            )
        assert row["thresholds"] == ref["thresholds"], f"{name} {key} thresholds differ"
        combos += 1
    return {"passed": True, "reference": name, "combos_compared": combos}


def plot_p_sweep(
    sweep_rows: list[dict[str, Any]],
    headline: dict[str, Any],
    masking: dict[str, Any],
    path: Path,
) -> None:
    ps = [row["p"] for row in sweep_rows]
    acc = [row["combos"][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]["pooled"]["accuracy"] for row in sweep_rows]
    f1 = [row["combos"][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]["pooled"]["f1"] for row in sweep_rows]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(ps, acc, marker="o", markersize=4, label="accuracy (fixed p, val-calibrated θ)")
    ax.plot(ps, f1, marker="s", markersize=4, label="F1 (fixed p, val-calibrated θ)")
    ax.axhline(
        masking["accuracy"],
        color="C0",
        linestyle="--",
        alpha=0.6,
        label=f"masking baseline accuracy = {masking['accuracy']:.4f}",
    )
    ax.axhline(
        masking["f1"],
        color="C1",
        linestyle="--",
        alpha=0.6,
        label=f"masking baseline F1 = {masking['f1']:.4f}",
    )
    ax.axhline(
        headline["accuracy"],
        color="C2",
        linestyle=":",
        alpha=0.9,
        label=f"joint (θ,p) selection accuracy = {headline['accuracy']:.4f}",
    )
    best_index = int(np.argmax(acc))
    ax.annotate(
        f"best fixed p={ps[best_index]:g}\nacc={acc[best_index]:.4f}",
        (ps[best_index], acc[best_index]),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=8,
    )
    ax.set_xlabel("dampening ratio p (out-of-gate score multiplier)")
    ax.set_ylabel("pooled held-out metric (k=±1s, accuracy objective)")
    ax.set_title("Out-of-gate dampening sweep: p=0 is masking, p=1 is ungated")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def write_per_task(out: Path, primary: dict[str, Any]) -> None:
    rows = [
        {
            "task": row["task"],
            "n": row["n"],
            "threshold": row["threshold"],
            "p": row["dampening_p"],
            "TP": row["TP"],
            "FP": row["FP"],
            "FN": row["FN"],
            "TN": row["TN"],
            "accuracy": row["accuracy"],
            "precision": row["precision"],
            "recall": row["recall"],
            "F1": row["f1"],
        }
        for row in primary["per_task"]
    ]
    write_json_stable(out / "per_task_accuracy_f1.json", rows)
    with (out / "per_task_accuracy_f1.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_readme(core: dict[str, Any], command: str) -> str:
    headline = core["headline"]
    comparison = core["masking_baseline_comparison"]
    sweep = core["p_sweep"]["rows"]
    key = f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"
    table = "\n".join(
        f"| {row['p']:.2f} | {row['combos'][key]['pooled']['accuracy']:.4f} "
        f"| {row['combos'][key]['pooled']['f1']:.4f} |"
        for row in sweep
    )
    params = "\n".join(
        f"- {fold}: theta={v['threshold']:.2f}, p={v['p']:.2f}"
        for fold, v in headline["parameters"].items()
    )
    return f"""# HiddenMLP gripper-DAMPED gate (active-3s intervals, constant threshold)

Deterministic evaluation of the frozen 1-frame soft-label HiddenMLP curves.
Instead of masking scores outside the epsilon=0.005, tail=3.0 s gripper gates,
out-of-gate scores are multiplied by a dampening ratio `p`. `p=0` reproduces
masking exactly (for thresholds > 0) and `p=1` reproduces the ungated
full-video pipeline; both endpoints are asserted against the stored baseline
experiments.

## Reproduce

```bash
{command}
```

## Global p sweep (k=±1s, validation accuracy objective)

Each row is an honest result: per fold, the constant threshold is swept on
damped validation episodes at that fixed `p`, frozen, and applied held-out.

| p | accuracy | F1 |
|---|---|---|
{table}

## Headline: joint (theta, p) validation selection (k=±1s, accuracy objective)

Per fold, `(theta, p)` are selected jointly on validation; ties prefer smaller
`p`, then the lower threshold.

TP={headline['TP']}, FP={headline['FP']}, FN={headline['FN']}, TN={headline['TN']},
accuracy={headline['accuracy']:.10f}, F1={headline['f1']:.10f}.

Compared with the masking baseline (`{comparison['baseline_dir']}`):
accuracy delta={comparison['deltas']['accuracy']:+.10f},
F1 delta={comparison['deltas']['f1']:+.10f}.

## Selected fold parameters

{params}

`results.json` contains the full sweep for k=.5/1/2 and both objectives, the
joint-selection results, per-episode diagnostics (including whether each
detection fell inside a gate), and endpoint equivalence checks.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--masking-dir", type=Path, default=DEFAULT_MASKING)
    parser.add_argument("--ungated-dir", type=Path, default=DEFAULT_UNGATED)
    parser.add_argument("--additive-dir", type=Path, default=DEFAULT_ADDITIVE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--ks", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--thr-step", type=float, default=0.02)
    parser.add_argument("--expect-curves-sha256", default=EXPECTED_CURVES_HASH)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.epsilon != 0.005 or args.tail_sec != 3.0:
        raise ValueError("this experiment requires epsilon=0.005 and tail-sec=3.0")
    run_internal_assertions()
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)
    cache = torch.load(args.curves, weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    if curves_hash != args.expect_curves_sha256:
        raise ValueError(f"score curve hash mismatch: {curves_hash}")
    folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    # Gates are built exactly as in the masking baseline; the gated curves it
    # returns are unused here — only the intervals and hashed log manifest are.
    _, gates, log_inputs = build_gated_folds(
        folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    assertions = internal_assertions(folds, gates)

    damped_by_p = {p: dampen_folds(folds, gates, p) for p in P_GRID}
    val_by_fold_p = {
        label: {p: damped_by_p[p][i][1] for p in P_GRID}
        for i, (label, _, _) in enumerate(folds)
    }
    test_by_fold_p = {
        label: {p: damped_by_p[p][i][2] for p in P_GRID}
        for i, (label, _, _) in enumerate(folds)
    }

    # Protocol 1 — honest fixed-p rows across the whole grid.
    sweep_rows: list[dict[str, Any]] = []
    primary_key = f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"
    for p in P_GRID:
        combos: dict[str, Any] = {}
        for k in args.ks:
            for objective in OBJECTIVES:
                result = evaluate_frozen(
                    damped_by_p[p], thresholds, k=k, objective=objective
                )
                key = f"k{k:g}_{objective}"
                combos[key] = {
                    "pooled": result["pooled"],
                    "thresholds": result["thresholds"],
                }
                if key == primary_key:
                    combos[key]["per_task"] = result["per_task"]
        sweep_rows.append({"p": p, "combos": combos})
        pooled = combos[primary_key]["pooled"]
        print(
            f"p={p:.2f}: acc={pooled['accuracy']:.6f} f1={pooled['f1']:.6f} "
            f"TP={pooled['TP']} FP={pooled['FP']} FN={pooled['FN']} TN={pooled['TN']}"
        )

    # Protocol 2 — joint (theta, p) validation selection.
    joint_results: dict[str, Any] = {}
    for k in args.ks:
        for objective in OBJECTIVES:
            key = f"k{k:g}_{objective}"
            joint_results[key] = evaluate_joint(
                folds,
                gates,
                val_by_fold_p,
                test_by_fold_p,
                thresholds,
                k=k,
                objective=objective,
            )
            pooled = joint_results[key]["pooled"]
            print(
                f"joint {key}: acc={pooled['accuracy']:.6f} f1={pooled['f1']:.6f} "
                f"TP={pooled['TP']} FP={pooled['FP']} FN={pooled['FN']} TN={pooled['TN']}"
            )
    primary = joint_results[primary_key]

    masking_path = args.masking_dir / "results.json"
    masking = json.loads(masking_path.read_text(encoding="utf-8"))
    ungated_path = args.ungated_dir / "results.json"
    ungated = json.loads(ungated_path.read_text(encoding="utf-8"))
    additive_path = args.additive_dir / "results.json"
    additive_headline = json.loads(additive_path.read_text(encoding="utf-8"))["headline"]
    p0_check = endpoint_check(
        sweep_rows[0]["combos"], masking, name="masking (active_3s, p=0)"
    )
    p1_check = endpoint_check(
        {
            key: {k2: v for k2, v in combo.items() if k2 != "per_task"}
            for key, combo in sweep_rows[-1]["combos"].items()
        },
        ungated,
        name="ungated full-video (p=1)",
    )
    masking_headline = masking["headline"]
    comparison = {
        "protocol": (
            "same frozen curves and active_3s gates; masking replaced by "
            "out-of-gate score dampening; k=±1s, validation accuracy objective"
        ),
        "baseline_dir": str(args.masking_dir),
        "baseline_results_sha256": sha256_file(masking_path),
        "masking": {
            key: value
            for key, value in masking_headline.items()
            if key != "thresholds"
        },
        "damped_joint_selection": primary["pooled"],
        "deltas": {
            metric: float(primary["pooled"][metric]) - float(masking_headline[metric])
            for metric in ("accuracy", "precision", "recall", "f1")
        },
        "count_deltas": {
            field: int(primary["pooled"][field]) - int(masking_headline[field])
            for field in ("TP", "FP", "FN", "TN")
        },
    }
    key = primary_key
    best_fixed = max(
        sweep_rows, key=lambda row: float(row["combos"][key]["pooled"]["accuracy"])
    )
    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_val_calibrated_gripper_damped "
        f"--output-dir {args.output_dir}"
    )
    core = {
        "protocol": {
            "method": (
                "out-of-gate score dampening (soft gate) with validation-"
                "calibrated constant thresholds"
            ),
            "dampening_rule": (
                "scores at timestamps inside a gate interval are unchanged; "
                "scores outside all intervals are multiplied by p"
            ),
            "p_grid": list(P_GRID),
            "endpoints": {
                "p0": "masking (out-of-gate scores can only trigger at threshold 0)",
                "p1": "ungated full-video pipeline",
            },
            "protocol_1": (
                "global p sweep: per fixed p, per-fold validation threshold "
                "sweep, frozen, held-out evaluation (honest per row)"
            ),
            "protocol_2_headline": (
                "joint (theta, p) selection on validation per fold; ties prefer "
                "smaller p then lower theta"
            ),
            "detection": "earliest timestamp t with damped_score(t) >= theta",
            "human_timestamps": "full-video",
            "gate": {
                "epsilon_m": args.epsilon,
                "tail_sec": args.tail_sec,
                "sampling_fps": args.steps_per_sec,
                "interval_semantics": (
                    "opens at qualifying movement and refreshes through 3 seconds "
                    "after latest change; inclusive"
                ),
            },
            "threshold_grid": {
                "start": 0.0,
                "stop": 1.0,
                "step": args.thr_step,
                "n": len(thresholds),
            },
            "tolerances_k_sec": list(args.ks),
            "objectives": list(OBJECTIVES),
        },
        "inputs": {
            "masking_baseline_dir": str(args.masking_dir),
            "ungated_baseline_dir": str(args.ungated_dir),
            "additive_exponential_dir": str(args.additive_dir),
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": sha256_file(args.curves),
            "model_config": cache.get("config"),
            "window_sec": cache.get("window_sec"),
            "source_log_dir": str(args.source_dir),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": hash_json_obj(log_inputs),
            "num_folds": len(folds),
            "num_heldout_episodes": sum(len(test) for _, _, test in folds),
            "num_validation_episodes": sum(len(val) for _, val, _ in folds),
        },
        "gate_summary": gate_summary(folds, gates),
        "checks": {
            "internal_gate_assertions": "passed",
            "dampening_assertions": assertions,
            "p0_matches_masking_baseline": p0_check,
            "p1_matches_ungated_baseline": p1_check,
            "held_out_used_in_search": False,
        },
        "headline": {
            "k": PARITY_K,
            "objective": PARITY_OBJECTIVE,
            "method": "joint (theta, p) validation selection",
            **primary["pooled"],
            "parameters": primary["parameters"],
            "out_of_gate_detections": primary["out_of_gate_detections"],
        },
        "best_fixed_p_diagnostic": {
            "note": (
                "best fixed-p row selected by HELD-OUT accuracy; test-informed, "
                "for diagnosis only — the honest headline is the joint selection"
            ),
            "p": best_fixed["p"],
            "pooled": best_fixed["combos"][key]["pooled"],
        },
        "masking_baseline_comparison": comparison,
        "additive_exponential_reference": {
            "dir": str(args.additive_dir),
            "results_sha256": sha256_file(additive_path),
            "headline": {
                k2: v for k2, v in additive_headline.items() if k2 != "parameters"
            },
        },
        "p_sweep": {"p_grid": list(P_GRID), "rows": sweep_rows},
        "joint_results": {
            key2: {
                field: value for field, value in result.items() if field != "episodes"
            }
            for key2, result in joint_results.items()
        },
        "per_episode": {
            primary_key: primary["episodes"],
        },
        "episode_gates": {
            name: [[a, b] for a, b in intervals]
            for name, intervals in sorted(gates.items())
        },
    }
    core_hash = hash_json_obj(core)
    out: Path = args.output_dir
    if args.verify:
        prior = json.loads((out / "results.json").read_text(encoding="utf-8"))
        prior_hash = hash_json_obj({k2: v for k2, v in prior.items() if k2 != "_meta"})
        print(f"verify: {'MATCH' if prior_hash == core_hash else 'DIFFER'} ({core_hash})")
        return 0 if prior_hash == core_hash else 3
    out.mkdir(parents=True, exist_ok=True)
    core["_meta"] = {"content_sha256": core_hash}
    results_hash = write_json_stable(out / "results.json", core)
    write_per_task(out, primary)
    manifest = {
        "experiment": "hidden_mlp_gripper_damped_active_3s",
        "reproduce": {
            "command": command,
            "verify": f"{command} --verify",
        },
        "inputs": core["inputs"],
        "outputs": {
            "results.json": results_hash,
            "results_content_sha256_excluding_meta": core_hash,
            "per_task_accuracy_f1.csv": sha256_file(out / "per_task_accuracy_f1.csv"),
            "per_task_accuracy_f1.json": sha256_file(out / "per_task_accuracy_f1.json"),
        },
        "checks": core["checks"],
        "environment": env_fingerprint(),
        "determinism_notes": [
            "No training and no random optimizer are used.",
            "The p grid, threshold grid, and tie-breaking are ordered deterministically.",
            "The score curves, baseline results, and every source log are content-hashed.",
            "The p=0 and p=1 endpoints are asserted equal to the stored masking and ungated experiments.",
        ],
    }
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_stable(out / "repro_manifest.json", manifest)
    (out / "README.md").write_text(render_readme(core, command), encoding="utf-8")
    plot_p_sweep(
        sweep_rows,
        core["headline"],
        masking_headline,
        out / "p_sweep.png",
    )
    for k in args.ks:
        result = joint_results[f"k{k:g}_{PARITY_OBJECTIVE}"]
        filename = (
            "episode_confusion_matrix.png"
            if k == PARITY_K
            else f"episode_confusion_matrix_k{k:g}s.png"
        )
        plot_confusion(
            result,
            out / filename,
            title=(
                "Damped gate, joint (θ, p) validation selection "
                f"(k=±{k:g}s, objective=accuracy)"
            ),
        )
    print(f"Wrote artifacts -> {out}")
    print(f"results content sha256: {core_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
