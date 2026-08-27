#!/usr/bin/env python3
"""Deterministic episode-time exponential-threshold HiddenMLP evaluation.

No model is trained.  The frozen score curves and the exact 3-second gripper
gates from the active_3s baseline are reused.  For each leave-one-task-out fold,
validation episodes alone select ``theta(t) = c + a * exp(-b*t)``; the selected
parameters are then frozen for the held-out task.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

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
    full_gate_sanity,
    gate_summary,
)
from intervention_mlp.Model.run_hidden_val_calibrated_repro import (
    OBJECTIVES,
    PARITY_K,
    PARITY_OBJECTIVE,
    plot_confusion,
)
from intervention_mlp.Utility.gripper_activity import (
    run_internal_assertions,
    times_in_intervals,
)
from intervention_mlp.Utility.online_calibration import (
    EpisodeCurve,
    counts_to_metrics,
    fp_subtype,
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
DEFAULT_BASELINE = (
    REPO_ROOT
    / "experiments/HiddenMLP/val_calibrated_1frame_soft_gripper_active_3s"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold"
)
BROAD_A_STEP = 0.1
BROAD_C_STEP = 0.1
BROAD_B = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
CONSTANT_STEP = 0.02
LOCAL_AC_STEPS = (0.02, 0.01)


def theta_at(times: np.ndarray | float, params: Sequence[float]) -> np.ndarray:
    a, b, c = (float(value) for value in params)
    return c + a * np.exp(-b * np.asarray(times, dtype=np.float64))


def canonical(params: Sequence[float]) -> tuple[float, float, float]:
    a, b, c = (round(float(value), 8) for value in params)
    if a == 0.0:
        b = 0.0
    return a, b, c


def valid_params(params: Sequence[float]) -> bool:
    a, b, c = params
    return a >= 0 and b >= 0 and c >= 0 and a + c <= 1.0 + 1e-10


def broad_candidates() -> list[tuple[float, float, float]]:
    candidates: set[tuple[float, float, float]] = set()
    for c in np.arange(0.0, 1.0 + 1e-9, BROAD_C_STEP):
        for a in np.arange(0.0, 1.0 - c + 1e-9, BROAD_A_STEP):
            for b in BROAD_B:
                params = canonical((a, b, c))
                if valid_params(params):
                    candidates.add(params)
    # Exact baseline scalar threshold grid is explicitly nested.
    for threshold in np.arange(0.0, 1.0 + 1e-9, CONSTANT_STEP):
        candidates.add(canonical((0.0, 0.0, threshold)))
    return sorted(candidates)


def local_candidates(
    center: Sequence[float], step: float
) -> list[tuple[float, float, float]]:
    a0, b0, c0 = center
    ac_offsets = (-2 * step, -step, 0.0, step, 2 * step)
    if b0 == 0.0:
        b_values = (0.0, 0.005, 0.01, 0.02, 0.04)
    else:
        b_values = tuple(min(2.0, b0 * factor) for factor in (0.5, 0.75, 1, 1.5, 2))
    candidates = {
        canonical((a0 + da, b, c0 + dc))
        for da in ac_offsets
        for dc in ac_offsets
        for b in b_values
        if valid_params((a0 + da, b, c0 + dc))
    }
    candidates.add(canonical(center))
    return sorted(candidates)


def model_times_grid(
    episodes: Sequence[EpisodeCurve],
    candidates: Sequence[tuple[float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return earliest crossings (E,C) and candidate mean theta."""
    params = np.asarray(candidates, dtype=np.float64)
    model_times = np.full((len(episodes), len(candidates)), np.nan)
    theta_sum = np.zeros(len(candidates), dtype=np.float64)
    theta_n = 0
    for ep_index, episode in enumerate(episodes):
        ends = episode.times + episode.window_sec
        threshold = (
            params[:, 2, None]
            + params[:, 0, None] * np.exp(-params[:, 1, None] * ends[None, :])
        )
        crossed = episode.scores[None, :] >= threshold
        any_crossed = crossed.any(axis=1)
        first = crossed.argmax(axis=1)
        model_times[ep_index, any_crossed] = ends[first[any_crossed]]
        theta_sum += threshold.sum(axis=1)
        theta_n += len(ends)
    return model_times, theta_sum / max(theta_n, 1)


def candidate_metrics(
    episodes: Sequence[EpisodeCurve],
    candidates: Sequence[tuple[float, float, float]],
    *,
    k: float,
) -> list[dict[str, Any]]:
    model_times, mean_theta = model_times_grid(episodes, candidates)
    human = np.asarray(
        [np.nan if ep.human_first_sec is None else ep.human_first_sec for ep in episodes]
    )
    has_model = ~np.isnan(model_times)
    has_human = ~np.isnan(human)[:, None]
    within = np.abs(model_times - human[:, None]) <= k
    tp = (has_model & has_human & within).sum(axis=0)
    tn = (~has_model & ~has_human).sum(axis=0)
    fp = (has_model & (~has_human | ~within)).sum(axis=0)
    fn = (~has_model & has_human).sum(axis=0)
    rows: list[dict[str, Any]] = []
    for index, params in enumerate(candidates):
        rows.append(
            {
                "params": list(params),
                "mean_theta": float(mean_theta[index]),
                **counts_to_metrics(
                    {
                        "tp": int(tp[index]),
                        "fp": int(fp[index]),
                        "fn": int(fn[index]),
                        "tn": int(tn[index]),
                    }
                ),
            }
        )
    return rows


def select_row(rows: Sequence[dict[str, Any]], objective: str) -> dict[str, Any]:
    other = "f1" if objective == "accuracy" else "accuracy"

    def key(row: dict[str, Any]) -> tuple[float, ...]:
        a, b, c = row["params"]
        return (
            float(row[objective]),
            float(row[other]),
            float(row["mean_theta"]),
            -float(a),
            -float(b),
            -float(c),
        )

    return max(rows, key=key)


def search_params(
    validation: Sequence[EpisodeCurve], *, k: float, objective: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    broad = broad_candidates()
    broad_rows = candidate_metrics(validation, broad, k=k)
    best = select_row(broad_rows, objective)
    stages = [
        {
            "name": "broad",
            "candidate_count": len(broad),
            "selected": best,
        }
    ]
    seen = set(broad)
    for round_index, step in enumerate(LOCAL_AC_STEPS, start=1):
        local = [p for p in local_candidates(best["params"], step) if p not in seen]
        seen.update(local)
        rows = candidate_metrics(validation, local, k=k) if local else []
        best = select_row([best, *rows], objective)
        stages.append(
            {
                "name": f"local_{round_index}",
                "a_c_step": step,
                "new_candidate_count": len(local),
                "selected": best,
            }
        )
    return best, {"total_unique_candidates": len(seen), "stages": stages}


def first_crossing(
    episode: EpisodeCurve, params: Sequence[float]
) -> tuple[float | None, float | None, float | None, int | None]:
    ends = episode.times + episode.window_sec
    thresholds = theta_at(ends, params)
    hits = np.flatnonzero(episode.scores >= thresholds)
    if not len(hits):
        return None, None, None, None
    index = int(hits[0])
    return (
        float(ends[index]),
        float(thresholds[index]),
        float(episode.scores[index]),
        index,
    )


def evaluate(
    folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    gates: dict[str, list[tuple[float, float]]],
    *,
    k: float,
    objective: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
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
    search_records: dict[str, Any] = {}
    for label, validation, test in folds:
        val_names = {ep.name for ep in validation}
        test_names = {ep.name for ep in test}
        assert val_names.isdisjoint(test_names), f"{label}: held-out episode in search set"
        best, search = search_params(validation, k=k, objective=objective)
        params = tuple(best["params"])
        search["validation_episode_count"] = len(validation)
        search["validation_episode_names_sha256"] = hash_json_obj(sorted(val_names))
        search["held_out_episode_count"] = len(test)
        search["held_out_used_in_search"] = False
        search_records[label] = search
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        subtypes = {key: 0 for key in pooled_fp}
        for episode in test:
            model_t, theta_detection, score_detection, hit_index = first_crossing(
                episode, params
            )
            subtype = fp_subtype(
                human_t=episode.human_first_sec, model_t=model_t, k=k
            )
            cell = "fp" if subtype.startswith("fp") else subtype
            counts[cell] += 1
            subtypes[subtype] += 1
            intervals = gates[episode.name]
            if model_t is not None:
                assert bool(times_in_intervals(np.asarray([model_t]), intervals)[0])
                ends = episode.times + episode.window_sec
                enabled = times_in_intervals(ends, intervals)
                assert hit_index is not None and enabled[hit_index]
                thresholds = theta_at(ends, params)
                assert episode.scores[hit_index] >= thresholds[hit_index]
                assert not np.any(
                    enabled[:hit_index]
                    & (episode.scores[:hit_index] >= thresholds[:hit_index])
                )
            episodes.append(
                {
                    "episode": episode.name,
                    "fold": label,
                    "task": episode.task,
                    "threshold_type": "episode_absolute_exponential",
                    "threshold_params": {"a": params[0], "b": params[1], "c": params[2]},
                    "threshold": theta_detection,
                    "theta_at_detection": theta_detection,
                    "score_at_detection": score_detection,
                    "detection_sample_index": hit_index,
                    "human_first_sec": episode.human_first_sec,
                    "model_first_sec": model_t,
                    "gate_intervals_sec": [[a, b] for a, b in intervals],
                    "model_time_inside_gate": model_t is None or True,
                    "earliest_in_gate_crossing_verified": True,
                    "label": cell.upper(),
                    "subtype": subtype,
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
                "task": int(label.removeprefix("task")),
                "num_episodes": len(test),
                "threshold_type": "episode_absolute_exponential",
                "threshold_params": {"a": params[0], "b": params[1], "c": params[2]},
                "mean_validation_theta": best["mean_theta"],
                "val_score_at_threshold": best[objective],
                "validation_metrics": {
                    "accuracy": best["accuracy"],
                    "f1": best["f1"],
                },
                "fp_split": subtypes,
                **counts_to_metrics(counts),
            }
        )
    result = {
        "objective": objective,
        "k": k,
        "pooled": counts_to_metrics(pooled),
        "pooled_fp_split": pooled_fp,
        "per_task": per_task,
        "parameters": {
            row["fold"]: row["threshold_params"] for row in per_task
        },
        "episodes": episodes,
    }
    return result, search_records


def internal_assertions(
    gated_folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
) -> dict[str, Any]:
    times = np.linspace(0.0, 100.0, 1001)
    checked = 0
    for params in ((0, 0, 0), (0.3, 0, 0.4), (0.8, 0.2, 0.2), (0, 1.6, 1)):
        values = theta_at(times, params)
        assert np.all(np.diff(values) <= 1e-14)
        assert np.all((values >= -1e-14) & (values <= 1 + 1e-14))
        checked += 1
    curves = [ep for _, val, test in gated_folds for ep in (*val, *test)]
    for episode in curves:
        for threshold in np.arange(0.0, 1.0 + 1e-9, CONSTANT_STEP):
            exp_time = first_crossing(episode, (0.0, 0.0, threshold))[0]
            assert exp_time == episode.first_positive(float(threshold))
            checked += 1
        # Non-zero a at b=0 must equal scalar a+c.
        assert first_crossing(episode, (0.3, 0.0, 0.4))[0] == episode.first_positive(0.7)
        checked += 1
    return {
        "passed": True,
        "b0_constant_equivalence": True,
        "threshold_non_increasing_and_bounded": True,
        "queries": checked,
    }


def write_per_task(out: Path, primary: dict[str, Any]) -> None:
    rows = []
    for source in primary["per_task"]:
        params = source["threshold_params"]
        rows.append(
            {
                "task": source["task"],
                "n": source["n"],
                "a": params["a"],
                "b": params["b"],
                "c": params["c"],
                "TP": source["TP"],
                "FP": source["FP"],
                "FN": source["FN"],
                "TN": source["TN"],
                "accuracy": source["accuracy"],
                "precision": source["precision"],
                "recall": source["recall"],
                "F1": source["f1"],
            }
        )
    write_json_stable(out / "per_task_accuracy_f1.json", rows)
    with (out / "per_task_accuracy_f1.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_validation(primary: dict[str, Any], path: Path) -> None:
    fig, (ax_curve, ax_metric) = plt.subplots(2, 1, figsize=(11, 8))
    t = np.linspace(0, 45, 500)
    for row in primary["per_task"]:
        p = row["threshold_params"]
        ax_curve.plot(t, theta_at(t, (p["a"], p["b"], p["c"])), label=row["fold"])
    ax_curve.set(xlabel="absolute episode time (s)", ylabel="theta(t)", ylim=(0, 1.02))
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(ncol=5, fontsize=8)
    labels = [row["fold"] for row in primary["per_task"]]
    x = np.arange(len(labels))
    ax_metric.bar(
        x - 0.2,
        [r["validation_metrics"]["accuracy"] for r in primary["per_task"]],
        0.4,
        label="validation accuracy",
    )
    ax_metric.bar(
        x + 0.2,
        [r["validation_metrics"]["f1"] for r in primary["per_task"]],
        0.4,
        label="validation F1",
    )
    ax_metric.set_xticks(x, labels, rotation=30)
    ax_metric.set_ylim(0, 1)
    ax_metric.set_ylabel("episode metric")
    ax_metric.grid(axis="y", alpha=0.25)
    ax_metric.legend()
    fig.suptitle("Validation-selected exponential thresholds (k=±1s, accuracy)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def plot_per_task_metrics(primary: dict[str, Any], path: Path) -> None:
    rows = primary["per_task"]
    labels = [row["fold"] for row in rows]
    acc = [row["accuracy"] for row in rows]
    f1 = [row["f1"] for row in rows]
    pooled = primary["pooled"]
    x = np.arange(len(labels))
    # Aggregates drawn hatched past a divider so they do not read as extra
    # tasks: the unweighted task mean and the episode-pooled headline metrics.
    avg_x = float(len(labels)) + 0.6
    pool_x = avg_x + 1.1
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    groups = [
        ax.bar(x - 0.2, acc, 0.4, label="accuracy"),
        ax.bar(x + 0.2, f1, 0.4, label="F1"),
        ax.bar([avg_x - 0.2], [float(np.mean(acc))], 0.4, color="C0", hatch="//"),
        ax.bar([avg_x + 0.2], [float(np.mean(f1))], 0.4, color="C1", hatch="//"),
        ax.bar([pool_x - 0.2], [float(pooled["accuracy"])], 0.4, color="C0", hatch="//"),
        ax.bar([pool_x + 0.2], [float(pooled["f1"])], 0.4, color="C1", hatch="//"),
    ]
    for bars in groups:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}",
                (bar.get_x() + bar.get_width() / 2, height),
                textcoords="offset points",
                xytext=(0, 2),
                ha="center",
                fontsize=7,
            )
    ax.axvline(len(labels) - 0.1, color="0.4", linewidth=1, linestyle="--")
    ax.set_xticks(
        [*x, avg_x, pool_x],
        [*labels, "task avg", "pooled (episodes)"],
        rotation=30,
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("held-out episode metric")
    ax.set_title("Per-task exponential-threshold metrics (k=±1s, accuracy objective)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def render_readme(core: dict[str, Any], command: str) -> str:
    headline = core["headline"]
    comparison = core["constant_baseline_comparison"]
    params = "\n".join(
        f"- {fold}: a={p['a']:.4g}, b={p['b']:.4g}, c={p['c']:.4g}"
        for fold, p in headline["parameters"].items()
    )
    return f"""# HiddenMLP active-3s exponential threshold

Deterministic post-processing of the exact frozen active_3s score curves; no
retraining. Scores outside the original epsilon=0.005, tail=3.0 second gripper
gates are disabled.

The fold-frozen rule is `theta(t) = c + a*exp(-b*t)`, where `t` is absolute
episode time and never resets at gate boundaries. Each fold searches only its
gated validation episodes. The earliest in-gate score timestamp satisfying
`score >= theta(t)` is the intervention time.

## Reproduce

```bash
{command}
```

## Deterministic search

Broad grid: a,c steps 0.1 subject to a+c<=1; b={list(BROAD_B)}. Exact constant
thresholds 0..1 step 0.02 are included as (a=0,b=0,c=threshold). Two local
refinement rounds use a/c steps 0.02 then 0.01 and deterministic neighboring
decay rates. Ties prioritize the target objective, the other metric, higher
mean validation theta, then ascending (a,b,c).

## Headline (k=±1s, validation accuracy objective)

TP={headline['TP']}, FP={headline['FP']}, FN={headline['FN']}, TN={headline['TN']},
accuracy={headline['accuracy']:.10f}, F1={headline['f1']:.10f}.

Compared with constant active_3s: accuracy delta={comparison['deltas']['accuracy']:+.10f},
F1 delta={comparison['deltas']['f1']:+.10f}.

## Selected fold parameters

{params}

`results.json` contains all k=.5/1/2 accuracy/F1 objectives, search records,
per-episode diagnostics, gates, and direct baseline comparison. Render reviews:

```bash
cd {REPO_ROOT} && python -m intervention_mlp.Utility.render_gated_hidden_reviews --experiment-dir {DEFAULT_OUTPUT} --viewpoint frontview
```
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--ks", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--expect-curves-sha256", default=EXPECTED_CURVES_HASH)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.epsilon != 0.005 or args.tail_sec != 3.0:
        raise ValueError("this experiment requires epsilon=0.005 and tail-sec=3.0")
    run_internal_assertions()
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
    gated_folds, gates, log_inputs = build_gated_folds(
        folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    assertions = internal_assertions(gated_folds)
    results: dict[str, Any] = {}
    searches: dict[str, Any] = {}
    for k in args.ks:
        for objective in OBJECTIVES:
            key = f"k{k:g}_{objective}"
            results[key], searches[key] = evaluate(
                gated_folds, gates, k=k, objective=objective
            )
            pooled = results[key]["pooled"]
            print(
                f"{key}: acc={pooled['accuracy']:.6f} f1={pooled['f1']:.6f} "
                f"TP={pooled['TP']} FP={pooled['FP']} FN={pooled['FN']} TN={pooled['TN']}"
            )
    primary = results[f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
    baseline_path = args.baseline_dir / "results.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_headline = baseline["headline"]
    comparison = {
        "protocol": "same frozen curves, active_3s gates, k=±1s, validation accuracy objective",
        "baseline_dir": str(args.baseline_dir),
        "baseline_results_sha256": sha256_file(baseline_path),
        "constant": baseline_headline,
        "exponential": primary["pooled"],
        "deltas": {
            metric: float(primary["pooled"][metric]) - float(baseline_headline[metric])
            for metric in ("accuracy", "precision", "recall", "f1")
        },
        "count_deltas": {
            field: int(primary["pooled"][field]) - int(baseline_headline[field])
            for field in ("TP", "FP", "FN", "TN")
        },
    }
    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential "
        f"--output-dir {args.output_dir}"
    )
    core = {
        "protocol": {
            "method": "frozen validation-selected episode-absolute exponential threshold",
            "threshold_rule": "theta(t)=c+a*exp(-b*t); t is absolute episode seconds and never resets",
            "constraints": {"a": ">=0", "b": ">=0", "c": ">=0", "a_plus_c": "<=1"},
            "detection": "earliest in-gate score timestamp t with score(t)>=theta(t)",
            "human_timestamps": "full-video",
            "gate": {
                "epsilon_m": args.epsilon,
                "tail_sec": args.tail_sec,
                "sampling_fps": args.steps_per_sec,
                "interval_semantics": "opens at qualifying movement and refreshes through 3 seconds after latest change; inclusive",
                "out_of_gate": "scores set to -infinity and cannot trigger",
            },
            "search": {
                "type": "deterministic broad grid plus two local refinements",
                "broad_a": {"start": 0, "stop": 1, "step": BROAD_A_STEP},
                "broad_c": {"start": 0, "stop": 1, "step": BROAD_C_STEP},
                "broad_b": list(BROAD_B),
                "constant_grid": {"start": 0, "stop": 1, "step": CONSTANT_STEP},
                "local_a_c_steps": list(LOCAL_AC_STEPS),
                "local_b_rule": "at b=0: [0,.005,.01,.02,.04]; otherwise [.5,.75,1,1.5,2] multipliers, clipped at 2",
                "tie_break": "objective, other metric, higher mean validation theta, ascending (a,b,c)",
                "optimizer": "direct non-smooth episode accuracy/F1; no randomness",
            },
            "tolerances_k_sec": list(args.ks),
            "objectives": list(OBJECTIVES),
        },
        "inputs": {
            "exact_baseline_dir": str(args.baseline_dir),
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
            "exponential_assertions": assertions,
            "full_video_gate_equivalence": full_gate_sanity(
                [ep for _, val, test in folds for ep in (*val, *test)],
                np.arange(0.0, 1.0 + 1e-9, CONSTANT_STEP),
            ),
            "held_out_used_in_search": False,
            "all_detections_inside_gate": True,
            "all_detections_satisfy_threshold": True,
            "no_earlier_in_gate_crossing": True,
        },
        "headline": {
            "k": PARITY_K,
            "objective": PARITY_OBJECTIVE,
            **primary["pooled"],
            "parameters": primary["parameters"],
        },
        "constant_baseline_comparison": comparison,
        "results": {
            key: {field: value for field, value in result.items() if field != "episodes"}
            for key, result in results.items()
        },
        "search_records": searches,
        "per_episode": {key: result["episodes"] for key, result in results.items()},
        "episode_gates": {
            name: [[a, b] for a, b in intervals] for name, intervals in sorted(gates.items())
        },
    }
    core_hash = hash_json_obj(core)
    out: Path = args.output_dir
    if args.verify:
        prior = json.loads((out / "results.json").read_text(encoding="utf-8"))
        prior_hash = hash_json_obj({k: v for k, v in prior.items() if k != "_meta"})
        print(f"verify: {'MATCH' if prior_hash == core_hash else 'DIFFER'} ({core_hash})")
        return 0 if prior_hash == core_hash else 3
    out.mkdir(parents=True, exist_ok=True)
    core["_meta"] = {"content_sha256": core_hash}
    results_hash = write_json_stable(out / "results.json", core)
    write_per_task(out, primary)
    manifest = {
        "experiment": "hidden_mlp_active_3s_exponential_threshold",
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
            "Candidate generation, tie-breaking, and local refinement are ordered deterministically.",
            "The score curves, baseline results, and every source log are content-hashed.",
        ],
    }
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_stable(out / "repro_manifest.json", manifest)
    (out / "README.md").write_text(render_readme(core, command), encoding="utf-8")
    write_per_task(out, primary)
    plot_validation(primary, out / "val_threshold_sweep.png")
    plot_per_task_metrics(primary, out / "per_task_metrics.png")
    for k in args.ks:
        result = results[f"k{k:g}_{PARITY_OBJECTIVE}"]
        filename = (
            "episode_confusion_matrix.png"
            if k == PARITY_K
            else f"episode_confusion_matrix_k{k:g}s.png"
        )
        plot_confusion(
            result,
            out / filename,
            title=f"Active-3s exponential threshold (k=±{k:g}s, objective=accuracy)",
        )
    print(f"Wrote artifacts -> {out}")
    print(f"results content sha256: {core_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
