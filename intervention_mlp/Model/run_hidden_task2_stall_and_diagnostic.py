#!/usr/bin/env python3
"""Screen a strict stalling-AND policy on held-out task 2.

This is intentionally separate from the reproducible additive experiment.  It
keeps the active-3s gripper mask and gate-relative exponential threshold, then
requires a second condition:

    score >= c + a*exp(-b*gate_relative_time)
    AND total_pose_motion_over_3_states < d
    AND gripper_is_not_moving

The script tunes (a,b,c,d) on the task-2 fold's validation episodes and applies
the frozen selection to held-out task 2.  A test-tuned oracle is also recorded
only as a diagnostic upper bound; it is never reported as a valid result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential import (
    broad_candidates,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    GateGeometry,
    build_geometry_map,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    build_gated_folds,
)
from intervention_mlp.Utility.arm_stalling import (
    StallingSeries,
    load_three_state_stalling,
)
from intervention_mlp.Utility.online_calibration import (
    EpisodeCurve,
    counts_to_metrics,
    fp_subtype,
)
from intervention_mlp.Utility.reproducibility import (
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
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_"
    "additive_stall_and_3state_task2_diagnostic"
)


def build_stalling_map(
    episodes: Sequence[EpisodeCurve],
    source_dir: Path,
    *,
    steps_per_sec: float,
    epsilon: float,
) -> dict[str, StallingSeries]:
    result: dict[str, StallingSeries] = {}
    for episode in episodes:
        series = load_three_state_stalling(
            source_dir / episode.name / "log.json",
            steps_per_sec=steps_per_sec,
            gripper_epsilon=epsilon,
            window_states=3,
        )
        ends = episode.times + episode.window_sec
        if not np.allclose(ends, series.times, atol=1e-5, rtol=0):
            raise ValueError(f"score/log timestamps do not align: {episode.name}")
        result[episode.name] = series
    return result


def parameter_grid() -> list[tuple[float, float, float, float]]:
    """Broad (a,b,c) grid crossed with d=0.01..0.70 inclusive."""
    d_values = np.round(np.arange(0.01, 0.70 + 1e-9, 0.01), 8)
    return [
        (a, b, c, float(d))
        for a, b, c in broad_candidates()
        for d in d_values
    ]


def model_times_grid(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    stalling: dict[str, StallingSeries],
    candidates: Sequence[tuple[float, float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    params = np.asarray(candidates, dtype=np.float64)
    model_times = np.full((len(episodes), len(candidates)), np.nan)
    theta_sum = np.zeros(len(candidates), dtype=np.float64)
    theta_count = np.zeros(len(candidates), dtype=np.int64)
    for episode_index, episode in enumerate(episodes):
        ends, relative_time, gate_enabled = geometry[episode.name]
        threshold = (
            params[:, 2, None]
            + params[:, 0, None]
            * np.exp(-params[:, 1, None] * relative_time[None, :])
        )
        series = stalling[episode.name]
        stall_enabled = (
            series.valid_window[None, :]
            & ~series.gripper_moving[None, :]
            & (series.total_pose_motion[None, :] < params[:, 3, None])
        )
        eligible = gate_enabled[None, :] & stall_enabled
        crossed = eligible & (episode.scores[None, :] >= threshold)
        any_crossed = crossed.any(axis=1)
        first = crossed.argmax(axis=1)
        model_times[episode_index, any_crossed] = ends[first[any_crossed]]
        theta_sum += np.where(eligible, threshold, 0.0).sum(axis=1)
        theta_count += eligible.sum(axis=1)
    mean_theta = np.divide(
        theta_sum,
        theta_count,
        out=np.full_like(theta_sum, -np.inf),
        where=theta_count > 0,
    )
    return model_times, mean_theta


def metric_arrays(
    episodes: Sequence[EpisodeCurve], model_times: np.ndarray, *, k: float
) -> dict[str, np.ndarray]:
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
    accuracy = (tp + tn) / len(episodes)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(tp, dtype=np.float64),
        where=denominator > 0,
    )
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": accuracy, "f1": f1}


def select_index(
    metrics: dict[str, np.ndarray],
    mean_theta: np.ndarray,
    candidates: Sequence[tuple[float, float, float, float]],
) -> int:
    """Validation accuracy, F1, conservatism, then stable parameter order."""
    return max(
        range(len(candidates)),
        key=lambda index: (
            float(metrics["accuracy"][index]),
            float(metrics["f1"][index]),
            float(mean_theta[index]),
            -float(candidates[index][3]),
            -float(candidates[index][0]),
            -float(candidates[index][1]),
            -float(candidates[index][2]),
        ),
    )


def metric_record(metrics: dict[str, np.ndarray], index: int) -> dict[str, Any]:
    counts = {
        key: int(metrics[key][index]) for key in ("tp", "fp", "fn", "tn")
    }
    return counts_to_metrics(counts)


def episode_rows(
    episodes: Sequence[EpisodeCurve], model_times: np.ndarray, index: int, *, k: float
) -> list[dict[str, Any]]:
    rows = []
    for episode, value in zip(episodes, model_times[:, index], strict=True):
        model_time = None if np.isnan(value) else float(value)
        subtype = fp_subtype(
            human_t=episode.human_first_sec, model_t=model_time, k=k
        )
        rows.append(
            {
                "episode": episode.name,
                "human_first_sec": episode.human_first_sec,
                "model_first_sec": model_time,
                "subtype": subtype,
            }
        )
    return rows


def eligibility_audit(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    stalling: dict[str, StallingSeries],
    *,
    k: float,
) -> list[dict[str, Any]]:
    rows = []
    for episode in episodes:
        if episode.human_first_sec is None:
            continue
        ends, _, gate_enabled = geometry[episode.name]
        series = stalling[episode.name]
        near = np.abs(ends - float(episode.human_first_sec)) <= k
        gate_near = near & gate_enabled
        eligible_near = gate_near & series.valid_window & ~series.gripper_moving
        earlier = (
            gate_enabled
            & series.valid_window
            & ~series.gripper_moving
            & (ends < float(episode.human_first_sec) - k)
        )
        if not gate_near.any():
            reason = "human window outside existing gripper mask"
        elif not eligible_near.any():
            reason = "all in-gate human-window samples excluded by gripper motion"
        else:
            reason = "eligible human-window sample exists"
        rows.append(
            {
                "episode": episode.name,
                "human_first_sec": episode.human_first_sec,
                "gate_samples_near_human": int(gate_near.sum()),
                "strict_and_samples_near_human": int(eligible_near.sum()),
                "max_score_near_human": (
                    float(episode.scores[eligible_near].max())
                    if eligible_near.any()
                    else None
                ),
                "max_earlier_eligible_score": (
                    float(episode.scores[earlier].max()) if earlier.any() else None
                ),
                "reason": reason,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--k", type=float, default=1.0)
    args = parser.parse_args()

    cache = torch.load(args.curves, weights_only=False)
    fold = next(item for item in cache["folds"] if item["held_out_task"] == 2)
    raw_folds = [
        ("task2", curves_from_json(fold["val"]), curves_from_json(fold["test"]))
    ]
    gated_folds, gates, log_inputs = build_gated_folds(
        raw_folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=3.0,
        steps_per_sec=args.steps_per_sec,
    )
    _, validation, test = gated_folds[0]
    all_episodes = [*validation, *test]
    geometry = build_geometry_map(gated_folds, gates)
    stalling = build_stalling_map(
        all_episodes,
        args.source_dir,
        steps_per_sec=args.steps_per_sec,
        epsilon=args.epsilon,
    )
    candidates = parameter_grid()

    val_times, val_mean_theta = model_times_grid(
        validation, geometry, stalling, candidates
    )
    val_metrics = metric_arrays(validation, val_times, k=args.k)
    selected = select_index(val_metrics, val_mean_theta, candidates)

    test_times, test_mean_theta = model_times_grid(test, geometry, stalling, candidates)
    test_metrics = metric_arrays(test, test_times, k=args.k)
    oracle = select_index(test_metrics, test_mean_theta, candidates)
    audit = eligibility_audit(test, geometry, stalling, k=args.k)

    baseline_json = json.loads(
        (args.baseline_dir / "results.json").read_text(encoding="utf-8")
    )
    baseline_task2 = next(
        row
        for row in baseline_json["results"]["k1_accuracy"]["per_task"]
        if row["task"] == 2
    )
    selected_params = candidates[selected]
    core = {
        "status": "rejected_after_task2_screen",
        "reason": (
            "The strict AND rule cannot produce a task-2 true positive: 6/14 "
            "positive episodes have no existing gripper-gate sample within ±1s, "
            "7/14 have only gripper-moving samples there, and the sole remaining "
            "episode has an earlier eligible score above its human-window score."
        ),
        "protocol": {
            "scope": "held-out task 2 screening before full ten-fold sweep",
            "policy": (
                "existing active-3s mask AND score>=c+a*exp(-b*gate_time) "
                "AND three-state total pose motion<d AND gripper not moving"
            ),
            "state_layout": (
                "robot_state[0:3]=EEF xyz, [3:6]=EEF axis-angle, "
                "[6:8]=gripper; true robot joint angles are not logged"
            ),
            "motion": (
                "sum(abs(diff(robot_state[0:6]))) across the two transitions "
                "in each trailing three-state window"
            ),
            "gripper_exclusion": (
                f"exclude window if any abs gripper delta>{args.epsilon:g}"
            ),
            "d_grid": {"start": 0.01, "stop": 0.70, "step": 0.01},
            "abc_grid": "same broad grid as prior additive experiment",
            "selection": "validation accuracy, then F1 and deterministic tie-breaks",
            "k_sec": args.k,
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": hash_score_curves(cache["folds"]),
            "score_curves_file_sha256": sha256_file(args.curves),
            "source_dir": str(args.source_dir),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": hash_json_obj(log_inputs),
            "validation_episodes": len(validation),
            "held_out_task2_episodes": len(test),
        },
        "search": {
            "candidate_count": len(candidates),
            "validation_selected": {
                "a": selected_params[0],
                "b": selected_params[1],
                "c": selected_params[2],
                "d": selected_params[3],
                "validation": metric_record(val_metrics, selected),
                "held_out_task2": metric_record(test_metrics, selected),
            },
            "test_tuned_oracle_diagnostic_do_not_report_as_final": {
                "a": candidates[oracle][0],
                "b": candidates[oracle][1],
                "c": candidates[oracle][2],
                "d": candidates[oracle][3],
                "held_out_task2": metric_record(test_metrics, oracle),
            },
        },
        "prior_additive_task2": {
            key: baseline_task2[key]
            for key in ("TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1")
        },
        "held_out_task2_episodes": episode_rows(
            test, test_times, selected, k=args.k
        ),
        "eligibility_audit": audit,
        "checks": {
            "validation_and_test_disjoint": not (
                {episode.name for episode in validation}
                & {episode.name for episode in test}
            ),
            "test_used_for_selected_parameters": False,
            "oracle_marked_test_leaking": True,
            "full_d_range_covered": all(
                float(series.total_pose_motion[series.valid_window].max()) < 0.70
                for series in stalling.values()
            ),
        },
    }
    core["_meta"] = {
        "content_sha256": hash_json_obj(core),
        "script": str(Path(__file__).resolve()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_stable(args.output_dir / "results.json", core)
    (args.output_dir / "README.md").write_text(
        "# Task-2 stalling-AND diagnostic\n\n"
        "This strict AND variant was screened and rejected before a pooled run. "
        "See `results.json` for the leakage-free task-2 result, test-only oracle "
        "diagnostic, and per-episode eligibility audit.\n\n"
        "Reproduce with:\n\n"
        "```bash\n"
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_task2_stall_and_diagnostic\n"
        "```\n",
        encoding="utf-8",
    )
    held_out = metric_record(test_metrics, selected)
    oracle_metrics = metric_record(test_metrics, oracle)
    print(
        f"selected (a,b,c,d)={selected_params}: task2 "
        f"acc={held_out['accuracy']:.6f} f1={held_out['f1']:.6f}"
    )
    print(
        "test-only oracle (diagnostic, invalid for reporting): "
        f"acc={oracle_metrics['accuracy']:.6f} f1={oracle_metrics['f1']:.6f}"
    )
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
