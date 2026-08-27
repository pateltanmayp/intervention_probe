#!/usr/bin/env python3
"""Screen the corrected regional score-or-stalling policy on held-out task 2.

Inside the active-3s gripper mask, this uses the existing gate-relative
exponential intervention-score policy. Outside the mask, intervention scores
are ignored and a trailing three-state low-motion detector is used instead.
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
from intervention_mlp.Model.run_hidden_task2_stall_and_diagnostic import (
    build_stalling_map,
    episode_rows,
    metric_arrays,
    metric_record,
    select_index,
)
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
from intervention_mlp.Utility.arm_stalling import StallingSeries
from intervention_mlp.Utility.online_calibration import EpisodeCurve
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
    "additive_regional_stall_3state_task2_diagnostic"
)


def parameter_grid() -> list[tuple[float, float, float, float]]:
    d_values = np.round(np.arange(0.0, 0.70 + 1e-9, 0.01), 8)
    return [
        (a, b, c, float(d))
        for a, b, c in broad_candidates()
        for d in d_values
    ]


def regional_model_times_grid(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    stalling: dict[str, StallingSeries],
    candidates: Sequence[tuple[float, float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Earliest hit from score policy inside or stalling policy outside."""
    params = np.asarray(candidates, dtype=np.float64)
    model_times = np.full((len(episodes), len(candidates)), np.nan)
    theta_sum = np.zeros(len(candidates), dtype=np.float64)
    theta_count = 0
    for episode_index, episode in enumerate(episodes):
        ends, relative_time, inside = geometry[episode.name]
        threshold = (
            params[:, 2, None]
            + params[:, 0, None]
            * np.exp(-params[:, 1, None] * relative_time[None, :])
        )
        inside_score_hit = inside[None, :] & (
            episode.scores[None, :] >= threshold
        )
        series = stalling[episode.name]
        outside_stall_hit = (
            ~inside[None, :]
            & series.valid_window[None, :]
            & ~series.gripper_moving[None, :]
            & (series.total_pose_motion[None, :] < params[:, 3, None])
        )
        hit = inside_score_hit | outside_stall_hit
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        model_times[episode_index, any_hit] = ends[first[any_hit]]
        theta_sum += threshold[:, inside].sum(axis=1)
        theta_count += int(inside.sum())
    return model_times, theta_sum / max(theta_count, 1)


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

    val_times, val_mean_theta = regional_model_times_grid(
        validation, geometry, stalling, candidates
    )
    val_metrics = metric_arrays(validation, val_times, k=args.k)
    selected = select_index(val_metrics, val_mean_theta, candidates)
    test_times, test_mean_theta = regional_model_times_grid(
        test, geometry, stalling, candidates
    )
    test_metrics = metric_arrays(test, test_times, k=args.k)
    oracle = select_index(test_metrics, test_mean_theta, candidates)
    positive_d_candidates = [
        index for index, params in enumerate(candidates) if params[3] > 0
    ]
    positive_d_oracle = max(
        positive_d_candidates,
        key=lambda index: (
            float(test_metrics["accuracy"][index]),
            float(test_metrics["f1"][index]),
            float(test_mean_theta[index]),
            -float(candidates[index][3]),
        ),
    )

    baseline_json = json.loads(
        (args.baseline_dir / "results.json").read_text(encoding="utf-8")
    )
    baseline_task2 = next(
        row
        for row in baseline_json["results"]["k1_accuracy"]["per_task"]
        if row["task"] == 2
    )
    selected_params = candidates[selected]
    selected_test = metric_record(test_metrics, selected)
    oracle_test = metric_record(test_metrics, oracle)
    any_candidate_tp = int(np.max(test_metrics["tp"]))
    max_positive_d_tp = int(
        np.max(test_metrics["tp"][np.asarray(positive_d_candidates)])
    )
    tp_candidates = np.flatnonzero(test_metrics["tp"] > 0)
    best_with_tp = max(
        tp_candidates,
        key=lambda index: (
            float(test_metrics["accuracy"][index]),
            float(test_metrics["f1"][index]),
            float(test_mean_theta[index]),
            -float(candidates[index][3]),
        ),
    )
    best_with_tp_params = candidates[int(best_with_tp)]
    best_with_tp_metrics = metric_record(test_metrics, int(best_with_tp))
    core: dict[str, Any] = {
        "status": "rejected_after_task2_screen",
        "reason": (
            "Validation selected d=0, disabling the outside-mask detector. "
            "Every d>0 that fires detects an earlier low-motion pause rather than "
            "reliably isolating the labeled intervention. Test-only tuning can recover "
            "at most one TP, but only with a large false-positive cost and lower accuracy."
        ),
        "protocol": {
            "inside_mask": "score >= c + a*exp(-b*gate_relative_time)",
            "outside_mask": (
                "three-state total EEF-pose motion < d and gripper not moving; "
                "intervention score ignored"
            ),
            "motion": (
                "sum(abs(diff(robot_state[0:6]))) over two transitions in "
                "each trailing three-state window"
            ),
            "state_caveat": (
                "robot_state[0:6] is EEF xyz plus axis-angle, not robot joint angles"
            ),
            "d_grid": {"start": 0.0, "stop": 0.70, "step": 0.01},
            "abc_grid": "same broad grid as previous additive experiment",
            "selection": "validation accuracy, F1, then deterministic tie-breaks",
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
            "maximum_task2_tp_over_all_test_tuned_candidates": any_candidate_tp,
            "maximum_task2_tp_with_stalling_enabled": max_positive_d_tp,
            "best_test_tuned_positive_d_candidate_do_not_report_as_final": {
                "a": candidates[positive_d_oracle][0],
                "b": candidates[positive_d_oracle][1],
                "c": candidates[positive_d_oracle][2],
                "d": candidates[positive_d_oracle][3],
                "held_out_task2": metric_record(
                    test_metrics, positive_d_oracle
                ),
            },
            "best_test_tuned_candidate_with_a_true_positive_do_not_report_as_final": {
                "a": best_with_tp_params[0],
                "b": best_with_tp_params[1],
                "c": best_with_tp_params[2],
                "d": best_with_tp_params[3],
                "held_out_task2": best_with_tp_metrics,
            },
            "validation_selected": {
                "a": selected_params[0],
                "b": selected_params[1],
                "c": selected_params[2],
                "d": selected_params[3],
                "validation": metric_record(val_metrics, selected),
                "held_out_task2": selected_test,
            },
            "test_tuned_oracle_diagnostic_do_not_report_as_final": {
                "a": candidates[oracle][0],
                "b": candidates[oracle][1],
                "c": candidates[oracle][2],
                "d": candidates[oracle][3],
                "held_out_task2": oracle_test,
            },
        },
        "prior_additive_task2": {
            key: baseline_task2[key]
            for key in ("TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1")
        },
        "held_out_task2_episodes": episode_rows(
            test, test_times, selected, k=args.k
        ),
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
        "# Corrected regional stalling diagnostic\n\n"
        "Inside the gripper mask this uses the existing intervention-score policy. "
        "Outside the mask it uses only the three-state stalling policy. The task-2 "
        "screen rejected this variant before a pooled run; see `results.json`.\n\n"
        "```bash\n"
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_task2_regional_stall_diagnostic\n"
        "```\n",
        encoding="utf-8",
    )
    print(
        f"selected (a,b,c,d)={selected_params}: task2 "
        f"acc={selected_test['accuracy']:.6f} f1={selected_test['f1']:.6f}"
    )
    print(
        f"maximum task2 TP over all {len(candidates)} test-tuned candidates: "
        f"{any_candidate_tp}"
    )
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
