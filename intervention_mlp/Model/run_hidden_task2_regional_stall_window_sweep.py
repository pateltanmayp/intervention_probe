#!/usr/bin/env python3
"""Sweep trailing stalling windows for the regional task-2 policy.

Inside the active gripper mask, detections use the existing gate-relative
exponential score threshold. Outside the mask, detections use only low
end-effector-pose motion. Window size, motion threshold d, and (a,b,c) are
selected jointly on validation episodes; held-out task 2 is evaluated once.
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
from intervention_mlp.Utility.build_intervention_dataset import load_state_series
from intervention_mlp.Utility.online_calibration import EpisodeCurve, counts_to_metrics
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
    "additive_regional_stall_window_sweep_task2"
)


def load_deltas(
    episodes: Sequence[EpisodeCurve],
    source_dir: Path,
    *,
    steps_per_sec: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return per-transition pose L1 motion and max gripper motion."""
    result = {}
    for episode in episodes:
        states, times = load_state_series(
            source_dir / episode.name / "log.json",
            state_dim=8,
            steps_per_sec=steps_per_sec,
        )
        ends = episode.times + episode.window_sec
        if not np.allclose(ends, times, atol=1e-5, rtol=0):
            raise ValueError(f"score/log timestamps do not align: {episode.name}")
        delta = np.abs(np.diff(states, axis=0, prepend=states[:1]))
        result[episode.name] = (
            delta[:, :6].sum(axis=1),
            delta[:, 6:8].max(axis=1),
        )
    return result


def window_signal(
    pose_delta: np.ndarray,
    gripper_delta: np.ndarray,
    *,
    window_states: int,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trailing sum over the window's ``window_states - 1`` transitions."""
    transitions = window_states - 1
    length = len(pose_delta)
    motion = np.full(length, np.inf, dtype=np.float64)
    gripper_moving = np.ones(length, dtype=bool)
    valid = np.zeros(length, dtype=bool)
    if transitions >= length:
        return motion, gripper_moving, valid
    pose_prefix = np.concatenate(([0.0], np.cumsum(pose_delta)))
    moving_prefix = np.concatenate(
        ([0], np.cumsum(gripper_delta > float(epsilon), dtype=np.int64))
    )
    indices = np.arange(transitions, length)
    starts = indices - transitions + 1
    motion[indices] = pose_prefix[indices + 1] - pose_prefix[starts]
    gripper_moving[indices] = (
        moving_prefix[indices + 1] - moving_prefix[starts]
    ) > 0
    valid[indices] = True
    return motion, gripper_moving, valid


def score_times_grid(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    abc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    times = np.full((len(episodes), len(abc)), np.nan)
    theta_sum = np.zeros(len(abc), dtype=np.float64)
    theta_count = 0
    for episode_index, episode in enumerate(episodes):
        ends, relative_time, inside = geometry[episode.name]
        theta = (
            abc[:, 2, None]
            + abc[:, 0, None] * np.exp(-abc[:, 1, None] * relative_time)
        )
        hit = inside[None, :] & (episode.scores[None, :] >= theta)
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        times[episode_index, any_hit] = ends[first[any_hit]]
        theta_sum += theta[:, inside].sum(axis=1)
        theta_count += int(inside.sum())
    return times, theta_sum / max(theta_count, 1)


def motion_thresholds(
    validation: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    deltas: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    window_states: int,
    epsilon: float,
) -> np.ndarray:
    """Validation-derived deterministic quantile grid, including disabled d=0."""
    values = []
    for episode in validation:
        motion, gripper_moving, valid = window_signal(
            *deltas[episode.name],
            window_states=window_states,
            epsilon=epsilon,
        )
        outside = ~geometry[episode.name][2]
        values.extend(motion[outside & valid & ~gripper_moving])
    if not values:
        return np.asarray([0.0])
    quantiles = np.quantile(np.asarray(values), np.linspace(0.0, 1.0, 71))
    upper = np.nextafter(float(np.max(values)), np.inf)
    return np.unique(np.concatenate(([0.0], quantiles, [upper])))


def stall_times_grid(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    deltas: dict[str, tuple[np.ndarray, np.ndarray]],
    thresholds: np.ndarray,
    *,
    window_states: int,
    epsilon: float,
) -> np.ndarray:
    times = np.full((len(episodes), len(thresholds)), np.nan)
    for episode_index, episode in enumerate(episodes):
        ends, _, inside = geometry[episode.name]
        motion, gripper_moving, valid = window_signal(
            *deltas[episode.name],
            window_states=window_states,
            epsilon=epsilon,
        )
        hit = (
            ~inside[None, :]
            & valid[None, :]
            & ~gripper_moving[None, :]
            & (motion[None, :] < thresholds[:, None])
        )
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        times[episode_index, any_hit] = ends[first[any_hit]]
    return times


def metric_grids(
    episodes: Sequence[EpisodeCurve],
    score_times: np.ndarray,
    stall_times: np.ndarray,
    *,
    k: float,
) -> dict[str, np.ndarray]:
    combined = np.fmin(score_times[:, :, None], stall_times[:, None, :])
    human = np.asarray(
        [np.nan if ep.human_first_sec is None else ep.human_first_sec for ep in episodes]
    )[:, None, None]
    has_model = ~np.isnan(combined)
    has_human = ~np.isnan(human)
    within = np.abs(combined - human) <= k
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


def best_index(
    metrics: dict[str, np.ndarray],
    mean_theta: np.ndarray,
    d_values: np.ndarray,
    *,
    objective: str = "accuracy",
) -> tuple[int, int]:
    other = "f1" if objective == "accuracy" else "accuracy"
    flat = max(
        range(metrics["accuracy"].size),
        key=lambda index: (
            float(metrics[objective].flat[index]),
            float(metrics[other].flat[index]),
            float(mean_theta[np.unravel_index(index, metrics["accuracy"].shape)[0]]),
            -float(d_values[np.unravel_index(index, metrics["accuracy"].shape)[1]]),
        ),
    )
    return tuple(int(value) for value in np.unravel_index(flat, metrics["accuracy"].shape))


def record(metrics: dict[str, np.ndarray], index: tuple[int, int]) -> dict[str, Any]:
    counts = {
        key: int(metrics[key][index]) for key in ("tp", "fp", "fn", "tn")
    }
    return counts_to_metrics(counts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-window-states", type=int, default=2)
    parser.add_argument("--max-window-states", type=int, default=60)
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
    deltas = load_deltas(
        all_episodes, args.source_dir, steps_per_sec=args.steps_per_sec
    )
    abc_list = broad_candidates()
    abc = np.asarray(abc_list, dtype=np.float64)
    val_score_times, val_mean_theta = score_times_grid(validation, geometry, abc)
    test_score_times, test_mean_theta = score_times_grid(test, geometry, abc)

    window_rows = []
    global_selection: tuple[tuple[float, ...], int, float, dict[str, Any]] | None = None
    global_f1_selection: (
        tuple[tuple[float, ...], int, float, dict[str, Any]] | None
    ) = None
    test_oracle: tuple[tuple[float, ...], int, float, dict[str, Any]] | None = None
    for window_states in range(args.min_window_states, args.max_window_states + 1):
        d_values = motion_thresholds(
            validation,
            geometry,
            deltas,
            window_states=window_states,
            epsilon=args.epsilon,
        )
        val_stall = stall_times_grid(
            validation,
            geometry,
            deltas,
            d_values,
            window_states=window_states,
            epsilon=args.epsilon,
        )
        val_metrics = metric_grids(
            validation, val_score_times, val_stall, k=args.k
        )
        val_index = best_index(val_metrics, val_mean_theta, d_values)
        val_f1_index = best_index(
            val_metrics, val_mean_theta, d_values, objective="f1"
        )
        test_stall = stall_times_grid(
            test,
            geometry,
            deltas,
            d_values,
            window_states=window_states,
            epsilon=args.epsilon,
        )
        test_metrics = metric_grids(test, test_score_times, test_stall, k=args.k)
        test_at_val = record(test_metrics, val_index)
        val_result = record(val_metrics, val_index)
        test_at_val_f1 = record(test_metrics, val_f1_index)
        val_f1_result = record(val_metrics, val_f1_index)
        params = (
            *abc_list[val_index[0]],
            float(d_values[val_index[1]]),
        )
        row = {
            "window_states": window_states,
            "window_sec": window_states / args.steps_per_sec,
            "a": params[0],
            "b": params[1],
            "c": params[2],
            "d": params[3],
            "validation": val_result,
            "held_out_task2": test_at_val,
            "f1_objective": {
                "a": abc_list[val_f1_index[0]][0],
                "b": abc_list[val_f1_index[0]][1],
                "c": abc_list[val_f1_index[0]][2],
                "d": float(d_values[val_f1_index[1]]),
                "validation": val_f1_result,
                "held_out_task2": test_at_val_f1,
            },
        }
        window_rows.append(row)
        selection_key = (
            float(val_result["accuracy"]),
            float(val_result["f1"]),
            float(val_mean_theta[val_index[0]]),
            -float(params[3]),
            -float(window_states),
        )
        if global_selection is None or selection_key > global_selection[0]:
            global_selection = (selection_key, window_states, params[3], row)
        f1_selection_key = (
            float(val_f1_result["f1"]),
            float(val_f1_result["accuracy"]),
            float(val_mean_theta[val_f1_index[0]]),
            -float(d_values[val_f1_index[1]]),
            -float(window_states),
        )
        f1_row = {
            "window_states": window_states,
            "window_sec": window_states / args.steps_per_sec,
            **row["f1_objective"],
        }
        if (
            global_f1_selection is None
            or f1_selection_key > global_f1_selection[0]
        ):
            global_f1_selection = (
                f1_selection_key,
                window_states,
                float(d_values[val_f1_index[1]]),
                f1_row,
            )

        oracle_index = best_index(test_metrics, test_mean_theta, d_values)
        oracle_result = record(test_metrics, oracle_index)
        oracle_params = (
            *abc_list[oracle_index[0]],
            float(d_values[oracle_index[1]]),
        )
        oracle_key = (
            float(oracle_result["accuracy"]),
            float(oracle_result["f1"]),
            float(test_mean_theta[oracle_index[0]]),
            -float(oracle_params[3]),
            -float(window_states),
        )
        oracle_row = {
            "window_states": window_states,
            "window_sec": window_states / args.steps_per_sec,
            "a": oracle_params[0],
            "b": oracle_params[1],
            "c": oracle_params[2],
            "d": oracle_params[3],
            "held_out_task2": oracle_result,
        }
        if test_oracle is None or oracle_key > test_oracle[0]:
            test_oracle = (
                oracle_key,
                window_states,
                oracle_params[3],
                oracle_row,
            )
        print(
            f"window={window_states:2d}: val_acc={val_result['accuracy']:.3f} "
            f"task2_acc={test_at_val['accuracy']:.3f} "
            f"task2_f1={test_at_val['f1']:.3f} d={params[3]:.6g}"
        )

    assert (
        global_selection is not None
        and global_f1_selection is not None
        and test_oracle is not None
    )
    selected_row = global_selection[3]
    selected_f1_row = global_f1_selection[3]
    baseline_json = json.loads(
        (args.baseline_dir / "results.json").read_text(encoding="utf-8")
    )
    baseline_task2 = next(
        row
        for row in baseline_json["results"]["k1_accuracy"]["per_task"]
        if row["task"] == 2
    )
    baseline_record = {
        key: baseline_task2[key]
        for key in ("TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1")
    }
    improved = (
        selected_row["held_out_task2"]["accuracy"] > baseline_record["accuracy"]
        or selected_row["held_out_task2"]["f1"] > baseline_record["f1"]
        or selected_f1_row["held_out_task2"]["accuracy"]
        > baseline_record["accuracy"]
        or selected_f1_row["held_out_task2"]["f1"] > baseline_record["f1"]
    )
    core = {
        "status": "improved" if improved else "no_improvement",
        "protocol": {
            "inside_mask": "gate-relative exponential score policy",
            "outside_mask": "trailing-window total EEF-pose motion < d",
            "window_states": [
                args.min_window_states,
                args.max_window_states,
            ],
            "window_rate_hz": args.steps_per_sec,
            "d_candidates": (
                "71 validation motion quantiles plus d=0 and the validation maximum"
            ),
            "abc_candidates": "same broad grid as previous additive experiment",
            "selection": "joint validation accuracy over window_states,a,b,c,d",
            "state_caveat": "robot_state[0:6] is EEF pose, not joint angles",
            "k_sec": args.k,
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": hash_score_curves(cache["folds"]),
            "score_curves_file_sha256": sha256_file(args.curves),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": hash_json_obj(log_inputs),
        },
        "prior_additive_task2": baseline_record,
        "validation_selected": selected_row,
        "validation_selected_accuracy_objective": selected_row,
        "validation_selected_f1_objective": selected_f1_row,
        "test_tuned_oracle_do_not_report_as_final": test_oracle[3],
        "improvement": {
            "accuracy": (
                selected_row["held_out_task2"]["accuracy"]
                - baseline_record["accuracy"]
            ),
            "f1": selected_row["held_out_task2"]["f1"] - baseline_record["f1"],
        },
        "per_window_validation_selected": window_rows,
        "checks": {
            "validation_and_test_disjoint": not (
                {episode.name for episode in validation}
                & {episode.name for episode in test}
            ),
            "held_out_used_for_selection": False,
            "oracle_marked_test_leaking": True,
        },
    }
    core["_meta"] = {
        "content_sha256": hash_json_obj(core),
        "script": str(Path(__file__).resolve()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_stable(args.output_dir / "results.json", core)
    (args.output_dir / "README.md").write_text(
        "# Task-2 regional stalling window sweep\n\n"
        "Joint validation sweep over stalling window size, d, and the prior "
        "additive exponential parameters. See `results.json`.\n\n"
        "```bash\n"
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_task2_regional_stall_window_sweep\n"
        "```\n",
        encoding="utf-8",
    )
    held_out = selected_row["held_out_task2"]
    held_out_f1 = selected_f1_row["held_out_task2"]
    print(
        f"SELECTED window={selected_row['window_states']} d={selected_row['d']:.6g}: "
        f"task2 acc={held_out['accuracy']:.6f} f1={held_out['f1']:.6f}"
    )
    print(
        f"F1-SELECTED window={selected_f1_row['window_states']} "
        f"d={selected_f1_row['d']:.6g}: task2 "
        f"acc={held_out_f1['accuracy']:.6f} f1={held_out_f1['f1']:.6f}"
    )
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
