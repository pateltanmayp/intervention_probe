#!/usr/bin/env python3
"""Compare threshold families with and without active-3s gripper gating.

The matched gating comparison uses episode-absolute time in both conditions.
An additional gated gate-relative mode tests resetting the threshold curve at
every gate opening. All parameters are selected on fold validation episodes
and frozen before held-out evaluation.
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
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    GateGeometry,
    gate_relative_geometry,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    build_gated_folds,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_threshold_families import (
    FAMILIES,
    evaluate,
)
from intervention_mlp.Utility.gripper_activity import times_in_intervals
from intervention_mlp.Utility.online_calibration import EpisodeCurve
from intervention_mlp.Utility.reproducibility import (
    hash_json_obj,
    hash_score_curves,
    sha256_file,
    write_json_stable,
)

DEFAULT_CURVES = (
    REPO_ROOT
    / "experiments/HiddenMLP/online_calibrated_1frame_soft_512_256/"
    "score_curves.pt"
)
DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_512_256_threshold_family_gating_comparison"
)
EXPECTED_CURVES_HASH = (
    "a7666988d37e5bcb16c31fb216c663ce047f5ce4b11a14e9dfe674c3641ca154"
)
BROAD_B = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


def exponential_kernel(b: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return np.exp(-b * tau)


def constant_kernel(b: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return np.ones(np.broadcast_shapes(b.shape, tau.shape), dtype=np.float64)


ALL_FAMILIES: dict[str, dict[str, Any]] = {
    "constant": {
        "kernel": constant_kernel,
        "rule": "theta(t)=c+a (canonical search resolves to a scalar threshold)",
        "broad_b": (0.0,),
        "b_zero_ladder": (0.0,),
        "b_max": 0.0,
    },
    "exponential": {
        "kernel": exponential_kernel,
        "rule": "theta(t)=c+a*exp(-b*tau)",
        "broad_b": BROAD_B,
        "b_zero_ladder": (0.0, 0.005, 0.01, 0.02, 0.04),
        "b_max": 2.0,
    },
    **FAMILIES,
}


def absolute_geometry(
    folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    gates: dict[str, list[tuple[float, float]]],
) -> dict[str, GateGeometry]:
    result = {}
    for _, validation, test in folds:
        for episode in (*validation, *test):
            if episode.name in result:
                continue
            ends = episode.times + episode.window_sec
            enabled = times_in_intervals(ends, gates[episode.name])
            result[episode.name] = (ends, ends.copy(), enabled)
    return result


def relative_geometry(
    folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    gates: dict[str, list[tuple[float, float]]],
) -> dict[str, GateGeometry]:
    result = {}
    for _, validation, test in folds:
        for episode in (*validation, *test):
            if episode.name not in result:
                result[episode.name] = gate_relative_geometry(
                    episode, gates[episode.name]
                )
    return result


def full_video_gates(
    folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
) -> dict[str, list[tuple[float, float]]]:
    result = {}
    for _, validation, test in folds:
        for episode in (*validation, *test):
            ends = episode.times + episode.window_sec
            result[episode.name] = [(float(ends[0]), float(ends[-1]))]
    return result


def fix_time_origin(result: dict[str, Any], origin: str, family_name: str) -> None:
    for row in result["per_task"]:
        row["threshold_params"]["time_origin"] = origin
        row["threshold_params"]["kernel"] = family_name
    for row in result["episodes"]:
        row["threshold_params"]["time_origin"] = origin
        row["threshold_params"]["kernel"] = family_name
        row["threshold_type"] = f"{origin}_{family_name}"
    for params in result["parameters"].values():
        params["time_origin"] = origin
        params["kernel"] = family_name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--expect-curves-sha256", default=EXPECTED_CURVES_HASH)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--k", type=float, default=1.0)
    args = parser.parse_args()

    cache = torch.load(args.curves, weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    if curves_hash != args.expect_curves_sha256:
        raise ValueError(f"score curve hash mismatch: {curves_hash}")
    raw_folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    gated_folds, active_gates, log_inputs = build_gated_folds(
        raw_folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    ungated_gates = full_video_gates(raw_folds)
    mode_inputs = {
        "ungated_episode_absolute": (
            raw_folds,
            ungated_gates,
            absolute_geometry(raw_folds, ungated_gates),
            "episode_start",
        ),
        "gated_episode_absolute": (
            gated_folds,
            active_gates,
            absolute_geometry(gated_folds, active_gates),
            "episode_start",
        ),
        "gated_gate_relative": (
            gated_folds,
            active_gates,
            relative_geometry(gated_folds, active_gates),
            "gate_start",
        ),
    }

    results: dict[str, Any] = {}
    searches: dict[str, Any] = {}
    comparison_rows = []
    for mode, (folds, gates, geometry, origin) in mode_inputs.items():
        results[mode] = {}
        searches[mode] = {}
        for family_name, family in ALL_FAMILIES.items():
            result, search = evaluate(
                folds,
                gates,
                geometry,
                family_name,
                family,
                k=args.k,
                objective="accuracy",
            )
            fix_time_origin(result, origin, family_name)
            results[mode][family_name] = result
            searches[mode][family_name] = search
            pooled = result["pooled"]
            comparison_rows.append(
                {
                    "mode": mode,
                    "family": family_name,
                    **{
                        key: pooled[key]
                        for key in (
                            "TP",
                            "FP",
                            "FN",
                            "TN",
                            "accuracy",
                            "precision",
                            "recall",
                            "f1",
                        )
                    },
                }
            )
            print(
                f"{mode:27s} {family_name:11s} "
                f"acc={pooled['accuracy']:.6f} f1={pooled['f1']:.6f}"
            )

    gating_effect = {}
    for family_name in ALL_FAMILIES:
        ungated = results["ungated_episode_absolute"][family_name]["pooled"]
        gated = results["gated_episode_absolute"][family_name]["pooled"]
        gating_effect[family_name] = {
            metric: float(gated[metric]) - float(ungated[metric])
            for metric in ("accuracy", "precision", "recall", "f1")
        }
    best_accuracy = max(
        comparison_rows, key=lambda row: (row["accuracy"], row["f1"])
    )
    best_f1 = max(comparison_rows, key=lambda row: (row["f1"], row["accuracy"]))
    core = {
        "protocol": {
            "model_hidden_dims": cache["config"]["hidden"],
            "k_sec": args.k,
            "selection_objective": "validation accuracy",
            "families": {
                name: family["rule"] for name, family in ALL_FAMILIES.items()
            },
            "modes": {
                "ungated_episode_absolute": (
                    "full-video scores; tau is seconds since episode start"
                ),
                "gated_episode_absolute": (
                    "active-3s mask; tau is seconds since episode start"
                ),
                "gated_gate_relative": (
                    "active-3s mask; tau resets to zero at every gate opening"
                ),
            },
            "matched_gating_comparison": (
                "gated_episode_absolute minus ungated_episode_absolute"
            ),
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": sha256_file(args.curves),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": hash_json_obj(log_inputs),
        },
        "comparison": comparison_rows,
        "gating_effect": gating_effect,
        "best_accuracy": best_accuracy,
        "best_f1": best_f1,
        "results": {
            mode: {
                family: {
                    key: value
                    for key, value in result.items()
                    if key != "episodes"
                }
                for family, result in mode_results.items()
            }
            for mode, mode_results in results.items()
        },
        "per_episode": {
            mode: {
                family: result["episodes"]
                for family, result in mode_results.items()
            }
            for mode, mode_results in results.items()
        },
        "search_records": searches,
        "checks": {
            "held_out_used_in_search": False,
            "matched_curves_across_modes": True,
            "matched_episode_absolute_time_for_gating_effect": True,
        },
    }
    core["_meta"] = {"content_sha256": hash_json_obj(core)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_stable(args.output_dir / "results.json", core)
    (args.output_dir / "README.md").write_text(
        "# Threshold-family and gripper-gating comparison\n\n"
        "Validation-calibrated comparison for the 1024→512→256→1 HiddenMLP. "
        "See `results.json` for matched gating deltas and all per-fold results.\n\n"
        "```bash\n"
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_threshold_family_gating_comparison\n"
        "```\n",
        encoding="utf-8",
    )
    print(f"Best accuracy: {best_accuracy}")
    print(f"Best F1: {best_f1}")
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
