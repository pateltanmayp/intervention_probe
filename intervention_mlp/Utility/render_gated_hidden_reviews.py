#!/usr/bin/env python3
"""Render and validate gated HiddenMLP held-out video reviews.

The classifications, thresholds, human times, and model times are read directly
from a gated experiment's ``results.json``. Frozen score curves are used only
for the overlay. Scores outside each stored episode gate are displayed as zero
and the HUD marks the gate DISABLED, so they cannot appear to trigger.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from intervention_mlp import REPO_ROOT
from intervention_mlp.Utility.build_intervention_dataset import (
    collect_intervention_times,
)
from intervention_mlp.Utility.generate_test_overlays import render_episode
from intervention_mlp.Utility.gripper_activity import times_in_intervals

DEFAULT_EXPERIMENT = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "val_calibrated_1frame_soft_gripper_active_3s"
)
DEFAULT_CURVES = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "online_fine_tuning"
    / "online_calibrated_1frame_soft"
    / "score_curves.pt"
)
DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
ORDER = {
    "TP": 0,
    "FP_early": 1,
    "FP_late": 2,
    "FP_no_intervention": 3,
    "FN": 4,
    "TN": 5,
}
SUBTYPE_CATEGORY = {
    "tp": "TP",
    "fp_early": "FP_early",
    "fp_late": "FP_late",
    "fp_no_human": "FP_no_intervention",
    "fn": "FN",
    "tn": "TN",
}


def load_test_curves(path: Path) -> dict[str, dict[str, Any]]:
    bundle = torch.load(path, weights_only=False)
    curves: dict[str, dict[str, Any]] = {}
    for fold in bundle["folds"]:
        for episode in fold["test"]:
            curves[episode["name"]] = episode
    return curves


def codec_name(path: Path) -> str:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt",
        "-of",
        "json",
        str(path),
    ]
    output = subprocess.run(command, check=True, capture_output=True, text=True)
    stream = json.loads(output.stdout)["streams"][0]
    if stream.get("pix_fmt") != "yuv420p":
        raise AssertionError(f"{path}: expected yuv420p, got {stream.get('pix_fmt')}")
    return str(stream["codec_name"])


def validate(
    *,
    results: dict[str, Any],
    detail: dict[str, Any],
    expected_count: int,
) -> dict[str, Any]:
    headline = results["headline"]
    per_task = results["results"]["k1_accuracy"]["per_task"]
    pooled_counts = {
        field: sum(int(row[field]) for row in per_task)
        for field in ("TP", "FP", "FN", "TN", "n")
    }
    for field, value in pooled_counts.items():
        if value != int(headline[field]):
            raise AssertionError(
                f"per-task {field} pools to {value}, expected {headline[field]}"
            )
    expected_metrics = {
        "accuracy": (pooled_counts["TP"] + pooled_counts["TN"])
        / pooled_counts["n"],
        "precision": pooled_counts["TP"]
        / max(pooled_counts["TP"] + pooled_counts["FP"], 1),
        "recall": pooled_counts["TP"]
        / max(pooled_counts["TP"] + pooled_counts["FN"], 1),
    }
    expected_metrics["f1"] = (
        2
        * expected_metrics["precision"]
        * expected_metrics["recall"]
        / max(expected_metrics["precision"] + expected_metrics["recall"], 1e-12)
    )
    for field, value in expected_metrics.items():
        if not np.isclose(value, float(headline[field]), rtol=0.0, atol=1e-15):
            raise AssertionError(
                f"per-task {field} pools to {value}, expected {headline[field]}"
            )

    expected_rows = {
        row["episode"]: row for row in results["per_episode"]["k1_accuracy"]
    }
    actual_rows = {
        row["episode"]: row
        for task in detail["tasks"]
        for row in task["rows"]
    }
    if len(expected_rows) != expected_count or set(actual_rows) != set(expected_rows):
        raise AssertionError(
            f"episode mismatch: results={len(expected_rows)} videos={len(actual_rows)}"
        )

    codec_counts: Counter[str] = Counter()
    raw_diagnostic_rows = 0
    causal_times_checked = 0
    for name, expected in expected_rows.items():
        actual = actual_rows[name]
        category = SUBTYPE_CATEGORY[expected["subtype"]]
        for field, wanted in (
            ("category", category),
            ("model_first_sec", expected["model_first_sec"]),
            ("human_first_sec", expected["human_first_sec"]),
            ("threshold", expected["threshold"]),
            ("threshold_params", expected.get("threshold_params")),
            ("raw_gated_first_sec", expected.get("raw_gated_first_sec")),
        ):
            if actual[field] != wanted:
                raise AssertionError(
                    f"{name}: {field}={actual[field]!r}, expected {wanted!r}"
                )
        model_t = actual["model_first_sec"]
        intervals = [tuple(pair) for pair in actual["gate_intervals_sec"]]
        if model_t is not None and not bool(
            times_in_intervals(np.asarray([model_t]), intervals)[0]
        ):
            raise AssertionError(f"{name}: model time {model_t} outside gate")
        if actual["raw_gated_first_sec"] is not None:
            raw_diagnostic_rows += 1
        if expected.get("raw_gated_diagnostic_only") is False:
            raise AssertionError(f"{name}: raw gated crossing is not diagnostic-only")
        if "effective_time_causally_valid" in expected:
            if not expected["effective_time_causally_valid"]:
                raise AssertionError(f"{name}: effective time failed causal simulation")
            causal_times_checked += 1
        video = Path(actual["video"])
        if not video.is_file():
            raise AssertionError(f"missing video: {video}")
        codec_counts[codec_name(video)] += 1

    if codec_counts != {"h264": expected_count}:
        raise AssertionError(f"unexpected codecs: {dict(codec_counts)}")
    return {
        "passed": True,
        "episodes": expected_count,
        "metadata_matches_results": True,
        "model_times_inside_gate": True,
        "per_task_rows_pool_to_headline": True,
        "headline_counts": pooled_counts,
        "headline_metrics": expected_metrics,
        "codec_counts": dict(codec_counts),
        "pixel_format": "yuv420p",
        "raw_gated_diagnostic_rows": raw_diagnostic_rows,
        "raw_gated_times_used_for_labels": False,
        "effective_times_causally_valid": causal_times_checked == expected_count,
        "causal_times_checked": causal_times_checked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--viewpoint", default="frontview")
    parser.add_argument("--expected-count", type=int, default=197)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    results = json.loads(
        (args.experiment_dir / "results.json").read_text(encoding="utf-8")
    )
    result_rows = results["per_episode"]["k1_accuracy"]
    if len(result_rows) != args.expected_count:
        raise AssertionError(
            f"expected {args.expected_count} held-out rows, got {len(result_rows)}"
        )
    out_root = args.experiment_dir / "video_review_frontview"
    combined_path = out_root / "video_review_detail.json"

    if args.validate_only:
        detail = json.loads(combined_path.read_text(encoding="utf-8"))
        summary = validate(
            results=results, detail=detail, expected_count=args.expected_count
        )
        (out_root / "validation.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        return 0

    curves = load_test_curves(args.curves)
    by_task: dict[int, list[dict[str, Any]]] = {}
    for row in result_rows:
        by_task.setdefault(int(row["task"]), []).append(row)

    details: list[dict[str, Any]] = []
    for task in sorted(by_task):
        task_root = out_root / f"task{task}_video_review"
        rows: list[dict[str, Any]] = []
        for source_row in by_task[task]:
            name = source_row["episode"]
            curve = curves[name]
            starts = np.asarray(curve["times"], dtype=np.float64)
            probs = np.asarray(curve["scores"], dtype=np.float64)
            window_sec = float(curve.get("window_sec", 0.0))
            intervals = [
                (float(start), float(end))
                for start, end in source_row["gate_intervals_sec"]
            ]
            enabled = times_in_intervals(starts + window_sec, intervals)
            display_probs = np.where(enabled, probs, 0.0)
            threshold_params = source_row.get("threshold_params")
            threshold_curve = None
            if threshold_params is None:
                render_threshold = float(source_row["threshold"])
            else:
                a = float(threshold_params["a"])
                b = float(threshold_params["b"])
                c = float(threshold_params["c"])
                kernel = threshold_params.get("kernel", "exponential")

                def apply_kernel(relative_time: np.ndarray) -> np.ndarray:
                    relative_time = np.asarray(relative_time, dtype=np.float64)
                    if kernel == "exponential":
                        decay = np.exp(-b * relative_time)
                    elif kernel == "linear":
                        decay = np.maximum(0.0, 1.0 - b * relative_time)
                    elif kernel == "logistic":
                        decay = 2.0 / (
                            1.0 + np.exp(np.clip(b * relative_time, 0.0, 60.0))
                        )
                    elif kernel == "power":
                        decay = np.power(1.0 + relative_time, -b)
                    elif kernel == "constant":
                        decay = np.ones_like(relative_time)
                    else:
                        raise ValueError(f"unsupported threshold kernel: {kernel}")
                    return c + a * decay

                if threshold_params.get("time_origin") == "gate_start":
                    # Gate-relative rule: the threshold restarts at the start
                    # of every gate interval. Out-of-gate times keep rel=0 (the
                    # conservative c+a); their scores are disabled anyway.
                    def threshold_curve(
                        times: np.ndarray,
                        *,
                        a: float = a,
                        b: float = b,
                        c: float = c,
                        gate_intervals: tuple[tuple[float, float], ...] = tuple(
                            intervals
                        ),
                    ) -> np.ndarray:
                        times = np.asarray(times, dtype=np.float64)
                        rel = np.zeros_like(times)
                        for start, end in gate_intervals:
                            inside = (times >= start) & (times <= end)
                            rel[inside] = times[inside] - start
                        return apply_kernel(rel)

                else:

                    def threshold_curve(
                        times: np.ndarray, *, a: float = a, b: float = b, c: float = c
                    ) -> np.ndarray:
                        return apply_kernel(times)

                render_threshold = float(a + c)
            if render_threshold <= 0:
                raise AssertionError(
                    "zero display value would meet a non-positive threshold"
                )
            category = SUBTYPE_CATEGORY[source_row["subtype"]]
            out_path = task_root / category / f"{name}.mp4"
            out_path.unlink(missing_ok=True)
            annotation_path = args.source_dir / name / "timestamp_annotations.json"
            intervention_times = collect_intervention_times(
                annotation_path, streams=("augmented", "raw")
            )
            rendered = render_episode(
                name=name,
                run_dir=args.source_dir / name,
                starts=starts,
                probs=display_probs,
                window_sec=window_sec,
                threshold=render_threshold,
                threshold_curve=threshold_curve,
                gt_t=source_row["human_first_sec"],
                pred_t=source_row["model_first_sec"],
                out_path=out_path,
                prefer_video="raw",
                intervention_times=[float(t) for t in intervention_times],
                viewpoint=args.viewpoint,
                gate_intervals=intervals,
                raw_pred_t=source_row.get("raw_gated_first_sec"),
                show_raw_gated="raw_gated_first_sec" in source_row,
            )
            if rendered is None:
                raise RuntimeError(f"failed to render {name}")
            rows.append(
                {
                    "episode": name,
                    "category": category,
                    "human_first_sec": source_row["human_first_sec"],
                    "model_first_sec": source_row["model_first_sec"],
                    "effective_model_first_sec": source_row.get(
                        "effective_model_first_sec", source_row["model_first_sec"]
                    ),
                    "raw_gated_first_sec": source_row.get("raw_gated_first_sec"),
                    "raw_gated_diagnostic_only": source_row.get(
                        "raw_gated_diagnostic_only", False
                    ),
                    "movement_times_sec": source_row.get("movement_times_sec", []),
                    "delta_sec": (
                        None
                        if source_row["human_first_sec"] is None
                        or source_row["model_first_sec"] is None
                        else source_row["model_first_sec"]
                        - source_row["human_first_sec"]
                    ),
                    "threshold": source_row["threshold"],
                    "threshold_params": threshold_params,
                    "gate_intervals_sec": source_row["gate_intervals_sec"],
                    "out_of_gate_score_behavior": "displayed as 0; gate HUD says DISABLED",
                    "video": str(out_path),
                }
            )
            print(f"[{len(rows):02d}/{len(by_task[task]):02d}] task{task} {category} {name}")
        rows.sort(key=lambda row: (ORDER[row["category"]], row["episode"]))
        detail = {
            "task": task,
            "viewpoint": args.viewpoint,
            "threshold": results["results"]["k1_accuracy"].get(
                "thresholds", results["results"]["k1_accuracy"].get("parameters")
            )[f"task{task}"],
            "tolerance_k_sec": 1.0,
            "objective": "accuracy",
            "score_gate_display": (
                "Scores outside stored gate intervals are displayed as zero and "
                "the HUD says GATE = DISABLED."
            ),
            "gate_protocol": results["protocol"].get("gate"),
            "raw_gated_diagnostic": results["protocol"].get("raw_gated_diagnostic"),
            "rows": rows,
        }
        task_root.mkdir(parents=True, exist_ok=True)
        (task_root / f"task{task}_detail.json").write_text(
            json.dumps(detail, indent=2), encoding="utf-8"
        )
        details.append(detail)

    combined = {
        "viewpoint": args.viewpoint,
        "tolerance_k_sec": 1.0,
        "objective": "accuracy",
        "results_key": "k1_accuracy",
        "score_gate_display": (
            "Scores outside stored gate intervals are displayed as zero and "
            "the HUD says GATE = DISABLED."
        ),
        "gate_protocol": results["protocol"].get("gate"),
        "raw_gated_diagnostic": results["protocol"].get("raw_gated_diagnostic"),
        "tasks": details,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    summary = validate(
        results=results, detail=combined, expected_count=args.expected_count
    )
    (out_root / "validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
