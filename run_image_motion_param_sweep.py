#!/usr/bin/env python3
"""Small 3-way timed sweep for *image* (pixel-diff) motion intervention.

Same policy as joint motion, but avg motion is mean absolute grayscale
pixel difference over a sliding window on the curated video (not log.json).

Because plain vs augmented pixels differ, scores are computed per video type.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from experiment_libero10 import ConfusionCounts, plot_confusion_matrix
from motion_intervention import MotionInterventionConfig, run_motion_intervention
from run_joint_motion_param_sweep import (
    ANNOTATION_STREAM,
    FP_SUBTYPE_DEFINITIONS,
    TIMED_DEFINITIONS,
    attach_video_type_fields,
    evaluate_combo,
    human_intervention_rule,
)
from run_motion_consecutive_sweep import load_curated_entries


def score_videos_for_context(
    entries: list[dict[str, Any]],
    *,
    video_type: str,
    context_frames: int,
    samples_per_sec: float,
) -> list[dict[str, Any]]:
    """Cache avg_motion series for one (video_type, context) with dummy threshold."""
    window_sec = context_frames / samples_per_sec
    config = MotionInterventionConfig(
        window_sec=window_sec,
        samples_per_sec=samples_per_sec,
        threshold=1e9,  # never fire; only cache avg_motion
    )
    path_key = "path" if video_type == "augmented" else "path_plain"
    video_key = "video" if video_type == "augmented" else "video_plain"
    scored: list[dict[str, Any]] = []
    for i, entry in enumerate(entries, start=1):
        video_path = Path(entry[path_key])
        print(
            f"  [{video_type}] ctx={context_frames} "
            f"[{i}/{len(entries)}] {video_path.name}"
        )
        result = run_motion_intervention(video_path, config)
        # drop heavy frames if present
        result.pop("_sampled_bgr", None)
        scored.append(
            {
                "video": entry["video"],
                "video_plain": entry.get("video_plain"),
                "path": entry["path"],
                "path_plain": entry.get("path_plain"),
                "source_run": entry["source_run"],
                "source_run_path": entry["source_run_path"],
                "log_path": str(Path(entry["source_run_path"]) / "log.json"),
                "task_slug": entry["task_slug"],
                "task": entry["task"],
                "outcome": entry["outcome"],
                "ground_truth_failed": entry["outcome"] == "failure",
                "samples": result["samples"],
                "motion_stats": result["motion_stats"],
                "scored_video_type": video_type,
                "scored_video_path": str(video_path),
                "scored_video_name": entry.get(video_key) or entry["video"],
            }
        )
    return scored


def run_sweep_for_video_type(
    *,
    video_type: str,
    type_dir: Path,
    scored_by_context: dict[int, list[dict[str, Any]]],
    context_frames_list: list[int],
    thresholds: list[float],
    consecutive_ns: list[int],
    samples_per_sec: float,
    tolerance_sec: float,
    manifest_path: Path,
) -> dict[str, Any]:
    type_dir.mkdir(parents=True, exist_ok=True)
    best_dir = type_dir / "best_sweep"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n######## {video_type}  annotation={ANNOTATION_STREAM[video_type]}  "
        f"tol=±{tolerance_sec:g}s -> {type_dir}"
    )

    grid: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_key: tuple[float, float, int] | None = None
    n_eval_videos = 0

    for context_frames in context_frames_list:
        scored = attach_video_type_fields(
            scored_by_context[context_frames],
            video_type=video_type,
        )
        n_eval_videos = len(scored)
        if context_frames == context_frames_list[0]:
            print(f"  evaluating {n_eval_videos} runs with {video_type} annotations")
        for thr in thresholds:
            for n in consecutive_ns:
                result = evaluate_combo(
                    scored,
                    threshold=thr,
                    consecutive_n=n,
                    tolerance_sec=tolerance_sec,
                )
                metrics = result["metrics"]
                acc = float(metrics["accuracy"] or 0.0)
                recall = float(metrics["recall"] or 0.0)
                fp = int(result["overall"]["FP"])
                row = {
                    "video_type": video_type,
                    "annotation_stream": ANNOTATION_STREAM[video_type],
                    "signal": "grayscale_mean_abs_pixel_diff",
                    "context_frames": context_frames,
                    "window_sec": context_frames / samples_per_sec,
                    "samples_per_sec": samples_per_sec,
                    "threshold": thr,
                    "consecutive_n": n,
                    "tolerance_sec": tolerance_sec,
                    "overall": result["overall"],
                    "fp_breakdown": result["fp_breakdown"],
                    "metrics": metrics,
                }
                grid.append(row)
                key = (acc, recall, -fp)
                if best_key is None or key > best_key:
                    best_key = key
                    best = {**row, "per_video": result["per_video"]}
                print(
                    f"  [{video_type}] ctx={context_frames} thr={thr:g} n={n}: "
                    f"acc={acc:.3f} "
                    f"TP={result['overall']['TP']} FP={result['overall']['FP']} "
                    f"FN={result['overall']['FN']} TN={result['overall']['TN']}"
                )

    assert best is not None
    grid_sorted = sorted(
        grid,
        key=lambda r: (
            -(r["metrics"]["accuracy"] or 0.0),
            -(r["metrics"]["recall"] or 0.0),
            r["overall"]["FP"],
        ),
    )
    (type_dir / "sweep_grid.json").write_text(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "video_type": video_type,
                "annotation_stream": ANNOTATION_STREAM[video_type],
                "signal": "grayscale_mean_abs_pixel_diff",
                "num_eval_videos": n_eval_videos,
                "tolerance_sec": tolerance_sec,
                "human_intervention_rule": human_intervention_rule(video_type),
                "classification_definitions": TIMED_DEFINITIONS,
                "grid_size": len(grid_sorted),
                "best": {
                    k: best[k]
                    for k in (
                        "video_type",
                        "annotation_stream",
                        "signal",
                        "context_frames",
                        "window_sec",
                        "samples_per_sec",
                        "threshold",
                        "consecutive_n",
                        "tolerance_sec",
                        "overall",
                        "metrics",
                    )
                },
                "grid": grid_sorted,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    counts = ConfusionCounts(**best["overall"])
    best_json = {
        "parameters": {
            "video_type": video_type,
            "annotation_stream": ANNOTATION_STREAM[video_type],
            "signal": "grayscale_mean_abs_pixel_diff",
            "context_frames": best["context_frames"],
            "window_sec": best["window_sec"],
            "samples_per_sec": best["samples_per_sec"],
            "threshold": best["threshold"],
            "consecutive_n": best["consecutive_n"],
            "tolerance_sec": tolerance_sec,
            "policy": (
                f"intervene after consecutive_n low-motion windows "
                f"(avg abs pixel-diff < {best['threshold']}) with "
                f"context_frames={best['context_frames']}; "
                f"TP requires |model-human| <= {tolerance_sec:g}s"
            ),
            "human_intervention_rule": human_intervention_rule(video_type),
        },
        "confusion_matrix": best["overall"],
        "metrics": best["metrics"],
        "fp_breakdown": best.get("fp_breakdown"),
        "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
        "definitions": TIMED_DEFINITIONS,
        "per_video": [
            {k: v for k, v in row.items() if k != "samples"}
            for row in best["per_video"]
        ],
        "manifest": str(manifest_path),
    }
    (best_dir / "best.json").write_text(
        json.dumps(best_json, indent=2) + "\n", encoding="utf-8"
    )
    (best_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "confusion_matrix": best["overall"],
                "metrics": best["metrics"],
                "fp_breakdown": best.get("fp_breakdown"),
                "parameters": best_json["parameters"],
                "definitions": TIMED_DEFINITIONS,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plot_confusion_matrix(
        counts,
        best_dir / "confusion_matrix.png",
        title=(
            f"Best IMAGE TIMED ({video_type}, ±{tolerance_sec:g}s)  "
            f"ctx={best['context_frames']} "
            f"thr={best['threshold']:g} n={best['consecutive_n']}\n"
            f"acc={best['metrics']['accuracy']:.3f}  "
            f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}"
        ),
    )

    top = grid_sorted[:15]
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [
        f"c{r['context_frames']}/t{r['threshold']:g}/n{r['consecutive_n']}"
        for r in top
    ]
    accs = [r["metrics"]["accuracy"] for r in top]
    ax.bar(range(len(top)), accs, color="#1f77b4")
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Top image-motion configs ({video_type}, tol±{tolerance_sec:g}s)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(type_dir / "top_configs.png", dpi=150)
    plt.close(fig)

    print(
        f"\nBest [{video_type}]: ctx={best['context_frames']} "
        f"thr={best['threshold']:g} n={best['consecutive_n']} "
        f"CM={best['overall']} acc={best['metrics']['accuracy']:.3f}"
    )
    return {
        "video_type": video_type,
        "best": best_json["parameters"],
        "confusion_matrix": best["overall"],
        "metrics": best["metrics"],
        "fp_breakdown": best.get("fp_breakdown"),
        "best_sweep_dir": str(best_dir),
        "num_eval_videos": n_eval_videos,
        "grid_size": len(grid_sorted),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Small timed param sweep for image (pixel) motion intervention."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/home/clear/openpi/data/libero/libero_10_debounce_augmented_curated_2"
            "/manifest.json"
        ),
    )
    parser.add_argument("--samples-per-sec", type=float, default=3.0)
    parser.add_argument(
        "--context-frames",
        type=int,
        nargs="+",
        default=[3, 6, 9, 12, 15],
        help="Window length in samples (÷samples_per_sec → seconds).",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
        help="Mean abs pixel-diff thresholds (0-255 grayscale scale).",
    )
    parser.add_argument(
        "--consecutive-ns",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6],
    )
    parser.add_argument("--tolerance-sec", type=float, default=5.0)
    parser.add_argument(
        "--video-types",
        nargs="+",
        choices=("augmented", "plain"),
        default=["augmented", "plain"],
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("experiments")
        / "motion"
        / f"image_motion_param_sweep_curated2_tol{args.tolerance_sec:g}_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = args.manifest.resolve()
    entries = load_curated_entries(manifest_path)
    print(
        f"IMAGE TIMED sweep on {len(entries)} curated videos -> {output_dir}\n"
        f"video_types={args.video_types}  tolerance=±{args.tolerance_sec:g}s\n"
        f"context={args.context_frames}\n"
        f"thresholds={args.thresholds}\n"
        f"consecutive_ns={args.consecutive_ns}\n"
        f"grid_per_type="
        f"{len(args.context_frames)*len(args.thresholds)*len(args.consecutive_ns)}"
    )

    summaries: dict[str, Any] = {}
    for video_type in args.video_types:
        scored_by_context: dict[int, list[dict[str, Any]]] = {}
        for context_frames in args.context_frames:
            print(f"\n=== scoring {video_type} pixels ctx={context_frames} ===")
            scored_by_context[context_frames] = score_videos_for_context(
                entries,
                video_type=video_type,
                context_frames=context_frames,
                samples_per_sec=args.samples_per_sec,
            )
        summaries[video_type] = run_sweep_for_video_type(
            video_type=video_type,
            type_dir=output_dir / video_type,
            scored_by_context=scored_by_context,
            context_frames_list=args.context_frames,
            thresholds=args.thresholds,
            consecutive_ns=args.consecutive_ns,
            samples_per_sec=args.samples_per_sec,
            tolerance_sec=args.tolerance_sec,
            manifest_path=manifest_path,
        )

    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "signal": "grayscale_mean_abs_pixel_diff",
                "tolerance_sec": args.tolerance_sec,
                "manifest": str(manifest_path),
                "num_entries": len(entries),
                "context_frames": args.context_frames,
                "thresholds": args.thresholds,
                "consecutive_ns": args.consecutive_ns,
                "by_video_type": summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
