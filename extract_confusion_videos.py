#!/usr/bin/env python3
"""Export overlay videos for TP/FP/FN/TN subsets at a given policy threshold."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiment_libero10 import (
    export_confusion_category_overlays,
    export_n_overlays,
    export_window_confusion_category_overlays,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export overlay videos for all videos, or a confusion-matrix "
            "category (TP/FP/FN/TN), at a given consecutive-n or moving-window size."
        )
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help="Experiment directory with vlm_scores/ and policy confusion matrix",
    )
    parser.add_argument(
        "--policy",
        choices=("consecutive", "moving_window"),
        default="consecutive",
        help="Intervention policy used for the confusion matrix (default: consecutive)",
    )
    parser.add_argument(
        "--consecutive-n",
        type=int,
        default=None,
        help="Consecutive low-confidence threshold (required for consecutive policy)",
    )
    parser.add_argument(
        "--window-n",
        type=int,
        default=None,
        help="Moving-window size (required for moving_window policy)",
    )
    parser.add_argument(
        "--category",
        choices=("ALL", "TP", "FP", "FN", "TN"),
        default="ALL",
        help="Confusion matrix category to export (default: ALL)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: policy-specific overlays folder)",
    )
    args = parser.parse_args()

    experiment_dir = args.experiment_dir.resolve()

    if args.policy == "consecutive":
        if args.consecutive_n is None:
            parser.error("--consecutive-n is required for consecutive policy")
        threshold = args.consecutive_n
        threshold_label = f"n_{threshold}"
        if args.category == "ALL":
            manifest = export_n_overlays(
                experiment_dir,
                threshold,
                output_dir=args.output_dir.resolve() if args.output_dir else None,
            )
            out_dir = args.output_dir or (experiment_dir / f"n_{threshold}" / "overlays")
        else:
            manifest = export_confusion_category_overlays(
                experiment_dir,
                threshold,
                args.category,
                output_dir=args.output_dir.resolve() if args.output_dir else None,
            )
            out_dir = args.output_dir or (
                experiment_dir / f"n_{threshold}" / f"{args.category.lower()}_overlays"
            )
    else:
        if args.window_n is None:
            parser.error("--window-n is required for moving_window policy")
        threshold = args.window_n
        threshold_label = f"window_{threshold}"
        if args.category == "ALL":
            parser.error("moving_window policy requires --category TP/FP/FN/TN")
        manifest = export_window_confusion_category_overlays(
            experiment_dir,
            threshold,
            args.category,
            output_dir=args.output_dir.resolve() if args.output_dir else None,
        )
        out_dir = args.output_dir or (
            experiment_dir / f"window_{threshold}" / f"{args.category.lower()}_overlays"
        )

    if args.category == "ALL":
        print(f"Exported {manifest['num_videos']} overlays -> {out_dir}")
        print(f"Manifest -> {out_dir / 'overlays_manifest.json'}")
    else:
        print(
            f"Exported {manifest['num_videos']} {args.category} videos ({threshold_label}) -> {out_dir}"
        )
        print(f"Manifest -> {out_dir / f'{args.category.lower()}_manifest.json'}")

    for entry in manifest["videos"]:
        print(
            f"  {entry['video']}: intervention @ "
            f"{entry.get('intervention_time_sec', 'n/a')}s -> {entry['overlay_path']}"
        )


if __name__ == "__main__":
    main()
