#!/usr/bin/env python3
"""Evaluate moving-window average intervention policy on a frames-sweep experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_libero10 import (
    analyze_moving_window_on_frames_sweep,
    save_moving_window_plots,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run moving-window intervention analysis on a frames-sweep experiment. "
            "Intervenes when the mean confidence over the past window_n frames "
            "is strictly below the confidence threshold."
        )
    )
    parser.add_argument(
        "--sweep-dir",
        type=Path,
        required=True,
        help="Frames sweep experiment directory (contains frames_4/, frames_5/, etc.)",
    )
    parser.add_argument(
        "--window-ns",
        type=int,
        nargs="+",
        default=list(range(1, 11)),
        help="Moving window sizes to evaluate (default: 1..10)",
    )
    parser.add_argument(
        "--plot-context-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Only plot these VLM context sizes (default: all in sweep summary)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.3,
        help="Intervene when window mean confidence is below this (default: 0.3)",
    )
    parser.add_argument(
        "--skip-before-sec",
        type=float,
        default=0.0,
        help="Exclude frames before this time from the moving window (default: 0)",
    )
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Regenerate plots from existing moving_window_analysis.json",
    )
    args = parser.parse_args()

    sweep_dir = args.sweep_dir.resolve()
    analysis_path = sweep_dir / "moving_window_analysis.json"

    if args.replot_only:
        if not analysis_path.exists():
            parser.error(f"Missing {analysis_path}")
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    else:
        analysis = analyze_moving_window_on_frames_sweep(
            sweep_dir,
            window_ns=args.window_ns,
            confidence_threshold=args.confidence_threshold,
            skip_before_sec=args.skip_before_sec,
        )
        analysis_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    plot_paths = save_moving_window_plots(
        sweep_dir,
        analysis,
        plot_context_sizes=args.plot_context_sizes,
    )
    analysis_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    print(f"Moving-window analysis -> {analysis_path}")
    for cs in analysis.get("context_sizes", []):
        print(f"  frames_{cs}:")
        for w in analysis.get("window_ns", []):
            entry = analysis["results_by_context_size"][str(cs)]["results_by_window"][str(w)]
            m = entry["metrics"]
            print(
                f"    window={w}: acc={m['accuracy']:.3f} f1={m['f1']:.3f} "
                f"TP={entry['overall']['TP']} FP={entry['overall']['FP']} "
                f"FN={entry['overall']['FN']} TN={entry['overall']['TN']}"
            )
    for key, path in plot_paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
