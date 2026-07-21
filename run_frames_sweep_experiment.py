#!/usr/bin/env python3
"""Sweep VLM context size (frames per call) and compare F1/accuracy vs consecutive-n."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from config import DEFAULT_CONFIG_PATH, load_config
from experiment_libero10 import (
    DEFAULT_MANIFEST,
    run_frames_context_sweep,
    save_frames_sweep_plots,
)
from model_registry import format_models_help, list_model_keys


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep how many frames the VLM sees per call (1, 2, 3, ...). "
            "Each context size is saved under frames_<N>/ with its own VLM scores "
            "and n-sweep. Writes comparison plots at the sweep root."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Curated dataset manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments"),
        help="Base directory for experiment outputs",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="experiment_frames_sweep_gpt41",
        help="Sweep folder name prefix",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="Existing sweep directory (resume or replot only)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="GPT-4-1",
        help=f"VLM model key (choices: {', '.join(list_model_keys())})",
    )
    parser.add_argument(
        "--scoring-mode",
        choices=("binary", "continuous"),
        default="binary",
        help="Binary 0/1 confidence or continuous 0.0-1.0 score",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Low-confidence threshold (continuous mode)",
    )
    parser.add_argument(
        "--context-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 3, 5],
        help="Frames sent to the VLM per scoring call",
    )
    parser.add_argument(
        "--consecutive-ns",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        help="Sweep of n consecutive low-confidence batches for intervention",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Frame sampling interval in seconds (default: config.json)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Optional config.json for default interval",
    )
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        help="Skip VLM calls (for pipeline testing)",
    )
    parser.add_argument(
        "--force-rescore",
        action="store_true",
        help="Re-run VLM scoring even if cached vlm_scores exist",
    )
    parser.add_argument(
        "--write-overlays",
        action="store_true",
        help="Write overlay videos per context-size subfolder",
    )
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="With --experiment-dir, regenerate comparison plots from saved summaries",
    )
    parser.add_argument(
        "--plot-context-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Only include these frame counts in accuracy/F1 plots (e.g. 3 4 5 6 7)",
    )
    parser.add_argument(
        "--plot-latency-context-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Frame counts for latency plot (default: all available in summary)",
    )
    parser.add_argument(
        "--latency-ylim",
        type=float,
        nargs=2,
        metavar=("YMIN", "YMAX"),
        default=None,
        help="Fixed y-axis range for latency plot (e.g. 2 3)",
    )
    parser.add_argument(
        "--latency-x-ticks",
        type=int,
        nargs="+",
        default=None,
        help="X-axis tick values for latency plot (e.g. 1 2 3 4 5 6 7 8 9 10)",
    )
    parser.add_argument(
        "--no-semantic-context",
        action="store_true",
        help="Do not include prior observation/reasoning in VLM prompts",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List supported models and exit",
    )
    args = parser.parse_args()

    if args.list_models:
        print(format_models_help())
        return

    if args.replot_only:
        if args.experiment_dir is None:
            parser.error("--replot-only requires --experiment-dir")
        sweep_dir = args.experiment_dir.resolve()
        summary_path = sweep_dir / "frames_sweep_summary.json"
        if not summary_path.exists():
            parser.error(f"Missing {summary_path}")
        sweep_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        latency_ylim = (
            (args.latency_ylim[0], args.latency_ylim[1]) if args.latency_ylim else None
        )
        plot_paths = save_frames_sweep_plots(
            sweep_dir,
            sweep_summary,
            plot_context_sizes=args.plot_context_sizes,
            plot_latency_context_sizes=args.plot_latency_context_sizes,
            latency_ylim=latency_ylim,
            latency_x_ticks=args.latency_x_ticks,
        )
        summary_path.write_text(json.dumps(sweep_summary, indent=2), encoding="utf-8")
        print(f"Replot done -> {sweep_dir}")
        for key, path in plot_paths.items():
            print(f"  {key}: {path}")
        return

    file_config = load_config(args.config)
    interval_sec = file_config.sampling_interval if args.interval is None else args.interval

    if args.experiment_dir is not None:
        sweep_dir = args.experiment_dir.resolve()
        if not sweep_dir.is_dir():
            parser.error(f"--experiment-dir does not exist: {sweep_dir}")
        print(f"Resuming frames sweep -> {sweep_dir}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sweep_dir = args.output_dir / f"{args.experiment_name}_{timestamp}"
        print(f"Frames sweep directory -> {sweep_dir.resolve()}")

    print(
        f"Model={args.model}, context_sizes={args.context_sizes}, "
        f"consecutive_ns={args.consecutive_ns}, "
        f"semantic_context={not args.no_semantic_context}"
    )

    sweep_summary = run_frames_context_sweep(
        experiment_dir=sweep_dir,
        manifest_path=args.manifest,
        model=args.model,
        scoring_mode=args.scoring_mode,
        confidence_threshold=args.confidence_threshold,
        context_sizes=args.context_sizes,
        consecutive_ns=args.consecutive_ns,
        interval_sec=interval_sec,
        skip_vlm=args.skip_vlm,
        force_rescore=args.force_rescore,
        write_overlays=args.write_overlays,
        experiment_name=args.experiment_name,
        semantic_context=not args.no_semantic_context,
    )

    print(f"\nDone. Sweep summary -> {sweep_dir / 'frames_sweep_summary.json'}")
    for cs in args.context_sizes:
        entry = sweep_summary["results_by_context_size"][str(cs)]
        mean_lat = entry.get("mean_vlm_latency_sec")
        lat_str = f"{mean_lat:.3f}s" if mean_lat is not None else "n/a"
        print(f"  frames_{cs}: mean VLM latency={lat_str}, dir={entry['experiment_dir']}")

    plot_paths = sweep_summary.get("plot_paths", {})
    for key, path in plot_paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
