#!/usr/bin/env python3
"""Run LIBERO-10 curated VLM discriminator experiment."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from config import DEFAULT_CONFIG_PATH, load_config
from experiment_libero10 import DEFAULT_MANIFEST, append_consecutive_ns, generate_experiment_overlays, run_experiment
from model_registry import format_models_help, list_model_keys


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate VLM discriminator on curated LIBERO-10 videos. "
            "Scores the full video (no VLM early-stop), sweeps consecutive-n "
            "intervention policy, and writes confusion matrices + latency."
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
        default="experiment_01_binary_gpt41",
        help="Experiment folder name",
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
        help="For continuous mode: single low-confidence threshold (ignored if --confidence-thresholds is set)",
    )
    parser.add_argument(
        "--confidence-thresholds",
        type=float,
        nargs="+",
        default=None,
        help="For continuous mode: sweep multiple low-confidence thresholds post-hoc from cached scores",
    )
    parser.add_argument(
        "--consecutive-ns",
        type=int,
        nargs="+",
        default=[3, 4, 5, 6, 7],
        help="Sweep of n consecutive low-confidence batches for intervention",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Frame sampling interval in seconds (default: config.json)",
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=None,
        help="Frames per VLM request (default: config.json)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Optional config.json for default interval/context-size",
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
        help="Write one shared overlay per video under experiment_dir/overlays/",
    )
    parser.add_argument(
        "--write-overlays-only",
        action="store_true",
        help="Only write overlays for --experiment-dir (uses cached frames + vlm_scores)",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="Existing experiment directory (resume VLM scoring or use with --append-ns)",
    )
    parser.add_argument(
        "--append-ns",
        type=int,
        nargs="+",
        default=None,
        help="Append n-sweep results to --experiment-dir using cached VLM scores",
    )
    parser.add_argument(
        "--overwrite-ns",
        action="store_true",
        help="With --append-ns, recompute n values already present in summary.json",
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

    if args.write_overlays_only:
        if args.experiment_dir is None:
            parser.error("--write-overlays-only requires --experiment-dir")
        experiment_dir = args.experiment_dir.resolve()
        print(f"Writing overlays -> {experiment_dir / 'overlays'}")
        overlay_paths = generate_experiment_overlays(experiment_dir)
        print(f"Done. Wrote {len(overlay_paths)} overlay videos.")
        print(f"Index -> {experiment_dir / 'overlays.json'}")
        return

    file_config = load_config(args.config)
    interval_sec = file_config.sampling_interval if args.interval is None else args.interval
    batch_size = file_config.context_size if args.context_size is None else args.context_size
    confidence_thresholds = args.confidence_thresholds
    if confidence_thresholds is None:
        confidence_thresholds = [args.confidence_threshold]

    if args.append_ns is not None:
        if args.experiment_dir is None:
            parser.error("--append-ns requires --experiment-dir")
        experiment_dir = args.experiment_dir.resolve()
        print(f"Appending n={args.append_ns} to {experiment_dir}")
        summary = append_consecutive_ns(
            experiment_dir,
            args.append_ns,
            overwrite=args.overwrite_ns,
        )
    elif args.experiment_dir is not None:
        experiment_dir = args.experiment_dir.resolve()
        if not experiment_dir.is_dir():
            parser.error(f"--experiment-dir does not exist: {experiment_dir}")

        print(f"Resuming experiment -> {experiment_dir}")
        print(
            f"Model={args.model}, scoring_mode={args.scoring_mode}, "
            f"consecutive_ns={args.consecutive_ns}, "
            f"confidence_thresholds={confidence_thresholds}"
        )

        summary = run_experiment(
            experiment_dir=experiment_dir,
            manifest_path=args.manifest,
            model=args.model,
            scoring_mode=args.scoring_mode,
            confidence_threshold=confidence_thresholds[0],
            confidence_thresholds=confidence_thresholds,
            consecutive_ns=args.consecutive_ns,
            interval_sec=interval_sec,
            batch_size=batch_size,
            skip_vlm=args.skip_vlm,
            force_rescore=args.force_rescore,
            write_overlays=args.write_overlays,
            experiment_name=args.experiment_name,
            semantic_context=not args.no_semantic_context,
        )
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_dir = args.output_dir / f"{args.experiment_name}_{timestamp}"

        print(f"Experiment directory -> {experiment_dir.resolve()}")
        print(
            f"Model={args.model}, scoring_mode={args.scoring_mode}, "
            f"consecutive_ns={args.consecutive_ns}, "
            f"confidence_thresholds={confidence_thresholds}"
        )

        summary = run_experiment(
            experiment_dir=experiment_dir,
            manifest_path=args.manifest,
            model=args.model,
            scoring_mode=args.scoring_mode,
            confidence_threshold=confidence_thresholds[0],
            confidence_thresholds=confidence_thresholds,
            consecutive_ns=args.consecutive_ns,
            interval_sec=interval_sec,
            batch_size=batch_size,
            skip_vlm=args.skip_vlm,
            force_rescore=args.force_rescore,
            write_overlays=args.write_overlays,
            experiment_name=args.experiment_name,
            semantic_context=not args.no_semantic_context,
        )

    print(f"\nDone. Summary -> {experiment_dir / 'summary.json'}")
    if summary.get("results_by_threshold"):
        for threshold, results_by_n in summary["results_by_threshold"].items():
            print(f"  threshold={threshold}:")
            for n, result in sorted(results_by_n.items(), key=lambda item: int(item[0])):
                counts = result["overall"]
                metrics = result["metrics"]
                f1 = metrics["f1"]
                f1_str = f"{f1:.3f}" if f1 is not None else "None"
                acc = metrics["accuracy"]
                acc_str = f"{acc:.3f}" if acc is not None else "None"
                print(
                    f"    n={n}: TP={counts['TP']} FP={counts['FP']} "
                    f"FN={counts['FN']} TN={counts['TN']} "
                    f"acc={acc_str} f1={f1_str}"
                )
    else:
        for n, result in summary["results_by_n"].items():
            counts = result["overall"]
            metrics = result["metrics"]
            acc = metrics["accuracy"]
            f1 = metrics["f1"]
            acc_str = f"{acc:.3f}" if acc is not None else "None"
            f1_str = f"{f1:.3f}" if f1 is not None else "None"
            print(
                f"  n={n}: TP={counts['TP']} FP={counts['FP']} "
                f"FN={counts['FN']} TN={counts['TN']} "
                f"acc={acc_str} f1={f1_str}"
            )


if __name__ == "__main__":
    main()
