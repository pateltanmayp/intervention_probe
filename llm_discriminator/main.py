#!/usr/bin/env python3
"""Score task completion confidence over time using a VLM on sampled video frames."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .config import DEFAULT_CONFIG_PATH, ExperimentConfig, load_config
    from .model_registry import DEFAULT_MODEL, format_models_help, list_model_keys, resolve_model
    from .vlm_client import create_vlm_client
    from .video_processor import ExtractedFrame, extract_frames, iter_frame_batches, load_frames
else:
    from config import DEFAULT_CONFIG_PATH, ExperimentConfig, load_config
    from model_registry import DEFAULT_MODEL, format_models_help, list_model_keys, resolve_model
    from vlm_client import create_vlm_client
    from video_processor import ExtractedFrame, extract_frames, iter_frame_batches, load_frames

INTERVENTION_CONSECUTIVE_ZEROS = 5
BUNDLE_DIR = Path(__file__).resolve().parent


@dataclass
class BatchEvaluation:
    center_time_sec: float
    frame_times_sec: list[float]
    frame_paths: list[str]
    confidence: int
    observation: str
    reasoning: str
    raw_response: str = ""

    def to_dict(self) -> dict:
        return {
            "center_time_sec": self.center_time_sec,
            "frame_times_sec": self.frame_times_sec,
            "frame_paths": self.frame_paths,
            "confidence": self.confidence,
            "observation": self.observation,
            "reasoning": self.reasoning,
            "raw_response": self.raw_response,
        }


def _log_batch_evaluation(
    batch: BatchEvaluation,
    batch_index: int,
    total_batches: int,
    log_file: Path | None = None,
) -> None:
    header = (
        f"[batch {batch_index}/{total_batches}] "
        f"t={batch.center_time_sec:.1f}s  "
        f"frames={batch.frame_times_sec}  "
        f"confidence={batch.confidence}"
    )
    print(header)
    print(f"  observation: {batch.observation or '(empty)'}")
    print(f"  reasoning:   {batch.reasoning or '(empty)'}")

    if log_file is None:
        return

    with log_file.open("a", encoding="utf-8") as f:
        f.write(header + "\n")
        f.write(f"  frame_paths: {batch.frame_paths}\n")
        f.write(f"  observation: {batch.observation or '(empty)'}\n")
        f.write(f"  reasoning:   {batch.reasoning or '(empty)'}\n")
        if batch.raw_response:
            f.write(f"  raw_response: {batch.raw_response}\n")
        else:
            f.write("  raw_response: (empty)\n")
        f.write("\n")


def _confidence_at_time(
    t_sec: float,
    batch_results: list[BatchEvaluation],
    intervention_time_sec: float | None = None,
) -> int:
    if intervention_time_sec is not None and t_sec >= intervention_time_sec:
        return 0
    if not batch_results:
        return 0
    batch_times = [b.center_time_sec for b in batch_results]
    idx = int(np.argmin([abs(bt - t_sec) for bt in batch_times]))
    return batch_results[idx].confidence


def _skipped_batch(
    window: list[ExtractedFrame],
    center_t: float,
) -> BatchEvaluation:
    return BatchEvaluation(
        center_time_sec=center_t,
        frame_times_sec=[f.timestamp_sec for f in window],
        frame_paths=[str(f.path) for f in window],
        confidence=0,
        observation="",
        reasoning="intervention required (VLM skipped)",
    )


def write_confidence_plot(
    batch_results: list[BatchEvaluation],
    output_path: Path,
    task: str,
    intervention_time_sec: float | None = None,
) -> None:
    times = [b.center_time_sec for b in batch_results]
    scores = [b.confidence for b in batch_results]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.step(times, scores, where="mid", linewidth=2, color="#2563eb")
    ax.scatter(times, scores, s=40, color="#2563eb", zorder=3)
    if intervention_time_sec is not None:
        ax.axvline(
            intervention_time_sec,
            color="#dc2626",
            linewidth=2,
            linestyle="--",
            label=f"Intervention required (t={intervention_time_sec:.1f}s)",
        )
        ax.legend(loc="upper right")
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([0, 1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Confidence")
    ax.set_title(f"VLM confidence over time\nTask: {task[:80]}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_overlay_video(
    video_path: Path,
    batch_results: list[BatchEvaluation],
    output_path: Path,
    intervention_time_sec: float | None = None,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t_sec = frame_idx / fps
        confidence = _confidence_at_time(t_sec, batch_results, intervention_time_sec)
        intervention_active = (
            intervention_time_sec is not None and t_sec >= intervention_time_sec
        )

        if intervention_active:
            box_h = 88
            cv2.rectangle(frame, (8, 8), (620, 8 + box_h), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"INTERVENTION REQUIRED  (t={intervention_time_sec:.1f}s)",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"confidence=0  t={t_sec:.1f}s",
                (16, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            label = f"confidence={confidence}  t={t_sec:.1f}s"
            color = (0, 200, 0) if confidence == 1 else (0, 0, 255)
            cv2.rectangle(frame, (8, 8), (420, 52), (0, 0, 0), -1)
            cv2.putText(
                frame,
                label,
                (16, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
                cv2.LINE_AA,
            )
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def _video_output_dir(
    video_path: Path,
    base_dir: Path | None = None,
) -> Path:
    root = base_dir or BUNDLE_DIR / "output"
    return root / video_path.stem


def _model_output_dir(video_output_dir: Path, model: str) -> Path:
    return video_output_dir / model


def _model_run_complete(model_output_dir: Path) -> bool:
    return (model_output_dir / "results.json").is_file()


def _ensure_frames(
    video_path: Path,
    frames_dir: Path,
    interval_sec: float,
) -> list[ExtractedFrame]:
    existing = load_frames(frames_dir)
    if existing is not None:
        print(f"Reusing {len(existing)} existing frames from {frames_dir}")
        return existing

    print(f"Extracting frames every {interval_sec}s -> {frames_dir}")
    frames = extract_frames(video_path, frames_dir, interval_sec=interval_sec)
    print(f"Extracted {len(frames)} frames")
    return frames


def _resolve_settings(
    config: ExperimentConfig,
    *,
    interval: float | None,
    context_size: int | None,
    model: str | None,
    skip_vlm: bool | None,
) -> ExperimentConfig:
    """CLI flags override config file values when provided."""
    return ExperimentConfig(
        model=config.model if model is None else model,
        sampling_interval=config.sampling_interval if interval is None else interval,
        context_size=config.context_size if context_size is None else context_size,
        output_base_dir=config.output_base_dir,
        skip_vlm=config.skip_vlm if skip_vlm is None else skip_vlm,
    )


def run_model(
    video_path: Path,
    task: str,
    *,
    model: str,
    frames: list[ExtractedFrame],
    model_output_dir: Path,
    video_output_dir: Path,
    frames_dir: Path,
    batch_size: int,
    skip_vlm: bool = False,
    config: ExperimentConfig | None = None,
    config_path: Path | None = None,
) -> dict:
    """Score one model and write model-specific outputs."""
    cfg = config or ExperimentConfig(model=model, context_size=batch_size, skip_vlm=skip_vlm)
    model_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Model: {model} ===")
    print(f"Output directory -> {model_output_dir}")

    batches = iter_frame_batches(frames, batch_size=batch_size)
    batch_results: list[BatchEvaluation] = []
    intervention_time_sec: float | None = None
    consecutive_zeros = 0
    pipeline_log_path = model_output_dir / "pipeline.log"
    pipeline_log_path.write_text(
        "\n".join(
            [
                "Discriminator pipeline log",
                f"config: {json.dumps(cfg.to_dict())}",
                f"video: {video_path}",
                f"task: {task}",
                f"model: {model}",
                f"sampling_interval_sec: {cfg.sampling_interval}",
                f"context_size: {batch_size}",
                f"intervention_consecutive_zeros: {INTERVENTION_CONSECUTIVE_ZEROS}",
                f"num_batches: {len(batches)}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    client = None if skip_vlm else create_vlm_client(model)
    provider = resolve_model(model).provider if not skip_vlm else ""
    batch_delay_sec = 1.0 if provider == "zhipu" else 0.0

    if skip_vlm:
        print("Skipping VLM calls (--skip-vlm); using placeholder values.")
    else:
        print(f"Scoring {len(batches)} batches of {batch_size} frames with {model}...")

    for i, (window, center_t) in enumerate(batches):
        if intervention_time_sec is not None:
            batch = _skipped_batch(window, center_t)
            batch_results.append(batch)
            _log_batch_evaluation(batch, i + 1, len(batches), pipeline_log_path)
            continue

        if skip_vlm:
            batch = BatchEvaluation(
                center_time_sec=center_t,
                frame_times_sec=[f.timestamp_sec for f in window],
                frame_paths=[str(f.path) for f in window],
                confidence=0,
                observation="",
                reasoning="",
            )
        else:
            paths = [f.path for f in window]
            timestamps = [f.timestamp_sec for f in window]
            result = client.score_frames(paths, task, timestamps=timestamps)
            batch = BatchEvaluation(
                center_time_sec=center_t,
                frame_times_sec=timestamps,
                frame_paths=[str(p) for p in paths],
                confidence=result.confidence,
                observation=result.observation,
                reasoning=result.reasoning,
                raw_response=result.raw_response,
            )

        batch_results.append(batch)
        _log_batch_evaluation(batch, i + 1, len(batches), pipeline_log_path)

        if batch.confidence == 0:
            consecutive_zeros += 1
            if consecutive_zeros >= INTERVENTION_CONSECUTIVE_ZEROS:
                intervention_time_sec = center_t
                msg = (
                    f"Intervention required at t={center_t:.1f}s "
                    f"({INTERVENTION_CONSECUTIVE_ZEROS} consecutive zeros); "
                    f"skipping remaining VLM calls"
                )
                print(msg)
                with pipeline_log_path.open("a", encoding="utf-8") as f:
                    f.write(msg + "\n\n")
        else:
            consecutive_zeros = 0

        if (
            batch_delay_sec > 0
            and intervention_time_sec is None
            and not skip_vlm
            and i < len(batches) - 1
        ):
            time.sleep(batch_delay_sec)

    print(f"Saved pipeline log -> {pipeline_log_path}")

    plot_path = model_output_dir / "confidence_plot.png"
    write_confidence_plot(
        batch_results, plot_path, task, intervention_time_sec=intervention_time_sec
    )
    print(f"Saved plot -> {plot_path}")

    overlay_path = model_output_dir / "confidence_overlay.mp4"
    write_overlay_video(
        video_path,
        batch_results,
        overlay_path,
        intervention_time_sec=intervention_time_sec,
    )
    print(f"Saved overlay video -> {overlay_path}")

    results = {
        "video": str(video_path),
        "video_name": video_path.name,
        "task": task,
        "model": model,
        "settings": cfg.to_dict(),
        "config_path": str(config_path) if config_path is not None else None,
        "num_frames": len(frames),
        "intervention_time_sec": intervention_time_sec,
        "intervention_consecutive_zeros": INTERVENTION_CONSECUTIVE_ZEROS,
        "evaluations": [b.to_dict() for b in batch_results],
        "outputs": {
            "directory": str(model_output_dir),
            "video_directory": str(video_output_dir),
            "frames_dir": str(frames_dir),
            "plot": str(plot_path),
            "overlay_video": str(overlay_path),
            "pipeline_log": str(pipeline_log_path),
            "results_json": str(model_output_dir / "results.json"),
        },
    }
    results_path = model_output_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results -> {results_path}")
    return results


def run(
    video_path: Path,
    task: str,
    *,
    models: list[str] | None = None,
    interval_sec: float = 1.0,
    batch_size: int = 5,
    model: str = DEFAULT_MODEL,
    video_output_dir: Path | None = None,
    skip_vlm: bool = False,
    force_rerun: bool = False,
    config: ExperimentConfig | None = None,
    config_path: Path | None = None,
) -> dict:
    video_path = video_path.resolve()
    cfg = config or ExperimentConfig(
        model=model,
        sampling_interval=interval_sec,
        context_size=batch_size,
        skip_vlm=skip_vlm,
    )
    interval_sec = cfg.sampling_interval
    batch_size = cfg.context_size
    skip_vlm = cfg.skip_vlm
    model_names = models or [cfg.model]

    for model_name in model_names:
        resolve_model(model_name)

    default_output_base = Path(cfg.output_base_dir)
    if not default_output_base.is_absolute():
        default_output_base = BUNDLE_DIR / default_output_base
    video_output_dir = (
        video_output_dir or _video_output_dir(video_path, default_output_base)
    ).resolve()
    frames_dir = video_output_dir / "frames"

    print(
        f"Settings: models={model_names}, sampling_interval={interval_sec}s, "
        f"context_size={batch_size}"
    )
    if config_path is not None:
        print(f"Config file: {config_path}")
    print(f"Video output directory -> {video_output_dir}")

    video_output_dir.mkdir(parents=True, exist_ok=True)
    frames = _ensure_frames(video_path, frames_dir, interval_sec)

    all_results: dict[str, dict] = {}
    skipped: list[str] = []

    for model_name in model_names:
        model_output_dir = _model_output_dir(video_output_dir, model_name)
        if _model_run_complete(model_output_dir) and not force_rerun:
            print(f"Skipping {model_name} — output exists at {model_output_dir}")
            skipped.append(model_name)
            continue

        model_cfg = ExperimentConfig(
            model=model_name,
            sampling_interval=cfg.sampling_interval,
            context_size=cfg.context_size,
            output_base_dir=cfg.output_base_dir,
            skip_vlm=cfg.skip_vlm,
        )
        all_results[model_name] = run_model(
            video_path,
            task,
            model=model_name,
            frames=frames,
            model_output_dir=model_output_dir,
            video_output_dir=video_output_dir,
            frames_dir=frames_dir,
            batch_size=batch_size,
            skip_vlm=skip_vlm,
            config=model_cfg,
            config_path=config_path,
        )

    summary = {
        "video": str(video_path),
        "video_name": video_path.name,
        "task": task,
        "video_output_dir": str(video_output_dir),
        "frames_dir": str(frames_dir),
        "models_requested": model_names,
        "models_ran": list(all_results.keys()),
        "models_skipped": skipped,
        "force_rerun": force_rerun,
        "results_by_model": all_results,
    }

    if len(model_names) == 1 and model_names[0] in all_results:
        return all_results[model_names[0]]

    if skipped and not all_results:
        print(f"All models skipped ({', '.join(skipped)}). Use --force-rerun to rerun.")

    return summary


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to settings JSON (default: {DEFAULT_CONFIG_PATH})",
    )
    pre_parser.add_argument(
        "--list-models",
        action="store_true",
        help="List supported VLM models and exit",
    )
    pre_args, _ = pre_parser.parse_known_args()

    if pre_args.list_models:
        print(format_models_help())
        return

    file_config = load_config(pre_args.config)

    parser = argparse.ArgumentParser(
        description="VLM-based task confidence scorer for robot videos.",
        parents=[pre_parser],
    )
    parser.add_argument("video", type=Path, help="Input MP4 path")
    parser.add_argument("task", type=str, help="Task description to evaluate")
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help=f"Seconds between sampled frames (config default: {file_config.sampling_interval})",
    )
    parser.add_argument(
        "--context-size",
        "--batch-size",
        dest="context_size",
        type=int,
        default=None,
        help=f"Frames sent to the VLM per request (config default: {file_config.context_size})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            f"Single VLM model (config default: {file_config.model}). "
            f"Use --models to run several. Choices: {', '.join(list_model_keys())}"
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Run multiple models (e.g. --models gpt-4o Step-1o Hunyuan-standard-Vision)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Video output directory (default: <output_base_dir>/<video_stem>/)",
    )
    parser.add_argument(
        "--output-base-dir",
        type=Path,
        default=None,
        help=f"Base output folder from config: {file_config.output_base_dir}",
    )
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        default=None,
        help="Skip VLM calls (overrides config skip_vlm)",
    )
    parser.add_argument(
        "--no-skip-vlm",
        action="store_false",
        dest="skip_vlm",
        help="Call the VLM even if config has skip_vlm=true",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Rerun models even when results.json already exists",
    )
    args = parser.parse_args()

    if args.models and args.model:
        parser.error("Use only one of --model or --models")

    settings = _resolve_settings(
        file_config,
        interval=args.interval,
        context_size=args.context_size,
        model=args.model,
        skip_vlm=args.skip_vlm,
    )

    models = args.models
    if models is None:
        models = [settings.model]

    if args.output_base_dir is not None:
        output_base = args.output_base_dir
    else:
        output_base = Path(settings.output_base_dir)
        if not output_base.is_absolute():
            output_base = BUNDLE_DIR / output_base
    video_output_dir = args.output_dir or _video_output_dir(args.video.resolve(), output_base)

    run(
        args.video,
        args.task,
        models=models,
        video_output_dir=video_output_dir,
        config=settings,
        config_path=pre_args.config.resolve(),
        force_rerun=args.force_rerun,
    )


if __name__ == "__main__":
    main()
