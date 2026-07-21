#!/usr/bin/env python3
"""Motion-threshold intervention via absolute pixel difference in a sliding window.

For each window ending at time t:
  1. Sample frames at ``samples_per_sec`` over the past ``window_sec`` seconds
     (default 3 Hz → 9 frames in a 3s window, matching source video FPS).
  2. Compare the last frame against every earlier frame in the window with mean
     absolute pixel difference (grayscale).
  3. Average those differences. If the average is strictly below ``threshold``,
     intervene.

This is a simple intensity-change / motion proxy (not dense optical flow).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class MotionInterventionConfig:
    window_sec: float = 3.0
    samples_per_sec: float = 3.0
    threshold: float = 2.5
    """Mean absolute grayscale pixel difference (0-255 scale)."""

    @property
    def window_frames(self) -> int:
        n = int(round(self.window_sec * self.samples_per_sec))
        if n < 2:
            raise ValueError("window must contain at least 2 samples")
        return n


@dataclass
class MotionSample:
    time_sec: float
    avg_motion: float | None
    """None until a full window is available."""
    intervene: bool
    is_first_intervention: bool


def _sample_indices_for_times(
    frame_times: list[float],
    query_times: list[float],
) -> list[int]:
    """Nearest-frame index for each query time."""
    times = np.asarray(frame_times, dtype=np.float64)
    out: list[int] = []
    for t in query_times:
        out.append(int(np.argmin(np.abs(times - t))))
    return out


def load_video_frames(video_path: Path) -> tuple[list[np.ndarray], list[float], float]:
    """Return (bgr_frames, timestamps_sec, native_fps)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 3.0
    frames: list[np.ndarray] = []
    times: list[float] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        times.append(idx / native_fps)
        idx += 1
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {video_path}")
    return frames, times, native_fps


def resample_grayscale(
    frames_bgr: list[np.ndarray],
    frame_times: list[float],
    samples_per_sec: float,
) -> tuple[list[np.ndarray], list[float], list[np.ndarray]]:
    """Resample to a uniform grid; returns gray, sample_times, bgr."""
    duration = frame_times[-1]
    step = 1.0 / samples_per_sec
    query_times: list[float] = []
    t = 0.0
    # include end of video
    while t <= duration + 1e-9:
        query_times.append(round(t, 6))
        t += step
    idxs = _sample_indices_for_times(frame_times, query_times)
    gray: list[np.ndarray] = []
    bgr: list[np.ndarray] = []
    for i in idxs:
        bgr.append(frames_bgr[i])
        gray.append(cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2GRAY))
    return gray, query_times, bgr


def window_avg_abs_diff(gray_window: list[np.ndarray]) -> float:
    """Average mean-abs-diff between the last frame and every earlier frame."""
    if len(gray_window) < 2:
        raise ValueError("Need at least 2 frames in window")
    last = gray_window[-1].astype(np.float32)
    diffs = [
        float(np.mean(np.abs(frame.astype(np.float32) - last)))
        for frame in gray_window[:-1]
    ]
    return float(np.mean(diffs))


def run_motion_intervention(
    video_path: Path,
    config: MotionInterventionConfig,
) -> dict[str, Any]:
    """Compute sliding-window motion scores and intervention decision."""
    frames_bgr, frame_times, native_fps = load_video_frames(video_path)
    gray, sample_times, sampled_bgr = resample_grayscale(
        frames_bgr, frame_times, config.samples_per_sec
    )
    w = config.window_frames
    samples: list[MotionSample] = []
    first_intervention_time: float | None = None

    for end in range(len(gray)):
        t_sec = sample_times[end]
        if end + 1 < w:
            samples.append(
                MotionSample(
                    time_sec=t_sec,
                    avg_motion=None,
                    intervene=False,
                    is_first_intervention=False,
                )
            )
            continue

        window = gray[end + 1 - w : end + 1]
        avg = window_avg_abs_diff(window)
        intervene = avg < config.threshold
        is_first = False
        if intervene and first_intervention_time is None:
            first_intervention_time = t_sec
            is_first = True
        samples.append(
            MotionSample(
                time_sec=t_sec,
                avg_motion=avg,
                intervene=intervene,
                is_first_intervention=is_first,
            )
        )

    motion_vals = [s.avg_motion for s in samples if s.avg_motion is not None]
    return {
        "video_path": str(video_path.resolve()),
        "video_name": video_path.name,
        "native_fps": native_fps,
        "config": asdict(config),
        "window_frames": w,
        "num_samples": len(samples),
        "intervened": first_intervention_time is not None,
        "intervention_time_sec": first_intervention_time,
        "motion_stats": {
            "min": float(np.min(motion_vals)) if motion_vals else None,
            "max": float(np.max(motion_vals)) if motion_vals else None,
            "mean": float(np.mean(motion_vals)) if motion_vals else None,
            "median": float(np.median(motion_vals)) if motion_vals else None,
        },
        "samples": [asdict(s) for s in samples],
        "_sampled_bgr": sampled_bgr,  # kept for overlay writer; stripped on save
    }


def write_motion_overlay(
    result: dict[str, Any],
    output_path: Path,
    *,
    config: MotionInterventionConfig,
) -> None:
    """Write an overlay video showing avg motion + intervene decision per sample."""
    sampled_bgr: list[np.ndarray] = result["_sampled_bgr"]
    samples = [MotionSample(**{k: v for k, v in s.items()}) for s in result["samples"]]
    if not sampled_bgr:
        raise ValueError("No sampled frames to write")

    h, w = sampled_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path), fourcc, config.samples_per_sec, (w, h)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer for {output_path}")

    for frame, sample in zip(sampled_bgr, samples):
        canvas = frame.copy()
        # banner
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 78), (0, 0, 0), -1)
        canvas = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)

        motion_txt = (
            f"avg motion: {sample.avg_motion:.2f}"
            if sample.avg_motion is not None
            else "avg motion: (warming up)"
        )
        if sample.avg_motion is None:
            decision = "decision: n/a"
            color = (200, 200, 200)
        elif sample.intervene:
            decision = f"INTERVENE (avg < {config.threshold:g})"
            color = (0, 0, 255)
        else:
            decision = f"OK (avg >= {config.threshold:g})"
            color = (0, 220, 0)

        cv2.putText(
            canvas,
            f"t={sample.time_sec:.1f}s  window={config.window_sec:g}s @ {config.samples_per_sec:g} Hz",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            motion_txt,
            (10, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            decision,
            (10, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        if sample.is_first_intervention:
            cv2.putText(
                canvas,
                "FIRST INTERVENTION",
                (10, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        writer.write(canvas)

    writer.release()


def load_fp_fn_videos_from_n5(
    confusion_json: Path,
    curated_manifest: Path,
    *,
    labels: tuple[str, ...] = ("FP", "FN"),
    video_type: str = "augmented",
) -> list[dict[str, Any]]:
    """Resolve curated video paths for timed FP/FN entries.

    ``video_type`` is ``augmented`` (``path``) or ``plain`` (``path_plain``).
    """
    if video_type not in {"augmented", "plain"}:
        raise ValueError("video_type must be 'augmented' or 'plain'")
    cm = json.loads(confusion_json.read_text(encoding="utf-8"))
    man = json.loads(curated_manifest.read_text(encoding="utf-8"))
    by_name = {Path(e["path"]).name: e for e in man["entries"]}
    path_key = "path" if video_type == "augmented" else "path_plain"
    rows: list[dict[str, Any]] = []
    for entry in cm.get("per_video", []):
        label = entry.get("timed_label")
        if label not in labels:
            continue
        name = entry["video"]
        if name not in by_name:
            raise KeyError(f"{name} missing from curated manifest")
        src = by_name[name]
        video_path = src.get(path_key)
        if not video_path:
            raise KeyError(f"{name} missing {path_key} in curated manifest")
        rows.append(
            {
                "timed_label": label,
                "video": name,
                "video_type": video_type,
                "path": video_path,
                "task": entry.get("task"),
                "ground_truth_outcome": entry.get("ground_truth_outcome"),
                "human_intervention_time_sec": entry.get("human_intervention_time_sec"),
                "model_intervention_time_sec": entry.get("intervention_time_sec"),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Motion-threshold intervention overlays (abs pixel difference)."
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=3.0,
        help="Sliding window length in seconds (default: 3)",
    )
    parser.add_argument(
        "--samples-per-sec",
        type=float,
        default=3.0,
        help="Uniform sampling rate inside the window (default: 3, matching source video FPS)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.5,
        help=(
            "Intervene when mean abs pixel diff across the window is below this "
            "(grayscale 0-255). Default 2.5 from FP/FN motion survey."
        ),
    )
    parser.add_argument(
        "--confusion-json",
        type=Path,
        default=Path(
            "experiments/experiment_frames_sweep_gpt41_debounce_augmented_2_20260713_151950"
            "/frames_5/n_5/confusion_matrix_tol10.json"
        ),
        help="Timed confusion matrix JSON used to select FP/FN videos",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/home/clear/openpi/data/libero/libero_10_debounce_augmented_curated_2/manifest.json"
        ),
        help="Curated dataset manifest with video paths",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["FP", "FN"],
        help="Timed labels to include (default: FP FN)",
    )
    parser.add_argument(
        "--video-type",
        choices=("augmented", "plain"),
        default="augmented",
        help="Use augmented (actionVideo) or plain (non-augmented) curated clips",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write overlays + summary (default: experiments/motion_intervention_*)",
    )
    args = parser.parse_args()

    config = MotionInterventionConfig(
        window_sec=args.window_sec,
        samples_per_sec=args.samples_per_sec,
        threshold=args.threshold,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("experiments")
        / f"motion_intervention_n5_fp_fn_{args.video_type}_fps{int(args.samples_per_sec)}_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_root = output_dir / "overlays"
    overlays_root.mkdir(parents=True, exist_ok=True)

    rows = load_fp_fn_videos_from_n5(
        args.confusion_json.resolve(),
        args.manifest.resolve(),
        labels=tuple(args.labels),
        video_type=args.video_type,
    )
    print(
        f"Motion intervention on {len(rows)} videos ({args.video_type}) -> {output_dir}\n"
        f"config: window={config.window_sec}s, samples/s={config.samples_per_sec}, "
        f"threshold={config.threshold}, window_frames={config.window_frames}"
    )

    summary_videos: list[dict[str, Any]] = []
    for row in rows:
        label = row["timed_label"]
        video_path = Path(row["path"])
        print(f"[{label}] {video_path.name} ...")
        result = run_motion_intervention(video_path, config)
        label_dir = overlays_root / label
        label_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = label_dir / f"{video_path.stem}_motion.mp4"
        write_motion_overlay(result, overlay_path, config=config)

        saved = {k: v for k, v in result.items() if not k.startswith("_")}
        saved.update(
            {
                "timed_label": label,
                "video_type": row.get("video_type", args.video_type),
                "ground_truth_outcome": row.get("ground_truth_outcome"),
                "human_intervention_time_sec": row.get("human_intervention_time_sec"),
                "vlm_model_intervention_time_sec": row.get("model_intervention_time_sec"),
                "overlay_path": str(overlay_path.resolve()),
            }
        )
        (label_dir / f"{video_path.stem}_motion.json").write_text(
            json.dumps(saved, indent=2),
            encoding="utf-8",
        )
        summary_videos.append(saved)
        print(
            f"  intervened={saved['intervened']} @ {saved['intervention_time_sec']} "
            f"motion[min/med/max]="
            f"{saved['motion_stats']['min']:.2f}/"
            f"{saved['motion_stats']['median']:.2f}/"
            f"{saved['motion_stats']['max']:.2f}"
        )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir.resolve()),
        "config": asdict(config),
        "window_frames": config.window_frames,
        "threshold_selection_note": (
            "Default threshold=2.5 mean abs grayscale diff chosen from an initial "
            "survey of n_5 ±10s FP/FN videos (stuck windows often ~1.3-2.2, "
            "typical medians ~3-6)."
        ),
        "source_confusion_json": str(args.confusion_json.resolve()),
        "video_type": args.video_type,
        "labels": list(args.labels),
        "num_videos": len(summary_videos),
        "num_intervened": sum(1 for v in summary_videos if v["intervened"]),
        "by_label": {
            lab: {
                "count": sum(1 for v in summary_videos if v["timed_label"] == lab),
                "intervened": sum(
                    1
                    for v in summary_videos
                    if v["timed_label"] == lab and v["intervened"]
                ),
            }
            for lab in args.labels
        },
        "videos": summary_videos,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone. Summary -> {summary_path}")
    print(
        f"Intervened on {summary['num_intervened']}/{summary['num_videos']} videos "
        f"(by label: {summary['by_label']})"
    )


if __name__ == "__main__":
    main()
