"""LIBERO-10 curated dataset experiment: VLM discriminator evaluation."""

from __future__ import annotations

import json
import re
import textwrap
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from model_registry import resolve_model
from vlm_client import PriorInference, create_vlm_client
from video_processor import ExtractedFrame, extract_frames, iter_frame_batches, load_frames


DEFAULT_MANIFEST = Path(
    "/home/clear/openpi/data/libero/videos_libero_10_curated/manifest.json"
)


@dataclass
class BatchScore:
    center_time_sec: float
    frame_times_sec: list[float]
    confidence: int
    confidence_score: float
    observation: str
    reasoning: str
    vlm_latency_sec: float
    raw_response: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VideoScoreResult:
    video_path: str
    video_name: str
    task_slug: str
    task: str
    ground_truth_outcome: str
    ground_truth_failed: bool
    batches: list[BatchScore] = field(default_factory=list)
    total_vlm_latency_sec: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["batches"] = [b.to_dict() for b in self.batches]
        return data


@dataclass
class ConfusionCounts:
    TP: int = 0
    FP: int = 0
    FN: int = 0
    TN: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"TP": self.TP, "FP": self.FP, "FN": self.FN, "TN": self.TN}

    def update(self, *, ground_truth_failed: bool, intervened: bool) -> None:
        if ground_truth_failed and intervened:
            self.TP += 1
        elif not ground_truth_failed and intervened:
            self.FP += 1
        elif ground_truth_failed and not intervened:
            self.FN += 1
        else:
            self.TN += 1

    @property
    def total(self) -> int:
        return self.TP + self.FP + self.FN + self.TN


def _score_cache_stem(entry: dict[str, Any], video_path: Path) -> str:
    """Stable unique stem for VLM score / frame caches.

    Curated manifests use unique video filenames. Uncurated DebounceV2 paths all
    end in actionVideo_frontview.mp4, so prefer source_run / task+outcome+ep.
    """
    source_run = entry.get("source_run")
    if source_run:
        return str(source_run)
    task_slug = entry.get("task_slug")
    outcome = entry.get("outcome")
    episode = entry.get("episode")
    if task_slug and outcome is not None and episode is not None:
        return f"{task_slug}_{outcome}_ep{episode}"
    return video_path.stem


def _metric_for_plot(value: float | None) -> float:
    return float("nan") if value is None else float(value)


def _annotate_metric_point(ax, x: float, y: float | None, *, color: str, y_offset: int) -> None:
    if y is None:
        return
    ax.annotate(
        f"{y:.2f}",
        (x, y),
        textcoords="offset points",
        xytext=(0, y_offset),
        ha="center",
        fontsize=8,
        color=color,
    )


def load_manifest(manifest_path: Path) -> list[dict]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = manifest.get("videos") or manifest.get("entries") or []
    if not videos:
        raise ValueError(f"No videos listed in manifest: {manifest_path}")

    manifest_dir = manifest_path.parent
    normalized: list[dict] = []
    for entry in videos:
        item = dict(entry)
        path_value = item.get("path")
        if path_value and not Path(path_value).is_absolute():
            rel = item.get("video") or path_value
            item["path"] = str((manifest_dir / rel).resolve())
        elif path_value:
            item["path"] = str(Path(path_value).resolve())
        normalized.append(item)
    return normalized


def _is_low_confidence(
    batch: BatchScore,
    *,
    scoring_mode: str,
    confidence_threshold: float,
) -> bool:
    if scoring_mode == "continuous":
        return batch.confidence_score < confidence_threshold
    return batch.confidence == 0


def _confidence_value(batch: BatchScore, *, scoring_mode: str) -> float:
    if scoring_mode == "continuous":
        return float(batch.confidence_score)
    return float(batch.confidence)


def _frame_confidence_timeline(
    batches: list[BatchScore],
    *,
    scoring_mode: str,
) -> list[tuple[float, float]]:
    """Per-second (t, confidence) using nearest-batch mapping (same as overlays)."""
    if not batches:
        return []

    times = sorted({t for batch in batches for t in batch.frame_times_sec})
    if not times:
        times = [batch.center_time_sec for batch in batches]

    centers = [batch.center_time_sec for batch in batches]
    timeline: list[tuple[float, float]] = []
    for t_sec in times:
        batch = batches[int(np.argmin([abs(center - t_sec) for center in centers]))]
        timeline.append((t_sec, _confidence_value(batch, scoring_mode=scoring_mode)))
    return timeline


def apply_moving_window_intervention_policy(
    batches: list[BatchScore],
    window_n: int,
    *,
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.3,
    skip_before_sec: float = 0.0,
) -> dict[str, Any]:
    """Intervene when the mean confidence over the past window_n frames is < threshold.

    At time t the window is [t - window_n + 1, t] (inclusive), but frames before
    skip_before_sec are excluded from the window. Evaluation requires a full window_n
    frames after clipping. A mean of exactly confidence_threshold counts as confident.
    """
    started = time.perf_counter()
    if window_n < 1:
        raise ValueError("window_n must be >= 1")

    timeline = _frame_confidence_timeline(batches, scoring_mode=scoring_mode)
    intervention_time_sec: float | None = None

    if len(timeline) >= window_n:
        times = [t for t, _ in timeline]
        confs = [c for _, c in timeline]
        for i in range(window_n - 1, len(times)):
            t_sec = times[i]
            if t_sec < skip_before_sec:
                continue
            window_times = times[i - window_n + 1 : i + 1]
            window_confs = confs[i - window_n + 1 : i + 1]
            clipped = [
                (t, c)
                for t, c in zip(window_times, window_confs)
                if t >= skip_before_sec
            ]
            if len(clipped) < window_n:
                continue
            clipped_confs = [c for _, c in clipped[-window_n:]]
            avg = sum(clipped_confs) / window_n
            if avg < confidence_threshold:
                intervention_time_sec = t_sec
                break

    return {
        "window_n": window_n,
        "skip_before_sec": skip_before_sec,
        "intervened": intervention_time_sec is not None,
        "intervention_time_sec": intervention_time_sec,
        "policy_latency_sec": time.perf_counter() - started,
    }


def apply_intervention_policy(
    batches: list[BatchScore],
    consecutive_n: int,
    *,
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
) -> dict[str, Any]:
    """Post-hoc intervention from consecutive low-confidence timesteps.

    Confidence is evaluated on the per-second frame timeline (union of batch
    frame timestamps). Each time t inherits the nearest batch's confidence —
    the same mapping used by the overlay — so a streak of n consecutive low
    frames (e.g. t=30..34) fires intervention even when there are fewer
    distinct batch centers.
    """
    started = time.perf_counter()
    streak = 0
    intervention_time_sec: float | None = None

    if not batches:
        return {
            "consecutive_n": consecutive_n,
            "intervened": False,
            "intervention_time_sec": None,
            "policy_latency_sec": time.perf_counter() - started,
        }

    times = sorted({t for batch in batches for t in batch.frame_times_sec})
    if not times:
        times = [batch.center_time_sec for batch in batches]

    centers = [batch.center_time_sec for batch in batches]
    for t_sec in times:
        batch = batches[int(np.argmin([abs(center - t_sec) for center in centers]))]
        if _is_low_confidence(
            batch,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
        ):
            streak += 1
            if streak >= consecutive_n and intervention_time_sec is None:
                intervention_time_sec = t_sec
        else:
            streak = 0

    policy_latency_sec = time.perf_counter() - started
    return {
        "consecutive_n": consecutive_n,
        "intervened": intervention_time_sec is not None,
        "intervention_time_sec": intervention_time_sec,
        "policy_latency_sec": policy_latency_sec,
    }


def _semantic_history_for_center(
    batches_out: list[BatchScore],
    *,
    center_t: float,
    batch_size: int,
) -> list[PriorInference]:
    """Prior inferences at t-1, t-2, ... t-(batch_size-1) when available."""
    by_center = {batch.center_time_sec: batch for batch in batches_out}
    history: list[PriorInference] = []
    for dt in range(1, batch_size):
        t_prev = center_t - dt
        batch = by_center.get(t_prev)
        if batch is None:
            for candidate_t, candidate in by_center.items():
                if abs(candidate_t - t_prev) < 1e-6:
                    batch = candidate
                    t_prev = candidate_t
                    break
        if batch is None:
            continue
        history.append(
            PriorInference(
                time_sec=t_prev,
                confidence=batch.confidence,
                observation=batch.observation,
                reasoning=batch.reasoning,
                confidence_score=batch.confidence_score,
            )
        )
    return history


def score_video_full(
    video_path: Path,
    task: str,
    *,
    model: str,
    frames_dir: Path,
    interval_sec: float,
    batch_size: int,
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
    skip_vlm: bool = False,
    semantic_context: bool = True,
) -> VideoScoreResult:
    """Score every batch in the video without early-stopping VLM calls."""
    video_path = video_path.resolve()
    frames = load_frames(frames_dir)
    if frames is None:
        frames = extract_frames(video_path, frames_dir, interval_sec=interval_sec)

    client = None if skip_vlm else create_vlm_client(model)
    if not skip_vlm:
        resolve_model(model)

    batches_out: list[BatchScore] = []
    total_vlm_latency = 0.0

    for window, center_t in iter_frame_batches(frames, batch_size=batch_size):
        if skip_vlm:
            result_conf = 0
            result_score = 0.0
            observation = ""
            reasoning = ""
            raw_response = ""
            vlm_latency = 0.0
        else:
            paths = [f.path for f in window]
            timestamps = [f.timestamp_sec for f in window]
            semantic_history = (
                _semantic_history_for_center(
                    batches_out,
                    center_t=center_t,
                    batch_size=batch_size,
                )
                if semantic_context
                else None
            )
            result = client.score_frames(
                paths,
                task,
                timestamps=timestamps,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
                semantic_history=semantic_history,
            )
            result_conf = result.confidence
            result_score = float(result.confidence_score if result.confidence_score is not None else result.confidence)
            observation = result.observation
            reasoning = result.reasoning
            raw_response = result.raw_response
            vlm_latency = result.latency_sec

        total_vlm_latency += vlm_latency
        batches_out.append(
            BatchScore(
                center_time_sec=center_t,
                frame_times_sec=[f.timestamp_sec for f in window],
                confidence=result_conf,
                confidence_score=result_score,
                observation=observation,
                reasoning=reasoning,
                vlm_latency_sec=vlm_latency,
                raw_response=raw_response,
            )
        )

    return VideoScoreResult(
        video_path=str(video_path),
        video_name=video_path.name,
        task_slug="",
        task=task,
        ground_truth_outcome="",
        ground_truth_failed=False,
        batches=batches_out,
        total_vlm_latency_sec=total_vlm_latency,
    )


def _truncate_to_sentences(text: str, max_sentences: int = 4) -> str:
    """Keep the first few sentences for on-video captions."""
    text = " ".join((text or "").split())
    if not text:
        return "(empty)"
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if not parts:
        return text
    if len(parts) <= max_sentences:
        return " ".join(parts)
    return " ".join(parts[:max_sentences])


def _batch_for_time(batches: list[BatchScore], t_sec: float) -> BatchScore:
    batch_times = [b.center_time_sec for b in batches]
    batch_idx = int(np.argmin([abs(bt - t_sec) for bt in batch_times]))
    return batches[batch_idx]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _wrap_text(text: str, width: int) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return ["(empty)"]
    return textwrap.wrap(text, width=width) or ["(empty)"]


def _draw_text_block(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> int:
    cursor_y = y
    for line in lines:
        draw.text((x, cursor_y), line, fill=fill, font=font)
        bbox = draw.textbbox((x, cursor_y), line, font=font)
        cursor_y = bbox[3] + 4
    return cursor_y


def _wrap_chars_for_width(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pixel_width: int,
    *,
    margin: int = 24,
) -> int:
    probe = "M" * 40
    bbox = font.getbbox(probe)
    char_w = max(1.0, (bbox[2] - bbox[0]) / len(probe))
    return max(30, int((pixel_width - margin) / char_w))


def _footer_line_count(obs_lines: list[str], reason_lines: list[str]) -> int:
    return len(obs_lines) + len(reason_lines)


def _estimate_footer_height(num_lines: int, *, line_height: int = 18) -> int:
    if num_lines <= 0:
        return 120
    return 20 + num_lines * (line_height + 4) + 20


def _overlay_layout(
    width: int,
    height: int,
    batches: list[BatchScore],
    small_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    canvas_width: int = 1280,
    max_sentences: int = 4,
) -> tuple[int, int, int, int, int, int]:
    """Return out_w, out_h, frame_w, frame_h, footer_h, wrap_chars."""
    scale = max(1, min(4, canvas_width // max(width, 1)))
    frame_w = width * scale
    frame_h = height * scale
    if frame_w > canvas_width:
        scale = max(1, canvas_width // max(width, 1))
        frame_w = width * scale
        frame_h = height * scale

    out_width = max(canvas_width, frame_w)
    wrap_chars = _wrap_chars_for_width(small_font, out_width)

    max_lines = 0
    for batch in batches:
        obs_text = _truncate_to_sentences(batch.observation, max_sentences=max_sentences)
        reason_text = _truncate_to_sentences(batch.reasoning, max_sentences=max_sentences)
        obs_lines = _wrap_text(f"Observation: {obs_text}", width=wrap_chars)
        reason_lines = _wrap_text(f"Reasoning: {reason_text}", width=wrap_chars)
        max_lines = max(max_lines, _footer_line_count(obs_lines, reason_lines))

    footer_h = min(_estimate_footer_height(max_lines), 720)
    out_height = frame_h + footer_h
    return out_width, out_height, frame_w, frame_h, footer_h, wrap_chars


def _draw_bottom_right_label_block(
    draw: ImageDraw.ImageDraw,
    *,
    x_right: int,
    y_bottom: int,
    lines: list[tuple[str, tuple[int, int, int], ImageFont.FreeTypeFont | ImageFont.ImageFont]],
    padding: int = 10,
    line_gap: int = 4,
) -> None:
    """Draw right-aligned label block with a dark backing rectangle."""
    if not lines:
        return

    line_sizes: list[tuple[int, int]] = []
    for text, _, font in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        line_sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))

    block_w = max(width for width, _ in line_sizes) + 2 * padding
    block_h = sum(height for _, height in line_sizes) + line_gap * (len(lines) - 1) + 2 * padding
    x0 = x_right - block_w
    y0 = y_bottom - block_h
    draw.rectangle((x0, y0, x_right, y_bottom), fill=(0, 0, 0))

    cursor_y = y0 + padding
    for (text, color, font), (line_w, line_h) in zip(lines, line_sizes):
        x = x_right - padding - line_w
        draw.text((x, cursor_y), text, fill=color, font=font)
        cursor_y += line_h + line_gap


def _draw_overlay_caption(
    *,
    frame_bgr: np.ndarray,
    frame_w: int,
    frame_h: int,
    out_width: int,
    footer_h: int,
    wrap_chars: int,
    batch: BatchScore,
    t_sec: float,
    ground_truth_outcome: str,
    scoring_mode: str,
    confidence_threshold: float,
    max_sentences: int,
    intervention_time_sec: float | None = None,
    consecutive_n: int | None = None,
    window_n: int | None = None,
    human_intervention_time_sec: float | None = None,
) -> Image.Image:
    status_font = _load_font(22)
    header_font = _load_font(20)
    note_font = _load_font(16)
    small_font = _load_font(14)
    outcome_label = ground_truth_outcome.upper() if ground_truth_outcome else "UNKNOWN"
    outcome_color = (80, 220, 120) if outcome_label == "SUCCESS" else (255, 120, 80)

    low_confidence = _is_low_confidence(
        batch,
        scoring_mode=scoring_mode,
        confidence_threshold=confidence_threshold,
    )
    if scoring_mode == "continuous":
        conf_label = f"confidence={batch.confidence_score:.2f} (bin={batch.confidence})"
    else:
        conf_label = f"confidence={batch.confidence}"

    obs_text = _truncate_to_sentences(batch.observation, max_sentences=max_sentences)
    reason_text = _truncate_to_sentences(batch.reasoning, max_sentences=max_sentences)
    obs_lines = _wrap_text(f"Observation: {obs_text}", width=wrap_chars)
    reason_lines = _wrap_text(f"Reasoning: {reason_text}", width=wrap_chars)

    frame_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (frame_w, frame_h)), cv2.COLOR_BGR2RGB)
    out_height = frame_h + footer_h
    canvas = Image.new("RGB", (out_width, out_height), (24, 24, 24))
    frame_x = (out_width - frame_w) // 2
    canvas.paste(Image.fromarray(frame_rgb), (frame_x, 0))
    draw = ImageDraw.Draw(canvas)

    conf_color = (255, 80, 80) if low_confidence else (255, 255, 255)
    status_lines: list[tuple[str, tuple[int, int, int], ImageFont.FreeTypeFont | ImageFont.ImageFont]] = [
        (f"[{outcome_label}]", outcome_color, status_font),
        (f"{conf_label}  t={t_sec:.1f}s", conf_color, header_font),
    ]
    if human_intervention_time_sec is not None:
        if t_sec + 0.5 >= human_intervention_time_sec:
            human_note = f"Human intervened @ {human_intervention_time_sec:.1f}s"
            human_color = (180, 180, 180)
        else:
            human_note = f"Human intervenes @ {human_intervention_time_sec:.1f}s"
            human_color = (140, 140, 140)
        status_lines.append((human_note, human_color, note_font))
    if intervention_time_sec is not None and (consecutive_n is not None or window_n is not None):
        policy_label = _intervention_policy_label(
            consecutive_n=consecutive_n,
            window_n=window_n,
        )
        if t_sec + 0.5 >= intervention_time_sec:
            model_note = f"Model intervened @ {intervention_time_sec:.1f}s ({policy_label})"
            model_color = (255, 80, 80)
        else:
            model_note = f"Model intervenes @ {intervention_time_sec:.1f}s ({policy_label})"
            model_color = (255, 120, 120)
        status_lines.append((model_note, model_color, note_font))

    _draw_bottom_right_label_block(
        draw,
        x_right=frame_x + frame_w - 8,
        y_bottom=frame_h - 8,
        lines=status_lines,
    )

    human_past = (
        human_intervention_time_sec is not None
        and t_sec + 0.5 >= human_intervention_time_sec
    )
    model_past = intervention_time_sec is not None and t_sec + 0.5 >= intervention_time_sec
    if model_past:
        policy_label = _intervention_policy_label(
            consecutive_n=consecutive_n,
            window_n=window_n,
        )
        draw.rectangle(
            (frame_x, 0, frame_x + frame_w - 1, frame_h - 1),
            outline=(255, 60, 60),
            width=4,
        )
        draw.text(
            (frame_x + 12, 10),
            f"MODEL INTERVENTION ({policy_label}) @ {intervention_time_sec:.1f}s",
            fill=(255, 80, 80),
            font=header_font,
        )
    elif human_past:
        draw.rectangle(
            (frame_x, 0, frame_x + frame_w - 1, frame_h - 1),
            outline=(160, 160, 160),
            width=4,
        )
        draw.text(
            (frame_x + 12, 10),
            f"HUMAN INTERVENTION @ {human_intervention_time_sec:.1f}s",
            fill=(200, 200, 200),
            font=header_font,
        )

    draw.rectangle((0, frame_h, out_width, out_height), fill=(16, 16, 16))
    y = frame_h + 12
    y = _draw_text_block(draw, 16, y, obs_lines, small_font, (220, 220, 220))
    _draw_text_block(draw, 16, y + 8, reason_lines, small_font, (180, 180, 180))
    return canvas


def write_frames_overlay(
    frames: list[ExtractedFrame],
    batches: list[BatchScore],
    output_path: Path,
    *,
    ground_truth_outcome: str = "",
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
    fps: float = 1.0,
    max_sentences: int = 4,
    intervention_time_sec: float | None = None,
    consecutive_n: int | None = None,
    window_n: int | None = None,
    human_intervention_time_sec: float | None = None,
) -> None:
    """Write overlay video from extracted frames with VLM captions."""
    if not frames:
        raise ValueError("No frames to write.")

    sample = cv2.imread(str(frames[0].path))
    if sample is None:
        raise FileNotFoundError(f"Could not read frame: {frames[0].path}")

    height, width = sample.shape[:2]
    small_font = _load_font(14)
    out_width, out_height, frame_w, frame_h, footer_h, wrap_chars = _overlay_layout(
        width,
        height,
        batches,
        small_font,
        max_sentences=max_sentences,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_width, out_height))

    for frame_info in frames:
        frame = cv2.imread(str(frame_info.path))
        if frame is None:
            continue

        batch = _batch_for_time(batches, frame_info.timestamp_sec)
        canvas = _draw_overlay_caption(
            frame_bgr=frame,
            frame_w=frame_w,
            frame_h=frame_h,
            out_width=out_width,
            footer_h=footer_h,
            wrap_chars=wrap_chars,
            batch=batch,
            t_sec=frame_info.timestamp_sec,
            ground_truth_outcome=ground_truth_outcome,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
            max_sentences=max_sentences,
            intervention_time_sec=intervention_time_sec,
            consecutive_n=consecutive_n,
            window_n=window_n,
            human_intervention_time_sec=human_intervention_time_sec,
        )
        writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))

    writer.release()


def write_experiment_overlay(
    video_path: Path,
    batches: list[BatchScore],
    output_path: Path,
    *,
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
) -> None:
    """Write one VLM score overlay per video (shared across all n thresholds)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    small_font = _load_font(14)
    out_width, out_height, frame_w, frame_h, footer_h, wrap_chars = _overlay_layout(
        width,
        height,
        batches,
        small_font,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_width, out_height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t_sec = frame_idx / fps
        batch = _batch_for_time(batches, t_sec)
        canvas = _draw_overlay_caption(
            frame_bgr=frame,
            frame_w=frame_w,
            frame_h=frame_h,
            out_width=out_width,
            footer_h=footer_h,
            wrap_chars=wrap_chars,
            batch=batch,
            t_sec=t_sec,
            ground_truth_outcome="",
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
            max_sentences=4,
        )
        writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
        frame_idx += 1

    cap.release()
    writer.release()


def write_all_overlays(
    experiment_dir: Path,
    scored_videos: list[VideoScoreResult],
    *,
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
    fps: float = 1.0,
) -> dict[str, str]:
    """Write one overlay per video under experiment_dir/overlays/."""
    overlays_dir = experiment_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    frames_root = experiment_dir / "frames"
    overlay_paths: dict[str, str] = {}
    for video_result in scored_videos:
        stem = Path(video_result.video_name).stem
        overlay_path = overlays_dir / f"{stem}.mp4"
        frames_dir = frames_root / stem
        frames = load_frames(frames_dir)
        print(f"Writing overlay {overlay_path.name} ...")
        if frames:
            write_frames_overlay(
                frames,
                video_result.batches,
                overlay_path,
                ground_truth_outcome=video_result.ground_truth_outcome,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
                fps=fps,
            )
        else:
            write_experiment_overlay(
                Path(video_result.video_path),
                video_result.batches,
                overlay_path,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
            )
        overlay_paths[video_result.video_name] = str(overlay_path.resolve())
    index_path = experiment_dir / "overlays.json"
    index_path.write_text(json.dumps(overlay_paths, indent=2), encoding="utf-8")
    return overlay_paths


def generate_experiment_overlays(experiment_dir: Path) -> dict[str, str]:
    """Generate overlay videos from cached scores and extracted frames."""
    experiment_dir = experiment_dir.resolve()
    config_path = experiment_dir / "experiment_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment_config.json in {experiment_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    controlled = config.get("controlled", {})
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = controlled.get("confidence_threshold") or 0.5
    interval_sec = float(controlled.get("sampling_interval_sec", 1.0))
    scored_videos = load_scored_videos(experiment_dir)
    return write_all_overlays(
        experiment_dir,
        scored_videos,
        scoring_mode=scoring_mode,
        confidence_threshold=confidence_threshold,
        fps=1.0 / interval_sec if interval_sec > 0 else 1.0,
    )


def classify_policy_outcome(*, ground_truth_failed: bool, intervened: bool) -> str:
    if ground_truth_failed and intervened:
        return "TP"
    if ground_truth_failed and not intervened:
        return "FN"
    if not ground_truth_failed and intervened:
        return "FP"
    return "TN"


def _resolve_frames_root(experiment_dir: Path) -> Path:
    """Return local frames/ or parent sweep shared frames/ when present."""
    local_frames = experiment_dir / "frames"
    if local_frames.is_dir():
        return local_frames
    parent_frames = experiment_dir.parent / "frames"
    if parent_frames.is_dir():
        return parent_frames
    return local_frames


def _intervention_policy_label(
    *,
    consecutive_n: int | None = None,
    window_n: int | None = None,
) -> str:
    if window_n is not None:
        return f"window={window_n}"
    if consecutive_n is not None:
        return f"n={consecutive_n}"
    return "n"


def load_confusion_matrix(experiment_dir: Path, consecutive_n: int) -> dict[str, Any]:
    cm_path = experiment_dir / f"n_{consecutive_n}" / "confusion_matrix.json"
    if not cm_path.exists():
        raise FileNotFoundError(f"Missing confusion matrix for n={consecutive_n}: {cm_path}")
    return json.loads(cm_path.read_text(encoding="utf-8"))


def load_window_confusion_matrix(experiment_dir: Path, window_n: int) -> dict[str, Any]:
    cm_path = experiment_dir / f"window_{window_n}" / "confusion_matrix.json"
    if not cm_path.exists():
        raise FileNotFoundError(
            f"Missing moving-window confusion matrix for window={window_n}: {cm_path}"
        )
    return json.loads(cm_path.read_text(encoding="utf-8"))


def list_videos_by_confusion_category(
    experiment_dir: Path,
    consecutive_n: int,
    category: str,
) -> list[dict[str, Any]]:
    """Return per-video policy results matching TP/FP/FN/TN."""
    category = category.upper()
    if category not in {"TP", "FP", "FN", "TN"}:
        raise ValueError(f"category must be TP, FP, FN, or TN (got {category!r})")

    confusion = load_confusion_matrix(experiment_dir, consecutive_n)
    matches: list[dict[str, Any]] = []
    for entry in confusion.get("per_video", []):
        label = classify_policy_outcome(
            ground_truth_failed=entry["ground_truth_failed"],
            intervened=entry["intervened"],
        )
        if label == category:
            item = dict(entry)
            item["confusion_category"] = label
            item["consecutive_n"] = consecutive_n
            matches.append(item)
    return matches


def list_videos_by_window_confusion_category(
    experiment_dir: Path,
    window_n: int,
    category: str,
) -> list[dict[str, Any]]:
    """Return per-video policy results matching TP/FP/FN/TN for moving-window policy."""
    category = category.upper()
    if category not in {"TP", "FP", "FN", "TN"}:
        raise ValueError(f"category must be TP, FP, FN, or TN (got {category!r})")

    confusion = load_window_confusion_matrix(experiment_dir, window_n)
    matches: list[dict[str, Any]] = []
    for entry in confusion.get("per_video", []):
        label = classify_policy_outcome(
            ground_truth_failed=entry["ground_truth_failed"],
            intervened=entry["intervened"],
        )
        if label == category:
            item = dict(entry)
            item["confusion_category"] = label
            item["window_n"] = window_n
            matches.append(item)
    return matches


def export_confusion_category_overlays(
    experiment_dir: Path,
    consecutive_n: int,
    category: str,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Write overlay videos for all videos in a confusion-matrix category at a given n."""
    experiment_dir = experiment_dir.resolve()
    category = category.upper()
    if output_dir is None:
        output_dir = experiment_dir / f"n_{consecutive_n}" / f"{category.lower()}_overlays"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = experiment_dir / "experiment_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment_config.json in {experiment_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    controlled = config.get("controlled", {})
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = controlled.get("confidence_threshold") or 0.5
    interval_sec = float(controlled.get("sampling_interval_sec", 1.0))
    fps = 1.0 / interval_sec if interval_sec > 0 else 1.0

    videos = list_videos_by_confusion_category(experiment_dir, consecutive_n, category)
    scored_by_name = {v.video_name: v for v in load_scored_videos(experiment_dir)}
    frames_root = _resolve_frames_root(experiment_dir)

    overlay_paths: dict[str, str] = {}
    export_entries: list[dict[str, Any]] = []

    for entry in videos:
        video_name = entry["video"]
        stem = Path(video_name).stem
        video_result = scored_by_name.get(video_name)
        if video_result is None:
            score_path = experiment_dir / "vlm_scores" / f"{stem}.json"
            video_result = _load_cached_video_score(score_path)
        if video_result is None:
            print(f"Skipping {video_name}: missing VLM scores")
            continue

        overlay_path = output_dir / f"{stem}_n{consecutive_n}_{category}.mp4"
        frames_dir = frames_root / stem
        frames = load_frames(frames_dir)
        print(f"Writing {category} overlay {overlay_path.name} ...")

        intervention_time = entry.get("intervention_time_sec")
        if frames:
            write_frames_overlay(
                frames,
                video_result.batches,
                overlay_path,
                ground_truth_outcome=video_result.ground_truth_outcome,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
                fps=fps,
                intervention_time_sec=intervention_time,
                consecutive_n=consecutive_n,
            )
        else:
            write_experiment_overlay(
                Path(video_result.video_path),
                video_result.batches,
                overlay_path,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
            )

        overlay_paths[video_name] = str(overlay_path.resolve())
        export_entries.append(
            {
                **entry,
                "overlay_path": overlay_paths[video_name],
                "source_video_path": video_result.video_path,
            }
        )

    manifest = {
        "experiment_dir": str(experiment_dir),
        "consecutive_n": consecutive_n,
        "category": category,
        "num_videos": len(export_entries),
        "videos": export_entries,
        "overlay_paths": overlay_paths,
    }
    manifest_path = output_dir / f"{category.lower()}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def export_window_confusion_category_overlays(
    experiment_dir: Path,
    window_n: int,
    category: str,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Write overlay videos for moving-window confusion-matrix category."""
    experiment_dir = experiment_dir.resolve()
    category = category.upper()
    if output_dir is None:
        output_dir = experiment_dir / f"window_{window_n}" / f"{category.lower()}_overlays"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = experiment_dir / "experiment_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment_config.json in {experiment_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    controlled = config.get("controlled", {})
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = controlled.get("confidence_threshold") or 0.5
    interval_sec = float(controlled.get("sampling_interval_sec", 1.0))
    fps = 1.0 / interval_sec if interval_sec > 0 else 1.0

    confusion = load_window_confusion_matrix(experiment_dir, window_n)
    confidence_threshold = confusion.get("confidence_threshold", confidence_threshold)

    videos = list_videos_by_window_confusion_category(experiment_dir, window_n, category)
    scored_by_name = {v.video_name: v for v in load_scored_videos(experiment_dir)}
    frames_root = _resolve_frames_root(experiment_dir)

    overlay_paths: dict[str, str] = {}
    export_entries: list[dict[str, Any]] = []

    for entry in videos:
        video_name = entry["video"]
        stem = Path(video_name).stem
        video_result = scored_by_name.get(video_name)
        if video_result is None:
            score_path = experiment_dir / "vlm_scores" / f"{stem}.json"
            video_result = _load_cached_video_score(score_path)
        if video_result is None:
            print(f"Skipping {video_name}: missing VLM scores")
            continue

        overlay_path = output_dir / f"{stem}_w{window_n}_{category}.mp4"
        frames_dir = frames_root / stem
        frames = load_frames(frames_dir)
        print(f"Writing {category} overlay {overlay_path.name} ...")

        intervention_time = entry.get("intervention_time_sec")
        if frames:
            write_frames_overlay(
                frames,
                video_result.batches,
                overlay_path,
                ground_truth_outcome=video_result.ground_truth_outcome,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
                fps=fps,
                intervention_time_sec=intervention_time,
                window_n=window_n,
            )
        else:
            write_experiment_overlay(
                Path(video_result.video_path),
                video_result.batches,
                overlay_path,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
            )

        overlay_paths[video_name] = str(overlay_path.resolve())
        export_entries.append(
            {
                **entry,
                "overlay_path": overlay_paths[video_name],
                "source_video_path": video_result.video_path,
            }
        )

    manifest = {
        "experiment_dir": str(experiment_dir),
        "policy": "moving_window_average",
        "window_n": window_n,
        "skip_before_sec": confusion.get("skip_before_sec", 0.0),
        "confidence_threshold": confidence_threshold,
        "category": category,
        "num_videos": len(export_entries),
        "videos": export_entries,
        "overlay_paths": overlay_paths,
    }
    manifest_path = output_dir / f"{category.lower()}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def export_n_overlays(
    experiment_dir: Path,
    consecutive_n: int,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Write overlay videos for all videos at a given consecutive-n threshold."""
    experiment_dir = experiment_dir.resolve()
    if output_dir is None:
        output_dir = experiment_dir / f"n_{consecutive_n}" / "overlays"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = experiment_dir / "experiment_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment_config.json in {experiment_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    controlled = config.get("controlled", {})
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = controlled.get("confidence_threshold") or 0.5
    interval_sec = float(controlled.get("sampling_interval_sec", 1.0))
    fps = 1.0 / interval_sec if interval_sec > 0 else 1.0

    confusion = load_confusion_matrix(experiment_dir, consecutive_n)
    scored_by_name = {v.video_name: v for v in load_scored_videos(experiment_dir)}
    frames_root = _resolve_frames_root(experiment_dir)

    overlay_paths: dict[str, str] = {}
    export_entries: list[dict[str, Any]] = []

    for entry in confusion.get("per_video", []):
        video_name = entry["video"]
        stem = Path(video_name).stem
        video_result = scored_by_name.get(video_name)
        if video_result is None:
            score_path = experiment_dir / "vlm_scores" / f"{stem}.json"
            video_result = _load_cached_video_score(score_path)
        if video_result is None:
            print(f"Skipping {video_name}: missing VLM scores")
            continue

        category = classify_policy_outcome(
            ground_truth_failed=entry["ground_truth_failed"],
            intervened=entry["intervened"],
        )
        overlay_path = output_dir / f"{stem}_n{consecutive_n}_{category}.mp4"
        frames_dir = frames_root / stem
        frames = load_frames(frames_dir)
        print(f"Writing overlay {overlay_path.name} ...")

        intervention_time = entry.get("intervention_time_sec")
        if frames:
            write_frames_overlay(
                frames,
                video_result.batches,
                overlay_path,
                ground_truth_outcome=video_result.ground_truth_outcome,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
                fps=fps,
                intervention_time_sec=intervention_time,
                consecutive_n=consecutive_n,
            )
        else:
            write_experiment_overlay(
                Path(video_result.video_path),
                video_result.batches,
                overlay_path,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
            )

        overlay_paths[video_name] = str(overlay_path.resolve())
        export_entries.append(
            {
                **entry,
                "confusion_category": category,
                "consecutive_n": consecutive_n,
                "overlay_path": overlay_paths[video_name],
                "source_video_path": video_result.video_path,
            }
        )

    manifest = {
        "experiment_dir": str(experiment_dir),
        "consecutive_n": consecutive_n,
        "num_videos": len(export_entries),
        "videos": export_entries,
        "overlay_paths": overlay_paths,
    }
    manifest_path = output_dir / "overlays_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def export_failure_human_model_overlays(
    experiment_dir: Path,
    consecutive_n: int,
    human_intervention_times_sec: dict[str, float],
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Write overlay videos for failure cases with human + model intervention markers."""
    experiment_dir = experiment_dir.resolve()
    if output_dir is None:
        output_dir = (
            experiment_dir
            / "human_intervention_analysis"
            / f"n_{consecutive_n}_failure_overlays"
        )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = experiment_dir / "experiment_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment_config.json in {experiment_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    controlled = config.get("controlled", {})
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = controlled.get("confidence_threshold") or 0.5
    interval_sec = float(controlled.get("sampling_interval_sec", 1.0))
    fps = 1.0 / interval_sec if interval_sec > 0 else 1.0

    scored_by_stem = {Path(v.video_name).stem: v for v in load_scored_videos(experiment_dir)}
    frames_root = experiment_dir / "frames"

    overlay_paths: dict[str, str] = {}
    export_entries: list[dict[str, Any]] = []

    for stem in sorted(human_intervention_times_sec):
        human_time = human_intervention_times_sec[stem]
        video_result = scored_by_stem.get(stem)
        if video_result is None:
            score_path = experiment_dir / "vlm_scores" / f"{stem}.json"
            video_result = _load_cached_video_score(score_path)
        if video_result is None:
            print(f"Skipping {stem}: missing VLM scores")
            continue

        policy = apply_intervention_policy(
            video_result.batches,
            consecutive_n,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
        )
        model_time = policy["intervention_time_sec"]

        overlay_path = output_dir / f"{stem}_n{consecutive_n}_human_model.mp4"
        frames_dir = frames_root / stem
        frames = load_frames(frames_dir)
        print(f"Writing failure overlay {overlay_path.name} ...")

        if frames:
            write_frames_overlay(
                frames,
                video_result.batches,
                overlay_path,
                ground_truth_outcome=video_result.ground_truth_outcome,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
                fps=fps,
                intervention_time_sec=model_time,
                consecutive_n=consecutive_n,
                human_intervention_time_sec=human_time,
            )
        else:
            write_experiment_overlay(
                Path(video_result.video_path),
                video_result.batches,
                overlay_path,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
            )

        overlay_paths[stem] = str(overlay_path.resolve())
        export_entries.append(
            {
                "stem": stem,
                "human_intervention_time_sec": human_time,
                "model_intervention_time_sec": model_time,
                "consecutive_n": consecutive_n,
                "overlay_path": overlay_paths[stem],
                "source_video_path": video_result.video_path,
            }
        )

    manifest = {
        "experiment_dir": str(experiment_dir),
        "consecutive_n": consecutive_n,
        "num_videos": len(export_entries),
        "videos": export_entries,
        "overlay_paths": overlay_paths,
    }
    manifest_path = output_dir / "failure_overlays_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def plot_confusion_matrix(
    counts: ConfusionCounts,
    output_path: Path,
    *,
    title: str,
    fp_breakdown: dict[str, int] | None = None,
    fn_breakdown: dict[str, int] | None = None,
) -> None:
    matrix = np.array(
        [[counts.TP, counts.FN], [counts.FP, counts.TN]],
        dtype=float,
    )
    labels = np.array([["TP", "FN"], ["FP", "TN"]])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Intervened", "No intervention"])
    ax.set_yticks([0, 1], labels=["Intervened", "No intervention"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth (human)")
    ax.set_title(title)

    # Color scale max: use vmax from the image so text contrast tracks the cmap.
    vmax = float(im.norm.vmax) if im.norm.vmax is not None else float(np.max(matrix))
    if vmax <= 0:
        vmax = 1.0
    white_cutoff = 0.75 * vmax

    fp_detail = ""
    if fp_breakdown:
        no_h = int(fp_breakdown.get("no_human", 0))
        early = int(fp_breakdown.get("earlier", 0))
        late = int(fp_breakdown.get("later", 0))
        fp_detail = (
            f"\nno intervention={no_h}\nearly={early}\nlate={late}"
        )

    fn_detail = ""
    if fn_breakdown:
        t2 = int(fn_breakdown.get("task2", fn_breakdown.get("2", 0)))
        t5 = int(fn_breakdown.get("task5", fn_breakdown.get("5", 0)))
        fn_detail = f"\ntask2={t2}\ntask5={t5}"

    for i in range(2):
        for j in range(2):
            value = int(matrix[i, j])
            text_color = "white" if float(value) >= white_cutoff else "black"
            cell = f"{labels[i, j]}\n{value}"
            # FP is bottom-left (i=1, j=0); FN is top-right (i=0, j=1).
            if i == 1 and j == 0 and fp_detail:
                cell = f"{labels[i, j]}\n{value}{fp_detail}"
            elif i == 0 and j == 1 and fn_detail:
                cell = f"{labels[i, j]}\n{value}{fn_detail}"
            detail = (i == 1 and j == 0 and fp_detail) or (i == 0 and j == 1 and fn_detail)
            ax.text(
                j,
                i,
                cell,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9 if detail else 11,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _dataset_outcome_counts(summary: dict[str, Any]) -> tuple[int, int]:
    """Return (num_failures, num_successes) from any confusion-matrix block in summary."""
    overall: dict[str, int] | None = None
    results_by_n = summary.get("results_by_n", {})
    if results_by_n:
        first_key = sorted(results_by_n, key=lambda x: int(x))[0]
        overall = results_by_n[first_key].get("overall")
    else:
        results_by_threshold = summary.get("results_by_threshold", {})
        if results_by_threshold:
            thresh_key = sorted(results_by_threshold, key=float)[0]
            by_n = results_by_threshold[thresh_key]
            n_key = sorted(by_n, key=lambda x: int(x))[0]
            overall = by_n[n_key].get("overall")
    if not overall:
        return 0, 0
    failures = int(overall.get("TP", 0) + overall.get("FN", 0))
    successes = int(overall.get("FP", 0) + overall.get("TN", 0))
    return failures, successes


def _always_intervene_baseline(*, num_failures: int, num_successes: int) -> dict[str, float]:
    """Metrics if the policy intervenes on every video."""
    counts = ConfusionCounts()
    for _ in range(num_failures):
        counts.update(ground_truth_failed=True, intervened=True)
    for _ in range(num_successes):
        counts.update(ground_truth_failed=False, intervened=True)
    metrics = _metrics_from_counts(counts)
    return {
        "accuracy": float(metrics["accuracy"] or 0.0),
        "f1": float(metrics["f1"] or 0.0),
    }


def _never_intervene_baseline(*, num_failures: int, num_successes: int) -> dict[str, float]:
    """Metrics if the policy never intervenes."""
    counts = ConfusionCounts()
    for _ in range(num_failures):
        counts.update(ground_truth_failed=True, intervened=False)
    for _ in range(num_successes):
        counts.update(ground_truth_failed=False, intervened=False)
    metrics = _metrics_from_counts(counts)
    return {
        "accuracy": float(metrics["accuracy"] or 0.0),
        "f1": float(metrics["f1"] or 0.0),
    }


def _prob_intervene_random_confidence(
    num_batches: int,
    consecutive_n: int,
    *,
    p_low: float = 0.5,
) -> float:
    """P(intervene) when each batch is low-confidence i.i.d. with probability p_low."""
    if num_batches < consecutive_n:
        return 0.0

    probs = [0.0] * consecutive_n
    probs[0] = 1.0
    p_intervene = 0.0
    for _ in range(num_batches):
        new_probs = [0.0] * consecutive_n
        for streak in range(consecutive_n):
            mass = probs[streak]
            if mass == 0:
                continue
            next_streak = streak + 1
            if next_streak >= consecutive_n:
                p_intervene += mass * p_low
            else:
                new_probs[next_streak] += mass * p_low
            new_probs[0] += mass * (1 - p_low)
        probs = new_probs
    return p_intervene


def _random_confidence_metrics_for_n(
    scored_videos: list[VideoScoreResult],
    consecutive_n: int,
    *,
    p_low: float = 0.5,
) -> dict[str, float]:
    """Expected accuracy/F1 if confidence is i.i.d. low with probability p_low."""
    exp_tp = exp_fp = exp_fn = exp_tn = 0.0
    for video in scored_videos:
        p_int = _prob_intervene_random_confidence(
            len(video.batches),
            consecutive_n,
            p_low=p_low,
        )
        if video.ground_truth_failed:
            exp_tp += p_int
            exp_fn += 1.0 - p_int
        else:
            exp_fp += p_int
            exp_tn += 1.0 - p_int

    total = exp_tp + exp_fp + exp_fn + exp_tn
    if total == 0:
        return {"accuracy": 0.0, "f1": 0.0}
    accuracy = (exp_tp + exp_tn) / total
    precision = exp_tp / (exp_tp + exp_fp) if (exp_tp + exp_fp) else 0.0
    recall = exp_tp / (exp_tp + exp_fn) if (exp_tp + exp_fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {"accuracy": float(accuracy), "f1": float(f1)}


def random_confidence_baseline_by_n(
    scored_videos: list[VideoScoreResult],
    consecutive_ns: list[int],
    *,
    p_low: float = 0.5,
) -> dict[int, dict[str, float]]:
    """Expected metrics per n under random binary confidence."""
    return {
        n: _random_confidence_metrics_for_n(scored_videos, n, p_low=p_low)
        for n in consecutive_ns
    }


ACCURACY_COLOR = "#1f77b4"
F1_COLOR = "#ff7f0e"


def _add_yaxis_baseline_indicators(
    ax,
    labels: list[tuple[float, str, float, str]],
    *,
    side: str = "right",
    text_x: float | None = None,
    line_x: tuple[float, float] | None = None,
    min_sep: float = 0.055,
) -> None:
    """Place baseline labels and short edge ticks aligned to y values."""
    from matplotlib.transforms import blended_transform_factory

    if side == "right":
        if text_x is None:
            text_x = 1.035
        if line_x is None:
            line_x = (1.0, 1.02)
        ha = "left"
    else:
        if text_x is None:
            text_x = 0.07
        if line_x is None:
            line_x = (0.0, 0.028)
        ha = "right"

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    sorted_labels = sorted(labels, key=lambda item: item[0])
    placed_text_y: list[float] = []

    for y, label, value, color in sorted_labels:
        ax.plot(
            list(line_x),
            [y, y],
            transform=trans,
            color=color,
            linewidth=1.2,
            alpha=0.85,
            clip_on=False,
            zorder=3,
        )

        y_text = y
        for prev in placed_text_y:
            if abs(y_text - prev) < min_sep:
                y_text = prev + min_sep
        placed_text_y.append(y_text)
        ax.text(
            text_x,
            y_text,
            f"{label}\n{value:.2f}",
            transform=trans,
            ha=ha,
            va="center",
            fontsize=7,
            color=color,
            linespacing=0.85,
            clip_on=False,
        )


def plot_metrics_vs_n(
    summary: dict[str, Any],
    output_path: Path,
    *,
    random_baseline_by_n: dict[int, dict[str, float]] | None = None,
) -> None:
    """Plot accuracy and F1 vs consecutive-n threshold from experiment summary."""
    results_by_n = summary.get("results_by_n", {})
    if not results_by_n:
        return

    ns = sorted(int(n) for n in results_by_n)
    accuracies_raw = [results_by_n[str(n)]["metrics"]["accuracy"] for n in ns]
    f1_scores_raw = [results_by_n[str(n)]["metrics"]["f1"] for n in ns]
    accuracies = [_metric_for_plot(v) for v in accuracies_raw]
    f1_scores = [_metric_for_plot(v) for v in f1_scores_raw]

    model = summary.get("model", "unknown")
    scoring_mode = summary.get("scoring_mode", "binary")

    num_failures, num_successes = _dataset_outcome_counts(summary)
    always_baseline = _always_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )
    never_baseline = _never_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, accuracies, marker="o", linewidth=2, label="Accuracy", color=ACCURACY_COLOR)
    ax.plot(ns, f1_scores, marker="s", linewidth=2, label="F1", color=F1_COLOR)

    if random_baseline_by_n:
        random_ns = [n for n in ns if n in random_baseline_by_n]
        random_accs = [random_baseline_by_n[n]["accuracy"] for n in random_ns]
        random_f1s = [random_baseline_by_n[n]["f1"] for n in random_ns]
        ax.plot(
            random_ns,
            random_accs,
            linestyle="--",
            linewidth=1.5,
            color=ACCURACY_COLOR,
            alpha=0.6,
            label="Random confidence — accuracy",
        )
        ax.plot(
            random_ns,
            random_f1s,
            linestyle="--",
            linewidth=1.5,
            color=F1_COLOR,
            alpha=0.6,
            label="Random confidence — F1",
        )

    for n, acc, f1 in zip(ns, accuracies_raw, f1_scores_raw):
        _annotate_metric_point(ax, n, acc, color=ACCURACY_COLOR, y_offset=8)
        _annotate_metric_point(ax, n, f1, color=F1_COLOR, y_offset=-12)

    ax.set_xlabel("Consecutive low-confidence batches (n)")
    ax.set_ylabel("Score")
    ax.set_title(f"Intervention policy metrics vs n ({model}, {scoring_mode})")
    ax.set_xticks(ns)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _add_yaxis_baseline_indicators(
        ax,
        [
            (always_baseline["accuracy"], "always intervene", always_baseline["accuracy"], ACCURACY_COLOR),
            (always_baseline["f1"], "always intervene", always_baseline["f1"], F1_COLOR),
            (never_baseline["accuracy"], "never intervene", never_baseline["accuracy"], ACCURACY_COLOR),
            (never_baseline["f1"], "never intervene", never_baseline["f1"], F1_COLOR),
        ],
        side="right",
    )
    fig.subplots_adjust(right=0.72)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_metrics_vs_window(
    summary: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot accuracy and F1 vs moving-window size (metrics_vs_n style)."""
    results_by_window = summary.get("results_by_window", {})
    if not results_by_window:
        return

    window_ns = sorted(int(w) for w in results_by_window)
    accuracies_raw = [results_by_window[str(w)]["metrics"]["accuracy"] for w in window_ns]
    f1_scores_raw = [results_by_window[str(w)]["metrics"]["f1"] for w in window_ns]
    accuracies = [_metric_for_plot(v) for v in accuracies_raw]
    f1_scores = [_metric_for_plot(v) for v in f1_scores_raw]

    model = summary.get("model", "unknown")
    scoring_mode = summary.get("scoring_mode", "binary")

    first_entry = results_by_window[str(window_ns[0])]
    per_video = first_entry.get("per_video", [])
    if per_video:
        num_failures = sum(1 for entry in per_video if entry.get("ground_truth_failed"))
        num_successes = len(per_video) - num_failures
    else:
        overall = first_entry.get("overall", {})
        num_failures = overall.get("TP", 0) + overall.get("FN", 0)
        num_successes = overall.get("FP", 0) + overall.get("TN", 0)

    always_baseline = _always_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )
    never_baseline = _never_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        window_ns,
        accuracies,
        marker="o",
        linewidth=2,
        label="Accuracy",
        color=ACCURACY_COLOR,
    )
    ax.plot(
        window_ns,
        f1_scores,
        marker="s",
        linewidth=2,
        label="F1",
        color=F1_COLOR,
    )

    for w, acc, f1 in zip(window_ns, accuracies_raw, f1_scores_raw):
        _annotate_metric_point(ax, w, acc, color=ACCURACY_COLOR, y_offset=8)
        _annotate_metric_point(ax, w, f1, color=F1_COLOR, y_offset=-12)

    ax.set_xlabel("Moving window size (past n frames)")
    ax.set_ylabel("Score")
    ax.set_title(
        f"Moving-window intervention metrics vs window size "
        f"({model}, {scoring_mode}, threshold={summary.get('confidence_threshold', 0.3)}, "
        f"skip<{summary.get('skip_before_sec', 0):.0f}s)"
    )
    ax.set_xticks(window_ns)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _add_yaxis_baseline_indicators(
        ax,
        [
            (always_baseline["accuracy"], "always intervene", always_baseline["accuracy"], ACCURACY_COLOR),
            (always_baseline["f1"], "always intervene", always_baseline["f1"], F1_COLOR),
            (never_baseline["accuracy"], "never intervene", never_baseline["accuracy"], ACCURACY_COLOR),
            (never_baseline["f1"], "never intervene", never_baseline["f1"], F1_COLOR),
        ],
        side="right",
    )
    fig.subplots_adjust(right=0.72)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _threshold_label(threshold: float) -> str:
    return f"{threshold:g}"


def _threshold_dir_name(threshold: float) -> str:
    return f"threshold_{_threshold_label(threshold)}"


def plot_metric_vs_n_by_threshold(
    summary: dict[str, Any],
    output_path: Path,
    *,
    metric: str,
) -> None:
    """Plot one metric (accuracy or f1) vs n with a line per confidence threshold."""
    results_by_threshold = summary.get("results_by_threshold", {})
    if not results_by_threshold:
        return

    model = summary.get("model", "unknown")
    scoring_mode = summary.get("scoring_mode", "continuous")
    thresholds = sorted(float(t) for t in results_by_threshold)
    all_ns = sorted(
        {
            int(n)
            for threshold in thresholds
            for n in results_by_threshold[_threshold_label(threshold)]
        }
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    num_failures, num_successes = _dataset_outcome_counts(summary)
    always_baseline = _always_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )
    never_baseline = _never_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )
    always_value = always_baseline[metric]
    never_value = never_baseline[metric]
    for threshold in thresholds:
        thresh_key = _threshold_label(threshold)
        results_by_n = results_by_threshold[thresh_key]
        ns = [n for n in all_ns if str(n) in results_by_n]
        values = [results_by_n[str(n)]["metrics"][metric] for n in ns]
        ax.plot(ns, values, marker="o", linewidth=2, label=f"threshold={thresh_key}")

    metric_title = "Accuracy" if metric == "accuracy" else "F1"
    metric_color = ACCURACY_COLOR if metric == "accuracy" else F1_COLOR
    ax.set_xlabel("Consecutive low-confidence batches (n)")
    ax.set_ylabel(metric_title)
    ax.set_title(f"{metric_title} vs n by confidence threshold ({model}, {scoring_mode})")
    ax.set_xticks(all_ns)
    ylim = (0.2, 1.0) if metric == "accuracy" else (0.4, 1.0)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _add_yaxis_baseline_indicators(
        ax,
        [
            (always_value, "always intervene", always_value, metric_color),
            (never_value, "never intervene", never_value, metric_color),
        ],
        side="right",
    )
    fig.subplots_adjust(right=0.72)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _filter_context_sizes(
    results_by_context_size: dict[str, Any],
    plot_context_sizes: list[int] | None,
) -> list[int]:
    context_sizes = sorted(int(cs) for cs in results_by_context_size)
    if plot_context_sizes is None:
        return context_sizes
    allowed = {int(cs) for cs in plot_context_sizes}
    return [cs for cs in context_sizes if cs in allowed]


def plot_metric_vs_n_by_context_size(
    sweep_summary: dict[str, Any],
    output_path: Path,
    *,
    metric: str,
    plot_context_sizes: list[int] | None = None,
) -> None:
    """Plot one metric vs consecutive-n with a line per VLM context size (frames seen)."""
    results_by_context_size = sweep_summary.get("results_by_context_size", {})
    if not results_by_context_size:
        return

    model = sweep_summary.get("model", "unknown")
    scoring_mode = sweep_summary.get("scoring_mode", "binary")
    context_sizes = _filter_context_sizes(results_by_context_size, plot_context_sizes)
    if not context_sizes:
        return

    all_ns: set[int] = set()
    for cs in context_sizes:
        results_by_n = results_by_context_size[str(cs)].get("results_by_n", {})
        all_ns.update(int(n) for n in results_by_n)
    ns = sorted(all_ns)
    if not ns:
        return

    first_cs = str(context_sizes[0])
    baseline_summary = {
        "results_by_n": results_by_context_size[first_cs].get("results_by_n", {}),
    }
    num_failures, num_successes = _dataset_outcome_counts(baseline_summary)
    always_baseline = _always_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )
    never_baseline = _never_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    metric_color = ACCURACY_COLOR if metric == "accuracy" else F1_COLOR
    baseline_value = always_baseline[metric]
    never_value = never_baseline[metric]

    for cs in context_sizes:
        results_by_n = results_by_context_size[str(cs)].get("results_by_n", {})
        values = [results_by_n[str(n)]["metrics"][metric] for n in ns if str(n) in results_by_n]
        plot_ns = [n for n in ns if str(n) in results_by_n]
        ax.plot(plot_ns, values, marker="o", linewidth=2, label=f"{cs} frame(s)")

    ax.set_xlabel("Consecutive low-confidence batches (n)")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(
        f"{metric.capitalize()} vs n by frames seen ({model}, {scoring_mode}"
        f"{f', frames {context_sizes[0]}-{context_sizes[-1]}' if len(context_sizes) > 1 else f', {context_sizes[0]} frame'})"
    )
    ax.set_xticks(ns)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _add_yaxis_baseline_indicators(
        ax,
        [
            (baseline_value, "always intervene", baseline_value, metric_color),
            (never_value, "never intervene", never_value, metric_color),
        ],
        side="right",
    )
    fig.subplots_adjust(right=0.72)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_latency_vs_context_size(
    sweep_summary: dict[str, Any],
    output_path: Path,
    *,
    plot_context_sizes: list[int] | None = None,
    ylim: tuple[float, float] | None = None,
    x_ticks: list[int] | None = None,
) -> None:
    """Plot mean VLM latency per call vs number of frames sent to the model."""
    results_by_context_size = sweep_summary.get("results_by_context_size", {})
    if not results_by_context_size:
        return

    model = sweep_summary.get("model", "unknown")
    context_sizes = _filter_context_sizes(results_by_context_size, plot_context_sizes)
    if not context_sizes:
        return
    means = [
        results_by_context_size[str(cs)].get("mean_vlm_latency_sec")
        for cs in context_sizes
    ]
    medians = [
        results_by_context_size[str(cs)].get("median_vlm_latency_sec")
        for cs in context_sizes
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(context_sizes, means, marker="o", linewidth=2, label="Mean latency")
    ax.plot(context_sizes, medians, marker="s", linewidth=2, label="Median latency")

    for cs, mean_val in zip(context_sizes, means):
        if mean_val is not None:
            ax.annotate(
                f"{mean_val:.2f}s",
                (cs, mean_val),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
            )

    ax.set_xlabel("Frames seen per VLM call")
    ax.set_ylabel("VLM latency (sec)")
    ax.set_title(f"VLM latency vs frames seen ({model})")
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
    else:
        ax.set_xticks(context_sizes)
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_frames_sweep_plots(
    sweep_dir: Path,
    sweep_summary: dict[str, Any],
    *,
    plot_context_sizes: list[int] | None = None,
    plot_latency_context_sizes: list[int] | None = None,
    latency_ylim: tuple[float, float] | None = None,
    latency_x_ticks: list[int] | None = None,
) -> dict[str, str]:
    """Write cross-context-size comparison plots and record paths."""
    plot_paths: dict[str, str] = {}
    accuracy_path = sweep_dir / "accuracy_vs_n_by_frames.png"
    f1_path = sweep_dir / "f1_vs_n_by_frames.png"
    latency_path = sweep_dir / "latency_vs_frames.png"

    plot_metric_vs_n_by_context_size(
        sweep_summary, accuracy_path, metric="accuracy", plot_context_sizes=plot_context_sizes
    )
    plot_metric_vs_n_by_context_size(
        sweep_summary, f1_path, metric="f1", plot_context_sizes=plot_context_sizes
    )
    plot_latency_vs_context_size(
        sweep_summary,
        latency_path,
        plot_context_sizes=plot_latency_context_sizes,
        ylim=latency_ylim,
        x_ticks=latency_x_ticks,
    )

    plot_paths["accuracy_vs_n_by_frames_png"] = str(accuracy_path)
    plot_paths["f1_vs_n_by_frames_png"] = str(f1_path)
    plot_paths["latency_vs_frames_png"] = str(latency_path)
    if plot_context_sizes is not None:
        plot_paths["plot_context_sizes"] = [int(cs) for cs in plot_context_sizes]
    if plot_latency_context_sizes is not None:
        plot_paths["plot_latency_context_sizes"] = [int(cs) for cs in plot_latency_context_sizes]
    if latency_ylim is not None:
        plot_paths["latency_ylim"] = list(latency_ylim)
    sweep_summary["plot_paths"] = plot_paths
    return plot_paths


def _context_size_dir_name(context_size: int) -> str:
    return f"frames_{context_size}"


def _load_latency_summary(experiment_dir: Path) -> dict[str, Any]:
    latency_path = experiment_dir / "latency_summary.json"
    if not latency_path.exists():
        return {}
    return json.loads(latency_path.read_text(encoding="utf-8"))


def run_frames_context_sweep(
    *,
    experiment_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    model: str = "GPT-4-1",
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
    context_sizes: list[int] | None = None,
    consecutive_ns: list[int] | None = None,
    interval_sec: float = 1.0,
    skip_vlm: bool = False,
    force_rescore: bool = False,
    write_overlays: bool = False,
    experiment_name: str = "experiment_frames_sweep",
    semantic_context: bool = True,
) -> dict[str, Any]:
    """Sweep VLM context size (frames per call); save each size in its own subfolder."""
    context_sizes = context_sizes or [1, 2, 3, 5]
    consecutive_ns = consecutive_ns or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    experiment_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = load_manifest(manifest_path)
    shared_frames_root = experiment_dir / "frames"
    sweep_config_path = experiment_dir / "frames_sweep_config.json"

    sweep_config = {
        "experiment_name": experiment_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "independent_variable": "vlm_context_size_frames",
        "dependent_variables": ["accuracy", "f1", "vlm_latency_sec"],
        "controlled": {
            "scoring_mode": scoring_mode,
            "confidence_threshold": confidence_threshold,
            "intervention_policy": "intervene when n consecutive batches are low-confidence",
            "vlm_early_stop": False,
            "model": model,
            "sampling_interval_sec": interval_sec,
            "semantic_context": semantic_context,
        },
        "dataset": {
            "manifest_path": str(manifest_path.resolve()),
            "num_videos": len(manifest_entries),
        },
        "context_sizes": context_sizes,
        "consecutive_ns": consecutive_ns,
        "skip_vlm": skip_vlm,
    }
    if sweep_config_path.exists():
        existing = json.loads(sweep_config_path.read_text(encoding="utf-8"))
        sweep_config["created_at"] = existing.get("created_at", sweep_config["created_at"])
    sweep_config_path.write_text(json.dumps(sweep_config, indent=2), encoding="utf-8")

    results_by_context_size: dict[str, Any] = {}
    for context_size in context_sizes:
        subdir = experiment_dir / _context_size_dir_name(context_size)
        print(f"\n=== Context size: {context_size} frame(s) -> {subdir} ===")
        summary = run_experiment(
            experiment_dir=subdir,
            manifest_path=manifest_path,
            model=model,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
            consecutive_ns=consecutive_ns,
            interval_sec=interval_sec,
            batch_size=context_size,
            skip_vlm=skip_vlm,
            force_rescore=force_rescore,
            write_overlays=write_overlays,
            experiment_name=f"{experiment_name}_frames_{context_size}",
            frames_root=shared_frames_root,
            semantic_context=semantic_context,
        )
        latency_summary = _load_latency_summary(subdir)
        results_by_context_size[str(context_size)] = {
            "experiment_dir": str(subdir),
            "summary_path": str(subdir / "summary.json"),
            "num_videos": summary.get("num_videos", 0),
            "results_by_n": summary.get("results_by_n", {}),
            "mean_vlm_latency_sec": latency_summary.get("mean_vlm_latency_sec"),
            "median_vlm_latency_sec": latency_summary.get("median_vlm_latency_sec"),
            "total_vlm_latency_sec": latency_summary.get("total_vlm_latency_sec"),
            "num_vlm_calls": latency_summary.get("num_vlm_calls"),
        }

    sweep_summary: dict[str, Any] = {
        "experiment_name": experiment_name,
        "model": model,
        "scoring_mode": scoring_mode,
        "confidence_threshold": confidence_threshold,
        "num_videos": len(manifest_entries),
        "context_sizes": context_sizes,
        "consecutive_ns": consecutive_ns,
        "results_by_context_size": results_by_context_size,
        "dataset": sweep_config["dataset"],
    }
    save_frames_sweep_plots(experiment_dir, sweep_summary)
    sweep_summary_path = experiment_dir / "frames_sweep_summary.json"
    sweep_summary_path.write_text(json.dumps(sweep_summary, indent=2), encoding="utf-8")
    return sweep_summary


def save_summary_plot(experiment_dir: Path, summary: dict[str, Any]) -> dict[str, str]:
    """Write summary metric plots and record paths in summary."""
    plot_paths: dict[str, str] = {}
    if summary.get("results_by_threshold"):
        accuracy_path = experiment_dir / "accuracy_vs_n.png"
        f1_path = experiment_dir / "f1_vs_n.png"
        plot_metric_vs_n_by_threshold(summary, accuracy_path, metric="accuracy")
        plot_metric_vs_n_by_threshold(summary, f1_path, metric="f1")
        plot_paths["accuracy_vs_n_png"] = str(accuracy_path)
        plot_paths["f1_vs_n_png"] = str(f1_path)
        summary["accuracy_vs_n_png"] = plot_paths["accuracy_vs_n_png"]
        summary["f1_vs_n_png"] = plot_paths["f1_vs_n_png"]
    else:
        output_path = experiment_dir / "metrics_vs_n.png"
        random_baseline_by_n = None
        try:
            scored_videos = load_scored_videos(experiment_dir)
            ns = sorted(int(n) for n in summary.get("results_by_n", {}))
            random_baseline_by_n = random_confidence_baseline_by_n(scored_videos, ns)
        except (FileNotFoundError, ValueError):
            pass
        plot_metrics_vs_n(
            summary,
            output_path,
            random_baseline_by_n=random_baseline_by_n,
        )
        plot_paths["metrics_vs_n_png"] = str(output_path)
        summary["metrics_vs_n_png"] = plot_paths["metrics_vs_n_png"]
    return plot_paths


def _metrics_from_counts(counts: ConfusionCounts) -> dict[str, float | None]:
    total = counts.total
    if total == 0:
        return {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    accuracy = (counts.TP + counts.TN) / total
    precision = counts.TP / (counts.TP + counts.FP) if (counts.TP + counts.FP) else None
    recall = counts.TP / (counts.TP + counts.FN) if (counts.TP + counts.FN) else None
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _load_cached_video_score(score_path: Path) -> VideoScoreResult | None:
    """Return cached score, or None if missing, empty, or corrupt."""
    if not score_path.is_file() or score_path.stat().st_size == 0:
        return None
    try:
        data = json.loads(score_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "batches" not in data:
        return None
    return VideoScoreResult(
        video_path=data["video_path"],
        video_name=data["video_name"],
        task_slug=data["task_slug"],
        task=data["task"],
        ground_truth_outcome=data["ground_truth_outcome"],
        ground_truth_failed=data["ground_truth_failed"],
        batches=[BatchScore(**b) for b in data["batches"]],
        total_vlm_latency_sec=data["total_vlm_latency_sec"],
    )


def load_scored_videos(experiment_dir: Path) -> list[VideoScoreResult]:
    """Load cached VLM score results from an existing experiment folder."""
    vlm_scores_dir = experiment_dir / "vlm_scores"
    if not vlm_scores_dir.is_dir():
        raise FileNotFoundError(f"No vlm_scores directory in {experiment_dir}")

    scored_videos: list[VideoScoreResult] = []
    for score_path in sorted(vlm_scores_dir.glob("*.json")):
        video_result = _load_cached_video_score(score_path)
        if video_result is None:
            print(f"Skipping invalid cached score: {score_path.name}")
            continue
        scored_videos.append(video_result)
    if not scored_videos:
        raise ValueError(f"No cached VLM scores found in {vlm_scores_dir}")
    return scored_videos


def sweep_consecutive_ns(
    *,
    experiment_dir: Path,
    scored_videos: list[VideoScoreResult],
    consecutive_ns: list[int],
    model: str,
    scoring_mode: str,
    confidence_threshold: float,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run post-hoc intervention policy sweep for given n values."""
    if summary is None:
        summary = {
            "experiment_name": experiment_dir.name,
            "model": model,
            "scoring_mode": scoring_mode,
            "confidence_threshold": confidence_threshold,
            "num_videos": len(scored_videos),
            "results_by_n": {},
        }
    summary.setdefault("results_by_n", {})

    for n in consecutive_ns:
        n_dir = experiment_dir / f"n_{n}"
        n_dir.mkdir(parents=True, exist_ok=True)

        overall = ConfusionCounts()
        by_task: dict[str, dict[str, Any]] = {}
        per_video_results: list[dict[str, Any]] = []

        for video_result in scored_videos:
            policy = apply_intervention_policy(
                video_result.batches,
                n,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
            )
            policy_latency_total = policy["policy_latency_sec"]
            per_video = {
                "video": video_result.video_name,
                "task_slug": video_result.task_slug,
                "task": video_result.task,
                "ground_truth_outcome": video_result.ground_truth_outcome,
                "ground_truth_failed": video_result.ground_truth_failed,
                "intervened": policy["intervened"],
                "intervention_time_sec": policy["intervention_time_sec"],
                "policy_latency_sec": policy_latency_total,
                "total_vlm_latency_sec": video_result.total_vlm_latency_sec,
            }
            per_video_results.append(per_video)

            overall.update(
                ground_truth_failed=video_result.ground_truth_failed,
                intervened=policy["intervened"],
            )

            task_entry = by_task.setdefault(
                video_result.task_slug,
                {
                    "task": video_result.task,
                    "counts": ConfusionCounts(),
                    "videos": [],
                },
            )
            task_entry["counts"].update(
                ground_truth_failed=video_result.ground_truth_failed,
                intervened=policy["intervened"],
            )
            task_entry["videos"].append(per_video)

        confusion = {
            "consecutive_n": n,
            "overall": overall.to_dict(),
            "overall_metrics": _metrics_from_counts(overall),
            "by_task": {
                slug: {
                    "task": info["task"],
                    "counts": info["counts"].to_dict(),
                    "metrics": _metrics_from_counts(info["counts"]),
                    "videos": info["videos"],
                }
                for slug, info in by_task.items()
            },
            "per_video": per_video_results,
            "definitions": {
                "TP": "failed rollout, intervened",
                "FP": "succeeded rollout, intervened",
                "FN": "failed rollout, did not intervene",
                "TN": "succeeded rollout, did not intervene",
            },
        }
        (n_dir / "confusion_matrix.json").write_text(
            json.dumps(confusion, indent=2),
            encoding="utf-8",
        )
        plot_confusion_matrix(
            overall,
            n_dir / "confusion_matrix.png",
            title=f"Confusion matrix (n={n}, {model}, {scoring_mode})",
        )
        summary["results_by_n"][str(n)] = {
            "overall": overall.to_dict(),
            "metrics": _metrics_from_counts(overall),
            "confusion_matrix_json": str(n_dir / "confusion_matrix.json"),
            "confusion_matrix_png": str(n_dir / "confusion_matrix.png"),
        }

    return summary


def sweep_thresholds_and_ns(
    *,
    experiment_dir: Path,
    scored_videos: list[VideoScoreResult],
    consecutive_ns: list[int],
    confidence_thresholds: list[float],
    model: str,
    scoring_mode: str,
    experiment_name: str,
) -> dict[str, Any]:
    """Sweep consecutive-n at multiple confidence thresholds (continuous mode)."""
    summary: dict[str, Any] = {
        "experiment_name": experiment_name,
        "model": model,
        "scoring_mode": scoring_mode,
        "confidence_thresholds": confidence_thresholds,
        "num_videos": len(scored_videos),
        "results_by_threshold": {},
    }

    for threshold in confidence_thresholds:
        threshold_dir = experiment_dir / _threshold_dir_name(threshold)
        threshold_summary = sweep_consecutive_ns(
            experiment_dir=threshold_dir,
            scored_videos=scored_videos,
            consecutive_ns=consecutive_ns,
            model=model,
            scoring_mode=scoring_mode,
            confidence_threshold=threshold,
            summary={
                "experiment_name": experiment_name,
                "model": model,
                "scoring_mode": scoring_mode,
                "confidence_threshold": threshold,
                "num_videos": len(scored_videos),
                "results_by_n": {},
            },
        )
        summary["results_by_threshold"][_threshold_label(threshold)] = threshold_summary[
            "results_by_n"
        ]

    return summary


def sweep_moving_window_ns(
    *,
    experiment_dir: Path,
    scored_videos: list[VideoScoreResult],
    window_ns: list[int],
    model: str,
    scoring_mode: str,
    confidence_threshold: float,
    skip_before_sec: float = 0.0,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run moving-window average intervention policy for given window sizes."""
    if summary is None:
        summary = {
            "experiment_name": experiment_dir.name,
            "model": model,
            "scoring_mode": scoring_mode,
            "confidence_threshold": confidence_threshold,
            "num_videos": len(scored_videos),
            "policy": "moving_window_average",
            "skip_before_sec": skip_before_sec,
            "results_by_window": {},
        }
    summary.setdefault("results_by_window", {})

    for window_n in window_ns:
        window_dir = experiment_dir / f"window_{window_n}"
        window_dir.mkdir(parents=True, exist_ok=True)

        overall = ConfusionCounts()
        by_task: dict[str, dict[str, Any]] = {}
        per_video_results: list[dict[str, Any]] = []

        for video_result in scored_videos:
            policy = apply_moving_window_intervention_policy(
                video_result.batches,
                window_n,
                scoring_mode=scoring_mode,
                confidence_threshold=confidence_threshold,
                skip_before_sec=skip_before_sec,
            )
            per_video = {
                "video": video_result.video_name,
                "task_slug": video_result.task_slug,
                "task": video_result.task,
                "ground_truth_outcome": video_result.ground_truth_outcome,
                "ground_truth_failed": video_result.ground_truth_failed,
                "intervened": policy["intervened"],
                "intervention_time_sec": policy["intervention_time_sec"],
                "policy_latency_sec": policy["policy_latency_sec"],
                "total_vlm_latency_sec": video_result.total_vlm_latency_sec,
            }
            per_video_results.append(per_video)
            overall.update(
                ground_truth_failed=video_result.ground_truth_failed,
                intervened=policy["intervened"],
            )

            task_entry = by_task.setdefault(
                video_result.task_slug,
                {
                    "task": video_result.task,
                    "counts": ConfusionCounts(),
                    "videos": [],
                },
            )
            task_entry["counts"].update(
                ground_truth_failed=video_result.ground_truth_failed,
                intervened=policy["intervened"],
            )
            task_entry["videos"].append(per_video)

        confusion = {
            "window_n": window_n,
            "policy": "moving_window_average",
            "confidence_threshold": confidence_threshold,
            "skip_before_sec": skip_before_sec,
            "overall": overall.to_dict(),
            "overall_metrics": _metrics_from_counts(overall),
            "by_task": {
                slug: {
                    "task": info["task"],
                    "counts": info["counts"].to_dict(),
                    "metrics": _metrics_from_counts(info["counts"]),
                    "videos": info["videos"],
                }
                for slug, info in by_task.items()
            },
            "per_video": per_video_results,
            "definitions": {
                "TP": "failed rollout, intervened",
                "FP": "succeeded rollout, intervened",
                "FN": "failed rollout, did not intervene",
                "TN": "succeeded rollout, did not intervene",
            },
        }
        (window_dir / "confusion_matrix.json").write_text(
            json.dumps(confusion, indent=2),
            encoding="utf-8",
        )
        plot_confusion_matrix(
            overall,
            window_dir / "confusion_matrix.png",
            title=(
                f"Moving-window confusion matrix (window={window_n}, "
                f"{model}, {scoring_mode}, threshold={confidence_threshold}, "
                f"skip<{skip_before_sec:.0f}s)"
            ),
        )

        summary["results_by_window"][str(window_n)] = {
            "overall": overall.to_dict(),
            "metrics": _metrics_from_counts(overall),
            "per_video": per_video_results,
            "confusion_matrix_json": str(window_dir / "confusion_matrix.json"),
            "confusion_matrix_png": str(window_dir / "confusion_matrix.png"),
        }

    return summary


def analyze_moving_window_on_frames_sweep(
    sweep_dir: Path,
    *,
    window_ns: list[int] | None = None,
    confidence_threshold: float = 0.3,
    skip_before_sec: float = 0.0,
) -> dict[str, Any]:
    """Evaluate moving-window policy across frames_<N> sub-experiments."""
    sweep_dir = sweep_dir.resolve()
    frames_summary_path = sweep_dir / "frames_sweep_summary.json"
    if not frames_summary_path.exists():
        raise FileNotFoundError(f"Missing {frames_summary_path}")

    frames_summary = json.loads(frames_summary_path.read_text(encoding="utf-8"))
    context_sizes = [int(cs) for cs in frames_summary.get("context_sizes", [])]
    if not context_sizes:
        raise ValueError("No context_sizes in frames_sweep_summary.json")

    if window_ns is None:
        window_ns = list(range(1, 11))

    model = frames_summary.get("model", "GPT-4-1")
    scoring_mode = frames_summary.get("scoring_mode", "binary")

    results_by_context_size: dict[str, Any] = {}
    for cs in context_sizes:
        exp_dir = sweep_dir / f"frames_{cs}"
        scored_videos = load_scored_videos(exp_dir)
        sub_summary = sweep_moving_window_ns(
            experiment_dir=exp_dir,
            scored_videos=scored_videos,
            window_ns=window_ns,
            model=model,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
            skip_before_sec=skip_before_sec,
        )
        results_by_context_size[str(cs)] = {
            "experiment_dir": str(exp_dir),
            "num_videos": len(scored_videos),
            "results_by_window": sub_summary["results_by_window"],
        }

    analysis = {
        "sweep_dir": str(sweep_dir),
        "policy": "moving_window_average",
        "confidence_rule": (
            f"intervene when mean confidence over past window_n frames < {confidence_threshold} "
            f"({confidence_threshold} counts as confident)"
        ),
        "model": model,
        "scoring_mode": scoring_mode,
        "confidence_threshold": confidence_threshold,
        "skip_before_sec": skip_before_sec,
        "window_ns": window_ns,
        "context_sizes": context_sizes,
        "results_by_context_size": results_by_context_size,
    }
    out_path = sweep_dir / "moving_window_analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    return analysis


def plot_metric_vs_window_by_context_size(
    moving_window_summary: dict[str, Any],
    output_path: Path,
    *,
    metric: str,
    plot_context_sizes: list[int] | None = None,
) -> None:
    """Plot accuracy or F1 vs moving-window size with one line per VLM context size."""
    results_by_context_size = moving_window_summary.get("results_by_context_size", {})
    if not results_by_context_size:
        return

    model = moving_window_summary.get("model", "unknown")
    scoring_mode = moving_window_summary.get("scoring_mode", "binary")
    context_sizes = _filter_context_sizes(results_by_context_size, plot_context_sizes)
    if not context_sizes:
        return

    window_ns = sorted(int(w) for w in moving_window_summary.get("window_ns", []))
    if not window_ns:
        all_windows: set[int] = set()
        for cs in context_sizes:
            all_windows.update(
                int(w) for w in results_by_context_size[str(cs)].get("results_by_window", {})
            )
        window_ns = sorted(all_windows)
    if not window_ns:
        return

    first_cs = str(context_sizes[0])
    first_results = results_by_context_size[first_cs]["results_by_window"]
    num_failures = sum(
        1
        for entry in first_results.get(str(window_ns[0]), {}).get("per_video", [])
        if entry.get("ground_truth_failed")
    )
    num_successes = sum(
        1
        for entry in first_results.get(str(window_ns[0]), {}).get("per_video", [])
        if not entry.get("ground_truth_failed")
    )
    always_baseline = _always_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )
    never_baseline = _never_intervene_baseline(
        num_failures=num_failures,
        num_successes=num_successes,
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    metric_color = ACCURACY_COLOR if metric == "accuracy" else F1_COLOR

    for cs in context_sizes:
        results_by_window = results_by_context_size[str(cs)].get("results_by_window", {})
        values = [
            results_by_window[str(w)]["metrics"][metric]
            for w in window_ns
            if str(w) in results_by_window
        ]
        plot_windows = [w for w in window_ns if str(w) in results_by_window]
        ax.plot(plot_windows, values, marker="o", linewidth=2, label=f"{cs} frame(s)")

    ax.set_xlabel("Moving window size (past n frames)")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(
        f"{metric.capitalize()} vs moving-window size ({model}, {scoring_mode}, "
        f"threshold={moving_window_summary.get('confidence_threshold', 0.3)}, "
        f"skip<{moving_window_summary.get('skip_before_sec', 0):.0f}s)"
    )
    ax.set_xticks(window_ns)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _add_yaxis_baseline_indicators(
        ax,
        [
            (always_baseline[metric], "always intervene", always_baseline[metric], metric_color),
            (never_baseline[metric], "never intervene", never_baseline[metric], metric_color),
        ],
        side="right",
    )
    fig.subplots_adjust(right=0.72)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_moving_window_plots(
    sweep_dir: Path,
    moving_window_summary: dict[str, Any],
    *,
    plot_context_sizes: list[int] | None = None,
) -> dict[str, str]:
    """Write moving-window accuracy/F1 plots and record paths."""
    plot_paths: dict[str, str] = {}
    accuracy_path = sweep_dir / "accuracy_vs_window_by_frames.png"
    f1_path = sweep_dir / "f1_vs_window_by_frames.png"

    plot_metric_vs_window_by_context_size(
        moving_window_summary,
        accuracy_path,
        metric="accuracy",
        plot_context_sizes=plot_context_sizes,
    )
    plot_metric_vs_window_by_context_size(
        moving_window_summary,
        f1_path,
        metric="f1",
        plot_context_sizes=plot_context_sizes,
    )
    plot_paths["accuracy_vs_window_by_frames_png"] = str(accuracy_path)
    plot_paths["f1_vs_window_by_frames_png"] = str(f1_path)

    context_sizes = _filter_context_sizes(
        moving_window_summary.get("results_by_context_size", {}),
        plot_context_sizes,
    )
    for cs in context_sizes:
        cs_entry = moving_window_summary["results_by_context_size"][str(cs)]
        sub_summary = {
            "model": moving_window_summary.get("model", "unknown"),
            "scoring_mode": moving_window_summary.get("scoring_mode", "binary"),
            "confidence_threshold": moving_window_summary.get("confidence_threshold", 0.3),
            "skip_before_sec": moving_window_summary.get("skip_before_sec", 0.0),
            "results_by_window": cs_entry.get("results_by_window", {}),
        }
        metrics_path = sweep_dir / f"frames_{cs}" / "metrics_vs_window.png"
        plot_metrics_vs_window(sub_summary, metrics_path)
        plot_paths[f"frames_{cs}_metrics_vs_window_png"] = str(metrics_path)

    moving_window_summary["plot_paths"] = plot_paths
    return plot_paths


def append_consecutive_ns(
    experiment_dir: Path,
    consecutive_ns: list[int],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Append n-sweep results to an existing experiment using cached VLM scores."""
    experiment_dir = experiment_dir.resolve()
    config_path = experiment_dir / "experiment_config.json"
    summary_path = experiment_dir / "summary.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing experiment_config.json in {experiment_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    controlled = config.get("controlled", {})
    model = controlled.get("model", "GPT-4-1")
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = controlled.get("confidence_threshold") or 0.5

    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "experiment_name": config.get("experiment_name", experiment_dir.name),
            "model": model,
            "scoring_mode": scoring_mode,
            "confidence_threshold": confidence_threshold,
            "num_videos": config.get("dataset", {}).get("num_videos", 0),
            "results_by_n": {},
        }

    to_run = []
    for n in consecutive_ns:
        n_key = str(n)
        if not overwrite and n_key in summary.get("results_by_n", {}):
            print(f"Skipping n={n} (already in summary)")
            continue
        to_run.append(n)

    if not to_run:
        print("No new n values to compute.")
        return summary

    scored_videos = load_scored_videos(experiment_dir)
    summary["num_videos"] = len(scored_videos)
    sweep_consecutive_ns(
        experiment_dir=experiment_dir,
        scored_videos=scored_videos,
        consecutive_ns=to_run,
        model=model,
        scoring_mode=scoring_mode,
        confidence_threshold=confidence_threshold,
        summary=summary,
    )

    updated_ns = sorted(set(config.get("consecutive_ns", [])) | set(to_run))
    config["consecutive_ns"] = updated_ns
    config["appended_at"] = datetime.now(timezone.utc).isoformat()
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_summary_plot(experiment_dir, summary)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_experiment(
    *,
    experiment_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    model: str = "GPT-4-1",
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
    confidence_thresholds: list[float] | None = None,
    consecutive_ns: list[int] | None = None,
    interval_sec: float = 1.0,
    batch_size: int = 5,
    skip_vlm: bool = False,
    force_rescore: bool = False,
    write_overlays: bool = False,
    experiment_name: str = "experiment_01",
    frames_root: Path | None = None,
    semantic_context: bool = True,
) -> dict[str, Any]:
    consecutive_ns = consecutive_ns or [3, 4, 5, 6, 7]
    if confidence_thresholds is None:
        confidence_thresholds = [confidence_threshold]
    experiment_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = load_manifest(manifest_path)
    config = {
        "experiment_name": experiment_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "independent_variable": "consecutive_low_confidence_n",
        "dependent_variable": "confusion_matrix",
        "controlled": {
            "scoring_mode": scoring_mode,
            "confidence_threshold": (
                confidence_thresholds[0]
                if scoring_mode == "continuous" and len(confidence_thresholds) == 1
                else None
            ),
            "confidence_thresholds": (
                confidence_thresholds if scoring_mode == "continuous" else None
            ),
            "intervention_policy": "intervene when n consecutive batches are low-confidence",
            "vlm_early_stop": False,
            "image_augmentation": False,
            "model": model,
            "sampling_interval_sec": interval_sec,
            "context_size": batch_size,
            "semantic_context": semantic_context,
        },
        "dataset": {
            "manifest_path": str(manifest_path.resolve()),
            "suite": "libero_10_curated",
            "num_videos": len(manifest_entries),
        },
        "consecutive_ns": consecutive_ns,
        "skip_vlm": skip_vlm,
    }
    (experiment_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    vlm_scores_dir = experiment_dir / "vlm_scores"
    vlm_scores_dir.mkdir(parents=True, exist_ok=True)
    if frames_root is None:
        frames_root = experiment_dir / "frames"

    scored_videos: list[VideoScoreResult] = []
    latency_records: list[dict[str, Any]] = []

    for entry in manifest_entries:
        video_path = Path(entry["path"])
        stem = _score_cache_stem(entry, video_path)
        score_path = vlm_scores_dir / f"{stem}.json"

        cached = None if force_rescore else _load_cached_video_score(score_path)
        if cached is not None:
            video_result = cached
            # Keep cache identity aligned with unique stem (uncurated shared basenames).
            video_result.video_name = f"{stem}{video_path.suffix}"
            video_result.task_slug = entry["task_slug"]
            video_result.ground_truth_outcome = entry["outcome"]
            video_result.ground_truth_failed = entry["outcome"] == "failure"
        else:
            if not video_path.is_file() or video_path.stat().st_size == 0:
                print(f"Skipping {stem}: missing or empty video ({video_path})")
                continue
            if score_path.exists() and not force_rescore:
                print(f"Re-scoring {stem} (cached score missing or corrupt) ...")
            else:
                print(f"Scoring {stem} ...")
            frames_dir = frames_root / stem
            try:
                video_result = score_video_full(
                    video_path,
                    entry["task"],
                    model=model,
                    frames_dir=frames_dir,
                    interval_sec=interval_sec,
                    batch_size=batch_size,
                    scoring_mode=scoring_mode,
                    confidence_threshold=confidence_thresholds[0],
                    skip_vlm=skip_vlm,
                    semantic_context=semantic_context,
                )
            except (FileNotFoundError, RuntimeError, OSError) as exc:
                print(f"Skipping {stem}: unreadable video ({exc})")
                continue
            video_result.video_name = f"{stem}{video_path.suffix}"
            video_result.task_slug = entry["task_slug"]
            video_result.ground_truth_outcome = entry["outcome"]
            video_result.ground_truth_failed = entry["outcome"] == "failure"
            score_path.write_text(json.dumps(video_result.to_dict(), indent=2), encoding="utf-8")

        scored_videos.append(video_result)
        for batch_idx, batch in enumerate(video_result.batches):
            latency_records.append(
                {
                    "video": video_result.video_name,
                    "task_slug": video_result.task_slug,
                    "batch_index": batch_idx,
                    "center_time_sec": batch.center_time_sec,
                    "vlm_latency_sec": batch.vlm_latency_sec,
                }
            )

    vlm_latencies = [r["vlm_latency_sec"] for r in latency_records if r["vlm_latency_sec"] > 0]
    latency_summary = {
        "num_vlm_calls": len(vlm_latencies),
        "total_vlm_latency_sec": float(sum(vlm_latencies)),
        "mean_vlm_latency_sec": float(np.mean(vlm_latencies)) if vlm_latencies else None,
        "median_vlm_latency_sec": float(np.median(vlm_latencies)) if vlm_latencies else None,
        "per_call": latency_records,
    }
    (experiment_dir / "latency_summary.json").write_text(
        json.dumps(latency_summary, indent=2),
        encoding="utf-8",
    )

    if write_overlays:
        write_all_overlays(
            experiment_dir,
            scored_videos,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_thresholds[0],
        )

    if scoring_mode == "continuous" and len(confidence_thresholds) > 1:
        summary = sweep_thresholds_and_ns(
            experiment_dir=experiment_dir,
            scored_videos=scored_videos,
            consecutive_ns=consecutive_ns,
            confidence_thresholds=confidence_thresholds,
            model=model,
            scoring_mode=scoring_mode,
            experiment_name=experiment_name,
        )
    else:
        summary = sweep_consecutive_ns(
            experiment_dir=experiment_dir,
            scored_videos=scored_videos,
            consecutive_ns=consecutive_ns,
            model=model,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_thresholds[0],
            summary={
                "experiment_name": experiment_name,
                "model": model,
                "scoring_mode": scoring_mode,
                "confidence_threshold": confidence_thresholds[0],
                "num_videos": len(scored_videos),
                "results_by_n": {},
            },
        )

    save_summary_plot(experiment_dir, summary)
    (experiment_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
