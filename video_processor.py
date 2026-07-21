"""Extract timestamped frames from video files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class ExtractedFrame:
    path: Path
    timestamp_sec: float
    frame_index: int


def _overlay_timestamp(image_bgr: np.ndarray, timestamp_sec: float) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)

    text = f"t={timestamp_sec:.1f}s"
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except OSError:
        font = ImageFont.load_default()

    x, y = 12, 12
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle(bbox, fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    interval_sec: float = 1.0,
) -> list[ExtractedFrame]:
    """Sample one frame every `interval_sec` seconds and save with time overlay."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if interval_sec <= 0:
        raise ValueError("interval_sec must be positive.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration_sec = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps

    frames: list[ExtractedFrame] = []
    t = 0.0
    idx = 0
    while t <= duration_sec + 1e-6:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        stamped = _overlay_timestamp(frame, t)
        out_path = output_dir / f"frame_{idx:05d}_t{t:.1f}s.jpg"
        cv2.imwrite(str(out_path), stamped)
        frames.append(ExtractedFrame(path=out_path, timestamp_sec=t, frame_index=idx))
        idx += 1
        t += interval_sec

    cap.release()
    if not frames:
        raise RuntimeError(f"No frames extracted from {video_path}")
    return frames


_FRAME_NAME_RE = re.compile(r"frame_(\d+)_t([\d.]+)s\.jpg$", re.IGNORECASE)


def load_frames(output_dir: str | Path) -> list[ExtractedFrame] | None:
    """Load previously extracted frames from disk, if present."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None

    frames: list[ExtractedFrame] = []
    for path in sorted(output_dir.glob("frame_*.jpg")):
        match = _FRAME_NAME_RE.match(path.name)
        if not match:
            continue
        frames.append(
            ExtractedFrame(
                path=path,
                timestamp_sec=float(match.group(2)),
                frame_index=int(match.group(1)),
            )
        )

    return frames or None


def iter_frame_batches(
    frames: list[ExtractedFrame],
    batch_size: int = 5,
) -> list[tuple[list[ExtractedFrame], float]]:
    """Return sliding windows of `batch_size` frames with center timestamp."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if len(frames) < batch_size:
        return [(frames, frames[-1].timestamp_sec)]

    batches: list[tuple[list[ExtractedFrame], float]] = []
    for start in range(0, len(frames) - batch_size + 1):
        window = frames[start : start + batch_size]
        center_t = window[batch_size // 2].timestamp_sec
        batches.append((window, center_t))
    return batches


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Extract timestamped frames from a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between frames")
    args = parser.parse_args()

    frames = extract_frames(args.video, args.output_dir, interval_sec=args.interval)
    print(f"Extracted {len(frames)} frames to {args.output_dir}")


if __name__ == "__main__":
    main()
