#!/usr/bin/env python3
"""Render MLP intervention-score overlay videos for the held-out (test) episodes.

For every episode in the test split (``experiments/MLP/splits.json``) this loads
the trained ``InterventionMLP`` checkpoint, scores every sliding window of the
episode, and burns a timeline overlay onto the episode's agentview video:

  * a live score curve (prob of the window ENDING at each time),
  * the decision threshold,
  * the ground-truth human intervention time (green),
  * the model's predicted intervention time = first window whose score crosses
    the threshold, reported at that window's END (red),
  * a moving playhead cursor.

Outputs one ``<episode>.mp4`` per test episode plus a ``manifest.json`` into
``experiments/MLP/test_overlays`` by default.

The HUD shows frame index, timestep, MLP score, and human intervention label
(1 iff any annotated intervention falls in ``[t - window_sec, t]``).
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Model.train_eval_robot import timed_label
from intervention_mlp.Model.robot_mlp import InterventionMLP

from intervention_mlp import REPO_ROOT  # noqa: E402
DEFAULT_DATA = REPO_ROOT / "datasets" / "libero10_debounce_fps3_win5s_15states_slide1s.pt"
DEFAULT_MLP_DIR = REPO_ROOT / "experiments" / "MLP"

PANEL_H = 180
MARGIN_L = 70
MARGIN_R = 20
GREEN = (60, 200, 60)
RED = (60, 60, 230)
YELLOW = (40, 200, 220)
BLUE = (230, 160, 40)
MAGENTA = (220, 70, 220)
WHITE = (255, 255, 255)
GREY = (150, 150, 150)


def transcode_h264(source_path: Path, output_path: Path) -> None:
    """Convert an intermediate video to browser-compatible H.264 MP4."""
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "FFmpeg is required to create browser-compatible H.264 overlays."
        ) from exc
    except subprocess.CalledProcessError as exc:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg failed to encode overlay: {output_path}") from exc


def load_model(ckpt: dict[str, Any], device: torch.device) -> InterventionMLP:
    model = InterventionMLP(
        in_dim=int(ckpt["in_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def score_all_windows(
    model: InterventionMLP,
    X_flat: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    Xn = (X_flat - mean) / std
    logits = model(Xn.to(device)).cpu()
    return torch.sigmoid(logits).numpy()


def resolve_video_path(
    run_dir: Path, prefer: str, viewpoint: str = "agentview"
) -> Path | None:
    """Locate a rendered episode video for the requested viewpoint."""
    ann_path = run_dir / "timestamp_annotations.json"
    if viewpoint == "agentview" and ann_path.exists():
        vids = (json.loads(ann_path.read_text(encoding="utf-8")).get("videos") or {})
        order = ["raw", "augmented"] if prefer == "raw" else ["augmented", "raw"]
        for key in order:
            rel = vids.get(key)
            if rel and (run_dir / rel).exists():
                return run_dir / rel
    patterns = [
        f"videos/plainVideo/*{viewpoint}*.mp4",
        f"videos/actionVideo/*{viewpoint}*.mp4",
        f"videos/**/*{viewpoint}*.mp4",
    ]
    if viewpoint == "agentview":
        patterns.extend(
            (
                "videos/plainVideo/*.mp4",
                "videos/actionVideo/*.mp4",
                "videos/**/*.mp4",
            )
        )
    for pat in patterns:
        hits = sorted(run_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def resolve_frame_paths(run_dir: Path, viewpoint: str) -> list[Path]:
    """Locate chronological per-timestep current-frame images for a viewpoint."""
    frame_viewpoint = {
        "robotview": "robot0_robotview",
    }.get(viewpoint, viewpoint)
    paths = list(
        run_dir.glob(f"time*/currentFrame/currentFrame_{frame_viewpoint}.png")
    )

    def timestep(path: Path) -> int:
        name = path.parent.parent.name
        try:
            return int(name.removeprefix("time"))
        except ValueError:
            return 0

    return sorted(paths, key=timestep)


def first_positive_end(
    starts: np.ndarray, probs: np.ndarray, *, threshold: float, window_sec: float
) -> float | None:
    order = np.argsort(starts, kind="mergesort")
    for i in order:
        if probs[i] >= threshold:
            return float(starts[i] + window_sec)
    return None


def score_at(t: float, ends: np.ndarray, probs: np.ndarray) -> float | None:
    """Step-hold score: prob of the latest window that has ENDED by time t."""
    done = ends <= t + 1e-9
    if not done.any():
        return None
    return float(probs[done][np.argmax(ends[done])])


def draw_timeline(
    canvas: np.ndarray,
    *,
    t: float,
    duration: float,
    ends: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    threshold_curve: Callable[[np.ndarray], np.ndarray] | None,
    gt_t: float | None,
    pred_t: float | None,
    raw_pred_t: float | None,
    show_raw_gated: bool,
    frame_h: int,
    frame_w: int,
) -> None:
    top = frame_h + 12
    bot = frame_h + PANEL_H - 40
    x0, x1 = MARGIN_L, frame_w - MARGIN_R
    span = max(duration, 1e-6)

    def tx(tt: float) -> int:
        return int(x0 + (tt / span) * (x1 - x0))

    def sy(p: float) -> int:
        return int(bot - p * (bot - top))

    # Axes.
    cv2.line(canvas, (x0, top), (x0, bot), GREY, 1)
    cv2.line(canvas, (x0, bot), (x1, bot), GREY, 1)
    cv2.putText(canvas, "1.0", (8, top + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)
    cv2.putText(canvas, "0.0", (8, bot + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)
    cv2.putText(canvas, "score", (8, (top + bot) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)

    # Constant threshold line or time-varying threshold curve.
    if threshold_curve is None:
        yt = sy(threshold)
        for xx in range(x0, x1, 12):
            cv2.line(canvas, (xx, yt), (min(xx + 6, x1), yt), YELLOW, 1)
        cv2.putText(canvas, f"thr={threshold:.2f}", (x1 - 90, yt - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1, cv2.LINE_AA)
    else:
        threshold_times = np.linspace(0.0, duration, max(int(duration * 6), 2))
        threshold_values = np.asarray(threshold_curve(threshold_times), dtype=np.float64)
        threshold_pts = np.array(
            [[tx(tt), sy(value)] for tt, value in zip(threshold_times, threshold_values)],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [threshold_pts], False, YELLOW, 2, cv2.LINE_AA)
        cv2.putText(
            canvas, "theta(t)", (x1 - 90, sy(float(threshold_values[-1])) - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1, cv2.LINE_AA,
        )

    # Score curve over window END times.
    order = np.argsort(ends, kind="mergesort")
    pts = np.array([[tx(ends[i]), sy(probs[i])] for i in order], dtype=np.int32)
    if len(pts) >= 2:
        cv2.polylines(canvas, [pts], False, WHITE, 2, cv2.LINE_AA)

    # GT + predicted vertical markers.
    if gt_t is not None:
        cv2.line(canvas, (tx(gt_t), top), (tx(gt_t), bot), GREEN, 2)
    if pred_t is not None:
        cv2.line(canvas, (tx(pred_t), top), (tx(pred_t), bot), RED, 2)
    if raw_pred_t is not None:
        cv2.line(canvas, (tx(raw_pred_t), top), (tx(raw_pred_t), bot), MAGENTA, 2)

    # Playhead.
    cv2.line(canvas, (tx(t), top), (tx(t), bot), BLUE, 1)

    # Time ticks every 5 s.
    tick = 5.0
    tt = 0.0
    while tt <= duration + 1e-6:
        cv2.putText(canvas, f"{tt:.0f}", (tx(tt) - 6, bot + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)
        tt += tick

    # Legend.
    ly = frame_h + PANEL_H - 12
    cv2.putText(canvas, "GT", (x0, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 2, cv2.LINE_AA)
    cv2.putText(canvas, "PRED", (x0 + 55, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2, cv2.LINE_AA)
    if show_raw_gated:
        cv2.putText(canvas, "RAW", (x0 + 125, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MAGENTA, 2, cv2.LINE_AA)
    cv2.putText(canvas, "score", (x0 + 180, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 2, cv2.LINE_AA)
    cv2.putText(canvas, "time (s)", (x1 - 90, frame_h + PANEL_H - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA)


def human_label_at(t: float, intervention_times: list[float], window_sec: float) -> int:
    """1 iff any human intervention falls in the window ending at t: [t - window_sec, t]."""
    lo, hi = t - window_sec, t
    return int(any(lo - 1e-9 <= tau <= hi + 1e-9 for tau in intervention_times))


def draw_hud(
    frame: np.ndarray,
    *,
    frame_idx: int,
    t: float,
    cur: float | None,
    threshold: float,
    human_label: int,
    gt_t: float | None,
    pred_t: float | None,
    raw_pred_t: float | None = None,
    show_raw_gated: bool = False,
    gate_active: bool | None = None,
) -> None:
    lines = [
        (f"frame = {frame_idx}", WHITE),
        (f"t = {t:5.2f}s", WHITE),
        (f"theta(t) = {threshold:.3f}", YELLOW),
        (
            f"mlp = {'--' if cur is None else f'{cur:.3f}'}",
            RED if (cur is not None and cur >= threshold) else WHITE,
        ),
        (f"human = {human_label}", GREEN if human_label else WHITE),
        (f"GT   = {'none' if gt_t is None else f'{gt_t:.1f}s'}", GREEN),
        (f"PRED = {'none' if pred_t is None else f'{pred_t:.1f}s'}", RED),
    ]
    if show_raw_gated:
        lines.append(
            (
                "RAW GATED (diagnostic; not used) = "
                f"{'none' if raw_pred_t is None else f'{raw_pred_t:.1f}s'}",
                MAGENTA,
            )
        )
    if gate_active is not None:
        lines.append(
            (
                f"GATE = {'ACTIVE' if gate_active else 'DISABLED'}",
                GREEN if gate_active else GREY,
            )
        )
    if pred_t is not None and t + 1e-6 >= pred_t:
        lines.append(("INTERVENE", RED))
    pad, lh = 8, 22
    w = 440 if show_raw_gated else 200
    cv2.rectangle(frame, (6, 6), (6 + w, 6 + pad + lh * len(lines)), (0, 0, 0), -1)
    y = 6 + pad + 14
    for text, color in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        y += lh


def render_episode(
    *,
    name: str,
    run_dir: Path,
    starts: np.ndarray,
    probs: np.ndarray,
    window_sec: float,
    threshold: float,
    gt_t: float | None,
    pred_t: float | None,
    out_path: Path,
    prefer_video: str,
    intervention_times: list[float] | None = None,
    viewpoint: str = "agentview",
    gate_intervals: list[tuple[float, float]] | None = None,
    raw_pred_t: float | None = None,
    show_raw_gated: bool = False,
    threshold_curve: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any] | None:
    video_path = resolve_video_path(run_dir, prefer_video, viewpoint=viewpoint)
    frame_paths: list[Path] = []
    cap: cv2.VideoCapture | None = None
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"  [skip] cannot open {video_path}")
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 3.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_path = str(video_path)
    else:
        frame_paths = resolve_frame_paths(run_dir, viewpoint)
        if not frame_paths:
            print(f"  [skip] no {viewpoint} media for {name}")
            return None
        first_frame = cv2.imread(str(frame_paths[0]))
        if first_frame is None:
            print(f"  [skip] cannot open {frame_paths[0]}")
            return None
        ann_path = run_dir / "timestamp_annotations.json"
        annotation = (
            json.loads(ann_path.read_text(encoding="utf-8"))
            if ann_path.exists()
            else {}
        )
        fps = float(annotation.get("fps") or 3.0)
        n_frames = len(frame_paths)
        fh, fw = first_frame.shape[:2]
        source_path = str(frame_paths[0].parent.parent.parent / "time*/currentFrame")
    duration = n_frames / fps if n_frames else float(starts.max() + window_sec)

    ends = starts + window_sec
    iv_times = list(intervention_times) if intervention_times is not None else (
        [gt_t] if gt_t is not None else []
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    intermediate_path = out_path.with_name(f".{out_path.stem}.rendering.mp4")
    intermediate_path.unlink(missing_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(intermediate_path), fourcc, fps, (fw, fh + PANEL_H)
    )
    if not writer.isOpened():
        if cap is not None:
            cap.release()
        raise RuntimeError(f"Could not create intermediate overlay: {intermediate_path}")

    idx = 0
    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
        else:
            if idx >= len(frame_paths):
                break
            frame = cv2.imread(str(frame_paths[idx]))
            if frame is None:
                print(f"  [warn] cannot read frame: {frame_paths[idx]}")
                idx += 1
                continue
        t = idx / fps
        gate_active = None
        if gate_intervals is not None:
            gate_active = any(start <= t <= end for start, end in gate_intervals)
        canvas = np.zeros((fh + PANEL_H, fw, 3), dtype=np.uint8)
        canvas[:fh, :, :] = frame
        cur = score_at(t, ends, probs)
        current_threshold = (
            threshold
            if threshold_curve is None
            else float(np.asarray(threshold_curve(np.asarray([t])))[0])
        )
        human = human_label_at(t, iv_times, window_sec)
        draw_timeline(
            canvas, t=t, duration=duration, ends=ends, probs=probs,
            threshold=threshold, threshold_curve=threshold_curve,
            gt_t=gt_t, pred_t=pred_t,
            raw_pred_t=raw_pred_t, show_raw_gated=show_raw_gated,
            frame_h=fh, frame_w=fw,
        )
        draw_hud(
            canvas,
            frame_idx=idx,
            t=t,
            cur=cur,
            threshold=current_threshold,
            human_label=human,
            gt_t=gt_t,
            pred_t=pred_t,
            raw_pred_t=raw_pred_t,
            show_raw_gated=show_raw_gated,
            gate_active=gate_active,
        )
        writer.write(canvas)
        idx += 1

    if cap is not None:
        cap.release()
    writer.release()
    try:
        transcode_h264(intermediate_path, out_path)
    finally:
        intermediate_path.unlink(missing_ok=True)

    return {
        "episode": name,
        "video_src": source_path,
        "viewpoint": viewpoint,
        "overlay_path": str(out_path),
        "gt_first_sec": gt_t,
        "pred_first_sec": pred_t,
        "raw_gated_first_sec": raw_pred_t,
        "n_frames": idx,
        "n_windows": int(len(starts)),
        "gate_intervals_sec": gate_intervals,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_MLP_DIR / "intervention_mlp.pt")
    p.add_argument("--splits", type=Path, default=DEFAULT_MLP_DIR / "splits.json")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_MLP_DIR / "test_overlays")
    p.add_argument("--threshold", type=float, default=None, help="Override the checkpoint threshold.")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--prefer-video", choices=("raw", "augmented"), default="raw")
    p.add_argument(
        "--viewpoint",
        choices=("agentview", "robot0_eye_in_hand", "robotview"),
        default="agentview",
    )
    p.add_argument(
        "--sort-k",
        type=float,
        default=5.0,
        help="Timing tolerance k (sec) used to sort videos into TP/FP/FN/TN folders.",
    )
    args = p.parse_args()

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    bundle = torch.load(args.data, weights_only=False)
    X_flat = bundle["X_flat"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])

    ckpt = torch.load(args.checkpoint, weights_only=False)
    threshold = args.threshold if args.threshold is not None else float(ckpt.get("threshold", 0.5))
    mean = ckpt["feature_mean"].float().unsqueeze(0)
    std = ckpt["feature_std"].float().unsqueeze(0)
    model = load_model(ckpt, device)
    probs_all = score_all_windows(model, X_flat, mean, std, device)
    print(f"Scored {len(probs_all)} windows | threshold={threshold:.3f}")

    test_eps = sorted(json.loads(args.splits.read_text(encoding="utf-8"))["test_episodes"])
    print(f"Test episodes: {len(test_eps)}")

    categories = ("TP", "FP", "FN", "TN")
    for cat in categories:
        (args.output_dir / cat).mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    counts = {c: 0 for c in categories}
    for name in test_eps:
        idx = np.where(episode_ids == name)[0]
        if len(idx) == 0:
            print(f"  [skip] no windows for {name}")
            continue
        run_dir = source_dir / name
        its = collect_intervention_times(run_dir / "timestamp_annotations.json", streams=streams)
        gt_t = float(min(its)) if its else None
        starts = window_start[idx]
        probs = probs_all[idx]
        pred_t = first_positive_end(starts, probs, threshold=threshold, window_sec=window_sec)
        category = timed_label(human_t=gt_t, model_t=pred_t, k=args.sort_k)
        entry = render_episode(
            name=name,
            run_dir=run_dir,
            starts=starts,
            probs=probs,
            window_sec=window_sec,
            threshold=threshold,
            gt_t=gt_t,
            pred_t=pred_t,
            out_path=args.output_dir / category / f"{name}.mp4",
            prefer_video=args.prefer_video,
            intervention_times=list(its),
            viewpoint=args.viewpoint,
        )
        if entry:
            entry["category"] = category
            manifest.append(entry)
            counts[category] += 1
            print(
                f"  [{category}] {name}: GT={entry['gt_first_sec']} PRED={entry['pred_first_sec']} "
                f"-> {entry['overlay_path']}"
            )

    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "sort_k_sec": args.sort_k,
                "category_convention": (
                    "TP: |PRED-GT|<=k; FP: PRED but (no GT or outside k); "
                    "FN: GT but no PRED; TN: neither"
                ),
                "counts": counts,
                "num_videos": len(manifest),
                "videos": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {len(manifest)} overlay videos -> {args.output_dir}")
    print(f"  counts: " + "  ".join(f"{c}={counts[c]}" for c in categories))


if __name__ == "__main__":
    main()
