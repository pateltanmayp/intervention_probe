#!/usr/bin/env python3
"""3-way sweep: context_frames × threshold × consecutive_n for joint motion.

Picks the best (accuracy, then recall, then fewer FPs) configuration and writes
``{augmented,plain}/best_sweep/`` with parameters + confusion matrix + overlay videos.

Labels are timed vs human annotations with ``±tolerance_sec``:
  - augmented: human times from ``attempts.augmented``, overlays on curated ``path``
  - plain: human times from ``attempts.raw``, overlays on curated ``path_plain``

Joint scores come from ``log.json`` (same for both video types).
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

from experiment_libero10 import ConfusionCounts, _metrics_from_counts, plot_confusion_matrix
from joint_motion_intervention import JointMotionConfig, run_joint_motion_intervention
from motion_intervention import load_video_frames
from run_motion_consecutive_sweep import apply_consecutive_low_motion_policy, load_curated_entries


TIMED_DEFINITIONS = {
    "TP": "both intervened and |model_time - human_time| <= tolerance",
    "TN": "neither intervened",
    "FP": "model intervened but outside human interval, or no human intervention",
    "FN": "model did not intervene but human intervened",
}

# map sweep video_type -> annotation stream key in timestamp_annotations.json
ANNOTATION_STREAM = {
    "augmented": "augmented",
    "plain": "raw",
}


def build_all_labelled_entries(
    source_dir: Path,
) -> list[dict[str, Any]]:
    """All task runs with timestamp_annotations.json and >=1 annotation attempt.

    Includes empty-timestamp attempts (no human intervention) and runs with
    markers. Videos are resolved from each run folder (not curated copies).
    """
    source_dir = source_dir.resolve()
    entries: list[dict[str, Any]] = []
    for run_dir in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        ann_path = run_dir / "timestamp_annotations.json"
        log_path = run_dir / "log.json"
        if not ann_path.exists() or not log_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        attempts = ann.get("attempts") or {}
        n_attempts = sum(len(attempts.get(s) or []) for s in attempts)
        if n_attempts == 0:
            continue

        vids = ann.get("videos") or {}
        aug_rel = vids.get("augmented", "videos/actionVideo/actionVideo_agentview.mp4")
        plain_rel = vids.get("raw", "videos/plainVideo/plainVideo_agentview.mp4")
        aug_path = run_dir / aug_rel
        plain_path = run_dir / plain_rel
        if not aug_path.exists() or not plain_path.exists():
            continue

        task_text_path = run_dir / "TaskText.json"
        task_instruction = ""
        task_folder_id = 0
        if task_text_path.exists():
            tt = json.loads(task_text_path.read_text(encoding="utf-8"))
            task_instruction = str(tt.get("task_instruction") or "")
            task_folder_id = int(tt.get("task_id", 0))

        # Folder naming: Task{N}_{SCS|FLR}_...
        parts = run_dir.name.split("_")
        tag = parts[1] if len(parts) > 1 else ""

        def _stream_has_stamps(stream: str) -> bool:
            for att in attempts.get(stream) or []:
                if att.get("timestamps"):
                    return True
            return False

        any_stamps = any(_stream_has_stamps(s) for s in attempts)
        outcome = "failure" if any_stamps else "success"

        entries.append(
            {
                "task_id": task_folder_id + 1,
                "task_folder_id": task_folder_id,
                "task_slug": task_instruction.replace(" ", "_")[:80] or run_dir.name,
                "task": f"Task{task_folder_id}: {task_instruction}".strip(),
                "outcome": outcome,
                "run_tag": tag,
                "episode": len(entries) + 1,
                "camera": "agentview",
                "source_run": run_dir.name,
                "source_run_path": str(run_dir),
                "annotation_label_rule": (
                    "included if timestamp_annotations.json has >=1 attempt "
                    "(empty or non-empty); failure iff any stream has a timestamp"
                ),
                "video": str(Path(aug_rel)),
                "video_plain": str(Path(plain_rel)),
                "path": str(aug_path.resolve()),
                "path_plain": str(plain_path.resolve()),
                "has_augmented_attempts": bool(attempts.get("augmented")),
                "has_raw_attempts": bool(attempts.get("raw")),
                "has_augmented_stamps": _stream_has_stamps("augmented"),
                "has_raw_stamps": _stream_has_stamps("raw"),
            }
        )
    return entries


def human_intervention_rule(video_type: str) -> str:
    stream = ANNOTATION_STREAM[video_type]
    return (
        f"For the '{stream}' annotation attempt stream, take the earliest "
        f"time_sec per attempt; if multiple attempts have timestamps, average "
        f"those first times. (video_type={video_type})"
    )


def human_intervention_time_sec(
    annotation_path: Path,
    *,
    stream: str,
) -> float | None:
    """Average of first timestamps within one annotation stream."""
    if not annotation_path.exists():
        return None
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    attempts = (data.get("attempts") or {}).get(stream) or []
    firsts: list[float] = []
    for attempt in attempts:
        stamps = attempt.get("timestamps") or []
        if not stamps:
            continue
        firsts.append(float(min(float(s["time_sec"]) for s in stamps)))
    if not firsts:
        return None
    return float(np.mean(firsts))


def timed_confusion_label(
    *,
    human_time_sec: float | None,
    model_time_sec: float | None,
    tolerance_sec: float,
) -> str:
    """Classify model vs human intervention under a time tolerance."""
    human = human_time_sec is not None
    model = model_time_sec is not None
    if human and model and abs(float(model_time_sec) - float(human_time_sec)) <= tolerance_sec:
        return "TP"
    if not human and not model:
        return "TN"
    if model and (
        not human
        or abs(float(model_time_sec) - float(human_time_sec)) > tolerance_sec
    ):
        return "FP"
    if human and not model:
        return "FN"
    return "TN"


def fp_subtype(
    *,
    human_time_sec: float | None,
    model_time_sec: float | None,
) -> str | None:
    """FP subtype, or None if not an FP case.

    - no_human: model intervened, human did not
    - earlier: both intervened, model before human (outside tol)
    - later: both intervened, model after human (outside tol)
    """
    if model_time_sec is None:
        return None
    if human_time_sec is None:
        return "no_human"
    if float(model_time_sec) < float(human_time_sec):
        return "earlier"
    if float(model_time_sec) > float(human_time_sec):
        return "later"
    # equal but outside tol shouldn't happen; treat as earlier/later edge
    return "earlier"


FP_SUBTYPE_DEFINITIONS = {
    "no_human": "model intervened, human did not",
    "earlier": "both intervened, model before human first time, outside ±tol",
    "later": "both intervened, model after human first time, outside ±tol",
}


def apply_threshold_to_samples(
    samples: list[dict[str, Any]],
    threshold: float,
) -> list[dict[str, Any]]:
    """Re-label intervene from cached avg_motion without recomputing the log."""
    out: list[dict[str, Any]] = []
    first = True
    for sample in samples:
        avg = sample.get("avg_motion")
        if avg is None:
            out.append(
                {
                    **sample,
                    "intervene": False,
                    "is_first_intervention": False,
                }
            )
            continue
        intervene = float(avg) < threshold
        is_first = False
        if intervene and first:
            is_first = True
            first = False
        out.append(
            {
                **sample,
                "intervene": intervene,
                "is_first_intervention": is_first,
            }
        )
    return out


def score_logs_for_context(
    entries: list[dict[str, Any]],
    *,
    context_frames: int,
    samples_per_sec: float,
    reference: str = "lookahead",
    lookahead_sec: float = 1.0,
) -> list[dict[str, Any]]:
    """Cache avg_motion series for one context size (human times attached later)."""
    config = JointMotionConfig(
        samples_per_sec=samples_per_sec,
        context_frames=context_frames,
        threshold=1e9,
        window_sec=context_frames / samples_per_sec,
        reference=reference,  # type: ignore[arg-type]
        lookahead_sec=lookahead_sec,
    )
    scored: list[dict[str, Any]] = []
    for i, entry in enumerate(entries, start=1):
        log_path = Path(entry["source_run_path"]) / "log.json"
        print(f"  context={context_frames} [{i}/{len(entries)}] {entry['source_run']}")
        result = run_joint_motion_intervention(log_path, config)
        scored.append(
            {
                "video": entry["video"],
                "video_plain": entry.get("video_plain"),
                "path": entry["path"],
                "path_plain": entry.get("path_plain"),
                "source_run": entry["source_run"],
                "source_run_path": entry["source_run_path"],
                "log_path": str(log_path),
                "task_slug": entry["task_slug"],
                "task": entry["task"],
                "outcome": entry["outcome"],
                "ground_truth_failed": entry["outcome"] == "failure",
                "samples": result["samples"],
                "motion_stats": result["motion_stats"],
            }
        )
    return scored


def attach_video_type_fields(
    scored: list[dict[str, Any]],
    *,
    video_type: str,
) -> list[dict[str, Any]]:
    """Set overlay path + human times for augmented or plain.

    Skips runs with no annotation attempts in the corresponding stream.
    """
    stream = ANNOTATION_STREAM[video_type]
    path_key = "path" if video_type == "augmented" else "path_plain"
    video_key = "video" if video_type == "augmented" else "video_plain"
    out: list[dict[str, Any]] = []
    for row in scored:
        ann_path = Path(row["source_run_path"]) / "timestamp_annotations.json"
        if not ann_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        attempts = (ann.get("attempts") or {}).get(stream) or []
        if len(attempts) == 0:
            continue
        video_path = row.get(path_key)
        if not video_path:
            raise KeyError(f"{row['source_run']} missing {path_key}")
        out.append(
            {
                **row,
                "video_type": video_type,
                "overlay_video": row.get(video_key) or row["video"],
                "overlay_path": video_path,
                "human_intervention_time_sec": human_intervention_time_sec(
                    ann_path, stream=stream
                ),
                "annotation_stream": stream,
            }
        )
    return out


def evaluate_combo(
    scored: list[dict[str, Any]],
    *,
    threshold: float,
    consecutive_n: int,
    tolerance_sec: float,
) -> dict[str, Any]:
    counts = ConfusionCounts()
    per_video: list[dict[str, Any]] = []
    for video in scored:
        samples = apply_threshold_to_samples(video["samples"], threshold)
        policy = apply_consecutive_low_motion_policy(samples, consecutive_n)
        human_t = video.get("human_intervention_time_sec")
        model_t = policy["intervention_time_sec"]
        label = timed_confusion_label(
            human_time_sec=human_t,
            model_time_sec=model_t,
            tolerance_sec=tolerance_sec,
        )
        subtype = (
            fp_subtype(human_time_sec=human_t, model_time_sec=model_t)
            if label == "FP"
            else None
        )
        if label == "TP":
            counts.TP += 1
        elif label == "FP":
            counts.FP += 1
        elif label == "FN":
            counts.FN += 1
        else:
            counts.TN += 1
        abs_err = (
            None
            if human_t is None or model_t is None
            else abs(float(model_t) - float(human_t))
        )
        per_video.append(
            {
                "video": video["overlay_video"],
                "path": video["overlay_path"],
                "video_type": video["video_type"],
                "annotation_stream": video["annotation_stream"],
                "source_run": video["source_run"],
                "log_path": video["log_path"],
                "task": video["task"],
                "outcome": video["outcome"],
                "ground_truth_failed": video["ground_truth_failed"],
                "human_intervention_time_sec": human_t,
                "intervened": policy["intervened"],
                "intervention_time_sec": model_t,
                "abs_error_sec": abs_err,
                "within_tolerance": (
                    None if abs_err is None else abs_err <= tolerance_sec
                ),
                "timed_label": label,
                "fp_subtype": subtype,
                "samples": samples,
            }
        )
    metrics = _metrics_from_counts(counts)
    fp_breakdown = {"no_human": 0, "earlier": 0, "later": 0}
    for row in per_video:
        if row["timed_label"] == "FP" and row.get("fp_subtype") in fp_breakdown:
            fp_breakdown[row["fp_subtype"]] += 1
    return {
        "overall": {
            "TP": counts.TP,
            "FP": counts.FP,
            "FN": counts.FN,
            "TN": counts.TN,
        },
        "fp_breakdown": fp_breakdown,
        "metrics": metrics,
        "per_video": per_video,
    }


def write_joint_overlay_on_video(
    *,
    video_path: Path,
    samples: list[dict[str, Any]],
    output_path: Path,
    config: JointMotionConfig,
    consecutive_n: int,
    label: str,
    human_time_sec: float | None = None,
    tolerance_sec: float = 5.0,
    model_time_sec: float | None = None,
) -> None:
    """Overlay joint-motion decisions onto a curated video."""
    frames_bgr, frame_times, _native_fps = load_video_frames(video_path)
    fps = float(config.samples_per_sec)
    t_arr = np.asarray(frame_times, dtype=np.float64)
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer for {output_path}")

    policy = apply_consecutive_low_motion_policy(samples, consecutive_n)
    first_t = (
        float(model_time_sec)
        if model_time_sec is not None
        else policy["intervention_time_sec"]
    )

    streak = 0
    for sample in samples:
        t_sec = float(sample["time_sec"])
        idx = int(np.argmin(np.abs(t_arr - t_sec)))
        canvas = frames_bgr[idx].copy()
        banner = canvas.copy()
        cv2.rectangle(banner, (0, 0), (w, 140), (0, 0, 0), -1)
        canvas = cv2.addWeighted(banner, 0.55, canvas, 0.45, 0)

        avg = sample.get("avg_motion")
        if avg is None:
            streak = 0
            motion_txt = f"avg motion: (warming up)  thr={config.threshold:g}"
            decision = "decision: n/a"
            color = (200, 200, 200)
        else:
            if sample.get("intervene"):
                streak += 1
            else:
                streak = 0
            motion_txt = (
                f"avg motion: {float(avg):.4f}  thr={config.threshold:g}"
            )
            if sample.get("intervene"):
                decision = (
                    f"LOW ({streak}/{consecutive_n})  avg < thr"
                )
                color = (0, 165, 255) if streak < consecutive_n else (0, 0, 255)
            else:
                decision = f"OK (avg >= thr)"
                color = (0, 220, 0)

        human_txt = (
            f"human={human_time_sec:.2f}s"
            if human_time_sec is not None
            else "human=none"
        )
        model_txt = (
            f"model={float(first_t):.2f}s"
            if first_t is not None
            else "model=none"
        )
        cv2.putText(
            canvas,
            f"t={t_sec:.2f}s  [{label}]  {human_txt}  {model_txt}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            motion_txt,
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            (
                f"{decision}  ctx={config.window_frames}  "
                f"n={consecutive_n}  tol=+/-{tolerance_sec:g}s"
            ),
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
        if human_time_sec is not None and t_sec + 0.5 >= float(human_time_sec):
            cv2.putText(
                canvas,
                f"HUMAN INTERVENTION @ {float(human_time_sec):.2f}s",
                (10, 108),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
        # Mark the model-intervention sample (and keep a post-mark after).
        if first_t is not None and t_sec + 1e-6 >= float(first_t):
            mark = abs(t_sec - float(first_t)) < (0.5 / max(fps, 1e-6))
            if mark:
                cv2.rectangle(canvas, (4, 4), (w - 5, h - 5), (0, 0, 255), 4)
                cv2.putText(
                    canvas,
                    f"MODEL INTERVENES @ {float(first_t):.2f}s",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    canvas,
                    f"model intervened @ {float(first_t):.2f}s",
                    (10, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )
        writer.write(canvas)

    writer.release()


def run_sweep_for_video_type(
    *,
    video_type: str,
    type_dir: Path,
    entries: list[dict[str, Any]],
    scored_by_context: dict[int, list[dict[str, Any]]],
    context_frames_list: list[int],
    thresholds: list[float],
    consecutive_ns: list[int],
    samples_per_sec: float,
    tolerance_sec: float,
    manifest_path: Path,
    skip_overlays: bool = False,
    reference: str = "lookahead",
    lookahead_sec: float = 1.0,
) -> dict[str, Any]:
    type_dir.mkdir(parents=True, exist_ok=True)
    best_dir = type_dir / "best_sweep"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)

    signal = (
        f"joint_state[:7]_mean_abs_rel_to_t_plus_{lookahead_sec:g}s"
        if reference == "lookahead"
        else "joint_relative_pose_from_log_robot_state[:7]"
    )
    print(
        f"\n######## {video_type}  annotation={ANNOTATION_STREAM[video_type]}  "
        f"tol=±{tolerance_sec:g}s  ref={reference} -> {type_dir}"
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
                    "reference": reference,
                    "lookahead_sec": lookahead_sec,
                    "signal": signal,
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
                    best = {
                        **row,
                        "per_video": result["per_video"],
                        "fp_breakdown": result["fp_breakdown"],
                    }
                print(
                    f"  [{video_type}] ctx={context_frames} thr={thr:g} n={n}: "
                    f"acc={acc:.3f} "
                    f"TP={result['overall']['TP']} FP={result['overall']['FP']} "
                    f"FN={result['overall']['FN']} TN={result['overall']['TN']} "
                    f"FPsub={result['fp_breakdown']}"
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
                "num_videos": len(entries),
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
    signal = str(
        best.get("signal")
        or "joint_state[:7]_mean_abs_rel_to_t_plus_1s"
    )
    reference = str(best.get("reference") or "lookahead")
    lookahead_sec = float(best.get("lookahead_sec") or 1.0)
    config = JointMotionConfig(
        samples_per_sec=float(best["samples_per_sec"]),
        context_frames=int(best["context_frames"]),
        threshold=float(best["threshold"]),
        window_sec=float(best["window_sec"]),
        reference=reference,  # type: ignore[arg-type]
        lookahead_sec=lookahead_sec,
    )
    fp_breakdown = best.get("fp_breakdown") or {"no_human": 0, "earlier": 0, "later": 0}
    if sum(fp_breakdown.values()) == 0:
        for row in best["per_video"]:
            if row.get("timed_label") == "FP":
                sub = row.get("fp_subtype") or fp_subtype(
                    human_time_sec=row.get("human_intervention_time_sec"),
                    model_time_sec=row.get("intervention_time_sec"),
                )
                row["fp_subtype"] = sub
                if sub in fp_breakdown:
                    fp_breakdown[sub] += 1
    best_json = {
        "parameters": {
            "video_type": video_type,
            "annotation_stream": ANNOTATION_STREAM[video_type],
            "context_frames": best["context_frames"],
            "window_sec": best["window_sec"],
            "samples_per_sec": best["samples_per_sec"],
            "threshold": best["threshold"],
            "consecutive_n": best["consecutive_n"],
            "tolerance_sec": tolerance_sec,
            "reference": reference,
            "lookahead_sec": lookahead_sec,
            "signal": signal,
            "policy": (
                "intervene after consecutive_n low-motion windows "
                f"(mean abs |state - state(t+{lookahead_sec:g}s)| < {best['threshold']:g}) "
                f"with context_frames={best['context_frames']}; "
                f"TP requires |model-human| <= {tolerance_sec:g}s"
                if reference == "lookahead"
                else (
                    "intervene after consecutive_n low-motion windows "
                    f"(avg abs relative-pose diff < {best['threshold']:g}) "
                    f"with context_frames={best['context_frames']}; "
                    f"TP requires |model-human| <= {tolerance_sec:g}s"
                )
            ),
            "human_intervention_rule": human_intervention_rule(video_type),
        },
        "confusion_matrix": best["overall"],
        "fp_breakdown": fp_breakdown,
        "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
        "metrics": best["metrics"],
        "per_video": [
            {k: v for k, v in row.items() if k != "samples"}
            for row in best["per_video"]
        ],
        "definitions": TIMED_DEFINITIONS,
        "manifest": str(manifest_path),
    }
    (best_dir / "best.json").write_text(json.dumps(best_json, indent=2), encoding="utf-8")
    plot_confusion_matrix(
        counts,
        best_dir / "confusion_matrix.png",
        title=(
            f"Best joint TIMED ({video_type}, ±{tolerance_sec:g}s)  "
            f"ctx={best['context_frames']} "
            f"thr={best['threshold']:g} n={best['consecutive_n']}\n"
            f"acc={best['metrics']['accuracy']:.3f}  "
            f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}"
        ),
        fp_breakdown=fp_breakdown,
    )
    (best_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "overall": best["overall"],
                "fp_breakdown": fp_breakdown,
                "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
                "metrics": best["metrics"],
                "parameters": best_json["parameters"],
                "definitions": TIMED_DEFINITIONS,
                "per_video": best_json["per_video"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (best_dir / "fp_breakdown.json").write_text(
        json.dumps(
            {
                "fp_total": best["overall"]["FP"],
                "fp_breakdown": fp_breakdown,
                "definitions": FP_SUBTYPE_DEFINITIONS,
                "videos": [
                    {
                        "source_run": row["source_run"],
                        "fp_subtype": row.get("fp_subtype"),
                        "human_intervention_time_sec": row.get(
                            "human_intervention_time_sec"
                        ),
                        "intervention_time_sec": row.get("intervention_time_sec"),
                        "abs_error_sec": row.get("abs_error_sec"),
                    }
                    for row in best_json["per_video"]
                    if row.get("timed_label") == "FP"
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    overlays_root = best_dir / f"{video_type}_videos"
    overlay_manifest: list[dict[str, Any]] = []
    if skip_overlays:
        print(f"Skipping overlays (--skip-overlays)")
    else:
        overlays_root.mkdir(parents=True, exist_ok=True)
        print(f"Writing {video_type} overlays -> {overlays_root}")
        for i, row in enumerate(best["per_video"], start=1):
            label = row["timed_label"]
            subtype = row.get("fp_subtype")
            video_path = Path(row["path"])
            stem = f"{row['source_run']}_{video_path.stem}"
            label_dir = (
                overlays_root / "FP" / subtype
                if label == "FP" and subtype
                else overlays_root / label
            )
            suffix = f"{label}_{subtype}" if label == "FP" and subtype else label
            out_path = label_dir / (
                f"{stem}_ctx{best['context_frames']}"
                f"_thr{best['threshold']:g}_n{best['consecutive_n']}"
                f"_tol{tolerance_sec:g}_{suffix}.mp4"
            )
            print(
                f"  [{video_type} {i}/{len(best['per_video'])}] "
                f"{suffix} {row['source_run']}"
            )
            write_joint_overlay_on_video(
                video_path=video_path,
                samples=row["samples"],
                output_path=out_path,
                config=config,
                consecutive_n=int(best["consecutive_n"]),
                label=suffix,
                human_time_sec=row.get("human_intervention_time_sec"),
                tolerance_sec=tolerance_sec,
                model_time_sec=row.get("intervention_time_sec"),
            )
            overlay_manifest.append(
                {
                    "timed_label": label,
                    "fp_subtype": subtype,
                    "video": row["video"],
                    "video_type": video_type,
                    "source_run": row["source_run"],
                    "outcome": row["outcome"],
                    "human_intervention_time_sec": row.get(
                        "human_intervention_time_sec"
                    ),
                    "intervention_time_sec": row["intervention_time_sec"],
                    "abs_error_sec": row.get("abs_error_sec"),
                    "overlay_path": str(out_path.resolve()),
                    "source_video_path": str(video_path.resolve()),
                }
            )
        (overlays_root / "overlay_manifest.json").write_text(
            json.dumps(
                {
                    "parameters": best_json["parameters"],
                    "fp_breakdown": fp_breakdown,
                    "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
                    "num_videos": len(overlay_manifest),
                    "videos": overlay_manifest,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    top = grid_sorted[:15]
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [
        f"c{r['context_frames']}/t{r['threshold']:g}/n{r['consecutive_n']}"
        for r in top
    ]
    accs = [r["metrics"]["accuracy"] for r in top]
    ax.barh(range(len(top)), accs[::-1])
    ax.set_yticks(range(len(top)), labels=labels[::-1], fontsize=8)
    ax.set_xlabel("accuracy")
    ax.set_title(
        f"Top joint timed configs ({video_type}, ±{tolerance_sec:g}s)"
    )
    fig.tight_layout()
    fig.savefig(type_dir / "top_configs.png", dpi=150)
    plt.close(fig)

    summary = {
        "video_type": video_type,
        "num_eval_videos": n_eval_videos,
        "best": best_json["parameters"],
        "confusion_matrix": best["overall"],
        "metrics": best["metrics"],
        "best_sweep_dir": str(best_dir.resolve()),
    }
    print(
        f"BEST ({video_type}, ±{tolerance_sec:g}s): "
        f"ctx={best['context_frames']} thr={best['threshold']:g} "
        f"n={best['consecutive_n']} acc={best['metrics']['accuracy']:.3f} "
        f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep context × threshold × consecutive_n for joint motion."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Curated-style manifest. Ignored if --source-dir is set.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help=(
            "If set, build the dataset from all runs under this dir that have "
            "timestamp_annotations.json with >=1 attempt (empty or not)."
        ),
    )
    parser.add_argument("--samples-per-sec", type=float, default=3.0)
    parser.add_argument(
        "--context-frames",
        type=int,
        nargs="+",
        default=[3, 5, 7, 9, 12, 15, 18, 21],
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Default depends on --reference (lookahead uses a higher range).",
    )
    parser.add_argument(
        "--consecutive-ns",
        type=int,
        nargs="+",
        default=list(range(1, 13)),
    )
    parser.add_argument("--tolerance-sec", type=float, default=5.0)
    parser.add_argument(
        "--reference",
        choices=("lookahead", "current"),
        default="lookahead",
        help=(
            "lookahead: window poses vs state at t+lookahead_sec; "
            "current: legacy within-window diff vs last sample"
        ),
    )
    parser.add_argument(
        "--lookahead-sec",
        type=float,
        default=1.0,
        help="Reference offset for --reference lookahead (action-chunk horizon).",
    )
    parser.add_argument(
        "--video-types",
        nargs="+",
        choices=("augmented", "plain"),
        default=["augmented", "plain"],
        help="Which video/annotation streams to sweep",
    )
    parser.add_argument(
        "--skip-overlays",
        action="store_true",
        help="Skip writing overlay videos (params + confusion matrix only)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root dir containing augmented/ and plain/ subdirs",
    )
    args = parser.parse_args()

    if args.thresholds is None:
        if args.reference == "lookahead":
            args.thresholds = [round(x, 3) for x in np.arange(0.015, 0.121, 0.005)]
        else:
            args.thresholds = [round(x, 3) for x in np.arange(0.006, 0.051, 0.002)]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("experiments")
        / f"joint_motion_param_sweep_all_labelled_tol{args.tolerance_sec:g}_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    for leftover in ("best_sweep", "sweep_grid.json", "top_configs.png"):
        p = output_dir / leftover
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()

    if args.source_dir is not None:
        entries = build_all_labelled_entries(args.source_dir.resolve())
        manifest_path = output_dir / "all_labelled_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "source_dir": str(args.source_dir.resolve()),
                    "selection_rule": (
                        "All runs with timestamp_annotations.json and >=1 "
                        "annotation attempt (empty timestamps allowed)."
                    ),
                    "num_entries": len(entries),
                    "num_failure": sum(
                        1 for e in entries if e["outcome"] == "failure"
                    ),
                    "num_success": sum(
                        1 for e in entries if e["outcome"] == "success"
                    ),
                    "entries": entries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Built labelled manifest ({len(entries)} runs) -> {manifest_path}")
    else:
        man = (
            args.manifest
            or Path(
                "/home/clear/openpi/data/libero/libero_10_debounce_augmented_curated_2"
                "/manifest.json"
            )
        )
        entries = load_curated_entries(man.resolve())
        manifest_path = man.resolve()

    print(
        f"3-way TIMED sweep on {len(entries)} videos -> {output_dir}\n"
        f"video_types={args.video_types}  tolerance=±{args.tolerance_sec:g}s\n"
        f"reference={args.reference} lookahead_sec={args.lookahead_sec:g}\n"
        f"context={args.context_frames}\n"
        f"thresholds={args.thresholds}\n"
        f"consecutive_ns={args.consecutive_ns}"
    )

    scored_by_context: dict[int, list[dict[str, Any]]] = {}
    for context_frames in args.context_frames:
        print(f"\n=== scoring logs context_frames={context_frames} ===")
        scored_by_context[context_frames] = score_logs_for_context(
            entries,
            context_frames=context_frames,
            samples_per_sec=args.samples_per_sec,
            reference=args.reference,
            lookahead_sec=args.lookahead_sec,
        )

    summaries: dict[str, Any] = {}
    for video_type in args.video_types:
        summaries[video_type] = run_sweep_for_video_type(
            video_type=video_type,
            type_dir=output_dir / video_type,
            entries=entries,
            scored_by_context=scored_by_context,
            context_frames_list=args.context_frames,
            thresholds=args.thresholds,
            consecutive_ns=args.consecutive_ns,
            samples_per_sec=args.samples_per_sec,
            tolerance_sec=args.tolerance_sec,
            manifest_path=manifest_path,
            skip_overlays=args.skip_overlays,
            reference=args.reference,
            lookahead_sec=args.lookahead_sec,
        )

    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "tolerance_sec": args.tolerance_sec,
                "reference": args.reference,
                "lookahead_sec": args.lookahead_sec,
                "manifest": str(manifest_path),
                "num_entries": len(entries),
                "by_video_type": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote root summary -> {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
