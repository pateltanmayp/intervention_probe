#!/usr/bin/env python3
"""Final-frame success discriminator (VLM).

Given a single end-of-episode image and a task instruction, GPT-4.1 returns
``1`` if objects align with successful task completion (or cannot determine),
else ``0`` if an object is clearly placed incorrectly.

This is intentionally separate from the trajectory-progress VLM in
``vlm_client.py``: here we judge *completion of the final state*, not whether
the robot is on track mid-episode.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2

from model_registry import resolve_model
from vlm_client import (
    _create_completion_with_retry,
    _encode_image,
    _extract_json_object,
    create_vlm_client,
)

SUCCESS_SYSTEM_PROMPT = """You are a robotics final-frame checker that reasons step by step.

You will receive:
1) A task instruction.
2) A GROUND-TRUTH SUCCESS frame (IMAGE 1): last frame of a known successful
   episode for this same task. Treat it as the reference for correct object
   placement / task completion.
3) A QUERY final-frame image (IMAGE 2): the last frame of the episode you must
   judge.

Reason in this exact order (chain of thought):
Step 1 — Identify objects:
  List the distinct objects visible in the QUERY frame (IMAGE 2). Ignore the
  robot arm itself unless the task is about the arm.
Step 2 — Compare to ground truth:
  Compare object positions / states in the QUERY frame (IMAGE 2) against the
  GROUND-TRUTH SUCCESS frame (IMAGE 1) and the task instruction. Decide whether
  the query matches successful completion like the ground-truth frame.
Step 3 — Decide success:
  - Output success=1 if the query aligns with the ground-truth success frame
    (and the task), OR if you are unable to determine (occlusion, ambiguity).
  - Output success=0 ONLY if at least one task-relevant object is clearly
    placed differently / incorrectly relative to the ground-truth success
    frame and the task instruction.

Ignore lighting, camera angle, and unrelated distractors.

Respond with JSON only, no markdown:
{
  "objects": ["object1", "object2"],
  "alignment": "brief note comparing query vs ground-truth success frame",
  "success": 1,
  "observation": "brief description of the query final scene",
  "reasoning": "short justification for success=0 or success=1 following steps 1-3"
}

success must be 0 or 1 only."""


@dataclass
class SuccessDiscriminatorResult:
    success: int
    """1 = success / undetermined, 0 = clear incorrect placement."""
    observation: str
    reasoning: str
    raw_response: str
    latency_sec: float
    model: str
    frame_path: str
    frame_time_sec: float
    task_instruction: str
    objects: list[str] = field(default_factory=list)
    alignment: str = ""
    reference_frame_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_final_frame(
    video_path: Path,
    output_path: Path,
) -> tuple[Path, float, float]:
    """Write the last decoded frame; return (path, time_sec, fps)."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 3.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    last_frame = None
    last_idx = -1
    idx = 0
    # Prefer sequential read for robust last-frame access across codecs.
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        last_frame = frame
        last_idx = idx
        idx += 1
    cap.release()

    if last_frame is None:
        raise ValueError(f"No frames decoded from {video_path}")

    if frame_count > 0 and last_idx + 1 != frame_count:
        # Still use what we decoded.
        pass

    time_sec = float(last_idx) / fps
    if not cv2.imwrite(str(output_path), last_frame):
        raise RuntimeError(f"Failed to write frame: {output_path}")
    return output_path, time_sec, fps


def _normalize_task_instruction(task: str) -> str:
    text = (task or "").strip()
    # Drop optional "TaskN:" / "TaskN :" prefixes coming from manifests.
    text = re.sub(r"^Task\s*\d+\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def _parse_success_payload(raw_text: str) -> tuple[int, str, str, list[str], str]:
    payload = _extract_json_object(raw_text) or {}
    success_raw = payload.get("success", payload.get("confidence"))
    try:
        success = int(success_raw)
    except (TypeError, ValueError):
        # Fall back to boolean-ish strings.
        if str(success_raw).strip().lower() in {"1", "true", "yes", "success"}:
            success = 1
        else:
            success = 0
    if success not in (0, 1):
        success = 1 if success >= 1 else 0
    observation = str(payload.get("observation") or "").strip()
    reasoning = str(payload.get("reasoning") or "").strip()
    objects_raw = payload.get("objects") or []
    if isinstance(objects_raw, str):
        objects = [objects_raw.strip()] if objects_raw.strip() else []
    elif isinstance(objects_raw, list):
        objects = [str(x).strip() for x in objects_raw if str(x).strip()]
    else:
        objects = []
    alignment = str(payload.get("alignment") or "").strip()
    return success, observation, reasoning, objects, alignment


def score_final_frame_success(
    *,
    frame_path: Path,
    task_instruction: str,
    frame_time_sec: float,
    model: str = "GPT-4-1",
    detail: str = "high",
    reference_frame_path: Path | None = None,
) -> SuccessDiscriminatorResult:
    """Ask the VLM whether the final frame matches a GT success frame + task."""
    task = _normalize_task_instruction(task_instruction)
    if not task:
        raise ValueError("task_instruction is empty")
    frame_path = Path(frame_path)
    if not frame_path.exists():
        raise FileNotFoundError(frame_path)
    if reference_frame_path is None:
        raise ValueError(
            "reference_frame_path is required (ground-truth success frame)."
        )
    reference_frame_path = Path(reference_frame_path)
    if not reference_frame_path.exists():
        raise FileNotFoundError(reference_frame_path)

    client = create_vlm_client(model=model)
    spec = resolve_model(model)

    def _image_item(path: Path) -> dict[str, Any]:
        item: dict[str, Any] = {
            "type": "image_url",
            "image_url": {"url": _encode_image(path)},
        }
        if client.provider in ("openai", "tencent"):
            item["image_url"]["detail"] = detail
        return item

    user_text = (
        f"Task instruction:\n{task}\n\n"
        "IMAGE 1 = GROUND-TRUTH SUCCESS frame (known successful completion).\n"
        f"IMAGE 2 = QUERY final frame to judge (t={frame_time_sec:.2f}s).\n\n"
        "Follow the chain-of-thought steps:\n"
        "1) Identify all objects in the QUERY frame (IMAGE 2).\n"
        "2) Compare IMAGE 2 object positions to the GROUND-TRUTH SUCCESS "
        "frame (IMAGE 1) and the task instruction.\n"
        "3) success=1 if they align OR you cannot determine; "
        "success=0 only if an object is clearly placed incorrectly vs the "
        "ground-truth success frame."
    )

    started = time.perf_counter()
    response = _create_completion_with_retry(
        client.client,
        provider=client.provider,
        model=client.model,
        messages=[
            {"role": "system", "content": SUCCESS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "text", "text": "IMAGE 1 — GROUND-TRUTH SUCCESS frame:"},
                    _image_item(reference_frame_path),
                    {"type": "text", "text": "IMAGE 2 — QUERY final frame:"},
                    _image_item(frame_path),
                ],
            },
        ],
        max_tokens=1024,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    latency = time.perf_counter() - started
    message = response.choices[0].message
    raw = (getattr(message, "content", None) or "").strip()
    success, observation, reasoning, objects, alignment = _parse_success_payload(raw)

    return SuccessDiscriminatorResult(
        success=success,
        observation=observation,
        reasoning=reasoning,
        raw_response=raw,
        latency_sec=latency,
        model=spec.key,
        frame_path=str(frame_path.resolve()),
        frame_time_sec=float(frame_time_sec),
        task_instruction=task,
        objects=objects,
        alignment=alignment,
        reference_frame_path=str(reference_frame_path.resolve()),
    )


def score_video_final_frame(
    *,
    video_path: Path,
    task_instruction: str,
    frames_dir: Path,
    model: str = "GPT-4-1",
    stem: str | None = None,
    reference_frame_path: Path | None = None,
) -> SuccessDiscriminatorResult:
    """Extract final frame from video and score task success vs a GT frame."""
    video_path = Path(video_path)
    stem = stem or video_path.stem
    frame_path = Path(frames_dir) / f"{stem}_final.jpg"
    if frame_path.exists():
        # Infer time from video metadata without re-decoding when possible.
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 3.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        t_sec = max(0.0, (n - 1) / fps) if n > 0 else 0.0
        out_path = frame_path
    else:
        out_path, t_sec, _fps = extract_final_frame(video_path, frame_path)
    return score_final_frame_success(
        frame_path=out_path,
        task_instruction=task_instruction,
        frame_time_sec=t_sec,
        model=model,
        reference_frame_path=reference_frame_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score exact task success from a video's final frame."
    )
    parser.add_argument("video", type=Path, help="Episode video path")
    parser.add_argument("task", type=str, help="Task instruction")
    parser.add_argument("--model", default="GPT-4-1")
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("experiments/motion/hybrid_success_frames"),
    )
    parser.add_argument(
        "--reference-frame",
        type=Path,
        required=True,
        help="Ground-truth success final frame to compare against.",
    )
    args = parser.parse_args()

    result = score_video_final_frame(
        video_path=args.video,
        task_instruction=args.task,
        frames_dir=args.frames_dir,
        model=args.model,
        reference_frame_path=args.reference_frame,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
