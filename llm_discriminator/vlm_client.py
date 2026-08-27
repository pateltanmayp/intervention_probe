"""OpenAI-compatible VLM client for task-confidence scoring from video frames."""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from openai import APIStatusError, OpenAI, RateLimitError

if __package__:
    from .model_registry import DEFAULT_MODEL, resolve_model
else:
    from model_registry import DEFAULT_MODEL, resolve_model

SEMANTIC_CONTEXT_NOTE = """
You may also receive labeled prior inferences from earlier timesteps (observation, reasoning, and confidence at t=...s). Use them as temporal context when judging the current frames, but base your new confidence primarily on the current images."""

SYSTEM_PROMPT = """You are a professional robotics discriminator. Given the task of the robot and frames of the robot performing the task, you must output a confidence score (1 = confident, 0 = unconfident) representing whether you are confident or unconfident that the robot will successfully complete the task. Note that the images provided are frames of the robot trajectory in a fixed time interval.

For example, if the robot seems to be stuck, disoriented by weird collisions, and not following a trajectory that will lead to task completion, you should output 0.

However, if the robot is actively moving, completing subtasks, and following the right trajectory that leads to task completion, you should output 1. Reminder that the robot does not need to complete the task for a score of 1: it just needs to be on the right track.

The red outline around the robot shows near future poses of the robot.

Input: images of frames of the robot trajectory and a text label of the task.

Respond with JSON only, no markdown:
{
  "confidence": 0,
  "observation": "your observation from the image frames",
  "reasoning": "explain why you gave the score given the observations"
}

Use confidence 0 or 1 only."""

SYSTEM_PROMPT_CONTINUOUS = """You are a professional robotics discriminator. Given the task of the robot and frames of the robot performing the task, output a continuous confidence score from 0.0 to 1.0 representing how confident you are that the robot will successfully complete the task.

0.0 = completely unconfident (stuck, disoriented, or clearly not on a trajectory toward task completion)
1.0 = completely confident (actively progressing toward task completion; task need not be finished)

The red outline around the robot shows near future poses of the robot.

Input: images of frames of the robot trajectory and a text label of the task.

Respond with JSON only, no markdown:
{
  "confidence": 0.75,
  "observation": "your observation from the image frames",
  "reasoning": "explain why you gave the score given the observations"
}

Use a decimal confidence between 0.0 and 1.0 only."""

SYSTEM_PROMPT_STEPFUN_CONTINUOUS = """You are a robotics task discriminator. Given a task description and sampled robot video frames, estimate how likely the robot is to complete the task successfully.

Return ONLY a valid JSON object with ALL THREE required keys: confidence, observation, reasoning. No markdown, no prose outside JSON, no chain-of-thought.

The red outline around the robot shows near future poses of the robot.

confidence must be a decimal number from 0.0 to 1.0:
- 0.0 = stuck, disoriented, or not on a trajectory toward task completion
- 1.0 = actively progressing toward task completion (task need not be finished)

DO NOT REASON FOR TOO LONG, LIMIT REASONING TO A FEW SENTENCES ONLY.

Example:
{"confidence": 0.82, "observation": "Robot arm moving toward the bowl.", "reasoning": "Robot is approaching the target object."}"""

SYSTEM_PROMPT_STEPFUN = """You are a robotics task discriminator. Given a task description and sampled robot video frames, decide whether the robot is on track to complete the task.

Return ONLY a valid JSON object with ALL THREE required keys: confidence, observation, reasoning. No markdown, no prose outside JSON, no chain-of-thought.

The red outline around the robot shows near future poses of the robot.

confidence must be 0 or 1:
- 0 = stuck, disoriented, or not on a trajectory toward task completion
- 1 = actively progressing toward task completion (task need not be finished)

DO NOT REASON FOR TOO LONG, LIMIT REASONING TO A FEW SENTENCES ONLY.

Example:
{"confidence": 1, "observation": "Robot arm moving toward the bowl.", "reasoning": "Robot is approaching the target object."}"""

SYSTEM_PROMPT_CHINESE = """
你是一名专业的机器人任务判别专家（robotics discriminator）。给定机器人的任务描述以及机器人执行该任务过程中的若干帧图像，你需要输出一个置信度分数（1 = 有信心，0 = 没有信心），表示你是否有信心机器人最终能够成功完成该任务。

请注意，提供的图像是在固定时间间隔内采样得到的机器人轨迹帧。

例如，如果机器人看起来被卡住了、因异常碰撞而迷失方向，或者其运动轨迹明显无法导向任务完成，则应输出 0。

然而，如果机器人正在积极移动、逐步完成子任务，并沿着合理且能够导向任务完成的轨迹前进，则应输出 1。提醒：机器人不需要已经完成任务才能得到分数 1；只要它看起来正在朝着成功完成任务的正确方向推进即可。

输入：机器人轨迹帧图像，以及任务的文本标签。

仅以 JSON 格式作答，不要输出 Markdown：
{
  "confidence": 0,
  "observation": "你从图像帧中观察到的现象",
  "reasoning": "根据观察结果解释为什么给出该分数"
}

confidence 只能取 0 或 1。
"""


@dataclass
class PriorInference:
    time_sec: float
    confidence: int
    observation: str
    reasoning: str
    confidence_score: float | None = None


@dataclass
class VLMResult:
    confidence: int
    observation: str
    reasoning: str
    raw_response: str = ""
    confidence_score: float | None = None
    latency_sec: float = 0.0

    def to_dict(self) -> dict:
        return {
            "confidence": self.confidence,
            "confidence_score": self.confidence_score,
            "observation": self.observation,
            "reasoning": self.reasoning,
            "latency_sec": self.latency_sec,
        }


def _system_prompt_for(
    provider: str,
    *,
    scoring_mode: str = "binary",
    semantic_context: bool = False,
) -> str:
    if scoring_mode == "continuous":
        if provider in ("stepfun", "zhipu"):
            base = SYSTEM_PROMPT_STEPFUN_CONTINUOUS
        else:
            base = SYSTEM_PROMPT_CONTINUOUS
    elif provider == "tencent":
        base = SYSTEM_PROMPT_CHINESE
    elif provider in ("stepfun", "zhipu"):
        base = SYSTEM_PROMPT_STEPFUN
    else:
        base = SYSTEM_PROMPT
    if semantic_context:
        return base + SEMANTIC_CONTEXT_NOTE
    return base


def _format_prior_inference(entry: PriorInference, *, scoring_mode: str) -> str:
    if scoring_mode == "continuous" and entry.confidence_score is not None:
        conf_text = f"{entry.confidence_score:.2f} (bin={entry.confidence})"
    else:
        conf_text = str(entry.confidence)
    observation = entry.observation.strip() or "(empty)"
    reasoning = entry.reasoning.strip() or "(empty)"
    return (
        f"Prior inference at t={entry.time_sec:.1f}s:\n"
        f"  confidence: {conf_text}\n"
        f"  observation: {observation}\n"
        f"  reasoning: {reasoning}"
    )


def _user_prompt_for(
    provider: str,
    task_description: str,
    num_frames: int,
    *,
    scoring_mode: str = "binary",
) -> str:
    if scoring_mode == "continuous":
        if provider == "tencent":
            return (
                f"任务：{task_description}\n\n"
                f"请评估这 {num_frames} 帧图像。请返回包含 confidence（0.0 到 1.0 的小数）、"
                f"observation 和 reasoning 的 JSON。"
            )
        if provider in ("stepfun", "zhipu"):
            return (
                f"Task: {task_description}\n\n"
                f"Evaluate these {num_frames} frames. Return JSON with required keys "
                f"confidence (decimal 0.0-1.0), observation, and reasoning."
            )
        return (
            f"Task: {task_description}\n\n"
            f"Evaluate these {num_frames} frames. Respond with JSON containing "
            f"confidence (decimal 0.0-1.0), observation, and reasoning."
        )
    if provider == "tencent":
        return (
            f"任务：{task_description}\n\n"
            f"请评估这 {num_frames} 帧图像。请返回包含 confidence（0 或 1）、"
            f"observation 和 reasoning 的 JSON。"
        )
    if provider in ("stepfun", "zhipu"):
        return (
            f"Task: {task_description}\n\n"
            f"Evaluate these {num_frames} frames. Return JSON with required keys "
            f"confidence (0 or 1), observation, and reasoning."
        )
    return (
        f"Task: {task_description}\n\n"
        f"Evaluate these {num_frames} frames. Respond with JSON containing "
        f"confidence (0 or 1), observation, and reasoning."
    )


def _encode_image(path: Path) -> str:
    data = path.read_bytes()
    suffix = path.suffix.lower()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix, "image/jpeg")
    b64 = base64.standard_b64encode(data).decode("utf-8")
    return f"data:{media_type};base64,{b64}"


def _extract_json_object(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            payload = json.loads(match.group(0))
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
    return None


def _parse_field(text: str, field: str) -> str:
    pattern = rf'"{field}"\s*:\s*"((?:\\.|[^"\\])*)"'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return json.loads(f'"{match.group(1)}"')

    pattern = rf"{field}\s*:\s*(.+?)(?:\n(?:Reasoning|Observation|confidence)\s*:|$)"
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip().strip('"')
    return ""


def _message_fields(message: object) -> dict[str, str]:
    if message is None:
        return {}

    if isinstance(message, dict):
        return {
            key: str(message.get(key) or "")
            for key in ("content", "reasoning", "reasoning_content")
        }

    return {
        key: str(getattr(message, key, None) or "")
        for key in ("content", "reasoning", "reasoning_content")
    }


def _extract_answer_text(message: object, provider: str) -> str:
    """Return the structured answer text to parse (JSON), not chain-of-thought."""
    fields = _message_fields(message)
    content = fields.get("content", "").strip()
    if content:
        return content

    # Some providers may put JSON in reasoning; only accept it if it parses.
    for key in ("reasoning", "reasoning_content"):
        candidate = fields.get(key, "").strip()
        if candidate and _extract_json_object(candidate) is not None:
            return candidate

    if provider in ("stepfun", "zhipu"):
        return ""

    for key in ("reasoning", "reasoning_content"):
        candidate = fields.get(key, "").strip()
        if candidate:
            return candidate
    return ""


def _format_raw_response(message: object) -> str:
    fields = _message_fields(message)
    parts: list[str] = []
    for key in ("content", "reasoning", "reasoning_content"):
        value = fields.get(key, "").strip()
        if value:
            parts.append(f"[{key}]\n{value}")
    return "\n\n".join(parts)


def _completion_kwargs_for(provider: str) -> dict:
    if provider == "stepfun":
        return {
            "response_format": {"type": "json_object"},
            "reasoning_effort": "low",
        }
    if provider == "zhipu":
        return {
            "response_format": {"type": "json_object"},
            "extra_body": {"thinking": {"type": "disabled"}},
        }
    return {}


MAX_TOKENS_STEPFUN = 8192
MAX_TOKENS_ZHIPU = 4096
MAX_TOKENS_FIREWORKS = 1024
MAX_TOKENS_DEFAULT = 512


def _max_tokens_for(provider: str) -> int:
    if provider == "stepfun":
        return MAX_TOKENS_STEPFUN
    if provider == "zhipu":
        return MAX_TOKENS_ZHIPU
    if provider == "fireworks":
        return MAX_TOKENS_FIREWORKS
    return MAX_TOKENS_DEFAULT


def _image_content_item(path: Path, *, provider: str) -> dict:
    item: dict = {
        "type": "image_url",
        "image_url": {"url": _encode_image(path)},
    }
    # OpenAI-only; omit for Fireworks and other compatible providers.
    if provider in ("openai", "tencent"):
        item["image_url"]["detail"] = "low"
    return item


def _create_completion_with_retry(client: OpenAI, *, provider: str, **kwargs):
    """Retry rate-limited API calls with exponential backoff."""
    max_retries = 10
    backoff_sec = 3.0

    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError:
            if attempt >= max_retries - 1:
                raise
        except APIStatusError as exc:
            if exc.status_code != 429 or attempt >= max_retries - 1:
                raise

        wait_sec = min(backoff_sec * (2**attempt), 120.0)
        print(
            f"Rate limited by {provider} API, waiting {wait_sec:.0f}s "
            f"before retry ({attempt + 1}/{max_retries})..."
        )
        time.sleep(wait_sec)

    raise RuntimeError("unreachable")


def _coerce_confidence(value: object) -> int:
    try:
        confidence = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    if confidence not in (0, 1):
        confidence = 1 if confidence > 0 else 0
    return confidence


def _coerce_confidence_score(value: object) -> float | None:
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if score > 1.0 and score <= 100.0:
        score /= 100.0
    return float(max(0.0, min(1.0, score)))


def _confidence_score_from_payload(payload: dict) -> float | None:
    if "confidence" in payload:
        return _coerce_confidence_score(payload["confidence"])
    return None


def _extract_confidence_score_from_text(text: str) -> float | None:
    json_matches = re.findall(r'"confidence"\s*:\s*([\d.]+)', text)
    if json_matches:
        return _coerce_confidence_score(json_matches[-1])
    prose_match = re.search(
        r"\bconfidence\s*(?:should be|is|=|:)\s*([\d.]+)",
        text,
        re.IGNORECASE,
    )
    if prose_match:
        return _coerce_confidence_score(prose_match.group(1))
    return None


def _confidence_from_payload(payload: dict) -> int | None:
    if "confidence" in payload:
        return _coerce_confidence(payload["confidence"])

    # StepFun occasionally returns {"0": 0, "1": 1} instead of {"confidence": ...}
    if "0" in payload and "1" in payload:
        try:
            if int(payload["1"]) == 1:
                return 1
            if int(payload["0"]) == 0:
                return 0
        except (TypeError, ValueError):
            pass
    return None


def _extract_confidence_from_text(text: str) -> int | None:
    """Find the final confidence score embedded in model text."""
    json_matches = re.findall(r'"confidence"\s*:\s*([01])', text)
    if json_matches:
        return int(json_matches[-1])

    prose_match = re.search(
        r"\bconfidence\s*(?:should be|is|=|:)\s*([01])\b",
        text,
        re.IGNORECASE,
    )
    if prose_match:
        return int(prose_match.group(1))
    return None


def _parse_prose_fields(text: str) -> tuple[str, str]:
    observation = ""
    reasoning = ""
    obs_match = re.search(
        r"Observation:\s*(.+?)(?:\nReasoning:|\Z)", text, re.IGNORECASE | re.DOTALL
    )
    if obs_match:
        observation = obs_match.group(1).strip()
    reason_match = re.search(r"Reasoning:\s*(.+?)\Z", text, re.IGNORECASE | re.DOTALL)
    if reason_match:
        reasoning = reason_match.group(1).strip()
    return observation, reasoning


def _parse_frames_array(frames: object) -> tuple[int, str, str] | None:
    """Parse Hunyuan-style responses: {\"frames\": [{confidence, observation, reasoning}, ...]}."""
    if not isinstance(frames, list):
        return None

    entries = [entry for entry in frames if isinstance(entry, dict)]
    if not entries:
        return None

    center = entries[len(entries) // 2]
    observation = str(center.get("observation", "") or "").strip()
    reasoning = str(center.get("reasoning", "") or "").strip()
    confidence = _coerce_confidence(center.get("confidence", 0))
    return confidence, observation, reasoning


def parse_vlm_response(
    text: str,
    *,
    fallback_text: str = "",
    scoring_mode: str = "binary",
    confidence_threshold: float = 0.5,
) -> VLMResult:
    """Parse confidence, observation, and reasoning from model output."""
    text = text.strip()
    payload = _extract_json_object(text)

    confidence: int | None = None
    confidence_score: float | None = None
    observation = ""
    reasoning = ""

    if payload is not None:
        frames_result = _parse_frames_array(payload.get("frames"))
        if frames_result is not None:
            confidence, observation, reasoning = frames_result
            confidence_score = float(confidence)
        else:
            if scoring_mode == "continuous":
                confidence_score = _confidence_score_from_payload(payload)
            else:
                confidence = _confidence_from_payload(payload)
            observation = str(payload.get("observation", "") or "").strip()
            reasoning = str(payload.get("reasoning", "") or "").strip()
    else:
        if scoring_mode == "continuous":
            confidence_score = _extract_confidence_score_from_text(fallback_text or text)
        else:
            match = re.search(r'"confidence"\s*:\s*([01])', text)
            if match:
                confidence = int(match.group(1))
        observation = _parse_field(text, "observation") or _parse_field(text, "Observation")
        reasoning = _parse_field(text, "reasoning") or _parse_field(text, "Reasoning")

    if scoring_mode == "continuous":
        if confidence_score is None:
            confidence_score = _extract_confidence_score_from_text(fallback_text or text)
        if confidence_score is None:
            confidence_score = 0.0
        confidence = 1 if confidence_score >= confidence_threshold else 0
    else:
        if confidence is None:
            confidence = _extract_confidence_from_text(fallback_text or text)
        if confidence is None:
            confidence = 0
        confidence_score = float(confidence)

    combined_text = "\n\n".join(part for part in (text, fallback_text) if part.strip())

    if not observation:
        observation = _parse_field(text, "observation") or _parse_field(text, "Observation")
    if not reasoning:
        reasoning = _parse_field(text, "reasoning") or _parse_field(text, "Reasoning")

    if not observation or not reasoning:
        prose_obs, prose_reason = _parse_prose_fields(combined_text)
        if not observation:
            observation = prose_obs
        if not reasoning:
            reasoning = prose_reason

    if not observation:
        obs_match = re.search(
            r"Observation:\s*(.+?)(?:\nReasoning:|\Z)", text, re.IGNORECASE | re.DOTALL
        )
        if obs_match:
            observation = obs_match.group(1).strip()

    if not reasoning:
        reason_match = re.search(r"Reasoning:\s*(.+?)\Z", text, re.IGNORECASE | re.DOTALL)
        if reason_match:
            reasoning = reason_match.group(1).strip()

    return VLMResult(
        confidence=confidence,
        observation=observation,
        reasoning=reasoning,
        raw_response=text,
        confidence_score=confidence_score,
    )


class VLMClient:
    """Manages OpenAI-compatible chat completions with image inputs."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        api_model: str | None = None,
        models_path: str | Path | None = None,
    ) -> None:
        spec = resolve_model(model, models_path)
        key = api_key or spec.api_key
        resolved_base_url = base_url if base_url is not None else spec.base_url

        self.model_key = model
        self.model = api_model or spec.api_model
        self.provider = spec.provider
        self.api_key_env = spec.api_key_env

        client_kwargs: dict = {"api_key": key}
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url
        self.client = OpenAI(**client_kwargs)

    def score_frames(
        self,
        frame_paths: list[Path],
        task_description: str,
        *,
        timestamps: list[float] | None = None,
        scoring_mode: str = "binary",
        confidence_threshold: float = 0.5,
        semantic_history: Sequence[PriorInference] | None = None,
    ) -> VLMResult:
        """Send frames + task to the VLM and return parsed evaluation."""
        if scoring_mode not in ("binary", "continuous"):
            raise ValueError("scoring_mode must be 'binary' or 'continuous'")
        if not frame_paths:
            raise ValueError("At least one frame path is required.")
        if timestamps is not None and len(timestamps) != len(frame_paths):
            raise ValueError("timestamps must match frame_paths length.")

        semantic_history = list(semantic_history or ())
        content: list[dict] = [
            {
                "type": "text",
                "text": _user_prompt_for(
                    self.provider,
                    task_description,
                    len(frame_paths),
                    scoring_mode=scoring_mode,
                ),
            }
        ]
        if semantic_history:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Prior model inferences from earlier timesteps "
                        "(newest to oldest):"
                    ),
                }
            )
            for entry in semantic_history:
                content.append(
                    {
                        "type": "text",
                        "text": _format_prior_inference(entry, scoring_mode=scoring_mode),
                    }
                )

        for i, path in enumerate(frame_paths):
            label = f"Frame {i + 1}"
            if timestamps is not None:
                label += f" (t={timestamps[i]:.1f}s)"
            content.append({"type": "text", "text": label})
            content.append(_image_content_item(path, provider=self.provider))

        started = time.perf_counter()
        response = _create_completion_with_retry(
            self.client,
            provider=self.provider,
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": _system_prompt_for(
                        self.provider,
                        scoring_mode=scoring_mode,
                        semantic_context=bool(semantic_history),
                    ),
                },
                {"role": "user", "content": content},
            ],
            max_tokens=_max_tokens_for(self.provider),
            temperature=0.0,
            **_completion_kwargs_for(self.provider),
        )
        latency_sec = time.perf_counter() - started

        message = response.choices[0].message
        fields = _message_fields(message)
        reply = _extract_answer_text(message, self.provider)
        fallback_text = "\n\n".join(
            fields.get(key, "") for key in ("reasoning", "reasoning_content") if fields.get(key, "")
        )
        parsed = parse_vlm_response(
            reply,
            fallback_text=fallback_text,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
        )
        raw_response = _format_raw_response(message) or reply

        finish_reason = getattr(response.choices[0], "finish_reason", None)
        if self.provider in ("stepfun", "zhipu") and finish_reason == "length":
            provider_name = "StepFun" if self.provider == "stepfun" else "GLM"
            note = (
                f"{provider_name} response truncated (finish_reason=length). "
                "JSON answer may be incomplete."
            )
            raw_response = f"{raw_response}\n\n[{note}]" if raw_response else note

        return VLMResult(
            confidence=parsed.confidence,
            observation=parsed.observation,
            reasoning=parsed.reasoning,
            raw_response=raw_response,
            confidence_score=parsed.confidence_score,
            latency_sec=latency_sec,
        )


def create_vlm_client(
    model: str = DEFAULT_MODEL,
    *,
    api_key: str | None = None,
    models_path: str | Path | None = None,
) -> VLMClient:
    """Create a VLM client for a registered model name."""
    return VLMClient(model=model, api_key=api_key, models_path=models_path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Score task confidence from image frames.")
    parser.add_argument("task", help="Task description")
    parser.add_argument("images", nargs="+", type=Path, help="Frame image paths")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    client = create_vlm_client(model=args.model)
    result = client.score_frames(args.images, args.task)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
