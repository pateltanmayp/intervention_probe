"""Load and resolve VLM model settings from models.json."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "gpt-4o"
DEFAULT_MODELS_PATH = Path(__file__).resolve().parent / "models.json"


@dataclass(frozen=True)
class ModelSpec:
    """Resolved settings for one VLM provider/model."""

    key: str
    display_name: str
    provider: str
    api_model: str
    base_url: str | None
    api_key_env: str

    @property
    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ValueError(
                f"API key required for model '{self.key}'. "
                f"Set the {self.api_key_env} environment variable."
            )
        return key


def _models_path(path: str | Path | None = None) -> Path:
    return Path(path) if path is not None else DEFAULT_MODELS_PATH


def load_models_registry(path: str | Path | None = None) -> dict[str, dict]:
    registry_path = _models_path(path)
    if not registry_path.exists():
        raise FileNotFoundError(f"Models registry not found: {registry_path}")

    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    models = raw.get("models", raw)
    if not isinstance(models, dict) or not models:
        raise ValueError(f"Models registry must contain a non-empty 'models' object: {registry_path}")
    return models


def list_model_keys(path: str | Path | None = None) -> list[str]:
    return sorted(load_models_registry(path))


def resolve_model(model: str, path: str | Path | None = None) -> ModelSpec:
    """Resolve a config model name to provider settings."""
    models = load_models_registry(path)
    if model not in models:
        available = ", ".join(sorted(models))
        raise ValueError(f"Unknown model '{model}'. Available models: {available}")

    entry = models[model]
    if not isinstance(entry, dict):
        raise ValueError(f"Invalid model entry for '{model}'")

    api_model = str(entry.get("api_model", model))
    api_model_env = entry.get("api_model_env")
    if api_model_env:
        api_model = os.environ.get(str(api_model_env), api_model).strip() or api_model

    base_url = entry.get("base_url")
    base_url_env = entry.get("base_url_env")
    if base_url_env:
        override = os.environ.get(str(base_url_env), "").strip()
        if override:
            base_url = override
    if base_url is not None:
        base_url = str(base_url).strip() or None

    api_key_env = str(entry.get("api_key_env", "OPENAI_API_KEY"))

    return ModelSpec(
        key=model,
        display_name=str(entry.get("display_name", model)),
        provider=str(entry.get("provider", "openai_compatible")),
        api_model=api_model,
        base_url=base_url,
        api_key_env=api_key_env,
    )


def format_models_help(path: str | Path | None = None) -> str:
    lines = ["Supported models:"]
    for key in list_model_keys(path):
        spec = resolve_model(key, path)
        base = spec.base_url or "https://api.openai.com/v1"
        lines.append(
            f"  {key}: {spec.display_name} ({spec.api_model}) "
            f"[{spec.provider}, env: {spec.api_key_env}, base: {base}]"
        )
    return "\n".join(lines)
