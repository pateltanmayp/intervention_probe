"""Load experiment settings from config.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__:
    from .model_registry import DEFAULT_MODEL, list_model_keys, resolve_model
else:
    from model_registry import DEFAULT_MODEL, list_model_keys, resolve_model

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


@dataclass
class ExperimentConfig:
    """Settings for discriminator runs."""

    model: str = DEFAULT_MODEL
    sampling_interval: float = 1.0
    context_size: int = 5
    output_base_dir: str = "output"
    skip_vlm: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a JSON object: {config_path}")

    cfg = ExperimentConfig(
        model=str(raw.get("model", DEFAULT_MODEL)),
        sampling_interval=float(raw.get("sampling_interval", 1.0)),
        context_size=int(raw.get("context_size", 5)),
        output_base_dir=str(raw.get("output_base_dir", "output")),
        skip_vlm=bool(raw.get("skip_vlm", False)),
    )

    if cfg.sampling_interval <= 0:
        raise ValueError("sampling_interval must be > 0")
    if cfg.context_size < 1:
        raise ValueError("context_size must be >= 1")

    resolve_model(cfg.model)

    return cfg
