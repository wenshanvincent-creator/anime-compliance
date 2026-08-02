from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or PROJECT_ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def artifacts_dir(config: dict[str, Any] | None = None) -> Path:
    cfg = config or load_config()
    path = resolve_path(cfg.get("artifacts_dir", "artifacts"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def splits_dir() -> Path:
    path = PROJECT_ROOT / "data" / "splits"
    path.mkdir(parents=True, exist_ok=True)
    return path
