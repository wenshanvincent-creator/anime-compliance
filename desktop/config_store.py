from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


APP_DIR_NAME = "AnimeCompliance"
CONFIG_NAME = "monitor.json"
DEFAULTS: dict[str, Any] = {
    "window_title_substr": "",
    "window_hwnd": 0,
    "interval_sec": 60,
    "min_interval_sec": 30,
    "alert_levels": ["medium", "high"],
    "upload_mode": "original",
    "cooldown_sec": 600,
    "api_base": "http://127.0.0.1:8000",
    "max_image_side": 1280,
    "overlay_seconds": 12,
}


def app_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    path = Path(base) / APP_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def alerts_dir() -> Path:
    path = app_data_dir() / "alerts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_path() -> Path:
    return app_data_dir() / CONFIG_NAME


def load_config() -> dict[str, Any]:
    path = config_path()
    data = dict(DEFAULTS)
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass
    data["interval_sec"] = max(
        int(data.get("min_interval_sec", 30)),
        int(data.get("interval_sec", 60)),
    )
    return data


def save_config(cfg: dict[str, Any]) -> None:
    merged = dict(DEFAULTS)
    merged.update(cfg)
    merged["interval_sec"] = max(
        int(merged.get("min_interval_sec", 30)),
        int(merged.get("interval_sec", 60)),
    )
    config_path().write_text(
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
