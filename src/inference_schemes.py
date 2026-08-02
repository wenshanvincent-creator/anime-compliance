from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT

DEFAULT_SCHEME = "A_visual_hybrid"


def load_schemes(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or PROJECT_ROOT / "configs" / "schemes.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["schemes"]


def get_scheme(name: str, schemes: dict[str, Any] | None = None) -> dict[str, Any]:
    schemes = schemes or load_schemes()
    if name not in schemes:
        available = ", ".join(sorted(schemes))
        raise ValueError(f"Unknown scheme '{name}'. Available: {available}")
    return deepcopy(schemes[name])


def apply_scheme_to_config(config: dict[str, Any], scheme: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(config)
    merged.setdefault("encoder", {})
    merged.setdefault("scoring", {})
    merged.setdefault("inference", {})

    if "preprocess" in scheme:
        merged["encoder"]["preprocess"] = scheme["preprocess"]
    if "scoring_mode" in scheme:
        merged["scoring"]["mode"] = scheme["scoring_mode"]
    if "hybrid_alpha" in scheme:
        merged["scoring"]["hybrid_alpha"] = scheme["hybrid_alpha"]
    if "knn_neighbors" in scheme:
        merged["scoring"]["knn_neighbors"] = scheme["knn_neighbors"]
    if "artifacts_dir" in scheme:
        merged["artifacts_dir"] = scheme["artifacts_dir"]
    if "encoder" in scheme and isinstance(scheme["encoder"], dict):
        merged["encoder"].update(scheme["encoder"])

    merged["inference"]["scheme"] = scheme.get("name", "custom")
    merged["inference"]["fusion"] = scheme.get("fusion", "none")
    merged["inference"]["scheme_params"] = {
        k: v
        for k, v in scheme.items()
        if k not in {"name", "description", "preprocess", "scoring_mode", "hybrid_alpha", "fusion"}
    }
    merged["tag_rerank"] = {"enabled": scheme.get("fusion", "none") != "none"}
    return merged
