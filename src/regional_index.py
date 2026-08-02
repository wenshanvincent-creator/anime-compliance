from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

REGION_NAMES = ("hair", "face", "eyes", "upper", "lower")


def load_regional_centroids(artifacts_dir) -> tuple[np.ndarray, list[str], list[str]] | None:
    from pathlib import Path

    base = Path(artifacts_dir) / "regional"
    centroids_path = base / "centroids.npy"
    meta_path = base / "meta.json"
    if not centroids_path.exists() or not meta_path.exists():
        return None

    import json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    centroids = np.load(centroids_path)
    return centroids, meta["character_labels"], meta.get("region_names", list(REGION_NAMES))


def score_regional_profiles(
    encoder,
    region_crops: dict[str, Image.Image],
    centroids: np.ndarray,
    character_labels: list[str],
    region_names: list[str],
) -> list[dict[str, Any]]:
    """每个部位只 encode 一次，再与全部角色该部位 centroid 做矩阵乘。"""
    n_chars = len(character_labels)
    per_char: list[dict[str, float]] = [{} for _ in range(n_chars)]

    for region_idx, region in enumerate(region_names):
        crop = region_crops.get(region)
        if crop is None:
            continue
        vector = np.asarray(encoder.encode_image(crop), dtype=np.float32).reshape(-1)
        # centroids: (n_chars, n_regions, dim) → (n_chars,)
        scores = centroids[:, region_idx] @ vector
        for char_idx, score in enumerate(scores):
            per_char[char_idx][region] = float(score)

    return [
        {
            "character_name": char_name,
            "character_id": char_idx,
            "regions": per_char[char_idx],
        }
        for char_idx, char_name in enumerate(character_labels)
    ]
