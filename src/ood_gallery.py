from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import PROJECT_ROOT


def default_artifact_dir() -> Path:
    return PROJECT_ROOT / "artifacts" / "ood_gallery"


def load_ood_gallery_index(
    config: dict[str, Any],
) -> tuple[Any | None, list[dict[str, Any]], dict[str, Any]]:
    cfg = config.get("ood_gallery", {})
    if not cfg.get("enabled", False):
        return None, [], {}

    artifact_dir = Path(cfg.get("artifact_dir", default_artifact_dir()))
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir

    index_path = artifact_dir / "index.faiss"
    meta_path = artifact_dir / "gallery_meta.json"
    summary_path = artifact_dir / "meta.json"
    if not index_path.exists() or not meta_path.exists():
        print(f"[ood_gallery] skip load: missing index under {artifact_dir}")
        return None, [], {}

    import faiss

    index = faiss.read_index(str(index_path))
    gallery_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    return index, gallery_meta, summary


def nearest_ood_reference(
    index,
    gallery_meta: list[dict[str, Any]],
    vector: np.ndarray,
) -> dict[str, Any] | None:
    if index is None or not gallery_meta:
        return None

    scores, indices = index.search(vector.reshape(1, -1).astype(np.float32), 1)
    idx = int(indices[0][0])
    if idx < 0 or idx >= len(gallery_meta):
        return None

    ref = gallery_meta[idx]
    return {
        "ip_name": ref.get("ip_name"),
        "post_id": ref.get("post_id"),
        "image_path": ref.get("image_path"),
        "similarity": float(scores[0][0]),
    }
