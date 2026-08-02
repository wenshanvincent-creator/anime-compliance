#!/usr/bin/env python3
"""Extract embeddings for gallery split and build FAISS index + centroids."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import artifacts_dir, load_config, splits_dir
from src.dataset import load_image
from src.embedding import encode_gallery_vector
from src.encoder import ImageEncoder


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build embedding index from gallery split.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--multimodal-alpha",
        type=float,
        default=None,
        help="Gallery: 1.0=image only; 0.85=85%% image + 15%% tag",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    gallery_cfg = config.get("gallery", {})
    multimodal_alpha = (
        args.multimodal_alpha
        if args.multimodal_alpha is not None
        else float(gallery_cfg.get("multimodal_alpha", 1.0))
    )
    manifest_path = splits_dir() / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("manifest.csv not found. Run scripts/01_build_manifest.py first.")

    rows = read_manifest(manifest_path)
    ood_class = config.get("ood_training", {}).get("class_name", "_ood")
    gallery_rows = [
        r for r in rows if r["split"] == "gallery" and r["character_name"] != ood_class
    ]
    if not gallery_rows:
        raise RuntimeError("No in-library gallery rows in manifest.")

    character_labels = sorted(
        {r["character_name"] for r in rows if r["character_name"] != ood_class}
    )
    label_to_id = {name: idx for idx, name in enumerate(character_labels)}

    encoder = ImageEncoder(config)
    vectors: list[np.ndarray] = []
    meta_rows: list[dict[str, str | int | float]] = []

    mode = "image_only" if multimodal_alpha >= 0.999 else f"multimodal_alpha={multimodal_alpha}"
    print(f"Encoding {len(gallery_rows)} gallery rows | backend={encoder.backend} | {mode}")
    for row in tqdm(gallery_rows):
        image_path = Path(row["image_path"])
        if not image_path.exists():
            print(f"Skip missing image: {image_path}")
            continue
        vector = encode_gallery_vector(
            encoder,
            load_image(image_path),
            row["character_name"],
            row.get("tags", ""),
            multimodal_alpha=multimodal_alpha,
        )
        vectors.append(vector)
        meta_rows.append(
            {
                "post_id": row["post_id"],
                "character_name": row["character_name"],
                "character_id": label_to_id[row["character_name"]],
                "image_path": row["image_path"],
            }
        )

    if not vectors:
        raise RuntimeError("No embeddings generated. Check that image files exist.")

    gallery_vectors = np.vstack(vectors).astype(np.float32)
    out_dir = artifacts_dir(config)
    np.save(out_dir / "gallery_vectors.npy", gallery_vectors)

    centroids = np.zeros((len(character_labels), gallery_vectors.shape[1]), dtype=np.float32)
    counts = np.zeros(len(character_labels), dtype=np.int32)
    grouped: dict[int, list[np.ndarray]] = defaultdict(list)
    for vector, meta in zip(gallery_vectors, meta_rows):
        grouped[int(meta["character_id"])].append(vector)

    for cid in range(len(character_labels)):
        if not grouped[cid]:
            continue
        centroid = np.mean(grouped[cid], axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid /= norm
        centroids[cid] = centroid
        counts[cid] = len(grouped[cid])

    np.save(out_dir / "centroids.npy", centroids)
    (out_dir / "character_labels.json").write_text(
        json.dumps(character_labels, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    default_high = float(config["risk"]["default_high"])
    default_medium = float(config["risk"]["default_medium"])
    thresholds = {
        name: {"high": default_high, "medium": default_medium} for name in character_labels
    }
    (out_dir / "thresholds.json").write_text(
        json.dumps(thresholds, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    use_faiss = bool(config.get("index", {}).get("use_faiss", True))
    if use_faiss:
        import faiss

        index = faiss.IndexFlatIP(gallery_vectors.shape[1])
        index.add(gallery_vectors)
        faiss.write_index(index, str(out_dir / "index.faiss"))

    (out_dir / "gallery_meta.json").write_text(
        json.dumps(meta_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    meta = {
        "embedding_dim": int(gallery_vectors.shape[1]),
        "gallery_size": int(gallery_vectors.shape[0]),
        "character_count": len(character_labels),
        "encoder_backend": encoder.backend,
        "multimodal_alpha": multimodal_alpha,
        "use_faiss": use_faiss,
        "centroid_counts": {character_labels[i]: int(counts[i]) for i in range(len(character_labels))},
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved artifacts to: {out_dir}")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
