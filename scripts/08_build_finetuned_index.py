#!/usr/bin/env python3
"""Build index with fine-tuned CLIP; optional image+tag fused gallery embeddings."""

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

from src.config import load_config, splits_dir
from src.dataset import load_image
from src.embedding import encode_gallery_vector
from src.encoder import ImageEncoder


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fine-tuned CLIP index.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--multimodal-alpha",
        type=float,
        default=1.0,
        help="1.0=纯图像（与 query 一致，推荐）；0.85=85%%图+15%%tag（仅当 query 也有 tag 时用）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "finetuned",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    config.setdefault("encoder", {})
    config["encoder"]["checkpoint"] = str(PROJECT_ROOT / "artifacts" / "finetuned_clip" / "model.pt")

    checkpoint = Path(config["encoder"]["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(f"Run scripts/07_finetune_clip.py first. Missing {checkpoint}")

    manifest_path = splits_dir() / "manifest.csv"
    rows = read_manifest(manifest_path)
    ood_class = config.get("ood_training", {}).get("class_name", "_ood")
    gallery_rows = [
        r for r in rows if r["split"] == "gallery" and r["character_name"] != ood_class
    ]

    character_labels = sorted(
        {r["character_name"] for r in rows if r["character_name"] != ood_class}
    )
    label_to_id = {name: idx for idx, name in enumerate(character_labels)}

    encoder = ImageEncoder(config)
    vectors: list[np.ndarray] = []
    meta_rows: list[dict] = []

    mode = "image_only" if args.multimodal_alpha >= 0.999 else f"multimodal_alpha={args.multimodal_alpha}"
    print(f"Encoding {len(gallery_rows)} gallery rows | mode={mode}")

    for row in tqdm(gallery_rows):
        image_path = Path(row["image_path"])
        if not image_path.exists():
            continue
        image = load_image(image_path)
        vector = encode_gallery_vector(
            encoder,
            image,
            row["character_name"],
            row.get("tags", ""),
            multimodal_alpha=args.multimodal_alpha,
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

    gallery_vectors = np.vstack(vectors).astype(np.float32)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "gallery_vectors.npy", gallery_vectors)

    centroids = np.zeros((len(character_labels), gallery_vectors.shape[1]), dtype=np.float32)
    grouped: dict[int, list[np.ndarray]] = defaultdict(list)
    for vector, meta in zip(gallery_vectors, meta_rows):
        grouped[int(meta["character_id"])].append(vector)

    counts = np.zeros(len(character_labels), dtype=np.int32)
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
    (out_dir / "gallery_meta.json").write_text(
        json.dumps(meta_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    default_high = float(config["risk"]["default_high"])
    default_medium = float(config["risk"]["default_medium"])
    thresholds = {name: {"high": default_high, "medium": default_medium} for name in character_labels}
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")

    import faiss

    index = faiss.IndexFlatIP(gallery_vectors.shape[1])
    index.add(gallery_vectors)
    faiss.write_index(index, str(out_dir / "index.faiss"))

    meta = {
        "embedding_dim": int(gallery_vectors.shape[1]),
        "gallery_size": int(gallery_vectors.shape[0]),
        "character_count": len(character_labels),
        "encoder_backend": "open_clip_finetuned",
        "use_faiss": True,
        "multimodal_alpha": args.multimodal_alpha,
        "centroid_counts": {character_labels[i]: int(counts[i]) for i in range(len(character_labels))},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved fine-tuned index to {out_dir}")


if __name__ == "__main__":
    main()
