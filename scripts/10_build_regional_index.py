#!/usr/bin/env python3
"""Build per-character regional CLIP centroids (hair/upper/lower) using anime-seg mask."""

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
from src.encoder import ImageEncoder
from src.regional_index import REGION_NAMES
from src.segmentation import AnimeRegionSegmenter


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build regional centroids for composite trigger.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "finetuned",
        help="Global index dir; regional/ will be created underneath",
    )
    parser.add_argument(
        "--max-per-character",
        type=int,
        default=80,
        help="Max gallery images per character (speed vs quality)",
    )
    parser.add_argument(
        "--seg-model",
        type=str,
        default="isnet-anime",
        help="rembg model name (isnet-anime = SkyTNT anime-seg weights)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    config.setdefault("encoder", {})
    ckpt = PROJECT_ROOT / "artifacts" / "finetuned_clip" / "model.pt"
    if ckpt.exists():
        config["encoder"]["checkpoint"] = str(ckpt)

    manifest_path = splits_dir() / "manifest.csv"
    gallery_rows = [r for r in read_manifest(manifest_path) if r["split"] == "gallery"]
    character_labels = sorted({r["character_name"] for r in gallery_rows})
    label_to_id = {name: idx for idx, name in enumerate(character_labels)}

    by_char: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in gallery_rows:
        by_char[row["character_name"]].append(row)

    encoder = ImageEncoder(config)
    segmenter = AnimeRegionSegmenter(model_name=args.seg_model)
    dim = encoder.embedding_dim
    n_char = len(character_labels)
    n_region = len(REGION_NAMES)

    sums = np.zeros((n_char, n_region, dim), dtype=np.float64)
    counts = np.zeros((n_char, n_region), dtype=np.int32)

    print(f"Building regional centroids | chars={n_char} regions={list(REGION_NAMES)}")
    for char_name in character_labels:
        rows = by_char[char_name][: args.max_per_character]
        for row in tqdm(rows, desc=char_name, leave=False):
            image_path = Path(row["image_path"])
            if not image_path.exists():
                continue
            image = load_image(image_path)
            regions = segmenter.extract_regions(image)
            cid = label_to_id[char_name]
            for ridx, region in enumerate(REGION_NAMES):
                crop = regions.get(region)
                if crop is None:
                    continue
                vector = encoder.encode_image(crop)
                sums[cid, ridx] += vector
                counts[cid, ridx] += 1

    centroids = np.zeros((n_char, n_region, dim), dtype=np.float32)
    for cid in range(n_char):
        for ridx in range(n_region):
            if counts[cid, ridx] == 0:
                continue
            vec = sums[cid, ridx] / counts[cid, ridx]
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            centroids[cid, ridx] = vec.astype(np.float32)

    out_dir = args.artifacts_dir / "regional"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "centroids.npy", centroids)
    meta = {
        "character_labels": character_labels,
        "region_names": list(REGION_NAMES),
        "embedding_dim": dim,
        "seg_model": args.seg_model,
        "counts": {
            character_labels[c]: {REGION_NAMES[r]: int(counts[c, r]) for r in range(n_region)}
            for c in range(n_char)
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved regional index: {out_dir}")


if __name__ == "__main__":
    main()
