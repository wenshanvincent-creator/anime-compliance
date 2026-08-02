#!/usr/bin/env python3
"""Build FAISS gallery index from curated _ood reference images (frozen CLIP)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, splits_dir
from src.dataset import load_image
from src.encoder import ImageEncoder
from src.inference_schemes import apply_scheme_to_config, get_scheme
from src.ood_gallery import default_artifact_dir


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build _ood gallery FAISS index.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    config = apply_scheme_to_config(config, get_scheme(args.scheme))
    ood_class = config.get("ood_training", {}).get("class_name", "_ood")

    manifest_path = splits_dir() / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run scripts/01_build_manifest.py first.")

    rows = read_manifest(manifest_path)
    gallery_rows = [
        r for r in rows if r["split"] == "gallery" and r["character_name"] == ood_class
    ]
    if not gallery_rows:
        raise RuntimeError(f"No _ood gallery rows in manifest (class={ood_class}).")

    encoder = ImageEncoder(config)
    vectors: list[np.ndarray] = []
    meta_rows: list[dict] = []

    print(f"Encoding {len(gallery_rows)} _ood gallery rows | scheme={args.scheme}")
    for row in tqdm(gallery_rows):
        image_path = Path(row["image_path"])
        if not image_path.exists():
            continue
        image = load_image(image_path)
        vector = encoder.encode_image(image)
        vectors.append(vector)
        post_id = row["post_id"]
        ip_name = post_id.rsplit("_", 1)[0] if "_" in post_id else "unknown"
        meta_rows.append(
            {
                "post_id": post_id,
                "ip_name": ip_name,
                "image_path": row["image_path"],
            }
        )

    gallery_vectors = np.vstack(vectors).astype(np.float32)
    out_dir = args.out_dir or default_artifact_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "gallery_vectors.npy", gallery_vectors)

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
        "encoder_backend": config.get("encoder", {}).get("backend", "open_clip"),
        "encoder_checkpoint": config.get("encoder", {}).get("checkpoint"),
        "scheme": args.scheme,
        "ood_class": ood_class,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved _ood gallery index to {out_dir}")


if __name__ == "__main__":
    main()
