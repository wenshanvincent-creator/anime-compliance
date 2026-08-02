#!/usr/bin/env python3
"""Scan character folders, pair images with tags, and split gallery/query."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path, splits_dir
from src.dataset import OOD_CLASS_NAME, SampleRecord, iter_character_samples, iter_ood_training_samples


def assign_splits(records, gallery_ratio: float, seed: int):
    by_character: dict[str, list] = defaultdict(list)
    for record in records:
        by_character[record.character_name].append(record)

    rng = random.Random(seed)
    for character_name, items in by_character.items():
        rng.shuffle(items)
        gallery_count = max(1, int(len(items) * gallery_ratio))
        if len(items) > 1:
            gallery_count = min(gallery_count, len(items) - 1)
        for idx, item in enumerate(items):
            split = "gallery" if idx < gallery_count else "query"
            yield (
                item.post_id,
                item.character_id,
                item.character_name,
                str(item.image_path),
                str(item.tag_path) if item.tag_path else "",
                item.tags,
                split,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build manifest CSV from character dataset.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    characters_dir = resolve_path(config["characters_dir"])
    if not characters_dir.exists():
        raise FileNotFoundError(f"characters_dir not found: {characters_dir}")

    records = iter_character_samples(
        characters_dir,
        images_subdir=config.get("images_subdir", "images"),
        metadata_filename=config.get("metadata_filename", "metadata.jsonl"),
    )

    ood_cfg = config.get("ood_training", {})
    if ood_cfg.get("enabled", False):
        ood_dir = resolve_path(ood_cfg.get("dir", "data/characters/_ood"))
        ood_records = iter_ood_training_samples(
            ood_dir,
            images_subdir=config.get("images_subdir", "images"),
        )
        in_lib_names = sorted({r.character_name for r in records})
        ood_id = len(in_lib_names)
        ood_records = [
            SampleRecord(
                post_id=r.post_id,
                character_id=ood_id,
                character_name=OOD_CLASS_NAME,
                image_path=r.image_path,
                tag_path=r.tag_path,
                tags=r.tags,
                split=r.split,
            )
            for r in ood_records
        ]
        records = records + ood_records
        print(f"OOD training samples: {len(ood_records)} from {ood_dir}")

    if not records:
        raise RuntimeError(
            "No image/tag pairs found. Expected images/{post_id}.jpg + {post_id}.txt"
        )

    split_cfg = config.get("split", {})
    rows = list(
        assign_splits(
            records,
            gallery_ratio=float(split_cfg.get("gallery_ratio", 0.88)),
            seed=int(split_cfg.get("seed", 42)),
        )
    )

    out_dir = splits_dir()
    manifest_path = out_dir / "manifest.csv"
    fieldnames = [
        "post_id",
        "character_id",
        "character_name",
        "image_path",
        "tag_path",
        "tags",
        "split",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(zip(fieldnames, row)))

    split_counter = Counter(row[6] for row in rows)
    char_counter = Counter(row[2] for row in rows)

    print(f"Wrote manifest: {manifest_path}")
    print(f"Total paired samples: {len(rows)}")
    print(f"Split counts: {dict(split_counter)}")
    print("Per character:")
    for name in sorted(char_counter):
        count = char_counter[name]
        gallery = sum(1 for r in rows if r[2] == name and r[6] == "gallery")
        query = count - gallery
        print(f"  - {name}: total={count}, gallery={gallery}, query={query}")


if __name__ == "__main__":
    main()
