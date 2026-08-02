#!/usr/bin/env python3
"""Quick dataset health check before building manifest."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMAGE_EXTENSIONS, load_config, resolve_path
from src.dataset import iter_character_samples, resolve_image_for_stem


def main() -> None:
    config = load_config()
    characters_dir = resolve_path(config["characters_dir"])
    image_subdir = config.get("images_subdir", "images")

    print(f"characters_dir: {characters_dir}")
    if not characters_dir.exists():
        raise SystemExit("characters_dir does not exist")

    character_dirs = sorted(p for p in characters_dir.iterdir() if p.is_dir())
    print(f"character folders: {len(character_dirs)}")

    txt_total = 0
    paired = 0
    missing_examples: list[str] = []

    for character_dir in character_dirs:
        image_dir = character_dir / image_subdir
        if not image_dir.is_dir():
            print(f"  [WARN] missing images dir: {character_dir.name}")
            continue

        for tag_path in image_dir.glob("*.txt"):
            txt_total += 1
            image_path = resolve_image_for_stem(image_dir, tag_path.stem)
            if image_path:
                paired += 1
            elif len(missing_examples) < 5:
                missing_examples.append(f"{character_dir.name}/{tag_path.stem}")

    records = iter_character_samples(characters_dir, image_subdir)
    counter = Counter(r.character_name for r in records)

    print(f"tag files scanned: {txt_total}")
    print(f"paired image+tag: {paired}")
    print(f"manifest-ready records: {len(records)}")
    if missing_examples:
        print("missing image examples (first few):")
        for item in missing_examples:
            print(f"  - {item} (expected one of: {', '.join(sorted(IMAGE_EXTENSIONS))})")
    print("records per character:")
    for name in sorted(counter):
        print(f"  - {name}: {counter[name]}")

    if not records:
        raise SystemExit(
            "\nNo paired samples found. Ensure each images/{id}.txt has a matching "
            "images/{id}.jpg (or .png/.webp)."
        )


if __name__ == "__main__":
    main()
