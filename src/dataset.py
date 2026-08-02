from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.config import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class SampleRecord:
    post_id: str
    character_id: int
    character_name: str
    image_path: Path
    tag_path: Path | None
    tags: str
    split: str


def read_tags(tag_path: Path | None) -> str:
    if tag_path is None or not tag_path.exists():
        return ""
    return tag_path.read_text(encoding="utf-8", errors="ignore").strip()


def resolve_image_for_stem(image_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


IN_LIBRARY_SKIP_DIRS = frozenset({"_ood"})
OOD_CLASS_NAME = "_ood"


def iter_ood_training_samples(
    ood_root: Path,
    images_subdir: str = "images",
) -> list[SampleRecord]:
    """Collect all out-of-library images under ood_root/* as a single training class."""
    if not ood_root.is_dir():
        return []

    records: list[SampleRecord] = []
    ood_id = 11  # placeholder; manifest builder reassigns consistently

    for ip_dir in sorted(p for p in ood_root.iterdir() if p.is_dir()):
        image_dir = ip_dir / images_subdir
        if not image_dir.is_dir():
            continue
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            tag_path = image_dir / f"{image_path.stem}.txt"
            tags = read_tags(tag_path if tag_path.exists() else None)
            records.append(
                SampleRecord(
                    post_id=f"{ip_dir.name}_{image_path.stem}",
                    character_id=ood_id,
                    character_name=OOD_CLASS_NAME,
                    image_path=image_path,
                    tag_path=tag_path if tag_path.exists() else None,
                    tags=tags,
                    split="",
                )
            )
    return records


def iter_character_samples(
    characters_dir: Path,
    images_subdir: str = "images",
    metadata_filename: str = "metadata.jsonl",
) -> list[SampleRecord]:
    character_dirs = sorted(
        p for p in characters_dir.iterdir()
        if p.is_dir() and p.name not in IN_LIBRARY_SKIP_DIRS
    )
    records: list[SampleRecord] = []

    for character_id, character_dir in enumerate(character_dirs):
        image_dir = character_dir / images_subdir
        if not image_dir.is_dir():
            continue

        metadata_path = character_dir / metadata_filename
        metadata_by_post: dict[str, str] = {}
        if metadata_path.exists():
            for line in metadata_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                post_id = str(row.get("post_id", "")).strip()
                if post_id:
                    metadata_by_post[post_id] = str(row.get("tags", ""))

        seen_stems: set[str] = set()

        for tag_path in sorted(image_dir.glob("*.txt")):
            stem = tag_path.stem
            seen_stems.add(stem)
            image_path = resolve_image_for_stem(image_dir, stem)
            if image_path is None:
                continue
            tags = read_tags(tag_path) or metadata_by_post.get(stem, "")
            records.append(
                SampleRecord(
                    post_id=stem,
                    character_id=character_id,
                    character_name=character_dir.name,
                    image_path=image_path,
                    tag_path=tag_path,
                    tags=tags,
                    split="",
                )
            )

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if image_path.stem in seen_stems:
                continue
            tag_path = image_dir / f"{image_path.stem}.txt"
            tags = read_tags(tag_path if tag_path.exists() else None)
            if not tags:
                tags = metadata_by_post.get(image_path.stem, "")
            records.append(
                SampleRecord(
                    post_id=image_path.stem,
                    character_id=character_id,
                    character_name=character_dir.name,
                    image_path=image_path,
                    tag_path=tag_path if tag_path.exists() else None,
                    tags=tags,
                    split="",
                )
            )

    return records


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")
