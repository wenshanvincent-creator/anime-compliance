"""Audit and curate the out-of-library (_ood) reference dataset."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.config import IMAGE_EXTENSIONS
from src.dataset import iter_ood_training_samples, resolve_image_for_stem

NON_IMAGE_MEDIA = {".mp4", ".webm", ".zip", ".gif", ".avi", ".mov", ".mkv"}


def audit_ood(ood_root: Path, images_subdir: str = "images") -> dict:
    trainable = iter_ood_training_samples(ood_root, images_subdir=images_subdir)
    ip_dirs = sorted(p for p in ood_root.iterdir() if p.is_dir() and not p.name.startswith("_"))

    orphan_tags: list[str] = []
    junk_media: list[str] = []
    empty_ips: list[str] = []
    per_ip_counts: dict[str, int] = {}

    for ip_dir in ip_dirs:
        image_dir = ip_dir / images_subdir
        if not image_dir.is_dir():
            empty_ips.append(ip_dir.name)
            continue

        image_count = 0
        for path in sorted(image_dir.iterdir()):
            suffix = path.suffix.lower()
            if suffix in IMAGE_EXTENSIONS:
                image_count += 1
                continue
            if suffix == ".txt":
                if resolve_image_for_stem(image_dir, path.stem) is None:
                    orphan_tags.append(f"{ip_dir.name}/{path.name}")
                continue
            if suffix in NON_IMAGE_MEDIA or suffix not in {".txt"}:
                junk_media.append(f"{ip_dir.name}/{path.name}")

        per_ip_counts[ip_dir.name] = image_count
        if image_count == 0:
            empty_ips.append(ip_dir.name)

    return {
        "ood_root": str(ood_root),
        "ip_folder_count": len(ip_dirs),
        "trainable_images": len(trainable),
        "orphan_tags": orphan_tags,
        "junk_media": junk_media,
        "empty_ips": empty_ips,
        "images_per_ip": per_ip_counts,
        "ip_with_images": sum(1 for c in per_ip_counts.values() if c > 0),
    }


def curate_ood(
    ood_root: Path,
    quarantine_root: Path,
    *,
    images_subdir: str = "images",
    dry_run: bool = False,
    remove_empty_ips: bool = True,
) -> dict:
    moved_media: list[str] = []
    moved_tags: list[str] = []
    moved_empty_ips: list[str] = []

    media_dir = quarantine_root / "media"
    tags_dir = quarantine_root / "orphan_tags"
    empty_dir = quarantine_root / "empty_ips"

    ip_dirs = sorted(
        p for p in ood_root.iterdir() if p.is_dir() and not p.name.startswith("_")
    )

    for ip_dir in ip_dirs:
        image_dir = ip_dir / images_subdir
        if not image_dir.is_dir():
            if remove_empty_ips:
                moved_empty_ips.append(ip_dir.name)
                if not dry_run:
                    dest = empty_dir / ip_dir.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(ip_dir), str(dest))
            continue

        image_count = 0
        for path in sorted(list(image_dir.iterdir())):
            suffix = path.suffix.lower()
            if suffix in IMAGE_EXTENSIONS:
                image_count += 1
                continue

            if suffix == ".txt":
                if resolve_image_for_stem(image_dir, path.stem) is None:
                    moved_tags.append(f"{ip_dir.name}/{path.name}")
                    if not dry_run:
                        dest = tags_dir / ip_dir.name
                        dest.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(path), str(dest / path.name))
                continue

            moved_media.append(f"{ip_dir.name}/{path.name}")
            if not dry_run:
                dest = media_dir / ip_dir.name
                dest.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(dest / path.name))

        if image_count == 0 and remove_empty_ips:
            moved_empty_ips.append(ip_dir.name)
            if not dry_run:
                dest = empty_dir / ip_dir.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(ip_dir), str(dest))

    return {
        "dry_run": dry_run,
        "quarantine_root": str(quarantine_root),
        "moved_media": moved_media,
        "moved_orphan_tags": moved_tags,
        "moved_empty_ips": moved_empty_ips,
    }
