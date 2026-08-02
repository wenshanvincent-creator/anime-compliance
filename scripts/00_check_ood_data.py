#!/usr/bin/env python3
"""Audit _ood IP subfolders: images, orphan tags, junk media, empty IPs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.ood_data import audit_ood


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit out-of-library (_ood) dataset.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts" / "data" / "ood_audit.json")
    args = parser.parse_args()

    config = load_config(args.config)
    ood_root = resolve_path(config.get("ood_training", {}).get("dir", "data/characters/_ood"))
    images_subdir = config.get("images_subdir", "images")

    report = audit_ood(ood_root, images_subdir=images_subdir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"_ood root: {ood_root}")
    print(f"IP folders: {report['ip_folder_count']} | with images: {report['ip_with_images']}")
    print(f"Trainable images: {report['trainable_images']}")
    print(f"Orphan tags: {len(report['orphan_tags'])}")
    print(f"Junk media: {len(report['junk_media'])}")
    print(f"Empty IPs: {len(report['empty_ips'])}")
    print(f"Saved audit: {args.out}")


if __name__ == "__main__":
    main()
