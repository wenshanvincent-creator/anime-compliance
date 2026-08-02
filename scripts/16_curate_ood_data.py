#!/usr/bin/env python3
"""Curate _ood dataset: quarantine junk media, orphan tags, empty IP folders."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.ood_data import audit_ood, curate_ood


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate _ood dataset into quarantine.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--quarantine",
        type=Path,
        default=PROJECT_ROOT / "data" / "characters" / "_ood" / "_quarantine",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-empty-ips", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "data" / "ood_curation_report.json",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    ood_root = resolve_path(config.get("ood_training", {}).get("dir", "data/characters/_ood"))
    images_subdir = config.get("images_subdir", "images")

    before = audit_ood(ood_root, images_subdir=images_subdir)
    result = curate_ood(
        ood_root,
        args.quarantine,
        images_subdir=images_subdir,
        dry_run=args.dry_run,
        remove_empty_ips=not args.keep_empty_ips,
    )
    after = audit_ood(ood_root, images_subdir=images_subdir) if not args.dry_run else before

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "before": {
            "trainable_images": before["trainable_images"],
            "orphan_tags": len(before["orphan_tags"]),
            "junk_media": len(before["junk_media"]),
            "empty_ips": len(before["empty_ips"]),
        },
        "after": {
            "trainable_images": after["trainable_images"],
            "orphan_tags": len(after["orphan_tags"]),
            "junk_media": len(after["junk_media"]),
            "empty_ips": len(after["empty_ips"]),
        },
        "actions": result,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"dry_run={args.dry_run}")
    print(f"trainable images: {before['trainable_images']} -> {after['trainable_images']}")
    print(f"moved media: {len(result['moved_media'])}")
    print(f"moved orphan tags: {len(result['moved_orphan_tags'])}")
    print(f"moved empty IPs: {len(result['moved_empty_ips'])}")
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
