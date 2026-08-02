#!/usr/bin/env python3
"""Build per-character tag profiles from metadata.jsonl for reranking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import artifacts_dir, load_config, resolve_path
from src.tag_profiles import build_character_profiles, save_profiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Build character tag profiles.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    characters_dir = resolve_path(config["characters_dir"])
    profiles = build_character_profiles(
        characters_dir,
        metadata_filename=config.get("metadata_filename", "metadata.jsonl"),
    )

    out_path = artifacts_dir(config) / "character_tag_profiles.json"
    save_profiles(profiles, out_path)

    print(f"Saved: {out_path}")
    print(json.dumps({k: profiles[k]["attribute_tags"] for k in sorted(profiles)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
