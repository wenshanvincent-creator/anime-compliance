#!/usr/bin/env python3
"""Quick check: generic filter + landmarks + forensic screening on one image."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.retriever import CharacterRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 forensic screening smoke test.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    args = parser.parse_args()

    retriever = CharacterRetriever(config=load_config(), scheme=args.scheme)
    result = retriever.detect(args.image)
    payload = retriever.to_dict(result, image_path=args.image)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
