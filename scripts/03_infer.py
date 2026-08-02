#!/usr/bin/env python3
"""Run detection on one image, a folder, or an interactive loop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMAGE_EXTENSIONS, load_config
from src.retriever import CharacterRetriever

_retriever: CharacterRetriever | None = None


def get_retriever(config_path: Path, scheme: str | None = None) -> CharacterRetriever:
    global _retriever
    cache_key = (str(config_path), scheme or "")
    if _retriever is None or getattr(get_retriever, "_cache_key", None) != cache_key:
        config = load_config(config_path)
        _retriever = CharacterRetriever(config=config, scheme=scheme)
        get_retriever._cache_key = cache_key
    return _retriever


def normalize_path(raw: str) -> Path:
    cleaned = raw.strip().strip('"').strip("'")
    return Path(cleaned)


def collect_images(image: Path | None, image_dir: Path | None) -> list[Path]:
    if image is not None:
        path = normalize_path(str(image))
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return [path]

    if image_dir is None:
        raise ValueError("Provide --image or --image-dir")

    root = normalize_path(str(image_dir))
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No images found under: {root}")
    return files


def run_one(retriever: CharacterRetriever, image_path: Path, show_all: bool) -> dict:
    result = retriever.detect(image_path, show_all=show_all)
    return retriever.to_dict(result, image_path=image_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect character similarity for images.")
    parser.add_argument("--image", type=str, default=None, help="Path to one query image")
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Scan folder recursively for images (batch mode)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Repeatedly prompt for image paths (model loads once)",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--scheme",
        type=str,
        default=None,
        help="Inference scheme (A_visual_hybrid, C_attr_bonus, ...). See configs/schemes.yaml",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write results to JSON (default: artifacts/infer_results/<filename>.json)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not auto-save JSON to artifacts/infer_results/",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="Include all 11 character scores in JSON",
    )
    args = parser.parse_args()

    if args.top_k is not None:
        config = load_config(args.config)
        config.setdefault("index", {})["top_k"] = args.top_k

    retriever = get_retriever(args.config, scheme=args.scheme)

    if args.interactive:
        print("Interactive mode. Enter image path (empty line to quit).")
        print('Tip: paths with () should be wrapped in quotes, e.g. "test_img\\a(1).png"')
        while True:
            raw = input("\nimage> ").strip()
            if not raw:
                break
            path = normalize_path(raw)
            if not path.exists():
                print(f"Not found: {path}")
                continue
            payload = run_one(retriever, path, show_all=args.show_all)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if args.image is None and args.image_dir is None:
        parser.error("Provide --image, --image-dir, or --interactive")

    images = collect_images(args.image, args.image_dir)
    outputs = [run_one(retriever, path, show_all=args.show_all) for path in images]

    if len(outputs) == 1:
        print(json.dumps(outputs[0], ensure_ascii=False, indent=2))
    else:
        print(json.dumps(outputs, ensure_ascii=False, indent=2))

    if args.no_save:
        return

    if args.json_out is not None:
        out_path = args.json_out
    elif len(images) == 1:
        out_path = PROJECT_ROOT / "artifacts" / "infer_results" / f"{images[0].stem}.json"
    else:
        out_path = PROJECT_ROOT / "artifacts" / "infer_results" / "batch_results.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(outputs if len(outputs) > 1 else outputs[0], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
