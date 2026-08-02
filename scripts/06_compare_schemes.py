#!/usr/bin/env python3
"""Compare all inference schemes on test images side by side."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMAGE_EXTENSIONS, load_config
from src.inference_schemes import apply_scheme_to_config, get_scheme, load_schemes
from src.retriever import CharacterRetriever


def collect_images(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def infer_folder_hint(path: Path) -> str | None:
    parts = [p.lower() for p in path.parts]
    for name in (
        "alice_margatroid",
        "kochiya_sanae",
        "kachiya_sanae",
        "hakurei_reimu",
        "kirisame_marisa",
    ):
        if name in parts:
            return name.replace("kachiya_sanae", "kochiya_sanae")
    return None


def index_ready(artifacts_dir: Path) -> bool:
    return (
        (artifacts_dir / "meta.json").exists()
        and (artifacts_dir / "centroids.npy").exists()
        and (artifacts_dir / "gallery_vectors.npy").exists()
    )


def resolve_scheme_artifacts_dir(config: dict, scheme_name: str) -> Path:
    merged = apply_scheme_to_config(config, get_scheme(scheme_name))
    path = Path(merged.get("artifacts_dir", "artifacts"))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def expected_rank(payload: dict, expected: str | None) -> tuple[int | None, float | None, float | None]:
    if not expected:
        return None, None, None
    scores = payload.get("all_scores") or payload["top_matches"]
    rank = None
    expected_visual = None
    top_visual = float(
        payload["top_matches"][0].get("visual_similarity", payload["top_matches"][0]["similarity"])
    )
    for idx, row in enumerate(scores, start=1):
        if row["character_name"] == expected:
            rank = idx
            expected_visual = float(row.get("visual_similarity", row["similarity"]))
            break
    gap = (top_visual - expected_visual) if expected_visual is not None else None
    return rank, expected_visual, gap


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare inference schemes on test images.")
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=PROJECT_ROOT / "test_img",
        help="Folder containing test images",
    )
    parser.add_argument(
        "--schemes",
        type=str,
        default="",
        help="Comma-separated scheme names (default: all in configs/schemes.yaml)",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "scheme_comparison.json",
    )
    args = parser.parse_args()

    if not args.image_dir.exists():
        raise FileNotFoundError(args.image_dir)

    all_schemes = load_schemes()
    scheme_names = (
        [s.strip() for s in args.schemes.split(",") if s.strip()]
        if args.schemes
        else list(all_schemes.keys())
    )

    images = collect_images(args.image_dir)
    if not images:
        raise FileNotFoundError(f"No images under {args.image_dir}")

    config = load_config(args.config)
    active_schemes: list[str] = []
    for scheme in scheme_names:
        art_dir = resolve_scheme_artifacts_dir(config, scheme)
        if index_ready(art_dir):
            active_schemes.append(scheme)
        else:
            print(f"[skip] {scheme}: index missing under {art_dir}")

    if not active_schemes:
        raise FileNotFoundError("No scheme has a ready index. Run 02 or 08_build_finetuned_index first.")

    report: list[dict] = []
    scheme_top1_hits = {s: 0 for s in active_schemes}
    scheme_top3_hits = {s: 0 for s in active_schemes}
    labeled = 0

    print(f"Images: {len(images)} | Schemes: {', '.join(active_schemes)}\n")

    for image_path in images:
        expected = infer_folder_hint(image_path)
        if expected:
            labeled += 1
        row_results: dict[str, dict] = {}
        print(f"\n=== {image_path.name} | expect={expected or '-'} ===")

        for scheme in active_schemes:
            retriever = CharacterRetriever(config=config, scheme=scheme)
            result = retriever.detect(image_path, top_k=3, show_all=True)
            payload = retriever.to_dict(result, image_path=image_path)
            row_results[scheme] = payload

            top = payload["top_matches"][0]
            vis = float(top.get("visual_similarity", top["similarity"]))
            rank, exp_vis, gap = expected_rank(payload, expected)
            hit = expected and top["character_name"] == expected
            top3 = expected and any(m["character_name"] == expected for m in payload["top_matches"])
            if hit:
                scheme_top1_hits[scheme] += 1
            if top3:
                scheme_top3_hits[scheme] += 1

            extra = ""
            if rank is not None and exp_vis is not None and gap is not None:
                extra = f" | {expected}=#{rank} ({exp_vis:.3f}, gap={gap:.3f})"
            print(f"  {scheme:18} -> {top['character_name']:22} vis={vis:.3f}{extra}")

        report.append(
            {
                "image": str(image_path),
                "expected_hint": expected,
                "results": row_results,
            }
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Summary (folder hint as label) ===")
    for scheme in active_schemes:
        if labeled:
            print(
                f"  {scheme:18} Top1={scheme_top1_hits[scheme]}/{labeled}  "
                f"Top3={scheme_top3_hits[scheme]}/{labeled}"
            )
    print(f"\nFull JSON: {args.json_out}")


if __name__ == "__main__":
    main()
