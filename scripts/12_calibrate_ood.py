#!/usr/bin/env python3
"""Print OOD diagnostics for test images — tune config.yaml ood.* thresholds."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.retriever import CharacterRetriever


def read_labels(path: Path) -> list[dict[str, str]]:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "cp936"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Cannot read {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate OOD thresholds from labeled images.")
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "eval" / "test_labels.csv")
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    parser.add_argument("--filter", choices=("negative", "other_ip", "all", "single"), default="other_ip")
    args = parser.parse_args()

    retriever = CharacterRetriever(config=load_config(), scheme=args.scheme)
    rows = read_labels(args.labels)

    print(f"{'image':<45} {'type':<10} {'top1':<28} {'score':>6} {'nearest':>7} {'infl':>6} {'ood':>5}")
    print("-" * 115)
    for row in rows:
        case = row.get("case_type", "single")
        if args.filter == "negative" and case not in {"negative", "other_ip"}:
            continue
        if args.filter == "other_ip" and case != "other_ip":
            continue
        if args.filter == "single" and case != "single":
            continue
        path = PROJECT_ROOT / row["image_path"]
        if not path.exists():
            continue
        payload = retriever.to_dict(retriever.detect(path), image_path=path)
        ood = payload.get("ood", {})
        top1 = payload["top_matches"][0]["character_name"]
        print(
            f"{row['image_path']:<45} {case:<10} {top1:<28} "
            f"{ood.get('top1_score', 0):>6.3f} {ood.get('nearest_gallery_similarity', 0):>7.3f} "
            f"{ood.get('score_inflation', 0):>6.3f} {str(ood.get('is_unknown')):>5}"
        )
        for reason in ood.get("reasons", []):
            print(f"    -> {reason}")
        attrs = ood.get("detected_attributes") or {}
        if attrs:
            print(f"    attrs: {attrs}")
        print(f"    compliance={payload.get('compliance_status')} risk={payload.get('risk_level')}")


if __name__ == "__main__":
    main()
