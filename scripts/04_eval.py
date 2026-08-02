#!/usr/bin/env python3
"""Evaluate Top-1/Top-3 accuracy on query split and suggest thresholds."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import artifacts_dir, load_config, splits_dir
from src.dataset import load_image
from src.encoder import ImageEncoder
from src.retriever import CharacterRetriever


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on query split.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    manifest_path = splits_dir() / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("manifest.csv not found. Run scripts/01_build_manifest.py first.")

    out_dir = artifacts_dir(config)
    character_labels = json.loads((out_dir / "character_labels.json").read_text(encoding="utf-8"))
    label_to_id = {name: idx for idx, name in enumerate(character_labels)}

    query_rows = [r for r in read_manifest(manifest_path) if r["split"] == "query"]
    if not query_rows:
        raise RuntimeError("No query rows in manifest.")

    retriever = CharacterRetriever(config=config, artifacts_dir=out_dir)

    top1_correct = 0
    top3_correct = 0
    per_char_total: dict[str, int] = defaultdict(int)
    per_char_top1: dict[str, int] = defaultdict(int)
    pos_scores: dict[str, list[float]] = defaultdict(list)
    neg_scores: dict[str, list[float]] = defaultdict(list)

    for row in tqdm(query_rows, desc="Evaluating query set"):
        image_path = Path(row["image_path"])
        if not image_path.exists():
            continue

        vector = retriever.encoder.encode_image(load_image(image_path))
        scores = retriever.compute_character_scores(vector)
        order = np.argsort(scores)[::-1]
        gt = row["character_name"]
        pred_top1 = character_labels[order[0]]
        pred_top3 = {character_labels[i] for i in order[:3]}

        per_char_total[gt] += 1
        pos_scores[gt].append(float(scores[label_to_id[gt]]))

        if pred_top1 == gt:
            top1_correct += 1
            per_char_top1[gt] += 1
        if gt in pred_top3:
            top3_correct += 1

        for name, idx in label_to_id.items():
            if name != gt:
                neg_scores[gt].append(float(scores[idx]))

    total = sum(per_char_total.values())
    metrics = {
        "query_total": total,
        "scoring_mode": retriever.scoring_mode,
        "top1_accuracy": top1_correct / total if total else 0.0,
        "top3_accuracy": top3_correct / total if total else 0.0,
        "per_character_top1": {
            name: {
                "total": per_char_total[name],
                "correct": per_char_top1[name],
                "accuracy": per_char_top1[name] / per_char_total[name]
                if per_char_total[name]
                else 0.0,
            }
            for name in sorted(per_char_total)
        },
    }

    suggested_thresholds = {}
    default_high = float(config["risk"]["default_high"])
    default_medium = float(config["risk"]["default_medium"])
    for name in character_labels:
        pos = pos_scores.get(name, [])
        neg = neg_scores.get(name, [])
        if pos:
            p20 = float(np.percentile(pos, 20))
            high = max(p20 - 0.02, default_high - 0.05)
        else:
            high = default_high
        if neg:
            p95 = float(np.percentile(neg, 95))
            medium = min(high - 0.05, max(p95, default_medium - 0.05))
        else:
            medium = default_medium
        suggested_thresholds[name] = {
            "high": round(high, 4),
            "medium": round(medium, 4),
        }

    (out_dir / "thresholds.json").write_text(
        json.dumps(suggested_thresholds, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "eval_report.json").write_text(
        json.dumps(
            {"metrics": metrics, "suggested_thresholds": suggested_thresholds},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Updated thresholds: {out_dir / 'thresholds.json'}")
    print(f"Saved eval report: {out_dir / 'eval_report.json'}")


if __name__ == "__main__":
    main()
