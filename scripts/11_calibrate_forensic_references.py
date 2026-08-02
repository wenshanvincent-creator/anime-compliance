#!/usr/bin/env python3
"""Calibrate per-character Phase 2 forensic geometry references from gallery images."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anime_landmarks import AnimeLandmarkDetector, geometry_to_metrics
from src.config import load_config, splits_dir
from src.dataset import load_image
from src.forensic_features import METRIC_SPECS
from src.forensic_compare import calibrate_delta_thresholds
from src.geometry_metrics import extract_phase2_geometry, phase2_to_metric_dict
from src.segmentation import AnimeRegionSegmenter


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 forensic geometry references.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "forensic" / "character_references.json",
    )
    parser.add_argument("--max-per-character", type=int, default=40)
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = read_manifest(splits_dir() / "manifest.csv")
    gallery = [r for r in manifest if r["split"] == "gallery"]

    by_char: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in gallery:
        by_char[row["character_name"]].append(row)

    detector = AnimeLandmarkDetector()
    segmenter = AnimeRegionSegmenter(
        model_name=config.get("segmentation", {}).get("model", "isnet-anime")
    )
    print(
        f"Landmark backend: {'anime_face_detector' if detector.available else 'heuristic'}"
    )

    collected: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for char_name, rows in sorted(by_char.items()):
        for row in tqdm(rows[: args.max_per_character], desc=char_name, leave=False):
            path = Path(row["image_path"])
            if not path.exists():
                continue
            image = load_image(path)
            crops = segmenter.extract_regions(image)
            geom_face = detector.detect(image)
            if geom_face is None:
                continue
            face_metrics = geometry_to_metrics(geom_face)
            face_coords = dict(geom_face.coords)
            face_coords["source"] = geom_face.source
            phase2 = extract_phase2_geometry(image, crops, face_metrics, face_coords)
            for key, val in phase2_to_metric_dict(phase2).items():
                if val is not None:
                    collected[char_name][key].append(float(val))

    references: dict[str, dict[str, dict]] = {}
    for char_name, metrics in collected.items():
        references[char_name] = {}
        for metric_name, values in metrics.items():
            if not values:
                continue
            spec = METRIC_SPECS.get(metric_name, {})
            unit = spec.get("unit", "px")
            judicial_risk = float(spec.get("judicial_risk_delta", 5.0))
            judicial_safe = float(spec.get("judicial_safe_delta", 8.0))
            references[char_name][metric_name] = calibrate_delta_thresholds(
                values, judicial_risk, judicial_safe, unit
            )

    payload = {
        "version": 2,
        "phase": "geometry_judicial",
        "characters": references,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {args.out} ({len(references)} characters, Phase 2 delta calibration)")


if __name__ == "__main__":
    main()
