#!/usr/bin/env python3
"""Sweep ood_gallery.reject_min_similarity on regression cases."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.dataset import load_image
from src.inference_schemes import apply_scheme_to_config, get_scheme
from src.ood import evaluate_ood
from src.ood_binary import predict_ood_binary
from src.ood_classifier import predict_ood_class
from src.ood_gallery import nearest_ood_reference
from src.preprocess import letterbox_image
from src.retriever import CharacterRetriever


def read_labels(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_bool(value: str | None) -> bool:
    return str(value or "true").strip().lower() in {"1", "true", "yes", "y"}


def collect_case(retriever: CharacterRetriever, row: dict[str, str]) -> dict:
    path = PROJECT_ROOT / row["image_path"].strip().strip('"')
    img = load_image(path)
    vector = retriever.encoder.encode_image(img)
    visual_scores = retriever.compute_character_scores(vector)
    nearest_reference = retriever._nearest_reference(vector)
    nearest_sim = (
        float(nearest_reference["similarity"]) if nearest_reference is not None else None
    )

    from src.tag_rerank import detect_image_attributes

    detected = detect_image_attributes(retriever.encoder, img)
    detected_attributes = detected["groups"]
    detected_flat = detected.get("flat")

    ood_cls_result = None
    if retriever._ood_classifier is not None:
        import torch

        tensor = retriever.encoder.preprocess(letterbox_image(img))
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.tensor(tensor)
        ood_cls_result = predict_ood_class(
            retriever._ood_classifier,
            tensor,
            retriever._ood_class_labels,
            ood_class_name=retriever.config.get("ood_training", {}).get("class_name", "_ood"),
        )

    heuristic_ood = evaluate_ood(
        visual_scores,
        retriever.character_labels,
        nearest_sim,
        retriever.config,
        detected_attributes=detected_attributes,
        tag_profiles=retriever.tag_profiles,
        encoder=retriever.encoder,
        image_vector=vector,
        detected_flat=detected_flat,
        nearest_character_name=(
            nearest_reference.get("character_name") if nearest_reference else None
        ),
        ood_classifier_result=ood_cls_result,
        ood_binary_result={"ood_probability": 0.0, "reject_threshold": 1.0},
        ood_gallery_result=None,
    )

    nearest_ood = 0.0
    if retriever._ood_gallery_index is not None:
        ref = nearest_ood_reference(
            retriever._ood_gallery_index,
            retriever._ood_gallery_meta,
            vector,
        )
        if ref is not None:
            nearest_ood = float(ref["similarity"])

    return {
        "image_path": row["image_path"],
        "case_type": row.get("case_type", "single"),
        "heuristic_unknown": bool(heuristic_ood["is_unknown"]),
        "nearest_ood": nearest_ood,
        "nearest_in_lib": float(nearest_sim or 0.0),
    }


def metrics(cases: list[dict], threshold: float, margin: float) -> dict:
    singles = [c for c in cases if c["case_type"] == "single"]
    negatives = [c for c in cases if c["case_type"] in {"negative", "other_ip"}]

    def gallery_reject(c: dict) -> bool:
        return c["nearest_ood"] >= threshold and (c["nearest_ood"] - c["nearest_in_lib"]) >= margin

    def rejected(c: dict) -> bool:
        return c["heuristic_unknown"] or gallery_reject(c)

    return {
        "threshold": threshold,
        "margin": margin,
        "in_library_fp": sum(1 for c in singles if rejected(c)),
        "negative_pass": sum(1 for c in negatives if rejected(c)),
        "negative_total": len(negatives),
        "gallery_triggers": sum(1 for c in singles if gallery_reject(c)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", default="H_finetuned")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts/eval/ood_gallery_threshold_sweep.json")
    args = parser.parse_args()

    config = apply_scheme_to_config(load_config(), get_scheme(args.scheme))
    retriever = CharacterRetriever(config=config, scheme=args.scheme)
    rows = [r for r in read_labels(PROJECT_ROOT / "eval" / "test_labels.csv") if parse_bool(r.get("enabled"))]

    cases = [collect_case(retriever, row) for row in tqdm(rows, desc="collect")]
    sweep = []
    for margin in (0.02, 0.03, 0.035, 0.04, 0.05):
        for thr in np.linspace(0.78, 0.90, 13):
            sweep.append(metrics(cases, float(thr), float(margin)))

    feasible = [m for m in sweep if m["negative_pass"] >= m["negative_total"]]
    best = min(feasible, key=lambda m: (m["in_library_fp"], -m["margin"], -m["threshold"])) if feasible else None

    print(f"\n{'thr':>6} {'margin':>6} {'neg':>5} {'FP':>4} {'gallery+':>8}")
    for m in sweep:
        mark = ""
        if best and m["threshold"] == best["threshold"] and m["margin"] == best["margin"]:
            mark = " <-- best"
        if mark or (m["margin"] == 0.035 and m["threshold"] in (0.82, 0.85)):
            print(
                f"{m['threshold']:6.3f} {m['margin']:6.3f} "
                f"{m['negative_pass']}/{m['negative_total']} "
                f"{m['in_library_fp']:4d} "
                f"{m['gallery_triggers']:8d}{mark}"
            )

    if best:
        print(
            f"\nRecommended: reject_min_similarity={best['threshold']:.3f} "
            f"reject_min_margin={best['margin']:.3f} | IN_LIBRARY_FP={best['in_library_fp']}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"cases": cases, "sweep": sweep, "best": best}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
