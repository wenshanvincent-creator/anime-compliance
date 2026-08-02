#!/usr/bin/env python3
"""Sweep ood_binary.reject_threshold without re-running full regression.

Supports checkpoint resume: cases are flushed after each image so a CPU/OOM
crash can continue with --resume (default).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.inference_schemes import apply_scheme_to_config, get_scheme
from src.ood import evaluate_ood
from src.ood_classifier import predict_ood_class
from src.preprocess import letterbox_image
from src.retriever import CharacterRetriever


def read_labels(path: Path) -> list[dict[str, str]]:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "cp936"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Cannot read {path}")


def parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def checkpoint_path_for(out: Path) -> Path:
    return out.with_suffix(out.suffix + ".checkpoint.json")


def load_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[checkpoint] unreadable ({exc}); starting fresh")
        return None


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def collect_case_signals(retriever: CharacterRetriever, row: dict[str, str]) -> dict:
    """Run one detect and split heuristic vs binary OOD contributions."""
    path = PROJECT_ROOT / row["image_path"].strip().strip('"')
    payload = retriever.to_dict(retriever.detect(path), image_path=path)

    ood = payload.get("ood") or {}
    binary_prob = float(ood.get("ood_binary_probability") or 0.0)

    from src.dataset import load_image

    img = load_image(path)
    vector = retriever.encoder.encode_image(img)
    visual_scores = retriever.compute_character_scores(vector)
    nearest_reference = retriever._nearest_reference(vector)
    nearest_sim = (
        float(nearest_reference["similarity"]) if nearest_reference is not None else None
    )

    detected_attributes = ood.get("detected_attributes")
    detected_flat = None
    if retriever.tag_profiles:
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
    )

    return {
        "image_path": row["image_path"],
        "case_type": row.get("case_type", "single"),
        "enabled": parse_bool(row.get("enabled")),
        "binary_prob": binary_prob,
        "heuristic_unknown": bool(heuristic_ood["is_unknown"]),
        "pred_composite": bool(payload.get("composite_triggered")),
        "risk_level": payload.get("risk_level", "low"),
    }


def metrics_at_threshold(cases: list[dict], threshold: float) -> dict[str, float | int]:
    singles = [c for c in cases if c["case_type"] == "single" and not c.get("error")]
    landscapes = [c for c in cases if c["case_type"] == "negative" and not c.get("error")]
    other_ips = [c for c in cases if c["case_type"] == "other_ip" and not c.get("error")]
    negatives = landscapes + other_ips

    def rejected(c: dict) -> bool:
        return c["heuristic_unknown"] or c["binary_prob"] >= threshold

    def ood_pass(bucket: list[dict]) -> int:
        return sum(
            1
            for c in bucket
            if rejected(c) and not c["pred_composite"] and c["risk_level"] == "low"
        )

    in_library_false_rejects = sum(1 for c in singles if rejected(c))
    landscape_pass = ood_pass(landscapes)
    other_ip_pass = ood_pass(other_ips)
    negative_pass = ood_pass(negatives)

    return {
        "threshold": threshold,
        "in_library_fp": in_library_false_rejects,
        "in_library_false_rejects": in_library_false_rejects,
        "negative_pass": negative_pass,
        "negative_total": len(negatives),
        "negative_pass_rate": negative_pass / len(negatives) if negatives else 1.0,
        "landscape_pass": landscape_pass,
        "landscape_total": len(landscapes),
        "landscape_pass_rate": landscape_pass / len(landscapes) if landscapes else 1.0,
        "other_ip_pass": other_ip_pass,
        "other_ip_total": len(other_ips),
        "other_ip_pass_rate": other_ip_pass / len(other_ips) if other_ips else 1.0,
        "in_scope_rate": (
            (len(singles) - in_library_false_rejects) / len(singles) if singles else 1.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep OOD binary reject threshold.")
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "eval" / "test_labels.csv")
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    parser.add_argument("--t-min", type=float, default=0.35)
    parser.add_argument(
        "--t-max",
        type=float,
        default=0.95,
        help="Include config τ=0.71 and train-calibrated region; old default 0.65 truncated the curve.",
    )
    parser.add_argument("--steps", type=int, default=61)
    parser.add_argument("--target-fp", type=int, default=15)
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/ood_binary_threshold_sweep.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (default: <out>.checkpoint.json)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpoint and recollect all cases",
    )
    parser.add_argument(
        "--keep-checkpoint",
        action="store_true",
        help="Keep checkpoint file after successful final write",
    )
    args = parser.parse_args()

    ckpt_path = args.checkpoint or checkpoint_path_for(args.out)
    labels_key = str(args.labels.resolve())
    rows = [r for r in read_labels(args.labels) if parse_bool(r.get("enabled"))]
    expected_paths = [r["image_path"] for r in rows]

    cases: list[dict] = []
    done_paths: set[str] = set()
    if not args.fresh:
        ckpt = load_checkpoint(ckpt_path)
        if ckpt and ckpt.get("labels_path") == labels_key:
            cases = list(ckpt.get("cases") or [])
            done_paths = {
                str(c.get("image_path"))
                for c in cases
                if c.get("image_path") and not c.get("partial")
            }
            # Drop paths no longer in labels
            cases = [c for c in cases if c.get("image_path") in set(expected_paths)]
            done_paths = {str(c.get("image_path")) for c in cases}
            print(f"[checkpoint] resume {len(cases)}/{len(rows)} from {ckpt_path}")
        elif ckpt:
            print("[checkpoint] labels path mismatch; starting fresh collect")

    remaining = [r for r in rows if r["image_path"] not in done_paths]
    if remaining:
        config = apply_scheme_to_config(load_config(), get_scheme(args.scheme))
        retriever = CharacterRetriever(config=config, scheme=args.scheme)
        for row in tqdm(remaining, desc="collect"):
            try:
                case = collect_case_signals(retriever, row)
            except Exception as exc:  # noqa: BLE001 — keep sweep alive on CPU flakes
                print(f"\n[skip] {row['image_path']}: {exc}")
                traceback.print_exc()
                case = {
                    "image_path": row["image_path"],
                    "case_type": row.get("case_type", "single"),
                    "enabled": parse_bool(row.get("enabled")),
                    "binary_prob": 0.0,
                    "heuristic_unknown": False,
                    "pred_composite": False,
                    "risk_level": "low",
                    "error": str(exc),
                }
            cases.append(case)
            save_checkpoint(
                ckpt_path,
                {
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "labels_path": labels_key,
                    "scheme": args.scheme,
                    "expected_total": len(rows),
                    "cases": cases,
                },
            )
    else:
        print(f"[checkpoint] collect complete ({len(cases)} cases); skipping model load")

    # Stable order matching labels
    by_path = {c["image_path"]: c for c in cases}
    cases = [by_path[p] for p in expected_paths if p in by_path]

    thresholds = np.linspace(args.t_min, args.t_max, args.steps)
    sweep = [metrics_at_threshold(cases, float(t)) for t in thresholds]

    def _neg_rate(m: dict) -> float:
        if m.get("other_ip_total") or m.get("landscape_total"):
            tot = int(m.get("other_ip_total") or 0) + int(m.get("landscape_total") or 0)
            pas = int(m.get("other_ip_pass") or 0) + int(m.get("landscape_pass") or 0)
            return pas / tot if tot else 1.0
        return float(m.get("negative_pass_rate") or 0.0)

    feasible = [m for m in sweep if _neg_rate(m) >= 1.0]
    if feasible:
        best = min(
            feasible,
            key=lambda m: (
                m.get("in_library_false_rejects", m["in_library_fp"]),
                -m["threshold"],
            ),
        )
    else:
        best = min(
            sweep,
            key=lambda m: (
                m.get("in_library_false_rejects", m["in_library_fp"]),
                -_neg_rate(m),
                -m["threshold"],
            ),
        )

    print(f"\n{'threshold':>10} {'neg_pass':>10} {'IN_LIB_FP':>10} {'in_scope%':>10}")
    print("-" * 44)
    for m in sweep:
        mark = ""
        if best and m["threshold"] == best["threshold"]:
            mark = " <-- best"
        if m["negative_pass_rate"] < 1.0:
            mark = " (neg fail)"
        if (
            m["threshold"] in (0.48, 0.55, 0.58, 0.60, 0.71)
            or mark
            or m["in_library_fp"] <= args.target_fp
        ):
            print(
                f"{m['threshold']:10.3f} "
                f"{m['negative_pass']}/{m['negative_total']:>7} "
                f"{m['in_library_fp']:10d} "
                f"{(m['in_scope_rate'] or 0) * 100:9.1f}%{mark}"
            )

    if best:
        print(
            f"\nRecommended threshold: {best['threshold']:.3f} | "
            f"negative {best['negative_pass']}/{best['negative_total']} | "
            f"IN_LIBRARY_FP={best['in_library_fp']}"
        )
        skipped = [c for c in cases if c.get("error")]
        if skipped:
            print(f"Skipped/errors: {len(skipped)}")
            for c in skipped[:10]:
                print(f"  - {c['image_path']}: {c.get('error')}")

    payload = {
        "cases": cases,
        "sweep": sweep,
        "best": best,
        "checkpoint": str(ckpt_path),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {args.out}")

    if not args.keep_checkpoint and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"Removed checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
