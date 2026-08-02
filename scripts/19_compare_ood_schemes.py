#!/usr/bin/env python3
"""Compare OOD scheme2 (binary head) vs scheme5 (gallery index) on full regression."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.retriever import CharacterRetriever

_EVAL = importlib.util.spec_from_file_location(
    "eval_regression",
    PROJECT_ROOT / "scripts" / "05_eval_regression.py",
)
eval_mod = importlib.util.module_from_spec(_EVAL)
assert _EVAL.loader is not None
_EVAL.loader.exec_module(eval_mod)


VARIANTS: list[tuple[str, dict]] = [
    (
        "heuristic_only",
        {"ood_binary": {"enabled": False}, "ood_gallery": {"enabled": False}},
    ),
    (
        "scheme2_binary",
        {"ood_binary": {"enabled": True}, "ood_gallery": {"enabled": False}},
    ),
    (
        "scheme5_gallery",
        {"ood_binary": {"enabled": False}, "ood_gallery": {"enabled": True}},
    ),
    (
        "combined",
        {"ood_binary": {"enabled": True}, "ood_gallery": {"enabled": True}},
    ),
]


def merge_config(base: dict, patch: dict) -> dict:
    merged = deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def run_variant(
    name: str,
    config: dict,
    label_rows: list[dict[str, str]],
    scheme: str,
) -> dict:
    retriever = CharacterRetriever(config=config, scheme=scheme)
    results = []
    for row in tqdm(label_rows, desc=name, leave=False):
        if not eval_mod.parse_bool(row.get("enabled"), default=True):
            continue
        results.append(eval_mod.eval_one(retriever, row))
    metrics = eval_mod.summarize_rows(results)
    buckets = eval_mod.bucket_failures(results)
    metrics["failure_buckets"] = {k: len(v) for k, v in buckets.items() if v}
    return {
        "variant": name,
        "metrics": metrics,
        "failure_buckets": metrics["failure_buckets"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare OOD binary vs gallery schemes.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "eval" / "ood_scheme_compare.json",
    )
    args = parser.parse_args()

    base = load_config(args.config)
    label_rows = eval_mod.read_labels(PROJECT_ROOT / "eval" / "test_labels.csv")
    enabled_rows = [r for r in label_rows if eval_mod.parse_bool(r.get("enabled"), default=True)]

    reports = []
    for name, patch in VARIANTS:
        cfg = merge_config(base, patch)
        reports.append(run_variant(name, cfg, enabled_rows, args.scheme))

    print("\n=== OOD Scheme Comparison (H_finetuned) ===\n")
    print(f"{'variant':<18} {'Top1':>7} {'Neg%':>7} {'IN_LIB_FP':>10} {'failures':>9}")
    print("-" * 56)
    for r in reports:
        m = r["metrics"]
        neg = m.get("negative", {})
        lib = m.get("in_library", {})
        failures = sum(r["failure_buckets"].values())
        print(
            f"{r['variant']:<18} "
            f"{(m.get('top1_accuracy') or 0)*100:6.1f}% "
            f"{(neg.get('pass_rate') or 0)*100:6.1f}% "
            f"{lib.get('false_reject', 0):10d} "
            f"{failures:9d}"
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scheme": args.scheme,
        "variants": reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
