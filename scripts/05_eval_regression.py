#!/usr/bin/env python3
"""Regression eval on eval/test_labels.csv — Top1, composite trigger, compare to baseline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.retriever import CharacterRetriever


def read_labels(path: Path) -> list[dict[str, str]]:
    encodings = ("utf-8-sig", "utf-8", "gbk", "cp936", "gb18030")
    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Could not read labels: {path}")


def parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def parse_implicated(value: str | None) -> set[str]:
    if not value or not str(value).strip():
        return set()
    return {p.strip() for p in str(value).split(";") if p.strip()}


def resolve_image_path(raw: str) -> Path:
    path = Path(raw.strip().strip('"'))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def jaccard(a: set[str], b: set[str]) -> float | None:
    if not a and not b:
        return None
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    enabled = [r for r in rows if r.get("enabled", True)]
    singles = [r for r in enabled if r.get("case_type") == "single"]
    composites = [r for r in enabled if parse_bool(r.get("expect_composite"))]
    negatives = [r for r in enabled if r.get("case_type") == "negative"]
    other_ip_rows = [r for r in enabled if r.get("case_type") == "other_ip"]
    # Legacy combined bucket (negative + other_ip) for older dashboards / baselines
    negatives_combined = [r for r in enabled if r.get("case_type") in {"negative", "other_ip"}]
    feature_fp_rows = [r for r in enabled if r.get("case_type") == "feature_fp_control"]
    in_library_singles = [
        r
        for r in singles
        if r.get("compliance_status") != "out_of_scope" and r.get("in_library", True)
    ]
    in_library_fp_rows = [
        r
        for r in singles
        if r.get("compliance_status") == "out_of_scope" or not r.get("in_library", True)
    ]

    def acc(items: list[dict], key: str = "top1_correct") -> float | None:
        if not items:
            return None
        return sum(1 for r in items if r.get(key)) / len(items)

    composite_tp = sum(
        1 for r in composites if r.get("pred_composite") and parse_bool(r.get("expect_composite"))
    )
    composite_fp = sum(
        1
        for r in enabled
        if r.get("pred_composite")
        and not parse_bool(r.get("expect_composite"))
    )
    composite_fn = sum(
        1 for r in composites if not r.get("pred_composite")
    )
    composite_tn = sum(
        1
        for r in enabled
        if not r.get("pred_composite") and not parse_bool(r.get("expect_composite"))
    )

    trigger_denom = composite_tp + composite_fp
    recall_denom = composite_tp + composite_fn

    per_char: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "top1": 0})
    for r in singles:
        if not r.get("expected_character") or r["expected_character"] == "_none_":
            continue
        gt = r["expected_character"]
        per_char[gt]["total"] += 1
        if r.get("top1_correct"):
            per_char[gt]["top1"] += 1

    margins = [r["confidence_margin"] for r in enabled if r.get("confidence_margin") is not None]

    return {
        "total_rows": len(rows),
        "enabled_rows": len(enabled),
        "skipped_rows": len(rows) - len(enabled),
        "top1_accuracy": acc(singles),
        "top3_accuracy": acc(singles, "top3_correct"),
        "mean_margin": float(sum(margins) / len(margins)) if margins else None,
        "per_character_top1": {
            name: {
                "total": stats["total"],
                "correct": stats["top1"],
                "accuracy": stats["top1"] / stats["total"] if stats["total"] else 0.0,
            }
            for name, stats in sorted(per_char.items())
        },
        "composite": {
            "labeled_composite": len(composites),
            "precision": composite_tp / trigger_denom if trigger_denom else None,
            "recall": composite_tp / recall_denom if recall_denom else None,
            "false_positive_on_non_composite": composite_fp,
            "false_negative": composite_fn,
            "true_negative": composite_tn,
        },
        "negative": {
            "total": len(negatives),
            "passed": sum(1 for r in negatives if r.get("negative_pass")),
            "pass_rate": acc(negatives, "negative_pass"),
            "false_alarms": sum(1 for r in negatives if not r.get("negative_pass")),
        },
        "other_ip": {
            "total": len(other_ip_rows),
            "passed": sum(1 for r in other_ip_rows if r.get("negative_pass")),
            "pass_rate": acc(other_ip_rows, "negative_pass"),
            "false_alarms": sum(1 for r in other_ip_rows if not r.get("negative_pass")),
        },
        "negative_combined": {
            "total": len(negatives_combined),
            "passed": sum(1 for r in negatives_combined if r.get("negative_pass")),
            "pass_rate": acc(negatives_combined, "negative_pass"),
            "false_alarms": sum(1 for r in negatives_combined if not r.get("negative_pass")),
        },
        "feature_fp_control": {
            "total": len(feature_fp_rows),
            "passed": sum(1 for r in feature_fp_rows if r.get("feature_fp_pass")),
            "pass_rate": acc(feature_fp_rows, "feature_fp_pass"),
            "false_alarms": sum(1 for r in feature_fp_rows if not r.get("feature_fp_pass")),
        },
        "in_library": {
            "single_total": len(singles),
            "in_scope": len(in_library_singles),
            "false_reject": len(in_library_fp_rows),
            "in_scope_rate": len(in_library_singles) / len(singles) if singles else None,
        },
        "feature_risk": {
            "high": sum(1 for r in enabled if r.get("feature_risk_status") == "high"),
            "medium": sum(1 for r in enabled if r.get("feature_risk_status") == "medium"),
            "safe": sum(1 for r in enabled if r.get("feature_risk_status") in {"safe", None, ""}),
        },
        "distinctive_hits_mean": (
            sum(r.get("distinctive_feature_count", 0) for r in enabled) / len(enabled)
            if enabled
            else None
        ),
    }


def compare_metrics(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for key in ("top1_accuracy", "top3_accuracy", "mean_margin"):
        c, b = current.get(key), baseline.get(key)
        if c is not None and b is not None:
            diff[key] = round(c - b, 4)

    cur_c = current.get("composite", {})
    base_c = baseline.get("composite", {})
    if cur_c.get("false_positive_on_non_composite") is not None and base_c.get(
        "false_positive_on_non_composite"
    ) is not None:
        diff["composite_fp_delta"] = (
            cur_c["false_positive_on_non_composite"] - base_c["false_positive_on_non_composite"]
        )
    if cur_c.get("recall") is not None and base_c.get("recall") is not None:
        diff["composite_recall_delta"] = round(cur_c["recall"] - base_c["recall"], 4)
    return diff


def failure_bucket(r: dict[str, Any]) -> str | None:
    if r.get("skipped") or r.get("enabled") is False:
        return None
    if r.get("error"):
        return "ERROR"
    case_type = r.get("case_type", "single")
    expect_composite = parse_bool(r.get("expect_composite"))
    pred_composite = bool(r.get("pred_composite"))

    if case_type in {"negative", "other_ip"}:
        return None if r.get("negative_pass") else "NEGATIVE_FAIL"
    if case_type == "feature_fp_control":
        return None if r.get("feature_fp_pass") else "FEATURE_FP"
    if case_type == "single" and (
        r.get("compliance_status") == "out_of_scope" or not r.get("in_library", True)
    ):
        return "IN_LIBRARY_FP"
    if case_type == "single" and not r.get("top1_correct"):
        return "TOP1_MISS"
    if case_type == "single" and r.get("top1_correct") and pred_composite and not expect_composite:
        return "COMPOSITE_FP"
    if expect_composite and pred_composite:
        return None
    if expect_composite and not pred_composite:
        return "COMPOSITE_FN"
    if case_type == "composite" and not expect_composite and pred_composite:
        return "COMPOSITE_FP"
    return None


def bucket_failures(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "TOP1_MISS": [],
        "COMPOSITE_FP": [],
        "COMPOSITE_FN": [],
        "NEGATIVE_FAIL": [],
        "IN_LIBRARY_FP": [],
        "FEATURE_FP": [],
        "ERROR": [],
    }
    for row in rows:
        key = failure_bucket(row)
        if key:
            buckets[key].append(row)
    return buckets


def format_failure_line(r: dict[str, Any]) -> str:
    if r.get("error"):
        return f"{r['image_path']}: {r['error']}"
    bits = [f"pred={r.get('pred_top1')}", f"expect={r.get('expected_character')}"]
    if r.get("case_type") in {"negative", "other_ip"}:
        bits.append(f"negative_pass={r.get('negative_pass')}")
        bits.append(f"in_library={r.get('in_library')}")
        bits.append(f"ood={r.get('ood_is_unknown')}")
        bits.append(f"feature_risk={r.get('feature_risk_status')}")
        bits.append(f"exceeded={r.get('exceeded_feature_count')}")
        bits.append(f"nearest={r.get('nearest_gallery_similarity')}")
        bits.append(f"score={r.get('top1_score')}")
    elif r.get("case_type") == "feature_fp_control":
        bits.append(f"feature_fp_pass={r.get('feature_fp_pass')}")
        bits.append(f"feature_risk={r.get('feature_risk_status')}")
        bits.append(f"exceeded={r.get('exceeded_feature_count')}")
        bits.append(f"risk={r.get('risk_level')}")
    elif r.get("case_type") == "single":
        bits.append(f"top1_ok={r.get('top1_correct')}")
        bits.append(f"in_library={r.get('in_library')}")
        bits.append(f"feature_risk={r.get('feature_risk_status')}")
        bits.append(f"risk={r.get('risk_level')}")
    bits.append(f"composite={r.get('pred_composite')} expect={r.get('expect_composite')}")
    if r.get("distinctive_feature_count") is not None:
        bits.append(f"dist_feat={r.get('distinctive_feature_count')}")
    return f"{r['image_path']}: " + ", ".join(bits)


def print_failure_buckets(buckets: dict[str, list[dict[str, Any]]]) -> None:
    # feature_first 下 IN_LIBRARY_FP 为次要/咨询指标，不计入主失败合计
    primary = ["TOP1_MISS", "COMPOSITE_FP", "COMPOSITE_FN", "NEGATIVE_FAIL", "FEATURE_FP", "ERROR"]
    advisory = ["IN_LIBRARY_FP"]
    primary_total = sum(len(buckets.get(k, [])) for k in primary)
    print(f"\n=== Primary failure buckets (total {primary_total}) ===")
    for key in primary:
        items = buckets.get(key) or []
        if not items:
            continue
        print(f"\n[{key}] {len(items)}")
        for r in items:
            print(f"  {format_failure_line(r)}")

    adv_items = buckets.get("IN_LIBRARY_FP") or []
    if adv_items:
        print(
            f"\n=== Advisory (not ship-blocking under feature_first) ===\n"
            f"[IN_LIBRARY_FP] {len(adv_items)} — OOD 误拒库内图；特征优先产品不作为主 KPI"
        )
        for r in adv_items[:8]:
            print(f"  {format_failure_line(r)}")
        if len(adv_items) > 8:
            print(f"  ... +{len(adv_items) - 8} more")


def print_summary(metrics: dict[str, Any], diff: dict[str, Any] | None = None) -> None:
    print("\n=== Regression Summary ===")
    print(f"Enabled: {metrics['enabled_rows']} / {metrics['total_rows']}")
    if metrics.get("top1_accuracy") is not None:
        print(f"Top1: {metrics['top1_accuracy']:.1%}")
    if metrics.get("top3_accuracy") is not None:
        print(f"Top3: {metrics['top3_accuracy']:.1%}")
    if metrics.get("mean_margin") is not None:
        print(f"Mean margin: {metrics['mean_margin']:.4f}")

    comp = metrics.get("composite", {})
    if comp.get("labeled_composite"):
        print(
            f"Composite — precision: {comp.get('precision')}, recall: {comp.get('recall')}, "
            f"FP: {comp.get('false_positive_on_non_composite')}, FN: {comp.get('false_negative')}"
        )

    neg = metrics.get("negative", {})
    if neg.get("total"):
        rate = neg.get("pass_rate")
        print(
            f"Negative (landscape) pass: {rate:.1%} "
            f"({neg.get('passed')}/{neg.get('total')}, false_alarms={neg.get('false_alarms')})"
            if rate is not None
            else "Negative: n/a"
        )

    oip = metrics.get("other_ip", {})
    if oip.get("total"):
        rate = oip.get("pass_rate")
        print(
            f"Other-IP pass: {rate:.1%} "
            f"({oip.get('passed')}/{oip.get('total')}, false_alarms={oip.get('false_alarms')})"
            if rate is not None
            else "Other-IP: n/a"
        )

    ffp = metrics.get("feature_fp_control", {})
    if ffp.get("total"):
        rate = ffp.get("pass_rate")
        print(
            f"Feature FP control: {rate:.1%} "
            f"({ffp.get('passed')}/{ffp.get('total')}, false_alarms={ffp.get('false_alarms')})"
            if rate is not None
            else "Feature FP control: n/a"
        )

    lib = metrics.get("in_library", {})
    if lib.get("single_total"):
        rate = lib.get("in_scope_rate")
        print(
            f"[advisory] In-library in_scope: {rate:.1%} "
            f"({lib.get('in_scope')}/{lib.get('single_total')}, "
            f"OOD_false_reject={lib.get('false_reject')}) — 非特征优先主 KPI"
            if rate is not None
            else "[advisory] In-library: n/a"
        )

    fr = metrics.get("feature_risk", {})
    if fr:
        print(
            f"Feature risk — high: {fr.get('high', 0)}, "
            f"medium: {fr.get('medium', 0)}, safe: {fr.get('safe', 0)}"
        )

    fb = metrics.get("failure_buckets", {})
    if fb:
        primary = (
            fb.get("TOP1_MISS", 0)
            + fb.get("COMPOSITE_FP", 0)
            + fb.get("COMPOSITE_FN", 0)
            + fb.get("NEGATIVE_FAIL", 0)
            + fb.get("FEATURE_FP", 0)
            + fb.get("ERROR", 0)
        )
        print(
            f"\nPrimary failures: {primary} | "
            f"TOP1_MISS={fb.get('TOP1_MISS', 0)} | "
            f"NEGATIVE_FAIL={fb.get('NEGATIVE_FAIL', 0)} | "
            f"FEATURE_FP={fb.get('FEATURE_FP', 0)} | "
            f"[advisory] IN_LIBRARY_FP={fb.get('IN_LIBRARY_FP', 0)}"
        )

    if diff:
        print("\n--- vs baseline ---")
        for k, v in diff.items():
            sign = "+" if isinstance(v, (int, float)) and v > 0 else ""
            print(f"  {k}: {sign}{v}")

    print("\nPer-character Top1:")
    for name, stats in metrics.get("per_character_top1", {}).items():
        print(f"  {name}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.0%})")


def eval_one(retriever: CharacterRetriever, row: dict[str, str]) -> dict[str, Any]:
    image_path = resolve_image_path(row["image_path"])
    if not image_path.exists():
        return {
            "image_path": row["image_path"],
            "enabled": parse_bool(row.get("enabled"), default=True),
            "error": f"missing: {image_path}",
        }

    result = retriever.detect(image_path)
    payload = retriever.to_dict(result, image_path=image_path)

    pred_top1 = payload["top_matches"][0]["character_name"] if payload.get("top_matches") else ""
    pred_top3 = {m["character_name"] for m in payload.get("top_matches", [])[:3]}
    visual_top = payload.get("visual_top_matches") or payload.get("top_matches") or []
    visual_top1 = visual_top[0]["character_name"] if visual_top else pred_top1

    expected = row.get("expected_character", "").strip()
    case_type = row.get("case_type", "single").strip() or "single"
    expect_composite = parse_bool(row.get("expect_composite"))

    top1_correct = case_type == "single" and expected and pred_top1 == expected
    top3_correct = case_type == "single" and expected and expected in pred_top3
    visual_top1_correct = case_type == "single" and expected and visual_top1 == expected

    pred_composite = bool(payload.get("composite_triggered"))
    implicated = {
        item["character_name"] for item in (payload.get("implicated_characters") or [])
    }
    expect_implicated = parse_implicated(row.get("expect_implicated"))
    implicated_jaccard = jaccard(implicated, expect_implicated)

    risk = payload.get("risk_level", "low")
    top1_score = float(payload["top_matches"][0]["similarity"]) if payload.get("top_matches") else 0.0
    ood = payload.get("ood") or {}
    in_library = payload.get("in_library", ood.get("in_library", True))
    compliance_status = payload.get("compliance_status", ood.get("compliance_status", "in_scope"))
    feature_risk_status = payload.get("feature_risk_status", "safe")
    exceeded_count = len(payload.get("exceeded_features") or [])
    negative_pass = False
    if case_type in {"negative", "other_ip"}:
        # 特征优先：库外用例通过 = 未触发独创特征报警（不再强制 OOD 拒识成功）
        screening_mode = payload.get("screening_mode", "character_first")
        if screening_mode == "feature_first":
            negative_pass = (
                risk == "low"
                and feature_risk_status in {"safe", "skipped", "selective_reject", None, ""}
                and (not pred_composite)
            )
        else:
            negative_pass = (
                bool(ood.get("is_unknown"))
                or not in_library
                or compliance_status == "out_of_scope"
            ) and (not pred_composite) and risk == "low"

    # near-OOD / 泛化图：不应向画师发出特征整改建议
    # selective_reject = 已放弃自动判定，计为未误报（precision-first）
    feature_fp_pass = False
    if case_type == "feature_fp_control":
        feature_fp_pass = risk == "low" and feature_risk_status in {
            "safe",
            "skipped",
            "selective_reject",
            None,
            "",
        }

    return {
        "image_path": row["image_path"],
        "expected_character": expected,
        "case_type": case_type,
        "expect_composite": expect_composite,
        "expect_implicated": sorted(expect_implicated),
        "enabled": parse_bool(row.get("enabled"), default=True),
        "needs_review": parse_bool(row.get("needs_review")),
        "notes": row.get("notes", ""),
        "pred_top1": pred_top1,
        "pred_top3": sorted(pred_top3),
        "visual_top1": visual_top1,
        "top1_correct": top1_correct,
        "top3_correct": top3_correct,
        "visual_top1_correct": visual_top1_correct,
        "confidence_margin": payload.get("confidence_margin"),
        "risk_level": risk,
        "top1_score": top1_score,
        "in_library": in_library,
        "compliance_status": compliance_status,
        "screening_mode": payload.get("screening_mode", "character_first"),
        "ood_is_unknown": bool(ood.get("is_unknown")),
        "nearest_gallery_similarity": ood.get("nearest_gallery_similarity"),
        "attribute_mismatch_count": ood.get("attribute_mismatch_count"),
        "pred_composite": pred_composite,
        "composite_mode": payload.get("composite_mode"),
        "distinctive_feature_count": payload.get("distinctive_feature_count", 0),
        "pred_implicated": sorted(implicated),
        "implicated_jaccard": implicated_jaccard,
        "negative_pass": negative_pass,
        "feature_fp_pass": feature_fp_pass,
        "composite_correct": pred_composite == expect_composite,
        "feature_risk_status": feature_risk_status,
        "exceeded_feature_count": exceeded_count,
        "core_exceeded_count": payload.get("core_exceeded_count", 0),
        "landmark_source": payload.get("landmark_source", "none"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Regression eval on eval/test_labels.csv")
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "eval" / "test_labels.csv")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON (default: artifacts/eval/runs/<timestamp>_<scheme>.json)",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Baseline JSON from a prior run for diff",
    )
    parser.add_argument(
        "--write-baseline",
        type=Path,
        default=None,
        help="Also copy result metrics to this baseline path",
    )
    parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="Evaluate rows with enabled=false (default: skip)",
    )
    parser.add_argument(
        "--failures-only",
        action="store_true",
        help="Print only failed cases",
    )
    parser.add_argument(
        "--case-type",
        type=str,
        default=None,
        help="Only evaluate this case_type (e.g. feature_fp_control, single, other_ip)",
    )
    args = parser.parse_args()

    if not args.labels.exists():
        raise FileNotFoundError(
            f"{args.labels} not found. Run: python scripts/bootstrap_test_labels.py --curated --force"
        )

    label_rows = read_labels(args.labels)
    if args.case_type:
        label_rows = [
            r for r in label_rows if (r.get("case_type") or "single").strip() == args.case_type
        ]
        if not label_rows:
            raise SystemExit(f"No rows with case_type={args.case_type!r}")
    retriever = CharacterRetriever(config=load_config(args.config), scheme=args.scheme)

    results: list[dict[str, Any]] = []
    for row in tqdm(label_rows, desc="Regression eval"):
        if not args.include_disabled and not parse_bool(row.get("enabled"), default=True):
            results.append(
                {
                    "image_path": row["image_path"],
                    "enabled": False,
                    "skipped": True,
                }
            )
            continue
        results.append(eval_one(retriever, row))

    active = [r for r in results if not r.get("skipped")]
    evaluated = [r for r in active if not r.get("error")]
    buckets = bucket_failures(active)
    metrics = summarize_rows(evaluated)
    metrics["failure_buckets"] = {k: len(v) for k, v in buckets.items() if v}
    failures = [r for bucket in buckets.values() for r in bucket]

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scheme": args.scheme,
        "labels_path": str(args.labels.relative_to(PROJECT_ROOT))
        if args.labels.is_relative_to(PROJECT_ROOT)
        else str(args.labels),
        "metrics": metrics,
        "failure_buckets": {k: [format_failure_line(r) for r in v] for k, v in buckets.items() if v},
        "results": results,
        "failures": failures,
    }

    diff = None
    if args.compare:
        if not args.compare.exists():
            raise FileNotFoundError(f"Baseline not found: {args.compare}")
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        diff = compare_metrics(metrics, baseline.get("metrics", baseline))
        report["baseline"] = str(args.compare)
        report["diff"] = diff

    if args.out is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = PROJECT_ROOT / "artifacts" / "eval" / "runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        args.out = out_dir / f"{ts}_{args.scheme}.json"
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)

    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.write_baseline:
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        baseline_payload = {
            "generated_at": report["generated_at"],
            "scheme": args.scheme,
            "metrics": metrics,
        }
        args.write_baseline.write_text(
            json.dumps(baseline_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Baseline written: {args.write_baseline}")

    print_summary(metrics, diff)
    print(f"\nSaved: {args.out}")
    print(f"Failures: {len(failures)}")

    if args.failures_only or failures:
        print_failure_buckets(buckets)


if __name__ == "__main__":
    main()
