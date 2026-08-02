"""Export per-image other_ip eval list + summary table from a regression JSON."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/runs/other_ip_reeval.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/paper_figures",
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        r
        for r in report.get("results", [])
        if not r.get("skipped")
        and not r.get("error")
        and r.get("case_type") in {"other_ip", "negative"}
    ]

    detail_path = args.out_dir / "table_other_ip_detail.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "image_path",
            "negative_pass",
            "risk_level",
            "feature_risk_status",
            "exceeded_feature_count",
            "ood_is_unknown",
            "in_library",
            "pred_top1",
            "top1_score",
            "nearest_gallery_similarity",
            "notes",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    total = len(rows)
    passed = sum(1 for r in rows if r.get("negative_pass"))
    false_alarms = total - passed
    summary = [
        "| Subset | N | Pass rate | False alarms |",
        "| --- | ---: | ---: | ---: |",
        f"| other_ip (far-OOD) | {total} | {passed / total if total else 0:.3f} | {false_alarms} |",
        "",
        f"Source: `{args.report.as_posix()}`",
        "",
        "Note: all `test_img/negative*` are labeled `other_ip` (no near-library set).",
        "",
        "### Failures",
    ]
    fails = [r for r in rows if not r.get("negative_pass")]
    if not fails:
        summary.append("(none)")
    else:
        for r in fails:
            summary.append(
                f"- `{r.get('image_path')}`: risk={r.get('risk_level')}, "
                f"feature={r.get('feature_risk_status')}, "
                f"exceeded={r.get('exceeded_feature_count')}, "
                f"ood={r.get('ood_is_unknown')}, top1={r.get('pred_top1')}"
            )

    md_path = args.out_dir / "table_other_ip.md"
    md_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"detail: {detail_path}")
    print(f"summary: {md_path}")
    print(f"other_ip N={total} pass={passed} false_alarms={false_alarms}")


if __name__ == "__main__":
    main()
