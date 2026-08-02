"""Relabel test_img/negative* as other_ip (far-OOD). No near-library / feature_fp_control."""
from __future__ import annotations

import csv
import shutil
from collections import Counter
from datetime import datetime
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIELDNAMES = [
    "image_path",
    "expected_character",
    "case_type",
    "expect_composite",
    "expect_implicated",
    "enabled",
    "needs_review",
    "label_source",
    "notes",
]


def main() -> None:
    labels = PROJECT_ROOT / "eval" / "test_labels.csv"
    backup = (
        PROJECT_ROOT
        / "eval"
        / f"test_labels.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    shutil.copy2(labels, backup)

    rows = [
        r
        for r in csv.DictReader(labels.open(encoding="utf-8-sig"))
        if (r.get("image_path") or "").strip()
    ]
    by_name: dict[str, dict[str, str]] = {}
    for r in rows:
        by_name[Path(r["image_path"]).name.lower()] = r

    neg_files = sorted(
        p
        for p in (PROJECT_ROOT / "test_img").iterdir()
        if p.is_file() and "negative" in p.name.lower()
    )

    relabeled = 0
    added = 0
    for path in neg_files:
        key = path.name.lower()
        rel = f"test_img/{path.name}"
        if key in by_name:
            r = by_name[key]
            if r.get("case_type") != "other_ip":
                relabeled += 1
            r["image_path"] = rel
            r["case_type"] = "other_ip"
            r["expected_character"] = "_none_"
            r["expect_composite"] = "FALSE"
            r["enabled"] = "TRUE"
            r["needs_review"] = "FALSE"
            r["label_source"] = r.get("label_source") or "manual"
            note = (r.get("notes") or "").strip()
            if (
                not note
                or "near_ood" in note.lower()
                or "feature_fp" in note.lower()
                or "provisional" in note.lower()
            ):
                r["notes"] = "other_ip_far_ood (not near-library)"
        else:
            rows.append(
                {
                    "image_path": rel,
                    "expected_character": "_none_",
                    "case_type": "other_ip",
                    "expect_composite": "FALSE",
                    "expect_implicated": "",
                    "enabled": "TRUE",
                    "needs_review": "FALSE",
                    "label_source": "manual",
                    "notes": "other_ip_far_ood (not near-library)",
                }
            )
            by_name[key] = rows[-1]
            added += 1

    for r in rows:
        if r.get("case_type") in {"feature_fp_control", "negative"}:
            r["case_type"] = "other_ip"
            r["expected_character"] = "_none_"
            relabeled += 1
            note = (r.get("notes") or "").strip()
            if not note or "near_ood" in note.lower() or "provisional" in note.lower():
                r["notes"] = "other_ip_far_ood (not near-library)"

    with labels.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in FIELDNAMES})

    counts = Counter(r["case_type"] for r in rows)
    print(f"backup: {backup}")
    print(f"relabeled: {relabeled} | added: {added}")
    print(f"case_type: {dict(counts)}")
    print(f"other_ip: {counts['other_ip']} | disk_negatives: {len(neg_files)}")


if __name__ == "__main__":
    main()
