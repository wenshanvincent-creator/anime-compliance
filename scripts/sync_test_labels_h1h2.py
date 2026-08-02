"""Rebuild eval/test_labels.csv for H1/H2:
- keep in-library single/composite folders
- 30 landscape negatives -> case_type=negative
- 51 other_ip characters (one file per index if multi-ext) -> case_type=other_ip
- no feature_fp_control / near-library set
"""
from __future__ import annotations

import csv
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_IMG = PROJECT_ROOT / "test_img"
LABELS = PROJECT_ROOT / "eval" / "test_labels.csv"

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

EXT_PREF = {".png": 0, ".jpg": 1, ".jpeg": 2, ".webp": 3, ".bmp": 4}


def _pick_one(files: list[Path]) -> Path:
    return sorted(
        files,
        key=lambda p: (EXT_PREF.get(p.suffix.lower(), 99), -p.stat().st_size, p.name.lower()),
    )[0]


def _row(
    rel: str,
    expected: str,
    case_type: str,
    *,
    composite: bool = False,
    notes: str = "",
    source: str = "manual",
) -> dict[str, str]:
    return {
        "image_path": rel.replace("\\", "/"),
        "expected_character": expected,
        "case_type": case_type,
        "expect_composite": "TRUE" if composite else "FALSE",
        "expect_implicated": "",
        "enabled": "TRUE",
        "needs_review": "FALSE",
        "label_source": source,
        "notes": notes,
    }


def main() -> None:
    backup = LABELS.with_name(
        f"test_labels.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    if LABELS.exists():
        shutil.copy2(LABELS, backup)

    rows: list[dict[str, str]] = []

    # In-library character folders
    char_dirs = sorted(
        p for p in TEST_IMG.iterdir() if p.is_dir() and not p.name.startswith("_")
    )
    for d in char_dirs:
        imgs = sorted(
            p
            for p in d.iterdir()
            if p.is_file() and p.suffix.lower() in EXT_PREF
        )
        for p in imgs:
            rows.append(
                _row(
                    f"test_img/{d.name}/{p.name}",
                    d.name,
                    "single",
                    source="auto_folder",
                )
            )

    # Composites at test_img root
    for p in sorted(TEST_IMG.glob("composite*")):
        if p.is_file():
            rows.append(
                _row(
                    f"test_img/{p.name}",
                    "_none_",
                    "composite",
                    composite=True,
                    notes="composite_needs_implicated_review",
                    source="auto_folder",
                )
            )

    # Landscape negatives: negative (N).*
    neg_files = sorted(
        p
        for p in TEST_IMG.iterdir()
        if p.is_file() and re.match(r"(?i)^negative\s*\(\d+\)\.", p.name)
    )
    for p in neg_files:
        rows.append(
            _row(
                f"test_img/{p.name}",
                "_none_",
                "negative",
                notes="landscape_negative (far non-character)",
            )
        )

    # other_ip: one file per index
    by_num: dict[int, list[Path]] = defaultdict(list)
    for p in TEST_IMG.iterdir():
        if not p.is_file():
            continue
        m = re.match(r"(?i)^other_ip\s*\((\d+)\)\.", p.name)
        if not m:
            continue
        by_num[int(m.group(1))].append(p)

    for num in sorted(by_num):
        chosen = _pick_one(by_num[num])
        rows.append(
            _row(
                f"test_img/{chosen.name}",
                "_none_",
                "other_ip",
                notes="other_ip_character (far-OOD)",
            )
        )

    LABELS.parent.mkdir(parents=True, exist_ok=True)
    with LABELS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter

    ct = Counter(r["case_type"] for r in rows)
    print(f"backup: {backup if backup.exists() else 'n/a'}")
    print(f"total_rows: {len(rows)}")
    print(f"case_type: {dict(ct)}")
    print(f"other_ip_unique_indices: {len(by_num)} | files_on_disk_other_ip: {sum(len(v) for v in by_num.values())}")
    print(f"negative_landscapes: {len(neg_files)}")
    skipped = sum(len(v) - 1 for v in by_num.values() if len(v) > 1)
    print(f"other_ip_multi_ext_skipped: {skipped}")


if __name__ == "__main__":
    main()
