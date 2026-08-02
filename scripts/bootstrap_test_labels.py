#!/usr/bin/env python3
"""Scan test_img and generate eval/test_labels.csv (auto + needs_review flags)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMAGE_EXTENSIONS, load_config
from src.inference_schemes import apply_scheme_to_config, get_scheme

CSV_FIELDS = [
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

COMPOSITE_RE = re.compile(r"composite", re.I)
NEGATIVE_RE = re.compile(r"negative", re.I)


def load_character_labels(artifacts_dir: Path) -> list[str]:
    path = artifacts_dir / "character_labels.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Build index first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_aliases() -> dict[str, str]:
    path = PROJECT_ROOT / "eval" / "folder_aliases.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_artifacts_dir(config_path: Path, scheme: str | None) -> Path:
    config = load_config(config_path)
    if scheme:
        config = apply_scheme_to_config(config, get_scheme(scheme))
    path = Path(config.get("artifacts_dir", "artifacts"))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def folder_to_character(folder: str, labels: set[str], aliases: dict[str, str]) -> str | None:
    key = folder.lower()
    if key in labels:
        return key
    if key in aliases and aliases[key] in labels:
        return aliases[key]
    for label in labels:
        if key == label.replace("_", "") or label.startswith(key + "_") or key in label:
            return label
    return None


def infer_case(filename: str, rel_posix: str) -> tuple[str, bool, bool]:
    """Return (case_type, expect_composite, needs_review)."""
    name = filename.lower()
    rel = rel_posix.lower()
    if NEGATIVE_RE.search(name) or "/negative/" in rel or rel.startswith("negative/"):
        return "negative", False, True
    if COMPOSITE_RE.search(name) or "/composite/" in rel or rel.startswith("composite/"):
        return "composite", True, True
    return "single", False, False


def collect_images(test_root: Path) -> list[Path]:
    return sorted(
        p for p in test_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def pick_samples(rows: list[dict[str, str]], per_char: int, composite_max: int, negative_max: int) -> list[dict[str, str]]:
    by_char: dict[str, list[dict[str, str]]] = {}
    composites: list[dict[str, str]] = []
    negatives: list[dict[str, str]] = []
    other: list[dict[str, str]] = []

    for row in rows:
        ct = row["case_type"]
        if ct == "composite":
            composites.append(row)
        elif ct == "negative":
            negatives.append(row)
        elif ct == "single" and row["expected_character"]:
            by_char.setdefault(row["expected_character"], []).append(row)
        else:
            other.append(row)

    selected: list[dict[str, str]] = []
    for char in sorted(by_char):
        selected.extend(by_char[char][:per_char])
    selected.extend(composites[:composite_max])
    selected.extend(negatives[:negative_max])
    selected.extend(other)

    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for row in selected:
        if row["image_path"] in seen:
            continue
        seen.add(row["image_path"])
        out.append(row)
    return sorted(out, key=lambda r: r["image_path"])


def build_rows(
    test_root: Path,
    labels: list[str],
    aliases: dict[str, str],
    *,
    curated_only: bool,
    per_char: int,
    composite_max: int,
    negative_max: int,
) -> list[dict[str, str]]:
    label_set = set(labels)
    rows: list[dict[str, str]] = []

    for image_path in collect_images(test_root):
        rel = image_path.relative_to(test_root).as_posix()
        parts = image_path.relative_to(test_root).parts
        folder = parts[0] if len(parts) > 1 else ""
        case_type, expect_composite, needs_review = infer_case(image_path.name, rel)

        expected = ""
        label_source = "auto_filename"
        notes = ""

        if case_type == "negative":
            expected = "_none_"
            notes = "负例：不应与任一参考角色高度相似；请确认后保留 enabled=true"
            needs_review = True
        elif case_type == "composite":
            if len(parts) > 1:
                maybe = folder_to_character(folder, label_set, aliases)
                if maybe:
                    expected = maybe
                    label_source = "auto_folder"
                    notes = "融合图：请填写 expect_implicated（分号分隔多角色）"
            if not expected and len(parts) == 1:
                notes = "根目录融合图：请填写 expected_character 与 expect_implicated"
            needs_review = True
        else:
            if len(parts) > 1:
                maybe = folder_to_character(folder, label_set, aliases)
                if maybe:
                    expected = maybe
                    label_source = "auto_folder"
                else:
                    needs_review = True
                    notes = f"文件夹 '{folder}' 未映射到 character_labels，请改文件夹名或编辑 aliases"
            else:
                stem = image_path.stem.lower()
                maybe = folder_to_character(stem, label_set, aliases)
                if maybe:
                    expected = maybe
                    label_source = "auto_filename"
                else:
                    for token in re.split(r"[_\-\s]+", stem):
                        maybe = folder_to_character(token, label_set, aliases)
                        if maybe:
                            expected = maybe
                            label_source = "auto_filename"
                            notes = f"从文件名 token '{token}' 推断"
                            break
                if not expected:
                    needs_review = True
                    notes = "根目录单图：请填写 expected_character"

        enabled = "true"
        if needs_review and not expected and case_type != "negative":
            enabled = "false"
        if case_type == "single" and not expected:
            enabled = "false"

        rows.append(
            {
                "image_path": f"test_img/{rel}",
                "expected_character": expected,
                "case_type": case_type,
                "expect_composite": "true" if expect_composite else "false",
                "expect_implicated": "",
                "enabled": enabled,
                "needs_review": "true" if needs_review else "false",
                "label_source": label_source,
                "notes": notes,
            }
        )

    if curated_only:
        rows = pick_samples(rows, per_char, composite_max, negative_max)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate eval/test_labels.csv from test_img/")
    parser.add_argument("--test-dir", type=Path, default=PROJECT_ROOT / "test_img")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "eval" / "test_labels.csv")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    parser.add_argument(
        "--curated",
        action="store_true",
        help="Keep ~N per character + composite + negative caps (for 11-char eval set)",
    )
    parser.add_argument("--per-char", type=int, default=5)
    parser.add_argument("--composite-max", type=int, default=5)
    parser.add_argument("--negative-max", type=int, default=3)
    parser.add_argument("--force", action="store_true", help="Overwrite existing CSV")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists. Use --force to overwrite.")

    if not args.test_dir.exists():
        raise FileNotFoundError(f"test_img not found: {args.test_dir}")

    artifacts_dir = resolve_artifacts_dir(args.config, args.scheme)
    labels = load_character_labels(artifacts_dir)
    aliases = load_aliases()

    rows = build_rows(
        args.test_dir,
        labels,
        aliases,
        curated_only=args.curated,
        per_char=args.per_char,
        composite_max=args.composite_max,
        negative_max=args.negative_max,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    enabled = sum(1 for r in rows if r["enabled"] == "true")
    review = sum(1 for r in rows if r["needs_review"] == "true")
    by_type: dict[str, int] = {}
    for r in rows:
        by_type[r["case_type"]] = by_type.get(r["case_type"], 0) + 1

    print(f"Wrote {len(rows)} rows -> {args.out}")
    print(f"  enabled={enabled}, needs_review={review}")
    print(f"  by case_type: {by_type}")
    if review:
        print("  Review rows where needs_review=true (especially composite expect_implicated).")


if __name__ == "__main__":
    main()
