"""Build H1/H2 comparison tables from four ablation JSON reports."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HARD_FOCUS = {
    "alice_margatroid",
    "konpaku_youmu",
    "remilia_scarlet",
    "kochiya_sanae",
    "flandre_scarlet",
    "artoria_pendragon_(fate)",
    "izayoi_sakuya",
    "hakurei_reimu",
    "kirisame_marisa",
    "patchouli_knowledge",
    "hatsune_miku",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _m(report: dict[str, Any]) -> dict[str, Any]:
    return report.get("metrics", report)


def _risk_bucket(r: dict[str, Any]) -> str:
    s = (r.get("feature_risk_status") or "").lower()
    risk = (r.get("risk_level") or "").lower()
    if s in {"high", "medium"} or risk in {"high", "medium"}:
        return "alarm"
    if s == "selective_reject":
        return "selective"
    return "safe"


def hard_pair_stats(report: dict[str, Any]) -> dict[str, Any]:
    counts = {"n": 0, "alarm": 0, "selective": 0, "safe": 0, "top1_ok": 0}
    for r in report.get("results", []):
        if r.get("skipped") or r.get("error") or r.get("case_type") != "single":
            continue
        if r.get("expected_character") not in HARD_FOCUS:
            continue
        counts["n"] += 1
        counts[_risk_bucket(r)] += 1
        if r.get("top1_correct"):
            counts["top1_ok"] += 1
    n = max(counts["n"], 1)
    return {
        **counts,
        "alarm_rate": counts["alarm"] / n,
        "selective_rate": counts["selective"] / n,
        "safe_rate": counts["safe"] / n,
        "top1_rate": counts["top1_ok"] / n,
    }


def h1_row(name: str, report: dict[str, Any]) -> dict[str, Any]:
    m = _m(report)
    oip = m.get("other_ip", {})
    neg = m.get("negative", {})
    lib = m.get("in_library", {})
    ffp = m.get("feature_fp_control", {})
    return {
        "arm": name,
        "other_ip_n": oip.get("total"),
        "other_ip_pass_rate": oip.get("pass_rate"),
        "other_ip_false_alarms": oip.get("false_alarms"),
        "landscape_n": neg.get("total"),
        "landscape_pass_rate": neg.get("pass_rate"),
        "landscape_false_alarms": neg.get("false_alarms"),
        "feature_fp_n": ffp.get("total"),
        "feature_fp_false_alarms": ffp.get("false_alarms"),
        "in_library_n": lib.get("single_total"),
        "in_scope_rate": lib.get("in_scope_rate"),
        "false_reject": lib.get("false_reject"),
        "top1_accuracy": m.get("top1_accuracy"),
    }


def h2_row(name: str, report: dict[str, Any]) -> dict[str, Any]:
    hp = hard_pair_stats(report)
    return {
        "arm": name,
        "hard_pair_n": hp["n"],
        "alarm_rate": hp["alarm_rate"],
        "selective_rate": hp["selective_rate"],
        "safe_rate": hp["safe_rate"],
        "top1_rate": hp["top1_rate"],
        "alarm_count": hp["alarm"],
        "selective_count": hp["selective"],
        "safe_count": hp["safe"],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--feature-first", type=Path, required=True)
    p.add_argument("--character-first", type=Path, required=True)
    p.add_argument("--regional-only", type=Path, required=True)
    p.add_argument("--regional-forensic", type=Path, required=True)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/paper_figures",
    )
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ff = _load(args.feature_first)
    cf = _load(args.character_first)
    ro = _load(args.regional_only)
    rf = _load(args.regional_forensic)

    h1 = [h1_row("feature_first", ff), h1_row("character_first", cf)]
    h2 = [h2_row("regional_only", ro), h2_row("regional+forensic", rf)]
    _write_csv(args.out_dir / "table_h1_mode.csv", h1)
    _write_csv(args.out_dir / "table_h2_forensic.csv", h2)

    md = [
        "# H1 — feature_first vs character_first",
        "",
        "| Arm | other_ip pass | other_ip FA | landscape pass | landscape FA | feature_fp FA | in_scope | false_reject | Top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in h1:
        md.append(
            f"| {r['arm']} | {_fmt(r['other_ip_pass_rate'])} ({r['other_ip_n']}) | "
            f"{_fmt(r['other_ip_false_alarms'])} | {_fmt(r['landscape_pass_rate'])} ({r['landscape_n']}) | "
            f"{_fmt(r['landscape_false_alarms'])} | {_fmt(r['feature_fp_false_alarms'])} (n={r['feature_fp_n']}) | "
            f"{_fmt(r['in_scope_rate'])} | {_fmt(r['false_reject'])} | {_fmt(r['top1_accuracy'])} |"
        )
    md += [
        "",
        "Note: no near-library `feature_fp_control` set; landscapes use `case_type=negative`.",
        "",
        "# H2 — regional only vs + geometric late fusion (hard-pair singles)",
        "",
        "| Arm | N | alarm_rate | selective_rate | safe_rate | Top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in h2:
        md.append(
            f"| {r['arm']} | {r['hard_pair_n']} | {_fmt(r['alarm_rate'])} | "
            f"{_fmt(r['selective_rate'])} | {_fmt(r['safe_rate'])} | {_fmt(r['top1_rate'])} |"
        )
    md.append("")
    out = args.out_dir / "table_h1h2.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote {args.out_dir / 'table_h1_mode.csv'}")
    print(f"Wrote {args.out_dir / 'table_h2_forensic.csv'}")


if __name__ == "__main__":
    main()
