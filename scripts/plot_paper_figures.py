"""Build paper table + figures from regression / OOD sweep JSON artifacts.

Outputs under artifacts/eval/paper_figures/:
  - table_negative_fp.md / .csv
  - fig_ood_binary_sweep.png
  - fig_ood_gallery_sweep.png
  - fig_feature_first_vs_character_first.png  (needs character-first run)
  - fig_regional_vs_forensic_hardpairs.png    (needs regional-only run)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def _metrics(report: dict[str, Any]) -> dict[str, Any]:
    return report.get("metrics", report)


def write_negative_table(
    feature_first_path: Path,
    out_dir: Path,
) -> Path:
    m = _metrics(_load(feature_first_path))
    neg = m.get("negative", {})
    neg_total = neg.get("total")
    neg_passed = neg.get("passed")
    rows = [
        {
            "subset": "other_ip",
            "n": neg_total,
            "pass_rate": neg.get("pass_rate"),
            "false_alarms": (
                None
                if neg_total in (None, 0) or neg_passed is None
                else int(neg_total) - int(neg_passed)
            ),
        },
        {
            "subset": "in_library_single",
            "n": m.get("in_library", {}).get("single_total"),
            "pass_rate": m.get("in_library", {}).get("in_scope_rate"),
            "false_alarms": m.get("in_library", {}).get("false_reject"),
        },
    ]

    csv_path = out_dir / "table_negative_fp.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subset", "n", "pass_rate", "false_alarms"])
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / "table_negative_fp.md"
    lines = [
        "| Subset | N | Pass rate | False alarms / false rejects |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        pr = r["pass_rate"]
        pr_s = "—" if pr is None else f"{float(pr):.3f}"
        fa = r["false_alarms"]
        fa_s = "—" if fa is None else str(fa)
        n = "—" if r["n"] is None else str(r["n"])
        lines.append(f"| {r['subset']} | {n} | {pr_s} | {fa_s} |")
    lines.append("")
    lines.append(f"Source: `{feature_first_path.as_posix()}`")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def plot_ood_binary_sweep(sweep_path: Path, out_path: Path) -> None:
    data = _load(sweep_path)
    sweep = data["sweep"]
    xs = [float(p["threshold"]) for p in sweep]
    false_rejects = [int(p["in_library_fp"]) for p in sweep]
    scope = [float(p["in_scope_rate"]) for p in sweep]
    best = data.get("best") or {}
    best_t = float(best["threshold"]) if best.get("threshold") is not None else None
    # Training-calibrated / config operating point (may lie outside a truncated sweep).
    prod_t = 0.71
    t_max = max(xs) if xs else 0.0
    t_min = min(xs) if xs else 0.0

    fig, ax1 = plt.subplots(figsize=(6.2, 3.8))
    ax1.plot(
        xs,
        false_rejects,
        color="#1f4e79",
        lw=2,
        label="In-library false rejects (OOD)",
    )
    ax1.set_xlabel("OOD binary reject threshold τ")
    ax1.set_ylabel("In-library false rejects (count)", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")

    # Prefer config τ when outside truncated sweep; avoid implying "edge = chosen".
    if best_t is not None and abs(best_t - t_max) < 1e-6 and prod_t > t_max:
        ax1.axvline(
            t_max,
            color="#999999",
            ls="--",
            lw=1,
            label=f"Sweep upper bound ({t_max:.2f})",
        )
        # Annotate production τ outside axis with text
        ax1.text(
            0.98,
            0.98,
            f"config τ={prod_t:.2f} (outside sweep)",
            transform=ax1.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#9b2226",
        )
    else:
        if best_t is not None and t_min <= best_t <= t_max:
            ax1.axvline(
                best_t,
                color="#666666",
                ls="--",
                lw=1,
                label=f"Sweep-selected τ={best_t:.2f}",
            )
        if t_min <= prod_t <= t_max:
            ax1.axvline(
                prod_t,
                color="#9b2226",
                ls=":",
                lw=1.2,
                label=f"Config τ={prod_t:.2f}",
            )

    ax2 = ax1.twinx()
    # Negative/other_ip pass was often a ceiling (1.0) on tiny old sets — omit by default.
    # Prefer in-scope rate as the complementary axis.
    ax2.plot(xs, scope, color="#2a9d8f", lw=2, label="In-scope rate (single)")
    oip_key = "other_ip_pass_rate" if "other_ip_pass_rate" in sweep[0] else None
    if oip_key:
        oip = [float(p[oip_key]) for p in sweep]
        if max(oip) - min(oip) > 1e-6:  # only plot if informative
            ax2.plot(
                xs,
                oip,
                color="#c45c26",
                lw=1.2,
                alpha=0.85,
                label="Other-IP OOD-reject pass",
            )
    ax2.set_ylabel("Rate", color="#333333")
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
    ax1.set_title("OOD binary head threshold sweep")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_ood_gallery_sweep(sweep_path: Path, out_path: Path) -> None:
    data = _load(sweep_path)
    sweep = data["sweep"]
    # gallery sweep may vary threshold and/or margin; plot by threshold at fixed margin if present
    margins = sorted({float(p.get("margin", 0.0)) for p in sweep})
    target_margin = 0.05 if 0.05 in margins else (margins[len(margins) // 2] if margins else 0.0)
    pts = [p for p in sweep if abs(float(p.get("margin", 0.0)) - target_margin) < 1e-9]
    if not pts:
        pts = sweep
    xs = [float(p["threshold"]) for p in pts]
    fp = [int(p["in_library_fp"]) for p in pts]
    neg = [float(p.get("negative_pass_rate", p.get("negative_pass", 0) / max(p.get("negative_total", 1), 1))) for p in pts]

    fig, ax1 = plt.subplots(figsize=(6.2, 3.8))
    ax1.plot(xs, fp, color="#1f4e79", lw=2, label="In-library FP")
    ax1.set_xlabel(f"OOD gallery min similarity (margin={target_margin:.2f})")
    ax1.set_ylabel("In-library FP count", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")

    ax2 = ax1.twinx()
    ax2.plot(xs, neg, color="#c45c26", lw=2, label="Negative pass rate")
    ax2.set_ylabel("Negative pass rate", color="#c45c26")
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
    ax1.set_title("OOD gallery threshold sweep")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _risk_bucket(status: str | None, risk: str | None) -> str:
    s = (status or "").lower()
    r = (risk or "").lower()
    if s in {"high", "medium"} or r in {"high", "medium"}:
        return "alarm"
    if s in {"selective_reject"}:
        return "selective"
    return "safe"


def summarize_mode(report: dict[str, Any]) -> dict[str, float]:
    m = _metrics(report)
    oip = m.get("other_ip", {})
    neg = m.get("negative", {})
    fp = m.get("feature_fp_control", {})
    lib = m.get("in_library", {})
    return {
        "other_ip_pass": float(oip.get("pass_rate") or 0.0),
        "other_ip_fa": float(oip.get("false_alarms") or 0.0),
        "other_ip_n": float(oip.get("total") or 0.0),
        "landscape_pass": float(neg.get("pass_rate") or 0.0),
        "landscape_fa": float(neg.get("false_alarms") or 0.0),
        "fp_pass": float(fp.get("pass_rate") or 0.0),
        "fp_alarms": float(fp.get("false_alarms") or 0.0),
        "fp_n": float(fp.get("total") or 0.0),
        "in_scope": float(lib.get("in_scope_rate") or 0.0),
        "false_reject": float(lib.get("false_reject") or 0.0),
        "top1": float(m.get("top1_accuracy") or 0.0),
    }


def plot_feature_first_vs_character_first(
    feature_first_path: Path,
    character_first_path: Path,
    out_path: Path,
) -> None:
    a = summarize_mode(_load(feature_first_path))
    b = summarize_mode(_load(character_first_path))
    # H1 primary: other_ip (+ landscape); feature_fp absent (n=0) — show landscape instead
    labels = [
        "Other-IP pass",
        "Landscape pass",
        "In-library in-scope",
        "Global Top-1",
    ]
    keys = ["other_ip_pass", "landscape_pass", "in_scope", "top1"]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    bars_a = ax.bar(
        x - width / 2, [a[k] for k in keys], width, label="Feature-first", color="#2a9d8f"
    )
    bars_b = ax.bar(
        x + width / 2, [b[k] for k in keys], width, label="Character-first", color="#1f4e79"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate")
    ax.set_title("H1: feature-first vs character-first")
    ax.legend(loc="lower right")
    # Annotate other_ip false alarms on first group
    ax.text(
        bars_a[0].get_x() + bars_a[0].get_width() / 2,
        min(a["other_ip_pass"] + 0.04, 1.08),
        f"FA={int(a['other_ip_fa'])}",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#2a9d8f",
    )
    ax.text(
        bars_b[0].get_x() + bars_b[0].get_width() / 2,
        min(b["other_ip_pass"] + 0.04, 1.08),
        f"FA={int(b['other_ip_fa'])}",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#1f4e79",
    )
    ax.text(
        0.01,
        1.02,
        f"feature_fp_control n={int(a['fp_n'])} (none); "
        f"false_reject FF/CF={int(a['false_reject'])}/{int(b['false_reject'])}",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        va="bottom",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    out_path.with_suffix(".txt").write_text(
        f"feature_first other_ip_fa={int(a['other_ip_fa'])} landscape_fa={int(a['landscape_fa'])}\n"
        f"character_first other_ip_fa={int(b['other_ip_fa'])} landscape_fa={int(b['landscape_fa'])}\n"
        f"feature_fp_n={int(a['fp_n'])}\n",
        encoding="utf-8",
    )


def plot_regional_vs_forensic(
    with_forensic_path: Path,
    regional_only_path: Path,
    out_path: Path,
) -> None:
    def collect(path: Path) -> dict[str, int]:
        report = _load(path)
        counts = {"alarm": 0, "selective": 0, "safe": 0, "top1_ok": 0, "n": 0}
        for r in report.get("results", []):
            if r.get("skipped") or r.get("error"):
                continue
            if r.get("case_type") != "single":
                continue
            exp = r.get("expected_character")
            if exp not in HARD_FOCUS:
                continue
            counts["n"] += 1
            if r.get("top1_correct"):
                counts["top1_ok"] += 1
            bucket = _risk_bucket(r.get("feature_risk_status"), r.get("risk_level"))
            counts[bucket] += 1
        return counts

    a = collect(with_forensic_path)  # full system
    b = collect(regional_only_path)
    labels = ["Alarm (med/high)", "Selective reject", "Safe/low", "Top-1 correct"]
    a_vals = [
        a["alarm"] / max(a["n"], 1),
        a["selective"] / max(a["n"], 1),
        a["safe"] / max(a["n"], 1),
        a["top1_ok"] / max(a["n"], 1),
    ]
    b_vals = [
        b["alarm"] / max(b["n"], 1),
        b["selective"] / max(b["n"], 1),
        b["safe"] / max(b["n"], 1),
        b["top1_ok"] / max(b["n"], 1),
    ]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - width / 2, b_vals, width, label="Regional only", color="#e9c46a")
    ax.bar(x + width / 2, a_vals, width, label="+ Geometric late fusion", color="#264653")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of hard-pair singles")
    ax.set_title(f"H2: regional only vs +forensic (hard-pair singles, n={a['n']})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-first",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/runs/h1_feature_first.json",
    )
    parser.add_argument(
        "--character-first",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/runs/h1_character_first.json",
    )
    parser.add_argument(
        "--regional-only",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/runs/h2_regional_only.json",
    )
    parser.add_argument(
        "--regional-forensic",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/runs/h2_regional_forensic.json",
    )
    parser.add_argument(
        "--ood-binary-sweep",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/ood_binary_threshold_sweep_v2.json",
    )
    parser.add_argument(
        "--ood-gallery-sweep",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/ood_gallery_threshold_sweep.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/eval/paper_figures",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )

    md = write_negative_table(args.feature_first, args.out_dir)
    print(f"Table: {md}")

    if args.ood_binary_sweep.exists():
        p = args.out_dir / "fig_ood_binary_sweep.png"
        plot_ood_binary_sweep(args.ood_binary_sweep, p)
        print(f"Fig: {p}")
    else:
        print(f"Skip OOD binary sweep (missing {args.ood_binary_sweep})")

    if args.ood_gallery_sweep.exists():
        p = args.out_dir / "fig_ood_gallery_sweep.png"
        plot_ood_gallery_sweep(args.ood_gallery_sweep, p)
        print(f"Fig: {p}")
    else:
        print(f"Skip OOD gallery sweep (missing {args.ood_gallery_sweep})")

    if args.character_first.exists() and args.feature_first.exists():
        p = args.out_dir / "fig_h1_feature_first_vs_character_first.png"
        plot_feature_first_vs_character_first(args.feature_first, args.character_first, p)
        print(f"Fig: {p}")
        # Keep legacy filename for older docs
        legacy = args.out_dir / "fig_feature_first_vs_character_first.png"
        legacy.write_bytes(p.read_bytes())
    else:
        print(f"Pending H1 JSONs → {args.feature_first} / {args.character_first}")

    forensic_src = (
        args.regional_forensic
        if args.regional_forensic.exists()
        else args.feature_first
    )
    if args.regional_only.exists() and forensic_src.exists():
        p = args.out_dir / "fig_h2_regional_vs_forensic_hardpairs.png"
        plot_regional_vs_forensic(forensic_src, args.regional_only, p)
        print(f"Fig: {p}")
        legacy = args.out_dir / "fig_regional_vs_forensic_hardpairs.png"
        legacy.write_bytes(p.read_bytes())
    else:
        print(f"Pending H2 JSONs → {args.regional_only}")

if __name__ == "__main__":
    main()
