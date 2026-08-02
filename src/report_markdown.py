from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

DISCLAIMER_EN = (
    "This result is a visual-similarity assistive hint only; "
    "it is not legal advice or a determination of infringement."
)


def build_markdown_report(payload: dict[str, Any]) -> str:
    artist = payload.get("artist_report") or {}
    top = (payload.get("top_matches") or [{}])[0]
    lines = [
        "# Copyright Risk Screening Report",
        "",
        f"> Generated: {datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
        f"> Scheme: {payload.get('scheme', '—')}",
        f"> Input: {payload.get('source_filename') or payload.get('image', '—')}",
        "",
        "## Executive summary",
        "",
        artist.get("summary_zh") or "(no summary)",
        "",
        "| Item | Value |",
        "|------|-------|",
        f"| Risk level | {payload.get('risk_level', '—')} |",
        f"| Compliance status | {payload.get('compliance_status', '—')} |",
        f"| Primary character | {artist.get('primary_display_name') or top.get('character_name', '—')} |",
        f"| Composite triggered | {payload.get('composite_triggered', False)} |",
        "",
    ]

    if artist.get("selective_explanation"):
        lines.extend(
            [
                "## Selective reject notes",
                "",
                artist["selective_explanation"],
                "",
            ]
        )

    evidence = artist.get("region_evidence") or []
    if evidence:
        lines.extend(
            [
                "## Distinctive region features",
                "",
                "| Region | Character | Similarity | Exceeded |",
                "|--------|-----------|------------|----------|",
            ]
        )
        for item in evidence:
            exceeded = "yes" if item.get("is_exceeded") else "no"
            lines.append(
                f"| {item.get('region_label_zh', '—')} | {item.get('display_name', '—')} "
                f"| {item.get('similarity', 0):.3f} | {exceeded} |"
            )
        lines.append("")

    metrics = payload.get("forensic_metrics") or []
    shown = [m for m in metrics if m.get("value") is not None][:12]
    if shown:
        lines.extend(
            [
                "## Geometry metrics",
                "",
                "| Metric | Value | Reference | Status |",
                "|--------|-------|-----------|--------|",
            ]
        )
        for m in shown:
            status = "exceeded" if m.get("exceeded") else "ok"
            lines.append(
                f"| {m.get('name', m.get('region', '—'))} | {m.get('value', '—')} "
                f"| {m.get('reference_value', '—')} | {status} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Overall similarity (reference)",
            "",
            f"{top.get('similarity', 0):.3f} — reference only; not a standalone alert basis.",
            "",
        ]
    )

    actions = artist.get("actions") or []
    if actions:
        lines.extend(["## Revision suggestions", ""])
        for action in actions:
            pri = action.get("priority", "medium")
            text = action.get("text", "")
            region = action.get("region_label_zh")
            prefix = f"**[{pri}]**"
            if region:
                prefix += f" ({region})"
            lines.append(f"- {prefix} {text}")
        lines.append("")

    if artist.get("out_of_scope_guidance"):
        lines.extend(["## Out-of-library notes", ""])
        for line in artist["out_of_scope_guidance"]:
            lines.append(line)
        lines.append("")

    ood = payload.get("ood") or {}
    if ood:
        lines.extend(
            [
                "## OOD / out-of-library",
                "",
                f"- In-library: {ood.get('in_library')}",
                f"- is_unknown: {ood.get('is_unknown')}",
                f"- OOD binary probability: {ood.get('ood_binary_probability')}",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "**Disclaimer**",
            "",
            DISCLAIMER_EN,
        ]
    )
    return "\n".join(lines)
