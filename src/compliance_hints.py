from __future__ import annotations

from typing import Any


def build_out_of_scope_hints(
    ood: dict[str, Any],
    visual_top1_name: str,
    visual_top1_score: float,
) -> list[str]:
    """Legacy whole-character OOD guidance (used when feature_first is off)."""
    hints = [
        "[Out of screening scope · generally OK to publish as-is]",
        "This image did not reliably match any of the 11 monitored library characters; "
        "no library-specific revisions (e.g. Alice / Reimu / Miku) are required.",
        "Note: the system only screens similarity against in-library reference characters; "
        "other IPs (Genshin / Star Rail / OCs, etc.) are outside this compliance revision scope.",
    ]
    for reason in ood.get("reasons", []):
        hints.append(f"- {reason}")
    if visual_top1_score >= 0.72:
        display = visual_top1_name.replace("_", " ")
        hints.append(
            f"Reference: visually closest in-library \"{display}\" ({visual_top1_score:.3f}), "
            "but evidence is insufficient — treat as low-confidence noise; "
            "do not revise as that character."
        )
    hints.append(
        "For artists: to assess similarity to a specific in-library character, "
        "re-test with that character's fanart / standing art; "
        "original characters can keep the current design."
    )
    return hints


def build_ood_advisory_hints(
    ood: dict[str, Any],
    visual_top1_name: str,
    visual_top1_score: float,
    *,
    has_feature_hits: bool,
) -> list[str]:
    """Feature-first: OOD is advisory only; never replaces feature modification hints."""
    hints = [
        "[Advisory · character attribution] Visually not reliably assigned to any of the 11 "
        "monitored library characters; the following does not replace regional feature tips.",
    ]
    for reason in (ood.get("reasons") or [])[:3]:
        hints.append(f"- {reason}")
    display = visual_top1_name.replace("_", " ")
    hints.append(
        f"Nearest visual anchor: \"{display}\" ({visual_top1_score:.3f}), "
        "for feature comparison only — not an infringement finding."
    )
    if has_feature_hits:
        hints.append(
            "Distinctive regions/combinations overlapping library references were found: "
            "prioritize the regional tips below; for intentional doujin recreations, "
            "character-attribution notes may be ignored."
        )
    else:
        hints.append(
            "No distinctive regional overlaps of concern were found; "
            "original character designs can keep the current look."
        )
    return hints


def build_in_scope_hints(
    character_name: str,
    risk_level: str,
    character_hints: dict[str, Any],
    composite_triggered: bool,
) -> list[str]:
    hints: list[str] = []
    entry = character_hints.get(character_name, {})
    display = entry.get("display_name", character_name.replace("_", " "))

    if risk_level == "low":
        hints.append(
            f"[Low similarity · {display}] Overall similarity to this library character is low. "
            "No major changes needed; keeping the current hair/outfit structure is usually fine."
        )
        return hints

    if risk_level == "medium":
        hints.append(
            f"[Medium similarity · {display}] Recognizable similar elements found; "
            "adjusting 1–2 of the items below usually reduces risk clearly:"
        )
    else:
        hints.append(
            f"[High similarity · {display}] Close to the library reference; "
            "prioritize revising these key distinctive features:"
        )

    key = "high" if risk_level == "high" else "medium"
    for line in entry.get(key, entry.get("medium", []))[:3]:
        hints.append(f"- {line}")

    if not composite_triggered:
        hints.append(
            "No multi-character distinctive-feature stacking found; "
            "after revising the points above, re-upload to re-test."
        )
    return hints
