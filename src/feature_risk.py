from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.trigger_rules import (
    REGION_LABELS,
    CharacterRegionalProfile,
    RegionalHit,
    _evaluate_regional_hits,
)


@dataclass
class ExceededFeature:
    character_name: str
    character_id: int
    region: str
    similarity: float
    region_label: str


@dataclass
class FeatureRiskResult:
    """Risk from regional distinctive features — not global character similarity."""

    status: str  # safe | medium | high
    risk_level: str  # low | medium | high (API compat)
    reasons: list[str]
    exceeded_features: list[ExceededFeature] = field(default_factory=list)
    generic_only: bool = False
    primary_character: str | None = None
    combination_unique: bool = False
    hints: list[str] = field(default_factory=list)


def _per_character_region_counts(
    hits: list[RegionalHit],
) -> dict[str, dict[str, RegionalHit]]:
    grouped: dict[str, dict[str, RegionalHit]] = {}
    for hit in hits:
        grouped.setdefault(hit.character_name, {})[hit.region] = hit
    return grouped


def _to_exceeded(hit: RegionalHit) -> ExceededFeature:
    return ExceededFeature(
        character_name=hit.character_name,
        character_id=hit.character_id,
        region=hit.region,
        similarity=float(hit.similarity),
        region_label=REGION_LABELS.get(hit.region, hit.region),
    )


def evaluate_feature_risk(
    regional_profiles: list[CharacterRegionalProfile],
    config: dict[str, Any],
    character_hints: dict[str, Any] | None = None,
) -> FeatureRiskResult:
    """
    Feature-first infringement screening (not whole-character similarity).

    Flow:
      1. Generic-only hits → safe
      2. Zero distinctive over threshold → safe
      3. One distinctive hit → medium only if similarity ≥ single_hit_alarm_threshold
         (default: require very high single-region match; avoid other-IP FP)
      4. Two+ distinctive → high if combination maps uniquely to one character, else medium
    """
    cfg = config.get("feature_risk", {})
    empty = FeatureRiskResult(
        status="safe",
        risk_level="low",
        reasons=["No distinctive regional features above threshold were detected."],
        hints=["[No risk] No distinctive feature overlaps of concern; OK to publish as-is."],
    )
    if not cfg.get("enabled", True) or not regional_profiles:
        return empty

    all_hits, distinctive_hits, generic_hits = _evaluate_regional_hits(regional_profiles, cfg)

    high_floor = float(cfg.get("high_feature_similarity_floor", 0.85))
    # 单部位报警门槛：高于常规区域阈值；默认偏严（precision-first）
    single_hit_alarm = float(cfg.get("single_hit_alarm_threshold", 0.93))
    enable_single_hit = bool(cfg.get("enable_single_hit_alarm", False))
    min_distinctive_for_medium = int(cfg.get("min_distinctive_hits_for_medium", 2))
    strong_hits = [h for h in distinctive_hits if h.similarity >= high_floor]

    if not distinctive_hits and generic_hits:
        return FeatureRiskResult(
            status="safe",
            risk_level="low",
            reasons=[
                "Only generic lower-outfit/skirt region similarities were detected; "
                "filtered out — not distinctive-feature risk."
            ],
            generic_only=True,
            hints=[
                "[No risk · generic elements]",
                "Similarities concentrate in lower outfit and other generic regions; "
                "not a distinctive-expression overlap.",
            ],
        )

    if not distinctive_hits:
        return empty

    by_char = _per_character_region_counts(distinctive_hits)
    chars_with_hits = list(by_char.keys())
    max_regions_one_char = max(len(regions) for regions in by_char.values())
    primary_character = max(by_char, key=lambda name: len(by_char[name]))

    combination_unique = (
        max_regions_one_char >= 2
        and sum(1 for regions in by_char.values() if len(regions) >= 2) == 1
    )

    # 过滤：单部位弱命中不进入 exceeded；默认关闭单部位报警
    actionable: list[RegionalHit] = []
    if len(distinctive_hits) == 1 or (
        max_regions_one_char == 1 and len(distinctive_hits) < min_distinctive_for_medium
    ):
        if enable_single_hit:
            for h in distinctive_hits:
                if h.similarity >= single_hit_alarm:
                    actionable.append(h)
        if not actionable:
            best = max(distinctive_hits, key=lambda h: h.similarity)
            why = (
                f"Single-region alarm is off (enable_single_hit_alarm=false); "
                f"strongest hit {best.character_name}/{best.region}={best.similarity:.2f}."
                if not enable_single_hit
                else (
                    f"Only a weak single-region similarity was found "
                    f"({best.character_name}/{best.region}="
                    f"{best.similarity:.2f} < single-region alarm {single_hit_alarm:.2f})."
                )
            )
            return FeatureRiskResult(
                status="safe",
                risk_level="low",
                reasons=[why + " Does not constitute distinctive feature-combination risk."],
                exceeded_features=[],
                generic_only=False,
                primary_character=None,
                combination_unique=False,
                hints=[
                    "[No risk · single region insufficient]",
                    "No multi-region distinctive combination for one character; "
                    "original designs usually need no revision.",
                ],
            )
    else:
        actionable = list(distinctive_hits)

    exceeded = [_to_exceeded(h) for h in actionable]
    by_char = _per_character_region_counts(actionable)
    chars_with_hits = list(by_char.keys())
    max_regions_one_char = max(len(regions) for regions in by_char.values())
    primary_character = max(by_char, key=lambda name: len(by_char[name]))
    combination_unique = (
        max_regions_one_char >= 2
        and sum(1 for regions in by_char.values() if len(regions) >= 2) == 1
    )

    reasons: list[str] = []
    detail = "; ".join(
        f"{h.character_name}({h.region}={h.similarity:.2f})" for h in actionable[:8]
    )
    reasons.append(f"Distinctive regions over threshold: {detail}")

    hints_cfg = character_hints or {}

    if max_regions_one_char >= 2 and combination_unique:
        status = "high"
        risk_level = "high"
        reasons.append(
            f"Same character ({primary_character}) has {max_regions_one_char} distinctive "
            "regions over threshold at once; the feature combination uniquely points to that reference."
        )
        hints = _build_high_hints(exceeded, primary_character, hints_cfg, strong_hits)
    elif max_regions_one_char >= 2:
        # 同一角色多部位，但全局不唯一（其他角色也有命中）→ 仍给 medium，聚焦主角色
        status = "medium"
        risk_level = "medium"
        primary_hits = [h for h in actionable if h.character_name == primary_character]
        exceeded = [_to_exceeded(h) for h in primary_hits]
        reasons.append(
            f"Same character ({primary_character}) has {max_regions_one_char} regions over threshold; "
            "other characters have weaker hits — prioritize revising the primary character's regions."
        )
        hints = _build_medium_hints(exceeded, hints_cfg)
    elif len(actionable) == 1:
        status = "medium"
        risk_level = "medium"
        only = actionable[0]
        reasons.append(
            f"Strong single-region similarity ({only.character_name}/{only.region}={only.similarity:.2f} ≥ "
            f"{single_hit_alarm:.2f}); prioritize adjusting that region."
        )
        hints = _build_medium_hints(exceeded, hints_cfg)
    else:
        # 散落在多个角色上的单点命中 → 不构成「独创组合」，视为安全（降外 IP 误报）
        return FeatureRiskResult(
            status="safe",
            risk_level="low",
            reasons=[
                "Region hits are scattered across multiple characters with no character forming "
                "a ≥2-region combination; not a distinctive combination pointing to a single reference."
            ],
            exceeded_features=[],
            generic_only=False,
            primary_character=None,
            combination_unique=False,
            hints=[
                "[No risk · no distinctive combination]",
                "No multi-region combination pointing to a single character; "
                "other-IP / original designs usually need no in-library revisions.",
            ],
        )

    return FeatureRiskResult(
        status=status,
        risk_level=risk_level,
        reasons=reasons,
        exceeded_features=exceeded,
        generic_only=False,
        primary_character=primary_character if max_regions_one_char >= 1 else None,
        combination_unique=combination_unique,
        hints=hints,
    )


def _build_high_hints(
    exceeded: list[ExceededFeature],
    primary: str,
    hints_cfg: dict[str, Any],
    strong_hits: list[Any],
) -> list[str]:
    entry = hints_cfg.get(primary, {})
    display = entry.get("display_name", primary.replace("_", " "))
    region_text = ", ".join(e.region_label for e in exceeded if e.character_name == primary)
    lines = [
        f"[High risk · {display}]",
        f"Multiple distinctive identifying features over threshold at once ({region_text}); "
        "even unintentional overlap warrants substantial revision before commercial use.",
        "Quantified revision directions below (not legal advice):",
    ]
    for line in entry.get("high", entry.get("medium", []))[:3]:
        lines.append(f"- {line}")
    if strong_hits:
        strong_detail = ", ".join(
            f"{REGION_LABELS.get(h.region, h.region)}≥{h.similarity:.0%}"
            for h in strong_hits[:4]
        )
        lines.append(f"Regions over threshold: {strong_detail}")
    lines.append("Keep layered source files and revision history.")
    return lines


def _build_medium_hints(
    exceeded: list[ExceededFeature],
    hints_cfg: dict[str, Any],
) -> list[str]:
    lines = [
        "[Medium risk · single or non-unique combination features]",
        "Some distinctive regional similarities were detected, but not enough for multi-feature "
        "combination risk. Prioritize adjusting 1–2 of the following:",
    ]
    seen: set[str] = set()
    for feat in exceeded[:4]:
        if feat.character_name in seen:
            continue
        seen.add(feat.character_name)
        entry = hints_cfg.get(feat.character_name, {})
        display = entry.get("display_name", feat.character_name.replace("_", " "))
        medium = entry.get("medium", [])
        tip = medium[0] if medium else f"Adjust the structure or colors of {feat.region_label}."
        lines.append(
            f"- {display} ({feat.region_label} similar {feat.similarity:.0%}): {tip}"
        )
    lines.append("After revisions, re-upload to re-test.")
    return lines
