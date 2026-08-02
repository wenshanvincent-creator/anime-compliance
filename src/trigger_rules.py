from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class GlobalMatch(Protocol):
    character_name: str
    character_id: int
    similarity: float
    visual_similarity: float | None


REGION_LABELS = {
    "face": "Face / jawline",
    "eyes": "Eyes / highlight",
    "hair": "Hair & accessories",
    "upper": "Upper outfit details",
    "lower": "Lower outfit / skirt (generic, downweighted)",
}


@dataclass
class RegionalHit:
    character_name: str
    character_id: int
    region: str
    similarity: float
    weighted_score: float
    is_high_value: bool
    is_generic: bool


@dataclass
class CharacterRegionalProfile:
    character_name: str
    character_id: int
    regions: dict[str, float] = field(default_factory=dict)


@dataclass
class CompositeTriggerResult:
    triggered: bool
    reasons: list[str]
    implicated_characters: list[CharacterRegionalProfile]
    regional_hits: list[RegionalHit]
    distinctive_hits: list[RegionalHit]
    generic_hits: list[RegionalHit]
    mode: str
    risk_level: str
    distinctive_feature_count: int


def _vis(m: GlobalMatch) -> float:
    return float(m.visual_similarity if m.visual_similarity is not None else m.similarity)


def _cfg_list(cfg: dict[str, Any], key: str, default: list[str]) -> list[str]:
    value = cfg.get(key, default)
    return list(value) if value else default


def _region_threshold(region: str, cfg: dict[str, Any]) -> float:
    thresholds = cfg.get("regional_thresholds", {})
    fallback = float(cfg.get("regional_similarity_floor", 0.72))
    return float(thresholds.get(region, fallback))


def _top1_gap(global_matches: list[GlobalMatch]) -> float:
    if len(global_matches) < 2:
        return 1.0
    return _vis(global_matches[0]) - _vis(global_matches[1])


def _top1_dominates(
    global_matches: list[GlobalMatch],
    margin: float,
    min_score: float,
) -> bool:
    if not global_matches:
        return False
    return _vis(global_matches[0]) >= min_score and _top1_gap(global_matches) >= margin


def _evaluate_regional_hits(
    regional_profiles: list[CharacterRegionalProfile],
    cfg: dict[str, Any],
) -> tuple[list[RegionalHit], list[RegionalHit], list[RegionalHit]]:
    high_value_regions = set(_cfg_list(cfg, "high_value_regions", ["hair", "upper", "face"]))
    generic_regions = set(_cfg_list(cfg, "generic_regions", ["lower"]))
    generic_weight = float(cfg.get("generic_region_weight", 0.3))

    all_hits: list[RegionalHit] = []
    distinctive: list[RegionalHit] = []
    generic: list[RegionalHit] = []

    for profile in regional_profiles:
        for region, score in profile.regions.items():
            threshold = _region_threshold(region, cfg)
            if score < threshold:
                continue

            is_high = region in high_value_regions
            is_generic = region in generic_regions
            weighted = score if is_high else score * generic_weight

            hit = RegionalHit(
                character_name=profile.character_name,
                character_id=profile.character_id,
                region=region,
                similarity=float(score),
                weighted_score=float(weighted),
                is_high_value=is_high,
                is_generic=is_generic,
            )
            all_hits.append(hit)
            if is_high:
                distinctive.append(hit)
            elif is_generic:
                generic.append(hit)
            else:
                distinctive.append(hit)

    return all_hits, distinctive, generic


def evaluate_composite_trigger(
    global_matches: list[GlobalMatch],
    regional_profiles: list[CharacterRegionalProfile],
    config: dict[str, Any],
) -> CompositeTriggerResult:
    cfg = config.get("composite_trigger", {})
    empty = CompositeTriggerResult(
        triggered=False,
        reasons=["Multiple distinctive expression features were not hit together; composite risk is not triggered."],
        implicated_characters=[],
        regional_hits=[],
        distinctive_hits=[],
        generic_hits=[],
        mode="none",
        risk_level="low",
        distinctive_feature_count=0,
    )
    if not cfg.get("enabled", True):
        return empty

    global_floor = float(cfg.get("global_similarity_floor", 0.82))
    dominance_margin = float(cfg.get("single_dominance_margin", 0.06))
    min_global_chars = int(cfg.get("min_characters", 2))
    min_distinctive_features = int(cfg.get("min_distinctive_features", 2))
    regional_min_distinctive = int(
        cfg.get("regional_min_distinctive_features", min_distinctive_features)
    )
    min_high_value_regions = int(cfg.get("min_high_value_regions", 1))
    min_chars_high_value = int(cfg.get("min_characters_with_high_value", 2))
    max_generic_only_chars = int(cfg.get("max_generic_only_characters", 1))
    high_risk_features = int(cfg.get("high_risk_distinctive_features", 3))
    allow_global_only_trigger = bool(cfg.get("allow_global_only_trigger", True))
    global_requires_distinctive = int(cfg.get("global_requires_distinctive_hits", 0))
    suppress_regional_when_top1_dominant = bool(
        cfg.get("suppress_regional_when_top1_dominant", True)
    )
    top1_suppress_margin = float(cfg.get("top1_suppress_margin", 0.05))
    top1_suppress_min_score = float(cfg.get("top1_suppress_min_score", 0.78))
    ambiguous_min_distinctive = int(cfg.get("ambiguous_min_distinctive", 1))
    regional_requires_top3_chars = int(cfg.get("regional_requires_top3_overlap", 2))

    all_hits, distinctive_hits, generic_hits = _evaluate_regional_hits(regional_profiles, cfg)
    distinctive_feature_count = len(distinctive_hits)

    chars_with_high_value = {h.character_name for h in distinctive_hits}
    high_value_region_types = {h.region for h in distinctive_hits}

    generic_only_chars: set[str] = set()
    for profile in regional_profiles:
        high_hits = [h for h in distinctive_hits if h.character_name == profile.character_name]
        generic_hits_for_char = [h for h in generic_hits if h.character_name == profile.character_name]
        if generic_hits_for_char and not high_hits:
            generic_only_chars.add(profile.character_name)

    global_multi_candidate = False
    reasons: list[str] = []
    global_hits = [m for m in global_matches if _vis(m) >= global_floor]
    if len(global_hits) >= min_global_chars and len(global_matches) >= 2:
        top_gap = _vis(global_matches[0]) - _vis(global_matches[1])
        if top_gap < dominance_margin:
            global_multi_candidate = True
            reasons.append(
                f"Globally ambiguous: Top{min_global_chars}+ characters all ≥ {global_floor:.2f}, "
                f"Top1–Top2 gap {top_gap:.3f} < {dominance_margin:.3f}"
            )

    regional_multi_candidate = (
        distinctive_feature_count >= regional_min_distinctive
        and len(high_value_region_types) >= min_high_value_regions
        and len(chars_with_high_value) >= min_chars_high_value
        and len(generic_only_chars) <= max_generic_only_chars
    )

    top1_dominant = _top1_dominates(
        global_matches,
        top1_suppress_margin,
        top1_suppress_min_score,
    )
    top3_names = {m.character_name for m in global_matches[:3]}
    top3_overlap = len(chars_with_high_value & top3_names)

    regional_multi = regional_multi_candidate
    if regional_multi and suppress_regional_when_top1_dominant and top1_dominant:
        regional_multi = False
        reasons.append(
            f"Top1 leads globally (margin={_top1_gap(global_matches):.3f}); "
            "cross-character regional similarities treated as noise; composite not triggered."
        )
    elif regional_multi and regional_requires_top3_chars > 0:
        if top3_overlap < regional_requires_top3_chars:
            regional_multi = False
            reasons.append(
                f"Regional hit characters overlap too little with global Top3 "
                f"({top3_overlap} < {regional_requires_top3_chars})."
            )

    ambiguous_regional = (
        global_multi_candidate
        and distinctive_feature_count >= ambiguous_min_distinctive
        and len(chars_with_high_value) >= min_chars_high_value
        and not top1_dominant
    )
    if ambiguous_regional and not regional_multi:
        regional_multi = True
        reasons.append(
            f"Globally ambiguous + regional hits across {len(chars_with_high_value)} characters; "
            "composite triggered (relaxed path)."
        )

    global_multi = global_multi_candidate
    if global_multi_candidate and global_requires_distinctive > 0:
        global_multi = distinctive_feature_count >= global_requires_distinctive
        if global_multi_candidate and not global_multi:
            reasons.append(
                f"Globally close but composite not triggered: distinctive regional hits "
                f"{distinctive_feature_count} < required {global_requires_distinctive}"
            )
    if global_multi_candidate and not allow_global_only_trigger and not regional_multi:
        global_multi = False
        if global_multi_candidate:
            reasons.append(
                "Global ambiguity noted, but allow_global_only_trigger=false; "
                "requires distinctive regional confirmation"
            )

    if distinctive_hits:
        detail = "; ".join(
            f"{h.character_name}({h.region}={h.similarity:.2f})" for h in distinctive_hits[:6]
        )
        reasons.append(f"Distinctive region hits (generic lower outfit filtered): {detail}")
    if generic_hits and not regional_multi:
        reasons.append(
            f"Detected {len(generic_hits)} lower-outfit/generic region similarities; "
            "downweighted and not counted toward composite trigger."
        )

    triggered = global_multi or regional_multi
    mode = "none"
    if global_multi and regional_multi:
        mode = "both"
    elif regional_multi:
        mode = "regional_multi"
    elif global_multi:
        mode = "global_multi"

    risk_level = "low"
    if triggered:
        if mode == "both" or distinctive_feature_count >= high_risk_features:
            risk_level = "high"
        else:
            risk_level = "medium"

    implicated_map: dict[str, CharacterRegionalProfile] = {}
    for hit in distinctive_hits:
        if hit.character_name not in implicated_map:
            implicated_map[hit.character_name] = CharacterRegionalProfile(
                character_name=hit.character_name,
                character_id=hit.character_id,
                regions={},
            )
        implicated_map[hit.character_name].regions[hit.region] = hit.similarity

    if global_multi:
        for match in global_hits[: min_global_chars + 1]:
            if match.character_name in implicated_map:
                continue
            implicated_map[match.character_name] = CharacterRegionalProfile(
                character_name=match.character_name,
                character_id=match.character_id,
                regions={"global": _vis(match)},
            )

    implicated = list(implicated_map.values()) if triggered else []

    if not triggered:
        reasons = [
            "Multiple distinctive expression features were not hit together "
            f"(need at least {min_distinctive_features} hair/upper/face (etc.) regions over threshold "
            f"across ≥{min_chars_high_value} characters; pure lower-outfit similarity filtered)."
        ]
        if distinctive_hits:
            detail = "; ".join(
                f"{h.character_name}({h.region}={h.similarity:.2f})" for h in distinctive_hits[:3]
            )
            reasons.append(
                f"Note: single distinctive region similarity (below composite threshold) → {detail}"
            )

    return CompositeTriggerResult(
        triggered=triggered,
        reasons=reasons,
        implicated_characters=implicated,
        regional_hits=all_hits,
        distinctive_hits=distinctive_hits,
        generic_hits=generic_hits,
        mode=mode,
        risk_level=risk_level,
        distinctive_feature_count=distinctive_feature_count,
    )


def build_composite_hints(
    trigger: CompositeTriggerResult,
    character_hints: dict[str, Any],
) -> list[str]:
    if not trigger.triggered:
        return trigger.reasons

    hints = [
        "[Distinctive expression similarity screening] This is not an infringement or legal determination; for reference only.",
        *trigger.reasons,
        "Multiple distinctive expressions appear similar; consider substantially revising these regions before commercial release:",
    ]
    for profile in trigger.implicated_characters[:4]:
        entry = character_hints.get(profile.character_name, {})
        display = entry.get("display_name", profile.character_name)
        region_keys = [r for r in profile.regions if r != "global"]
        if region_keys:
            region_text = ", ".join(REGION_LABELS.get(r, r) for r in region_keys)
            hints.append(f"- {display}: similar regions → {region_text}")
        elif "global" in profile.regions:
            hints.append(f"- {display}: overall visual proximity (globally ambiguous)")
        medium = entry.get("medium", [])
        if medium:
            hints.append(f"  Revision tip: {medium[0]}")
    hints.append("Keep layered source files and revision history for later self-check or communication.")
    return hints
