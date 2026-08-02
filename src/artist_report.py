from __future__ import annotations

from typing import Any

from PIL import Image

from src.compliance_hints import build_in_scope_hints, build_out_of_scope_hints
from src.image_thumb import (
    draw_region_highlights,
    load_image_data_url,
    pil_to_data_url,
)
from src.trigger_rules import REGION_LABELS


def _display_name(character_name: str, character_hints: dict[str, Any]) -> str:
    entry = character_hints.get(character_name, {})
    return entry.get("display_name", character_name.replace("_", " "))


def _build_actions(
    *,
    in_library: bool,
    risk_level: str,
    character_name: str,
    character_hints: dict[str, Any],
    composite_triggered: bool,
    exceeded_features: list[dict[str, Any]],
    regional_hits: list[dict[str, Any]],
    feature_first: bool = False,
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    # 特征优先：即使 OOD 判库外，仍按部位命中生成行动卡
    if not in_library and not feature_first:
        return actions

    display = _display_name(character_name, character_hints)
    priority = "high" if risk_level == "high" else "medium" if risk_level == "medium" else "low"

    # 有部位超阈时优先用 exceeded；否则可附角色 hints（仅库内或特征优先且有命中）
    use_char_hints = in_library or (feature_first and bool(exceeded_features))
    if use_char_hints and risk_level in {"medium", "high"}:
        hint_lines = build_in_scope_hints(
            character_name,
            risk_level,
            character_hints,
            composite_triggered,
        )
        for line in hint_lines:
            if (
                line.startswith("【")
                or line.startswith("[")
                or line.startswith("未发现")
                or line.startswith("No multi-character")
                or line.startswith("建议保留")
                or line.startswith("Keep")
            ):
                continue
            if line.startswith("- "):
                actions.append(
                    {
                        "priority": priority,
                        "region": None,
                        "region_label_zh": None,
                        "text": line[2:],
                        "character_name": character_name,
                        "display_name": display,
                    }
                )

    seen: set[tuple[str, str]] = set()
    for feat in exceeded_features or []:
        key = (feat.get("character_name", ""), feat.get("region", ""))
        if key in seen:
            continue
        seen.add(key)
        region = feat.get("region", "")
        region_label = feat.get("region_label") or REGION_LABELS.get(region, region)
        char = feat.get("character_name", character_name)
        disp = _display_name(char, character_hints)
        sim = feat.get("similarity", 0.0)
        actions.append(
            {
                "priority": "high" if sim >= 0.82 else "medium",
                "region": region,
                "region_label_zh": region_label,
                "text": f"{region_label} similarity to \"{disp}\" reference is {sim:.0%}; prioritize adjusting this region.",
                "character_name": char,
                "display_name": disp,
                "similarity": sim,
            }
        )

    if not actions and regional_hits and (in_library or feature_first):
        top = sorted(regional_hits, key=lambda h: h.get("similarity", 0), reverse=True)[:2]
        for hit in top:
            if hit.get("is_generic"):
                continue
            region = hit.get("region", "")
            region_label = REGION_LABELS.get(region, region)
            char = hit.get("character_name", character_name)
            disp = _display_name(char, character_hints)
            sim = hit.get("similarity", 0.0)
            actions.append(
                {
                    "priority": "medium",
                    "region": region,
                    "region_label_zh": region_label,
                    "text": f"{region_label} is {sim:.0%} similar to \"{disp}\"; optional secondary adjustment reference.",
                    "character_name": char,
                    "display_name": disp,
                    "similarity": sim,
                }
            )
    return actions[:8]


def _build_region_evidence(
    exceeded_features: list[dict[str, Any]],
    regional_hits: list[dict[str, Any]],
    region_crops: dict[str, Image.Image] | None,
    character_hints: dict[str, Any],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_item(
        region: str,
        character_name: str,
        similarity: float,
        *,
        is_exceeded: bool,
    ) -> None:
        if region in seen:
            return
        seen.add(region)
        crop = (region_crops or {}).get(region)
        thumb = pil_to_data_url(crop, max_size=128) if crop is not None else None
        evidence.append(
            {
                "region": region,
                "region_label_zh": REGION_LABELS.get(region, region),
                "character_name": character_name,
                "display_name": _display_name(character_name, character_hints),
                "similarity": round(similarity, 4),
                "is_exceeded": is_exceeded,
                "thumbnail_b64": thumb,
            }
        )

    for feat in exceeded_features or []:
        add_item(
            feat.get("region", ""),
            feat.get("character_name", ""),
            float(feat.get("similarity", 0.0)),
            is_exceeded=True,
        )
    if not evidence:
        for hit in sorted(regional_hits or [], key=lambda h: h.get("similarity", 0), reverse=True):
            if hit.get("is_generic"):
                continue
            add_item(
                hit.get("region", ""),
                hit.get("character_name", ""),
                float(hit.get("similarity", 0.0)),
                is_exceeded=False,
            )
            if len(evidence) >= 5:
                break
    return evidence


def _selective_explanation(compliance_status: str, selective_reasons: list[str] | None) -> str | None:
    if compliance_status != "selective_reject":
        return None
    lines = [
        "The system abstained from an automatic risk decision for this result (precision-first).",
        "This does not mean the image is safe or infringing; please review manually or adjust and re-test.",
    ]
    for reason in selective_reasons or []:
        lines.append(reason)
    return "\n".join(lines)


def _summary_zh(
    *,
    in_library: bool,
    risk_level: str,
    compliance_status: str,
    top_character: str,
    top_similarity: float,
    display_name: str,
    ood: dict[str, Any] | None,
    feature_first: bool = False,
    exceeded_count: int = 0,
) -> str:
    if compliance_status == "selective_reject":
        if exceeded_count > 0:
            return (
                f"Regional similarity signals related to \"{display_name}\" were found, "
                "but automatic decision criteria were not met; "
                "no clear risk level was assigned — review regional evidence before deciding on revisions."
            )
        return (
            f"Signals related to \"{display_name}\" have insufficient confidence; "
            "no clear risk level was assigned — review manually before deciding on revisions."
        )
    risk_map = {"low": "low", "medium": "medium", "high": "high"}
    risk_text = risk_map.get(risk_level, risk_level)

    if feature_first:
        if exceeded_count > 0 or risk_level in {"medium", "high"}:
            base = (
                f"Distinctive regions/combinations similar to in-library \"{display_name}\" "
                f"were detected (risk {risk_text}). "
                "Prioritize adjusting the highlighted regions below; "
                "overall visual similarity is only an anchor reference."
            )
        else:
            base = (
                "No distinctive regional overlaps of concern were detected; feature risk is low. "
                "Original character designs can usually keep the current look; "
                "this tool does not judge character attribution for fanart."
            )
        if not in_library or (ood or {}).get("is_unknown"):
            base += (
                " (Note: character attribution was not reliably assigned in-library; "
                "this does not affect the feature tips above.)"
            )
        return base

    if not in_library or (ood or {}).get("is_unknown"):
        return (
            "This image did not reliably match any of the 11 monitored library characters; "
            "no library-specific revisions are required. "
            "To assess similarity to a specific in-library character, re-test with the matching reference art."
        )
    return (
        f"Overall similarity to in-library \"{display_name}\" is {top_similarity:.0%}; "
        f"regional distinctive-feature risk is {risk_text}. "
        "Prioritize adjusting the highlighted regions below and the related revision tips."
    )


def _build_soft_tips(
    *,
    risk_level: str,
    compliance_status: str,
    exceeded_features: list[dict[str, Any]],
    regional_hits: list[dict[str, Any]],
    character_hints: dict[str, Any],
    suppress_actions: bool,
) -> list[dict[str, Any]]:
    """参考相似部位（不抬 risk、非整改行动卡）。"""
    if risk_level in {"medium", "high"} and not suppress_actions:
        return []

    tips: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(region: str, character_name: str, similarity: float, *, note: str) -> None:
        key = (region, character_name)
        if not region or key in seen:
            return
        seen.add(key)
        tips.append(
            {
                "region": region,
                "region_label_zh": REGION_LABELS.get(region, region),
                "character_name": character_name,
                "display_name": _display_name(character_name, character_hints),
                "similarity": round(float(similarity), 4),
                "note_zh": note,
            }
        )

    # 被抑制的超阈部位 → 软提示
    for feat in exceeded_features or []:
        if len(tips) >= 5:
            break
        add(
            feat.get("region", ""),
            feat.get("character_name", ""),
            float(feat.get("similarity", 0.0)),
            note="Below automatic revision alert threshold; for reference only.",
        )

    # 次强部位命中
    for hit in sorted(regional_hits or [], key=lambda h: h.get("similarity", 0), reverse=True):
        if len(tips) >= 5:
            break
        if hit.get("is_generic"):
            continue
        sim = float(hit.get("similarity", 0.0))
        if sim < 0.78:
            continue
        add(
            hit.get("region", ""),
            hit.get("character_name", ""),
            sim,
            note="Reference similar region (below alert threshold).",
        )

    if compliance_status == "selective_reject" and tips:
        for tip in tips:
            tip["note_zh"] = (
                "Insufficient confidence; for manual review only — not a revision requirement."
            )
    return tips


def build_artist_report(
    *,
    result_payload: dict[str, Any],
    character_hints: dict[str, Any],
    region_crops: dict[str, Image.Image] | None = None,
    region_boxes: dict[str, tuple[int, int, int, int]] | None = None,
    query_image: Image.Image | None = None,
) -> dict[str, Any]:
    top = (result_payload.get("top_matches") or [{}])[0]
    top_name = top.get("character_name", "")
    top_sim = float(top.get("similarity", 0.0))
    display = _display_name(top_name, character_hints)
    in_library = bool(result_payload.get("in_library"))
    risk_level = result_payload.get("risk_level", "low")
    compliance_status = result_payload.get("compliance_status", "in_scope")
    ood = result_payload.get("ood") or {}
    exceeded = result_payload.get("exceeded_features") or []
    regional_hits = result_payload.get("regional_hits") or []
    composite_triggered = bool(result_payload.get("composite_triggered"))
    selective_reasons = result_payload.get("selective_reasons")
    feature_first = result_payload.get("screening_mode") == "feature_first"
    # 外 IP / 库外：selective 不展示整改卡（防误报）
    # 库内：即使 selective 仍展示参考行动卡（P1：恢复画师可用提示）
    suppress_actions = compliance_status == "selective_reject" and (
        not in_library or bool(ood.get("is_unknown"))
    )

    active_regions = [e.get("region") for e in exceeded if e.get("region")]
    if not active_regions:
        active_regions = [
            h.get("region")
            for h in sorted(regional_hits, key=lambda x: x.get("similarity", 0), reverse=True)[:3]
            if h.get("region")
        ]

    query_highlight_b64 = None
    if query_image is not None and region_boxes and active_regions and not suppress_actions:
        highlighted = draw_region_highlights(query_image, region_boxes, active_regions)
        query_highlight_b64 = pil_to_data_url(highlighted, max_size=320)
    elif query_image is not None:
        query_highlight_b64 = pil_to_data_url(query_image, max_size=320)

    nearest_ref = result_payload.get("nearest_reference") or {}
    ref_thumb = load_image_data_url(nearest_ref.get("image_path"), max_size=200)
    ood_ref = ood.get("nearest_ood_reference") or {}
    ood_thumb = load_image_data_url(ood_ref.get("image_path"), max_size=200)

    out_of_scope_lines: list[str] = []
    if (not in_library or ood.get("is_unknown")) and not feature_first:
        visual = (result_payload.get("visual_top_matches") or result_payload.get("top_matches") or [{}])[0]
        out_of_scope_lines = build_out_of_scope_hints(
            ood,
            visual.get("character_name", top_name),
            float(visual.get("similarity", top_sim)),
        )
    elif feature_first and (not in_library or ood.get("is_unknown")):
        from src.compliance_hints import build_ood_advisory_hints

        visual = (result_payload.get("visual_top_matches") or result_payload.get("top_matches") or [{}])[0]
        out_of_scope_lines = build_ood_advisory_hints(
            ood,
            visual.get("character_name", top_name),
            float(visual.get("similarity", top_sim)),
            has_feature_hits=bool(exceeded) and not suppress_actions,
        )

    actions: list[dict[str, Any]] = []
    if not suppress_actions:
        actions = _build_actions(
            in_library=in_library,
            risk_level=risk_level,
            character_name=top_name,
            character_hints=character_hints,
            composite_triggered=composite_triggered,
            exceeded_features=exceeded,
            regional_hits=regional_hits,
            feature_first=feature_first,
        )

    soft_tips = _build_soft_tips(
        risk_level=risk_level,
        compliance_status=compliance_status,
        exceeded_features=exceeded,
        regional_hits=regional_hits,
        character_hints=character_hints,
        suppress_actions=suppress_actions,
    )
    # 已有正式行动卡时，软提示只补差异部位，避免重复刷屏
    if actions:
        action_keys = {
            (a.get("region"), a.get("character_name"))
            for a in actions
            if a.get("region")
        }
        soft_tips = [
            t
            for t in soft_tips
            if (t.get("region"), t.get("character_name")) not in action_keys
        ][:3]

    return {
        "summary_zh": _summary_zh(
            in_library=in_library,
            risk_level=risk_level,
            compliance_status=compliance_status,
            top_character=top_name,
            top_similarity=top_sim,
            display_name=display,
            ood=ood,
            feature_first=feature_first,
            exceeded_count=0 if suppress_actions else len(exceeded),
        ),
        "selective_explanation": _selective_explanation(compliance_status, selective_reasons),
        "out_of_scope_guidance": out_of_scope_lines or None,
        "actions": actions,
        "soft_tips": soft_tips or None,
        "region_evidence": []
        if suppress_actions
        else _build_region_evidence(
            exceeded,
            regional_hits,
            region_crops,
            character_hints,
        ),
        "reference_gallery": {
            "character_name": nearest_ref.get("character_name"),
            "display_name": _display_name(nearest_ref.get("character_name", ""), character_hints)
            if nearest_ref.get("character_name")
            else None,
            "image_path": nearest_ref.get("image_path"),
            "similarity": nearest_ref.get("similarity"),
            "thumbnail_b64": ref_thumb,
        }
        if nearest_ref
        else None,
        "ood_reference": {
            "image_path": ood_ref.get("image_path"),
            "similarity": ood.get("nearest_ood_similarity"),
            "thumbnail_b64": ood_thumb,
        }
        if ood_ref.get("image_path") or ood_thumb
        else None,
        "query_highlight_b64": query_highlight_b64,
        "primary_display_name": display,
        "screening_mode": "feature_first" if feature_first else "character_first",
    }
