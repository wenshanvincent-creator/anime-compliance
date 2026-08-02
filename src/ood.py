from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _profile_attrs(profile: dict[str, Any]) -> dict[str, str]:
    return profile.get("attribute_tags") or profile.get("typical_attributes") or {}


def _attribute_mismatch_count(
    top1_character: str,
    detected_attributes: Mapping[str, str] | None,
    tag_profiles: dict[str, Any],
) -> int:
    if not detected_attributes or top1_character not in tag_profiles:
        return 0
    from src.tag_profiles import fuzzy_attribute_match

    expected = _profile_attrs(tag_profiles[top1_character])
    count = 0
    for key, detected in detected_attributes.items():
        exp = expected.get(key, "")
        if exp and detected and not fuzzy_attribute_match(exp, detected):
            count += 1
    return count


def _probe_text_scores(
    encoder,
    image_vector: np.ndarray,
    tags: list[str],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for tag in tags:
        prompt = f"anime illustration, {tag.replace('_', ' ')}"
        text_vec = encoder.encode_text(prompt)
        scores[tag] = float(image_vector @ text_vec)
    return scores


def _distinctive_tag_peak(
    encoder,
    image_vector: np.ndarray,
    profile: dict[str, Any],
    top_n: int = 8,
) -> tuple[float, float, str | None]:
    tags = profile.get("distinctive_tags", [])[:top_n]
    if not tags:
        return 0.0, 0.0, None
    scored = _probe_text_scores(encoder, image_vector, tags)
    if not scored:
        return 0.0, 0.0, None
    best_tag = max(scored, key=scored.get)
    values = list(scored.values())
    return float(max(values)), float(sum(values) / len(values)), best_tag


def _character_conflict_reasons(
    top1_character: str,
    top1_score: float,
    detected_attributes: Mapping[str, str] | None,
    probe_scores: dict[str, float],
    cfg: dict[str, Any],
) -> list[str]:
    reasons: list[str] = []
    if top1_score < float(cfg.get("conflict_min_visual_score", 0.75)):
        return reasons

    hair_len = (detected_attributes or {}).get("hair_length", "")
    conflicts = cfg.get("character_conflicts", {})

    if top1_character == "hatsune_miku":
        twin = max(probe_scores.get("twintails", 0.0), probe_scores.get("twin braids", 0.0))
        long_h = max(
            probe_scores.get("very long hair", 0.0),
            probe_scores.get("long hair", 0.0),
        )
        vocaloid = probe_scores.get("vocaloid", 0.0)
        headset = max(probe_scores.get("headset", 0.0), probe_scores.get("headphones", 0.0))
        if long_h > twin + float(cfg.get("long_over_twin_margin", 0.015)):
            reasons.append(
                "Hair appears long straight / very long hair, not Miku's typical twintails structure."
            )
        if vocaloid < float(cfg.get("min_vocaloid_probe", 0.20)) and top1_score >= 0.82:
            reasons.append(
                "Missing VOCALOID / headset symbols typical of Miku; "
                "visual similarity may come from a generic teal-haired girl."
            )
        if headset < 0.18 and top1_score >= 0.88 and twin < long_h:
            reasons.append("Missing headset / headwear accessories typical of Miku.")
        if hair_len in {"very long hair", "long hair"} and "tail" not in hair_len:
            reasons.append(
                f"Detected hair length {hair_len}, inconsistent with Miku's typical twintails."
            )

    if top1_character == "patchouli_knowledge":
        katana = max(probe_scores.get("katana", 0.0), probe_scores.get("sword", 0.0))
        kimono = probe_scores.get("kimono", 0.0)
        mob = max(probe_scores.get("mob cap", 0.0), probe_scores.get("crescent", 0.0))
        wings = max(probe_scores.get("butterfly wings", 0.0), probe_scores.get("wings", 0.0))
        if wings >= float(cfg.get("wings_probe_threshold", 0.21)):
            return reasons
        if katana >= float(cfg.get("weapon_probe_threshold", 0.21)):
            reasons.append(
                "Detected katana / sword elements, inconsistent with Patchouli's typical indoor mage look."
            )
        if kimono >= float(cfg.get("kimono_probe_threshold", 0.21)) and mob < 0.18:
            reasons.append(
                "Strong kimono / samurai-attire signal, but missing Patchouli's typical mob cap / striped dress elements."
            )

    rule = conflicts.get(top1_character, {})
    for tag in rule.get("must_have_high", []):
        key = tag.replace("_", " ")
        if probe_scores.get(key, probe_scores.get(tag, 0.0)) < float(rule.get("min_tag_score", 0.20)):
            reasons.append(
                f"Missing text-visual evidence for {top1_character} key feature \"{tag}\"."
            )

    return reasons


def evaluate_ood(
    character_scores: np.ndarray,
    character_labels: list[str],
    nearest_gallery_similarity: float | None,
    config: dict[str, Any],
    detected_attributes: Mapping[str, str] | None = None,
    tag_profiles: dict[str, Any] | None = None,
    encoder=None,
    image_vector: np.ndarray | None = None,
    detected_flat: Mapping[str, float] | None = None,
    nearest_character_name: str | None = None,
    ood_classifier_result: dict[str, Any] | None = None,
    ood_binary_result: dict[str, Any] | None = None,
    ood_gallery_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Open-set rejection for images outside the 11-character monitoring library."""
    cfg = config.get("ood", {})
    if not cfg.get("enabled", True):
        return {
            "is_unknown": False,
            "in_library": True,
            "compliance_status": "in_scope",
            "reasons": [],
        }

    conservative = cfg.get("mode", "conservative") == "conservative"
    profiles = tag_profiles or {}
    order = np.argsort(character_scores)[::-1]
    top1_idx = int(order[0])
    top1_name = character_labels[top1_idx]
    top1_score = float(character_scores[top1_idx])
    top2_score = float(character_scores[order[1]]) if len(order) > 1 else 0.0
    top1_top2_margin = top1_score - top2_score
    mean_score = float(character_scores.mean())
    spread = top1_score - mean_score

    nearest = float(nearest_gallery_similarity) if nearest_gallery_similarity is not None else top1_score
    inflation = top1_score - nearest
    gallery_anchor_similarity = float(cfg.get("gallery_anchor_similarity", 0.975))
    gallery_anchored = (
        nearest_character_name is not None
        and nearest_character_name == top1_name
        and nearest >= gallery_anchor_similarity
    )

    min_nearest = float(cfg.get("min_nearest_gallery_similarity", 0.84))
    max_inflation = float(cfg.get("max_score_inflation", 0.10))
    min_margin = float(cfg.get("min_known_margin", 0.06))
    max_spread = float(cfg.get("max_top1_minus_mean", 0.055))
    min_known_score = float(cfg.get("min_known_score", 0.80))
    max_attr_mismatch = int(cfg.get("max_attribute_mismatch", 2))
    strict_attr_mismatch = int(cfg.get("strict_attr_mismatch_when_score_above", 1))
    strict_score_floor = float(cfg.get("strict_score_floor", 0.82))
    min_distinctive_peak = float(cfg.get("min_distinctive_tag_peak", 0.23))

    reasons: list[str] = []
    is_unknown = False

    ood_train = config.get("ood_training", {})
    if ood_train.get("enabled") and ood_classifier_result:
        ood_class = str(ood_train.get("class_name", "_ood"))
        threshold = float(ood_train.get("reject_threshold", 0.45))
        ood_score = float(ood_classifier_result.get("ood_score", 0.0))
        if ood_classifier_result.get("is_ood_class") or ood_score >= threshold:
            is_unknown = True
            reasons.append(
                f"Fine-tuned {ood_class} class score {ood_score:.3f} ≥ {threshold:.3f}; "
                "classified out-of-library (near-OOD training class)."
            )

    ood_bin_cfg = config.get("ood_binary", {})
    ood_binary_probability: float | None = None
    if ood_bin_cfg.get("enabled") and ood_binary_result:
        configured = ood_bin_cfg.get("reject_threshold")
        threshold = float(
            configured
            if configured is not None
            else ood_binary_result.get("reject_threshold", 0.5)
        )
        ood_binary_probability = float(ood_binary_result.get("ood_probability", 0.0))
        if ood_binary_probability >= threshold:
            is_unknown = True
            reasons.append(
                f"OOD binary head score {ood_binary_probability:.3f} ≥ {threshold:.3f}; "
                "classified out-of-library."
            )

    ood_gallery_cfg = config.get("ood_gallery", {})
    nearest_ood_similarity: float | None = None
    if ood_gallery_cfg.get("enabled") and ood_gallery_result:
        nearest_ood_similarity = float(ood_gallery_result.get("similarity", 0.0))
        gallery_floor = float(ood_gallery_cfg.get("reject_min_similarity", 0.82))
        gallery_margin = float(ood_gallery_cfg.get("reject_min_margin", 0.04))
        ood_margin = nearest_ood_similarity - nearest
        if nearest_ood_similarity >= gallery_floor and ood_margin >= gallery_margin:
            is_unknown = True
            ip_name = ood_gallery_result.get("ip_name", "unknown")
            reasons.append(
                f"Out-of-library gallery nearest neighbor {nearest_ood_similarity:.3f} "
                f"exceeds in-library by {ood_margin:.3f} "
                f"(≥ margin {gallery_margin:.3f}, IP={ip_name}); classified out-of-library."
            )

    probe_scores: dict[str, float] = dict(detected_flat or {})
    if encoder is not None and image_vector is not None:
        extra = cfg.get("extra_probes", [
            "twintails", "twin braids", "very long hair", "long hair",
            "vocaloid", "headset", "headphones",
            "katana", "sword", "kimono", "mob cap", "crescent",
            "butterfly wings", "wings", "striped dress",
        ])
        probe_scores.update(_probe_text_scores(encoder, image_vector, extra))

    attr_mismatch = _attribute_mismatch_count(top1_name, detected_attributes, profiles)
    structural_keys = cfg.get("conservative_structural_attrs", ["hair_length", "hair_color"])
    structural_mismatch = 0
    if detected_attributes and top1_name in profiles:
        from src.tag_profiles import fuzzy_attribute_match

        expected = _profile_attrs(profiles[top1_name])
        for key in structural_keys:
            detected = detected_attributes.get(key, "")
            exp = expected.get(key, "")
            if exp and detected and not fuzzy_attribute_match(exp, detected):
                structural_mismatch += 1

    if conservative and not gallery_anchored:
        struct_floor = float(cfg.get("conservative_structural_score_floor", 0.85))
        struct_min = int(cfg.get("conservative_structural_mismatch_min", 1))
        if structural_mismatch >= struct_min and top1_score >= struct_floor:
            is_unknown = True
            reasons.append(
                f"Top1 {top1_name} visual score {top1_score:.3f} is high, "
                f"but {structural_mismatch} structural attribute(s) (hair style/color) "
                "mismatch the in-library typical profile; classified as out-of-library generalized similarity."
            )
    elif not conservative:
        if attr_mismatch >= max_attr_mismatch:
            is_unknown = True
            reasons.append(
                f"Input attributes mismatch Top1 ({top1_name}) typical features on {attr_mismatch} item(s)."
            )
        elif top1_score >= strict_score_floor and attr_mismatch >= strict_attr_mismatch:
            is_unknown = True
            reasons.append(
                f"Visual score is high but attributes mismatch {top1_name} on at least "
                f"{attr_mismatch} item(s); classified out-of-library."
            )

    conflict_reasons = _character_conflict_reasons(
        top1_name, top1_score, detected_attributes, probe_scores, cfg
    )
    if gallery_anchored:
        # 单图锚定只抑制「软冲突」；双马尾/符号等硬性结构冲突仍保留
        hard_tokens = (
            "twintails",
            "VOCALOID",
            "headset",
            "kimono",
            "katana",
            "wings",
            "long straight",
            "long hair",
        )
        conflict_reasons = [r for r in conflict_reasons if any(t in r for t in hard_tokens)]
    if conflict_reasons:
        is_unknown = True
        reasons.extend(conflict_reasons)

    if (
        not gallery_anchored
        and nearest_character_name
        and nearest_character_name != top1_name
        and top1_score >= float(cfg.get("nearest_mismatch_min_top1", 0.82))
        and nearest >= float(cfg.get("nearest_mismatch_min_nearest", 0.84))
    ):
        is_unknown = True
        reasons.append(
            f"Top1 is {top1_name}, but nearest reference image belongs to {nearest_character_name} "
            f"(similarity {nearest:.3f}); aggregate score disagrees with single-image evidence; "
            "classified out-of-library."
        )

    distinctive_peak = 0.0
    distinctive_best: str | None = None
    if encoder is not None and image_vector is not None and top1_name in profiles:
        distinctive_peak, _, distinctive_best = _distinctive_tag_peak(
            encoder, image_vector, profiles[top1_name]
        )
        if (
            not conservative
            and top1_score >= min_known_score
            and distinctive_peak < min_distinctive_peak
        ):
            is_unknown = True
            reasons.append(
                f"Top1 visual score {top1_score:.3f} is high, but missing {top1_name} key tag evidence "
                f"(peak {distinctive_peak:.3f} < {min_distinctive_peak:.3f})."
            )

    other_ip_probes = cfg.get("other_ip_probes", []) if not conservative else []
    if (
        encoder is not None
        and image_vector is not None
        and other_ip_probes
        and top1_score >= strict_score_floor
    ):
        other_scores = _probe_text_scores(encoder, image_vector, other_ip_probes)
        if other_scores:
            other_peak = float(max(other_scores.values()))
            other_best = max(other_scores, key=other_scores.get)
            floor = float(cfg.get("other_ip_probe_floor", 0.24))
            ip_margin = float(cfg.get("other_ip_vs_distinctive_margin", 0.03))
            if other_peak >= floor and other_peak >= distinctive_peak - ip_margin:
                is_unknown = True
                reasons.append(
                    f"Generalized game/OC character signal \"{other_best}\" ({other_peak:.3f}) "
                    "approaches or exceeds in-library Top1 key tag evidence."
                )

    if (
        top1_name == "hatsune_miku"
        and top1_score >= float(cfg.get("miku_structural_score_floor", 0.88))
    ):
        twin = max(probe_scores.get("twintails", 0.0), probe_scores.get("twin braids", 0.0))
        long_h = max(
            probe_scores.get("very long hair", 0.0),
            probe_scores.get("long hair", 0.0),
        )
        vocaloid = probe_scores.get("vocaloid", 0.0)
        hair_len = (detected_attributes or {}).get("hair_length", "")
        twin_margin = float(cfg.get("long_over_twin_margin", 0.015))
        min_twin = float(cfg.get("min_twintails_probe", 0.22))
        min_vocaloid = float(cfg.get("min_vocaloid_probe", 0.20))
        long_hair_attr = hair_len in {"very long hair", "long hair"}
        structural_mismatch = long_h > twin + twin_margin or long_hair_attr
        weak_miku_evidence = twin < min_twin or vocaloid < min_vocaloid
        if structural_mismatch and weak_miku_evidence:
            is_unknown = True
            reasons.append(
                "Top1 is Miku but hair/symbol evidence does not match typical twintails VOCALOID look; "
                "classified as out-of-library teal-hair similarity."
            )
        elif (
            nearest >= float(cfg.get("miku_nearest_structural_floor", 0.93))
            and weak_miku_evidence
        ):
            is_unknown = True
            reasons.append(
                "Very close to in-library Miku references, but twintails/VOCALOID text-visual "
                "evidence is insufficient; classified as out-of-library teal-hair similarity."
            )

    if nearest < min_nearest:
        is_unknown = True
        reasons.append(
            f"Nearest in-library reference similarity {nearest:.3f} < {min_nearest:.3f}; "
            "classified out-of-library."
        )
    if not conservative:
        if inflation > max_inflation:
            is_unknown = True
            reasons.append(
                f"Character aggregate score is inflated vs nearest reference (gap {inflation:.3f})."
            )
        if top1_score >= min_known_score and spread < max_spread:
            is_unknown = True
            reasons.append(
                "Scores across the 11 characters are too flat; more like a generic anime image."
            )
        if top1_score >= min_known_score and top1_top2_margin < min_margin:
            is_unknown = True
            reasons.append(
                f"Top1–Top2 margin {top1_top2_margin:.3f} is too small to confirm an in-library character."
            )

    compliance_status = "out_of_scope" if is_unknown else "in_scope"
    risk = "low"
    if not is_unknown:
        if top1_score >= float(cfg.get("high_score", 0.82)):
            risk = "high"
        elif top1_score >= float(cfg.get("medium_score", 0.72)):
            risk = "medium"

    return {
        "is_unknown": is_unknown,
        "in_library": not is_unknown,
        "compliance_status": compliance_status,
        "top1_character": top1_name,
        "top1_score": round(top1_score, 4),
        "top2_score": round(top2_score, 4),
        "margin": round(top1_top2_margin, 4),
        "mean_score": round(mean_score, 4),
        "spread": round(spread, 4),
        "nearest_gallery_similarity": round(nearest, 4),
        "score_inflation": round(inflation, 4),
        "attribute_mismatch_count": attr_mismatch,
        "distinctive_tag_peak": round(distinctive_peak, 4),
        "distinctive_best_tag": distinctive_best,
        "risk_if_known": risk,
        "reasons": reasons,
        "detected_attributes": dict(detected_attributes or {}),
        "mode": cfg.get("mode", "conservative"),
        "gallery_anchored": gallery_anchored,
        "nearest_character_name": nearest_character_name,
        "ood_binary_probability": (
            round(ood_binary_probability, 4) if ood_binary_probability is not None else None
        ),
        "nearest_ood_similarity": (
            round(nearest_ood_similarity, 4) if nearest_ood_similarity is not None else None
        ),
        "nearest_ood_reference": ood_gallery_result,
        "ood_gallery_margin": (
            round(nearest_ood_similarity - nearest, 4)
            if nearest_ood_similarity is not None
            else None
        ),
    }
