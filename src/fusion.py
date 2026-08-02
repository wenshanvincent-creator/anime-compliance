from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from src.encoder import ImageEncoder
from src.tag_profiles import ATTRIBUTE_GROUPS, fuzzy_attribute_match
from src.tag_rerank import detect_image_attributes, score_characters_by_text


def _clip_text_prompt(tag: str) -> str:
    return f"anime illustration, {tag}"


def reciprocal_rank_fusion(score_arrays: list[np.ndarray], k: int = 60) -> np.ndarray:
    n = len(score_arrays[0])
    fused = np.zeros(n, dtype=np.float32)
    for scores in score_arrays:
        order = np.argsort(scores)[::-1]
        for rank, idx in enumerate(order):
            fused[idx] += 1.0 / (k + rank + 1)
    return fused


def attribute_bonus_scores(
    visual: np.ndarray,
    profiles: dict[str, Any],
    character_labels: list[str],
    detected_groups: dict[str, str],
    match_bonus: float = 0.05,
    mismatch_penalty: float = 0.04,
) -> np.ndarray:
    final = visual.astype(np.float32).copy()
    for idx, name in enumerate(character_labels):
        profile = profiles.get(name, {})
        expected = profile.get("attribute_tags", {})
        for group, detected_tag in detected_groups.items():
            expected_tag = expected.get(group)
            if not expected_tag:
                continue
            if fuzzy_attribute_match(expected_tag, detected_tag):
                final[idx] += match_bonus
            else:
                final[idx] -= mismatch_penalty
    return final


def distinctive_text_bonus_scores(
    encoder: ImageEncoder,
    image: Image.Image,
    visual: np.ndarray,
    profiles: dict[str, Any],
    character_labels: list[str],
    text_bonus: float = 0.06,
) -> np.ndarray:
    if encoder.backend == "mobilenet":
        return visual.astype(np.float32).copy()

    image_vector = encoder.encode_image(image)
    final = visual.astype(np.float32).copy()
    for idx, name in enumerate(character_labels):
        profile = profiles.get(name, {})
        tags = profile.get("distinctive_tags", [])[:8]
        if not tags:
            continue
        prompt = f"anime illustration of {name.replace('_', ' ')}, " + ", ".join(tags)
        text_vector = encoder.encode_text(prompt)
        text_sim = float(text_vector @ image_vector)
        final[idx] += text_bonus * max(text_sim, 0.0)
    return final


def visual_gate_scores(
    visual: np.ndarray,
    profiles: dict[str, Any],
    character_labels: list[str],
    detected_groups: dict[str, str],
    gate_margin: float,
    match_bonus: float,
    mismatch_penalty: float,
) -> np.ndarray:
    order = np.argsort(visual)[::-1]
    margin = float(visual[order[0]] - visual[order[1]]) if len(order) > 1 else 1.0
    if margin >= gate_margin:
        return visual.astype(np.float32).copy()

    final = visual.astype(np.float32).copy()
    top_n = order[:5]
    for idx in top_n:
        name = character_labels[int(idx)]
        profile = profiles.get(name, {})
        expected = profile.get("attribute_tags", {})
        for group, detected_tag in detected_groups.items():
            expected_tag = expected.get(group)
            if not expected_tag:
                continue
            if fuzzy_attribute_match(expected_tag, detected_tag):
                final[idx] += match_bonus
            else:
                final[idx] -= mismatch_penalty
    return final


def fuse_scores(
    fusion: str,
    visual: np.ndarray,
    encoder: ImageEncoder,
    image: Image.Image,
    profiles: dict[str, Any],
    character_labels: list[str],
    detected_groups: dict[str, str],
    params: dict[str, Any],
) -> tuple[np.ndarray, str]:
    if fusion == "none":
        return visual.astype(np.float32).copy(), "visual_only"

    if fusion == "attr_bonus":
        return (
            attribute_bonus_scores(
                visual,
                profiles,
                character_labels,
                detected_groups,
                match_bonus=float(params.get("match_bonus", 0.05)),
                mismatch_penalty=float(params.get("mismatch_penalty", 0.04)),
            ),
            "attr_bonus",
        )

    if fusion == "distinctive_bonus":
        return (
            distinctive_text_bonus_scores(
                encoder,
                image,
                visual,
                profiles,
                character_labels,
                text_bonus=float(params.get("text_bonus", 0.06)),
            ),
            "distinctive_bonus",
        )

    if fusion == "visual_gate":
        return (
            visual_gate_scores(
                visual,
                profiles,
                character_labels,
                detected_groups,
                gate_margin=float(params.get("gate_margin", 0.025)),
                match_bonus=float(params.get("match_bonus", 0.06)),
                mismatch_penalty=float(params.get("mismatch_penalty", 0.05)),
            ),
            "visual_gate",
        )

    if fusion == "rrf":
        text_scores = score_characters_by_text(encoder, image, profiles, character_labels)
        from src.tag_rerank import score_characters_by_attributes

        attribute_scores = score_characters_by_attributes(profiles, character_labels, detected_groups)
        fused = reciprocal_rank_fusion(
            [visual, text_scores, attribute_scores],
            k=int(params.get("rrf_k", 60)),
        )
        return fused, "rrf"

    raise ValueError(f"Unknown fusion mode: {fusion}")
