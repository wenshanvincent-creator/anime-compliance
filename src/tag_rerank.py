from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from src.encoder import ImageEncoder
from src.tag_profiles import ATTRIBUTE_GROUPS


def _clip_text_prompt(tag: str) -> str:
    return f"anime illustration, {tag}"


def detect_image_attributes(encoder: ImageEncoder, image: Image.Image) -> dict[str, Any]:
    if encoder.backend == "mobilenet":
        return {"groups": {}, "flat": {}}

    detected: dict[str, str] = {}
    flat_scores: dict[str, float] = {}

    for group, candidates in ATTRIBUTE_GROUPS.items():
        text_vectors = np.stack([encoder.encode_text(_clip_text_prompt(tag)) for tag in candidates])
        image_vector = encoder.encode_image(image)
        scores = text_vectors @ image_vector
        best_idx = int(np.argmax(scores))
        detected[group] = candidates[best_idx]
        for tag, score in zip(candidates, scores):
            flat_scores[tag] = float(score)

    return {
        "groups": detected,
        "flat": flat_scores,
    }


def score_characters_by_text(
    encoder: ImageEncoder,
    image: Image.Image,
    profiles: dict[str, Any],
    character_labels: list[str],
) -> np.ndarray:
    if encoder.backend == "mobilenet":
        return np.zeros(len(character_labels), dtype=np.float32)

    image_vector = encoder.encode_image(image)
    scores = np.zeros(len(character_labels), dtype=np.float32)
    for idx, name in enumerate(character_labels):
        profile = profiles.get(name)
        if not profile:
            continue
        text_vector = encoder.encode_text(profile["tag_prompt"])
        scores[idx] = float(text_vector @ image_vector)
    return scores


def score_characters_by_attributes(
    profiles: dict[str, Any],
    character_labels: list[str],
    detected_groups: dict[str, str],
) -> np.ndarray:
    from src.tag_profiles import attribute_consistency

    scores = np.zeros(len(character_labels), dtype=np.float32)
    for idx, name in enumerate(character_labels):
        profile = profiles.get(name, {})
        scores[idx] = attribute_consistency(profile, detected_groups)
    return scores


def combine_reranked_scores(
    visual: np.ndarray,
    text: np.ndarray,
    attribute: np.ndarray,
    weights: dict[str, float],
) -> np.ndarray:
    def norm(x: np.ndarray) -> np.ndarray:
        lo = float(x.min())
        hi = float(x.max())
        if hi - lo < 1e-6:
            return np.ones_like(x) * 0.5
        return (x - lo) / (hi - lo)

    v = norm(visual)
    t = norm(text)
    a = norm(attribute)
    wv = float(weights.get("visual", 0.45))
    wt = float(weights.get("text", 0.35))
    wa = float(weights.get("attribute", 0.20))
    total = wv + wt + wa
    return (wv * v + wt * t + wa * a) / total
