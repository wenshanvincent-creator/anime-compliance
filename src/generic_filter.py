from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class GenericFilterResult:
    passed: bool
    generic_only: bool
    reasons: list[str] = field(default_factory=list)
    probe_scores: dict[str, float] = field(default_factory=dict)


def _probe(encoder, image: Image.Image, prompts: list[str]) -> dict[str, float]:
    vector = encoder.encode_image(image)
    scores: dict[str, float] = {}
    for prompt in prompts:
        text = f"anime illustration, {prompt}"
        scores[prompt] = float(encoder.encode_text(text) @ vector)
    return scores


def evaluate_generic_filter(
    encoder,
    image: Image.Image,
    config: dict[str, Any],
) -> GenericFilterResult:
    """Filter theme/generic elements before distinctive feature scoring."""
    cfg = config.get("generic_filter", {})
    if not cfg.get("enabled", True):
        return GenericFilterResult(passed=True, generic_only=False)

    theme_probes = cfg.get(
        "theme_probes",
        [
            "school uniform",
            "plain long hair",
            "sword weapon",
            "kimono dress",
            "fantasy adventure theme",
        ],
    )
    generic_probes = cfg.get(
        "generic_element_probes",
        [
            "generic anime girl",
            "common hairstyle",
            "standard school outfit",
            "simple skirt",
        ],
    )
    distinctive_probes = cfg.get(
        "distinctive_contrast_probes",
        [
            "unique character design",
            "distinctive costume details",
            "recognizable character symbols",
        ],
    )

    theme_scores = _probe(encoder, image, theme_probes)
    generic_scores = _probe(encoder, image, generic_probes)
    distinctive_scores = _probe(encoder, image, distinctive_probes)

    theme_peak = max(theme_scores.values()) if theme_scores else 0.0
    generic_peak = max(generic_scores.values()) if generic_scores else 0.0
    distinctive_peak = max(distinctive_scores.values()) if distinctive_scores else 0.0

    theme_floor = float(cfg.get("theme_probe_floor", 0.26))
    generic_floor = float(cfg.get("generic_probe_floor", 0.24))
    distinctive_margin = float(cfg.get("distinctive_margin", 0.02))

    all_scores = {**theme_scores, **generic_scores, **distinctive_scores}
    reasons: list[str] = []

    generic_only = (
        generic_peak >= generic_floor
        and theme_peak >= theme_floor
        and distinctive_peak < generic_peak - distinctive_margin
    )

    if generic_only:
        reasons.append(
            "Theme/generic element similarity detected (school uniforms, common hairstyles, "
            "generic weapon types, etc.) without character-distinctive symbols; "
            "does not constitute distinctive-expression overlap."
        )

    return GenericFilterResult(
        passed=not generic_only,
        generic_only=generic_only,
        reasons=reasons,
        probe_scores=all_scores,
    )
