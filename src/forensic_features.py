from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from src.anime_landmarks import AnimeLandmarkDetector, geometry_to_metrics
from src.feature_risk import ExceededFeature, FeatureRiskResult, evaluate_feature_risk
from src.forensic_compare import exceeded_by_delta, modification_hint
from src.generic_filter import GenericFilterResult, evaluate_generic_filter
from src.geometry_metrics import extract_phase2_geometry, phase2_to_metric_dict
from src.trigger_rules import CharacterRegionalProfile


@dataclass
class ForensicMetric:
    name: str
    category: str
    region: str
    value: float | None
    reference_value: float | None
    delta: float | None
    risk_threshold: float | None
    safe_threshold: float | None
    exceeded: bool
    is_core: bool
    character_name: str | None
    coords: dict[str, Any] = field(default_factory=dict)
    unit: str = ""
    compare_mode: str = "delta_le"
    modification_hint: str = ""


@dataclass
class ForensicScreeningResult:
    status: str
    risk_level: str
    reasons: list[str]
    hints: list[str]
    exceeded_features: list[ExceededFeature]
    forensic_metrics: list[ForensicMetric]
    generic_filter: GenericFilterResult | None
    regional: FeatureRiskResult
    core_exceeded_count: int
    combination_unique: bool
    primary_character: str | None
    landmark_source: str = "none"


METRIC_SPECS: dict[str, dict[str, Any]] = {
    "tear_mole_y_px": {
        "category": "core_identity",
        "region": "face",
        "is_core": True,
        "compare": "delta_le",
        "unit": "px",
        "judicial_risk_delta": 5.0,
        "judicial_safe_delta": 8.0,
        "optional": True,
    },
    "eye_highlight_angle_deg": {
        "category": "core_identity",
        "region": "eyes",
        "is_core": True,
        "compare": "delta_le",
        "unit": "deg",
        "judicial_risk_delta": 12.0,
        "judicial_safe_delta": 15.0,
    },
    "jaw_curvature": {
        "category": "core_identity",
        "region": "face",
        "is_core": True,
        "compare": "delta_le",
        "unit": "curvature",
        "judicial_risk_delta": 0.05,
        "judicial_safe_delta": 0.08,
    },
    "inter_eye_tilt_deg": {
        "category": "core_identity",
        "region": "eyes",
        "is_core": False,
        "compare": "delta_le",
        "unit": "deg",
        "judicial_risk_delta": 6.0,
        "judicial_safe_delta": 10.0,
        "skip_in_heuristic": True,
    },
    "hair_tip_arc_deg": {
        "category": "hair",
        "region": "hair",
        "is_core": True,
        "compare": "delta_le",
        "unit": "deg",
        "judicial_risk_delta": 10.0,
        "judicial_safe_delta": 12.0,
        "skip_in_heuristic": True,
    },
    "hair_parting_angle_deg": {
        "category": "hair",
        "region": "hair",
        "is_core": True,
        "compare": "delta_le",
        "unit": "deg",
        "judicial_risk_delta": 15.0,
        "judicial_safe_delta": 20.0,
        "skip_in_heuristic": True,
    },
    "pattern_density": {
        "category": "costume",
        "region": "upper",
        "is_core": False,
        "compare": "delta_le_relative",
        "unit": "per_mm2",
        "judicial_risk_delta": 0.08,
        "judicial_safe_delta": 0.12,
        "skip_in_heuristic": True,
    },
    "decoration_offset_px": {
        "category": "costume",
        "region": "upper",
        "is_core": False,
        "compare": "delta_le",
        "unit": "px",
        "judicial_risk_delta": 3.0,
        "judicial_safe_delta": 5.0,
    },
}


def load_forensic_references(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "characters" in raw:
        return raw["characters"]
    return raw


def _judicial_defaults(cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    return cfg.get("judicial_defaults", {})


def _compare_geometry_to_reference(
    metrics: dict[str, float | None],
    character_name: str,
    references: dict[str, Any],
    cfg: dict[str, Any],
    coords: dict[str, Any],
    *,
    landmark_source: str = "none",
) -> list[ForensicMetric]:
    out: list[ForensicMetric] = []
    char_ref = references.get(character_name, {})
    defaults = _judicial_defaults(cfg)

    for name, spec in METRIC_SPECS.items():
        value = metrics.get(name)
        if value is None:
            continue
        if spec.get("skip_in_heuristic") and landmark_source == "heuristic":
            continue
        if spec.get("optional") and name.startswith("tear_mole") and metrics.get("tear_mole_y_px") is None:
            continue

        ref_entry = char_ref.get(name, {})
        judicial = defaults.get(name, {})
        ref_median = ref_entry.get("median")
        risk_delta = float(
            ref_entry.get("risk_delta", judicial.get("risk_delta", spec["judicial_risk_delta"]))
        )
        safe_delta = float(
            ref_entry.get("safe_delta", judicial.get("safe_delta", spec["judicial_safe_delta"]))
        )
        unit = spec["unit"]
        compare = spec.get("compare", "delta_le")

        exceeded = False
        delta: float | None = None
        if compare == "delta_le" and ref_median is not None:
            exceeded, delta = exceeded_by_delta(
                float(value), float(ref_median), risk_delta, unit
            )
        elif compare == "delta_le_relative" and ref_median is not None:
            from src.forensic_compare import metric_delta

            delta = metric_delta(float(value), float(ref_median), unit)
            rel_delta = delta / max(abs(float(ref_median)), 0.05)
            exceeded = rel_delta <= risk_delta
        elif ref_median is not None:
            from src.forensic_compare import metric_delta

            delta = metric_delta(float(value), float(ref_median), unit)
            exceeded = delta <= risk_delta

        hint = ""
        if exceeded and ref_median is not None and delta is not None:
            hint = modification_hint(name, float(value), float(ref_median), safe_delta, unit)

        out.append(
            ForensicMetric(
                name=name,
                category=spec["category"],
                region=spec["region"],
                value=round(float(value), 4),
                reference_value=round(float(ref_median), 4) if ref_median is not None else None,
                delta=delta,
                risk_threshold=risk_delta,
                safe_threshold=safe_delta,
                exceeded=exceeded,
                is_core=bool(spec["is_core"]),
                character_name=character_name,
                coords=dict(coords),
                unit=unit,
                compare_mode=compare,
                modification_hint=hint,
            )
        )
    return out


def _merge_risk(
    regional: FeatureRiskResult,
    forensic_metrics: list[ForensicMetric],
    generic: GenericFilterResult,
    cfg: dict[str, Any],
) -> tuple[str, str, list[str], list[str], int, bool, str | None]:
    min_core_high = int(cfg.get("min_core_for_high", 2))
    min_core_medium = int(cfg.get("min_core_for_medium", 1))
    regional_high_min = int(cfg.get("regional_high_min_features", 2))
    late_fusion = cfg.get("late_fusion", {})

    core_exceeded = [m for m in forensic_metrics if m.is_core and m.exceeded]
    core_count = len(core_exceeded)
    chars_core = {m.character_name for m in core_exceeded if m.character_name}
    primary = regional.primary_character
    if core_exceeded:
        primary = core_exceeded[0].character_name or primary

    combination_unique = regional.combination_unique
    regional_count = len(regional.exceeded_features)
    if core_count >= min_core_high and len(chars_core) <= 1:
        combination_unique = True

    reasons = list(regional.reasons)
    hints = list(regional.hints)
    mod_hints = [m.modification_hint for m in core_exceeded if m.modification_hint]

    if generic.generic_only and not regional.exceeded_features:
        return (
            "safe",
            "low",
            generic.reasons + ["Generic-element filter: not entering distinctive feature-combination judgment."],
            ["[No risk · generic elements] Only theme/generic costume similarity; no in-library character revisions needed."],
            0,
            False,
            None,
        )

    if (
        late_fusion.get("high_requires_both", True)
        and regional.status == "high"
        and core_count >= min_core_high
        and combination_unique
    ):
        detail = "; ".join(f"{m.name}(Δ={m.delta}{m.unit})" for m in core_exceeded[:5])
        reasons.append(
            f"Late fusion high: regional + geometry dual-path confirmed "
            f"({core_count} core metrics): {detail}"
        )
        hints = [
            "[High risk · Late Fusion] Regional CLIP and geometry metrics both over threshold "
            "(advisory tip, not a legal finding).",
            *mod_hints[:4],
            f"- Regional CLIP over threshold: {regional_count} item(s)",
            "Annotate exceeded feature coordinates and keep revision history.",
        ]
        return "high", "high", reasons, hints, core_count, True, primary

    if (
        not late_fusion.get("high_requires_both", True)
        and (
            (core_count >= min_core_high and combination_unique)
            or (core_count >= min_core_high and regional_count >= regional_high_min)
            or (regional.status == "high" and core_count >= 1)
        )
    ):
        detail = "; ".join(f"{m.name}(Δ={m.delta}{m.unit})" for m in core_exceeded[:5])
        reasons.append(f"Core geometric features close to reference ({core_count} item(s)): {detail}")
        hints = [
            "[High risk · judicial-style geometry metrics]",
            "≥2 core identifying features are too close to the in-library reference "
            "(similarity advisory, not a legal finding).",
            *mod_hints[:4],
            *(
                [f"- Regional CLIP also over threshold: {regional_count} item(s)"]
                if regional_count >= 2
                else []
            ),
            "Annotate exceeded feature coordinates and keep revision history.",
        ]
        return "high", "high", reasons, hints, core_count, True, primary

    if regional.status == "high" and not late_fusion.get("high_requires_both", True):
        if core_count >= 1:
            reasons.append(
                f"Regional CLIP {regional_count} item(s) + core geometry {core_count} item(s) close to reference."
            )
        return "high", "high", reasons, hints + mod_hints[:2], core_count, regional.combination_unique, primary

    if regional.status == "high" and late_fusion.get("high_requires_both", True):
        # 部位特征主导：组合唯一的 regional high 不因几何缺失降级
        if late_fusion.get("keep_regional_high_when_unique", False) and regional.combination_unique:
            reasons.append(
                f"Regional CLIP reached high ({regional_count} item(s)) with unique combination; "
                "geometry did not meet late-fusion dual-path confirmation — "
                "keeping high under feature-first."
            )
            return (
                "high",
                "high",
                reasons,
                regional.hints + mod_hints[:2],
                core_count,
                True,
                primary,
            )
        reasons.append(
            f"Regional CLIP reached high ({regional_count} item(s)), "
            "but geometry did not meet late-fusion dual-path confirmation; downgraded to medium."
        )
        # 保留部位组合唯一性；勿写成 False，否则 selective 会误拒（部位已唯一指向单角色）
        return (
            "medium",
            "medium",
            reasons,
            regional.hints + mod_hints[:2],
            core_count,
            bool(regional.combination_unique),
            primary,
        )

    if core_count >= min_core_medium or regional.status == "medium":
        if core_count >= min_core_medium:
            m = core_exceeded[0]
            reasons.append(
                f"Single core geometric feature close to reference: {m.name} Δ={m.delta}{m.unit}."
            )
        hints = regional.hints if regional.status == "medium" else [
            "[Medium risk · single geometry/region feature]",
            "Fine-tune along the quantified paths below, then re-test.",
        ]
        return (
            "medium",
            "medium",
            reasons,
            hints + mod_hints[:2],
            core_count,
            bool(regional.combination_unique or combination_unique),
            primary,
        )

    if regional.status == "safe":
        return "safe", "low", reasons, hints, core_count, False, primary

    return regional.status, regional.risk_level, reasons, hints, core_count, combination_unique, primary


def evaluate_forensic_screening(
    image: Image.Image,
    regional_profiles: list[CharacterRegionalProfile],
    config: dict[str, Any],
    encoder,
    landmark_detector: AnimeLandmarkDetector,
    references: dict[str, Any],
    character_hints: dict[str, Any] | None = None,
    region_crops: dict[str, Image.Image] | None = None,
) -> ForensicScreeningResult:
    cfg = dict(config.get("forensic_features", {}) or {})
    late = dict(cfg.get("late_fusion") or {})
    ff = config.get("feature_first", {}) or {}
    if ff.get("enabled") and ff.get("regional_risk_dominates", False):
        late["keep_regional_high_when_unique"] = True
    cfg["late_fusion"] = late

    regional = evaluate_feature_risk(regional_profiles, config, character_hints)
    generic = evaluate_generic_filter(encoder, image, config)

    if generic.generic_only and not regional.exceeded_features:
        status, risk, reasons, hints, core_count, combo, primary = _merge_risk(
            regional, [], generic, cfg
        )
        return ForensicScreeningResult(
            status=status,
            risk_level=risk,
            reasons=reasons,
            hints=hints,
            exceeded_features=[],
            forensic_metrics=[],
            generic_filter=generic,
            regional=regional,
            core_exceeded_count=core_count,
            combination_unique=combo,
            primary_character=primary,
            landmark_source="skipped",
        )

    geom_face = landmark_detector.detect(image)
    landmark_source = geom_face.source if geom_face else "none"
    face_metrics = geometry_to_metrics(geom_face) if geom_face else {}
    face_coords = dict(geom_face.coords) if geom_face else {"source": "none"}
    if geom_face:
        face_coords["source"] = geom_face.source

    phase2 = extract_phase2_geometry(
        image,
        region_crops or {},
        face_metrics,
        face_coords,
    )
    metrics = phase2_to_metric_dict(phase2)
    landmark_source = phase2.source if phase2.source != "none" else landmark_source

    compare_char = regional.primary_character
    if not compare_char and regional.exceeded_features:
        compare_char = regional.exceeded_features[0].character_name

    forensic_metrics: list[ForensicMetric] = []
    if compare_char and metrics:
        forensic_metrics = _compare_geometry_to_reference(
            metrics, compare_char, references, cfg, phase2.coords, landmark_source=landmark_source
        )

    status, risk, reasons, hints, core_count, combo, primary = _merge_risk(
        regional, forensic_metrics, generic, cfg
    )

    # feature_first：再次对齐晚融合开关（config 顶层优先）
    ff = config.get("feature_first", {}) or {}
    if (
        ff.get("enabled")
        and ff.get("regional_risk_dominates", False)
        and regional.status == "high"
        and regional.combination_unique
        and risk != "high"
    ):
        reasons = list(reasons) + [
            "feature_first.regional_risk_dominates: unique regional combination high overrides late-fusion downgrade."
        ]
        status, risk, combo = "high", "high", True
        if regional.hints:
            hints = list(regional.hints) + list(hints)[:2]

    return ForensicScreeningResult(
        status=status,
        risk_level=risk,
        reasons=reasons,
        hints=hints,
        exceeded_features=regional.exceeded_features,
        forensic_metrics=forensic_metrics,
        generic_filter=generic,
        regional=regional,
        core_exceeded_count=core_count,
        combination_unique=combo,
        primary_character=primary,
        landmark_source=landmark_source,
    )


def forensic_metrics_to_dict(metrics: list[ForensicMetric]) -> list[dict[str, Any]]:
    import numpy as np

    def _jsonable(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return _jsonable(obj.tolist())
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    return [_jsonable(asdict(m)) for m in metrics]
