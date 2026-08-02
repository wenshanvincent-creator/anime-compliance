from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SelectiveResult:
    accepted: bool
    status: str  # accepted | selective_reject
    reasons: list[str]


def evaluate_selective_classification(
    visual_margin: float,
    low_confidence: bool,
    feature_risk_status: str,
    combination_unique: bool,
    in_library: bool,
    config: dict[str, Any],
) -> SelectiveResult:
    """
    Reject low-confidence predictions (selective classification).
    Geometry metrics are NOT abstained — only the final compliance decision may reject.
    Operating point: precision over recall.
    """
    cfg = config.get("selective_classification", {})
    if not cfg.get("enabled", True):
        return SelectiveResult(accepted=True, status="accepted", reasons=[])

    feature_first = bool(config.get("feature_first", {}).get("enabled", False))
    apply_ood = bool(cfg.get("apply_when_out_of_library", feature_first))
    if not in_library and not apply_ood:
        return SelectiveResult(accepted=True, status="accepted", reasons=[])

    reasons: list[str] = []
    min_margin = float(cfg.get("min_visual_margin", 0.04))
    require_unique = bool(cfg.get("require_unique_combination", True))
    reject_statuses = set(cfg.get("reject_feature_risk_statuses", ["medium"]))

    # feature_first + 库外：不因全局视觉 margin 拒识；只看部位组合是否可判定
    use_visual_margin_gate = in_library or not feature_first
    if use_visual_margin_gate and (low_confidence or visual_margin < min_margin):
        reasons.append(
            f"Visual Top1/Top2 margin {visual_margin:.3f} < {min_margin:.3f}; confidence insufficient."
        )

    if require_unique and feature_risk_status in {"high", "medium"} and not combination_unique:
        reasons.append(
            "Regional feature combination does not uniquely point to a single character; "
            "abstaining from automatic decision."
        )

    if feature_risk_status in reject_statuses and not combination_unique:
        reasons.append(
            f"Feature risk is {feature_risk_status} and combination is not unique; manual review recommended."
        )

    if reasons:
        return SelectiveResult(accepted=False, status="selective_reject", reasons=reasons)

    return SelectiveResult(accepted=True, status="accepted", reasons=[])
