from __future__ import annotations

import math
from typing import Any


def angular_delta(a: float, b: float) -> float:
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def metric_delta(value: float, reference: float, unit: str) -> float:
    if unit == "deg":
        return angular_delta(value, reference)
    return abs(value - reference)


def exceeded_by_delta(
    value: float,
    reference: float | None,
    risk_delta: float,
    unit: str,
    *,
    require_reference: bool = True,
) -> tuple[bool, float | None]:
    if reference is None:
        return False, None
    delta = metric_delta(value, reference, unit)
    return delta <= risk_delta, round(delta, 4)


def modification_hint(
    name: str,
    value: float,
    reference: float | None,
    safe_delta: float,
    unit: str,
) -> str:
    labels = {
        "tear_mole_y_px": "Tear mole Y",
        "eye_highlight_angle_deg": "Eye-highlight angle",
        "jaw_curvature": "Jaw curvature",
        "hair_tip_arc_deg": "Hair-tip arc",
        "hair_parting_angle_deg": "Parting angle",
        "pattern_density": "Pattern density",
        "decoration_offset_px": "Decoration offset",
    }
    label = labels.get(name, name)
    if reference is None:
        return (
            f"{label}: current {value}{unit}; "
            f"adjust until difference from reference is ≥{safe_delta}{unit}."
        )
    delta = metric_delta(value, reference, unit)
    need = max(safe_delta - delta, 0.0)
    if name == "tear_mole_y_px":
        direction = "move down" if value < reference else "move up"
        return (
            f"{label}: {delta:.1f}px from reference (risk threshold ≤5px); "
            f"suggest {direction} ≥{need:.0f}px or remove the tear mole."
        )
    if unit == "deg":
        return (
            f"{label}: {delta:.1f}° from reference (safe tip ≥{safe_delta}°); "
            f"increase by about {need:.1f}° more."
        )
    return (
        f"{label}: {delta:.3f} from reference (safe tip ≥{safe_delta}); "
        f"increase separation by about {need:.3f}."
    )


def calibrate_delta_thresholds(
    values: list[float],
    judicial_risk: float,
    judicial_safe: float,
    unit: str,
) -> dict[str, float]:
    if len(values) < 3:
        return {
            "median": round(float(values[0]) if values else 0.0, 4),
            "risk_delta": judicial_risk,
            "safe_delta": judicial_safe,
            "count": len(values),
        }
    import numpy as np

    arr = np.array(values, dtype=np.float64)
    median = float(np.median(arr))
    if unit == "deg":
        deltas = [angular_delta(v, median) for v in arr]
    else:
        deltas = [abs(v - median) for v in arr]
    p90 = float(np.percentile(deltas, 90)) if deltas else judicial_risk
    # 标定只做有限放宽：不低于司法阈，且不超过 judicial 的 3 倍（避免参考库方差过大时全员「几何超标」）
    risk_delta = round(
        max(judicial_risk, min(p90 * 0.85, judicial_risk * 3.0)),
        4,
    )
    safe_delta = round(max(judicial_safe, risk_delta * 1.6), 4)
    return {
        "median": round(median, 4),
        "p90_delta": round(p90, 4),
        "risk_delta": risk_delta,
        "safe_delta": safe_delta,
        "count": int(len(values)),
    }
