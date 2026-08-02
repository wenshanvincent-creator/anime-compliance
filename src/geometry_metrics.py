from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class Phase2Geometry:
    jaw_curvature: float | None = None
    face_width_height: float | None = None
    eye_highlight_angle_deg: float | None = None
    inter_eye_tilt_deg: float | None = None
    tear_mole_y_px: float | None = None
    tear_mole_x_px: float | None = None
    tear_mole_detected: bool = False
    hair_tip_arc_deg: float | None = None
    hair_parting_angle_deg: float | None = None
    pattern_density: float | None = None
    decoration_offset_px: float | None = None
    source: str = "none"
    coords: dict[str, Any] = field(default_factory=dict)


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb.mean(axis=2)


def _jaw_curvature_from_face(rgb: np.ndarray, face_box: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = face_box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return 0.72
    gray = _to_gray(crop)
    h, w = gray.shape
    bottom = gray[int(h * 0.55) :, :]
    if bottom.size == 0:
        return 0.72
    cols = np.arange(w)
    profile = bottom.mean(axis=0)
    if profile.max() - profile.min() < 1e-3:
        return 0.72
    norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-6)
    center = int(w / 2)
    chin_col = int(np.argmax(norm))
    span = max(w, 1)
    chin_depth = float(norm[chin_col])
    offset = abs(chin_col - center) / span
    return round(min(max(chin_depth * 0.6 + offset * 0.8, 0.0), 1.0), 4)


def _detect_tear_mole(
    rgb: np.ndarray,
    face_box: tuple[int, int, int, int],
    eyes_box: tuple[int, int, int, int],
) -> tuple[bool, float | None, float | None]:
    x0, y0, x1, y1 = face_box
    ex0, ey0, ex1, ey1 = eyes_box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return False, None, None
    h, w = crop.shape[:2]
    eye_bottom = max(ey1 - y0, int(h * 0.35))
    search = crop[eye_bottom : min(h, eye_bottom + int(h * 0.35)), :]
    if search.size == 0:
        return False, None, None
    gray = _to_gray(search)
    dark = gray < float(np.percentile(gray, 12))
    if not dark.any():
        return False, None, None
    ys, xs = np.where(dark)
    areas: list[tuple[int, float, float, int]] = []
    used = np.zeros_like(dark, dtype=bool)
    for y, x in zip(ys, xs):
        if used[y, x]:
            continue
        stack = [(y, x)]
        pts: list[tuple[int, int]] = []
        while stack:
            cy, cx = stack.pop()
            if cy < 0 or cx < 0 or cy >= dark.shape[0] or cx >= dark.shape[1]:
                continue
            if used[cy, cx] or not dark[cy, cx]:
                continue
            used[cy, cx] = True
            pts.append((cy, cx))
            stack.extend([(cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)])
        if 2 <= len(pts) <= 120:
            arr = np.array(pts)
            areas.append((len(pts), float(arr[:, 1].mean()), float(arr[:, 0].mean()), len(pts)))
    if not areas:
        return False, None, None
    areas.sort(key=lambda t: t[0])
    _, mx, my, _ = areas[0]
    abs_x = x0 + mx
    abs_y = y0 + eye_bottom + my
    return True, round(abs_x, 2), round(abs_y, 2)


def _hair_boundary_metrics(
    hair_rgb: np.ndarray,
    face_box: tuple[int, int, int, int],
) -> tuple[float | None, float | None]:
    if hair_rgb.size == 0:
        return None, None
    gray = _to_gray(hair_rgb)
    h, w = gray.shape
    if h < 8 or w < 8:
        return None, None
    edge_strength = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    if edge_strength.size == 0:
        return None, None
    tip_row = int(np.argmax(edge_strength))
    row = gray[tip_row : min(h, tip_row + 3), :]
    cols = np.arange(row.shape[1])
    weights = row.mean(axis=0)
    if weights.sum() <= 0:
        return None, None
    cx = float((cols * weights).sum() / weights.sum())
    center = w / 2.0
    parting_angle = round(math.degrees(math.atan2(tip_row, cx - center + 1e-6)), 2)
    left = weights[: int(w * 0.5)].sum()
    right = weights[int(w * 0.5) :].sum()
    asym = abs(left - right) / (left + right + 1e-6)
    tip_arc = round(min(asym * 25.0, 30.0), 2)
    return tip_arc, parting_angle


def _pattern_density(upper_rgb: np.ndarray, px_per_mm: float = 3.5) -> float:
    if upper_rgb.size == 0:
        return 0.0
    gray = _to_gray(upper_rgb)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    h, w = min(gx.shape[0], gy.shape[0]), min(gx.shape[1], gy.shape[1])
    if h == 0 or w == 0:
        return 0.0
    mag = np.sqrt(gx[:h, :w] ** 2 + gy[:h, :w] ** 2)
    peaks = mag > float(np.percentile(mag, 92))
    count = int(peaks.sum())
    area_mm2 = max((upper_rgb.shape[0] * upper_rgb.shape[1]) / (px_per_mm**2), 1.0)
    return round(count / area_mm2, 4)


def _decoration_offset(upper_rgb: np.ndarray) -> float:
    if upper_rgb.size == 0:
        return 99.0
    gray = _to_gray(upper_rgb)
    h, w = gray.shape
    row = int(h * 0.45)
    band = gray[max(0, row - 2) : min(h, row + 3), :]
    if band.size == 0:
        return 99.0
    profile = band.mean(axis=0)
    peak = int(np.argmax(profile))
    center = w / 2.0
    return round(abs(peak - center), 2)


def extract_phase2_geometry(
    image: Image.Image,
    region_crops: dict[str, Image.Image],
    face_geom_metrics: dict[str, float | None],
    face_geom_coords: dict[str, Any],
) -> Phase2Geometry:
    rgb = np.array(image.convert("RGB"))
    w, h = image.size
    face_box = tuple(face_geom_coords.get("face_bbox", (int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.55))))
    eyes_box = tuple(face_geom_coords.get("eyes_bbox", (int(w * 0.28), int(h * 0.22), int(w * 0.72), int(h * 0.38))))

    jaw = face_geom_metrics.get("jaw_curvature")
    if jaw is None or face_geom_coords.get("source") == "heuristic":
        jaw = _jaw_curvature_from_face(rgb, face_box)

    mole_detected, mole_x, mole_y = _detect_tear_mole(rgb, face_box, eyes_box)

    hair_crop = region_crops.get("hair")
    hair_rgb = np.array(hair_crop.convert("RGB")) if hair_crop is not None else rgb[
        face_box[1] // 2 : face_box[3], :
    ]
    tip_arc, parting = _hair_boundary_metrics(hair_rgb, face_box)

    upper_crop = region_crops.get("upper")
    upper_rgb = np.array(upper_crop.convert("RGB")) if upper_crop is not None else rgb[
        face_box[3] : min(h, int(h * 0.72)), :
    ]
    density = _pattern_density(upper_rgb)
    deco = _decoration_offset(upper_rgb)

    coords = dict(face_geom_coords)
    if mole_detected and mole_x is not None and mole_y is not None:
        coords["tear_mole"] = [float(mole_x), float(mole_y)]

    return Phase2Geometry(
        jaw_curvature=jaw,
        face_width_height=face_geom_metrics.get("face_width_height"),
        eye_highlight_angle_deg=face_geom_metrics.get("eye_highlight_angle_deg"),
        inter_eye_tilt_deg=face_geom_metrics.get("inter_eye_tilt_deg"),
        tear_mole_y_px=mole_y,
        tear_mole_x_px=mole_x,
        tear_mole_detected=mole_detected,
        hair_tip_arc_deg=tip_arc,
        hair_parting_angle_deg=parting,
        pattern_density=density,
        decoration_offset_px=deco,
        source=str(face_geom_coords.get("source", "combined")),
        coords=coords,
    )


def phase2_to_metric_dict(geom: Phase2Geometry) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "jaw_curvature": geom.jaw_curvature,
        "face_width_height": geom.face_width_height,
        "eye_highlight_angle_deg": geom.eye_highlight_angle_deg,
        "inter_eye_tilt_deg": geom.inter_eye_tilt_deg,
        "hair_tip_arc_deg": geom.hair_tip_arc_deg,
        "hair_parting_angle_deg": geom.hair_parting_angle_deg,
        "pattern_density": geom.pattern_density,
        "decoration_offset_px": geom.decoration_offset_px,
    }
    if geom.tear_mole_detected and geom.tear_mole_y_px is not None:
        out["tear_mole_y_px"] = geom.tear_mole_y_px
        out["tear_mole_x_px"] = geom.tear_mole_x_px
    return out
