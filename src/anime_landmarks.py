from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from src.geometry_metrics import _jaw_curvature_from_face


@dataclass
class LandmarkGeometry:
    jaw_curvature: float | None = None
    face_width_height: float | None = None
    eye_highlight_angle_deg: float | None = None
    inter_eye_tilt_deg: float | None = None
    keypoints: np.ndarray | None = None
    bbox: np.ndarray | None = None
    source: str = "none"
    coords: dict[str, Any] = field(default_factory=dict)


class AnimeLandmarkDetector:
    """28-point anime face landmarks (optional anime-face-detector) with heuristic fallback."""

    def __init__(self) -> None:
        self._detector = None
        self._backend = "none"
        self._try_load_detector()

    def _try_load_detector(self) -> None:
        try:
            import os

            import cv2
            import torch
            from anime_face_detector import create_detector

            # 国内直连 huggingface.co 常超时；未设置时默认走镜像（权重已缓存则无影响）
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            # anime-face-detector≥0.1：face detector 仅支持 yolov3 / faster-rcnn
            self._detector = create_detector("yolov3", device=device)
            self._cv2 = cv2
            self._backend = "anime_face_detector"
        except Exception:
            self._detector = None
            self._backend = "heuristic"

    @property
    def available(self) -> bool:
        return self._backend == "anime_face_detector"

    def detect(self, image: Image.Image) -> LandmarkGeometry | None:
        if self._backend == "anime_face_detector":
            return self._detect_hrnet(image)
        return self._detect_heuristic(image)

    def _detect_hrnet(self, image: Image.Image) -> LandmarkGeometry | None:
        rgb = np.array(image.convert("RGB"))
        bgr = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR)
        results = self._detector(bgr)
        if not results:
            return self._detect_heuristic(image)
        best = max(results, key=lambda r: float(r["bbox"][4]))
        kps = np.array(best["keypoints"], dtype=np.float32)
        if kps.shape[0] < 21:
            return self._detect_heuristic(image)
        return self._geometry_from_keypoints(kps, np.array(best["bbox"]), rgb, source="hrnet28")

    def _detect_heuristic(self, image: Image.Image) -> LandmarkGeometry | None:
        """Fallback using face/eyes bbox ratios when landmark model is unavailable."""
        w, h = image.size
        if w < 64 or h < 64:
            return None
        face_box = (int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.55))
        eye_box = (int(w * 0.28), int(h * 0.22), int(w * 0.72), int(h * 0.38))
        rgb = np.array(image.convert("RGB"))
        angle = _highlight_angle_heuristic(rgb, eye_box)
        fh = max(face_box[3] - face_box[1], 1)
        fw = max(face_box[2] - face_box[0], 1)
        jaw = _jaw_curvature_from_face(rgb, face_box)
        return LandmarkGeometry(
            jaw_curvature=jaw,
            face_width_height=fw / fh,
            eye_highlight_angle_deg=angle,
            inter_eye_tilt_deg=0.0,
            source="heuristic",
            coords={
                "face_bbox": list(face_box),
                "eyes_bbox": list(eye_box),
                "source": "heuristic",
            },
        )

    def _geometry_from_keypoints(
        self,
        kps: np.ndarray,
        bbox: np.ndarray,
        rgb: np.ndarray,
        source: str,
    ) -> LandmarkGeometry:
        outline = kps[:5]
        jaw_curv = _jaw_curvature(outline)
        left_eye = kps[11:14].mean(axis=0)
        right_eye = kps[17:20].mean(axis=0)
        tilt = _line_angle_deg(left_eye[:2], right_eye[:2])
        x0, y0, x1, y1 = (int(v) for v in bbox[:4].astype(int))
        x0, y0 = max(x0, 0), max(y0, 0)
        eye_angle = _highlight_angle_heuristic(
            rgb,
            (
                int(min(left_eye[0], right_eye[0]) - 10),
                int(min(left_eye[1], right_eye[1]) - 10),
                int(max(left_eye[0], right_eye[0]) + 10),
                int(max(left_eye[1], right_eye[1]) + 10),
            ),
        )
        chin = outline[2][:2]
        face_h = max(y1 - y0, 1)
        face_w = max(x1 - x0, 1)
        return LandmarkGeometry(
            jaw_curvature=float(jaw_curv) if jaw_curv is not None else None,
            face_width_height=float(face_w / face_h),
            eye_highlight_angle_deg=float(eye_angle) if eye_angle is not None else None,
            inter_eye_tilt_deg=float(tilt) if tilt is not None else None,
            keypoints=kps,
            bbox=bbox,
            source=source,
            coords={
                "chin": [float(chin[0]), float(chin[1])],
                "left_eye": [float(left_eye[0]), float(left_eye[1])],
                "right_eye": [float(right_eye[0]), float(right_eye[1])],
                "face_bbox": [x0, y0, x1, y1],
                "eyes_bbox": [
                    int(min(left_eye[0], right_eye[0]) - 10),
                    int(min(left_eye[1], right_eye[1]) - 10),
                    int(max(left_eye[0], right_eye[0]) + 10),
                    int(max(left_eye[1], right_eye[1]) + 10),
                ],
                "source": source,
            },
        )


def _jaw_curvature(outline: np.ndarray) -> float:
    pts = outline[:, :2]
    if len(pts) < 3:
        return 0.7
    chin = pts[2]
    left, right = pts[0], pts[4]
    mid = (left + right) / 2.0
    dist = float(np.linalg.norm(chin - mid))
    span = float(np.linalg.norm(right - left)) + 1e-6
    ratio = dist / span
    return round(min(max(ratio * 1.8, 0.0), 1.0), 4)


def _line_angle_deg(p1: np.ndarray, p2: np.ndarray) -> float:
    dy = float(p2[1] - p1[1])
    dx = float(p2[0] - p1[0])
    return round(math.degrees(math.atan2(dy, dx + 1e-6)), 2)


def _highlight_angle_heuristic(rgb: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = box
    h, w = rgb.shape[:2]
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return 20.0
    crop = rgb[y0:y1, x0:x1]
    gray = crop.mean(axis=2)
    ys, xs = np.where(gray >= float(gray.max()) * 0.92)
    if len(xs) == 0:
        return 20.0
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    bx = float(xs.mean()) + x0
    by = float(ys.mean()) + y0
    return round(math.degrees(math.atan2(by - cy, bx - cx + 1e-6)), 2)


def geometry_to_metrics(geom: LandmarkGeometry) -> dict[str, float | None]:
    return {
        "jaw_curvature": geom.jaw_curvature,
        "face_width_height": geom.face_width_height,
        "eye_highlight_angle_deg": geom.eye_highlight_angle_deg,
        "inter_eye_tilt_deg": geom.inter_eye_tilt_deg,
    }
