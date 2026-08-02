from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

REGION_SPLITS = {
    "hair": (0.0, 0.38),
    "eyes": (0.24, 0.42),
    "face": (0.28, 0.54),
    "upper": (0.30, 0.72),
    "lower": (0.62, 1.0),
}


class AnimeRegionSegmenter:
    """Character mask via rembg isnet-anime (SkyTNT 系预训练权重)，再切 hair/upper/lower。"""

    def __init__(self, model_name: str = "isnet-anime"):
        self.model_name = model_name
        self._session = None

    def _get_session(self):
        if self._session is None:
            try:
                from rembg import new_session

                self._session = new_session(self.model_name)
            except Exception as exc:  # pragma: no cover
                raise ImportError(
                    "rembg is required for anime segmentation. Install: pip install rembg"
                ) from exc
        return self._session

    def character_mask(self, image: Image.Image) -> np.ndarray:
        try:
            from rembg import remove

            rgba = remove(image.convert("RGBA"), session=self._get_session())
            if isinstance(rgba, bytes):
                from io import BytesIO

                rgba = Image.open(BytesIO(rgba)).convert("RGBA")
            alpha = np.array(rgba.split()[-1], dtype=np.float32) / 255.0
            return alpha
        except ImportError:
            return np.ones((image.height, image.width), dtype=np.float32)

    def _bbox_from_mask(self, mask: np.ndarray, threshold: float = 0.2) -> tuple[int, int, int, int] | None:
        ys, xs = np.where(mask >= threshold)
        if len(xs) == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    def extract_regions(
        self,
        image: Image.Image,
        min_size: int = 32,
    ) -> dict[str, Image.Image]:
        rgb = image.convert("RGB")
        mask = self.character_mask(rgb)
        bbox = self._bbox_from_mask(mask)
        if bbox is None:
            return self._heuristic_regions(rgb, min_size)

        x0, y0, x1, y1 = bbox
        char_w, char_h = x1 - x0, y1 - y0
        if char_w < min_size or char_h < min_size:
            return self._heuristic_regions(rgb, min_size)

        regions: dict[str, Image.Image] = {}
        for name, (start_ratio, end_ratio) in REGION_SPLITS.items():
            sy = y0 + int(char_h * start_ratio)
            ey = y0 + int(char_h * end_ratio)
            if ey - sy < min_size:
                continue
            crop = rgb.crop((x0, sy, x1, ey))
            sub_mask = mask[sy:ey, x0:x1]
            if sub_mask.max() < 0.05:
                continue
            white = Image.new("RGB", crop.size, (255, 255, 255))
            white.paste(crop, mask=Image.fromarray((sub_mask * 255).astype(np.uint8)))
            if white.width >= min_size and white.height >= min_size:
                regions[name] = white
        return regions or self._heuristic_regions(rgb, min_size)

    def region_bounding_boxes(
        self,
        image: Image.Image,
        min_size: int = 32,
    ) -> dict[str, tuple[int, int, int, int]]:
        rgb = image.convert("RGB")
        mask = self.character_mask(rgb)
        bbox = self._bbox_from_mask(mask)
        if bbox is None:
            return self._heuristic_boxes(rgb)

        x0, y0, x1, y1 = bbox
        char_w, char_h = x1 - x0, y1 - y0
        if char_w < min_size or char_h < min_size:
            return self._heuristic_boxes(rgb)

        boxes: dict[str, tuple[int, int, int, int]] = {}
        for name, (start_ratio, end_ratio) in REGION_SPLITS.items():
            sy = y0 + int(char_h * start_ratio)
            ey = y0 + int(char_h * end_ratio)
            if ey - sy < min_size:
                continue
            sub_mask = mask[sy:ey, x0:x1]
            if sub_mask.max() < 0.05:
                continue
            boxes[name] = (x0, sy, x1, ey)
        return boxes or self._heuristic_boxes(rgb)

    def _heuristic_boxes(self, image: Image.Image) -> dict[str, tuple[int, int, int, int]]:
        w, h = image.size
        return {
            "hair": (0, 0, w, int(h * 0.38)),
            "eyes": (0, int(h * 0.24), w, int(h * 0.42)),
            "face": (0, int(h * 0.28), w, int(h * 0.54)),
            "upper": (0, int(h * 0.28), w, int(h * 0.72)),
            "lower": (0, int(h * 0.62), w, h),
        }

    def _heuristic_regions(self, image: Image.Image, min_size: int) -> dict[str, Image.Image]:
        w, h = image.size
        boxes = {
            "hair": (0, 0, w, int(h * 0.38)),
            "eyes": (0, int(h * 0.24), w, int(h * 0.42)),
            "face": (0, int(h * 0.28), w, int(h * 0.54)),
            "upper": (0, int(h * 0.28), w, int(h * 0.72)),
            "lower": (0, int(h * 0.62), w, h),
        }
        regions: dict[str, Image.Image] = {}
        for name, box in boxes.items():
            crop = image.crop(box)
            if crop.width >= min_size and crop.height >= min_size:
                regions[name] = crop
        return regions
