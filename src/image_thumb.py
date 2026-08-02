from __future__ import annotations

import base64
from io import BytesIO
from typing import Iterable

from PIL import Image, ImageDraw

REGION_HIGHLIGHT_COLORS = {
    "hair": (255, 107, 120, 90),
    "eyes": (110, 181, 255, 90),
    "face": (232, 197, 71, 90),
    "upper": (94, 207, 158, 90),
    "lower": (184, 160, 232, 90),
}


def resize_thumbnail(image: Image.Image, max_size: int = 160) -> Image.Image:
    img = image.convert("RGB")
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return img


def pil_to_data_url(image: Image.Image, max_size: int = 160, fmt: str = "JPEG") -> str:
    thumb = resize_thumbnail(image, max_size=max_size)
    buf = BytesIO()
    thumb.save(buf, format=fmt, quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def load_image_data_url(path: str | None, max_size: int = 160) -> str | None:
    if not path:
        return None
    from pathlib import Path

    from src.config import resolve_path

    resolved = resolve_path(path) if not Path(path).is_absolute() else Path(path)
    if not resolved.exists():
        return None
    try:
        with Image.open(resolved) as img:
            return pil_to_data_url(img, max_size=max_size)
    except OSError:
        return None


def draw_region_highlights(
    image: Image.Image,
    boxes: dict[str, tuple[int, int, int, int]],
    active_regions: Iterable[str],
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    active = set(active_regions)
    for region, box in boxes.items():
        if region not in active:
            continue
        color = REGION_HIGHLIGHT_COLORS.get(region, (110, 181, 255, 90))
        draw.rectangle(box, outline=color[:3] + (220,), width=3)
        draw.rectangle(box, fill=color)
    return Image.alpha_composite(base, overlay).convert("RGB")
