from __future__ import annotations

from io import BytesIO

import mss
import mss.tools
from PIL import Image

from desktop.window_enum import WindowInfo, refresh_window_info


def capture_window(
    window: WindowInfo,
    *,
    max_side: int = 1280,
) -> tuple[Image.Image, WindowInfo] | None:
    """截取窗口客户区，返回 (RGB 图, 刷新后的窗口几何)。"""
    live = refresh_window_info(window.hwnd)
    if live is None or not live.visible:
        return None
    if live.width < 40 or live.height < 40:
        return None

    monitor = {
        "left": live.left,
        "top": live.top,
        "width": live.width,
        "height": live.height,
    }
    with mss.mss() as sct:
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img, live


def image_to_jpeg_bytes(image: Image.Image, quality: int = 90) -> bytes:
    buf = BytesIO()
    rgb = image.convert("RGB")
    rgb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
