from __future__ import annotations

from PIL import Image, ImageOps


def letterbox_image(image: Image.Image, fill: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Pad to square before CLIP resize; reduces center-crop cutting hair/face on generated art."""
    return ImageOps.pad(image.convert("RGB"), (max(image.size), max(image.size)), color=fill)
