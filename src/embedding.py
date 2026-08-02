from __future__ import annotations

import numpy as np
from PIL import Image

from src.encoder import ImageEncoder
from src.finetune_dataset import tags_to_prompt


def fuse_vectors(image_vec: np.ndarray, text_vec: np.ndarray, alpha: float) -> np.ndarray:
    fused = alpha * image_vec + (1.0 - alpha) * text_vec
    norm = np.linalg.norm(fused)
    if norm > 0:
        fused /= norm
    return fused.astype(np.float32)


def encode_gallery_vector(
    encoder: ImageEncoder,
    image: Image.Image,
    character_name: str,
    tags: str,
    multimodal_alpha: float = 1.0,
) -> np.ndarray:
    """Gallery embedding: image-only (alpha=1) or fused image+tag (alpha<1)."""
    image_vec = encoder.encode_image(image)
    if multimodal_alpha >= 0.999 or not tags.strip():
        return image_vec
    text_vec = encoder.encode_text(tags_to_prompt(character_name, tags))
    return fuse_vectors(image_vec, text_vec, multimodal_alpha)
