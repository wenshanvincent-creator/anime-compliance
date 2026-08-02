from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

try:
    import open_clip
except ImportError:  # pragma: no cover
    open_clip = None

from src.preprocess import letterbox_image


class ImageEncoder:
    def __init__(self, config: dict[str, Any]):
        encoder_cfg = config.get("encoder", {})
        self.backend = encoder_cfg.get("backend", "open_clip")
        self.image_size = int(encoder_cfg.get("image_size", 224))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.backend == "mobilenet":
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            self.model = mobilenet_v3_small(weights=weights)
            self.model.classifier = torch.nn.Sequential(
                *list(self.model.classifier.children())[:-1]
            )
            self.model.eval().to(self.device)
            self.preprocess = transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
            self.embedding_dim = 576
            return

        if open_clip is None:
            raise ImportError("open-clip-torch is required for open_clip backend")

        model_name = encoder_cfg.get("model_name", "ViT-B-32")
        pretrained = encoder_cfg.get("pretrained", "openai")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
        )
        checkpoint_path = encoder_cfg.get("checkpoint")
        if checkpoint_path:
            ckpt = Path(checkpoint_path)
            if not ckpt.is_absolute():
                from src.config import PROJECT_ROOT

                ckpt = PROJECT_ROOT / ckpt
            if ckpt.exists():
                state = torch.load(ckpt, map_location=self.device)
                missing, unexpected = self.model.load_state_dict(state, strict=False)
                if missing:
                    print(f"[encoder] checkpoint missing keys: {len(missing)}")
                if unexpected:
                    print(f"[encoder] checkpoint unexpected keys: {len(unexpected)}")
                self.finetuned = True
            else:
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        else:
            self.finetuned = False

        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.embedding_dim = int(self.model.visual.output_dim)
        self.preprocess_mode = str(encoder_cfg.get("preprocess", "letterbox"))

    def _prepare_image(self, image: Image.Image) -> Image.Image:
        if self.backend == "open_clip" and self.preprocess_mode == "letterbox":
            return letterbox_image(image)
        return image.convert("RGB")

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        image = self._prepare_image(image)
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        if self.backend == "mobilenet":
            features = self.model.features(tensor)
            features = features.mean(dim=[2, 3]).squeeze(0)
        else:
            features = self.model.encode_image(tensor).squeeze(0)

        vector = features.detach().cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector

    def encode_multimodal(
        self,
        image: Image.Image,
        tags: str,
        character_name: str,
        alpha: float = 0.85,
    ) -> np.ndarray:
        """Fuse image + tag text embedding (gallery indexing only; query usually image-only)."""
        image_vec = self.encode_image(image)
        if not tags or self.backend == "mobilenet":
            return image_vec
        from src.finetune_dataset import tags_to_prompt

        text_vec = self.encode_text(tags_to_prompt(character_name, tags))
        fused = alpha * image_vec + (1.0 - alpha) * text_vec
        norm = np.linalg.norm(fused)
        if norm > 0:
            fused /= norm
        return fused.astype(np.float32)

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        if self.backend == "mobilenet":
            raise NotImplementedError("mobilenet backend does not support text encoding")

        tokens = self.tokenizer([text]).to(self.device)
        vector = self.model.encode_text(tokens).squeeze(0)
        vector = vector.detach().cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector
