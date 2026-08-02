from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import PROJECT_ROOT


def load_finetuned_classifier(
    config: dict[str, Any],
) -> tuple[torch.nn.Module | None, list[str], int]:
    """Load 12-class finetune head (11 in-library + _ood) if available."""
    finetune_dir = PROJECT_ROOT / "artifacts" / "finetuned_clip"
    classifier_path = finetune_dir / "classifier.pt"
    meta_path = finetune_dir / "meta.json"
    if not classifier_path.exists() or not meta_path.exists():
        return None, [], 0

    import json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels: list[str] = list(meta.get("character_labels", []))
    num_classes = int(meta.get("num_classes", len(labels)))
    if not labels or num_classes < 2:
        return None, [], 0

    dim = int(meta.get("embedding_dim", 512))
    try:
        import open_clip
        from src.finetune_model import FinetunedCLIPClassifier

        encoder_cfg = config.get("encoder", {})
        model_name = encoder_cfg.get("model_name", "ViT-B-32")
        pretrained = encoder_cfg.get("pretrained", "openai")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        ckpt = finetune_dir / "model.pt"
        if ckpt.exists():
            clip_model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
        wrapper = FinetunedCLIPClassifier(clip_model, num_classes).to(device)
        wrapper.classifier.load_state_dict(
            torch.load(classifier_path, map_location=device), strict=True
        )
        wrapper.eval()
        return wrapper, labels, dim
    except Exception as exc:
        print(f"[ood_classifier] skip load: {exc}")
        return None, [], 0


def predict_ood_class(
    classifier,
    image_tensor: torch.Tensor,
    class_labels: list[str],
    ood_class_name: str = "_ood",
) -> dict[str, Any]:
    """Return softmax scores; flag near-OOD when _ood wins or is competitive."""
    if classifier is None or not class_labels:
        return {"ood_score": 0.0, "top_class": None, "is_ood_class": False, "probs": {}}

    device = next(classifier.parameters()).device
    with torch.no_grad():
        logits, _, _ = classifier(image_tensor.unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    idx_ood = class_labels.index(ood_class_name) if ood_class_name in class_labels else -1
    ood_score = float(probs[idx_ood]) if idx_ood >= 0 else 0.0
    top_idx = int(np.argmax(probs))
    top_class = class_labels[top_idx]
    prob_map = {class_labels[i]: float(probs[i]) for i in range(len(class_labels))}

    return {
        "ood_score": ood_score,
        "top_class": top_class,
        "is_ood_class": top_class == ood_class_name,
        "probs": prob_map,
    }
