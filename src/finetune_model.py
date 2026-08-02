from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FinetunedCLIPClassifier(nn.Module):
    def __init__(self, clip_model: nn.Module, num_classes: int):
        super().__init__()
        self.clip = clip_model
        dim = int(clip_model.visual.output_dim)
        self.classifier = nn.Linear(dim, num_classes)

    def encode_image_features(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.clip.encode_image(images)
        return F.normalize(feats, dim=-1)

    def encode_text_features(self, text_tokens: torch.Tensor) -> torch.Tensor:
        feats = self.clip.encode_text(text_tokens)
        return F.normalize(feats, dim=-1)

    def forward(
        self,
        images: torch.Tensor,
        text_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        image_feats = self.encode_image_features(images)
        logits = self.classifier(image_feats)
        text_feats = None
        if text_tokens is not None:
            text_feats = self.encode_text_features(text_tokens)
        return logits, image_feats, text_feats


def unlock_clip_for_finetune(model: nn.Module, train_text: bool = False) -> None:
    for param in model.parameters():
        param.requires_grad = False

    visual = model.visual
    unlocked = False

    blocks = getattr(visual, "transformer", None)
    if blocks is not None and hasattr(blocks, "resblocks"):
        for block in blocks.resblocks[-2:]:
            for param in block.parameters():
                param.requires_grad = True
        unlocked = True

    trunk = getattr(visual, "trunk", None)
    if trunk is not None and hasattr(trunk, "blocks"):
        for block in trunk.blocks[-2:]:
            for param in block.parameters():
                param.requires_grad = True
        unlocked = True

    for attr in ("ln_post", "proj", "head"):
        if not hasattr(visual, attr):
            continue
        value = getattr(visual, attr)
        if value is None:
            continue
        if isinstance(value, nn.Parameter):
            value.requires_grad = True
            unlocked = True
        elif isinstance(value, nn.Module):
            for param in value.parameters():
                param.requires_grad = True
            unlocked = True

    if not unlocked:
        for name, param in model.named_parameters():
            if name.startswith("visual"):
                param.requires_grad = True

    if train_text:
        for name, param in model.named_parameters():
            if name.startswith("transformer") or "token_embedding" in name:
                param.requires_grad = True


def compute_hard_negative_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.35,
) -> torch.Tensor:
    """Penalize when the hardest wrong class is too close to the correct logit."""
    correct = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(1, labels.unsqueeze(1), True)
    wrong_logits = logits.masked_fill(mask, float("-inf"))
    hard_wrong, _ = wrong_logits.max(dim=1)
    return F.relu(hard_wrong - correct + margin).mean()


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    image_feats: torch.Tensor,
    text_feats: torch.Tensor | None,
    tag_loss_weight: float,
    hard_neg_weight: float = 0.0,
    hard_neg_margin: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    cls_loss = F.cross_entropy(logits, labels)
    total = cls_loss
    metrics = {"cls_loss": float(cls_loss.detach().cpu())}

    if hard_neg_weight > 0:
        hn_loss = compute_hard_negative_loss(logits, labels, margin=hard_neg_margin)
        total = total + hard_neg_weight * hn_loss
        metrics["hard_neg_loss"] = float(hn_loss.detach().cpu())

    if text_feats is not None and tag_loss_weight > 0:
        cos = (image_feats * text_feats).sum(dim=-1)
        tag_loss = (1.0 - cos).mean()
        total = total + tag_loss_weight * tag_loss
        metrics["tag_align_loss"] = float(tag_loss.detach().cpu())

    metrics["total_loss"] = float(total.detach().cpu())
    return total, metrics


@torch.no_grad()
def evaluate_top1(model: FinetunedCLIPClassifier, loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits, _, _ = model(images, None)
        pred = logits.argmax(dim=-1)
        correct += int((pred == labels).sum().item())
        total += labels.size(0)
    return correct / total if total else 0.0
