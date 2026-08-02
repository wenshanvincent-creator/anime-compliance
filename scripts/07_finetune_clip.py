#!/usr/bin/env python3
"""Fine-tune OpenCLIP on 11 characters using gallery images + tag text."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import open_clip

from src.config import artifacts_dir, load_config, splits_dir
from src.finetune_dataset import (
    CharacterFinetuneDataset,
    HardPairBatchSampler,
    load_hard_pairs,
    read_manifest,
)
from src.finetune_model import (
    FinetunedCLIPClassifier,
    compute_loss,
    evaluate_top1,
    unlock_clip_for_finetune,
)


def collate_batch(batch, pad_id: int = 0):
    images = torch.stack([item["image"] for item in batch])
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    text_tokens = torch.stack([item["text_tokens"] for item in batch])
    return {
        "image": images,
        "label": labels,
        "text_tokens": text_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune CLIP for 11-character recognition.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--tag-loss-weight", type=float, default=None)
    parser.add_argument("--train-text", action="store_true")
    parser.add_argument(
        "--hard-neg-weight",
        type=float,
        default=None,
        help="Hard negative margin loss weight (default from config finetune.hard_neg_weight)",
    )
    parser.add_argument(
        "--hard-pairs",
        type=Path,
        default=None,
        help="JSON file with hard character pairs (default eval/hard_pairs.json)",
    )
    parser.add_argument(
        "--no-hard-pair-sampler",
        action="store_true",
        help="Use random shuffle instead of hard-pair batching",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    finetune_cfg = config.get("finetune", {})
    tag_loss_weight = (
        args.tag_loss_weight
        if args.tag_loss_weight is not None
        else float(finetune_cfg.get("tag_loss_weight", 0.30))
    )
    hard_neg_weight = (
        args.hard_neg_weight
        if args.hard_neg_weight is not None
        else float(finetune_cfg.get("hard_neg_weight", 0.25))
    )
    hard_neg_margin = float(finetune_cfg.get("hard_neg_margin", 0.35))
    hard_pairs = load_hard_pairs(args.hard_pairs)
    encoder_cfg = config.get("encoder", {})
    model_name = encoder_cfg.get("model_name", "ViT-B-32")
    pretrained = encoder_cfg.get("pretrained", "openai")

    manifest_path = splits_dir() / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run scripts/01_build_manifest.py first.")

    all_samples = read_manifest(manifest_path)
    train_samples = [s for s in all_samples if s.split == "gallery"]
    val_samples = [s for s in all_samples if s.split == "query"]
    character_names = sorted({s.character_name for s in all_samples})
    num_classes = len(character_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | train={len(train_samples)} val(query)={len(val_samples)}")
    if device.type == "cpu":
        print(
            "提示: CPU 可跑但很慢（4 epoch 约 2~6 小时）。"
            "建议 Colab 免费 T4：batch-size 16~32，约 15~40 分钟。"
            "CPU 试跑可用: --epochs 2 --batch-size 4"
        )
    print(f"Tag alignment loss weight: {tag_loss_weight}")
    print(f"Hard negative loss weight: {hard_neg_weight} | pairs: {len(hard_pairs)}")

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(model_name)

    train_ds = CharacterFinetuneDataset(train_samples, preprocess, tokenizer, augment=True)
    val_ds = CharacterFinetuneDataset(val_samples, preprocess, tokenizer, augment=False)

    if args.no_hard_pair_sampler:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_batch,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_sampler=HardPairBatchSampler(train_ds, args.batch_size, hard_pairs),
            num_workers=0,
            collate_fn=collate_batch,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )

    model = FinetunedCLIPClassifier(clip_model, num_classes).to(device)
    unlock_clip_for_finetune(model.clip, train_text=args.train_text)
    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    out_dir = artifacts_dir(config) / "finetuned_clip"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = 0.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {"total_loss": 0.0, "cls_loss": 0.0, "tag_align_loss": 0.0}
        steps = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            text_tokens = batch["text_tokens"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, image_feats, text_feats = model(images, text_tokens)
            loss, metrics = compute_loss(
                logits,
                labels,
                image_feats,
                text_feats,
                tag_loss_weight=tag_loss_weight,
                hard_neg_weight=hard_neg_weight,
                hard_neg_margin=hard_neg_margin,
            )
            loss.backward()
            optimizer.step()

            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v
            steps += 1

        val_acc = evaluate_top1(model, val_loader, device)
        epoch_metrics = {k: v / max(steps, 1) for k, v in running.items()}
        epoch_metrics["val_top1_query"] = val_acc
        epoch_metrics["epoch"] = epoch
        history.append(epoch_metrics)
        print(
            f"Epoch {epoch}/{args.epochs} | loss={epoch_metrics['total_loss']:.4f} "
            f"| cls={epoch_metrics['cls_loss']:.4f} "
            f"| hn={epoch_metrics.get('hard_neg_loss', 0.0):.4f} | val_top1={val_acc:.4f}"
        )

        if val_acc >= best_val:
            best_val = val_acc
            torch.save(model.clip.state_dict(), out_dir / "model.pt")
            torch.save(model.classifier.state_dict(), out_dir / "classifier.pt")

    meta = {
        "model_name": model_name,
        "pretrained": pretrained,
        "num_classes": num_classes,
        "embedding_dim": int(clip_model.visual.output_dim),
        "character_labels": character_names,
        "epochs": args.epochs,
        "tag_loss_weight": tag_loss_weight,
        "hard_neg_weight": hard_neg_weight,
        "hard_neg_margin": hard_neg_margin,
        "hard_pairs": hard_pairs,
        "best_val_top1_query": best_val,
        "history": history,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved fine-tuned CLIP to {out_dir}")
    print(f"Best query Top1 during training: {best_val:.4f}")


if __name__ == "__main__":
    main()
