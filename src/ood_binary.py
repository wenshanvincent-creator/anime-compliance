from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import PROJECT_ROOT
from src.encoder import ImageEncoder


class OODBinaryHead(nn.Module):
    """Logistic regression on frozen CLIP embeddings: 1 = out-of-library."""

    def __init__(self, embedding_dim: int = 512) -> None:
        super().__init__()
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(-1)


def default_artifact_dir() -> Path:
    return PROJECT_ROOT / "artifacts" / "ood_binary"


def load_ood_binary_head(
    config: dict[str, Any],
) -> tuple[OODBinaryHead | None, dict[str, Any]]:
    cfg = config.get("ood_binary", {})
    if not cfg.get("enabled", False):
        return None, {}

    artifact_dir = Path(cfg.get("artifact_dir", default_artifact_dir()))
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir

    head_path = Path(cfg.get("head_path", artifact_dir / "head.pt"))
    meta_path = Path(cfg.get("meta_path", artifact_dir / "meta.json"))
    if not head_path.is_absolute():
        head_path = PROJECT_ROOT / head_path
    if not meta_path.is_absolute():
        meta_path = PROJECT_ROOT / meta_path

    if not head_path.exists() or not meta_path.exists():
        print(f"[ood_binary] skip load: missing {head_path.name} or {meta_path.name}")
        return None, {}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dim = int(meta.get("embedding_dim", 512))
    head = OODBinaryHead(dim)
    head.load_state_dict(torch.load(head_path, map_location="cpu"))
    head.eval()
    return head, meta


def predict_ood_binary(
    head: OODBinaryHead | None,
    image_vector: np.ndarray,
) -> dict[str, Any]:
    if head is None:
        return {"ood_probability": 0.0, "ood_logit": 0.0}

    with torch.no_grad():
        x = torch.from_numpy(image_vector.astype(np.float32)).unsqueeze(0)
        logit = float(head(x).item())
        prob = float(torch.sigmoid(torch.tensor(logit)).item())

    return {"ood_probability": prob, "ood_logit": logit}


def extract_embeddings(
    encoder: ImageEncoder,
    image_paths: list[Path],
    *,
    seed: int = 42,
    max_samples: int | None = None,
) -> tuple[np.ndarray, list[Path]]:
    paths = list(image_paths)
    if max_samples is not None and len(paths) > max_samples:
        rng = random.Random(seed)
        paths = rng.sample(paths, max_samples)

    vectors: list[np.ndarray] = []
    kept: list[Path] = []
    for path in paths:
        if not path.exists():
            continue
        from src.dataset import load_image

        image = load_image(path)
        vectors.append(encoder.encode_image(image))
        kept.append(path)

    if not vectors:
        return np.zeros((0, encoder.embedding_dim), dtype=np.float32), kept
    return np.stack(vectors, axis=0).astype(np.float32), kept


def _train_epoch(
    head: OODBinaryHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    head.train()
    total_loss = 0.0
    steps = 0
    for batch_x, batch_y in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = head(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(steps, 1)


@torch.no_grad()
def _evaluate_probs(head: OODBinaryHead, x: torch.Tensor) -> np.ndarray:
    head.eval()
    logits = head(x)
    return torch.sigmoid(logits).cpu().numpy()


def calibrate_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    min_in_library_specificity: float = 0.90,
) -> tuple[float, dict[str, float]]:
    """Pick reject threshold maximizing OOD recall with in-library specificity floor."""
    in_mask = labels == 0
    ood_mask = labels == 1
    if not in_mask.any() or not ood_mask.any():
        return 0.5, {"ood_recall": 0.0, "in_library_specificity": 0.0}

    best_threshold = 0.5
    best_metrics = {"ood_recall": 0.0, "in_library_specificity": 0.0, "score": -1.0}

    for threshold in np.linspace(0.05, 0.95, 91):
        pred_ood = probs >= threshold
        ood_recall = float((pred_ood & ood_mask).sum() / ood_mask.sum())
        in_spec = float((~pred_ood & in_mask).sum() / in_mask.sum())
        if in_spec < min_in_library_specificity:
            continue
        score = ood_recall + 0.25 * in_spec
        if score > best_metrics["score"]:
            best_metrics = {
                "ood_recall": ood_recall,
                "in_library_specificity": in_spec,
                "score": score,
            }
            best_threshold = float(threshold)

    if best_metrics["score"] < 0:
        for threshold in np.linspace(0.05, 0.95, 91):
            pred_ood = probs >= threshold
            ood_recall = float((pred_ood & ood_mask).sum() / ood_mask.sum())
            in_spec = float((~pred_ood & in_mask).sum() / in_mask.sum())
            score = ood_recall - max(0.0, min_in_library_specificity - in_spec) * 2.0
            if score > best_metrics["score"]:
                best_metrics = {
                    "ood_recall": ood_recall,
                    "in_library_specificity": in_spec,
                    "score": score,
                }
                best_threshold = float(threshold)

    return best_threshold, {
        "ood_recall": best_metrics["ood_recall"],
        "in_library_specificity": best_metrics["in_library_specificity"],
    }


def train_ood_binary_head(
    encoder: ImageEncoder,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 0.05,
    batch_size: int = 64,
    min_in_library_specificity: float = 0.90,
) -> tuple[OODBinaryHead, dict[str, Any]]:
    if train_x.size == 0:
        raise ValueError("No training embeddings.")

    dim = int(train_x.shape[1])
    head = OODBinaryHead(dim)

    x_train = torch.from_numpy(train_x)
    y_train = torch.from_numpy(train_y.astype(np.float32))
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    ood_count = float(max(y_train.sum().item(), 1.0))
    in_count = float(max((y_train == 0).sum().item(), 1.0))
    pos_weight = torch.tensor([in_count / ood_count])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    best_state: dict[str, Any] | None = None
    best_val_ood_recall = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        loss = _train_epoch(head, train_loader, optimizer, criterion)
        val_probs = _evaluate_probs(head, torch.from_numpy(val_x)) if val_x.size else np.array([])
        metrics: dict[str, float] = {"epoch": epoch, "train_loss": loss}
        if val_probs.size:
            threshold, cal = calibrate_threshold(
                val_probs,
                val_y,
                min_in_library_specificity=min_in_library_specificity,
            )
            metrics.update(cal)
            metrics["threshold"] = threshold
            if cal["ood_recall"] >= best_val_ood_recall:
                best_val_ood_recall = cal["ood_recall"]
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        history.append(metrics)

    if best_state is not None:
        head.load_state_dict(best_state)

    final_probs = _evaluate_probs(head, torch.from_numpy(val_x)) if val_x.size else np.array([])
    reject_threshold, cal_metrics = (
        calibrate_threshold(
            final_probs,
            val_y,
            min_in_library_specificity=min_in_library_specificity,
        )
        if final_probs.size
        else (0.5, {"ood_recall": 0.0, "in_library_specificity": 0.0})
    )

    meta = {
        "embedding_dim": dim,
        "reject_threshold": reject_threshold,
        "val_ood_recall": cal_metrics["ood_recall"],
        "val_in_library_specificity": cal_metrics["in_library_specificity"],
        "train_samples": int(len(train_y)),
        "val_samples": int(len(val_y)),
        "train_ood": int(train_y.sum()),
        "train_in_library": int((train_y == 0).sum()),
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "history": history,
    }
    return head, meta


def save_ood_binary_head(
    head: OODBinaryHead,
    meta: dict[str, Any],
    out_dir: Path | None = None,
) -> Path:
    out_dir = out_dir or default_artifact_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), out_dir / "head.pt")
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_dir
