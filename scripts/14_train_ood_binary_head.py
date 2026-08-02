#!/usr/bin/env python3
"""Train frozen-encoder OOD binary head (in-library vs _ood embeddings)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, splits_dir
from src.encoder import ImageEncoder
from src.finetune_dataset import read_manifest
from src.inference_schemes import apply_scheme_to_config, get_scheme
from src.ood_binary import (
    default_artifact_dir,
    extract_embeddings,
    save_ood_binary_head,
    train_ood_binary_head,
)


def collect_paths(
    manifest_path: Path,
    *,
    split: str,
    ood_only: bool | None = None,
    max_in_library: int | None = None,
    seed: int = 42,
) -> tuple[list[Path], np.ndarray]:
    samples = read_manifest(manifest_path)
    in_paths: list[Path] = []
    ood_paths: list[Path] = []

    for sample in samples:
        if sample.split != split:
            continue
        path = sample.image_path if sample.image_path.is_absolute() else PROJECT_ROOT / sample.image_path
        if sample.character_name == "_ood":
            ood_paths.append(path)
        else:
            in_paths.append(path)

    if ood_only is True:
        paths = ood_paths
        labels = np.ones(len(paths), dtype=np.float32)
        return paths, labels
    if ood_only is False:
        paths = in_paths
        labels = np.zeros(len(paths), dtype=np.float32)
        if max_in_library is not None and len(paths) > max_in_library:
            import random

            rng = random.Random(seed)
            paths = rng.sample(paths, max_in_library)
        return paths, np.zeros(len(paths), dtype=np.float32)

    if max_in_library is not None and len(in_paths) > max_in_library:
        import random

        rng = random.Random(seed)
        in_paths = rng.sample(in_paths, max_in_library)

    paths = in_paths + ood_paths
    labels = np.array([0] * len(in_paths) + [1] * len(ood_paths), dtype=np.float32)
    return paths, labels


def encode_labeled_batch(
    encoder: ImageEncoder,
    paths: list[Path],
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vectors: list[np.ndarray] = []
    kept_labels: list[float] = []
    for path, label in tqdm(list(zip(paths, labels)), desc="encode", unit="img"):
        if not path.exists():
            continue
        from src.dataset import load_image

        vectors.append(encoder.encode_image(load_image(path)))
        kept_labels.append(float(label))

    if not vectors:
        return np.zeros((0, encoder.embedding_dim), dtype=np.float32), np.array([], dtype=np.float32)
    return np.stack(vectors, axis=0), np.array(kept_labels, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OOD binary head on frozen CLIP embeddings.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--scheme", type=str, default="H_finetuned")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-in-library", type=int, default=1500, help="Subsample in-library gallery for train")
    parser.add_argument("--min-in-library-specificity", type=float, default=0.90)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_config(args.config)
    config = apply_scheme_to_config(config, get_scheme(args.scheme))
    encoder = ImageEncoder(config)

    manifest_path = splits_dir() / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run scripts/01_build_manifest.py first.")

    train_in_paths, train_in_labels = collect_paths(
        manifest_path,
        split="gallery",
        ood_only=False,
        max_in_library=args.max_in_library,
        seed=args.seed,
    )
    train_ood_paths, train_ood_labels = collect_paths(
        manifest_path,
        split="gallery",
        ood_only=True,
    )
    train_paths = train_in_paths + train_ood_paths
    train_labels = np.concatenate([train_in_labels, train_ood_labels])

    val_in_paths, val_in_labels = collect_paths(manifest_path, split="query", ood_only=False)
    val_ood_paths, val_ood_labels = collect_paths(manifest_path, split="query", ood_only=True)
    val_paths = val_in_paths + val_ood_paths
    val_labels = np.concatenate([val_in_labels, val_ood_labels])

    print(
        f"Scheme={args.scheme} | train in={len(train_in_paths)} ood={len(train_ood_paths)} "
        f"| val in={len(val_in_paths)} ood={len(val_ood_paths)}"
    )

    train_x, train_y = encode_labeled_batch(encoder, train_paths, train_labels)
    val_x, val_y = encode_labeled_batch(encoder, val_paths, val_labels)
    print(f"Encoded train={len(train_y)} val={len(val_y)} dim={train_x.shape[1] if train_x.size else 0}")

    head, meta = train_ood_binary_head(
        encoder,
        train_x,
        train_y,
        val_x,
        val_y,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        min_in_library_specificity=args.min_in_library_specificity,
    )
    meta["scheme"] = args.scheme
    meta["encoder_checkpoint"] = config.get("encoder", {}).get("checkpoint")

    out_dir = save_ood_binary_head(head, meta, args.out_dir or default_artifact_dir())
    print(f"Saved OOD binary head to {out_dir}")
    print(
        f"reject_threshold={meta['reject_threshold']:.3f} | "
        f"val_ood_recall={meta['val_ood_recall']:.3f} | "
        f"val_in_library_specificity={meta['val_in_library_specificity']:.3f}"
    )


if __name__ == "__main__":
    main()
