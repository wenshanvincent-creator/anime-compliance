from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def score_centroid(centroids: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return centroids @ vector


def score_max_gallery(
    gallery_vectors: np.ndarray,
    gallery_character_ids: np.ndarray,
    num_characters: int,
    vector: np.ndarray,
) -> np.ndarray:
    sims = gallery_vectors @ vector
    scores = np.full(num_characters, -1.0, dtype=np.float32)
    for idx, sim in enumerate(sims):
        cid = int(gallery_character_ids[idx])
        if sim > scores[cid]:
            scores[cid] = float(sim)
    return scores


def score_knn_vote(
    gallery_vectors: np.ndarray,
    gallery_character_ids: np.ndarray,
    num_characters: int,
    vector: np.ndarray,
    neighbors: int,
) -> np.ndarray:
    sims = gallery_vectors @ vector
    order = np.argsort(sims)[::-1][:neighbors]
    scores = np.zeros(num_characters, dtype=np.float32)
    for idx in order:
        cid = int(gallery_character_ids[idx])
        scores[cid] += float(sims[idx])
    return scores


def combine_scores(
    mode: str,
    centroid_scores: np.ndarray,
    max_gallery_scores: np.ndarray,
    knn_scores: np.ndarray,
    hybrid_alpha: float,
) -> np.ndarray:
    if mode == "centroid":
        return centroid_scores
    if mode == "max_gallery":
        return max_gallery_scores
    if mode == "knn_vote":
        return knn_scores
    if mode == "knn_gallery":
        return knn_scores
    if mode == "hybrid":
        alpha = float(hybrid_alpha)
        return alpha * centroid_scores + (1.0 - alpha) * max_gallery_scores
    raise ValueError(f"Unknown scoring mode: {mode}")
