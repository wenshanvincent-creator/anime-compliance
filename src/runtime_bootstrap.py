"""Download minimal runtime artifacts from Hugging Face Hub when missing."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Relative paths that must exist for H_finetuned + OOD + forensic online serve.
REQUIRED_MARKERS = (
    "artifacts/finetuned_clip/model.pt",
    "artifacts/finetuned/index.faiss",
    "artifacts/finetuned/centroids.npy",
    "artifacts/finetuned/character_labels.json",
)


def artifacts_ready(root: Path | None = None) -> bool:
    base = root or PROJECT_ROOT
    return all((base / rel).is_file() for rel in REQUIRED_MARKERS)


def ensure_runtime_artifacts(root: Path | None = None) -> Path:
    """
    If RUNTIME_REPO_ID is set and local markers are missing, download the pack.

    Env:
      RUNTIME_REPO_ID  e.g. username/anime-compliance-runtime
      HF_TOKEN         optional; needed for private repos
      RUNTIME_FORCE_DOWNLOAD  if "1", re-download even when markers exist
    """
    base = root or PROJECT_ROOT
    force = os.environ.get("RUNTIME_FORCE_DOWNLOAD", "").strip() in {"1", "true", "yes"}
    if artifacts_ready(base) and not force:
        return base

    repo_id = (os.environ.get("RUNTIME_REPO_ID") or "").strip()
    if not repo_id:
        if artifacts_ready(base):
            return base
        raise FileNotFoundError(
            "Runtime artifacts missing and RUNTIME_REPO_ID is not set. "
            "Upload a pack with scripts/20_upload_runtime_bundle.py, "
            "or copy artifacts/ locally."
        )

    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    cache_dir = base / ".cache" / "runtime_hub"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[runtime] downloading {repo_id} …")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(base),
        token=token,
        allow_patterns=[
            "artifacts/finetuned_clip/**",
            "artifacts/finetuned/**",
            "artifacts/ood_gallery/**",
            "artifacts/ood_binary/**",
            "artifacts/forensic/**",
            "artifacts/character_tag_profiles.json",
        ],
    )
    if not artifacts_ready(base):
        raise FileNotFoundError(
            f"Downloaded {repo_id} but required markers still missing under {base}"
        )
    print("[runtime] artifacts ready")
    return base


def copy_local_bundle(dest: Path, root: Path | None = None) -> None:
    """Copy minimal local artifacts into dest (for upload staging)."""
    base = root or PROJECT_ROOT
    rels = [
        "artifacts/finetuned_clip/model.pt",
        "artifacts/finetuned_clip/meta.json",
        "artifacts/finetuned",
        "artifacts/ood_gallery",
        "artifacts/ood_binary",
        "artifacts/forensic",
        "artifacts/character_tag_profiles.json",
    ]
    for rel in rels:
        src = base / rel
        if not src.exists():
            continue
        out = dest / rel
        if src.is_dir():
            if out.exists():
                shutil.rmtree(out)
            shutil.copytree(src, out)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
