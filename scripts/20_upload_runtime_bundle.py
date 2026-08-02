"""
Stage and upload the minimal online runtime pack to Hugging Face Hub.

Usage:
  .\\.venv\\Scripts\\Activate.ps1
  huggingface-cli login
  python scripts/20_upload_runtime_bundle.py --repo-id YOUR_USER/anime-compliance-runtime

Requires: huggingface_hub
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime_bootstrap import REQUIRED_MARKERS, copy_local_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload runtime artifacts to HF Hub")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Hugging Face model repo, e.g. username/anime-compliance-runtime",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create/update as a private model repo",
    )
    args = parser.parse_args()

    missing = [m for m in REQUIRED_MARKERS if not (PROJECT_ROOT / m).is_file()]
    if missing:
        raise SystemExit(
            "Missing local files (build/finetune first):\n  " + "\n  ".join(missing)
        )

    from huggingface_hub import HfApi, create_repo

    api = HfApi()
    create_repo(
        args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="anime_runtime_") as tmp:
        staging = Path(tmp)
        copy_local_bundle(staging, PROJECT_ROOT)
        readme = staging / "README.md"
        readme.write_text(
            "---\n"
            "license: other\n"
            "tags:\n"
            "- anime\n"
            "- clip\n"
            "- faiss\n"
            "---\n\n"
            "# Anime Compliance runtime pack\n\n"
            "Minimal weights + FAISS indices for online FastAPI serve. "
            "Not a legal determination of infringement.\n",
            encoding="utf-8",
        )
        print(f"Uploading staged pack to {args.repo_id} …")
        api.upload_folder(
            folder_path=str(staging),
            repo_id=args.repo_id,
            repo_type="model",
        )
    print("Done. Set RUNTIME_REPO_ID=" + args.repo_id + " on the host.")


if __name__ == "__main__":
    main()
