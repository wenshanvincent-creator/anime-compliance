#!/usr/bin/env python3
"""Run fine-tune + build indices + compare against baseline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune pipeline runner.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-regression", action="store_true")
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="CPU 友好参数：epochs=2, batch-size=4",
    )
    args = parser.parse_args()

    if args.cpu:
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 4)

    if not args.skip_train:
        run(
            [
                PYTHON,
                "scripts/07_finetune_clip.py",
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
            ]
        )

    run([PYTHON, "scripts/08_build_finetuned_index.py", "--multimodal-alpha", "1.0"])
    run([PYTHON, "scripts/10_build_regional_index.py", "--artifacts-dir", "artifacts/finetuned"])

    if not args.skip_regression:
        run(
            [
                PYTHON,
                "scripts/05_eval_regression.py",
                "--scheme",
                "H_finetuned",
                "--compare",
                "artifacts/eval/baseline_H_finetuned.json",
                "--failures-only",
            ]
        )

    run(
        [
            PYTHON,
            "scripts/06_compare_schemes.py",
            "--image-dir",
            "test_img",
            "--schemes",
            "A_visual_hybrid,H_finetuned",
        ]
    )


if __name__ == "__main__":
    main()
