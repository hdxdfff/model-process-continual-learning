#!/usr/bin/env python3
"""Fetch the official Qwen3.5 experiment snapshots into the shared HF cache."""

from __future__ import annotations

import argparse
from huggingface_hub import snapshot_download

MODELS = ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()
    for model in args.model or MODELS:
        path = snapshot_download(repo_id=model, resume_download=True)
        print(f"{model}={path}")


if __name__ == "__main__":
    main()
