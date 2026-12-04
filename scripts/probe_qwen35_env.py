#!/usr/bin/env python3
"""Report only the dependencies needed for Qwen3.5 4-bit experiments."""

from __future__ import annotations

import importlib.util
import shutil

for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "huggingface_hub"):
    print(f"{package}={'available' if importlib.util.find_spec(package) else 'missing'}")
print(f"hf={'available' if shutil.which('hf') else 'missing'}")
