#!/usr/bin/env python3
"""Print only reproducibility-relevant GPU and model-library facts."""

from __future__ import annotations

import importlib.util
import platform


def main() -> None:
    print(f"python={platform.python_version()}")
    for package in ("torch", "transformers", "peft", "accelerate", "datasets"):
        spec = importlib.util.find_spec(package)
        print(f"{package}={'available' if spec else 'missing'}")
    if importlib.util.find_spec("torch"):
        import torch

        print(f"torch_version={torch.__version__}")
        print(f"cuda_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda_device={torch.cuda.get_device_name(0)}")
            print(f"cuda_memory_bytes={torch.cuda.get_device_properties(0).total_memory}")


if __name__ == "__main__":
    main()
