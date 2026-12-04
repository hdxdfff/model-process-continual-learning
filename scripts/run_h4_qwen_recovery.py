#!/usr/bin/env python3
"""Repeat the matched H4 recovery contrast on the pinned real Qwen3 backend."""
from __future__ import annotations

import argparse
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts.run_h4_recovery import CASES, all_trials, digest, worker, write_json

REAL_SEEDS = (74101, 74102)
REAL_CASES = {case: CASES[case] for case in ("clean", "first-submit", "learn-commit")}
WEIGHTS = "adapters.safetensors"


def math_prompt(backend, value):
    return backend.prompt(
        f"For x = {value}, compute (x times x plus floor(x divided by 3)) modulo 4. "
        "Map 0 to A, 1 to B, 2 to C, and 3 to D. Give only the corresponding letter."
    )


def child(directory, seed, stop, mode, model):
    with (directory / "worker.log").open("xb") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        import torch
        import transformers
        from mpbench.h1_qwen import load_backend

        began = time.monotonic_ns()
        backend = load_backend(model, seed, "cuda")
        write_json(directory / "model.json", {
            "base": backend.base_ref.to_dict(), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
            "load_us": (time.monotonic_ns() - began) // 1000,
        })
        worker(directory, seed, stop, mode, backend=backend, prompt=math_prompt, adapter_key=WEIGHTS)


def launch(directory, seed, *, stop=None, mode="reference", context, model):
    directory.mkdir(parents=True, exist_ok=True)
    child_process = context.Process(target=child, args=(directory, seed, stop, mode, model))
    child_process.start()
    child_process.join()
    expected = 0 if stop in {None, "clean"} else -signal.SIGKILL
    if child_process.exitcode != expected or (stop and not (directory / "cut.json").exists()):
        raise RuntimeError(f"{directory}: expected controlled exit {expected}, got {child_process.exitcode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve()
    if subprocess.check_output(["git", "status", "--porcelain", "--", source], text=True).strip():
        raise ValueError("commit the real model launcher before running the frozen cohort")
    # Preload Python libraries once. CUDA remains uninitialized in the fork server.
    mp.set_forkserver_preload(["mpbench.h1_qwen", "scripts.run_h4_qwen_recovery"])
    context = mp.get_context("forkserver")
    submission = partial(launch, context=context, model=args.model)
    meta = {"kind": "real-qwen3", "model_revision": args.model.resolve().name,
            "qwen_launcher_sha256": digest(source.read_bytes())}
    all_trials(args.output, seeds=REAL_SEEDS, cases=REAL_CASES, launch=submission, adapter_key=WEIGHTS, metadata=meta)


if __name__ == "__main__":
    main()
