#!/usr/bin/env python3
"""Minimal local load/generate probe for the designated Qwen3.5 models."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()

    def emit(stage: str, **extra: object) -> None:
        event = {"stage": stage, "model": args.model, "four_bit": args.load_in_4bit, "time": time.time(), **extra}
        line = json.dumps(event, sort_keys=True)
        print(line, flush=True)
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with args.log.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps({"status": "running", **event}, indent=2) + "\n", encoding="utf-8")

    model = processor = None
    emit("starting")
    try:
        import torch
        emit("torch_imported", cuda_available=torch.cuda.is_available())
        from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig
        emit("transformers_imported")
        quantization = None
        if args.load_in_4bit:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        emit("loading_processor")
        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
        emit("loading_model")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = AutoModelForMultimodalLM.from_pretrained(
            args.model,
            device_map={"": 0} if torch.cuda.is_available() else "auto",
            torch_dtype=torch.bfloat16,
            quantization_config=quantization,
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).eval()
        emit("model_loaded")
        messages = [{"role": "user", "content": [{"type": "text", "text": "Reply with exactly: ready"}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        inputs = inputs.to("cuda:0" if torch.cuda.is_available() else model.device)
        emit("generating")
        with torch.inference_mode(): output = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        result = {"status": "passed", "model": args.model, "four_bit": args.load_in_4bit, "answer": processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True), "max_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0}
    except BaseException as exc:
        result = {"status": "failed", "model": args.model, "four_bit": args.load_in_4bit, "error": repr(exc)}
        if args.report: args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        emit("failed", error=repr(exc))
        raise
    if args.report: args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    del model, processor; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
