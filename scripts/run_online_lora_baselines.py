#!/usr/bin/env python3
"""Match exposed histories while contrasting single LoRA and EMA replay."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import subprocess
import time
from types import MethodType

from model_process import ModelProcess, ProcessStore, TrainingExample
from mpbench.stream_ledger import open_stream
from scripts.run_factorial_qwen_screen import prompt
from scripts.run_frozen_retrieval_baselines import SEEDS, infer, sha
from scripts.run_h1_development import assessor, deliver, gate_cost
from scripts.run_revisit_feedback_baseline import ARCHIVE_LIMIT, DELAY, tape
from scripts.train_h1_audit_histories import save_json

MODES = ("single-lora", "ilora-adapted")
BUDGET = {"inference_calls": 500, "input_tokens": 500 * 1024, "receipt_calls": 100,
          "gate_calls": 64, "train_steps": 20, "train_tokens": 60 * 1024,
          "teacher_tokens": 60 * 1024}


def install_ilora(backend):
    import torch
    from torch.nn import functional as F

    def forward(layer, value):
        adapter = layer.slow if layer.use_ema else layer.fast
        return layer.base(value) + adapter(value)

    for layer in backend.layers.values():
        layer.use_ema = False
        layer.slow.load_state_dict(layer.fast.state_dict())
        layer.forward = MethodType(forward, layer)

    def fit(examples, steps):
        if len(examples) != 1 or steps != 1:
            raise ValueError("the comparison is preregistered for one current receipt and one step")
        training = [backend._batch(example) for example in [*examples, *backend.rehearsal]]
        stable = []
        try:
            for layer in backend.layers.values():
                layer.use_ema = True
            with torch.no_grad():
                for batch in training[1:]:
                    result = backend.model(**batch, output_hidden_states=True)
                    stable.append(result.hidden_states[-1].detach().cpu())
        finally:
            for layer in backend.layers.values():
                layer.use_ema = False

        optimizer = backend.fast_optimizer
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for i, batch in enumerate(training):
            result = backend.model(**batch, output_hidden_states=i > 0)
            if stable:
                ce_weight = .5 if i == 0 else .5 / len(stable)
            else:
                ce_weight = 1.
            loss = ce_weight * result.loss
            if i > 0:
                target = stable[i - 1].to(backend.device).float()
                loss = loss + F.mse_loss(result.hidden_states[-1].float(), target) / len(stable)
            if not torch.isfinite(loss):
                raise ValueError("the I-LoRA adaptation produced nonfinite loss")
            loss.backward()
            total += float(loss.detach().cpu())
        torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], 1.)
        optimizer.step()
        with torch.no_grad():
            for layer in backend.layers.values():
                for slow, fast in zip(layer.slow.parameters(), layer.fast.parameters(), strict=True):
                    slow.lerp_(fast, .75)
        optimizer.zero_grad(set_to_none=True)
        return {"losses": [total], "examples": len(training), "trained_state": "working-and-ema"}

    backend.update_fast = fit


def materialize(seed, directory):
    stream, truth = tape(seed)
    pool, gate_truth = tape(seed + 20000)
    gates = []
    for cycle in range(4):
        region = [task for task in pool if gate_truth[task["id"]]["cycle"] == cycle]
        current = [task for task in region if gate_truth[task["id"]]["lane"] == "current"]
        revisits = [task for task in region if gate_truth[task["id"]]["lane"] == "revisit"]
        gates.extend([*current[:4], *revisits[:4]])
    directory.mkdir(parents=True, exist_ok=True)
    public, private = directory / "public.json", directory / "evaluator.json"
    save_json(public, {"stream": stream, "gate": gates})
    save_json(private, {"stream": [{"task_id": t["id"], "label": truth[t["id"]]["correct"]} for t in stream],
                       "gate": [{"task_id": t["id"], "label": gate_truth[t["id"]]["correct"]} for t in gates]})
    return public, private


def render(backend, task):
    return backend.prompt(prompt(task, task, "normalized", len(task["support"])))


def reservoir(rows, step, seed):
    rng = random.Random(f"reservoir:{seed}")
    pool = []
    for seen, row in enumerate(r for r in rows if r["step"] < step):
        if len(pool) < ARCHIVE_LIMIT:
            pool.append(row)
        else:
            replacement = rng.randrange(seen + 1)
            if replacement < ARCHIVE_LIMIT:
                pool[replacement] = row
    return random.Random(f"draw:{seed}:{step}").sample(pool, min(len(pool), 2))


def train_due(process, ledger, evaluator, gate, seed, mode):
    backend = process.backend
    records = ledger.records()
    rows = [row for row in records["submissions"] if row["receipt"] and row["receipt"]["verified_target"]]
    attempted = {row["step"] for row in records["attempts"] if row["kind"] == "learn"
                 and row["status"] in {"done", "recovered"}}
    for row in rows:
        step = row["step"]
        if step in attempted or (step + 1) % 5 != 0:
            continue
        replay = [TrainingExample(item["observation"], " " + item["receipt"]["verified_target"])
                  for item in reservoir(rows, step, seed)]
        released = ledger.experience(step)
        experience = replace(released, target=" " + released.target)
        examples = [experience.example(), *replay]
        counts = [backend.tokens(e.prompt) + backend.tokens(e.target) + 1 for e in examples]
        if any(n > 1024 for n in counts):
            raise ValueError("a training context exceeds the shared context limit")
        cycle = step // 25
        gate_examples = gate[cycle * 8:(cycle + 1) * 8]
        prompts = {task["id"]: render(backend, task) for task in gate_examples}
        cost = {**gate_cost(backend, {key: data + "Answer:" for key, data in prompts.items()}, 2),
                "train_steps": 1, "train_tokens": sum(counts),
                "teacher_tokens": sum(counts if mode == "single-lora" else counts[1:])}
        attempt = ledger.begin("learn", cost, step=step)
        process.observe(experience)
        backend.rehearsal = tuple(replay)
        try:
            def gatekeeper(model):
                result = evaluator("gate", attempt, predictions={key: infer(model, [text])
                                                                 for key, text in prompts.items()})
                return {"accuracy": result["correct"] / result["total"]}

            outcome = process.learn(experience.episode_id, gatekeeper, max_drop=.03)
        finally:
            backend.rehearsal = ()
        ledger.finish(attempt, cost, {**outcome, "replay_examples": len(replay)})


def condition(backend, directory, public, private, identity, mode, seed):
    directory.mkdir(parents=True)
    if mode == "ilora-adapted":
        install_ilora(backend)
    store = ProcessStore(directory / "store")
    process = ModelProcess.spawn(store, backend, mode)
    start = sha(backend.snapshot()["adapters.safetensors"])
    stream, gate = public["stream"], public["gate"]
    with open_stream(store, mode, [t["id"] for t in stream], DELAY, BUDGET, identity) as ledger:
        with assessor(private, store.root / "metadata.sqlite", identity["evaluator_sha256"]) as evaluator:
            while ledger.snapshot()["cursor"] < len(stream):
                deliver(ledger, evaluator)
                train_due(process, ledger, evaluator, gate, seed, mode)
                step = ledger.snapshot()["cursor"]
                request = render(backend, stream[step])
                estimate = backend.tokens(request + "Answer:")
                if estimate > 1024:
                    raise ValueError("prediction exceeds the shared budget")
                cost = {"inference_calls": 1, "input_tokens": estimate}
                attempt = ledger.begin("predict", cost, step=step)
                action = infer(backend, [request])
                ledger.submit(attempt, request + "Answer:", action, cost)
            ledger.drain_clock()
            deliver(ledger, evaluator)
            train_due(process, ledger, evaluator, gate, seed, mode)
        state, records = ledger.snapshot(), ledger.records()
    end = sha(backend.snapshot()["adapters.safetensors"])
    process.hibernate()
    return {"identity": identity, "start": start, "end": end, "state": state,
            "first_correct": sum(r["receipt"]["correct"] for r in records["submissions"]), **records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    import torch
    from mpbench.h1_qwen import load_backend

    args.output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    save_json(args.output / "method.json", {"commit": commit, "budget": BUDGET, "modes": MODES, "seeds": SEEDS})
    for seed in SEEDS:
        public, private = materialize(seed, args.output / "cohorts" / str(seed))
        payload = json.loads(public.read_bytes())
        for mode in MODES:
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            backend = load_backend(args.model, seed, "cuda")
            identity = {"seed": seed, "commit": commit, "mode": mode, "base": backend.base_ref.to_dict(),
                        "public_sha256": sha(public.read_bytes()), "evaluator_sha256": sha(private.read_bytes())}
            run = args.output / "runs" / str(seed) / mode
            report = condition(backend, run, payload, private, identity, mode, seed)
            report.update(wall_seconds=time.monotonic() - started,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated())
            save_json(run / "report.json", report)
            print(seed, mode, report["first_correct"], flush=True)


if __name__ == "__main__":
    main()
