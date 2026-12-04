#!/usr/bin/env python3
"""Train a genuine private Qwen adapter to emit bounded feedback actions."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import subprocess

import numpy as np

from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_delayed_skill_return import run, world
from scripts.run_autonomy_long_term_distillation import descriptor
from scripts.run_autonomy_predictive_budget import future_guidance, plan
from scripts.run_targeted_table_development import backend
from scripts.run_targeted_table_schedule import read, sha
from scripts.train_h1_audit_histories import save_json

SEEDS = (105461, 105462, 105463)
TRAIN_LIMIT = (45, 12, 10, 12, 10, 12, 12, 12, 9, 58)
SOURCES = ("docs/autonomy-physical-controller-distillation.md", "scripts/run_autonomy_physical_controller_distillation.py",
           "scripts/run_autonomy_long_term_distillation.py", "scripts/run_autonomy_delayed_skill_return.py")
TEACHER_SHA = "97fe79409b7c6560024c1221cb56f487c8173074931a28cb8fd05bb59b0d19d7"
ACTIONS = tuple(map(str, range(10)))


def surface(features):
    stats = np.asarray(features)
    confidence = ",".join(f"{v:.2f}" for v in stats[10:18])
    load = ",".join(f"{v:.2f}" for v in stats[18:26])
    delay = round(9 * stats[3])
    spent = round(5 * stats[2])
    phase = int(stats[4:8].argmax())
    clock = round(25 * stats[0])
    return (
        "Choose one learning action for a stream of checked programs. "
        "Spend feedback to improve first answers now and preserve useful skills. "
        "0 verifies the current code. Actions 1 to 8 verify the matching primitive. 9 waits.\n"
        f"Workload {phase+1}. Item {clock+1} of 25. Used {spent} of 5 checks. Feedback lag {delay}. "
        f"Code confidence {stats[8]:.2f}.\n"
        f"Eight primitive probabilities in action order [{confidence}]. "
        f"Current workload shares [{load}].\n"
        "Output only one action digit."
    )


def grammar(net):
    import torch

    suffixes = [net.tokenizer.encode(" " + action, add_special_tokens=False) for action in ACTIONS]
    prefix = []
    while min(map(len, suffixes)) > 1 and len({ids[0] for ids in suffixes}) == 1:
        prefix.append(suffixes[0][0])
        suffixes = [ids[1:] for ids in suffixes]
    if any(len(ids) != 1 for ids in suffixes) or len({ids[0] for ids in suffixes}) != len(ACTIONS):
        raise ValueError("controller actions must be distinct at one physical decoding position")
    allowed = torch.tensor([ids[0] for ids in suffixes], device=net.device)
    return prefix, allowed


def physical(net, features, alignment):
    import torch

    prefix, readout = alignment
    text = net.prompt(surface(features)) + "Action:"
    ids = net.tokenizer.encode(text, add_special_tokens=False) + prefix
    if not ids or len(ids) >= net.config.max_length:
        raise ValueError("bounded controller state exceeds the common model context")
    evidence = net.model(input_ids=torch.tensor([ids], device=net.device),
                         use_cache=False, logits_to_keep=1)
    logits = evidence.logits[0, -1].index_select(0, readout).float()
    return logits, len(ids), sha(text.encode())


def choose_training(sample):
    actions = np.asarray(sample["learned_actions"])
    features = np.asarray(sample["learned_features"])
    if features.shape != (len(actions), 42):
        raise ValueError("freeze the declared lawful controller state interface")
    rng = np.random.default_rng(105460)
    selected = []
    for i, quantity in enumerate(TRAIN_LIMIT):
        eligible = np.nonzero(actions == i)[0]
        selected.extend(rng.permutation(eligible)[:quantity].tolist())
    held = [i for i in range(len(actions)) if i not in set(selected)]
    return features, actions, selected, held


def fit_qwen(net, features, answer, selected, alignment):
    import torch

    rng = np.random.default_rng(105460)
    optim = net.fast_optimizer
    meter = []
    for cycle in range(2):
        path = rng.permutation(selected).tolist()
        for offset in range(0, len(path), 12):
            piece = path[offset:offset + 12]
            optim.zero_grad(set_to_none=True)
            tokens, loss_sum = 0, 0.
            for i in piece:
                scores, size, _ = physical(net, features[i], alignment)
                loss = -scores.log_softmax(0)[int(answer[i])]
                if not torch.isfinite(loss):
                    raise FloatingPointError("true controller gradient diverged")
                (loss / len(piece)).backward()
                loss_sum += float(loss.detach())
                tokens += size
            torch.nn.utils.clip_grad_norm_([p for group in optim.param_groups for p in group["params"]], 1.)
            optim.step()
            optim.zero_grad(set_to_none=True)
            meter.append({"epoch": cycle, "tokens": tokens, "backwards": len(piece), "loss": loss_sum / len(piece)})
        print("physical controller trained epoch",cycle+1,flush=True)
    return meter


def pilot(args):
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier

    if args.model.resolve().name != QWEN2 or sha(args.teacher.read_bytes()) != TEACHER_SHA:
        raise ValueError("use the locked physical base and exclusively development-based teacher")
    if subprocess.check_output(["git", "status", "--porcelain", "--", *SOURCES], text=True).strip():
        raise ValueError("controller state, prompts and verifier must be frozen before training")
    args.output.mkdir(parents=True, exist_ok=False)
    teacher = read(args.teacher)
    design, target, selected, held = choose_training(teacher)
    save_json(args.output / "method.json", {"seeds": list(SEEDS), "teacher_sha": TEACHER_SHA,
              "sources": {p: sha(Path(p).read_bytes()) for p in SOURCES}, "training_rows": selected,
              "training_distribution": {str(k):v for k,v in Counter(int(target[i]) for i in selected).items()}})
    torch.manual_seed(105460)
    net = backend(args.model)
    initial = net.snapshot()
    alignment = grammar(net)
    model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=11, min_samples_leaf=12,
                                           l2_regularization=3., random_state=105460)
    model.fit(design[selected], target[selected])
    expected, next_cycle = future_guidance()
    cases = {}
    held_rows = np.random.default_rng(105459).permutation(held)[:80].tolist()

    def sealed_run(physical_mode):
        subset = "frozen-qwen" if physical_mode == "frozen" else "private-qwen"
        for seed in SEEDS:
            rows = cases.setdefault(str(seed), {})
            ledger = []

            def action(clock, state, paid, context):
                vector = descriptor(clock, state, paid, context)
                with torch.inference_mode():
                    readout, used, prompt = physical(net, vector, alignment)
                scores = readout.cpu().numpy()
                pick = int(scores.argmax())
                ledger.append({"clock":clock,"tokens":used,"prompt":prompt,"scores":scores.tolist(),"selected":pick})
                return None if pick == 9 else pick

            fixture = world(seed,20)
            outcome = run(fixture,"phase-rule",(.35,.25,.17),policy=action)
            rows[subset] = {**outcome,"meter":ledger}
            print(seed,subset,outcome["correct"],outcome["paid"],len(ledger),flush=True)

        frozen_eval = []
        with torch.inference_mode():
            for i in held_rows:
                logits, used, prompt = physical(net, design[i], alignment)
                frozen_eval.append({"row":i,"prompt":prompt,"target":int(target[i]),"selected":int(logits.argmax()),"tokens":used})
        save_json(args.output / f"{subset}.json",{"rollouts":{s:r[subset] for s,r in cases.items()},"teacher_holdback":frozen_eval})

    sealed_run("frozen")
    net.restore(initial)
    bill = fit_qwen(net, design, target, selected, alignment)
    adapter = net.snapshot()
    save_json(args.output / "training.json", {"steps": bill, "adapter_sha": sha(adapter["adapters.safetensors"])})
    sealed_run("private")
    net.unload()

    def structural(clock, state, paid, context):
        decision = int(model.predict(descriptor(clock,state,paid,context)[None])[0])
        return None if decision == 9 else decision

    def greedy(clock, state, paid, context):
        return plan(expected,next_cycle,(0.,.06),"short",clock,state,paid,context)

    for seed in SEEDS:
        fixture = world(seed,20)
        row = cases[str(seed)]
        row["structural"] = run(fixture,"phase-rule",(.35,.25,.17),policy=structural)
        row["phase-rule"] = run(fixture,"phase-rule",(.35,.25,.17))
        row["short-risk"] = run(fixture,"phase-rule",(.35,.25,.17),policy=greedy)
    summary = {arm:{p:sum(trial[arm][p] for trial in cases.values()) for p in ("correct","old","paid")}
               for arm in next(iter(cases.values()))}
    save_json(args.output / "result.json", {"phase":"physical-action-policy-development","summary":summary,"runs":cases,
              "real_backward":sum(step["backwards"] for step in bill),"real_training_tokens":sum(s["tokens"] for s in bill)})
    print(summary,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "model", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    pilot(cli.parse_args())


if __name__ == "__main__":
    main()
