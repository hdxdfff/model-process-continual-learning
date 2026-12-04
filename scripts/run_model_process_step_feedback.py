"""Register and execute matched continual learning with legal typed feedback."""

from argparse import ArgumentParser
from hashlib import sha256
from os import getpid
from pathlib import Path
from secrets import randbelow, token_hex
from subprocess import check_output
from time import monotonic

from mpbench.h1_workload import Task
from scripts.audit_model_process_semantic_transfer import TARGET
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put, seal_reads
from scripts.model_process_step_feedback import (
    ARMS, MAX_TOKENS, TRAIN_INPUTS, VERSION, assessor, dataset, parse_target, past_shapes, question,
)
from scripts.verify_model_process_cycle_study import lookup_object, read


FILES = (
    "scripts/model_process_step_feedback.py",
    "scripts/model_process_step_backend.py",
    "scripts/run_model_process_step_feedback.py",
    "scripts/verify_model_process_step_feedback.py",
    "scripts/audit_model_process_semantic_transfer.py",
    "scripts/verify_model_process_cycle_study.py",
    "scripts/run_model_process_delayed_qualification.py",
    "scripts/model_process_cycle_workload.py",
    "scripts/run_h1_development.py",
    "scripts/probe_factorial_bottleneck.py",
    "src/model_process/neural.py",
    "src/model_process/runtime.py",
    "src/model_process/store.py",
    "src/model_process/records.py",
    "src/mpbench/h1_workload.py",
    "src/mpbench/stream_ledger.py",
    "src/mpbench/h1_evaluator.py",
    "docs/model-process-step-feedback.md",
)


def hashes():
    return {name: file_hash(Path(name)) for name in FILES}


def budget(cycles):
    calls = cycles * (TASKS + 1) + 3
    rows = cycles * (TASKS + 2) + 3
    return {"forward_calls": calls, "forward_sequences": rows, "forward_tokens": rows*MAX_TOKENS,
            "forward_padded": rows*MAX_TOKENS, "backward_sequences": 2*cycles,
            "backward_padded": 2*cycles*MAX_TOKENS, "train_tokens": 2*cycles*MAX_TOKENS,
            "receipt_calls": cycles*TASKS, "retrieved_examples": 0}


def register(root, retention, bridge, engineering, previous):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    assert engineering == (previous is None)
    duration, count = (12, 1) if engineering else (100, 3)
    candidates = past_shapes(retention, bridge, previous)
    root.mkdir()
    put(root/"excluded.json", sorted(candidates))
    put(root/"method.json", {
        "version": VERSION, "files": hashes(), "base": TARGET, "cycles": duration,
        "boundaries": [duration//2, duration], "arms": ARMS, "engineering": engineering,
        "new_histories": count, "budget": budget(duration), "n_held_each": 96,
        "source": {"retention": file_hash(retention/"registration.json"),
                   "transfer": file_hash(bridge/"registration.json"),
                   "engineering": file_hash(previous/"registration.json") if previous else None},
        "exclusion": file_hash(root/"excluded.json"), "prior_geometries": len(candidates),
        "primary": "new-family normalized terminal answers from terminal checkpoints",
        "schedule": "same first two receipts, one paired-row update per cycle",
    })
    offset = 4_325_800_000 if engineering else 4_325_100_000
    seeds = set()
    while len(seeds) < count:
        seeds.add(offset+randbelow(400_000))
    cohorts = []
    for seed in sorted(seeds):
        folder = root/"cohorts"/str(seed)
        folder.mkdir(parents=True)
        sheets = dataset(seed, token_hex(24), candidates, duration)
        objects = {}
        for name, contents in zip(("public", "evaluator", "audit-public", "audit-private"), sheets, strict=True):
            item = folder/f"{name}.json"
            put(item, contents)
            if name in ("evaluator", "audit-private"):
                item.chmod(0o600)
            objects[name] = file_hash(item)
        cohorts.append({"seed": seed, "objects": objects})
    put(root/"registration.json", {"method": file_hash(root/"method.json"), "cohorts": cohorts})
    print("REGISTERED", file_hash(root/"registration.json"), sorted(seeds), flush=True)


def inputs(root):
    method = read(root/"method.json")
    registry = read(root/"registration.json")
    assert registry["method"] == file_hash(root/"method.json")
    assert method["files"] == hashes() and method["base"] == TARGET and method["arms"] == list(ARMS)
    assert method["new_histories"] == len(registry["cohorts"])
    assert method["budget"] == budget(method["cycles"])
    return method, registry


def digest(model):
    return {key: sha256(value).hexdigest() for key, value in model.snapshot().items()}


def encode(model, task, view):
    text, size = question(task, view)
    return model.prompt(text), size


def units(lengths, width, training=False):
    out = {"forward_calls": 1, "forward_sequences": len(lengths), "forward_tokens": sum(lengths),
           "forward_padded": len(lengths)*width}
    if training:
        out.update(backward_sequences=len(lengths), backward_padded=len(lengths)*width,
                   train_tokens=sum(lengths))
    return out


def best(values):
    return max(range(len(values)), key=values.__getitem__)


def witness(process, ledger, observation):
    n = process.backend.length(observation)
    cost = units([n], n)
    attempt = ledger.begin("probe", cost)
    probability = process.infer(observation)
    ledger.finish(attempt, cost, {"resume_witness": probability})
    return probability


def learn(process, ledger, tasks, cycle, arm):
    primary, auxiliary = cycle*TASKS, cycle*TASKS+1
    first, second = (ledger.experience(step) for step in (primary, auxiliary))
    backend = process.backend
    a = parse_target(first.target)
    b = parse_target(second.target)
    assert a["id"] == tasks[primary].task_id and b["id"] == tasks[auxiliary].task_id
    final_text, _ = encode(backend, tasks[auxiliary], "verbal")
    step_text, step_cap = encode(backend, tasks[auxiliary], "step")
    lengths = [backend.length(text) for text in (first.observation, final_text, step_text)]
    width = ((max(lengths)+15)//16)*16
    assert width <= MAX_TOKENS and second.observation == final_text
    prompt, view, cap = (step_text, "step", step_cap) if arm == "steps" else (final_text, "verbal", 4)
    measured = units([lengths[0], backend.length(prompt)], width, training=True)
    attempt = ledger.begin("learn", measured, step=primary)
    process.observe(first)
    backend.training = (prompt, view, b, width, cap)
    try:
        publication = process.learn(first.episode_id, lambda _: {"fixed_schedule": 0.0}, max_drop=0.)
    finally:
        backend.training = None
    assert publication["accepted"] and publication["metrics"]["windows"] == width
    assert publication["metrics"]["row_input_tokens"] == [lengths[0], backend.length(prompt)]
    data = {"primary": first.episode_id, "secondary": second.episode_id, "source_steps": [primary, auxiliary],
            "candidate_lengths": lengths, "cost": measured, "metrics": publication["metrics"]}
    ledger.finish(attempt, measured, {"learned_commit": publication["commit"], **data})
    return data


def setup_torch(seed):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch


def run(root, seed, arm, until, weights):
    from model_process import ModelProcess, ProcessStore
    from mpbench.stream_ledger import open_stream
    from scripts.model_process_step_backend import StepBackend
    from scripts.run_h1_development import deliver

    start = monotonic()
    torch = setup_torch(seed)
    method, registration = inputs(root)
    entry, = (item for item in registration["cohorts"] if item["seed"] == seed)
    directory = root/"cohorts"/str(seed)
    guarded = seal_reads(root/"cohorts"/str(row["seed"])/f"{name}.json" for row in registration["cohorts"]
                         for name in ("evaluator", "audit-public", "audit-private"))
    assert file_hash(directory/"public.json") == entry["objects"]["public"]
    tasks = [Task(**item) for item in read(directory/"public.json")["stream"]]
    folder = root/"runs"/str(seed)/arm
    folder.mkdir(parents=True, exist_ok=True)
    store = ProcessStore(folder/"state")
    backend = StepBackend(weights, seed)
    process_id = f"steps-{seed}-{arm}"
    goals = {"protocol": VERSION, "input": file_hash(root/"registration.json"), "arm": arm}
    saved = sorted(folder.glob("session-*.json"))
    if saved:
        earlier = read(saved[-1])
        assert earlier["pid"] != getpid() and earlier["state"]["goals"] == goals
        first = earlier["until"]
        process = ModelProcess.resume(store, process_id, backend)
        assert process.commit == earlier["head"] and digest(backend) == earlier["snapshot"]
    else:
        first = 0
        process = ModelProcess.spawn(store, backend, process_id, goals=goals)
        put(folder/"initial.json", {"head": process.commit, "snapshot": digest(backend),
                                    "base": backend.base_ref.to_dict()})
    assert until == next(number for number in method["boundaries"] if number > first)
    resumed = None
    observation = encode(backend, tasks[0], "verbal")[0]
    with open_stream(store, process_id, [t.task_id for t in tasks], DELAY, method["budget"], goals) as ledger:
        assert ledger.snapshot()["cursor"] == first*TASKS
        if saved:
            resumed = witness(process, ledger, observation)
            assert resumed == earlier["witness"]
        with assessor(directory/"evaluator.json", store.root/"metadata.sqlite", entry["objects"]["evaluator"]) as evaluator:
            for cycle in range(first, until):
                forecasts = []
                for step in range(cycle*TASKS, (cycle+1)*TASKS):
                    deliver(ledger, evaluator)
                    prompt, _ = encode(backend, tasks[step], "verbal")
                    length = backend.length(prompt)
                    cost = units([length], length)
                    intent = ledger.begin("predict", cost, step=step)
                    probability = process.infer(prompt)
                    action = str(best(probability))
                    ledger.submit(intent, prompt, action, cost)
                    forecasts.append({"step": step, "id": tasks[step].task_id,
                                      "probability": probability, "action": action})
                deliver(ledger, evaluator)
                update = learn(process, ledger, tasks, cycle, arm)
                put(folder/f"cycle-{cycle+1:03d}.json", {"cycle": cycle+1, "head": process.commit,
                    "forecasts": forecasts, "update": update})
                if cycle+1==until or (cycle+1)%20==0:
                    print("CYCLE", seed, arm, cycle+1, flush=True)
            if until == method["cycles"]:
                ledger.drain_clock()
                deliver(ledger, evaluator)
                put(folder/"ledger.json", ledger.records())
        test = witness(process, ledger, observation)
        state = digest(backend)
        process.hibernate()
        charges = ledger.snapshot()
    put(folder/f"session-{until:03d}.json", {
        "pid": getpid(), "from": first, "until": until, "state": process.state, "head": process.commit,
        "snapshot": state, "witness": test, "resumed_witness": resumed, "blocked": guarded,
        "charged": charges["charged"], "measured": charges["measured"], "seconds": round(monotonic()-start,6),
        "peak_cuda_bytes":torch.cuda.max_memory_allocated(),
    })


def predict(net, requests, per_call=4):
    output = []
    for offset in range(0, len(requests), per_call):
        batch = requests[offset:offset+per_call]
        prompts = [prompt for _, prompt, _ in batch]
        numbers = [cap for _, _, cap in batch]
        probs = net.probabilities(prompts, numbers)
        lengths = [net.length(text) for text in prompts]
        width = max(lengths)
        for (key, prompt, cap), probability, length in zip(batch, probs, lengths, strict=True):
            assert len(probability) == cap
            output.append({"id": key, "p": probability, "tokens": length, "padded": width,
                           "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest()})
    return output


def rag_requests(net, held, stream, ledger):
    released = ledger["submissions"]
    choices = []
    refs = []
    for query in held:
        request = question(query, "verbal")[0]
        possible = [index for index, row in enumerate(released)
                    if row["receipt"] and stream[index].domain == query.domain]
        possible.sort(key=lambda index: (stream[index].protocol == query.protocol, index), reverse=True)
        fallback = net.prompt(request)
        source = None
        for i in possible:
            past = stream[i]
            payload = parse_target(released[i]["receipt"]["verified_target"])
            assert payload["id"] == past.task_id and released[i]["release_clock"] <= len(stream)+DELAY
            truth = f"Verified result digit {payload['terminal']}. Verified "
            truth += (f"intermediate remainder {payload['intermediate']}." if payload["kind"] == "midpoint"
                      else f"selected row number {payload['intermediate']}.")
            phrase = "One already verified example\n" + question(past,"verbal")[0] + "\n" + truth
            phrase += "\n\nNow solve this new problem\n" + request
            prompt = net.prompt(phrase)
            if len(net.tokens_for(prompt)) <= MAX_TOKENS:
                fallback, source = prompt, i
                break
        choices.append((query.task_id, fallback, 4))
        refs.append({"id": query.task_id, "source": source})
    return choices, refs


def capture(root, seed, weights):
    from scripts.model_process_step_backend import StepBackend

    started = monotonic()
    setup_torch(seed)
    method, registry = inputs(root)
    entry, = (row for row in registry["cohorts"] if row["seed"] == seed)
    home = root/"cohorts"/str(seed)
    guarded = seal_reads(root/"cohorts"/str(row["seed"])/f"{name}.json" for row in registry["cohorts"]
                         for name in ("audit-private", "evaluator"))
    assert file_hash(home/"audit-public.json") == entry["objects"]["audit-public"]
    assert file_hash(home/"public.json") == entry["objects"]["public"]
    held = [Task(**row) for row in read(home/"audit-public.json")["audit"]]
    stream = [Task(**row) for row in read(home/"public.json")["stream"]]
    net = StepBackend(weights, seed)
    req = {k: [(row.task_id, *encode(net, row, k)) for row in held] for k in TRAIN_INPUTS}
    recorded = {}
    control = None
    for arm in ARMS:
        folder = root/"runs"/str(seed)/arm
        store = folder/"state"
        initial = read(folder/"initial.json")
        assert initial["base"] == net.base_ref.to_dict()
        if control is None:
            control = initial["snapshot"]
            net.restore({k: lookup_object(store, d) for k,d in control.items()})
            assert digest(net) == control
            starting = {view: predict(net, values) for view, values in req.items()}
            prompts, refs = rag_requests(net, held, stream, read(folder/"ledger.json"))
            rag = predict(net, prompts)
            assert digest(net) == control
        else:
            assert control == initial["snapshot"]
        series = {}
        for stop in method["boundaries"]:
            seal = read(folder/f"session-{stop:03d}.json")
            net.restore({k: lookup_object(store,d) for k,d in seal["snapshot"].items()})
            assert digest(net) == seal["snapshot"]
            panels = req if stop == method["cycles"] else {"verbal": req["verbal"]}
            series[str(stop)] = {"head": seal["head"], "snapshot": seal["snapshot"],
                                 "forecast": {k: predict(net,v) for k,v in panels.items()}}
            assert digest(net) == seal["snapshot"]
        recorded[arm] = series
    put(root/f"forecast-{seed}.json", {"registration": file_hash(root/"registration.json"), "seed": seed,
        "guarded": guarded, "frozen": starting, "frozen_snapshot": control, "rag": rag, "rag_sources": refs,
        "learned": recorded, "time":round(monotonic()-started,6)})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("register", "run", "capture"))
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--retention", type=Path)
    p.add_argument("--bridge", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--engineering", action="store_true")
    p.add_argument("--model", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--until", type=int)
    a = p.parse_args()
    if a.phase == "register":
        register(a.study, a.retention, a.bridge, a.engineering, a.previous)
    elif a.phase == "run":
        run(a.study, a.seed, a.arm, a.until, a.model)
    else:
        capture(a.study, a.seed, a.model)


if __name__ == "__main__":
    main()
