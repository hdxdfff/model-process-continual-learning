"""Actual isolated Qwen composition and weak receipt learning across twenty cycles."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from scripts import run_autonomy_isolated_real_closed_loop as custody
from scripts.autonomy_online_neural_controller import snapshot_hash
from scripts.autonomy_packed_verdict_actor import ARMS, PackedActor, latent_probability, panel
from scripts.run_autonomy_delayed_skill_return import POWERS, composition, run
from scripts.run_autonomy_integrated_neural_loop import write_checkpoint
from scripts.run_targeted_table_schedule import read, sha
from scripts.train_h1_audit_histories import save_json


MODULE = "scripts.run_autonomy_packed_verdict"
CYCLES = 20
SEEDS = {110091: 0, 110092: 16, 110093: 32}
STOPS = (175, 350)
TICKETS = {clock: 0 for clock in range(0, 500, 25)} | {clock: 3 for clock in range(83, 500, 100)}
TICKETS = dict(sorted(TICKETS.items()))
FILES = ("docs/autonomy-packed-verdict.md", "scripts/run_autonomy_packed_verdict.py",
         "scripts/autonomy_packed_verdict_actor.py", "scripts/autonomy_neural_verdict_actor.py",
         "scripts/autonomy_online_neural_controller.py", "scripts/run_autonomy_isolated_real_closed_loop.py",
         "scripts/run_autonomy_integrated_neural_loop.py", "scripts/run_autonomy_delayed_skill_return.py",
         "scripts/autonomy_candidate_updates.py", "scripts/autonomy_holdout_boundary.c")


def manifest(args):
    from scripts.probe_factorial_bottleneck import QWEN2

    if args.model.resolve().name != QWEN2:
        raise ValueError("actual model revision changed")
    if subprocess.check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip():
        raise ValueError("freeze recipe before releasing independent cases")
    arm_names = (*ARMS, "adaptive-resume") if args.seed == 110092 else ARMS
    return {"files": {x: sha(Path(x).read_bytes()) for x in FILES}, "cycles": CYCLES,
            "public_seed": args.seed, "bad_receipt_count": SEEDS[args.seed], "arms": list(arm_names),
            "restart_clocks": list(STOPS) if args.seed == 110092 else [],
            "capacity_bytes": 24 * 2**20, "base": QWEN2,
            "adapter": read(args.adapter / "train-soft-control.json")["digest"],
            "tickets": [[c, v] for c, v in TICKETS.items()]}


def prepare(args):
    method = manifest(args)
    args.cycles = CYCLES
    custody.prepare(args, method)
    pub, hidden = [args.folder / name for name in ("public.json", "verifier.json")]
    data, private = read(pub), read(hidden)
    rng = np.random.default_rng(args.seed + 141)
    probes, truths = [], []
    original = {tuple(row[1]) for row in data["trace"]}
    for i in range(CYCLES):
        recorded = []
        usage = np.asarray(data["load"][i][0])
        member = int(np.dot(POWERS, private["legal_support"][str(i * 25)][1:]))
        while len(recorded) < 10:
            raw = composition(rng, usage, low=False)
            identifier = tuple(raw.tolist())
            if identifier in original:
                continue
            original.add(identifier)
            recorded.append(raw.tolist())
        probes.append(recorded)
        truths.append([row[member] for row in recorded])
    data["program_probes"] = probes
    private["semantic_probe"] = truths
    save_json(pub, data)
    save_json(hidden, private)
    os.chmod(hidden, 0o600)
    save_json(args.folder / "method.json", {"frozen": method, "public_sha": sha(pub.read_bytes()),
                                           "verifier_sha": sha(hidden.read_bytes())})


def build_net(args):
    import torch

    from scripts.run_targeted_table_development import backend

    torch.manual_seed(110090)
    return backend(args.model)


def smoke(args):
    import torch

    net = build_net(args)
    configs = [panel(net, 0, variant) for variant in range(3)]
    net.fast_optimizer.zero_grad(set_to_none=True)
    ids, positions, _ = configs[0]
    output = net.model(input_ids=torch.tensor([ids], device=net.device), use_cache=False,
                       logits_to_keep=torch.tensor(positions, device=net.device))
    assert output.logits.shape[1] == 8
    loss = output.logits[0, :, :2].float().log_softmax(-1)[:, 0].mean()
    (-loss).backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.isfinite().all() for g in net.fast_optimizer.param_groups for p in g["params"])
    print("GPU packed eight-position backward passed", [len(cfg[0]) for cfg in configs], flush=True)


def worker(args):
    for name in ("verifier.json", "method.json"):
        try:
            (args.folder / name).open("rb").close()
        except PermissionError:
            continue
        raise ValueError("learner could read a sealed scoring file")
    custody.send(sys.stdout, {"kernel": "denied"})
    public = read(args.folder / "public.json")
    trace = [(old, np.asarray(raw)) for old, raw in public["trace"]]
    workload = [(np.asarray(usage), delay) for usage, delay in public["load"]]
    tape = (trace, None, workload, {int(k): v for k, v in public["offers"].items()}, None, None)
    before = None if not args.resume else read(args.resume / "state.json")
    actor = net = None
    if args.arm != "strong":
        net = build_net(args)
        actor = PackedActor(net, "adaptive" if args.arm == "adaptive-resume" else args.arm,
                            args.adapter, [x[1] for x in trace], args.seed,
                            None if before is None else before["actor"])
        if before is not None:
            blobs = {name: (args.resume / name).read_bytes() for name in before["sha"]}
            if snapshot_hash(blobs) != before["sha"]:
                raise ValueError("cold recovery SHA changed")
            net.restore(blobs)
            if snapshot_hash(net.snapshot()) != before["sha"]:
                raise ValueError("optimizer or RNG incomplete after cold recovery")

    def transact(event, **details):
        custody.send(sys.stdout, {"event": event, **details})
        value = custody.receive(sys.stdin)
        if event == "support" and actor is not None:
            actor.remember(details["clock"], details["choice"], value)
        return value

    result = run(tape, "phase-rule", (.35, .25, .17), preset=TICKETS, receipt_error=.035, oracle=transact,
                 verdict_observer=None if actor is None else actor.receive_verdict,
                 answer_policy=None if actor is None else actor.decide, stop_at=args.stop_at,
                 checkpoint=None if before is None else before["core"])
    if actor is None:
        payload = {"submission": result, "actor": None, "probe": None, "snapshot": None}
    elif args.stop_at is not None:
        path = args.scratch / f"{args.arm}-{args.stop_at}"
        payload = {"checkpoint": write_checkpoint(path, result["checkpoint"], actor, net)}
    else:
        if actor.pending or len(actor.stage_end) != CYCLES:
            raise ValueError("lost receipt or missing per-cycle model snapshot")
        prediction = actor.program_probe(public["program_probes"])
        payload = {"submission": result, "actor": actor.records(), "probe": prediction,
                   "snapshot": snapshot_hash(net.snapshot())}
    if net is not None:
        import torch

        payload["peak_bytes"] = int(torch.cuda.max_memory_allocated(net.device))
    custody.send(sys.stdout, payload)


def endpoint(public, private, captured):
    if captured is None:
        return None
    result = {}
    for mode, state in captured.items():
        predicted, ver = [], []
        for i in range(CYCLES):
            vectors = np.asarray(public["program_probes"][i])
            weights = latent_probability(state[str(i)])
            answer = [int(np.bincount(raw, weights=weights, minlength=7).argmax()) for raw in vectors]
            predicted.append(answer)
            ver.append(sum(a == b for a, b in zip(answer, private["semantic_probe"][i], strict=True)))
        result[mode] = {"answer": predicted, "hits": ver}
    return result


def execute(args):
    if args.folder.is_relative_to(Path.cwd()) or args.scratch.is_relative_to(Path.cwd()):
        raise ValueError("run telemetry in a detached source tree outside seal and writable state")
    method = read(args.folder / "method.json")
    files = [args.folder / (name + ".json") for name in ("public", "verifier")]
    if method != {"frozen": manifest(args), "public_sha": sha(files[0].read_bytes()),
                  "verifier_sha": sha(files[1].read_bytes())}:
        raise ValueError("study commitment changed")
    public, private = map(read, files)
    spawn, env = custody.worker_launch(args, MODULE)
    results = {}
    for arm in method["frozen"]["arms"]:
        judge = custody.Verifier(public, private)
        points, pids, peaks, timeline = [], [], [], []
        restart = None
        started = time.monotonic()
        for limit in (*STOPS, None) if arm == "adaptive-resume" else (None,):
            command = [*spawn, "--arm", arm, "--scratch", str(args.scratch), "--seed", str(args.seed)]
            if limit is not None:
                command.extend(("--stop-at", str(limit)))
            if restart is not None:
                command.extend(("--resume", str(restart)))
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  env=env, bufsize=1) as worker_process:
                try:
                    if custody.receive(worker_process.stdout) != {"kernel": "denied"}:
                        raise ValueError("isolated real GPU worker did not attest denial")
                    while True:
                        request = custody.receive(worker_process.stdout)
                        if "submission" in request or "checkpoint" in request:
                            break
                        answer = judge.receipt(request)
                        timeline.append([request, answer])
                        custody.send(worker_process.stdin, answer)
                except BaseException:
                    worker_process.terminate()
                    raise
                finally:
                    worker_process.stdin.close()
                if worker_process.wait(timeout=45):
                    raise RuntimeError("isolated packed worker failed")
            pids.append(worker_process.pid)
            peaks.append(request.pop("peak_bytes", 0))
            if limit is not None:
                check = request["checkpoint"]
                restart = args.scratch / check["path"]
                cp = read(restart / "state.json")
                if (cp["core"]["next"], cp["core"]["scores"], cp["core"]["receipts"]) != (limit, judge.first, judge.support):
                    raise ValueError("recovery and independent metering disagree")
                if sha((restart / "state.json").read_bytes()) != check["sha"]:
                    raise ValueError("durable state hash changed")
                shutil.copytree(restart, args.folder / check["path"])
                points.append(check)
                print(args.seed, arm, limit, "physical worker exited and checkpoint verified", flush=True)
        if judge.support != method["frozen"]["tickets"]:
            raise ValueError("arm changed matched evidence purchases")
        eval_score = judge.finish(request["submission"])
        measure = {"execution": request, "endpoints": endpoint(public, private, request["probe"]),
                   "score": eval_score, "pids": pids, "checkpoint": points, "peak_bytes": max(peaks),
                   "elapsed": time.monotonic() - started, "transcript": timeline}
        save_json(args.folder / (arm + ".json"), measure)
        results[arm] = measure
        print(args.seed, arm, eval_score, "peak", measure["peak_bytes"], "seconds", round(measure["elapsed"], 2), flush=True)
    exact = None
    if "adaptive-resume" in results:
        regular, resumed = results["adaptive"], results["adaptive-resume"]
        exact = regular["execution"] == resumed["execution"] and regular["transcript"] == resumed["transcript"]
        if not exact or len(set(resumed["pids"])) != 3:
            raise ValueError("resumed live updates differed from the uninterrupted arm")
    save_json(args.folder / "result.json", {"seed": args.seed, "resumed_valuewise": exact,
                                          "method_sha": sha((args.folder / "method.json").read_bytes()),
                                          "arms": {k: x["score"] for k, x in results.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "prepare", "worker", "execute"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    for name in ("folder", "model", "adapter", "launcher", "wheels", "nvidia", "torch", "scratch", "resume"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--arm", choices=(*ARMS, "adaptive-resume"))
    parser.add_argument("--stop-at", type=int, choices=STOPS)
    args = parser.parse_args()
    if args.mode != "smoke":
        args.folder = args.folder.resolve()
    globals()[args.mode](args)


if __name__ == "__main__":
    main()
