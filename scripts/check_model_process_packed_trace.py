"""Execute real matched-shape neural updates on authenticated trace receipts."""

from argparse import ArgumentParser
from json import loads
from pathlib import Path
from sys import stderr

from model_process.isolated_backend import serve_backend
from model_process.records import TrainingExample
from model_process.store import canonical
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import BASE
from scripts.run_model_process_paid_binding import payload
from scripts.run_model_process_paid_lora import WORKER_FILES, checked
from scripts.run_model_process_protocol_factor import digests
from scripts.run_model_process_step_feedback import setup_torch
from scripts.verify_model_process_cycle_study import read


MODULE = "scripts.check_model_process_packed_trace"


def worker(args):
    from scripts.model_process_protocol_factor_backend import PackedTraceLoRA

    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read", path.name, flush=True, file=stderr)
        else:
            raise AssertionError(f"worker accessed {path.name}")
    torch = setup_torch(args.seed)
    backend = PackedTraceLoRA(args.weights, args.seed)
    print("CUDA loaded bytes", torch.cuda.memory_allocated(), flush=True, file=stderr)
    serve_backend(backend)


def probe(args):
    method = read(args.ordinary / "method.json")
    reg = read(args.ordinary / "registration.json")
    proof = read(args.ordinary / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(args.ordinary / "registration.json")
    assert method["dataset"] == file_hash(args.dataset / "registration.json")
    assert args.weights.resolve().name == BASE
    entry = reg["cohorts"][0]
    seed = str(entry["seed"])
    cohort = args.dataset / "cohorts" / seed
    trial = args.ordinary / "runs" / seed
    seal = read(trial / "training-seal.json")
    trace = checked(trial / "training.json", seal["training.json"])
    ledger = checked(trial / "ledger.json", seal["ledger.json"])
    public = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
    initial, warm = payload(trial, trace["first"][0]["head"])
    assert initial["state"]["accepted_updates"] == 0
    candidates = {}
    for event in trace["released"]:
        step = event["step"]
        row = public[step]
        type_ = row["task"]["domain"]
        record = ledger["submissions"][step]
        receipt = loads(record["receipt"]["verified_target"])
        assert receipt["id"] == record["task_id"] == row["task"]["task_id"]
        assert record["release_clock"] <= event["clock"]
        if type_ not in candidates:
            candidates[type_] = (step, row, receipt)
    assert set(candidates) == {"dsl", "table"}
    denied = [cohort / (name if name.endswith(".json") else name + ".json") for name in WORKER_FILES]
    denied.append(trial / "state" / "metadata.sqlite")
    args.output.mkdir()
    launch = QwenWorkers(args.output, args.source.resolve(), denied,
                         {"packed-probe": {"seed": entry["origin"]["seed"], "arm": "probe"}}, args, worker_module=MODULE)
    outcomes = {}
    with launch.launch("packed-probe") as model:
        assert initial["base"] == model.base_ref.to_dict()
        for domain, (step, row, receipt) in candidates.items():
            arms = []
            for packed in (False, True):
                model.restore(warm)
                assert digests(model) == initial["objects"]
                example = TrainingExample(canonical({"item": row, "packed": packed}).decode(), canonical(receipt).decode())
                measure = model.update_fast([example], 1)
                updated = digests(model)
                assert updated["adapters.safetensors"] != initial["objects"]["adapters.safetensors"]
                arms.append({"packed": packed, "metric": measure, "updated_adapters": updated["adapters.safetensors"]})
            control, packed = [row["metric"] for row in arms]
            assert control["shape"] == packed["shape"] and control["projection_shape"] == packed["projection_shape"]
            assert control["supervised_tokens"] == 2 < packed["supervised_tokens"]
            outcomes[domain] = {"step": step, "task_id": receipt["id"], "arms": arms}
        model.restore(warm)
        assert digests(model) == initial["objects"]
    put(args.output / "verification.json",
        {"verified": True, "classification": "single-step workload feasibility, no predictive benefit tested",
         "ordinary_registration": proof["registration"], "source_seed": seed, "cases": outcomes,
         "worker": list(launch.evidence(len(denied)))[0]})
    print("PACKED TRACE GPU SHAPES VERIFIED", outcomes, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("probe", "worker"))
    for name in ("output", "dataset", "ordinary", "source", "weights", "launcher"):
        cli.add_argument("--" + name, type=Path)
    for name in ("site", "library", "private"):
        cli.add_argument("--" + name, action="append", type=Path, default=[])
    cli.add_argument("--seed", type=int)
    cli.add_argument("--arm")
    args = cli.parse_args()
    (worker if args.phase == "worker" else probe)(args)
