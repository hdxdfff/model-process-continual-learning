"""Vary numeric step labels while keeping the actual fixed purchase ledger."""

from argparse import ArgumentParser
from collections import Counter
from json import loads
from pathlib import Path
from random import Random

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import ORIGIN_SUPPORT, StepRetrieval, step_observations
from scripts.replay_model_process_paid_evidence import pick, tally
from scripts.verify_model_process_cycle_study import read


DOSES = {
    "full": (None, None),
    "prior-only": (None, 0),
    "one-per-new-receipt": (None, 1),
    "two-per-new-receipt": (None, 2),
    "two-per-receipt-throughout": (2, 2),
}


def checked(path, digest):
    assert file_hash(path) == digest
    return read(path)


class SampledTrace(StepRetrieval):
    def __init__(self, prior, seed, limits):
        self.limits = limits
        self.seed = seed
        self.stage = 0
        self.taught = [0, 0]
        super().__init__(prior)
        self.stage = 1

    def learn_steps(self, row, packet):
        events = tuple(step_observations(row, packet))
        limit = self.limits[self.stage]
        if limit is not None and len(events) > limit:
            generator = Random(f"step-dose-v1:{self.seed}:{self.stage}:{packet['id']}")
            events = generator.sample(events, limit)
        for key, result in events:
            self.index[key][result] += 1
        self.taught[self.stage] += len(events)


def evaluate(root):
    registry = read(root / "registration.json")
    method = checked(root / "method.json", registry["method"])
    proof = read(root / "verification.json")
    assert proof["verified"] and file_hash(root / "registration.json") == proof["registration"]
    fixed = method["acquisition_comparison"]["retrieval_fixed"]
    histories = []
    for entry, reference in zip(registry["cohorts"], proof["histories"], strict=True):
        assert entry["seed"] == reference["seed"]
        seed = str(entry["seed"])
        cohort = root / "cohorts" / seed
        run = root / "runs" / seed / fixed
        seal = read(run / "training-seal.json")
        trace = checked(run / "trace.json", seal["trace.json"])
        ledger = checked(run / "ledger.json", seal["ledger.json"])
        prior = checked(cohort / ORIGIN_SUPPORT, entry["origin"]["files"][ORIGIN_SUPPORT])
        stream = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
        labels = checked(cohort / "evaluator.json", entry["objects"]["evaluator"])["stream"]
        held = checked(cohort / "audit-public.json", entry["objects"]["audit-public"])["audit"]
        held_labels = checked(cohort / "audit-private.json", entry["objects"]["audit-private"])["audit"]
        assert len(prior) == 100 and len(trace["purchased"]) == method["cycles"]
        assert trace["purchased"] == [event["step"] for event in trace["releases"]]
        models = {name: SampledTrace(prior, seed, caps) for name, caps in DOSES.items()}
        scores = {name: {"stream": Counter(), "transfer": Counter()} for name in models}

        def release(event):
            step = event["step"]
            record = ledger["submissions"][step]
            packet = loads(record["receipt"]["verified_target"])
            assert packet["id"] == record["task_id"] == stream[step]["task"]["task_id"]
            assert record["release_clock"] <= event["clock"]
            for model in models.values():
                model.receive(stream[step], packet)

        events = trace["releases"]
        event_index = 0
        for i, (row, target, stored) in enumerate(zip(stream, labels, trace["first"], strict=True)):
            while event_index < len(events) and events[event_index]["clock"] <= i:
                release(events[event_index])
                event_index += 1
            for name, model in models.items():
                result = model.infer(row, None)
                if name == "full":
                    archived = stored["answer"]["rag"]
                    assert result == archived
                    assert LABELS[pick(result["code"])] == ledger["submissions"][i]["action"]
                tally(scores[name]["stream"], result, target)
        for event in events[event_index:]:
            release(event)
        for row, target in zip(held, held_labels, strict=True):
            if target["lane"] == "transfer":
                for name, model in models.items():
                    tally(scores[name]["transfer"], model.infer(row, None), target)
        summary = reference["arms"][fixed]["scores"]
        for key, original in (("stream", "rag-stream/all"), ("transfer", "rag-held/transfer")):
            assert scores["full"][key] == summary[original]
        histories.append({"seed": entry["seed"], "modes": {
            name: {"label_counts": model.taught, "stream": scores[name]["stream"],
                   "transfer": scores[name]["transfer"]} for name, model in models.items()}})
    totals = {}
    for name in DOSES:
        rows = [history["modes"][name] for history in histories]
        totals[name] = {key: dict(sum((Counter(row[key]) for row in rows), Counter()))
                        for key in ("stream", "transfer")}
        totals[name]["label_counts"] = [sum(row["label_counts"][i] for row in rows) for i in range(2)]
    return {"classification": "post-hoc ablation of trace supervision inside the fixed retrieval arm",
            "registration": proof["registration"], "fixed_original": fixed, "caps": DOSES,
            "histories": histories, "totals": totals}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    put(args.output, evaluate(args.dataset))
