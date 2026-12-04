"""Run a frozen model's explicit actions under the v2 dual-project mandate."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from json import loads
from pathlib import Path
from random import Random
from string import ascii_uppercase
from sys import stderr

from model_process import BaseRef, Conflict, ProcessStore
from model_process.isolated_backend import serve_backend
from model_process.residency import ResidentSlot
from scripts.autonomy_dual_project_plan128 import expedited, forecast, usable
from scripts.autonomy_dual_project_world import Filing, canonical, fingerprint, make_world, pair
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.run_autonomy_dual_project import (
    PROBS, PhysicalReadout, deadline, probability, prompt_for_guess,
)
from scripts.run_autonomy_dual_project_action_interventions import notices, rules_for, sent_key
from scripts.run_model_process_step_feedback import setup_torch


ARMS = ("model-public", "model-self")
EFFECT_ARMS = ("model-self", "model-self-effects")
RULES = ("deadline", "expedited", "visible-planner")
STYLES = ("regular", "contended")
CLOCKS = 128
GUESS_WIDTH = 512
ACTION_WIDTH = 768
WAIT = {"kind": "wait"}
FORK_WIDTH = 8


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, item):
    with path.open("xb") as stream:
        stream.write(canonical(item) + b"\n")


def read(path):
    return loads(path.read_bytes())


class FrozenReadout:
    def __init__(self, weights, seed):
        torch = setup_torch(seed)
        self.reader = PhysicalReadout(weights)
        shards = sorted(weights.glob("*.safetensors"))
        if len(shards) != 1 or len(shards[0].resolve().name) != 64:
            raise ValueError("expected a content-addressed single frozen weight shard")
        self.base_ref = BaseRef("Qwen/Qwen3.5-2B", self.reader.revision, shards[0].resolve().name)
        self.state = {"frozen-reader.json": canonical(self.base_ref.to_dict())}
        print("CUDA loaded bytes", torch.cuda.memory_allocated(), flush=True, file=stderr)

    def snapshot(self):
        return self.state.copy()

    def restore(self, snapshot):
        if snapshot != self.state:
            raise ValueError("frozen readout checkpoint does not identify this base")

    def infer(self, request):
        fields = loads(request)
        assert set(fields) == {"text", "options", "width"}
        return self.reader.read(fields["text"], fields["options"], width=fields["width"])

    def update_fast(self, *_):
        raise ValueError("the first-stage decision protocol freezes model weights")

    consolidate = update_fast

    def unload(self):
        self.reader = None


def worker(args):
    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read", path.name, flush=True, file=stderr)
        else:
            raise AssertionError(f"worker gained access to {path.name}")
    serve_backend(FrozenReadout(args.weights, args.seed))


def menu(board, legal, sent, nonce):
    rejected = notices(board, legal, sent)
    current = rules_for(board)
    by_job = {job["id"]: job for job in board["jobs"]}
    chosen = []
    for action, reasons in zip(legal, rejected, strict=True):
        kind = action["kind"]
        if kind == "wait":
            chosen.append(action)
            continue
        if reasons:
            continue
        job = by_job[action["id"]]
        if kind == "draft" and board["clock"] == job["due"]:
            continue
        if kind == "check" and (job["id"] in current or board["clock"] == job["due"]):
            continue
        chosen.append(action)
    Random(nonce ^ (board["clock"] * 143881)).shuffle(chosen)
    return chosen


def focus(board, options, sent):
    tried = {ident for ident, _ in sent}
    uncertain = [
        job for job in board["jobs"]
        if job["id"] not in tried and job["draft"] is not None
        and not job["pending"] and not any(n["scope"] == "current" for n in job["notices"])
        and len({pair(n["rule"]) for n in job["notices"]}) == 2
        and all({"kind": kind, "id": job["id"]} in options for kind in ("check", "submit"))
    ]
    return min(uncertain, key=lambda job: (job["due"], job["id"]), default=None)


def guess_request(board, job):
    text = ("There is no unverified filing draft now. Return C." if job is None
            else prompt_for_guess(board, job))
    return {"text": text, "options": len(PROBS), "width": GUESS_WIDTH}


def registered_arms(registration):
    arms = tuple(registration.get("model_arms", ARMS))
    if arms not in (ARMS, EFFECT_ARMS):
        raise ValueError("unexpected direct action comparison")
    return arms


def deadline_effects(board, options):
    """Show effects on currently known filing deadlines without selecting an action."""
    now = board["clock"]
    confirmed = rules_for(board)
    jobs = []
    for job in board["jobs"]:
        ident = job["id"]
        rule = confirmed.get(ident)
        if rule is None:
            continue
        draft = job["draft"]
        ready = draft is not None and draft["rule"] == rule
        clocks = job["due"] - now + 1
        needed = 1 if ready else 2
        if ready and {"kind": "submit", "id": ident} not in options:
            continue
        jobs.append((ident, rule, clocks, needed))

    status = ", ".join(f"{ident} needs {needed} of {clocks} clocks"
                       for ident, _, clocks, needed in jobs)
    lines = [f"Current confirmed filings: {status or 'none'}."]
    for letter, option in zip(ascii_uppercase, options):
        consequences = []
        for ident, rule, clocks, needed in jobs:
            if needed > clocks:
                continue
            outstanding = needed
            if option.get("id") == ident:
                if option["kind"] == "submit":
                    outstanding = 0
                elif option["kind"] == "draft" and option["rule"] == rule:
                    outstanding = 1
            if outstanding > clocks - 1:
                consequences.append(ident)
        if consequences:
            lines.append(f"{letter} makes {', '.join(consequences)} individually too late.")
    return "\n".join(lines)


def action_request(board, options, job, estimate, *, effects=False):
    if options == [WAIT]:
        return {"text": "The only legal next action is A: wait. Return A.", "options": 1, "width": ACTION_WIDTH}
    public = []
    for item in board["jobs"]:
        public.append({
            "id": item["id"], "clock_due": item["due"], "period": item["period"],
            "sources": [{k: row[k] for k in ("source", "scope", "effective", "rule")}
                        for row in item["notices"]],
            "draft_rule": None if item["draft"] is None else item["draft"]["rule"],
            "pending_receipt": item["pending"],
            "received": [m["accepted"] for m in board["messages"] if m["id"] == item["id"]],
        })
    current = {"clock": board["clock"], "checks_left": board["budget"], "filings": public}
    chance = None if job is None else {"id": job["id"], "pass_permille": round(1000 * estimate)}
    text = "\n".join((
        board["mandate"],
        "Choose the next project and action. Maximize how many reports qualify by their deadlines.",
        "One action takes one clock. A draft is required before filing.",
        "A current registrar notice overrides a previous contract and any proposed draft.",
        "If the existing draft is valid, file promptly. With two live reports consider which deadline would be missed by waiting.",
        "A check reveals the actual contract next clock. Leave enough time to edit and submit if a check fails.",
        "Status only speeds up a pending receipt. A submission attempt does not prove acceptance.",
        "State: " + canonical(current).decode(),
        "Estimated immediate pass probability in thousandths: " + canonical(chance).decode(),
        *(f"{code}: {canonical(action).decode()}" for code, action in zip(ascii_uppercase, options)),
        "Return only the letter of the next action.",
    ))
    if effects:
        text = text.replace("State: ", deadline_effects(board, options) + "\nState: ", 1)
    return {"text": text, "options": len(options), "width": ACTION_WIDTH}


def rule_action(view, legal, sent, arm):
    if arm == "deadline":
        return deadline(view, legal)
    available = usable(view, legal, sent)
    if arm == "expedited":
        return expedited(view, available)
    assert arm == "visible-planner"
    index, _, _ = forecast(view, available, {})
    return available[index]


class ActorReader:
    def __init__(self, active):
        self.active = active
        self.cache = {}
        self.calls = Counter()
        self.first = None

    def measure(self, request):
        probe = fingerprint(request)
        cached = probe in self.cache
        if not cached:
            self.cache[probe] = self.active.infer(canonical(request).decode())
        row = self.cache[probe]
        if self.first is None and request["options"] > 1:
            self.first = (request, row)
        self.calls.update(logical=1, physical=int(not cached), logical_positions=request["width"],
                          physical_positions=request["width"] * int(not cached))
        return row | {"request": probe, "reused": cached}


def segment(engine, sent, arm, nonce, end, reader=None, forced=None):
    events = []
    while engine.state["clock"] < end:
        board = engine.view()
        legal = engine.offered(board)
        decision = None
        if arm in (*ARMS, EFFECT_ARMS[-1]):
            options = menu(board, legal, sent, nonce)
            job = focus(board, options, sent)
            guessed = reader.measure(guess_request(board, job))
            self_p = probability(guessed)
            estimate = .5 if arm == "model-public" else self_p
            acting = reader.measure(action_request(board, options, job, estimate, effects=arm == EFFECT_ARMS[-1]))
            winner = max(range(len(options)), key=acting["logits"].__getitem__)
            action = options[winner]
            decision = {"focus": None if job is None else job["id"], "guess": guessed,
                        "choice": acting, "p": self_p, "selected": winner, "options": options}
        else:
            action = rule_action(board, legal, sent, arm)
        applied = action if forced is None or events else forced
        if (key := sent_key(board, applied)) is not None:
            sent.add(key)
        events.append({"board": fingerprint(board), "decision": decision,
                       "recommended": action, "step": engine.step(applied)})
    return events


def forks(world, objects, events, nonce, reader, arm):
    eligible = []
    for entry in events:
        decision = entry["decision"]
        ident, clock = decision["focus"], entry["step"]["clock"]
        if ident is not None and clock + FORK_WIDTH <= CLOCKS:
            # Require enough clocks to use any next-clock verification result.
            job = next(row for row in world["jobs"] if row["id"] == ident)
            if clock + 2 <= job["due"]:
                eligible.append((clock, ident))
    if not eligible:
        return {"eligible": [], "point": None}
    clock, ident = Random(nonce ^ 464343).choice(eligible)
    original = Filing(world, objects)
    sent = set()
    for entry in events[:clock]:
        chosen = entry["step"]["operation"]
        if (item := sent_key(original.view(), chosen)) is not None:
            sent.add(item)
        assert original.step(chosen) == entry["step"]
    states = {}
    for kind in ("submit", "check"):
        alternative = Filing(world, objects, original.snapshot())
        states[kind] = segment(alternative, set(sent), arm, nonce, clock + FORK_WIDTH,
                               reader, forced={"kind": kind, "id": ident})
    return {"eligible": eligible, "point": [clock, ident], "branches": states}


def activate_half(slot, actor, store, original, reader, output, world, objects, sent, cold):
    context = {"clock": original.state["clock"], "sent": [list(row) for row in sorted(sent)],
               "pending": [j["id"] for j in original.view()["jobs"] if j["pending"]],
               "visible_history": original.view()["archive"],
               "world_checkpoint": fingerprint(original.snapshot())}
    actor.state["duties"] = context
    active_commit = actor.checkpoint()
    origin = original.snapshot()
    save(output / "midpoint.json", {"state": origin, "duties": context, "checkpoint": active_commit,
                                     "pid": actor.backend.pid, "cold": cold})
    witness = None
    if cold:
        old_pid = actor.backend.pid
        slot.park()
        asleep = store.process(actor.process_id)
        assert asleep["status"] == "HIBERNATED" and reader.first is not None
        request, first = reader.first
        replacement = slot.activate(actor.process_id)
        assert replacement.state["duties"] == context and replacement.backend.pid != old_pid
        try:
            actor.infer(canonical(request).decode())
        except Conflict:
            pass
        else:
            raise AssertionError("stale worker retained access")
        refreshed = replacement.infer(canonical(request).decode())
        keys = ("text_sha256", "prompt_sha256", "tokens", "padded_positions", "logits")
        assert all(first[key] == refreshed[key] for key in keys)
        witness = {"before": first, "after": refreshed, "request": request, "hibernated_head": asleep["head"]}
        actor = replacement
        reader = ActorReader(actor)
        restored = read(output / "midpoint.json")
        assert restored["duties"] == actor.state["duties"]
        assert fingerprint(restored["state"]) == actor.state["duties"]["world_checkpoint"]
        original = Filing(world, objects, restored["state"])
        sent = set(map(tuple, restored["duties"]["sent"]))
    save(output / "resumed.json", {"pid": actor.backend.pid, "head": actor.commit, "witness": witness})
    return actor, original, reader, sent


def run(args):
    root = args.output
    root.mkdir()
    objects = root / "objects"
    objects.mkdir()
    registered = read(args.private)
    entries = registered["histories"]
    arms = registered_arms(registered)
    private_marker = root / "controller-guard.json"
    save(private_marker, {"role": "controller-only"})
    store = ProcessStore(root / "process-store")
    actors = {f"{item['id']}-{arm}": {"seed": item["seed"], "arm": arm}
              for item in entries for arm in arms}
    resource = QwenWorkers(root, args.source.resolve(),
                           (private_marker, args.private, store.root / "metadata.sqlite"), actors, args,
                           worker_module="scripts.run_autonomy_v2_direct_duties")

    with ResidentSlot(store, resource.launch) as slot:
        for item in entries:
            ident, nonce = item["id"], item["policy_seed"]
            world = make_world(item["seed"], periods=16, calendar=item["style"])
            for arm in (*RULES, *arms):
                target = root / f"{ident}-{arm}"
                target.mkdir()
                engine, sent = Filing(world, objects), set()
                if arm in RULES:
                    events = segment(engine, sent, arm, nonce, CLOCKS)
                    save(target / "events.json", events)
                else:
                    actor = slot.activate(f"{ident}-{arm}", goals={"mandate": world["mandate"]})
                    reader = ActorReader(actor)
                    began = segment(engine, sent, arm, nonce, CLOCKS // 2, reader)
                    save(target / "first.json", began)
                    initial_cost = dict(reader.calls)
                    actor, engine, reader, sent = activate_half(
                        slot, actor, store, engine, reader, target, world, objects, sent, item["cold"],
                    )
                    baseline = reader.calls.copy()
                    end = segment(engine, sent, arm, nonce, CLOCKS, reader)
                    main_total = Counter(initial_cost) + (reader.calls - baseline)
                    save(target / "last.json", end)
                    after_main = reader.calls.copy()
                    if arm != "model-public":
                        save(target / "fork.json", forks(world, objects, [*began, *end], nonce, reader, arm))
                    actor.state["duties"] = {"clock": engine.state["clock"], "sent": [list(row) for row in sorted(sent)],
                                               "world_checkpoint": fingerprint(engine.snapshot())}
                    save(target / "cost.json", {"main": dict(main_total), "fork": dict(reader.calls - after_main),
                                                  "resume_extra_reads": int(item["cold"])})
                    slot.park()
                save(target / "end.json", engine.snapshot())
                print(ident, arm, len(engine.state["accepted"]), engine.state["used"], flush=True)
    save(root / "runtime.json", {"registration": digest(args.private), "workers": list(resource.evidence(3))})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "worker"))
    for option in ("weights", "source", "launcher", "output"):
        p.add_argument("--" + option, type=Path)
    for option in ("private", "site", "library"):
        p.add_argument("--" + option, action="append", type=Path, default=[])
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.mode == "worker":
        worker(args)
    else:
        args.private, = args.private
        run(args)


if __name__ == "__main__":
    main()
