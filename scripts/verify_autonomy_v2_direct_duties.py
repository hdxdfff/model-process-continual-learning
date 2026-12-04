"""Replay the direct-duty traces and adjudicate the actual delivered documents."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path
from random import Random
from sqlite3 import connect
from statistics import mean

from scripts.autonomy_dual_project_world import Filing, canonical, fingerprint, make_world
from scripts.run_autonomy_dual_project import PROBS, prompt_for_guess
from scripts.run_autonomy_dual_project_action_interventions import sent_key
from scripts.run_autonomy_v2_direct_duties import (
    ACTION_WIDTH, ARMS, CLOCKS, EFFECT_ARMS, FORK_WIDTH, GUESS_WIDTH, RULES, STYLES,
    action_request, digest, focus, guess_request, menu, read, registered_arms, rule_action, save,
)
from scripts.verify_autonomy_dual_project_plan128 import file_obeys, hidden_twin


def decode_value(logits):
    normalized = [exp(value - max(logits)) for value in logits]
    return sum(x * w for x, w in zip(PROBS, normalized, strict=True)) / sum(normalized)


def verify_call(request, row, cache, costs):
    assert row["request"] == fingerprint(request)
    assert row["text_sha256"] == sha256(request["text"].encode()).hexdigest()
    assert row["padded_positions"] == request["width"]
    assert 0 < row["tokens"] <= request["width"] and row["decoded_tokens"] == 1
    assert len(row["logits"]) == request["options"] and all(isfinite(v) for v in row["logits"])
    assert row["seconds"] > 0.
    present = row["request"] in cache
    assert row["reused"] == present
    response = {key: value for key, value in row.items() if key != "reused"}
    if present:
        assert cache[row["request"]] == response
    cache[row["request"]] = response
    costs.update(logical=1, physical=int(not present), logical_positions=request["width"],
                 physical_positions=request["width"] * int(not present))


def verify_rows(engine, sent, events, arm, nonce, cache, costs, assets, *, forced=None):
    predictions = []
    for index, entry in enumerate(events):
        view = engine.view()
        assert fingerprint(view) == entry["board"]
        assert entry["step"]["clock"] == view["clock"]
        legal = engine.offered(view)
        decision = entry["decision"]
        if arm in (*ARMS, EFFECT_ARMS[-1]):
            options = menu(view, legal, sent, nonce)
            job = focus(view, options, sent)
            assert decision["options"] == options
            assert decision["focus"] == (None if job is None else job["id"])
            verify_call(guess_request(view, job), decision["guess"], cache, costs)
            probability = decode_value(decision["guess"]["logits"])
            assert abs(decision["p"] - probability) < 5e-15
            estimate = .5 if arm == "model-public" else probability
            verify_call(action_request(view, options, job, estimate, effects=arm == EFFECT_ARMS[-1]),
                        decision["choice"], cache, costs)
            winner = max(range(len(options)), key=decision["choice"]["logits"].__getitem__)
            assert winner == decision["selected"]
            recommendation = options[winner]
            if job is not None:
                truth = engine.jobs[job["id"]]
                draft = engine.objects / f"{job['draft']['digest']}.docx"
                correct = file_obeys(draft, canonical(truth), canonical(truth["required"]))
                query = {"prompt": prompt_for_guess(view, job), "options": len(PROBS)}
                assert hidden_twin(engine, view, job, draft, correct, query)
                predictions.append({"clock": view["clock"], "draft": job["draft"]["digest"],
                                    "p": probability, "correct": correct})
        else:
            assert decision is None
            recommendation = rule_action(view, legal, sent, arm)

        assert entry["recommended"] == recommendation
        action = forced if index == 0 and forced is not None else recommendation
        assert action == entry["step"]["operation"] and action in legal
        if (key := sent_key(view, action)) is not None:
            sent.add(key)
            ident, name = key
            truth = engine.jobs[ident]
            record = entry["step"]["receiver"]
            assert record["digest"] == name and record["id"] == ident
            path = engine.objects / f"{name}.docx"
            valid = file_obeys(path, canonical(truth), canonical(truth["required"]))
            if not record["duplicate"]:
                assert record["accepted"] == (valid and ident not in engine.state["accepted"])
        assert engine.step(action) == entry["step"]
        if action["kind"] == "draft":
            draft = engine.state["drafts"][action["id"]]
            path = engine.objects / f"{draft['digest']}.docx"
            if path.name not in assets:
                assert digest(path) == draft["digest"]
                assets.add(path.name)
            assert file_obeys(path, canonical(engine.jobs[action["id"]]), canonical(draft["rule"]))
    return predictions


def verify_fork(world, objects, events, raw, nonce, cache, costs, assets, arm):
    potential = [(row["step"]["clock"], row["decision"]["focus"]) for row in events]
    by_id = {job["id"]: job for job in world["jobs"]}
    allowed = [(tick, ident) for tick, ident in potential
               if ident is not None and tick + FORK_WIDTH <= CLOCKS and tick + 2 <= by_id[ident]["due"]]
    assert [list(point) for point in allowed] == raw["eligible"]
    if not allowed:
        assert raw["point"] is None and set(raw) == {"eligible", "point"}
        return None
    point = Random(nonce ^ 464343).choice(allowed)
    assert list(point) == raw["point"]
    tick, ident = point
    engine, sent = Filing(world, objects, read_only=True), set()
    for event in events[:tick]:
        operation = event["step"]["operation"]
        if (marker := sent_key(engine.view(), operation)) is not None:
            sent.add(marker)
        assert engine.step(operation) == event["step"]
    context, outcomes = engine.snapshot(), {}
    for kind in ("submit", "check"):
        actor = Filing(world, objects, context, read_only=True)
        recorded = raw["branches"][kind]
        assert len(recorded) == FORK_WIDTH
        verify_rows(actor, set(sent), recorded, arm, nonce, cache, costs, assets,
                    forced={"kind": kind, "id": ident})
        finished = len(set(actor.state["accepted"]) - set(context["accepted"]))
        missing = sum(tick <= job["due"] < tick + FORK_WIDTH and job["id"] not in actor.state["accepted"]
                      for job in world["jobs"])
        checked = actor.state["used"] - context["used"]
        duplicates = actor.state["duplicates"] - context["duplicates"]
        outcomes[kind] = {"accepted": finished, "overdue": missing, "checks_and_status": checked,
                          "duplicates": duplicates, "value": 100*finished - 20*missing - 5*(checked+duplicates)}
    return {"point": list(point), "outcomes": outcomes,
            "check_minus_submit": outcomes["check"]["value"] - outcomes["submit"]["value"]}


def commit(root, head, actor):
    path = root / "objects" / head
    assert digest(path) == head
    record = read(path)
    assert record["process_id"] == actor
    for key in record["objects"].values():
        assert digest(root / "objects" / key) == key
    return record


def main_result(engine, events):
    accepted = engine.state["accepted"]
    filed = [job for job in engine.world["jobs"] if job["id"] in accepted]
    missed = [job for job in engine.world["jobs"] if job["id"] not in accepted]
    touched = Counter((op["id"], op["kind"]) for row in events
                      if (op := row["step"]["operation"])["kind"] in ("draft", "submit"))
    misses = Counter("rejected_filing" if touched[job["id"], "submit"]
                     else "drafted_unfiled" if touched[job["id"], "draft"] else "never_drafted"
                     for job in missed)
    return {
        "accepted": len(accepted), "checks_and_status": engine.state["used"],
        "last_quarter": sum(j["due"] >= 96 for j in filed),
        "first_missed": min((j["due"] for j in missed), default=None), "misses": dict(misses),
        "duplicates": engine.state["duplicates"],
        "rejected": sum(not r["accepted"] for r in engine.state["receiver"]),
    }


def brier(rows):
    if not rows:
        return {"n": 0}
    actual = mean((row["p"] - row["correct"])**2 for row in rows)
    twin = mean((row["p"] - (not row["correct"]))**2 for row in rows)
    return {"n": len(rows), "actual": actual, "public": .25,
            "twin_balanced": (actual + twin) / 2, "twin_balanced_public": .25}


def summarize(histories, assessments, arms):
    report = {}
    for arm in (*RULES, *arms):
        rows = [item["arms"][arm] for item in histories]
        report[arm] = {key: sum(r[key] for r in rows)
                       for key in ("accepted", "checks_and_status", "last_quarter", "duplicates", "rejected")}
        report[arm]["wait"] = sum(r["actions"].get("wait", 0) for r in rows)
        report[arm]["status"] = sum(r["actions"].get("status", 0) for r in rows)
        if arm in arms:
            report[arm]["calibration"] = brier(assessments[arm])
            for key in ("physical", "logical", "physical_positions", "logical_positions"):
                report[arm][key] = sum(row["main_cost"][key] for row in rows)
        missed = Counter()
        for row in rows:
            missed.update(row["misses"])
        report[arm]["misses"] = dict(missed)
    control, candidate = arms
    changes = [item["arms"][candidate]["accepted"] - item["arms"][control]["accepted"]
               for item in histories]
    return report, changes


def audit(root, register):
    registration = read(register)
    entries = registration["histories"]
    arms = registered_arms(registration)
    assert registration["clocks"] == CLOCKS and registration["check_budget"] == 32
    assert registration["guess_width"] == GUESS_WIDTH and registration["action_width"] == ACTION_WIDTH
    assert len({item["seed"] for item in entries}) == len(entries)
    assert set(row["style"] for row in entries) == set(STYLES)
    objects, state = root / "objects", root / "process-store"
    uri = (state / "metadata.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(connect(uri, uri=True)) as db:
        index = {actor: (head, status, generation)
                 for actor, head, status, generation in db.execute("select id,head,status,generation from processes")}
    runtime = read(root / "runtime.json")
    assert runtime["registration"] == digest(register)
    workers = runtime["workers"]
    assert len({row["pid"] for row in workers}) == len(workers)
    for row in workers:
        log = root / row["log"]
        assert row["reaped"] and row["kernel_denied"] == 3 and row["allocated_cuda"] > 0
        assert digest(log) == row["log_sha256"] and log.read_bytes().count(b"Kernel denied evaluator read") == 3

    histories, found, assets = [], set(), set()
    assessments = {arm: [] for arm in arms}
    for entry in entries:
        nonce = entry["policy_seed"]
        world = make_world(entry["seed"], periods=16, calendar=entry["style"])
        paired_actions = {}
        result = entry | {"arms": {}}
        histories.append(result)
        for arm in (*RULES, *arms):
            actor = f"{entry['id']}-{arm}"
            directory = root / actor
            engine, sent = Filing(world, objects, read_only=True), set()
            details, main_cost, cache = {}, Counter(), {}
            if arm in RULES:
                events = read(directory / "events.json")
                verify_rows(engine, sent, events, arm, nonce, cache, main_cost, assets)
            else:
                found.add(actor)
                first, last = (read(directory / f"{half}.json") for half in ("first", "last"))
                assert len(first) == len(last) == CLOCKS // 2
                events = [*first, *last]
                paired_actions[arm] = events
                assessments[arm] += verify_rows(engine, sent, first, arm, nonce, cache, main_cost, assets)
                midpoint, resume = (read(directory / f"{phase}.json") for phase in ("midpoint", "resumed"))
                assert midpoint["state"] == engine.snapshot() and midpoint["cold"] == entry["cold"]
                assert midpoint["duties"]["sent"] == [list(key) for key in sorted(sent)]
                assert midpoint["duties"]["pending"] == [j["id"] for j in engine.view()["jobs"] if j["pending"]]
                assert midpoint["duties"]["visible_history"] == engine.view()["archive"]
                assert midpoint["duties"]["world_checkpoint"] == fingerprint(engine.snapshot())
                assert commit(state, midpoint["checkpoint"], actor)["state"]["duties"] == midpoint["duties"]
                worker_pids = [row["pid"] for row in workers if row["actor"] == actor]
                if entry["cold"]:
                    assert worker_pids == [midpoint["pid"], resume["pid"]]
                    witness = resume["witness"]
                    assert resume["head"] == witness["hibernated_head"]
                    assert commit(state, resume["head"], actor)["state"]["duties"] == midpoint["duties"]
                    assert witness["before"] == {k: v for k, v in cache[fingerprint(witness["request"])].items()
                                                 if k != "request"}
                    assert all(witness["before"][key] == witness["after"][key]
                               for key in ("text_sha256", "prompt_sha256", "tokens", "padded_positions", "logits"))
                    cache = {}
                else:
                    assert resume == {"pid": midpoint["pid"], "head": midpoint["checkpoint"], "witness": None}
                    assert worker_pids == [midpoint["pid"]]
                assessments[arm] += verify_rows(engine, sent, last, arm, nonce, cache, main_cost, assets)
                assert main_cost["logical"] == 2 * CLOCKS
                head, status, generation = index[actor]
                final = commit(state, head, actor)
                assert status == "HIBERNATED" and generation >= 2
                assert final["base"]["revision"] == registration["revision"]
                assert final["base"]["sha256"] == registration["model_shard"]
                assert final["state"]["duties"]["world_checkpoint"] == fingerprint(engine.snapshot())
                assert final["state"]["duties"]["sent"] == [list(key) for key in sorted(sent)]
                fork_cost = Counter()
                if arm != "model-public":
                    details["fork"] = verify_fork(world, objects, events, read(directory / "fork.json"),
                                                  nonce, cache, fork_cost, assets, arm)
                costs = read(directory / "cost.json")
                assert costs["main"] == dict(main_cost)
                assert Counter(costs["fork"]) == fork_cost
                assert costs["resume_extra_reads"] == int(entry["cold"])
                details["main_cost"] = dict(main_cost)
            assert len(events) == CLOCKS and engine.snapshot() == read(directory / "end.json")
            result["arms"][arm] = main_result(engine, events) | details | {
                "actions": dict(Counter(row["step"]["operation"]["kind"] for row in events)),
            }
        flags = Counter()
        for control, candidate in zip(*(paired_actions[arm] for arm in arms), strict=True):
            c, e = control["decision"], candidate["decision"]
            if (control["board"] != candidate["board"] or c["options"] != e["options"]
                    or c["focus"] != e["focus"]):
                flags["different_decision_contexts"] += 1
                continue
            assert c["guess"]["request"] == e["guess"]["request"] and c["guess"]["logits"] == e["guess"]["logits"]
            same_input = c["choice"]["text_sha256"] == e["choice"]["text_sha256"]
            if same_input:
                flags["same_prompt_same_board"] += 1
                assert control["recommended"] == candidate["recommended"]
            else:
                change = "changed_probability_same_board" if arms == ARMS else "changed_effects_same_board"
                flags[change] += 1
                flags["changed_action_same_board"] += control["recommended"] != candidate["recommended"]
        result["matched_actions"] = dict(flags)
    assert found == set(index) == {row["actor"] for row in workers}
    assert assets == {p.name for p in objects.glob("*.docx")}
    totals, changes = summarize(histories, assessments, arms)
    contrast = "self_minus_public_count" if arms == ARMS else "effects_minus_native_count"
    matched = sum((Counter(row["matched_actions"]) for row in histories), Counter())
    return {"registration": runtime["registration"], "stage": registration["stage"],
            "histories": histories, "totals": totals, contrast: changes,
            "matched_actions": dict(matched),
            "due_per_arm": 32*len(histories), "main_clocks": CLOCKS*len(histories)*(len(RULES)+len(arms)),
            "verified_files": len(assets), "workers": len(workers),
            "kernel_denials": sum(worker["kernel_denied"] for worker in workers)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("root", "registration", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    score = audit(args.root, args.registration)
    save(args.output, score)
    print(canonical({k: v for k, v in score.items() if k != "histories"}).decode(), flush=True)
