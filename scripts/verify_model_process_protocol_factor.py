"""Recheck the sealed first answers, resource ledger and private-state intervention."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from json import loads
from math import ceil, fsum, isfinite
from pathlib import Path

from model_process.store import canonical
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import ARMS, DELAY, LABELS, TASKS, WIDTH, compose, key, mapping, release_packet
from scripts.run_model_process_protocol_factor import RUNS, SHEETS, inputs, observation
from scripts.run_model_process_step_feedback import best, units
from scripts.verify_model_process_cycle_study import lookup_object, read, semantics


UNIFORM = mapping({})
ARITHMETIC = ("semantic", "alternate", "mixed")
CONDITIONS = (*ARMS, "frozen", "rag", "factor-after-reset", "factor-bank-frozen-numeric",
              "factor-known-binding", "frozen-known-binding", "semantic-upper-bound")


def check_probability(values):
    assert len(values) == 4 and all(isfinite(x) and 0 <= x <= 1 for x in values)
    assert abs(fsum(values)-1.) < 2.e-7


def check_forecast(row, rag):
    for field in (*ARITHMETIC, "code", "native_letter"):
        check_probability(row[field])
    if rag:
        check_probability(row["rag"])
    else:
        assert "rag" not in row
    for values in row["map"]:
        check_probability(values)
    assert len(row["map"]) == 4
    assert len(row["tokens"]) == len(row["prompts"]) == (3 if rag else 2)
    assert 0 < max(row["tokens"]) <= row["padded"] <= WIDTH
    assert all(len(digest) == 64 for digest in row["prompts"])
    for canonical, alternate, mixed in zip(*(row[k] for k in ARITHMETIC), strict=True):
        assert abs(.5*(canonical+alternate)-mixed) < 1.e-7


def dataset(folder, entry, method, seen):
    for name in SHEETS:
        assert file_hash(folder/f"{name}.json") == entry["objects"][name]
    stream, released, audit, held = [read(folder/f"{name}.json")[SHEETS[name]] for name in SHEETS]
    known, training_families = defaultdict(dict), set()
    assert len(stream) == method["cycles"]*TASKS and len(audit) == method["held"]
    for lane, tasks, gold in (("stream", stream, released), ("held", audit, held)):
        for index, (row, target) in enumerate(zip(tasks, gold, strict=True)):
            digit, shape, family = semantics(row["task"])
            assert row["index"] == index and target["task_id"] == row["task"]["task_id"]
            assert (digit, shape, family, row["scope"]) == tuple(target[k] for k in ("digit", "shape", "family", "scope"))
            assert shape not in seen and target["label"] in LABELS
            seen.add(shape)
            scope = target["scope"]
            assert 0 <= scope < method["changes"]
            assert (row["task"]["protocol"] == "json") == bool(scope % 2)
            assert known[scope].setdefault(digit, target["label"]) == target["label"]
            if lane == "stream":
                training_families.add(family)
                assert scope == index//(5*TASKS)-int(target["lane"] == "old-protocol")
            else:
                assert (family in training_families) == (target["lane"] == "retention")
    assert set(known) == set(range(method["changes"]))
    assert all(len(set(values.values()))==len(values) for values in known.values())
    assert Counter(x["lane"] for x in held) == {"retention": method["held"]//2, "transfer": method["held"]//2}
    return stream, released, audit, held


def commit_checker(store):
    checked = set()
    def commit(digest):
        note = loads(lookup_object(store, digest))
        for value in note["objects"].values():
            if value not in checked:
                lookup_object(store, value)
                checked.add(value)
        return note
    return commit


def verify_run(folder, method, entry, stream, released, audit, rag):
    ledger = read(folder/"ledger.json")
    submissions, attempts = ledger["submissions"], ledger["attempts"]
    assert len(submissions) == len(stream)
    assert [rec["step"] for rec in submissions] == list(range(len(stream)))
    assert all(row["status"] == "done" for row in attempts)
    by_kind = defaultdict(list)
    charge, actual = Counter(), Counter()
    for row in attempts:
        by_kind[row["kind"]].append(row)
        charge.update(row["reserved"])
        actual.update(row["actual"])
        assert all(0 <= value <= row["reserved"][name] for name, value in row["actual"].items())
    assert all(charge[name] <= cap for name, cap in method["budget"].items())
    assert len(by_kind["verify"]) == len(by_kind["predict"]) == len(stream)
    assert len(by_kind["learn"]) == (0 if rag else method["cycles"])
    probes = {row["outcome"]["purpose"]: row for row in by_kind["probe"] if row["outcome"]["purpose"] != "terminal-held"}
    held_probes = [row for row in by_kind["probe"] if row["outcome"]["purpose"] == "terminal-held"]
    state = commit_checker(folder/"state")
    initial = read(folder/"initial.json")
    assert initial["snapshot"] == state(initial["head"])["objects"]
    workers = read(folder/"workers.json")
    assert len(workers) == 2 and len({worker["pid"] for worker in workers}) == 2
    for worker in workers:
        assert worker["reaped"] and worker["kernel_denied"] == 1 + 3*method["histories"]
        assert worker["allocated_cuda"] > 0 and file_hash(folder/worker["log"]) == worker["log_sha256"]
    head, serial, hibernated = initial["head"], [], None
    forecast, prefix, counters = [], defaultdict(dict), Counter()
    for cycle in range(1, method["cycles"]+1):
        row = read(folder/f"cycle-{cycle:03d}.json")
        assert row["cycle"] == cycle and len(row["predictions"]) == TASKS
        first = (cycle-1)*TASKS
        stop = first + TASKS
        chunk = [p["forecast"] for p in row["predictions"]]
        if not rag:
            block = probes[f"first-answers-{cycle}"]
            assert block["outcome"]["response"] == key(chunk)
            assert block["outcome"]["input"] == key([observation(s) for s in stream[first:stop]])
            assert block["id"] < by_kind["predict"][first]["id"]
            assert block["head"] == head
            assert block["actual"] == units([n for p in chunk for n in p["tokens"]], chunk[0]["padded"])
        for index, captured in enumerate(row["predictions"], first):
            submission, target, item = submissions[index], released[index], stream[index]
            matured = index-DELAY-1
            if matured >= 0:
                previous = released[matured]
                prefix[previous["scope"]][previous["digit"]] = LABELS.index(previous["label"])
                assert by_kind["verify"][matured]["id"] < by_kind["predict"][index]["id"]
            action, packet = captured["action"], release_packet(submission["receipt"]["verified_target"])
            assert captured["index"] == index and LABELS[best(captured["forecast"]["code"])] == action
            assert submission["head"] == head and by_kind["predict"][index]["head"] == head
            assert submission["task_id"] == target["task_id"] == packet["id"]
            assert submission["release_clock"] == index+1+DELAY and submission["action"] == action
            assert submission["receipt"]["correct"] == (action == target["label"])
            assert (packet["scope"], packet["digit"], LABELS[packet["label"]]) == (target["scope"], target["digit"], target["label"])
            assert submission["observation"] == canonical(observation(item, prefix if rag else None)).decode()
            assert by_kind["verify"][index]["step"] == by_kind["predict"][index]["step"] == index
            assert by_kind["verify"][index]["id"] > by_kind["predict"][min(index+DELAY, len(stream)-1)]["id"]
            check_forecast(captured["forecast"], rag)
            forecast.append(captured["forecast"])
        if rag:
            assert row["update"] is None and row["head"] == head
        else:
            attempt = by_kind["learn"][cycle-1]
            assert attempt["step"] == first and attempt["head"] == head
            assert by_kind["verify"][first]["id"] < by_kind["predict"][stop-1]["id"] < attempt["id"]
            update = row["update"]
            assert update["accepted"] and update["commit"] == row["head"] == attempt["outcome"]["learned_commit"]
            head = row["head"]
            meta = state(head)
            assert meta["parent"] == attempt["head"] and meta["metadata"]["episode_id"] == released[first]["task_id"]
            values = meta["metadata"]["metrics"]
            assert values == update["metrics"] == attempt["outcome"]["metrics"]
            assert values["optimizer_steps"] == 1 and values["source"] == released[first]["task_id"]
            assert values["tokens"] == chunk[0]["tokens"]
            assert attempt["actual"] == units(values["tokens"], values["padded"], training=True)
            assert meta["state"]["accepted_updates"] == cycle
            counters.update({"draws": 1})
        if cycle in method["boundaries"]:
            stop = read(folder/f"session-{cycle:03d}.json")
            expected = state(stop["head"])
            assert (stop["until"], stop["pid"]) == (cycle, workers[len(serial)]["pid"])
            assert stop["snapshot"] == expected["objects"] and stop["state"] == expected["state"]
            assert expected["metadata"]["kind"] == "hibernated" and expected["parent"] == head
            if hibernated:
                assert stop["resumed_witness"] == hibernated["witness"]
                assert probes["resume"]["outcome"]["response"] == key([stop["resumed_witness"]])
            else:
                assert stop["witness"] is not None and stop["resumed_witness"] is None
                assert probes["cold-boundary"]["outcome"]["response"] == key([stop["witness"]])
            serial.append(stop)
            head = stop["head"]
            hibernated = stop
    assert actual == {k: n for k, n in serial[-1]["measured"].items() if n or k in actual}
    assert charge == {k: n for k, n in serial[-1]["charged"].items() if n or k in charge}
    held = read(folder/"held.json")
    assert held["query"] == entry["objects"]["audit-public"] and len(held["results"]) == method["held"]
    for target in released[-(DELAY+1):]:
        prefix[target["scope"]][target["digit"]] = LABELS.index(target["label"])
    offset = 0
    for probe in held_probes:
        n = probe["outcome"]["n"]
        batch = held["results"][offset:offset+n]
        assert probe["head"] == state(serial[-1]["head"])["parent"]
        assert probe["outcome"]["response"] == key(batch)
        assert probe["outcome"]["input"] == key([observation(q, prefix if rag else None) for q in audit[offset:offset+n]])
        assert probe["actual"] == units([length for p in batch for length in p["tokens"]], batch[0]["padded"])
        offset += n
        for row in batch:
            check_forecast(row, rag)
    assert offset == method["held"]
    return forecast, held["results"], dict(actual), {"sha256": file_hash(folder/"workers.json"),
        "resume_pid": [s["pid"] for s in serial], "seconds": round(fsum(s["wall_seconds"] for s in serial), 3),
        "updates": counters["draws"], "initial": initial["snapshot"], "terminal": serial[-1]["snapshot"]}


def outcome(rows, target, prior):
    factor, flat, frozen = (rows[name] for name in ("factor", "flat", "frozen"))
    gold = LABELS.index(target["label"])
    legal = mapping(prior)
    numeric = [int(j == target["digit"]) for j in range(4)]
    forecasts = {name: rows[name]["code"] for name in RUNS}
    forecasts.update(rag=frozen["rag"], **{
        "factor-after-reset": compose(factor["mixed"], UNIFORM),
        "factor-bank-frozen-numeric": compose(frozen["mixed"], factor["map"]),
        "factor-known-binding": compose(factor["mixed"], legal),
        "frozen-known-binding": compose(frozen["mixed"], legal),
        "semantic-upper-bound": compose(numeric, legal),
    })
    for p in forecasts.values():
        check_probability(p)
    assert all(abs(a-b) < 2.e-7 for a,b in zip(compose(factor["mixed"], factor["map"]), factor["code"], strict=True))
    return {name: int(best(p) == gold) for name,p in forecasts.items()} | {
        f"{arm}/{view}": int(best(rows[arm][view]) == target["digit"]) for arm in RUNS for view in ARITHMETIC
    } | {"factor-bank-correct": int(best(factor["map"][target["digit"]]) == gold)}


def tally(result, group, observation):
    result[group].update(observation)
    result[group]["n"] += 1


def metrics(forecasts, audit, released, held):
    train, tests, families, periods = (defaultdict(Counter) for _ in range(4))
    prefix = defaultdict(dict)
    for index, target in enumerate(released):
        available = index-DELAY-1
        if available >= 0:
            old = released[available]
            prefix[old["scope"]][old["digit"]] = LABELS.index(old["label"])
        predictions = {arm: forecasts[arm][index] for arm in RUNS}
        grade = outcome(predictions, target, prefix[target["scope"]])
        tally(train, "all", grade)
        tally(train, target["lane"], grade)
        tally(periods, index//(5*TASKS)+1, grade)
    for old in released[-(DELAY+1):]:
        prefix[old["scope"]][old["digit"]] = LABELS.index(old["label"])
    for index, target in enumerate(held):
        grade = outcome({arm: audit[arm][index] for arm in RUNS}, target, prefix[target["scope"]])
        tally(tests, "all", grade)
        tally(tests, target["lane"], grade)
        tally(families, target["family"], grade)
    return {"stream": train, "held": tests, "held_families": families, "periods": periods}


def summarize(root):
    method, registration = inputs(root)
    assert method["exclusion"] == file_hash(root/"excluded.json")
    seen = set(read(root/"excluded.json"))
    verification = []
    for entry in registration["cohorts"]:
        seed = entry["seed"]
        stream, released, audit, held = dataset(root/"cohorts"/str(seed), entry, method, seen)
        forecasts, queries, resources, checkpoints = {}, {}, {}, {}
        for arm in RUNS:
            forecasts[arm], queries[arm], resources[arm], checkpoints[arm] = verify_run(
                root/"runs"/str(seed)/arm, method, entry, stream, released, audit, arm=="frozen")
        # The registered active arms used the same prompts, number of forwards,
        # padded tokens, backwards, legal feedback, and initiation weights.
        assert resources["flat"] == resources["factor"]
        live = [checkpoints[name]["initial"] for name in RUNS]
        assert all(all(state[k] == live[0][k] for k in state if k != "protocol-schema.json") for state in live)
        assert all(checkpoints[arm]["initial"]["adapters.safetensors"] != checkpoints[arm]["terminal"]["adapters.safetensors"]
                   for arm in ARMS)
        assert all(checkpoints[arm]["initial"]["protocol-head.safetensors"] != checkpoints[arm]["terminal"]["protocol-head.safetensors"]
                   for arm in ARMS)
        assert checkpoints["frozen"]["initial"] == checkpoints["frozen"]["terminal"]
        assert all(f["prompts"] == g["prompts"] and f["tokens"] == g["tokens"]
                   for f,g in zip(forecasts["flat"]+queries["flat"], forecasts["factor"]+queries["factor"], strict=True))
        verification.append({"seed": seed, "counts": metrics(forecasts, queries, released, held),
                             "updates_and_resume": checkpoints, "measured": resources})
    effects = [(r["counts"]["stream"]["all"]["factor"]-r["counts"]["stream"]["all"]["flat"])/len(stream)
               for r in verification]
    possible = sorted(fsum(row)/len(row) for row in product(effects, repeat=len(effects)))
    limits = [possible[max(0, ceil(p*len(possible))-1)] for p in (.025, .975)]
    report = {"verified": True, "engineering": method["engineering"], "registration": file_hash(root/"registration.json"),
              "conditions": CONDITIONS, "primary_paired": {"mean": fsum(effects)/len(effects), "per_history": effects,
              "history_bootstrap_95pct_descriptive": limits}, "cohorts": verification,
              "interpretation": "engineering check" if method["engineering"] else "development histories, not independent confirmation"}
    put(root/"verification.json", report)
    for row in verification:
        print(row["seed"], {k: row["counts"]["stream"]["all"][k] for k in (*RUNS, "rag", "n")},
              {k: row["counts"]["held"]["transfer"][k] for k in (*RUNS, "rag", "n")}, flush=True)
    print("VERIFIED", report["registration"], report["primary_paired"], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    summarize(cli.parse_args().root)
