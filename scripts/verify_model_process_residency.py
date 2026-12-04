"""Recompute resource occupancy, deadline outcomes and per-process version ancestry."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
from functools import lru_cache
from json import loads
from pathlib import Path
from sqlite3 import connect
from statistics import median


def read(path):
    return loads(path.read_bytes())


def verify_object(store, digest):
    payload = (store / "objects" / digest).read_bytes()
    assert sha256(payload).hexdigest() == digest
    return payload


def independently_replan(queue, at, resident, cold):
    """Score each first action using explicit surviving records, not bitmap states."""
    fixed = {job["id"]: job for job in queue}

    @lru_cache(maxsize=None)
    def continuation(now, actor, live):
        rows = [fixed[key] for key in live if fixed[key]["due"] >= now]
        live_ids = tuple(row["id"] for row in rows)
        return max([(0, 0), *(gain(now, actor, live_ids, job) for job in rows)])

    def gain(now, actor, live, job):
        if job["actor"] == actor:
            count, switches = continuation(now + 1, actor, tuple(key for key in live if key != job["id"]))
            return count + 1, switches
        if now + cold > job["due"]:
            return 0, -1
        count, switches = continuation(now + cold, job["actor"], live)
        return count, switches - 1

    alive = tuple(job["id"] for job in queue)
    results = [gain(at, resident, alive, job) for job in queue]
    if max(results) <= (0, 0):
        return None
    return queue[results.index(max(results))]


def timeline_verified(source, work, result, plan, policy):
    clock_cost = plan["reload_ticks"]
    trace, starts = result["timeline"], result["workers"]
    assert [row["clock"] for row in trace] == list(range(plan["horizon"]))
    assert result["policy"] == policy
    pids = set()
    for row in starts:
        assert row["pid"] not in pids and row["pid"] != result["controller"]
        pids.add(row["pid"])
        blob = (source / row["log"]).read_bytes()
        assert sha256(blob).hexdigest() == row["log_sha256"]
        assert row["address_space_bytes"] == plan["address_space_bytes"]
        assert row["reaped"] and row["wall_ns"] > 0 and row["blocked_reads"] == 2
        assert blob.count(b"Kernel denied controller file") == 2
    workers = iter(starts)
    archived = Counter()
    counts = Counter()
    actions = Counter()
    seen = Counter()
    backlog = {}
    retired = set()
    active = None
    pid = None
    idle = 0
    ready_at = 0
    store = source / "authority" / "store"
    for row in trace:
        clock = row["clock"]
        for job in work:
            if job["ready"] == clock:
                backlog[job["id"]] = job
        stale = sorted(job["id"] for job in backlog.values() if clock > job["due"])
        assert row["missed"] == stale and row["wall_ns"] > 0
        for key in stale:
            seen[key] += 1
            del backlog[key]
        counts["expired"] += len(stale)
        command = row["action"]
        info = row["info"]
        choices = sorted(backlog.values(), key=lambda j: (j["due"], j["actor"] != active, j["id"]))
        if active is not None and clock < ready_at:
            assert command == "reload-quanta"
        elif choices:
            job = independently_replan(choices, clock, active, clock_cost) if policy.startswith("plan-") else choices[0]
            if job is None:
                assert command == "idle-no-feasible-job" and row["active"] == active and row["pid"] == pid
                idle = 0
                counts[command] += 1
                counts["resident_quanta"] += active is not None
                continue
            assert info["job"] == job["id"]
            idle = 0
            if job["actor"] != active:
                fresh = next(workers)
                assert command == ("switch" if active else "wake")
                assert info["previous_pid"] == pid
                if pid is not None:
                    retired.add(pid)
                active = job["actor"]
                pid = fresh["pid"]
                assert fresh["actor"] == active and pid not in retired
                ready_at = clock + clock_cost
                assert info["ready_at"] == ready_at
                content = loads(verify_object(store, info["head"]))
                assert content["process_id"] == active
                assert int(verify_object(store, content["objects"]["value"])) == archived[active]
            else:
                assert command == job["kind"] and pid not in retired
                seen[job["id"]] += 1
                del backlog[job["id"]]
                if command == "learn":
                    archived[active] += int(job["valid"])
                    actions["accepted" if job["valid"] else "rejected"] += 1
                    assert info["published"] == job["valid"] and info["value"] == archived[active]
                else:
                    assert info["output"] == [job["id"], archived[active]]
                content = loads(verify_object(store, info["head"]))
                assert content["process_id"] == active
                assert int(verify_object(store, content["objects"]["value"])) == archived[active]
        elif active:
            if policy.endswith("break-even") and idle >= clock_cost:
                assert command == "hibernate" and info["pid"] == pid
                retired.add(pid)
                active, pid, idle = None, None, 0
            else:
                assert command == "idle-awake"
                idle += 1
        else:
            assert command == "idle-cold"
        assert row["active"] == active and row["pid"] == pid
        counts[command] += 1
        counts["resident_quanta"] += active is not None
    assert next(workers, None) is None and result["remaining"] == sorted(backlog)
    assert all(v == 1 for v in seen.values())
    assert len(seen) + len(backlog) == len(work)
    counts = Counter({key:value for key,value in counts.items() if value})
    assert counts == Counter({key:value for key,value in result["measures"].items() if value})
    launch_count = Counter(row["actor"] for row in starts)
    assert len(starts) == counts["wake"] + counts["switch"]
    state = result["final"]
    assert set(state) == set(launch_count)
    uri = (store / "metadata.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(connect(uri, uri=True)) as sql:
        indexed = sql.execute("SELECT id,head,status,generation FROM processes ORDER BY id").fetchall()
        assert indexed == [(i, state[i]["head"], "HIBERNATED", state[i]["generation"]) for i in sorted(state)]
    for name, ref in state.items():
        ancestry = Counter()
        cursor = ref["head"]
        while cursor is not None:
            commit = loads(verify_object(store, cursor))
            assert commit["process_id"] == name
            ancestry[commit["metadata"]["kind"]] += 1
            cursor = commit["parent"]
        assert ancestry == Counter(spawn=1, hibernated=launch_count[name], learn=archived[name])
        assert ref["generation"] == 2 * launch_count[name] + archived[name]
        terminal = loads(verify_object(store, ref["head"]))
        assert int(verify_object(store, terminal["objects"]["value"])) == ref["value"] == archived[name]
    return {
        "deadlines": counts["infer"] + counts["learn"], "total": len(work),
        "inferences": counts["infer"], "learned_actions": counts["learn"], "expired": counts["expired"],
        "accepted_candidates": actions["accepted"], "rejected_candidates": actions["rejected"],
        "hibernate_actions": counts["hibernate"], "resident_quanta": counts["resident_quanta"],
        "worker_launches": len(starts), "blocked_reads": sum(row["blocked_reads"] for row in starts),
        "median_worker_launch_ns": median(row["wall_ns"] for row in starts),
        "total_loop_wall_ns": sum(row["wall_ns"] for row in trace),
    }


def verify(root):
    info = read(root / "registration.json")
    scores = {}
    for seed in info["seeds"]:
        source = root / f"work-{seed}.json"
        assert sha256(source.read_bytes()).hexdigest() == info["streams"][str(seed)]
        for policy in info["plan"]["policies"]:
            folder = root / f"{seed}-{policy}"
            score = timeline_verified(folder, read(source), read(folder / "timeline.json"), info["plan"], policy)
            scores.setdefault(str(seed), {})[policy] = score
    evidence = read(root / "fault" / "fault.json")
    assert evidence["restored"] and evidence["old_session_fenced"]
    assert evidence["independent_lease_refused"]
    assert [row["pid"] for row in evidence["worker_evidence"]] == [evidence["killed_pid"], evidence["resumed_pid"]]
    assert evidence["killed_pid"] != evidence["resumed_pid"]
    path = root / "fault" / "authority" / "store"
    old = loads(verify_object(path, evidence["before"]["head"]))
    assert int(verify_object(path, old["objects"]["value"])) == 1
    return {"registration_sha256": sha256((root/"registration.json").read_bytes()).hexdigest(),
            "fault": evidence, "scores": scores}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    from json import dumps
    result = verify(args.root)
    with args.out.open("x", encoding="utf-8", newline="\n") as file:
        file.write(dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    print(dumps(result["scores"], sort_keys=True), flush=True)
