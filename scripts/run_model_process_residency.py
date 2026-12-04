"""Exercise causal sleep and shared admission with actual Linux model workers."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from os import getpid, kill
from pathlib import Path
from random import Random, SystemRandom
from signal import SIGKILL
from time import monotonic_ns

from model_process import Conflict, Experience, ProcessStore
from model_process.dispatch import choose_visible
from model_process.isolated_backend import BackendUnavailable, IsolatedBackend
from model_process.residency import ResidentSlot
from model_process.supervisor import choose_dispatch, choose_learning
from scripts.model_process_cycle_workload import file_hash, put


HORIZON = 160
COLD_TICKS = 3
MEMORY_BYTES = 192 * 2**20
POLICIES = ("resident", "break-even")
ACTORS = ("processor-a", "processor-b", "processor-c")
PLAN = {
    "horizon": HORIZON, "reload_ticks": COLD_TICKS, "address_space_bytes": MEMORY_BYTES,
    "seeds": 3, "worker_capacity": 1, "max_live_ticks": HORIZON, "policies": list(POLICIES),
    "clock_units": "logical workload quanta",
    "wall_units": "nanoseconds",
    "endpoint": "deadline completions and actually resident logical quanta",
}


PROSPECTIVE = {
    **PLAN, "seeds": 6, "policies": [*POLICIES, "plan-resident", "plan-break-even"],
    "primary": "deadline completions and residency under independently registered queues",
}


def materialize(seed):
    rng = Random(seed)
    prepared = []
    clock = 0
    for burst in range(13):
        primary = rng.choice(ACTORS)
        count = rng.randrange(2, 5)
        if clock + 18 >= HORIZON:
            break
        for index in range(count):
            target = primary if index == 0 or rng.random() < .76 else rng.choice(ACTORS)
            earliest = clock + index // 2
            kind = "learn" if index % 3 == 1 else "infer"
            item = {
                "id": f"{burst:02}-{index}", "actor": target, "ready": earliest,
                "due": earliest + rng.randrange(5, 12), "kind": kind,
                "valid": kind == "infer" or rng.random() < .69,
            }
            prepared.append(item)
        clock += rng.choice((6,7,9,12,18))
    return sorted(prepared, key=lambda item: (item["ready"], item["id"]))


def register(root, code, prospective):
    root.mkdir()
    plan = PROSPECTIVE if prospective else PLAN
    seeds = SystemRandom().sample(
        range(7_360_000, 7_610_000) if prospective else range(7_110_000, 7_360_000), plan["seeds"]
    )
    for seed in seeds:
        put(root / f"work-{seed}.json", materialize(seed))
    put(root / "registration.json", {
        "plan": plan, "code": code, "seeds": seeds,
        "streams": {str(seed): file_hash(root / f"work-{seed}.json") for seed in seeds},
    })


class Workers:
    """Witness each real worker and its kernel constraint before use."""

    def __init__(self, root, source, launcher, store):
        scratch = root / "worker"
        scratch.mkdir()
        marker = root / "authority" / "holdout.json"
        put(marker, {"fixture": "evaluator-only"})
        rights = [
            "r:/usr", "r:/lib", "r:/lib64", "r:/etc/ld.so.cache", "r:/proc", "r:/sys",
            "r:/dev/urandom", "w:/dev/null", f"w:{scratch}", f"r:{source}",
        ]
        self.command = [
            "prlimit", f"--as={MEMORY_BYTES}:{MEMORY_BYTES}", "--cpu=30:30", "--",
            "unshare", "--user", "--map-root-user", "--net", str(launcher), *rights, "--",
            "/usr/bin/python3", "-S", "-B", "-m", "scripts.check_model_process_isolated_backend",
            "worker", "--private", str(marker), "--private", str(store.root / "metadata.sqlite"),
        ]
        self.root = root
        self.source = source
        self.env = {
            "PATH": "/usr/bin:/bin", "PYTHONUTF8": "1", "PYTHONPATH": f"{source}/src:{source}",
            "TMPDIR": str(scratch),
        }
        self.launches = []

    def launch(self, actor):
        # A new launch is refused while one of this controller's workers is alive.
        if any(Path(f"/proc/{row['pid']}").exists() for row in self.launches):
            raise Conflict("prior worker was not reaped")
        started = monotonic_ns()
        name = f"worker-{len(self.launches)+1:03}.log"
        with (self.root / name).open("xb") as log:
            backend = IsolatedBackend(self.command, cwd=self.source, env=self.env, stderr=log, timeout=12)
        try:
            limit = Path(f"/proc/{backend.pid}/limits").read_text()
            line = next(value for value in limit.splitlines() if value.startswith("Max address space"))
            assert line.split()[3:5] == [str(MEMORY_BYTES)] * 2
            assert backend.worker_pid == backend.pid != getpid()
            self.launches.append({
                "actor": actor, "pid": backend.pid, "wall_ns": monotonic_ns() - started,
                "address_space_bytes": MEMORY_BYTES, "log": name,
            })
            return backend
        except BaseException:
            backend.close()
            raise

    def evidence(self):
        for row in self.launches:
            assert not Path(f"/proc/{row['pid']}").exists()
            payload = (self.root / row["log"]).read_bytes()
            assert payload.count(b"Kernel denied controller file") == 2
            yield {**row, "reaped": True, "blocked_reads": 2, "log_sha256": sha256(payload).hexdigest()}


def receive(process, job, clock):
    # The fixture carries an independently supplied admissible expectation.
    if job["kind"] == "infer":
        return {"output": process.infer(job["id"]), "head": process.commit}
    earlier = int(process.backend.snapshot()["value"])
    exp = Experience(job["id"], process.process_id, process.commit, job["id"], ("measured",),
                     "released fixture", 1., "fixture-owner", f"released by tick {clock}", True, "A")
    process.observe(exp)
    decision = choose_learning([(clock, 1.)], lease=1,
                               live_updates=process.state["accepted_updates"], revisit_loss=None)
    assert decision.action == "learn"
    expected = earlier + int(job["valid"])

    def quality(backend):
        return {"committed_target": -abs(int(backend.snapshot()["value"]) - expected)}

    result = process.learn(exp.episode_id, quality, steps=decision.steps, max_drop=0.)
    assert result["accepted"] == job["valid"]
    kept = int(process.backend.snapshot()["value"])
    return {"published": result["accepted"], "value": kept, "head": process.commit}


def exercise(work,root,source,launcher,policy):
    root.mkdir()
    store = ProcessStore(root / "authority" / "store")
    workers = Workers(root, source, launcher, store)
    pending = {}
    release = {}
    for item in work:
        release.setdefault(item["ready"], []).append(item)
    measures = Counter()
    log = []
    awake_since = 0
    idle = 0
    with ResidentSlot(store, workers.launch) as slot:
        try:
            with ResidentSlot(store, workers.launch):
                raise AssertionError("a second controller acquired the slot")
        except Conflict:
            pass
        for clock in range(HORIZON):
            started = monotonic_ns()
            pending.update((entry["id"], entry) for entry in release.get(clock, ()))
            missed = sorted(key for key, job in pending.items() if job["due"] < clock)
            for key in missed:
                del pending[key]
            measures["expired"] += len(missed)
            active = slot.current
            resident = active.process_id if active else None
            details = {}
            if active is not None and clock < awake_since:
                action = "reload-quanta"
            elif pending:
                if policy.startswith("plan-"):
                    chosen = choose_visible(pending.values(), clock=clock, resident=resident, startup=COLD_TICKS)
                else:
                    chosen = min(pending.values(), key=lambda job: (job["due"], job["actor"] != resident, job["id"]))
                idle = 0
                if chosen is None:
                    action = "idle-no-feasible-job"
                elif chosen["actor"] != resident:
                    old_worker = None if active is None else active.backend.pid
                    active = slot.activate(chosen["actor"])
                    awake_since = clock + COLD_TICKS
                    action = "switch" if old_worker is not None else "wake"
                    details = {"job": chosen["id"], "ready_at": awake_since, "previous_pid": old_worker,
                               "head": active.commit}
                else:
                    action = chosen["kind"]
                    details = {"job": chosen["id"], **receive(active, chosen, clock)}
                    del pending[chosen["id"]]
            elif active is not None:
                decision = choose_dispatch(task_ready=False, idle_slots=idle, reload_cost=COLD_TICKS)
                if policy.endswith("break-even") and decision == "hibernate":
                    details = {"pid": active.backend.pid}
                    slot.park()
                    idle = 0
                    action = "hibernate"
                else:
                    idle += 1
                    action = "idle-awake"
            else:
                action = "idle-cold"
            active = slot.current
            active_id = active.process_id if active else None
            pid = active.backend.pid if active else None
            assert not active or Path(f"/proc/{pid}").exists()
            measures[action] += 1
            measures["resident_quanta"] += active is not None
            log.append({"clock": clock, "action": action, "active": active_id, "pid": pid, "missed": missed,
                        "info": details, "wall_ns": monotonic_ns() - started})
    remaining = sorted(pending)
    assert measures["infer"] + measures["learn"] + measures["expired"] + len(remaining) == len(work)
    refs = {}
    for actor in sorted({row["actor"] for row in workers.launches}):
        state = store.process(actor)
        assert state["status"] == "HIBERNATED"
        refs[actor] = {"head": state["head"], "generation": state["generation"],
                       "value": int(store.snapshot(state["head"])["value"])}
    witness = list(workers.evidence())
    put(root / "timeline.json", {"policy": policy, "timeline": log, "measures": measures, "remaining": remaining,
                                "workers": witness, "final": refs, "controller": getpid()})


def fault(root, source, launcher):
    root.mkdir()
    store = ProcessStore(root / "authority" / "store")
    workers = Workers(root, source, launcher, store)
    with ResidentSlot(store, workers.launch) as slot:
        session = slot.activate(ACTORS[0])
        from subprocess import run
        from sys import executable

        command = [executable, "-B", "-m", "scripts.run_model_process_residency",
                   "check-busy", "--root", str(store.root)]
        contender = run(command, cwd=source, capture_output=True, text=True, check=False)
        assert contender.returncode == 41 and contender.stdout.strip() == "exclusive lease refused"
        sample = {"kind": "learn", "id": "verified-before-fault", "valid": True}
        committed = receive(session, sample, 0)
        at_fault = session.backend.pid
        generation = store.process(session.process_id)["generation"]
        kill(at_fault, SIGKILL)
        try:
            slot.park()
        except BackendUnavailable:
            pass
        else:
            raise AssertionError("the killed backend provided a fresh snapshot")
        assert slot.current is None
        assert store.process(session.process_id)["head"] == committed["head"]
        updated = slot.activate(ACTORS[0])
        assert updated.backend.pid != at_fault and updated.commit == committed["head"]
        assert updated.infer("restored") == ["restored", 1]
        try:
            session.infer("stale")
        except Conflict:
            pass
        else:
            raise AssertionError("failed session retained the authority to infer")
        assert store.process(session.process_id)["generation"] > generation
        resumed = updated.backend.pid
    put(root / "fault.json", {"before": committed, "killed_pid": at_fault, "resumed_pid": resumed,
                             "worker_evidence": list(workers.evidence()), "restored": True,
                             "old_session_fenced": True, "independent_lease_refused": True})


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "run", "check-busy"))
    for field in ("root", "source", "launcher"):
        p.add_argument("--"+field, type=Path)
    p.add_argument("--code")
    p.add_argument("--prospective", action="store_true")
    a = p.parse_args()
    if a.mode == "prepare":
        register(a.root, a.code, a.prospective)
    elif a.mode == "check-busy":
        try:
            with ResidentSlot(ProcessStore(a.root), None):
                pass
        except Conflict:
            print("exclusive lease refused")
            raise SystemExit(41)
        raise AssertionError("a second process obtained the active slot")
    else:
        registry = loads((a.root / "registration.json").read_bytes())
        assert registry["plan"] in (PLAN, PROSPECTIVE)
        for seed in registry["seeds"]:
            tape = a.root / f"work-{seed}.json"
            assert file_hash(tape) == registry["streams"][str(seed)]
            work = loads(tape.read_bytes())
            for policy in registry["plan"]["policies"]:
                exercise(work, a.root / f"{seed}-{policy}", a.source, a.launcher, policy)
        fault(a.root / "fault", a.source, a.launcher)
