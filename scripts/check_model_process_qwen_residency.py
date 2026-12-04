"""Restore actual trained Qwen private states through one isolated GPU worker slot."""

from argparse import ArgumentParser
from hashlib import sha256
from os import getpid, kill
from pathlib import Path
from sys import stderr
from time import monotonic_ns

from model_process import Conflict, ProcessStore
from model_process.isolated_backend import BackendUnavailable, IsolatedBackend, serve_backend
from model_process.residency import ResidentSlot
from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_model_process_timed_sources import make_backend, setup_torch
from scripts.verify_model_process_cycle_study import lookup_object, read


ARM = ("online-ce", "date-contrast")
SPEC = {"base": "Qwen3.5-2B / registered timed-source revision",
        "scope": "committed terminal replay through kernel-isolated GPU workers",
        "probe": "each original captured resume-witness prompt, in two fixed sweeps",
        "sleep": "park prior worker before switching and fault the last owned worker once",
        "oracle": "exact committed object digests and actual original witness output"}


def private_digests(states):
    return {key: sha256(blob).hexdigest() for key, blob in states.items()}


def worker(args):
    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read", path.name, flush=True, file=stderr)
        else:
            raise AssertionError(f"worker gained access to {path.name}")
    torch = setup_torch(args.seed)
    backend = make_backend(args.weights, args.seed, args.arm)
    print("CUDA loaded bytes", torch.cuda.memory_allocated(), flush=True, file=stderr)
    serve_backend(backend)


def imports(formal, store):
    registration = read(formal / "registration.json")
    cycles = read(formal / "method.json")["plan"]["cycles"]
    actors = {}
    for entry in registration["cohorts"]:
        seed = entry["seed"]
        for arm in ARM:
            raw = formal / "runs" / str(seed) / arm
            session = read(raw / f"session-{cycles}.json")
            original = session["head"]
            commit = read(raw / "state" / "objects" / original)
            assert file_hash(raw / "state" / "objects" / original) == original
            assert commit["objects"] == session["snapshot"]
            states = {name: lookup_object(raw / "state", digest)
                      for name, digest in commit["objects"].items()}
            assert private_digests(states) == session["snapshot"]
            # This uses an existing public probe already committed during the run.
            probe = read(raw / "ledger.json")["submissions"][0]["observation"]
            ident = commit["process_id"]
            stored = store.spawn(ident, commit["base"], states, commit["state"])
            store.move(ident, stored, stored["head"], "HIBERNATED")
            actors[ident] = {"seed": seed, "arm": arm, "source_commit": original,
                             "source": raw.as_posix(), "state": session["snapshot"],
                             "prompt": probe, "prompt_sha256": sha256(probe.encode()).hexdigest(),
                             "original_prediction": session["witness"]}
    assert len(actors) == 6 and len({row["state"]["adapters.safetensors"] for row in actors.values()}) == 6
    return actors


def worker_start_tick(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return int(stat.rsplit(")", 1)[1].split()[19])


def worker_present(note):
    current = worker_start_tick(note["pid"])
    if "start_tick" not in note:
        return current is not None
    return (current == note["start_tick"]
            and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == note["boot_id"])


class QwenWorkers:
    def __init__(self, root, source, private, actors, args, *,
                 worker_module="scripts.check_model_process_qwen_residency", timeout=55,
                 completed_workers=0):
        scratch = root / "worker-scratch"
        scratch.mkdir(exist_ok=completed_workers > 0)
        self.completed_workers = completed_workers
        site = [p.resolve() for p in args.site]
        libraries = [p.resolve() for p in args.library]
        paths = [
            "r:/usr", "r:/lib", "r:/lib64", "r:/etc/ld.so.cache", "r:/proc", "r:/sys",
            "r:/dev/urandom", "w:/dev/null", "w:/dev/dxg", f"w:{scratch}", f"r:{source}",
            f"r:{args.weights.parent.parent}", *(f"r:{path}" for path in site + libraries),
        ]
        self.command = [
            "unshare", "--user", "--map-root-user", "--net", str(args.launcher),
            *paths, "--", "/usr/bin/python3", "-S", "-B", "-m", worker_module,
            "worker", "--weights", str(args.weights),
        ]
        for item in private:
            self.command.extend(("--private", str(item.resolve())))
        self.env = {
            "PATH": "/usr/bin:/bin", "PYTHONUTF8": "1",
            "PYTHONPATH": ":".join(map(str, (source / "src", source, *site))),
            "TMPDIR": str(scratch), "HOME": str(scratch), "USER": "model-worker",
            "HF_HOME": str(scratch / "huggingface"), "TORCHINDUCTOR_CACHE_DIR": str(scratch / "inductor"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "LD_LIBRARY_PATH": ":".join(map(str, (Path("/usr/lib/wsl/lib"), *libraries))),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        }
        self.actors = actors
        self.root = root
        self.source = source
        self.released = []
        self.timeout = timeout

    def launch(self, actor):
        assert not any(Path(f"/proc/{worker['pid']}").exists() for worker in self.released)
        expected = self.actors[actor]
        argv = [*self.command, "--seed", str(expected["seed"]), "--arm", expected["arm"]]
        file = self.root / f"worker-{self.completed_workers + len(self.released) + 1:03}.log"
        started = monotonic_ns()
        with file.open("xb") as error:
            model = IsolatedBackend(argv, cwd=self.source, env=self.env, stderr=error, timeout=self.timeout)
        assert model.pid == model.worker_pid != getpid()
        self.released.append({"pid": model.pid, "time_ns": monotonic_ns() - started, "actor": actor,
                              "log": file.name})
        return model

    def evidence(self, denied, *, notes=None):
        for note in self.released if notes is None else notes:
            assert not worker_present(note)
            log = self.root / note["log"]
            detail = log.read_text(errors="replace")
            assert detail.count("Kernel denied evaluator read") == denied
            memory = next(line for line in detail.splitlines() if line.startswith("CUDA loaded bytes"))
            assert int(memory.split()[-1]) > 0
            yield {**note, "kernel_denied": denied, "log_sha256": file_hash(log),
                   "allocated_cuda": int(memory.split()[-1]), "reaped": True}


def resume_all(args):
    from signal import SIGKILL

    root = args.output
    root.mkdir()
    source = args.source.resolve()
    formal = args.formal.resolve()
    assert read(formal / "method.json")["stage"] == "formal"
    marker = root / "controller-only" / "sentinel.json"
    store = ProcessStore(root / "controller-only" / "store")
    put(marker, {"role": "private controller witness"})
    actors = imports(formal, store)
    put(root / "import-map.json", {i: {k: v for k, v in mapping.items() if k != "prompt"}
                                  for i, mapping in actors.items()})
    denied = [marker, store.root / "metadata.sqlite", formal / "cohorts" /
              str(next(iter(actors.values()))["seed"]) / "audit-private.json"]
    workers = QwenWorkers(root, source, denied, actors, args)
    evidence = []

    def probe(session):
        actor = session.process_id
        promise = actors[actor]
        before = private_digests(session.backend.snapshot())
        assert before == promise["state"]
        started = monotonic_ns()
        actual = session.infer(promise["prompt"])
        assert actual == promise["original_prediction"]
        # A physical inference can change transient memory. It leaves private bytes intact here.
        assert private_digests(session.backend.snapshot()) == before
        evidence.append({"actor": actor, "pid": session.backend.pid, "head": session.commit,
                         "original": promise["source_commit"], "snapshot": before,
                         "prompt": promise["prompt_sha256"], "forecast": actual,
                         "probe_ns": monotonic_ns() - started})
        print("Qwen witness", actor, session.backend.pid, flush=True)

    with ResidentSlot(store, workers.launch) as slot:
        order = list(actors)
        for ident in order + order:
            probe(slot.activate(ident))
        prior = slot.current
        assert prior is not None
        pid = prior.backend.pid
        head = prior.commit
        kill(pid, SIGKILL)
        try:
            slot.park()
        except BackendUnavailable:
            pass
        else:
            raise AssertionError("killed GPU worker could still checkpoint")
        checkpoint = slot.activate(prior.process_id)
        assert checkpoint.commit == head and checkpoint.backend.pid != pid
        probe(checkpoint)
        try:
            prior.infer("stale")
        except Conflict:
            pass
        else:
            raise AssertionError("failed GPU session retained access")
    result = {"plan": SPEC, "formal_registration": file_hash(formal / "registration.json"),
              "individual_actors": len(actors), "exact_replays": len(evidence), "probes": evidence,
              "fault": {"pid": pid, "replacement": checkpoint.backend.pid,
                        "head_preserved": True, "old_session_fenced": True},
              "workers": list(workers.evidence(len(denied)))}
    put(root / "result.json", result)
    print("Qwen isolated worker replays", result["exact_replays"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("worker", "run"))
    for name in ("weights", "source", "output", "formal", "launcher"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--private", type=Path, action="append", default=[])
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--library", type=Path, action="append", default=[])
    p.add_argument("--arm", choices=ARM)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.mode == "worker":
        worker(args)
    else:
        resume_all(args)
