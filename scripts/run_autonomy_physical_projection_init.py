"""Pair two compact initialization methods on fresh CUDA 500-task histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from os import pathsep
from pathlib import Path
from secrets import token_hex
from subprocess import PIPE, Popen, check_output
from time import monotonic

from scripts.autonomy_composed_output_factors import CAPACITY, PUBLIC_CACHE, WIDTH
from scripts.autonomy_composed_rank import EPOCHS, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS, WEIGHT_COUNT
from scripts.autonomy_composed_weighted_projection import compact
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL
from scripts.run_autonomy_composed_weight_refresh import NUMERIC
from scripts.run_autonomy_hidden_rank_bank import MAX_FIT_ERROR, MID, STEPS, binding
from scripts.run_autonomy_physical_late_receipts import PhysicalDriver, check_physical, record_numeric
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "physical-marginal-projection-development-v1"
ARMS = ("uniform", "marginal")
BASELINE, CANDIDATE = ARMS
CONTROLS = (NUMERIC, *NUMERICAL)
COUNT = 6
RANGE = (3_989_000_000, 3_990_000_000)
DOC = "docs/autonomy-physical-marginal-projection.md"


def prepare(root, previous, physical):
    tracked = check_output(["git", "ls-files", "-z", "scripts", "src", DOC]).decode().split("\0")[:-1]
    assert DOC in tracked
    assert not check_output(["git", "status", "--porcelain", "--", "scripts", "src", DOC])
    assert sha(previous / "audit.json") == sha(previous / "replayed-audit.json")
    config = {
        "name": NAME, "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {p: sha(Path(p)) for p in tracked},
        "program": sha(previous / "audit.json"), "program_input": sha(previous / "input.json"),
        "physical_parent": sha(physical / "input.json"), "base": read(physical / "method.json")["base"],
        "price": read(previous / "method.json")["price"], "physical_arms": list(ARMS),
        "controls": list(CONTROLS), "tasks": STEPS, "phases": EPOCHS, "capacity": CAPACITY,
        "width": WIDTH, "parameters": TOTAL_SCALARS, "weights": WEIGHT_COUNT,
        "basis_cache": PUBLIC_CACHE, "restart": MID, "bootstrap": 935073229,
    }
    root.mkdir()
    durable(root / "method.json", config)
    keys = draw_history_keys(RANGE, COUNT)
    durable(root / "draw.json", {"seeds": keys, "nonce": token_hex(24),
                                "errors": {str(seed): 16 * (i % 3) for i, seed in enumerate(keys)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in ("method.json", "draw.json")})
    print("Sealed matched CUDA projection ablation", sha(root / "input.json"), flush=True)


def inputs(root):
    seal = read(root / "input.json")
    assert set(seal) == {"method.json", "draw.json"}
    assert all(sha(root / p) == h for p, h in seal.items())
    cfg, draw = (read(root / p) for p in ("method.json", "draw.json"))
    assert cfg["name"] == NAME and (cfg["tasks"], cfg["phases"], cfg["restart"]) == (STEPS, EPOCHS, MID)
    assert cfg["physical_arms"] == list(ARMS) and cfg["controls"] == list(CONTROLS)
    assert (cfg["capacity"], cfg["width"], cfg["parameters"], cfg["weights"]) == (
        CAPACITY, WIDTH, TOTAL_SCALARS, WEIGHT_COUNT)
    assert len(set(draw["seeds"])) == COUNT and all(RANGE[0] <= s < RANGE[1] for s in draw["seeds"])
    assert set(draw["errors"]) == set(map(str, draw["seeds"]))
    assert sorted(draw["errors"].values()) == [0, 0, 16, 16, 32, 32]
    return cfg, draw


class ProjectionDriver(PhysicalDriver):
    def __init__(self, seed, projection, world, truth, faults, cfg, call):
        # The earlier worker provides the accepted old-slot hold and receipt timing.
        super().__init__(seed, "old-hold", world, truth, faults, cfg, call)
        self.projection = projection

    def train(self, clock, evidence, points, **detail):
        if self.projection == BASELINE:
            super().train(clock, evidence, points, **detail)
            return
        assert self.projection == CANDIDATE
        points, self.active_mass = compact(self.learner, "marginal")
        fitted = self.call("fit", support=points.tolist(), initial_mass=self.active_mass.tolist())
        assert fitted["max_error"] <= MAX_FIT_ERROR
        self.coefficients[self.active] = fitted["support"]
        self.events.append({
            "clock": clock, "write": evidence, "support_sha": stamp(points.tolist()),
            "prediction_sha": stamp(fitted["support"]), "error": fitted["max_error"],
        } | detail)

    def checkpoint(self):
        return super().checkpoint() | {"projection": self.projection}

    def restore(self, snapshot):
        assert snapshot["projection"] == self.projection
        super().restore(snapshot)
        assert self.checkpoint() == snapshot


def part(cfg, draw, seed, arm, half, call, previous=None):
    driver = ProjectionDriver(seed, arm, *binding(draw, seed), cfg, call)
    if previous is None:
        assert half == 0 and driver.call("reset") is True
    else:
        assert half == 1
        driver.restore(previous["state"])
        assert driver.call("restore", name=f"{seed}-{arm}-{MID}") == driver.slots
        assert driver.call("audit") == previous["audit"]
    for t in range(half * MID, (half + 1) * MID):
        driver.step(t)
    snapshot, audit = driver.checkpoint(), driver.call("audit")
    check_physical(snapshot, audit)
    weights = driver.call("save", name=f"{seed}-{arm}-{(half + 1) * MID}")
    return {
        "seed": seed, "arm": arm, "part": half, "state": snapshot, "audit": audit, "weights": weights,
        "rows": driver.rows, "actions": driver.actions, "events": driver.events, "rpcs": driver.rpcs,
    }


@contextmanager
def device(args, index, cfg):
    local, weights = args.root / f"worker-{index}", args.root / "weights"
    local.mkdir()
    denied = [args.root / p for p in ("method.json", "draw.json", "input.json")]
    roots = [args.source, args.model.parent.parent, *args.site, *(Path(p) for p in
             ("/usr", "/lib", "/lib64", "/etc/ld.so.cache", "/proc", "/sys", "/dev/urandom"))]
    assert all(not any(p.is_relative_to(r) for r in (*roots, local, weights)) for p in denied)
    mode = "r" if index == 2 else "w"
    cmd = [
        "unshare", "--user", "--map-root-user", "--pid", "--net", "--mount-proc", "--fork", str(args.launcher),
        *(f"r:{p}" for p in roots), f"{mode}:{weights}", f"w:{local}", "w:/dev/dxg", "w:/dev/null", "--",
        "/usr/bin/python3", "-S", "-B", "-m", "scripts.autonomy_composed_initialized_bank",
        "--model", str(args.model), "--checkpoints", str(weights),
    ]
    for path in denied:
        cmd.extend(("--deny", str(path)))
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(local), "TMPDIR": str(local), "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": pathsep.join(map(str, (args.source / "src", args.source, *args.site))),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "LD_LIBRARY_PATH": "/usr/lib/wsl/lib", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "USER": "model-worker", "TORCHINDUCTOR_CACHE_DIR": str(local / "inductor"),
    }
    with (args.root / f"worker-{index}.log").open("x") as log, Popen(
        cmd, cwd=args.source, env=env, stdin=PIPE, stdout=PIPE, stderr=log, text=True,
    ) as proc:
        try:
            identity = receive(proc.stdout)
            assert identity == {"base": cfg["base"], "parameters": TOTAL_SCALARS, "denied": len(denied)}

            def call(packet):
                send(proc.stdin, packet)
                return receive(proc.stdout)

            yield {"pid": proc.pid, "identity": identity}, call
            send(proc.stdin, {})
            assert proc.wait(timeout=30) == 0
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def capture(args):
    cfg, draw = inputs(args.root)
    assert all(sha(Path(p)) == sha(args.source / p) == h for p, h in cfg["files"].items())
    (args.root / "weights").mkdir()
    processes, records, cold = [], {}, {}
    start = monotonic()
    for half in (0, 1):
        with device(args, half, cfg) as (metadata, call):
            processes.append(metadata)
            for seed in draw["seeds"]:
                for arm in ARMS:
                    prefix = args.root / f"run-{seed}-{arm}"
                    previous = load_gzip(Path(f"{prefix}-0.json.gz")) if half else None
                    path = Path(f"{prefix}-{half}.json.gz")
                    save_gzip(path, part(cfg, draw, seed, arm, half, call, previous))
                    records[path.name] = sha(path)
                print("Matched CUDA halves completed", half, seed, flush=True)
    with device(args, 2, cfg) as (metadata, call):
        processes.append(metadata)
        for seed in draw["seeds"]:
            for arm in ARMS:
                name = f"{seed}-{arm}-{STEPS}"
                final = load_gzip(args.root / f"run-{seed}-{arm}-1.json.gz")
                assert call({"op": "restore", "name": name})["reply"] == final["state"]["slots"]
                response = call({"op": "audit"})
                assert response["reply"] == final["audit"]
                cold[name] = response
            print("Third CUDA worker restored both finals", seed, flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for key, value in pool.map(record_numeric, [args.root] * COUNT, [cfg] * COUNT,
                                   [draw] * COUNT, draw["seeds"]):
            records[key] = value
    durable(args.root / "capture.json", {
        "records": records, "workers": processes, "cold": cold, "wall_seconds": round(monotonic() - start, 6),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "capture"))
    parser.add_argument("root", type=lambda p: Path(p).resolve())
    for name in ("previous", "physical", "source", "model", "launcher"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve())
    parser.add_argument("--site", type=lambda p: Path(p).resolve(), action="append", default=[])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.previous, args.physical)
    else:
        capture(args)
