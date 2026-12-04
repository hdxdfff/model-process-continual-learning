"""Register new paid histories before importing previously learned numerical cells."""

from argparse import ArgumentParser
from functools import cache
from itertools import product
from json import loads
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from subprocess import check_output

from safetensors.numpy import load, save

from mpbench.h1_workload import LABELS, OPS, _render
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import (
    ACQUISITION_POLICIES, CROSSED_TRANSFER_POLICIES, JOINT_DONOR_JOINT_ACTIVE, JOINT_DONOR_JOINT_FIXED,
    JOINT_DONOR_LOCAL_FIXED, LOCAL_DONOR_JOINT_FIXED, LOCAL_DONOR_LOCAL_ACTIVE, LOCAL_DONOR_LOCAL_FIXED,
    ORIGIN_FILES, ORIGIN_INITIAL, ORIGIN_LOCAL, ORIGIN_SUPPORT, ORIGIN_TRAINED, RAG_ACTIVE, TRANSFER_POLICIES, cells_only,
)
from scripts.model_process_numeric_cell import DSL
from scripts.model_process_protocol_factor import DELAY, data, key
from scripts.run_model_process_delayed_qualification import FAMILY
from scripts.run_model_process_paid_binding import (
    FILES, PANEL_SIZE, PASS, SHEETS, geometry, hashes, inherited_panels, payload, replay_shape, unseen_probes,
)
from scripts.run_model_process_protocol_factor import exclusions
from scripts.verify_model_process_cycle_study import read, semantics


VERSION = "model-process-private-history-transfer-v1"
DONOR_MODE = "posterior-fixed5"
CROSSED = {
    "dsl": (("ADD", "SUB", "MUL", "ADD"), ("MUL", "ADD", "SUB", "MUL")),
    "table": (("MAX", "EQ"), ("MIN", "GE")),
}
PAIRS = (
    ("posterior-inherited-fixed5", "posterior-fixed5"),
    ("posterior-inherited-active5", "posterior-active5"),
    ("posterior-inherited-active5", "posterior-inherited-fixed5"),
    ("posterior-inherited-active4", "posterior-inherited-fixed5"),
)
LOCAL_PAIRS = (
    (LOCAL_DONOR_LOCAL_FIXED, JOINT_DONOR_JOINT_FIXED),
    (JOINT_DONOR_LOCAL_FIXED, JOINT_DONOR_JOINT_FIXED),
    (LOCAL_DONOR_JOINT_FIXED, JOINT_DONOR_JOINT_FIXED),
    (LOCAL_DONOR_LOCAL_FIXED, JOINT_DONOR_LOCAL_FIXED),
    (LOCAL_DONOR_LOCAL_FIXED, LOCAL_DONOR_JOINT_FIXED),
    (LOCAL_DONOR_LOCAL_ACTIVE, LOCAL_DONOR_LOCAL_FIXED),
    (LOCAL_DONOR_LOCAL_ACTIVE, JOINT_DONOR_JOINT_ACTIVE),
    (JOINT_DONOR_JOINT_ACTIVE, JOINT_DONOR_JOINT_FIXED),
)

ACQUISITION_PAIRS = (
    (LOCAL_DONOR_LOCAL_ACTIVE, RAG_ACTIVE),
    (LOCAL_DONOR_LOCAL_ACTIVE, LOCAL_DONOR_LOCAL_FIXED),
    (LOCAL_DONOR_LOCAL_ACTIVE, "frozen"),
    (RAG_ACTIVE, "frozen"),
    (LOCAL_DONOR_LOCAL_FIXED, "frozen"),
)


def donor_data(root, entry):
    seed = entry["seed"]
    path = root / "runs" / str(seed) / DONOR_MODE
    source = root / "cohorts" / str(seed) / "public.json"
    assert file_hash(source) == entry["objects"]["public"]
    for name, digest in read(path / "training-seal.json").items():
        assert file_hash(path / name) == digest
    trace = read(path / "trace.json")
    source_rows = read(source)["stream"]
    ledger = read(path / "ledger.json")
    assert trace["segments"][-1]["spent"]["updates"] == len(trace["releases"]) == 100
    initial = read(path / "initial.json")["head"]
    current = trace["segments"][-1]["head"]
    cold_head, cold = payload(path, initial)
    warm_head, warm = payload(path, current)
    assert cold_head["base"] == warm_head["base"] and loads(cold["state.json"])["updates"] == 0
    assert loads(warm["state.json"])["updates"] == 100
    assert len(source_rows) == len(ledger["submissions"]) == 500
    support = []
    for event in trace["releases"]:
        step = event["step"]
        receipt = ledger["submissions"][step]
        assert event["clock"] >= receipt["release_clock"] and receipt["receipt"] is not None
        outcome = loads(receipt["receipt"]["verified_target"])
        row = source_rows[step]
        assert outcome["id"] == receipt["task_id"] == row["task"]["task_id"]
        support.append({"item": row, "receipt": outcome})
    record = {"seed": seed, "initial": initial, "head": current, "prior_updates": 100,
              "training_seal": file_hash(path / "training-seal.json"),
              "initial_objects": cold_head["objects"], "terminal_objects": warm_head["objects"]}
    return record, save(cells_only(load(cold["weights.safetensors"]))), \
        save(cells_only(load(warm["weights.safetensors"]))), support


def localized_material(path, origin):
    registered = read(path / "registration.json")
    proof = read(path / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(path / "registration.json")
    source = next(row for row in registered["entries"] if row["seed"] == origin["seed"])
    assert source["source"]["head"] == origin["head"]
    folder = path / "runs" / str(origin["seed"]) / "local"
    learned = read(folder / "training.json")
    forecasts = read(folder / "predictions.json")
    assert forecasts["training"] == file_hash(folder / "training.json")
    point = learned["stages"]["100"]
    commit, data = payload(folder, point["head"])
    assert commit["objects"] == point["state"] and loads(data["state.json"])["updates"] == 100
    return {"head": point["head"], "proof": file_hash(path / "verification.json"),
            "weights": point["state"]["weights.safetensors"]}, save(cells_only(load(data["weights.safetensors"])))


def families(scopes, scope, domain):
    if scopes//4 <= scope < 3*scopes//4:
        return CROSSED[domain]
    return FAMILY[domain]["stream"]


@cache
def residue_geometry(family, digit):
    rows = []
    for initial, *arguments in product(range(4), repeat=5):
        value = initial
        for operator, argument in zip(family, arguments, strict=True):
            value = OPS[operator](value, argument)
        if value % 4 == digit:
            parts = (initial, *(field for operator, argument in zip(family, arguments, strict=True)
                               for field in (DSL.index(operator), argument)))
            rows.append((key(("dsl", parts)), initial, tuple(arguments)))
    return tuple(rows)


class DistinctArithmetic:
    """Use fresh literal aliases of unallocated residue geometry within a history."""

    def __init__(self):
        self.orders = {}
        self.family_fallbacks = 0

    def __call__(self, rng, seen, occupied, domain, fmt, family, digit, *, alternatives=()):
        if domain != "dsl":
            return replay_shape(rng, seen, occupied, domain, fmt, family, digit)
        for candidate in dict.fromkeys((family, *alternatives)):
            identifier = (candidate, digit)
            if identifier not in self.orders:
                pool = list(residue_geometry(candidate, digit))
                rng.shuffle(pool)
                self.orders[identifier] = pool
            pool = self.orders[identifier]
            while pool:
                numerical, initial, arguments = pool.pop()
                if numerical in occupied:
                    continue
                aliases = list(product(range(initial, 9, 4), *(range(arg or 4, 9, 4) for arg in arguments)))
                rng.shuffle(aliases)
                for start, *operands in aliases:
                    fields = (start, list(zip(candidate, operands, strict=True)))
                    task = {"domain": domain, "protocol": fmt, "body": _render(domain, fmt, fields)}
                    residue, shape, _ = semantics(task)
                    if shape not in seen:
                        assert residue == digit and geometry({"task": task}) == numerical
                        seen.add(shape)
                        occupied.add(numerical)
                        self.family_fallbacks += candidate != family
                        return task, shape
        raise RuntimeError(f"exhausted registered DSL alternatives {family, alternatives} for residue {digit}")


def novel_stream(public, private, seen, excluded, seed, nonce, scopes, *, draw=None):
    occupied = set(excluded)
    rng = Random(f"{VERSION}:{seed}:{nonce}:stream")
    for row, target in zip(public["stream"], private["stream"], strict=True):
        old = row["task"]
        domain = old["domain"]
        options = families(scopes, row["scope"], domain)
        current = tuple(target["family"].split("-")[1:])
        structurally_new = geometry(row) not in occupied
        if current in options and structurally_new:
            occupied.add(geometry(row))
            continue
        parts = current if current in options else rng.choice(options)
        if draw is None:
            task, shape = replay_shape(rng, seen, occupied, domain, old["protocol"], parts, target["digit"])
        else:
            task, shape = draw(rng, seen, occupied, domain, old["protocol"], parts, target["digit"],
                               alternatives=options)
        ident = key([VERSION, seed, row["index"], row["scope"], shape])[:32]
        task.update(task_id=ident, cycle=old["cycle"])
        row["task"] = task
        digit, verified_shape, family = semantics(task)
        assert digit == target["digit"] and shape == verified_shape
        target.update(task_id=ident, shape=shape, family=family)


def register(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    original = read(args.donor / "registration.json")
    proof = read(args.donor / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(args.donor / "registration.json")
    assert len(original["cohorts"]) == 10 and len(proof["histories"]) == 10
    donors = [donor_data(args.donor, entry) for entry in original["cohorts"]]
    integration = args.trace_origin is not None
    local_proof = file_hash(args.trace_origin / "verification.json") if integration else None
    policies = CROSSED_TRANSFER_POLICIES if integration else TRANSFER_POLICIES
    comparisons = LOCAL_PAIRS if integration else PAIRS
    if args.compare_active_retrieval:
        assert integration, "The retrieval comparison requires a verified local donor"
        policies, comparisons = ACQUISITION_POLICIES, ACQUISITION_PAIRS
    prior = [args.donor, *args.prior_study]
    if not args.engineering:
        assert args.pilot is not None
        pilot = read(args.pilot / "verification.json")
        assert pilot["engineering"] and pilot["verified"]
        assert pilot["registration"] == file_hash(args.pilot / "registration.json")
        pilot_method = read(args.pilot / "method.json")
        assert pilot_method["files"] == hashes()
        assert pilot_method["policy"] == list(policies) and pilot_method.get("local_origin_proof") == local_proof
        assert pilot_method["origin_study"] == file_hash(args.donor / "registration.json")
        prior.append(args.pilot)
    seen, previous, inherited = exclusions(prior)
    inherited_panels(prior, seen)
    excluded = {geometry(row["item"]) for material in donors for row in material[-1]}
    if args.trace_origin is not None:
        for entry in read(args.trace_origin / "registration.json")["entries"]:
            path = args.trace_origin / "cohorts" / str(entry["seed"]) / "queries.json"
            assert file_hash(path) == entry["queries"]
            for row in read(path):
                seen.add(semantics(row["task"])[1])
                excluded.add(geometry(row))
    root = args.output
    root.mkdir()
    put(root / "excluded.json", sorted(seen))
    put(root / "origin-geometries.json", sorted(excluded))
    cycles = 20 if args.engineering else 100
    scopes = cycles // 5
    selected = donors[:1] if args.engineering else donors
    spec = {
        "version": VERSION, "commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "engineering": args.engineering, "histories": len(selected), "cycles": cycles, "scopes": scopes,
        "policy": policies, "inherited_policies": [policy for policy in policies if policy.startswith("posterior-inherited-")],
        "comparisons": comparisons,
        "delay": DELAY, "paid_authorization": "atomic", "panel_n": PANEL_SIZE, "pass_count": PASS,
        "censor": 6, "files": hashes(), "exclusion": file_hash(root / "excluded.json"), "previous": previous,
        "inherited": inherited, "origin_exclusion": file_hash(root / "origin-geometries.json"),
        "origin_study": file_hash(args.donor / "registration.json"),
        "origin_proof": file_hash(args.donor / "verification.json"), "opening_scopes": scopes // 4,
        "crossed": CROSSED, "primary": "Opening numerical and native first answers with inherited versus initial weights at the same fixed receipts.",
        "secondary": "Censored actual-symbol threshold cost, return to earlier families, changed combinations, and same-source step archive.",
        "bootstrap_seed": 840092, "bootstrap_draws": 20_000,
    }
    if integration:
        spec.update(
            primary="Closed local-fixed first submissions versus same-receipt retrieval across the complete new history.",
            local_origin_proof=local_proof,
            factorial={"joint/joint": JOINT_DONOR_JOINT_FIXED, "joint/local": JOINT_DONOR_LOCAL_FIXED,
                       "local/joint": LOCAL_DONOR_JOINT_FIXED, "local/local": LOCAL_DONOR_LOCAL_FIXED},
            strongest_control={"policy": "frozen", "views": ["rag-stream/all", "rag-held/transfer"]},
            thresholds={"first_attempt_pp": 5, "first_attempt_ci_lower_pp_exclusive": 0,
                        "old_skill_min_pp": -3, "threshold_feedback_relative_reduction": 0.20},
            pilot_registration=file_hash(args.pilot / "registration.json") if args.pilot is not None else None,
            geometry_allocation="reserve held rows first and enumerate the original DSL family alternatives by residue",
        )
    if args.compare_active_retrieval:
        del spec["factorial"], spec["strongest_control"]
        spec.update(
            primary="Closed local-active first submissions versus the strongest actual retrieval control.",
            secondary="Same-rule active/local vs active/retrieval, matched fixed receipts, and 18/24 attainment.",
            acquisition_comparison={
                "private_active": LOCAL_DONOR_LOCAL_ACTIVE, "private_fixed": LOCAL_DONOR_LOCAL_FIXED,
                "retrieval_active": RAG_ACTIVE, "retrieval_fixed": "frozen",
                "threshold": "first settled checkpoint at 18/24; non-attainment charged six",
            },
        )
    put(root / "method.json", spec)
    entries = []
    used = set()
    for description, initial, trained, support in selected:
        seed = 5_600_000_000 + randbelow(100_000_000)
        while seed in used:
            seed = 5_600_000_000 + randbelow(100_000_000)
        used.add(seed)
        nonce = token_hex(24)
        public, private, audit, truth = data(seed, nonce, seen, cycles)
        active_families = lambda scope, domain: families(scopes, scope, domain)
        geometry_stats = {}
        if integration:
            drawer = DistinctArithmetic()
            panels = unseen_probes(seed, nonce, cycles, {"stream": []}, audit, truth, seen,
                                   excluded_geometry=excluded, families=active_families, draw=drawer)
            reserved = {geometry(row) for row in panels[0]["audit"]}
            for panel in panels[2]["panels"]:
                reserved.update(geometry(row) for row in panel)
            held_fallbacks = drawer.family_fallbacks
            novel_stream(public, private, seen, excluded | reserved, seed, nonce, scopes, draw=drawer)
            geometry_stats = {"reserved_holdouts": len(reserved), "panel_family_fallbacks": held_fallbacks,
                              "stream_family_fallbacks": drawer.family_fallbacks - held_fallbacks}
        else:
            novel_stream(public, private, seen, excluded, seed, nonce, scopes)
            panels = unseen_probes(seed, nonce, cycles, public, audit, truth, seen,
                                   excluded_geometry=excluded, families=active_families)
        cohort = root / "cohorts" / str(seed)
        cohort.mkdir(parents=True)
        objects = {}
        for name, values in zip(SHEETS, (public, private, *panels), strict=True):
            destination = cohort / f"{name}.json"
            put(destination, values)
            if name in ("evaluator", "audit-private", "panel-private"):
                destination.chmod(0o600)
            objects[name] = file_hash(destination)
        (cohort / ORIGIN_INITIAL).write_bytes(initial)
        (cohort / ORIGIN_TRAINED).write_bytes(trained)
        put(cohort / ORIGIN_SUPPORT, support)
        materials = ORIGIN_FILES
        if integration:
            local, state = localized_material(args.trace_origin, description)
            (cohort / ORIGIN_LOCAL).write_bytes(state)
            materials += (ORIGIN_LOCAL,)
            description = description | {"local": local}
        for name in materials:
            (cohort / name).chmod(0o600)
        source_hashes = {name: file_hash(cohort / name) for name in materials}
        entry = {"seed": seed, "objects": objects, "origin": description | {"files": source_hashes}}
        if integration:
            entry["geometry_allocation"] = geometry_stats
        entries.append(entry)
    put(root / "registration.json", {"method": file_hash(root / "method.json"), "cohorts": entries})
    print("PRIVATE TRANSFER REGISTERED", file_hash(root / "registration.json"),
          [(e["origin"]["seed"], e["seed"]) for e in entries], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("output", "pilot", "donor", "trace-origin"):
        cli.add_argument("--" + name, type=Path, required=name in ("output","donor"))
    cli.add_argument("--prior-study", type=Path, action="append", default=[])
    cli.add_argument("--engineering", action="store_true")
    cli.add_argument("--compare-active-retrieval", action="store_true")
    register(cli.parse_args())
