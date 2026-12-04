"""Freeze three geometrically fresh histories with the existing paid protocol."""

from argparse import ArgumentParser
from collections import Counter
from itertools import permutations, product
from pathlib import Path
from random import Random
from secrets import token_hex

from scripts.model_process_cycle_workload import DELAY, file_hash, put
from scripts.model_process_protocol_factor import data, key
from scripts.register_model_process_private_transfer import DistinctArithmetic, families, residue_geometry
from scripts.run_model_process_delayed_qualification import FAMILY
from scripts.run_model_process_paid_binding import PANEL_SIZE, PASS, SHEETS, SCOPE_LENGTH, geometry, unseen_probes
from scripts.verify_model_process_cycle_study import read, semantics


VERSION = "model-process-fresh-rule-workload-v1"
CYCLES = 100
SCOPES = 20
PROBES = {"public": "stream", "audit-public": "audit", "panel-public": "panels"}
TRUTH = {"evaluator", "audit-private", "panel-private"}


def checked(path, expected):
    assert file_hash(path) == expected, path
    return read(path)


def occupied_geometry(prior):
    literal, numeric, seeds, bindings = set(), set(), set(), {}
    for source in prior:
        registration = read(source / "registration.json")
        method = checked(source / "method.json", registration["method"])
        bindings[source.name] = file_hash(source / "registration.json")
        for name, field, outputs in (("excluded.json", "exclusion", literal),
                                     ("origin-geometries.json", "origin_exclusion", numeric)):
            if field in method and (source / name).is_file():
                outputs.update(checked(source / name, method[field]))
        for entry in registration["cohorts"]:
            seeds.add(entry["seed"])
            for name, section in PROBES.items():
                if name not in entry["objects"]:
                    continue
                path = source / "cohorts" / str(entry["seed"]) / (name + ".json")
                rows = checked(path, entry["objects"][name])[section]
                if section == "panels":
                    rows = (row for panel in rows for row in panel)
                for row in rows:
                    literal.add(semantics(row["task"])[1])
                    numeric.add(geometry(row))
    return literal, numeric, seeds, bindings


def fresh_order(blocked):
    layouts = tuple(dict.fromkeys((*FAMILY["dsl"]["stream"], *families(SCOPES, 10, "dsl"),
                                  *FAMILY["dsl"]["transfer"])))
    potential = {}
    for family in layouts:
        residues = tuple(len(residue_geometry(family, digit)) for digit in range(4))
        alternatives = {}
        for candidate in sorted(set(permutations(family))):
            if candidate[-1] != family[-1]:
                continue
            pool = [residue_geometry(candidate, digit) for digit in range(4)]
            if tuple(map(len, pool)) != residues:
                continue
            alternatives[candidate] = tuple(sum(row[0] not in blocked for row in group) for group in pool)
        potential[family] = alternatives
    eligible = []
    for candidates in product(*(potential[family] for family in layouts)):
        if len(set(candidates)) == len(layouts):
            space = [min(potential[family][value]) for family, value in zip(layouts, candidates, strict=True)]
            eligible.append((min(space), sum(space), sum(a != b for a, b in zip(layouts, candidates)), candidates))
    assert eligible
    best = max(eligible)[-1]
    return dict(zip(layouts, best, strict=True))


def stream_options(mapping):
    reserved = {mapping[family] for family in FAMILY["dsl"]["transfer"]}
    return {
        family: tuple(dict.fromkeys((preferred, *(candidate for candidate in sorted(set(permutations(family)))
                                                 if candidate not in reserved))))
        for family, preferred in mapping.items() if preferred not in reserved
    }


def selected_rows(seed, nonce, entry, seen, blocked, mapping, options):
    visible, truth, template, labels = entry
    drawer = DistinctArithmetic()

    def draw(rng, visited, unavailable, domain, form, family, digit, *, alternatives=()):
        if domain == "dsl":
            family = mapping[family]
            alternatives = tuple(dict.fromkeys(candidate for name in alternatives
                                                 for candidate in options[name]))
        return drawer(rng, visited, unavailable, domain, form, family, digit, alternatives=alternatives)

    held, gold, panels, panel_truth = unseen_probes(
        seed, nonce, CYCLES, {"stream": []}, template, labels, seen, excluded_geometry=blocked,
        families=lambda scope, domain: families(SCOPES, scope, domain), draw=draw)
    for row, private in zip(held["audit"], gold["audit"], strict=True):
        digit, shape, family = semantics(row["task"])
        assert (digit, shape) == (private["digit"], private["shape"])
        private["family"] = family
    blocked.update(geometry(row) for row in held["audit"])
    blocked.update(geometry(row) for rows in panels["panels"] for row in rows)
    return visible, truth, held, gold, panels, panel_truth, drawer.family_fallbacks


def rewrite_stream(seed, nonce, public, truth, seen, blocked, mapping, options):
    rng = Random(f"{VERSION}:{seed}:{nonce}:stream")
    drawer = DistinctArithmetic()
    for row, target in zip(public["stream"], truth["stream"], strict=True):
        item = row["task"]
        domain, form = item["domain"], item["protocol"]
        allowed = families(SCOPES, row["scope"], domain)
        previous = tuple(target["family"].split("-")[1:])
        family = previous if previous in allowed else rng.choice(allowed)
        if domain == "dsl":
            family = mapping[family]
            allowed = tuple(dict.fromkeys(candidate for name in allowed
                                          for candidate in options[name]))
        task, shape = drawer(rng, seen, blocked, domain, form, family, target["digit"], alternatives=allowed)
        ident = key([VERSION, seed, row["index"], row["scope"], shape])[:32]
        row["task"] = task | {"task_id": ident, "cycle": item["cycle"]}
        value, literal, realized = semantics(row["task"])
        assert literal == shape and value == target["digit"]
        target.update(task_id=ident, shape=shape, family=realized)
    return drawer.family_fallbacks


def create(output, method_path, prior, entropy):
    seen, blocked, used_seeds, ancestry = occupied_geometry(prior)
    order = fresh_order(blocked)
    options = stream_options(order)
    historical_seen, historical_geometry = sorted(seen), sorted(blocked)
    rng = Random(entropy)
    templates = []
    while len(templates) < 3:
        seed = rng.randrange(6_000_000_000, 8_000_000_000)
        if seed in used_seeds:
            continue
        used_seeds.add(seed)
        nonce = str(rng.getrandbits(128))
        templates.append((seed, nonce, data(seed, nonce, seen, CYCLES)))

    output.mkdir()
    put(output / "excluded.json", historical_seen)
    put(output / "origin-geometries.json", historical_geometry)
    generation = output / "generation-private.json"
    put(generation, {"entropy": entropy})
    generation.chmod(0o600)
    spec = {
        "version": VERSION, "study": file_hash(method_path), "selection": "fixed before opening predictions",
        "cycles": CYCLES, "scopes": SCOPES, "scope_length": SCOPE_LENGTH, "delay": DELAY,
        "panel_n": PANEL_SIZE, "pass_count": PASS, "censor": 6, "histories": 3, "prior": ancestry,
        "family_mapping": [[list(a), list(b)] for a, b in order.items()],
        "shared_operation_permutations": [[list(family), [list(candidate) for candidate in choices]]
                                          for family, choices in options.items()],
        "exclusion": file_hash(output / "excluded.json"),
        "origin_exclusion": file_hash(output / "origin-geometries.json"),
        "generation_commitment": file_hash(generation),
    }
    put(output / "method.json", spec)
    retained = [
        (seed, nonce, selected_rows(seed, nonce, draft, seen, blocked, order, options))
        for seed, nonce, draft in templates
    ]
    entries = []
    for seed, nonce, (public, truth, held, gold, panels, marks, panel_fallbacks) in retained:
        stream_fallbacks = rewrite_stream(seed, nonce, public, truth, seen, blocked, order, options)
        directory = output / "cohorts" / str(seed)
        directory.mkdir(parents=True)
        objects = {}
        for name, payload in zip(SHEETS, (public, truth, held, gold, panels, marks), strict=True):
            path = directory / (name + ".json")
            put(path, payload)
            if name in TRUTH:
                path.chmod(0o600)
            objects[name] = file_hash(path)
        entries.append({"seed": seed, "objects": objects, "geometry_allocation":
                        {"panel_family_fallbacks": panel_fallbacks, "stream_family_fallbacks": stream_fallbacks}})
    put(output / "registration.json", {"method": file_hash(output / "method.json"), "cohorts": entries})
    print("FROZEN", file_hash(output / "registration.json"), [row["seed"] for row in entries], flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("design", type=Path)
    cli.add_argument("--prior", type=Path, action="append", required=True)
    cli.add_argument("--entropy", type=Path)
    args = cli.parse_args()
    entropy = read(args.entropy)["entropy"] if args.entropy else token_hex(32)
    create(args.output, args.design, args.prior, entropy)


if __name__ == "__main__":
    main()
