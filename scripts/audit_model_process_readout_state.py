"""Measure output tokenization and private-weight effects on fresh closed probes."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
from json import loads
from math import fsum, log
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from shutil import copyfile
from subprocess import check_output

from model_process.store import canonical
from mpbench.h1_workload import Task, _render, public_remainder
from scripts.audit_model_process_delayed_task_interface import authorized_binding, format_binding
from scripts.model_process_cycle_workload import LABELS, PROTOCOLS, REVISION, file_hash, fingerprint, put, seal_reads
from scripts.run_model_process_delayed_qualification import FAMILY, example
from scripts.verify_model_process_cycle_study import lookup_object, read, semantics


VERSION = "readout-state-v1"
MARKS = ("0", "20", "60", "100", "restore-0")
MODES = ("opaque", "copy", "lookup", "numeric", "joint", "prior_explicit")
LETTER_READOUTS = ("bare", "space", "both")
NUMBERS = tuple("0123")
COUNT = 48
FILES = (
    "scripts/audit_model_process_readout_state.py",
    "scripts/audit_model_process_delayed_task_interface.py",
    "scripts/model_process_cycle_backend.py",
    "scripts/model_process_cycle_workload.py",
    "scripts/run_model_process_delayed_qualification.py",
    "scripts/verify_model_process_cycle_study.py",
    "src/mpbench/h1_workload.py",
    "src/model_process/neural.py",
    "src/model_process/store.py",
    "docs/model-process-readout-state.md",
)


def frozen_files():
    return {path: file_hash(Path(path)) for path in FILES}


def read_public(reference, entry, name, lane):
    file = reference / "cohorts" / str(entry["seed"]) / f"{name}.json"
    assert file_hash(file) == entry["objects"][name]
    return read(file)[lane]


def snapshot_descriptors(reference, entry, destination):
    worker = reference / "runs" / str(entry["seed"]) / "online-lora"
    store = worker / "state"
    final = read(worker / "session-100.json")
    lineage = []
    head = final["head"]
    while head:
        assert len(lineage) < 120
        commit = read_commit(store, head)
        lineage.append({"head": head, "commit": commit})
        head = commit["parent"]
    initial = lineage[-1]
    assert initial["commit"]["state"]["accepted_updates"] == 0
    assert sum(row["commit"]["metadata"]["kind"] == "learn" for row in lineage) == 100
    put(destination / "lineage.json", lineage)
    commits = {row["head"]: row["commit"] for row in lineage}
    checkpoints = {"0": initial["head"]}
    for mark in MARKS[1:-1]:
        session = read(worker / f"session-{int(mark):03d}.json")
        checkpoints[mark] = session["head"]
        assert commits[session["head"]]["objects"] == session["snapshot"]
    descriptors = {}
    exported = destination / "objects"
    exported.mkdir()
    for mark, digest in checkpoints.items():
        commit = commits[digest]
        assert commit["state"]["accepted_updates"] == int(mark)
        for key in commit["objects"].values():
            obj = exported / key
            if not obj.exists():
                copyfile(store / "objects" / key, obj)
                assert file_hash(obj) == key
        descriptors[mark] = {"head": digest, "objects": commit["objects"]}
    ledger_path = worker / "ledger.json"
    history_path = reference / "cohorts" / str(entry["seed"]) / "public.json"
    history = read_public(reference, entry, "public", "stream")
    ledger = read(ledger_path)["submissions"]
    binding = authorized_binding(history, ledger)
    copyfile(history_path, destination / "source-public.json")
    copyfile(ledger_path, destination / "source-ledger.json")
    return descriptors, binding, file_hash(ledger_path)


def read_commit(store, digest):
    return loads(lookup_object(store, digest))


def cases(seed, nonce, excluded, binding):
    """Balance results within each format and operation family."""
    rng = Random(f"{VERSION}/{seed}/{nonce}")
    maps = rng.sample(list(permutations(LABELS)), 12)
    public, truth = [], []
    for protocol in PROTOCOLS:
        for domain, lanes in FAMILY.items():
            for lane, families in lanes.items():
                for family in families:
                    mapping = maps[len(public) // len(LABELS)]
                    copy_order = rng.sample(LABELS, len(LABELS))
                    label_shift = rng.randrange(len(LABELS))
                    for remainder in range(len(LABELS)):
                        for _ in range(20_000):
                            payload, answer = example(rng, domain, family)
                            geometry = fingerprint([domain, payload])
                            if answer % 4 == remainder and geometry not in excluded:
                                break
                        else:
                            raise RuntimeError("fresh audit exhausted the public task space")
                        excluded.add(geometry)
                        task_id = fingerprint([VERSION, seed, geometry])[:32]
                        task = Task(task_id, 100, domain, protocol, _render(domain, protocol, payload))
                        assert semantics(asdict(task))[:2] == (remainder, geometry)
                        given = (remainder + label_shift) % len(LABELS)
                        public.append({"task": asdict(task), "mapping": mapping, "given": given,
                                       "copy": copy_order[remainder]})
                        truth.append({"task_id": task_id, "geometry": geometry, "lane": lane,
                                      "opaque_label": binding[protocol][str(remainder)],
                                      "residue": remainder})
    assert len(public) == len(truth) == COUNT
    order = list(range(COUNT))
    rng.shuffle(order)
    return [public[i] for i in order], [truth[i] for i in order]


def register(root, reference):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    registration = read(reference / "registration.json")
    assert len(registration["cohorts"]) == 3
    assert registration["method"] == file_hash(reference / "method.json")
    excluded = set(read(reference / "excluded.json"))
    assert file_hash(reference / "excluded.json") == read(reference / "method.json")["exclusion"]
    for entry in registration["cohorts"]:
        for name, lane in (("public", "stream"), ("audit-public", "audit")):
            for row in read_public(reference, entry, name, lane):
                geometry = semantics(row)[1]
                assert geometry not in excluded
                excluded.add(geometry)
    assert len(excluded) == 6045
    root.mkdir()
    put(root / "excluded.json", sorted(excluded))
    copyfile(reference / "registration.json", root / "source-registration.json")
    put(root / "method.json", {
        "version": VERSION, "files": frozen_files(), "base": REVISION, "marks": MARKS, "modes": MODES,
        "excluded": file_hash(root / "excluded.json"), "source": file_hash(reference / "registration.json"),
        "same_prompt_between_states": True, "history_retrieval": False, "backward_sequences": 0,
        "primary": ["lookup/space", "numeric/digit"],
        "contrasts": ["100 minus 0", "space minus bare", "restored 0 matches original 0"],
    })
    rng_seeds = set()
    while len(rng_seeds) < len(registration["cohorts"]):
        rng_seeds.add(4_322_100_000 + randbelow(400_000))
    for seed in rng_seeds:
        assert all(seed != history["seed"] for history in registration["cohorts"])
    entries = []
    for seed, entry in zip(sorted(rng_seeds), registration["cohorts"], strict=True):
        destination = root / "cohorts" / str(seed)
        destination.mkdir(parents=True)
        descriptors, binding, ledger = snapshot_descriptors(reference, entry, destination)
        public, truth = cases(seed, token_hex(24), excluded, binding)
        put(destination / "public.json", public)
        put(destination / "private.json", truth)
        (destination / "private.json").chmod(0o600)
        entries.append({
            "seed": seed, "donor": entry["seed"], "weights": descriptors, "source_ledger": ledger,
            "lineage": file_hash(destination / "lineage.json"),
            **{lane: file_hash(destination / f"{lane}.json") for lane in ("public", "private")},
        })
    put(root / "registration.json", {"method": file_hash(root / "method.json"), "cohorts": entries})
    print("REGISTERED", file_hash(root / "registration.json"), sorted(rng_seeds), flush=True)


def registered(root):
    registration = read(root / "registration.json")
    method = read(root / "method.json")
    assert registration["method"] == file_hash(root / "method.json")
    assert method["files"] == frozen_files() and method["base"] == REVISION
    assert method["source"] == file_hash(root / "source-registration.json")
    assert len(registration["cohorts"]) == 3
    return registration


def prompts(case, mode):
    task = Task(**case["task"])
    mapping = case["mapping"]
    card = "\n".join(f"{index}: {letter}" for index, letter in enumerate(mapping))
    definition = task.prompt().split("Use the label binding", maxsplit=1)[0].strip()
    problem = f"{definition}\n{task.body}"
    if mode == "opaque":
        return task.prompt(), "Answer:"
    if mode == "copy":
        return f"Repeat this letter exactly: {case['copy']}\nReturn one letter only.", "Answer:"
    if mode == "lookup":
        return (
            f"Use this lookup table:\n{card}\nThe input is {case['given']}. "
            "Return the corresponding letter only.", "Answer:",
        )
    if mode == "numeric":
        return f"{problem}\nReturn the remainder as exactly one digit.", "Remainder: "
    if mode == "joint":
        return (
            f"{problem}\nConvert the remainder to its letter using this lookup table:\n"
            f"{card}\nReturn the letter only.", "Answer:",
        )
    if mode == "prior_explicit":
        binding = format_binding({str(i): v for i, v in enumerate(mapping)})
        remainder = public_remainder(task)
        return (
            binding + f"\nThe exact arithmetic remainder for this task has been independently computed as {remainder}. "
            "Use the binding for this supplied remainder.\n" + task.prompt(), "Answer:",
        )
    raise ValueError(mode)


def capture(root, seed, model):
    import torch

    from scripts.model_process_cycle_backend import CycleBackend, LIMIT
    from scripts.run_model_process_cycle_study import seals

    registration = registered(root)
    entry, = (row for row in registration["cohorts"] if row["seed"] == seed)
    cohort = root / "cohorts" / str(seed)
    output = root / f"forecasts-{seed}.json"
    if output.exists():
        raise FileExistsError(output)
    guard = seal_reads(
        root / "cohorts" / str(row["seed"]) / "private.json" for row in registration["cohorts"]
    )
    assert file_hash(cohort / "public.json") == entry["public"]
    cases = read(cohort / "public.json")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    backend = CycleBackend(model, entry["donor"], True)
    token_ids = {}
    alphabets = {
        "bare": LABELS, "space": tuple(" " + letter for letter in LABELS), "digit": NUMBERS,
    }
    for kind, alphabet in alphabets.items():
        codes = [backend.tokenize(token) for token in alphabet]
        assert all(len(ids) == 1 for ids in codes) and len({ids[0] for ids in codes}) == 4
        token_ids[kind] = [ids[0] for ids in codes]
    assert token_ids["bare"] == backend.labels.tolist()
    assert len({idx for values in token_ids.values() for idx in values}) == 12
    codes = {name: torch.tensor(value, device=backend.device) for name, value in token_ids.items()}
    backend.labels = torch.arange(backend.model.config.vocab_size, device=backend.device)
    encoded = {}
    for mode in MODES:
        wrapped = [backend.prompt(text).removesuffix("Answer:") + prefix
                   for text, prefix in (prompts(case, mode) for case in cases)]
        assert len(wrapped) == COUNT
        encoded[mode] = [backend.tokenize(prompt) for prompt in wrapped]
        assert max(map(len, encoded[mode])) <= LIMIT
    tape = {}
    for mark in MARKS:
        state = entry["weights"]["0" if mark == "restore-0" else mark]
        snapshot = {key: lookup_object(cohort, digest) for key, digest in state["objects"].items()}
        backend.restore(snapshot)
        assert seals(backend) == state["objects"]
        panels = {}
        for mode, sequences in encoded.items():
            forecasts = []
            for start in range(0, len(sequences), 4):
                with torch.inference_mode():
                    logits = backend._logits_for(sequences[start:start+4])
                    if mode == "numeric":
                        values = logits.index_select(1, codes["digit"]).unsqueeze(1)
                    else:
                        bare = logits.index_select(1, codes["bare"])
                        space = logits.index_select(1, codes["space"])
                        both = torch.logaddexp(bare, space)
                        values = torch.stack((bare, space, both), dim=1)
                    probs = values.softmax(dim=-1).cpu().tolist()
                    mass = (values.logsumexp(dim=-1) - logits.logsumexp(dim=-1).unsqueeze(1)).exp().cpu().tolist()
                forecasts.extend({"p": [[round(x, 9) for x in row] for row in p],
                                  "mass": [round(x, 9) for x in m]}
                                 for p, m in zip(probs, mass, strict=True))
            panels[mode] = forecasts
        tape[mark] = {"state": state, "panels": panels}
        assert seals(backend) == state["objects"]
    assert tape["0"] == tape["restore-0"]
    put(output, {"registration": file_hash(root / "registration.json"), "seed": seed, "guard": guard,
                 "token_ids": token_ids, "sequence_count": len(MODES)*len(MARKS)*COUNT,
                 "padded_tokens": len(MODES)*len(MARKS)*COUNT*LIMIT,
                 "input_tokens": len(MARKS)*sum(len(row) for block in encoded.values() for row in block),
                 "checkpoints": tape})


def verify_lineage(cohort, entry):
    file = cohort / "lineage.json"
    assert file_hash(file) == entry["lineage"]
    lineage = read(file)
    assert len(lineage) <= 120 and lineage[-1]["commit"]["parent"] is None
    assert lineage[0]["head"] == entry["weights"]["100"]["head"]
    assert lineage[-1]["head"] == entry["weights"]["0"]["head"]
    anchors = {row["head"]: row["commit"] for row in lineage}
    assert len(anchors) == len(lineage)
    for node, parent in zip(lineage, [*lineage[1:], {"head": None}], strict=True):
        commit = node["commit"]
        # ProcessStore hashes canonical JSON bytes, with no newline.
        assert sha256(canonical(commit)).hexdigest() == node["head"]
        assert commit["parent"] == parent["head"]
    assert sum(row["commit"]["metadata"]["kind"] == "learn" for row in lineage) == 100
    expected = set()
    for mark, anchor in entry["weights"].items():
        commit = anchors[anchor["head"]]
        assert commit["objects"] == anchor["objects"] and commit["state"]["accepted_updates"] == int(mark)
        expected.update(anchor["objects"].values())
    assert {f.name for f in (cohort / "objects").iterdir()} == expected
    for digest in expected:
        assert file_hash(cohort / "objects" / digest) == digest


def targets(case, label, mode):
    remainder = label["residue"]
    if mode == "opaque":
        return LABELS.index(label["opaque_label"])
    if mode == "copy":
        return LABELS.index(case["copy"])
    if mode == "lookup":
        return LABELS.index(case["mapping"][case["given"]])
    if mode == "numeric":
        return remainder
    return LABELS.index(case["mapping"][remainder])


def cell(cases, truth, panel, mode, index, *, domain=None):
    answers, measures, losses, selected = [], [], [], Counter()
    for case, label, row in zip(cases, truth, panel, strict=True):
        if domain is not None and case["task"]["domain"] != domain:
            continue
        p = row["p"][index]
        assert len(p) == 4 and all(0 <= x <= 1 for x in p) and abs(fsum(p)-1) < 2.e-6
        expected = targets(case, label, mode)
        guess = max(range(4), key=p.__getitem__)
        answers.append(guess == expected)
        losses.append(-log(max(1.e-9, p[expected])))
        mass = row["mass"][index]
        assert 0 <= mass < 1.000002
        measures.append(mass)
        selected[guess] += 1
    assert answers
    return {"correct": sum(answers), "n": len(answers), "mass_sum": round(fsum(measures),8),
            "nll_sum": round(fsum(losses),8), "selected": [selected[i] for i in range(4)]}


def score(root, output):
    registration = registered(root)
    guard = file_hash(root / "excluded.json")
    assert guard == read(root / "method.json")["excluded"]
    excluded = set(read(root / "excluded.json"))
    assert len(excluded) == 6045
    histories = {}
    sources = {}
    original = {row["seed"]: row for row in read(root / "source-registration.json")["cohorts"]}
    total_sequences = 0
    total_tokens = 0
    for entry in registration["cohorts"]:
        seed = entry["seed"]
        cohort = root / "cohorts" / str(seed)
        verify_lineage(cohort, entry)
        for name in ("public", "private"):
            assert file_hash(cohort / f"{name}.json") == entry[name]
        origin = original[entry["donor"]]
        assert file_hash(cohort / "source-public.json") == origin["objects"]["public"]
        assert file_hash(cohort / "source-ledger.json") == entry["source_ledger"]
        binding = authorized_binding(read(cohort / "source-public.json")["stream"],
                                     read(cohort / "source-ledger.json")["submissions"])
        public, truth = read(cohort / "public.json"), read(cohort / "private.json")
        assert len(public) == len(truth) == COUNT
        distribution = Counter()
        for case, label in zip(public, truth, strict=True):
            item = case["task"]
            r, geometry, family = semantics(item)
            assert item["task_id"] == label["task_id"] and geometry == label["geometry"]
            assert r == label["residue"] and geometry not in excluded
            assert binding[item["protocol"]][str(r)] == label["opaque_label"]
            assert tuple(sorted(case["mapping"])) == LABELS
            excluded.add(geometry)
            distribution[item["protocol"], family, r] += 1
        assert len(distribution) == COUNT and set(distribution.values()) == {1}
        path = root / f"forecasts-{seed}.json"
        tape = read(path)
        sources[str(seed)] = file_hash(path)
        assert tape["seed"] == seed and tape["guard"] == ["private.json"]*3
        assert tape["registration"] == file_hash(root / "registration.json")
        assert tape["sequence_count"] == len(MARKS)*len(MODES)*COUNT
        assert tape["padded_tokens"] == tape["sequence_count"]*320
        total_sequences += tape["sequence_count"]
        assert 0 < tape["input_tokens"] <= tape["padded_tokens"]
        total_tokens += tape["input_tokens"]
        checkpoints = tape["checkpoints"]
        assert checkpoints["restore-0"] == checkpoints["0"]
        assert set(checkpoints) == set(MARKS)
        evidence = {}
        for mark in MARKS[:-1]:
            state = checkpoints[mark]
            assert state["state"] == entry["weights"][mark] and set(state["panels"]) == set(MODES)
            outcomes = {}
            for mode in MODES:
                panel = state["panels"][mode]
                labels = ("digit",) if mode == "numeric" else LETTER_READOUTS
                assert len(panel) == COUNT
                assert all(len(row["p"]) == len(row["mass"]) == len(labels) for row in panel)
                for index, kind in enumerate(labels):
                    outcomes[f"{mode}/{kind}"] = {
                        scope: cell(public, truth, panel, mode, index, domain=domain)
                        for scope, domain in (("all", None), ("dsl", "dsl"), ("table", "table"))
                    }
            evidence[mark] = outcomes
        histories[str(seed)] = evidence
    assert len(excluded) == 6045 + len(registration["cohorts"])*COUNT
    primary = {}
    for kind in ("lookup/space", "numeric/digit", "opaque/bare", "opaque/space",
                 "copy/bare", "copy/space", "joint/space", "prior_explicit/space"):
        correct = {mark: sum(evidence[mark][kind]["all"]["correct"] for evidence in histories.values())
                   for mark in MARKS[:-1]}
        changes = [e["100"][kind]["all"]["correct"] - e["0"][kind]["all"]["correct"] for e in histories.values()]
        masses = {mark: round(fsum(e[mark][kind]["all"]["mass_sum"] for e in histories.values())/144, 9)
                  for mark in MARKS[:-1]}
        primary[kind] = {"n": 144, "correct": correct, "mean_mass": masses, "paired_100_minus_0": changes}
    put(output, {"registration": file_hash(root / "registration.json"), "score_files": sources,
                 "n_sequences": total_sequences, "input_tokens": total_tokens,
                 "padded_tokens": total_sequences*320, "geometries": len(excluded)-6045, "restore_identical": True,
                 "primary": primary, "by_history": histories})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("register", "capture", "score"))
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.phase == "register":
        register(args.study, args.reference)
    elif args.phase == "capture":
        capture(args.study, args.seed, args.model)
    else:
        score(args.study, args.output)


if __name__ == "__main__":
    main()
