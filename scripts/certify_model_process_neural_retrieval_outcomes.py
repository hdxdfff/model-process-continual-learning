"""Reconstruct sealed neural readouts and evaluate exact whole-history contrasts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import fsum
from pathlib import Path

from mpbench.h1_workload import LABELS
from scripts.audit_model_process_same_history_ordinary_lora import checked
from scripts.model_process_cycle_workload import file_hash, put
from scripts.verify_model_process_cycle_study import read


STATES = ("warm-frozen", "terminal-packed-match", "packed-trace")
MODES = ("ordinary", "retrieved")
GROUPS = ("stream", "terminal", "old_before")


def correct(rows, targets, mode):
    counts = Counter()
    errors = []
    for item, gold in zip(rows, targets, strict=True):
        assert item["task_id"] == gold["task_id"]
        view = item[mode]
        assert all(len(view[field]) == 4 and abs(fsum(view[field]) - 1) < 2e-6 for field in ("digit", "code"))
        digit = max(range(4), key=view["digit"].__getitem__) == gold["digit"]
        code = LABELS[max(range(4), key=view["code"].__getitem__)] == gold["label"]
        counts.update({"n": 1, "code": code, "digit": digit})
        errors.append((max(view["digit"]) - digit) ** 2)
    return dict(counts) | {"brier_error": fsum(errors)}


def labeled_entries(cohort, entry):
    def group(name, field):
        return checked(cohort / f"{name}.json", entry["objects"][name])[field]

    stream = group("evaluator", "stream")
    held = group("audit-public", "audit")
    labels = group("audit-private", "audit")
    assert all(a["task"]["task_id"] == b["task_id"] and a["scope"] == b["scope"]
               for a, b in zip(held, labels, strict=True))
    return {"stream": stream, "terminal": labels, "old_before": [label for label in labels if label["scope"] < 10]}


def capture(directory, register, state, seed):
    bundle = read(directory / "predictions.json")
    assert bundle["state"] == state and bundle["registration"] == register
    grouped = defaultdict(list)
    budget = Counter()
    for serial, digest in enumerate(bundle["windows"], 1):
        window = checked(directory / f"window-{serial:03d}.json", digest)
        worker = window["worker"]
        assert worker["reaped"] and worker["kernel_denied"] == 8 and worker["allocated_cuda"] > 0
        assert file_hash(directory / worker["log"]) == worker["log_sha256"]
        assert (window["seed"],window["registration"],window["state"]) == (seed,register,state)
        assert window["first_row"] == budget["paired_forwards"]
        assert 0 < worker["time_ns"] <= window["elapsed_ns"]
        budget.update({"worker_loads": 1, "worker_load_ns": worker["time_ns"],
                       "window_elapsed_ns": window["elapsed_ns"], "paired_forwards": len(window["rows"])})
        for group, index, row in window["rows"]:
            assert group in GROUPS and index == len(grouped[group])
            plain, retrieved = [row[mode] for mode in MODES]
            width = plain["padded"]
            assert width == retrieved["padded"] and len(plain["tokens"]) == len(retrieved["tokens"]) == 2
            assert all(0 < n <= width for n in plain["tokens"] + retrieved["tokens"])
            budget.update({"padded_positions_per_condition": 2*width, "ordinary_nonpadding": sum(plain["tokens"]),
                           "retrieved_nonpadding": sum(retrieved["tokens"])})
            grouped[group].append(row)
    assert dict(grouped) == bundle["groups"]
    assert budget["paired_forwards"] == bundle["resources"]["forward_calls"]
    for key in ("worker_loads","worker_load_ns","window_elapsed_ns"):
        assert budget[key] == bundle["resources"][key]
    return grouped, dict(budget)


def rate_table(groups, targets, official):
    scores, fractions = {}, {}
    for mode in MODES:
        scored = {name:correct(groups[name],targets[name],mode) for name in GROUPS}
        for name, selection in (("transfer", lambda row:row["lane"]=="transfer"),
                                ("old_after",lambda row:row["scope"]<10)):
            rows, labels = zip(*((x,y) for x,y in zip(groups["terminal"],targets["terminal"],strict=True)
                                 if selection(y)),strict=True)
            scored[name] = correct(rows,labels,mode)
        for name in (*GROUPS,"transfer"):
            expected = official[name][mode]
            assert all(scored[name][field] == expected[field] for field in ("digit","code","n"))
            assert abs(scored[name]["brier_error"] - expected["brier_error"]) < 1e-8
        shares = {}
        for field in ("code","digit"):
            for name in ("stream","transfer"):
                shares[f"{name}/{field}"] = Fraction(scored[name][field],scored[name]["n"])
            after, before = scored["old_after"], scored["old_before"]
            assert after["n"] == before["n"]
            shares[f"old_change/{field}"] = Fraction(after[field]-before[field], after["n"])
        scores[mode], fractions[mode] = scored, shares
    return scores, fractions


def specifications():
    specs = {f"{state}/context": ((1,state,"retrieved"),(-1,state,"ordinary")) for state in STATES}
    for state in STATES[1:]:
        for mode in MODES:
            specs[f"{state}/minus-warm/{mode}"] = ((1,state,mode),(-1,STATES[0],mode))
        specs[f"{state}/context-by-update"] = specs[f"{state}/context"] + ((-1,STATES[0],"retrieved"),(1,STATES[0],"ordinary"))
    return specs


def exact_effects(fractions, supplied):
    out, roundoff = {}, []
    assert len(fractions) == 3
    for name, spec in specifications().items():
        results = {}
        for field in fractions[0][STATES[0]][MODES[0]]:
            values = [sum(sign*row[state][mode][field] for sign,state,mode in spec) for row in fractions]
            total = sum(values)
            bounds = sorted(sum(values[i] for i in draw)/3 for draw in product(range(3),repeat=3))
            p = Fraction(sum(abs(sum(s*v for s,v in zip(signs,values,strict=True))) >= abs(total)
                             for signs in product((-1,1),repeat=3)),8)
            frozen = supplied["effects"][name][field]
            assert abs(frozen["difference"] - float(total/3)) < 1e-12
            assert all(abs(x-float(y)) < 1e-12 for x,y in zip(frozen["interval"],(bounds[0],bounds[-1]),strict=True))
            if float(p) != frozen["sign_flip_p_two_sided"]:
                roundoff.append({"contrast":name,"metric":field,"frozen":frozen["sign_flip_p_two_sided"],"exact":float(p)})
            results[field] = {"estimate":float(total/3),"interval":[float(bounds[0]),float(bounds[-1])],
                              "exact_p":float(p),"per_history_fractions":[str(x) for x in values]}
        out[name] = results
    return out, roundoff


def verify(study, dataset):
    assert int((study / "controller-exit.txt").read_text()) == 0
    registration = read(study / "registration.json")
    register = file_hash(study / "registration.json")
    method = checked(study / "method.json", registration["method"])
    assert method["dataset"] == file_hash(dataset / "registration.json")
    official = read(study / "verification.json")
    paired = read(study / "paired-effects.json")
    assert official["verified"] and official["registration"] == paired["registration"] == register
    expected = [[str(row["seed"]),state,"0"] for row in registration["cohorts"] for state in STATES]
    assert [line.split() for line in (study/"capture-exits.log").read_text().splitlines()] == expected
    counts = Counter()
    histories, fractions = [], []
    for entry, verified in zip(registration["cohorts"],official["histories"],strict=True):
        assert verified["seed"] == entry["seed"]
        targets = labeled_entries(dataset / "cohorts" / str(entry["seed"]),entry)
        row, fraction = {}, {}
        for state in STATES:
            directory = study / "runs" / str(entry["seed"]) / state
            data, budget = capture(directory,register,state,entry["seed"])
            scores, values = rate_table(data,targets,verified["states"][state])
            row[state] = {"answers":scores,"budget":budget}
            fraction[state] = values
            counts.update(budget)
        histories.append({"seed":entry["seed"],"states":row})
        fractions.append(fraction)
    effects, roundoff = exact_effects(fractions,paired)
    return {"registration":register,"source_verification":file_hash(study/"verification.json"),
            "source_paired_effects":file_hash(study/"paired-effects.json"),"histories":histories,
            "resources":dict(counts),"effects":effects,"exact_sign_flip_differences":roundoff}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("study","dataset","output"):
        p.add_argument("--" + name,required=True,type=Path)
    args=p.parse_args()
    put(args.output,verify(args.study,args.dataset))
    print("Independently checked readouts and exact contrasts",file_hash(args.output))
