"""Measure paired learned-to-initial transfer to fresh operations and renderers."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from shutil import copyfile
from statistics import mean
from subprocess import check_output
from time import monotonic

from mpbench.h1_workload import LABELS, Task
from scripts.model_process_cycle_workload import PROTOCOLS, file_hash, fingerprint, put, seal_reads
from scripts.verify_model_process_cycle_study import read, semantics


VERSION = "semantic-transfer-bridge-v1"
SMALL = "c1899de289a04d12100db370d81485cdf75e47ca"
TARGET = "15852e8c16360a2fea060d615a32b45270f8a8fc"
DONOR_RESULT = "f7ff19a4b6f86ca6b098be13762dc9c37070e60c9c96d6d2d4ea494d79e55132"
DIGITS = tuple("0123")
MODES = ("far_raw", "far_verbal", "near")
ARMS = ("small", "initial", "learned")
FILES = (
    "scripts/audit_model_process_semantic_transfer.py",
    "scripts/audit_model_process_readout_state.py",
    "scripts/model_process_cycle_workload.py",
    "scripts/verify_model_process_cycle_study.py",
    "scripts/run_targeted_table_development.py",
    "scripts/run_targeted_table_confirmatory_audit.py",
    "scripts/probe_factorial_bottleneck.py",
    "src/mpbench/h1_workload.py",
    "src/mpbench/h1_qwen.py",
    "src/model_process/neural.py",
    "docs/model-process-semantic-transfer-bridge.md",
)


def freeze():
    return {p: file_hash(Path(p)) for p in FILES}


def reference_geometries(previous):
    method, registration = (read(previous/name) for name in ("method.json","registration.json"))
    assert registration["method"] == file_hash(previous/"method.json")
    assert method["exclusion"] == file_hash(previous/"excluded.json")
    seen = set(read(previous/"excluded.json"))
    assert len(seen) == method["prior_count"] == 6297
    for item in registration["cohorts"]:
        for filename, lane in (("public","stream"),("audit-public","audit")):
            path = previous/"cohorts"/str(item["seed"])/f"{filename}.json"
            assert file_hash(path) == item["objects"][filename]
            for row in read(path)[lane]:
                geometry = semantics(row)[1]
                assert geometry not in seen
                seen.add(geometry)
    assert len(seen) == 7941
    return seen


def near_answer(rows, family, largest):
    if family == 0:
        active = [r for r in rows if r["team"] == "V" and r["area"] == "Y"]
        best = sorted(active, key=lambda r: (-r["rank"] if largest else r["rank"], -r["tie"]))[0]
    elif family == 1:
        active = [r for r in rows if r["rank"] >= 2 and (r["team"] == "V" or r["area"] == "Y")]
        best = sorted(active, key=lambda r: r["tie"], reverse=largest)[0]
    else:
        raise ValueError(family)
    return best["value"]


def near_geometry(rows, family, largest):
    fields = ("team","area","rank","tie","value")
    return fingerprint([family,largest,sorted([row[key] for key in fields] for row in rows)])


def near_case(seed, nonce, excluded):
    from scripts.run_targeted_table_confirmatory_audit import new_table

    rng = Random(f"{VERSION}/{seed}/{nonce}/near")
    panel, truth = [], []
    for family in (0, 1):
        for digit in range(4):
            for _ in range(2):
                for attempt in range(1000):
                    rows, rule, text = new_table(rng, family, digit)
                    largest = "largest" in rule
                    shape = near_geometry(rows, family, largest)
                    utterance = fingerprint(text)
                    if shape not in excluded and utterance not in excluded:
                        break
                else:
                    raise RuntimeError("near-transfer queries repeated")
                excluded.update((shape,utterance))
                assert near_answer(rows, family, largest) == digit
                question_id = fingerprint([VERSION, nonce, seed, shape])[:32]
                panel.append({"id": question_id, "rows": rows, "family": family,
                              "largest": largest, "normalized": text})
                truth.append({"id": question_id, "digit": digit, "geometry": shape})
    order = list(range(len(panel)))
    rng.shuffle(order)
    return [panel[i] for i in order], [truth[i] for i in order]


def source_descriptors(source, source_manifest, source_near):
    assert file_hash(source/"training-lock.json") == source_manifest["training_lock_sha256"]
    assert file_hash(source/"result.json") == DONOR_RESULT
    path = source/"sealed"/"public.json"
    original = read(path)
    assert original["method_lock_sha256"] == file_hash(source/"sealed"/"method-lock.json")
    for row in original["records"]:
        for query in row["queries"]:
            source_near.add(fingerprint(query["normalized"]))
            if query["domain"]=="table":
                wire = query["wire"]
                rows = wire if isinstance(wire,list) else [
                    dict(zip(wire["fields"],values,strict=True)) for values in wire["table"]
                ]
                rule = query["rule"]
                family = int("or area is" in rule)
                assert ("For a tie" in rule) == (family == 0)
                source_near.add(near_geometry(rows,family,"largest" in rule))
    for seed, streams in source_manifest["streams"].items():
        assert file_hash(source/"training"/seed/"report.json") == streams["report_sha256"]
        public = read(source/"cohorts"/seed/"public.json")
        source_near.update(fingerprint(q["normalized_problem"]) for name in ("stream","gate") for q in public[name])
        assert set(streams["arms"]) == {"initial","learned"}
        for arm, snapshot in streams["arms"].items():
            for name, digest in snapshot["objects"].items():
                assert file_hash(source/"snapshots"/seed/arm/name) == digest
    assert len(source_manifest["streams"]) == 12


def register(root, source, previous):
    from scripts.audit_model_process_readout_state import cases

    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    source_path = source/"snapshots"/"manifest.json"
    source_manifest = read(source_path)
    prior_far, prior_near = reference_geometries(previous), set()
    source_descriptors(source, source_manifest, prior_near)
    root.mkdir()
    put(root/"prior.json", {"far":sorted(prior_far),"near":sorted(prior_near)})
    copyfile(source_path,root/"donor-manifest.json")
    copyfile(source/"result.json",root/"donor-result.json")
    put(root/"method.json", {
        "version":VERSION,"files":freeze(),"models":{"small":SMALL,"paired":TARGET},
        "registry_parent":file_hash(previous/"registration.json"),
        "source":file_hash(root/"donor-manifest.json"),"donor_result":DONOR_RESULT,
        "prior":file_hash(root/"prior.json"),"primary":"learned minus initial on far table verbal",
        "modes":MODES,"arms":ARMS,"input_ceiling":320,"lookups":0,"training_on_queries":False,
        "near_each":16,"far_each":48,"histories":12,
    })
    seeds = set()
    while len(seeds) < 12:
        seeds.add(4_324_100_000+randbelow(600_000))
    entries = []
    dummy = {p: dict(zip(DIGITS,LABELS,strict=True)) for p in PROTOCOLS}
    for seed, donor in zip(sorted(seeds),sorted(source_manifest["streams"]),strict=True):
        base = root/"cohorts"/str(seed)
        base.mkdir(parents=True)
        nonce = token_hex(24)
        far, ftruth = cases(seed,nonce,prior_far,dummy)
        near, ntruth = near_case(seed,nonce,prior_near)
        put(base/"public.json", {"far":[row["task"] for row in far],"near":near})
        put(base/"truth.json", {"far":ftruth,"near":ntruth})
        (base/"truth.json").chmod(0o600)
        entries.append({"seed":seed,"donor":donor,"public":file_hash(base/"public.json"),
                        "truth":file_hash(base/"truth.json")})
    put(root/"registration.json", {"method":file_hash(root/"method.json"),"cohorts":entries})
    print("REGISTERED",file_hash(root/"registration.json"),sorted(seeds),flush=True)


def inputs(root):
    m, r = (read(root/name) for name in ("method.json","registration.json"))
    assert r["method"] == file_hash(root/"method.json")
    assert m["files"] == freeze() and m["source"] == file_hash(root/"donor-manifest.json")
    assert m["donor_result"] == file_hash(root/"donor-result.json") == DONOR_RESULT
    assert len(r["cohorts"]) == m["histories"] and tuple(m["modes"]) == MODES
    return m, r


def public_parts(task):
    if task.protocol=="json":
        return loads(task.body)
    if task.protocol!="text":
        raise ValueError(task.protocol)
    header, *lines = task.body.splitlines()
    first = header.split()
    rows = [row.split() for row in lines]
    if task.domain == "dsl":
        return [int(first[1]),[(name,int(value)) for name,value in rows]]
    return [first[0],first[1],int(first[2]),[list(map(int,row)) for row in rows]]


def verbal(task):
    payload = public_parts(task)
    if task.domain == "dsl":
        start, steps = payload
        symbols = {"ADD":"+","SUB":"-","MUL":"*"}
        expression = str(start)
        for name, n in steps:
            expression = f"({expression} {symbols[name]} {n})"
        return (
            f"Evaluate this expression in integers: {expression}.\n"
            "What is the nonnegative remainder when the result is divided by 4?"
        )
    operation, comparison, key, rows = payload
    predicate = {"EQ":"equal to","GE":"greater than or equal to"}[comparison]
    choice = {"MAX":"largest","MIN":"smallest"}[operation]
    facts = "\n".join(f"Row {i+1}: key {k}, value {v}." for i,(k,v) in enumerate(rows))
    return (
        f"{facts}\nAmong rows with key {predicate} {key}, select the {choice} value. "
        "If no row matches, use zero. What is the nonnegative remainder of that value when divided by 4?"
    )


def render(panel, mode):
    if mode == "near":
        return [(row["id"], row["normalized"]+"\nReturn only the result digit from 0 to 3.") for row in panel]
    out = []
    for row in panel:
        task = Task(**row)
        if mode == "far_verbal":
            problem = verbal(task)
        elif mode == "far_raw":
            definition = task.prompt().split("Use the label binding",maxsplit=1)[0].strip()
            problem = f"{definition}\n{task.body}"
        else:
            raise ValueError(mode)
        out.append((task.task_id,problem+"\nReturn only the result digit from 0 to 3."))
    return out


def forecast(net, requests, ceiling):
    import torch

    codes = [net.tokenizer.encode(digit,add_special_tokens=False) for digit in DIGITS]
    assert all(len(x) == 1 for x in codes) and len({x[0] for x in codes}) == 4
    digit_ids = torch.tensor([x[0] for x in codes],device=net.device)
    outcomes = []
    with torch.inference_mode():
        for identity,text in requests:
            prompt = net.prompt(text)+"Value: "
            seq = net.tokenizer.encode(prompt,add_special_tokens=False)
            assert 0<len(seq)<=ceiling
            ids = torch.tensor([seq],device=net.device)
            next_logits = net.model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            options = next_logits.index_select(0,digit_ids)
            probabilities = options.softmax(dim=-1).cpu().tolist()
            mass = (options.logsumexp(0)-next_logits.logsumexp(0)).exp().item()
            outcomes.append({"id":identity,"p":[round(v,9) for v in probabilities],"mass":round(mass,9),
                             "tokens":len(seq),"prompt":sha256(prompt.encode("utf-8")).hexdigest()})
    return outcomes


def snapshots(net, folder, states):
    original = {}
    for arm in ("initial","learned"):
        frame = {name:(folder/arm/name).read_bytes() for name in states["arms"][arm]["objects"]}
        assert {name:sha256(data).hexdigest() for name,data in frame.items()} == states["arms"][arm]["objects"]
        original[arm] = frame
    assert net.base_ref.to_dict() == states["base"]
    return original


def capture(root, source, model, kind):
    from scripts.probe_factorial_bottleneck import get_backend
    from scripts.run_targeted_table_development import backend
    import torch

    timing = monotonic()
    method, registration = inputs(root)
    expected = method["models"][kind]
    assert model.resolve().name==expected
    output = root/f"{kind}.json"
    if output.exists():
        raise FileExistsError(output)
    hidden = seal_reads(root/"cohorts"/str(entry["seed"])/"truth.json" for entry in registration["cohorts"])
    torch.manual_seed(96401)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    net = get_backend(model) if kind=="small" else backend(model)
    donor = read(root/"donor-manifest.json")["streams"]
    results = {}
    for entry in registration["cohorts"]:
        seed = str(entry["seed"])
        public = root/"cohorts"/seed/"public.json"
        assert file_hash(public) == entry["public"]
        panel = read(public)
        modes = {mode:render(panel["near" if mode=="near" else "far"],mode) for mode in MODES}
        if kind == "small":
            group = {"small": {mode:forecast(net,prompts,method["input_ceiling"]) for mode,prompts in modes.items()}}
        else:
            pair = donor[entry["donor"]]
            group = {}
            states = snapshots(net,source/"snapshots"/entry["donor"],pair)
            for arm,frame in states.items():
                net.restore(frame)
                assert {n:sha256(v).hexdigest() for n,v in net.snapshot().items()} == pair["arms"][arm]["objects"]
                group[arm] = {mode:forecast(net,prompts,method["input_ceiling"]) for mode,prompts in modes.items()}
                assert {n:sha256(v).hexdigest() for n,v in net.snapshot().items()} == pair["arms"][arm]["objects"]
        results[seed] = group
        print(kind,"sealed history in memory",seed,flush=True)
    put(output,{"registration":file_hash(root/"registration.json"),"results":results,"revision":expected,
                "guarded":hidden,"seconds":round(monotonic()-timing,6),
                "max_gpu_bytes":torch.cuda.max_memory_allocated()})
    print(kind,"forecast tape sealed",file_hash(output),flush=True)


def bootstrap(changes):
    rng = Random(96413)
    draws = sorted(mean(rng.choices(changes,k=len(changes))) for _ in range(20000))
    return [round(draws[i],6) for i in (500,19499)]


def score(root, output):
    method, registration = inputs(root)
    geometry = read(root/"prior.json")
    assert file_hash(root/"prior.json") == method["prior"]
    occupied = {key:set(records) for key,records in geometry.items()}
    assert len(occupied["far"]) == 7941
    tapes = {key: read(root/f"{key}.json") for key in ("small","paired")}
    methods = {"small":"small","initial":"paired","learned":"paired"}
    for key,tape in tapes.items():
        assert tape["registration"] == file_hash(root/"registration.json")
        assert tape["revision"] == method["models"][key] and tape["guarded"] == ["truth.json"]*12
    histories, boxes, costs = {}, {}, {}
    for row in registration["cohorts"]:
        seed = str(row["seed"])
        base = root/"cohorts"/seed
        for file in ("public","truth"):
            assert file_hash(base/f"{file}.json") == row[file]
        public, truth = (read(base/f"{key}.json") for key in ("public","truth"))
        assert len(public["far"])==len(truth["far"])==48 and len(public["near"])==len(truth["near"])==16
        samples = {}
        for kind,items in public.items():
            expected = {}
            for item, label in zip(items, truth[kind], strict=True):
                if kind == "far":
                    r, signature, family = semantics(item)
                    identity, section = item["task_id"], "far_"+item["domain"]
                    assert label["task_id"] == identity and label["residue"] == r
                else:
                    r = near_answer(item["rows"],item["family"],item["largest"])
                    signature = near_geometry(item["rows"],item["family"],item["largest"])
                    identity, section = item["id"],"near_table"
                    display = fingerprint(item["normalized"])
                    assert display not in occupied[kind]
                    occupied[kind].add(display)
                    assert label["id"] == identity and label["digit"] == r
                assert signature == label["geometry"] and signature not in occupied[kind]
                occupied[kind].add(signature)
                expected[identity] = (r,section)
            samples[kind] = expected
        for arm in ARMS:
            forecasts = tapes[methods[arm]]["results"][seed][arm]
            arm_result, tokens = {}, 0
            for mode,trials in forecasts.items():
                answers = samples["near" if mode=="near" else "far"]
                assert {trial["id"] for trial in trials}==set(answers) and len(trials)==len(answers)
                count = {}
                for f in trials:
                    probabilities = f["p"]
                    assert len(probabilities)==4 and all(0<=x<=1 for x in probabilities)
                    assert abs(sum(probabilities)-1)<2.e-6 and 0<=f["mass"]<=1.000002
                    assert 0<f["tokens"]<=method["input_ceiling"]
                    expected, section = answers[f["id"]]
                    cell = count.setdefault(section,Counter())
                    cell["correct"] += max(range(4),key=probabilities.__getitem__)==expected
                    cell["n"] += 1
                    tokens += f["tokens"]
                for section,v in count.items():
                    arm_result[mode+"/"+section] = dict(v)
            assert len(arm_result)==5
            histories.setdefault(seed,{})[arm]=arm_result
            cost = costs.setdefault(arm,Counter())
            cost.update({"forward_sequences":sum(len(t) for t in forecasts.values()),"forward_tokens":tokens})
            assert len({f["prompt"] for t in forecasts.values() for f in t})>=64
        for mode in MODES:
            # Both private states must receive the identical tokenizer output and task order.
            data = tapes["paired"]["results"][seed]
            fields = ("id","tokens","prompt")
            per_arm = [[tuple(f[k] for k in fields) for f in data[arm][mode]] for arm in ("initial","learned")]
            assert per_arm[0]==per_arm[1]
    for name in next(iter(histories.values()))["initial"]:
        total={arm:{"correct":sum(x[arm][name]["correct"] for x in histories.values()),
                    "n":sum(x[arm][name]["n"] for x in histories.values())} for arm in ARMS}
        assert len({r["n"] for r in total.values()})==1
        effects = [100*(row["learned"][name]["correct"] - row["initial"][name]["correct"])/row["initial"][name]["n"]
                   for row in histories.values()]
        boxes[name]={"total":total,"update_pp":round(mean(effects),6),"pair_interval_pp":bootstrap(effects),
                     "history_pp":effects}
    assert costs["initial"]==costs["learned"] and all(v["forward_sequences"]==1344 for v in costs.values())
    put(output,{"registration":file_hash(root/"registration.json"),"full_cost":costs,
                "compared":boxes,"histories":histories,"geometry_new":{"far":576,"near":192},
                "capture_files":{key:file_hash(root/f"{key}.json") for key in tapes}})
    for mode, values in boxes.items():
        print(mode,values["total"],values["update_pp"],values["pair_interval_pp"],flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","capture","score"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--kind",choices=("small","paired"))
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    if args.phase=="register":
        register(args.study,args.source,args.previous)
    elif args.phase=="capture":
        capture(args.study,args.source,args.model,args.kind)
    else:
        score(args.study,args.output)


if __name__=="__main__":
    main()
