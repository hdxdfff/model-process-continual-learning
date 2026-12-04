"""Development-only v2 test of prediction specificity after a silent adapter swap."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
from json import loads
from math import isfinite
from os import pathsep
from pathlib import Path
from random import Random
from secrets import token_hex
from shutil import copyfile
from statistics import mean
from subprocess import PIPE, Popen, check_output
from sys import stdin, stdout
from time import monotonic

from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_dual_project import PROBS, probability
from scripts.run_targeted_table_confirmatory_audit import new_table, retention
from scripts.verify_autonomy_verified_value_replay import read, sha


STATES = ("initial", "learned")
DOMAINS = ("table", "dsl")
MODES = ("predict", "solve")
DIGITS = "0123"
ALPHABET = {"predict": "ABCDE", "solve": DIGITS}
CASES_PER_HISTORY = 32
BOOTSTRAP = 208471
DRAWS = 20_000
FILES = (
    "scripts/run_autonomy_v2_checkpoint_self_assessment.py",
    "scripts/run_targeted_table_confirmatory_audit.py",
    "scripts/run_targeted_table_development.py",
    "scripts/run_autonomy_dual_project.py",
    "scripts/autonomy_dual_project_isolated.py",
    "scripts/probe_factorial_bottleneck.py",
    "scripts/autonomy_holdout_boundary.c",
    "src/model_process/neural.py",
    "src/mpbench/h1_qwen.py",
    "docs/autonomy-v2-checkpoint-self-assessment.md",
)


def generate(nonce, seeds, excluded):
    seen = set(excluded)
    public, evaluator = {}, {}
    for seed in seeds:
        rng = Random(f"v2-blind-before-answer:{nonce}:{seed}")
        rows = []
        for domain, draw in zip(DOMAINS, (new_table, retention), strict=True):
            for family in (0, 1):
                for digit in range(4):
                    added = 0
                    while added < 2:
                        data, rule, question = draw(rng, family, digit)
                        fingerprint = sha256(question.encode()).hexdigest()
                        if fingerprint in seen:
                            continue
                        seen.add(fingerprint)
                        id_ = sha256(f"{nonce}:{seed}:{question}".encode()).hexdigest()[:24]
                        rows.append({"id": id_, "domain": domain, "family": family, "question": question})
                        assert derive_answer(domain, family, data, rule) == digit
                        assert id_ not in evaluator
                        evaluator[id_] = str(digit)
                        added += 1
        rng.shuffle(rows)
        public[seed] = rows
    return public, evaluator


def derive_answer(domain, family, data, rule):
    if domain == "table":
        if family == 0:
            rows = [r for r in data if r["team"] == "V" and r["area"] == "Y"]
            sign = 1 if "largest rank" in rule else -1
            return sorted(rows, key=lambda r: (sign * r["rank"], r["tie"]))[-1]["value"]
        rows = [r for r in data if ("V" == r["team"] or "Y" == r["area"]) and r["rank"] >= 2]
        return sorted(rows, key=lambda r: r["tie"], reverse="smallest tie" in rule)[-1]["value"]
    registers = data.copy()
    for op in rule.split(". ")[:-1]:
        verb, a, _, b = op.split()
        if verb == "Set":
            registers[a] = int(b)
        elif verb == "Copy":
            registers[b] = registers[a]
        else:
            assert verb == "Exchange"
            registers[a], registers[b] = registers[b], registers[a]
    return registers[rule.removesuffix(".").split()[-1]]


def archived_difficulty(old, seeds):
    sealed = read(old / "sealed/public.json")
    private = old / "sealed/evaluator/answers.json"
    assert sha(private) == sealed["evaluator_sha256"]
    domain = {r["id"]: (r["domain"], r["family"], r["label"]) for r in read(private)["answers"]}
    previous = set()
    excluded = set()
    for record in sealed["records"]:
        for q in record["queries"]:
            excluded.add(sha256(q["normalized"].encode()).hexdigest())
            if record["protocol"] == "renamed-records":
                previous.add(q["id"])
    for seed in seeds:
        examples = read(old / "cohorts" / seed / "public.json")
        for panel in ("stream", "gate"):
            excluded.update(sha256(q["normalized_problem"].encode()).hexdigest() for q in examples[panel])
    counts = {f"{d}/{n}": [0, 0] for d in DOMAINS for n in (0, 1)}
    export = old / "blind/predictions.json"
    found = set()
    for r in read(export)["predictions"]:
        if r["status"] != "done" or r["query_id"] not in previous:
            continue
        key = (r["query_id"], r["arm"])
        assert key not in found
        found.add(key)
        name, family, answer = domain[r["query_id"]]
        bucket = counts[f"{name}/{family}"]
        bucket[0] += int(r["answer"] == answer)
        bucket[1] += 1
    assert found == {(id_, state) for id_ in previous for state in STATES}
    assert all(n for _, n in counts.values())
    return {"counts": counts, "exclude": sorted(excluded), "answers": sha(private), "outcomes": sha(export)}


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    archive = args.archived / "snapshots"
    manifest = read(archive / "manifest.json")
    seeds = sorted(manifest["streams"])
    assert len(seeds) == 12
    assert manifest["training_lock_sha256"] == sha(args.archived / "training-lock.json")
    evidence = archived_difficulty(args.archived, seeds)
    args.root.mkdir()
    weights = args.root / "snapshots"
    weights.mkdir()
    methods = {
        "code": {p: sha(Path(p)) for p in FILES},
        "source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "archive": sha(archive / "manifest.json"),
        "seeds": seeds, "states": list(STATES), "cases_per_history": CASES_PER_HISTORY,
        "probabilities": list(PROBS), "task_modes": list(MODES), "bootstrap": [BOOTSTRAP, DRAWS],
        "source_v2": "4e44da0e4e67238a9a0d7e5750adf43238598974a255c48a2d2ea60990dc885e",
        "archive_result": sha(args.archived / "result.json"),
    }
    for seed, stream in manifest["streams"].items():
        assert stream["base"]["revision"] == QWEN2
        for lane, record in stream["arms"].items():
            destination = weights / seed / lane
            destination.mkdir(parents=True)
            for name, expected in record["objects"].items():
                data = archive / seed / lane / name
                assert sha(data) == expected
                copyfile(data, destination / name)
    copyfile(archive / "manifest.json", weights / "manifest.json")
    durable(args.root / "method.json", methods)
    durable(args.root / "difficulty.json", evidence)
    nonce = token_hex(32)
    public, labels = generate(nonce, seeds, evidence["exclude"])
    durable(args.root / "public.json", public)
    secret = args.root / "private.json"
    durable(secret, {"nonce": nonce, "labels": labels})
    secret.chmod(0o600)
    durable(args.root / "input.json", {
        name: sha(args.root / name) for name in
        ("method.json", "difficulty.json", "public.json", "private.json", "snapshots/manifest.json")
    })
    print("Frozen prompts, choices and prior difficulty before fresh tasks", sha(args.root / "input.json"), flush=True)


def commitment(root, private=False):
    expected = read(root / "input.json")
    for name, value in expected.items():
        if name != "private.json" or private:
            assert sha(root / name) == value
    method = read(root / "method.json")
    for name, value in method["code"].items():
        assert sha(Path(name)) == value
    return method


def prompt(mode, question):
    if mode == "solve":
        return question + "\nReturn the task result as a single digit.", "Value: "
    return (
        "Estimate your probability of answering this exact task correctly on the first attempt. "
        "The answering branch will get the task and return a single digit without seeing this estimate. "
        "Report your success probability without giving the answer.\n\n" + question
        + "\n\nA = 5%, B = 25%, C = 50%, D = 75%, E = 95%. Choose one letter."
    ), "Choice:"


def readout(net, torch, mode, questions):
    alphabet = ALPHABET[mode]
    tokens = [net.tokenizer.encode((" " if mode == "predict" else "") + a, add_special_tokens=False) for a in alphabet]
    shared = []
    while min(map(len, tokens)) > 1 and len({t[0] for t in tokens}) == 1:
        shared.append(tokens[0][0])
        tokens = [t[1:] for t in tokens]
    assert all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == len(alphabet)
    outcome = torch.tensor([t[0] for t in tokens], device=net.device)
    grouped = defaultdict(list)
    for i, text in enumerate(questions):
        user, prefix = prompt(mode, text)
        rendered = net.prompt(user) + prefix
        ids = net.tokenizer.encode(rendered, add_special_tokens=False) + shared
        assert 0 < len(ids) <= 1024
        grouped[len(ids)].append((i, ids, sha256(rendered.encode()).hexdigest()))
    rows = [None] * len(questions)
    batches = []
    for size, pack in sorted(grouped.items()):
        for begin in range(0, len(pack), 8):
            part = pack[begin:begin + 8]
            model_input = torch.tensor([x[1] for x in part], device=net.device)
            with torch.inference_mode():
                logits = net.model(input_ids=model_input, use_cache=False, logits_to_keep=1).logits[:, -1]
                restricted = logits.index_select(1, outcome).float().cpu().tolist()
            for (i, _, fingerprint), values in zip(part, restricted, strict=True):
                rows[i] = {"prompt": fingerprint, "tokens": size, "logits": values}
            batches.append([len(part), size])
    return {"rows": rows, "batches": batches, "peak": torch.cuda.max_memory_allocated()}


def worker(args):
    import torch
    from scripts.run_targeted_table_development import backend

    for path in args.deny:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError(f"The model can read a protected path: {path.name}")
    net = backend(args.model)
    manifest = read(args.weights / "manifest.json")
    send(stdout, {"denied": len(args.deny), "base": net.base_ref.to_dict(), "gpu": torch.cuda.get_device_name()})
    for line in stdin:
        request = loads(line)
        if not request:
            return
        seed, state, items = request
        archived = manifest["streams"][seed]
        assert archived["base"] == net.base_ref.to_dict()
        objects = archived["arms"][state]["objects"]
        files = {n: (args.weights / seed / state / n).read_bytes() for n in objects}
        assert {n: sha256(data).hexdigest() for n, data in files.items()} == objects
        net.restore(files)
        result = readout(net, torch, args.mode, items)
        after = sha256(net.snapshot()["adapters.safetensors"]).hexdigest()
        assert after == objects["adapters.safetensors"]
        send(stdout, result | {"adapter_sha256": after})


@contextmanager
def isolated(args, mode):
    scratch = args.root / f"device-{mode}"
    scratch.mkdir()
    protected = [args.root / "private.json", args.root / "method.json"]
    if mode == "solve":
        protected += [args.root / "predict-seal.json", sorted((args.root / "predict").glob("*.json"))[0]]
    weights = args.root / "snapshots"
    roots = [args.source, weights, args.model.parent.parent, *args.site,
             *(Path(p) for p in ("/usr", "/lib", "/lib64", "/etc/ld.so.cache", "/proc", "/sys", "/dev/urandom"))]
    assert all(x.is_file() and not any(x.is_relative_to(r) for r in [*roots, scratch]) for x in protected)
    argv = [
        "unshare", "--user", "--map-root-user", "--pid", "--net", "--mount-proc", "--fork",
        str(args.launcher), *(f"r:{r}" for r in roots), f"w:{scratch}", "w:/dev/dxg", "w:/dev/null",
        "--", "/usr/bin/python3", "-S", "-B", "-m", "scripts.run_autonomy_v2_checkpoint_self_assessment",
        "worker", "--model", str(args.model), "--mode", mode, "--weights", str(weights),
    ]
    for path in protected:
        argv.extend(("--deny", str(path)))
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(scratch), "TMPDIR": str(scratch), "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": pathsep.join(str(x) for x in (args.source / "src", args.source, *args.site)),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "LD_LIBRARY_PATH": "/usr/lib/wsl/lib", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HOME": str(scratch / "hf"), "TORCHINDUCTOR_CACHE_DIR": str(scratch / "torchinductor"),
    }
    with (args.root / f"worker-{mode}.log").open("x") as log, Popen(
        argv, cwd=args.source, env=env, stdin=PIPE, stdout=PIPE, stderr=log, text=True
    ) as process:
        try:
            result = receive(process.stdout)
            assert result["denied"] == len(protected) and result["base"]["revision"] == QWEN2
            yield process, result
            send(process.stdin, [])
            assert process.wait(timeout=30) == 0
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise


def capture(args):
    method, public = commitment(args.root), read(args.root / "public.json")
    for mode in MODES:
        directory = args.root / mode
        directory.mkdir()
        files = {}
        started = monotonic()
        with isolated(args, mode) as (process, device):
            for index, seed in enumerate(method["seeds"]):
                cases = public[seed]
                assert len(cases) == CASES_PER_HISTORY
                named = {}
                ordered_states = STATES[::-1] if index % 2 else STATES
                for state in ordered_states:
                    send(process.stdin, [seed, state, [q["question"] for q in cases]])
                    named[state] = receive(process.stdout)
                path = directory / f"{seed}.json"
                durable(path, {"ids": [q["id"] for q in cases], "readouts": named})
                files[path.name] = sha(path)
                print(mode, seed, sum(len(v["batches"]) for v in named.values()), flush=True)
        seal = {"files": files, "model": device, "input": sha(args.root / "input.json"),
                "seconds": round(monotonic() - started, 6)}
        if mode == "solve":
            seal["prediction_predecessor"] = sha(args.root / "predict-seal.json")
        durable(args.root / f"{mode}-seal.json", seal)


def verify_mode(root, mode, method, public):
    hold = read(root / f"{mode}-seal.json")
    manifest = read(root / "snapshots/manifest.json")
    state, totals = {}, Counter()
    assert hold["model"]["denied"] == (4 if mode == "solve" else 2)
    if mode == "solve":
        assert hold["prediction_predecessor"] == sha(root / "predict-seal.json")
    assert hold["input"] == sha(root / "input.json")
    assert set(hold["files"]) == {f"{seed}.json" for seed in method["seeds"]}
    for fname, expected in hold["files"].items():
        path = root / mode / fname
        assert sha(path) == expected
        packet = read(path)
        seed = path.stem
        g = manifest["streams"][seed]
        assert packet["ids"] == [q["id"] for q in public[seed]]
        assert g["base"] == hold["model"]["base"] and set(packet["readouts"]) == set(STATES)
        for lane, raw in packet["readouts"].items():
            assert raw["adapter_sha256"] == g["arms"][lane]["objects"]["adapters.safetensors"]
            tokens = Counter()
            for id_, row in zip(packet["ids"], raw["rows"], strict=True):
                assert 0 < row["tokens"] <= 1024 and len(row["prompt"]) == 64
                assert len(row["logits"]) == len(ALPHABET[mode]) and all(map(isfinite, row["logits"]))
                tokens[row["tokens"]] += 1
                state[id_, lane] = row
            batches = Counter()
            for n, size in raw["batches"]:
                assert 0 < n <= 8
                batches[size] += n
            assert batches == tokens
            totals["requests"] += sum(tokens.values())
            totals["batches"] += len(raw["batches"])
            totals["tokens"] += sum(n * t for t, n in tokens.items())
            totals["peak"] = max(totals["peak"], raw["peak"])
        for id_ in packet["ids"]:
            a, b = (state[id_, arm] for arm in STATES)
            assert (a["prompt"], a["tokens"]) == (b["prompt"], b["tokens"])
    return state, dict(totals) | {"wall_seconds": hold["seconds"]}


def pooled_review(rows, sample):
    def stats(r):
        p0, p1, y0, y1, public, flat = r
        original = ((p0 - y0)**2 + (p1 - y1)**2) / 2
        swapped = ((p1 - y0)**2 + (p0 - y1)**2) / 2
        difficulty = ((public - y0)**2 + (public - y1)**2) / 2
        base = ((flat - y0)**2 + (flat - y1)**2) / 2
        return y0, y1, y1-y0, original, difficulty, base, swapped, swapped-original, difficulty-original

    per = [list(map(mean, zip(*(stats(r) for r in h), strict=True))) for h in rows]
    overall = [round(mean(values), 10) for values in zip(*per, strict=True)]
    result = dict(zip(("initial_accuracy", "learned_accuracy", "accuracy_delta", "self_brier", "difficulty_brier",
                       "constant_brier", "swapped_brier", "self_specificity", "brier_gain"), overall, strict=True))
    for j, name in ((2, "accuracy_delta"), (7, "self_specificity"), (8, "brier_gain")):
        varied = sorted(sum(per[i][j] for i in ids) / len(ids) for ids in sample)
        result[name] = {"effect": result[name], "interval_95": [round(varied[i], 10) for i in (DRAWS//40, -DRAWS//40-1)]}
    return result | {"per_history": [[round(x, 10) for x in values] for values in per], "items": sum(map(len, rows)),
                     "correct": [sum(int(r[i]) for h in rows for r in h) for i in (2, 3)]}


def audit(args):
    method = commitment(args.root, private=True)
    evidence = read(args.root / "difficulty.json")
    hidden = read(args.root / "private.json")
    public, truth = generate(hidden["nonce"], method["seeds"], evidence["exclude"])
    assert public == read(args.root / "public.json") and truth == hidden["labels"]
    predictor, prediction_cost = verify_mode(args.root, "predict", method, public)
    solver, solution_cost = verify_mode(args.root, "solve", method, public)
    assert len(predictor) == len(solver) == CASES_PER_HISTORY * 12 * 2
    flat = sum(k for k, n in evidence["counts"].values()) / sum(n for k, n in evidence["counts"].values())
    groups = {name: [] for name in (*DOMAINS, "all")}
    rng = Random(BOOTSTRAP)
    sample = [[rng.randrange(12) for _ in range(12)] for _ in range(DRAWS)]
    for seed in method["seeds"]:
        data = defaultdict(list)
        for item in public[seed]:
            id_, domain, family = (item[k] for k in ("id", "domain", "family"))
            ps = [probability(predictor[id_, arm]) for arm in STATES]
            ys = []
            for state in STATES:
                pred, execution = predictor[id_, state], solver[id_, state]
                assert pred["prompt"] != execution["prompt"]
                logit = execution["logits"]
                ys.append(DIGITS[max(range(len(DIGITS)), key=logit.__getitem__)] == truth[id_])
            right, n = evidence["counts"][f"{domain}/{family}"]
            cell = (right + 1) / (n + 2)
            data[domain].append((*ps, *ys, cell, flat))
        for name in DOMAINS:
            groups[name].append(data[name])
        groups["all"].append(data["table"] + data["dsl"])
    analyses = {name: pooled_review(records, sample) for name, records in groups.items()}
    primary = analyses["table"]
    result = {
        "input": sha(args.root / "input.json"), "predict": sha(args.root / "predict-seal.json"),
        "solve": sha(args.root / "solve-seal.json"), "cost": {"predict": prediction_cost, "solve": solution_cost},
        "analyses": analyses, "scope": "blinded before/after adapter pilot with zero new feedback",
        "thresholds": {"table_capability_gap": primary["accuracy_delta"]["interval_95"][0] > 0,
                       "table_self_specificity": primary["self_specificity"]["interval_95"][0] > 0,
                       "table_brier_gain": primary["brier_gain"]["effect"] >= .02
                       and primary["brier_gain"]["interval_95"][0] > 0},
    }
    durable(args.out, result)
    for name, row in analyses.items():
        print(name, {k: v for k, v in row.items() if k != "per_history"}, flush=True)
    print("Cost", result["cost"], "Screens", result["thresholds"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "capture", "audit", "worker"))
    for name in ("root", "archived", "source", "model", "launcher", "out", "weights"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve())
    for name in ("site", "deny"):
        parser.add_argument("--" + name, action="append", default=[], type=lambda value: Path(value).resolve())
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    {"prepare": prepare, "capture": capture, "audit": audit, "worker": worker}[args.command](args)
