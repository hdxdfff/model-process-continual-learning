"""Freeze a continuous H1-derived workload, separate released and audit labels."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random
from sys import addaudithook

from model_process.store import canonical
from mpbench.h1_workload import LABELS, Task, _candidate, _render, public_remainder


TASKS = 5
DELAY = 2
PROTOCOLS = ("text", "json")
DOMAINS = ("dsl", "table")
ARMS = ("process", "online-lora", "frozen", "rag")
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
VERSION = "unified-model-process-100-v1"
CANDIDATE_MARKS = (1,10,20,40,60,80,100)


def seal_reads(paths):
    """Block and test direct evaluation reads in this Python worker."""
    denied = {Path(p).resolve() for p in paths}

    def guard(event, arguments):
        if event == "open" and isinstance(arguments[0], (str, bytes)):
            value = arguments[0].decode() if isinstance(arguments[0],bytes) else arguments[0]
            if Path(value).resolve() in denied:
                raise PermissionError("evaluation data is sealed in the model worker")

    addaudithook(guard)
    for path in denied:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise AssertionError("the model worker could directly read sealed evaluation data")
    return sorted(p.name for p in denied)


def put(path, value):
    with Path(path).open("xb") as out:
        out.write(canonical(value) + b"\n")


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def active(cycle):
    return PROTOCOLS[(cycle // 5) % len(PROTOCOLS)]


def task_data(seed, nonce, cycles):
    binding = {p: Random(f"{VERSION}:{nonce}:{seed}:{p}").sample(LABELS,4) for p in PROTOCOLS}
    past = set()
    public, released, audit = [], [], []
    audit_truth = []

    def create(cycle, position, lane, domain, protocol, axis, residue):
        rng = Random(f"{VERSION}:{seed}:{lane}:{cycle}:{position}")
        for _ in range(20_000):
            family, value, answer = _candidate(rng, domain, axis)
            signature = fingerprint([domain,value])
            if answer % len(LABELS) == residue and signature not in past:
                break
        else:
            raise RuntimeError("task materialization exhausted the non-overlapping sample space")
        past.add(signature)
        key = fingerprint([VERSION, seed, lane, cycle, position, signature])[:32]
        task = Task(key,cycle,domain,protocol,_render(domain,protocol,value))
        assert public_remainder(task) == residue
        return asdict(task), {"task_id":key,"label":binding[protocol][residue],
                             "family":family,"lane":lane,"fingerprint":signature}

    for cycle in range(cycles):
        protocol = active(cycle)
        other = next(p for p in PROTOCOLS if p != protocol)
        for slot in range(TASKS):
            domain = DOMAINS[(cycle+slot)%len(DOMAINS)]
            lane = "old-protocol" if slot == 3 and cycle >= 5 else "current"
            target = other if lane == "old-protocol" else protocol
            axis = "changed" if slot == 4 else "first"
            task, answer = create(cycle,slot,lane,domain,target,axis,(cycle+slot)%4)
            public.append(task)
            released.append(answer)

    for period in PROTOCOLS:
        for domain in DOMAINS:
            for lane,axis in (("retention","first"),("transfer","gate")):
                for residue in range(4):
                    task,truth = create(cycles,len(audit),lane,domain,period,axis,residue)
                    audit.append(task)
                    audit_truth.append(truth)
    return {"stream":public}, {"stream":released,"gate":[]}, {"audit":audit}, {"audit":audit_truth}
