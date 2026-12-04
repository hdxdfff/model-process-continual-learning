"""Causal benchmark for separating a model's numerical belief and its protocol code."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from itertools import permutations
from json import dumps, loads
from pathlib import Path
from random import Random
from sqlite3 import Error as SQLiteError
from subprocess import PIPE, Popen
from sys import executable, stdin

from model_process.store import canonical
from mpbench.h1_workload import LABELS, Task
from scripts.audit_model_process_semantic_transfer import verbal
from scripts.model_process_cycle_workload import DELAY, TASKS
from scripts.verify_model_process_cycle_study import semantics


ARMS=("flat","factor")
CYCLES=100
CHANGES=20
WIDTH=320
VERSION="model-process-semantic-protocol-head-v1"
BASE="15852e8c16360a2fea060d615a32b45270f8a8fc"
PERMUTATIONS=tuple(permutations(range(4)))


def key(value):
    return sha256(canonical(value)).hexdigest()


def context_format(scope):
    return "text" if scope % 2 == 0 else "json"


def data(seed, nonce, seen, cycles):
    from scripts.run_model_process_delayed_qualification import family_task_data

    old,release,panel,held=family_task_data(seed,nonce,seen)
    _,_,extra,extra_labels=family_task_data(seed,nonce+"/extra-query",seen)
    n_scope=cycles//5
    dictionaries={s:Random(f"{VERSION}:{seed}:{nonce}:scope:{s}").sample(LABELS,4) for s in range(n_scope)}
    context_range=defaultdict(list)
    for s in range(n_scope):
        context_range[context_format(s)].append(s)
    rows,private=[],[]
    for step,(raw,item) in enumerate(zip(old["stream"][:cycles*TASKS],release["stream"][:cycles*TASKS],strict=True)):
        scope=raw["cycle"]//5-int(item["lane"]=="old-protocol")
        assert 0<=scope<n_scope and context_format(scope)==raw["protocol"]
        digit,shape,family=semantics(raw)
        public={"task":raw,"scope":scope,"index":step}
        ids=key([VERSION,seed,raw["task_id"],scope])[:32]
        public["task"]=raw|{"task_id":ids}
        rows.append(public)
        private.append({"task_id":ids,"label":dictionaries[scope][digit],"digit":digit,"scope":scope,
                        "family":family,"lane":item["lane"],"shape":shape})
    queries,gold=[],[]
    for i,(raw,item) in enumerate(zip(panel["audit"]+extra["audit"],held["audit"]+extra_labels["audit"],strict=True)):
        scope=Random(f"{VERSION}:{seed}:held:{i}").choice(context_range[raw["protocol"]])
        digit,shape,family=semantics(raw)
        ids=key([VERSION,seed,raw["task_id"],scope])[:32]
        queries.append({"task":raw|{"task_id":ids},"scope":scope,"index":i})
        gold.append({"task_id":ids,"label":dictionaries[scope][digit],"digit":digit,"scope":scope,
                        "family":family,"lane":item["lane"],"shape":shape})
    return {"stream":rows}, {"stream":private,"gate":[]}, {"audit":queries}, {"audit":gold}


def prompts(record, examples=()):
    task=Task(**record["task"])
    scope=record["scope"]
    number=verbal(task)
    code="For this public protocol version the four residues map one-to-one to A, B, C and D. " \
         "Determine the result and submit the corresponding single letter.\n"
    tag=f"Protocol version {scope+1}, format {task.protocol}.\n"
    demonstration=("Previously verified code pairs for this version: "+
                   ", ".join(f"{digit}={LABELS[label]}" for digit,label in examples)+".\n") if examples else ""
    letter=code+tag+demonstration+task.prompt()
    return number,letter


def mapping(known):
    compatible=[p for p in PERMUTATIONS if all(p[value]==letter for value,letter in known.items())]
    if not compatible:
        raise ValueError("Released code observations disagree with the stated permutation protocol")
    return [[sum(p[digit]==label for p in compatible)/len(compatible) for label in range(4)] for digit in range(4)]


def compose(numeric, matrix):
    from math import fsum

    return [round(fsum(v*matrix[i][label] for i,v in enumerate(numeric)),9) for label in range(4)]


def release_packet(value):
    data=loads(value)
    assert set(data)=={"id","scope","digit","label"}
    assert isinstance(data["id"],str) and type(data["scope"]) is int and 0<=data["scope"]<CHANGES
    assert type(data["digit"]) is int and type(data["label"]) is int and 0<=data["digit"]<4 and 0<=data["label"]<4
    return data


@contextmanager
def assessor(private,database,digest):
    cmd=[executable,"-B","-m","scripts.model_process_protocol_factor",
         "--private",str(private),"--database",str(database),"--digest",digest]
    with Popen(cmd,stdin=PIPE,stdout=PIPE,text=True) as proc:
        def verify(operation,attempt):
            proc.stdin.write(dumps({"operation":operation,"attempt":attempt})+"\n")
            proc.stdin.flush()
            line=proc.stdout.readline()
            if not line:
                raise RuntimeError("Protocol evaluator stopped")
            response=loads(line)
            if "error" in response:
                raise ValueError(response["error"])
            return response["result"]
        try:
            yield verify
        finally:
            proc.stdin.close()


def main():
    from mpbench.h1_evaluator import Evaluator
    class ProtocolEvaluator(Evaluator):
        def verify(self, db, step):
            reply=super().verify(db,step)
            row=self.stream[step]
            assert reply["verified_target"]==row["label"]
            payload={"id":row["task_id"],"scope":row["scope"],"digit":row["digit"],"label":LABELS.index(row["label"])}
            reply["verified_target"]=canonical(payload).decode()
            return reply
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--database",type=Path,required=True)
    parser.add_argument("--digest",required=True)
    a=parser.parse_args()
    evaluator=ProtocolEvaluator(a.private,a.database,a.digest)
    for line in stdin:
        try:
            answer={"result":evaluator.evaluate(loads(line))}
        except (KeyError,ValueError,TypeError,SQLiteError) as exc:
            answer={"error":str(exc)}
        print(dumps(answer,separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
