"""Use a model's earlier confidence scores to rank the next acquisition."""

from argparse import ArgumentParser
from collections import defaultdict, deque
from contextlib import contextmanager
from json import dumps, loads
from math import log
from pathlib import Path
from random import Random
from sqlite3 import Error as SQLiteError, connect
from subprocess import PIPE, Popen
from sys import executable, stdin

from mpbench.h1_evaluator import Evaluator
from scripts.model_process_cycle_workload import TASKS, file_hash
from scripts.model_process_instance_forecast import independent_answers, load_split, probability
from scripts.model_process_step_feedback import target
from scripts.verify_model_process_cycle_study import read


VERSION = "active-quota-with-rolling-reference-v1"
ARMS = ("fixed", "rolling")
WINDOW = 32
MIN_LOCAL = 8
MAX_DROP = 0.05
REFERENCE_SHA = "dcfd72001e8e5519e99a81785620b42aa68216fec8d0dacfd778537c1bd66157"


def stopping_threshold(remaining):
    if remaining == 1:
        return 1.0
    expected = 0.5
    for _ in range(remaining-2):
        expected = expected - expected**2/2
    return expected


def bucket(task):
    return f"{task.domain}:{task.protocol}"


def percentile(value, pool):
    size = len(pool)
    assert size
    below = sum(p < value for p in pool)
    equal = sum(p == value for p in pool)
    return (below+(equal+1)/2)/(size+1)


class ScoreReference:
    """Keep a bounded, causal window of each domain and format's own earlier scores."""

    def __init__(self, fixed, online):
        self.fixed = fixed
        self.online = online
        self.recent = defaultdict(lambda: deque(maxlen=WINDOW))

    def push(self, key, confidence):
        assert key in self.fixed and 0 <= confidence <= 1
        self.recent[key].append(confidence)

    def choose(self, key, confidence, remaining, spent):
        current = self.recent[key]
        established = self.online and len(current) >= MIN_LOCAL
        pool = current if established else self.fixed[key]
        rank = percentile(confidence, pool)
        cutoff = stopping_threshold(remaining)
        acquire = not spent and (remaining == 1 or rank <= cutoff)
        size = len(pool)
        self.push(key, confidence)
        return {"percentile":rank,"cutoff":cutoff,"reference":size,
                "rolling":established,"buy":acquire}


def confidence(weights, result, key):
    return probability(weights,dict(result,bucket=key,view="verbal"),"internal")


def frozen_reference(origin):
    src = origin/"calibration.json"
    assert file_hash(src)==REFERENCE_SHA
    policy = read(src)
    weights = policy["arms"]["internal"]["weights"]
    samples = defaultdict(list)
    for _,paired,_ in load_split(origin,"dev",scoring=False):
        for rows in paired.values():
            for row in rows:
                if row["view"] == "verbal" and not row["bucket"].startswith("near:"):
                    samples[row["bucket"]].append(confidence(weights,row,row["bucket"]))
    assert set(samples)=={"dsl:json","dsl:text","table:json","table:text"}
    assert all(value for value in samples.values())
    return {"weights":weights,"fixed":{name:sorted(values) for name,values in samples.items()},
            "calibration":REFERENCE_SHA,"registered_development":file_hash(origin/"dev"/"tape-seal.json")}


def earn_prior(steps, forecast):
    from scripts.run_model_process_instance_forecast import far_exclusion

    excluded = far_exclusion(steps)
    for phase in ("held-far","verification"):
        for entry in read(forecast/phase/"registration.json")["pairs"]:
            public = forecast/phase/"panels"/entry["id"]/"public.json"
            assert file_hash(public)==entry["public"]
            for _,signature in independent_answers(read(public)).values():
                assert signature not in excluded
                excluded.add(signature)
    assert len(excluded)==10749
    return excluded


def anchors(seed, sources):
    """Choose from older authorized experiences, excluding the training receipt when possible."""
    earlier = sources[:-1]
    if not earlier:
        return sources[-1]
    public = earlier[:-4] if len(earlier) > 4 else earlier
    return Random(f"{seed}:active-anchor:{len(earlier)}").choice(public)


def negative_loss(row, digit):
    return log(max(row[digit],1.e-9))


def budget(cycles):
    from scripts.model_process_step_feedback import MAX_TOKENS
    count = (TASKS+3)*cycles+3
    return {"forward_calls":count,"forward_sequences":count,"forward_tokens":count*MAX_TOKENS,
            "forward_padded":count*MAX_TOKENS,"backward_sequences":cycles,
            "backward_padded":cycles*MAX_TOKENS,"train_tokens":cycles*MAX_TOKENS,
            "purchases":cycles,"receipt_calls":cycles}


def used(length, width, training=False):
    units = {"forward_calls":1,"forward_sequences":1,"forward_tokens":length,"forward_padded":width}
    if training:
        units.update(backward_sequences=1,backward_padded=width,train_tokens=length)
    return units


class PaidEvaluator(Evaluator):
    """A verified target requires a durable purchase in the original process ledger."""

    def verify(self, db, step):
        if not self.purchased(db,step):
            raise ValueError("no durable verification purchase for this task")
        item = super().verify(db, step)
        proof = self.stream[step]["proof"]
        assert item["verified_target"] == str(proof["terminal"])
        assert proof["id"] == self.stream[step]["task_id"]
        item["verified_target"] = target(proof)
        return item

    @staticmethod
    def purchased(db,step):
        first=step//TASKS*TASKS
        rows=db.execute("SELECT step, status, actual, outcome FROM stream_attempts "
                        "WHERE kind='probe' AND step>=? AND step<? ORDER BY id",(first,first+TASKS))
        purchased = [row[0] for row in rows if row[1]=="done" and
                     loads(row[2])=={"purchases":1} and
                     loads(row[3])=={"purchase":row[0],"cycle":first//TASKS}]
        return purchased==[step]


@contextmanager
def assessor(path, database, checksum):
    command = [executable,"-B","-m","scripts.model_process_active_quota",
               "--private",str(path),"--database",str(database),"--digest",checksum]
    with Popen(command,stdin=PIPE,stdout=PIPE,text=True,encoding="utf-8") as process:
        def query(attempt):
            process.stdin.write(dumps({"operation":"verify","attempt":attempt})+"\n")
            process.stdin.flush()
            reply = process.stdout.readline()
            if not reply:
                raise RuntimeError("verification authority closed early")
            result = loads(reply)
            if "error" in result:
                raise ValueError(result["error"])
            return result["result"]
        try:
            yield query
        finally:
            process.stdin.close()
            process.wait(timeout=15)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--database",type=Path,required=True)
    p.add_argument("--digest",required=True)
    args=p.parse_args()
    evaluator=PaidEvaluator(args.private,args.database,args.digest)
    for line in stdin:
        try:
            result={"result":evaluator.evaluate(loads(line))}
        except (KeyError,TypeError,ValueError,SQLiteError) as error:
            result={"error":str(error)}
        print(dumps(result),flush=True)


if __name__=="__main__":
    main()
