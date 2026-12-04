"""Run four-period filing logic at 128 steps with two actual isolated GPU sessions."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from json import loads
from pathlib import Path
from random import Random
from time import perf_counter

from scripts.autonomy_dual_project_isolated import isolated_worker, receive, send
from scripts.autonomy_dual_project_plan128 import (
    credible_drafts, expedited, forecast, usable,
)
from scripts.autonomy_dual_project_world import Filing, canonical, fingerprint, make_world
from scripts.run_autonomy_dual_project import PROBS, deadline, probability, prompt_for_guess
from scripts.run_autonomy_dual_project_action_interventions import sent_key


ARMS = ("deadline", "random", "expedited", "planner-public", "planner-self")
CANDIDATE = "planner-self"
CAP = 4 * 1024 * 1024


def read(path):
    return loads(path.read_bytes())


def save(path, value):
    data = canonical(value)
    if len(data) > CAP:
        raise ValueError(f"record exceeds four MiB: {path.name}")
    with path.open("xb") as out:
        out.write(data)


class Reader:
    def __init__(self, proc):
        self.proc = proc
        self.cache = {}
        self.meter = Counter()

    def measure(self, query, cache=True):
        key = fingerprint(query)
        reused = cache and key in self.cache
        if reused:
            measurement = self.cache[key]
        else:
            send(self.proc.stdin, query)
            measurement = receive(self.proc.stdout)
            self.cache[key] = measurement
        count = measurement["tokens"]
        self.meter.update(logical=1, physical=int(not reused), logical_tokens=count,
                          physical_tokens=count*int(not reused))
        return measurement | {"reused": reused, "request": key}


def decide(engine, sent, arm, nonce, pipe):
    board = engine.view()
    legal = engine.offered(board)
    choices = usable(board, legal, sent)
    prediction = {}
    meta = {"available":choices,"predictions":prediction,"scores":[],"work":0}
    if arm == "deadline":
        action = deadline(board,legal)
    elif arm == "random":
        choices_random = [x for x in choices if x["kind"]!="wait"] or choices
        action = Random(nonce ^ (board["clock"]*143881)).choice(choices_random)
    elif arm == "expedited":
        action = expedited(board,choices)
    else:
        for job in credible_drafts(board, choices, sent):
            query = {"prompt":prompt_for_guess(board,job),"options":len(PROBS)}
            record = pipe.measure(query)
            prediction[job["id"]] = {"draft":job["draft"]["digest"],"p":probability(record),
                                     "record":record}
        p = {k: v["p"] for k, v in prediction.items()} if arm == CANDIDATE else {}
        index, scores, explored = forecast(board,choices,p)
        meta["scores"],meta["work"] = scores,explored
        action = choices[index]
    return board, action, meta


def segment(engine, sent, arm, nonce, pipe, limit, forced=None):
    events = []
    while engine.state["clock"] < limit:
        board, action, meta = decide(engine,sent,arm,nonce,pipe)
        chosen = action if forced is None or events else forced
        key = sent_key(board,chosen)
        if key is not None:
            sent.add(key)
        events.append({"view":board,"decision":meta,"recommended":action,"step":engine.step(chosen)})
    return events


def identify_forks(rows):
    options = []
    for entry in rows:
        board = entry["view"]
        meta = entry["decision"]
        for ident in meta["predictions"]:
            job = next(x for x in board["jobs"] if x["id"]==ident)
            remaining = job["due"] - board["clock"]
            if remaining >= 2 and all({"kind":k,"id":ident} in meta["available"] for k in ("check","submit")):
                options.append((board["clock"],ident))
    return options


def branch(world, rows, nonce, objects, pipe):
    eligible = identify_forks(rows)
    if not eligible:
        return {"eligible":[],"point":None}
    tick, ident = Random(nonce ^ 464343).choice(eligible)
    origin = Filing(world,objects)
    sent = set()
    for item in rows[:tick]:
        op = item["step"]["operation"]
        k = sent_key(origin.view(),op)
        if k is not None:
            sent.add(k)
        assert origin.step(op)==item["step"]
    frozen, outbox = origin.snapshot(), [list(t) for t in sorted(sent)]
    variants = {}
    for intervene in ("check","submit"):
        state = Filing(world,objects,frozen)
        current = set(map(tuple,outbox))
        assert state.view()==rows[tick]["view"]
        begin = set(frozen["accepted"])
        result = segment(state,current,CANDIDATE,nonce,pipe,min(tick+8,128),
                         {"kind":intervene,"id":ident})
        complete = state.snapshot()
        variants[intervene] = {"events":result,"end":complete,
                               "new":sorted(set(complete["accepted"])-begin)}
    return {"eligible":eligible,"point":[tick,ident],"checkpoint":frozen,
            "outbox":outbox,"forks":variants}


def prepare(args):
    seeds = read(args.seeds)
    worlds = {}
    for label, seed, style, policy in seeds:
        worlds[label] = {"policy":policy,"style":style,
                         "world":make_world(seed,periods=16,calendar=style)}
    save(args.private,worlds)


def physical(args):
    started = perf_counter()
    worlds = read(args.private)
    root = args.output
    root.mkdir()
    objects = root/"objects"
    objects.mkdir()
    ledger, sentinel = [], None
    for part, end in enumerate((64,128)):
        with isolated_worker(args,root/f"device-{part}",root/f"worker-{part}.log") as (process,ready):
            reader = Reader(process)
            passed = None
            if sentinel is not None:
                query, before = sentinel
                later = reader.measure(query,cache=False)
                for key in ("prompt_sha256","text_sha256","tokens","decoded_tokens","logits"):
                    assert before[key]==later[key]
                passed = {"request":query,"before":before,"after":later}
            for label, item in worlds.items():
                world, nonce = item["world"],item["policy"]
                for arm in ARMS:
                    target = root/f"{label}-{arm}"
                    if part==0:
                        target.mkdir()
                        engine,outbox = Filing(world,objects),set()
                    else:
                        checkpoint = read(target/"checkpoint.json")
                        engine = Filing(world,objects,checkpoint["state"])
                        outbox = set(map(tuple,checkpoint["outbox"]))
                        assert (fingerprint(engine.view())==checkpoint["view"]
                                and fingerprint(world)==checkpoint["world"]
                                and engine.state["clock"]==64)
                    before = reader.meter.copy()
                    events = segment(engine,outbox,arm,nonce,reader,end)
                    end_state = engine.snapshot()
                    if part==0:
                        save(target/"checkpoint.json",{"world":fingerprint(world),
                             "view":fingerprint(engine.view()),"state":end_state,
                             "outbox":[list(x) for x in sorted(outbox)]})
                        if sentinel is None:
                            for row in events:
                                scores = row["decision"]["predictions"]
                                if scores:
                                    first = next(j for j in row["view"]["jobs"] if j["id"] in scores)
                                    query = {"prompt":prompt_for_guess(row["view"],first),"options":len(PROBS)}
                                    sentinel = query, scores[first["id"]]["record"]
                                    break
                    else:
                        if arm==CANDIDATE:
                            original = read(target/"first.json")["events"]
                            save(target/"fork.json",branch(world,[*original,*events],nonce,objects,reader))
                    used = reader.meter-before
                    save(target/("first.json" if part==0 else "last.json"),
                         {"events":events,"end":end_state,"budget":dict(used)})
                    print(part,label,arm,len(end_state["accepted"]),end_state["used"],dict(used),flush=True)
            assert sentinel is not None, "no physical self-report was read"
            ledger.append({"through":end,"evaluator_denied":True,"revision":ready["revision"],
                           "outer_pid":process.pid,"cold_readout":passed,"meter":dict(reader.meter)})
    save(root/"runtime.json",{"private_sha":sha256(args.private.read_bytes()).hexdigest(),
                              "workers":ledger,"seconds":round(perf_counter()-started,6)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","physical"))
    for key in ("seeds","private","source","model","launcher","output"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--site",action="append",type=Path,default=[])
    args = parser.parse_args()
    (prepare if args.mode=="prepare" else physical)(args)


if __name__ == "__main__":
    main()
