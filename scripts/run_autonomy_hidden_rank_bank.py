"""Run the physical twelve-slot rank adapter in 500-task development histories."""

from argparse import ArgumentParser
from contextlib import contextmanager
from os import pathsep
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import PIPE, Popen, check_output
from time import monotonic

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import vote
from scripts.autonomy_composed_hidden_bank import FEATURES, SLOTS, WIDTH
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, example, independent_answer, make_world, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, WINDOWS, drift, fit, support
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_scoped_ordinal import Driver, NUMERICAL, scope
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "hidden-rank-bank-receipt-refresh-development-v1"
ARMS = ("certificates-only", "fixed-refresh", "random-refresh", "learned-refresh")
CANDIDATE = ARMS[-1]
COUNT = 6
STEPS = EPOCHS * PERIOD
MID = STEPS // 2
RANGE = (3_978_000_000, 3_979_000_000)
PARAMETERS = 57_616
MAX_FIT_ERROR = 2e-5
ZERO = [[0.] * FEATURES for _ in range(WIDTH)]
FILES = (
    "scripts/run_autonomy_hidden_rank_bank.py", "scripts/autonomy_composed_hidden_bank.py",
    "scripts/autonomy_composed_refresh_schedule.py", "scripts/audit_autonomy_scoped_readout_gap.py",
    "scripts/run_autonomy_composed_scoped_ordinal.py", "scripts/autonomy_composed_rank.py",
    "scripts/autonomy_holdout_boundary.c", "docs/autonomy-hidden-rank-bank.md",
)


def prepare(root, previous, parent):
    assert not check_output(["git","status","--porcelain","--",*FILES], text=True).strip()
    root.mkdir()
    profile = fit(previous)
    durable(root/"fit.json", profile)
    method = {"name": NAME, "source": check_output(["git","rev-parse","HEAD"], text=True).strip(),
              "files": {name: sha(Path(name)) for name in FILES}, "base": read(parent/"method.json")["base"],
              "parameters": PARAMETERS, "pu": sha(parent/"input.json"), "price": read(previous/"method.json")["price"],
              "tasks": STEPS, "periods": EPOCHS, "mid": MID, "histories": COUNT, "slots": SLOTS, "particles": WIDTH,
              "arms": [*ARMS,*NUMERICAL], "cutoff": profile["chosen"], "windows": WINDOWS, "fixed": FIXED,
              "threshold": TARGET, "bootstrap": 668329209}
    durable(root/"method.json", method)
    seeds = draw_history_keys(RANGE, COUNT)
    durable(root/"draw.json", {"seeds": seeds, "errors": {str(s): 16*(i%3) for i,s in enumerate(seeds)}, "nonce":token_hex(24)})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json", {f:sha(root/f) for f in ("method.json","draw.json","fit.json")})
    print("Frozen twenty-period development protocol", sha(root/"input.json"), "refresh cutoff", method["cutoff"], flush=True)


def inputs(root):
    assert all(sha(root/f)==h for f,h in read(root/"input.json").items())
    cfg, draw = (read(root/f) for f in ("method.json","draw.json"))
    assert cfg["name"] == NAME and cfg["cutoff"] == read(root/"fit.json")["chosen"]
    assert cfg["arms"] == [*ARMS,*NUMERICAL] and cfg["parameters"] == PARAMETERS
    assert cfg["tasks"] == STEPS and cfg["periods"] == EPOCHS and cfg["mid"] == MID
    assert len(set(draw["seeds"])) == COUNT and sorted(draw["errors"].values()) == [0,0,16,16,32,32]
    assert all(sha(Path(f))==h for f,h in cfg["files"].items())
    return cfg, draw


def binding(draw, seed):
    world, truth = make_world(seed,draw["nonce"],draw["errors"][str(seed)])
    return world,truth,set(truth["flipped"])


def answer_with_support(card, points):
    _,_,_,rows,codes,ties = example(card)
    return vote(rows,ties,codes,np.asarray(points))


class FullDriver(Driver):
    def __init__(self, seed, arm, world, truth, faults, recipe, invoke):
        super().__init__(seed,arm,world,truth,faults,recipe,invoke)
        self.physical = arm in ARMS
        self.slots = [None] * SLOTS
        self.milestones = [None] * EPOCHS
        self.write_windows = set()
        self.write_timing = ()

    def call(self, command, **values):
        request = values | {"op": command}
        response = self.invoke(request)
        self.rpcs.append([request, response])
        self.peak = max(self.peak, response["peak"])
        return response["reply"]

    def start(self, epoch, card):
        super().start(epoch, card)
        self.write_windows.clear()
        if self.arm == "random-refresh":
            rng = Random(f"hidden-rank-refresh:{self.seed}:{epoch}")
            self.write_timing = tuple(rng.randint(a,b) for a,b in WINDOWS)
        else:
            self.write_timing = FIXED

    def train(self, clock, evidence, points, **fields):
        release = self.call("fit",support=points.tolist())
        assert release["max_error"] <= MAX_FIT_ERROR
        self.coefficients[self.active] = release["support"]
        self.events.append({"clock": clock, "write": evidence, "support_sha": stamp(points.tolist()),
                            "prediction_sha": stamp(release["support"]), "error": release["max_error"]} | fields)

    def buy(self, clock):
        cards = self.world["offer"][str(clock)]
        menu = [example(q) for q in cards]
        if self.arm == "fixed":
            pick = clock//2 % len(menu)
        elif self.arm == "random":
            pick = Random(f"routed-ordinal-cert:{self.seed}:{clock}").randrange(len(menu))
        else:
            pick = int(first_passage(self.learner,menu,clock)[1:,-2].argmin())
        label = independent_answer(cards[pick], self.truth)
        self.learner.certify_raw(menu[pick],label)
        self.certificates += 1
        self.cost += 1
        if self.physical:
            self.train(clock, "certificate", support(self.learner), paid=pick,
                       card=stamp(cards[pick]), verdict=label)
        return pick, label

    def refresh(self, clock):
        if not self.physical or self.arm == ARMS[0]:
            return
        offset = clock % PERIOD
        for window, (low,high) in enumerate(WINDOWS):
            if not low <= offset <= high or window in self.write_windows:
                continue
            fresh = support(self.learner)
            change = drift(np.asarray(self.coefficients[self.active]),fresh)
            if self.arm == CANDIDATE:
                eligible = change >= self.recipe["cutoff"] or offset == high
            else:
                eligible = offset == self.write_timing[window]
            if eligible:
                self.train(clock,"ordinary",fresh,window=window,disagreement=change,forced=offset==high)
                self.write_windows.add(window)

    def prediction(self, card, closed=False):
        if card["date"] < 0:
            return independent_answer(card,None), "dsl"
        key = scope(card)
        if self.physical and key in self.coefficients and (closed or key!=self.active or self.certificates):
            return answer_with_support(card, self.coefficients[key]), "parameters"
        if self.physical and closed:
            return answer_with_support(card, ZERO), "erased-fallback"
        return self.learner.predict(example(card)), "numeric"

    def release(self, clock, panel):
        if self.physical:
            assert len(self.write_windows) == (0 if self.arm==ARMS[0] else len(WINDOWS))
            expected = self.epoch % SLOTS
            retired = self.slots[expected]
            result = self.call("commit", slot=expected)
            assert result["evicted"] == retired
            if retired is not None:
                del self.coefficients[retired]
            self.slots[expected] = self.active
            assert result["slots"] == self.slots and result["support"] == self.coefficients[self.active]
            self.events.append({"clock":clock, "scope":self.active, "slot":expected, "evicted":retired,
                                "published_sha":stamp(result["support"])})
        self.released[str(self.epoch)] = panel
        self.learner.publish()
        self.active = None

    def step(self, clock):
        card = self.world["tasks"][clock]
        epoch, offset = divmod(clock,PERIOD)
        if offset == 0:
            self.cost = 0
        received = self.pending.pop(clock, None)
        if received is not None:
            self.learner.observe(clock-DELAY, received)
            self.cost += 1
        if offset == 0:
            self.start(epoch,card)
            self.cost = int(received is not None)
        option, ticket = self.buy(clock) if offset in CLOCK else (None,None)
        self.refresh(clock)
        answer, route = self.prediction(card)
        correct = independent_answer(card,self.truth)
        matched = answer if card["date"] < 0 else self.learner.predict(example(card))
        self.learner.store(clock,example(card) if card["date"]>=0 else None,answer)
        self.pending[clock+DELAY] = (answer==correct) ^ (clock in self.faults)
        level = self.panel(epoch)
        if level >= TARGET and self.milestones[epoch] is None:
            self.milestones[epoch] = [clock,self.cost]
        self.rows.append([clock,answer,correct,received,option,ticket,level,route,matched])
        if offset == PERIOD - 1:
            self.release(clock,level)


def run_part(cfg, draw, seed, arm, invoke, part, previous=None):
    run = FullDriver(seed,arm,*binding(draw,seed),cfg,invoke)
    if part == 0:
        start, end = 0, MID
        assert run.call("reset") is True
    else:
        start, end = MID, STEPS
        run.restore(previous["state"])
        assert run.call("restore",name=f"{seed}-{arm}-{start}") == run.coefficients
    for clock in range(start,end):
        run.step(clock)
    state = run.checkpoint()
    weights = run.call("save", name=f"{seed}-{arm}-{end}")
    actual = run.call("audit",erase=False)
    assert actual == run.coefficients
    exhausted = run.call("audit",erase=True)
    assert exhausted == dict.fromkeys(actual,ZERO)
    panel = [run.panel(e,closed=True) for e in range(end//PERIOD)]
    return {"seed":seed,"arm":arm,"part":part,"rows":run.rows,"events":run.events,"rpcs":run.rpcs,
            "state":state,"weights":weights,"panel":panel,"peak":run.peak}


def numeric_run(cfg, draw, seed, arm):
    run = FullDriver(seed,arm,*binding(draw,seed),cfg,None)
    for clock in range(STEPS):
        run.step(clock)
    return {"rows":run.rows,"milestones":run.milestones}


@contextmanager
def device(args, index, cfg):
    weights = args.root/"weights"
    local = args.root/f"worker-{index}"
    local.mkdir()
    blocked = [args.root/f for f in ("draw.json","method.json","fit.json")]
    roots = [args.source,args.model.parent.parent,*args.site,*(Path(p) for p in
             ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    assert all(not any(p.is_relative_to(r) for r in (*roots,local,weights)) for p in blocked)
    cmd = ["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",str(args.launcher),
           *(f"r:{p}" for p in roots),f"w:{local}",f"{'r' if index==2 else 'w'}:{weights}",
           "w:/dev/dxg","w:/dev/null","--","/usr/bin/python3","-S","-B","-m",
           "scripts.autonomy_composed_hidden_bank","--model",str(args.model),"--checkpoints",str(weights)]
    for path in blocked:
        cmd.extend(("--deny",str(path)))
    env = {"PATH":"/usr/bin:/bin","HOME":str(local),"TMPDIR":str(local),"PYTHONUNBUFFERED":"1",
           "PYTHONPATH":pathsep.join(map(str,(args.source/"src",args.source,*args.site))),
           "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
           "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    with (args.root/f"worker-{index}.log").open("x") as logfile, Popen(
        cmd, cwd=args.source, env=env, stdin=PIPE, stdout=PIPE, stderr=logfile, text=True,
    ) as proc:
        try:
            info = receive(proc.stdout)
            assert info == {"base":cfg["base"],"parameters":PARAMETERS,"denied":len(blocked)}
            def rpc(packet):
                send(proc.stdin,packet)
                return receive(proc.stdout)
            yield {"pid":proc.pid,"info":info},rpc
            send(proc.stdin,{})
            assert proc.wait(timeout=30) == 0
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def capture(args):
    cfg, draw = inputs(args.root)
    (args.root/"weights").mkdir()
    processes = []
    started = monotonic()
    for part in (0,1):
        with device(args,part,cfg) as (meta, call):
            processes.append(meta)
            for seed in draw["seeds"]:
                for arm in ARMS:
                    previous = load_gzip(args.root/f"run-{seed}-{arm}-0.json.gz") if part else None
                    record = run_part(cfg,draw,seed,arm,call,part,previous)
                    save_gzip(args.root/f"run-{seed}-{arm}-{part}.json.gz",record)
                print(f"Completed half {part} seed {seed}",flush=True)
    restored = {}
    with device(args,2,cfg) as (meta,call):
        processes.append(meta)
        for seed in draw["seeds"]:
            restored[str(seed)] = {}
            for arm in ARMS:
                final = load_gzip(args.root/f"run-{seed}-{arm}-1.json.gz")
                reply = call({"op":"restore","name":f"{seed}-{arm}-{STEPS}"})
                assert reply["reply"]==final["state"]["readout"]
                restored[str(seed)][arm] = reply
            print("Verified final cold GPU readout",seed,flush=True)
    durable(args.root/"devices.json",{"processes":processes,"restored":restored,"seconds":round(monotonic()-started,6)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","capture"))
    parser.add_argument("root",type=lambda p:Path(p).resolve())
    for name in ("previous","parent","model","source","launcher"):
        parser.add_argument("--"+name,type=lambda p:Path(p).resolve())
    parser.add_argument("--site",action="append",default=[],type=lambda p:Path(p).resolve())
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root,args.previous,args.parent)
    else:
        capture(args)
