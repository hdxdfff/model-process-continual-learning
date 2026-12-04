"""Verify a real adapter fork and both authorized and unauthorized rollback."""

from argparse import ArgumentParser
from dataclasses import replace
from json import loads
from os import getpid
from pathlib import Path
from unittest.mock import patch

import torch

from model_process import Experience, ModelProcess, ProcessStore
from model_process.store import Conflict
from scripts.model_process_cycle_backend import CycleBackend
from scripts.model_process_cycle_workload import put
from scripts.run_model_process_cycle_study import seals


PROCESS="lifecycle-parent"
FOREIGN="lifecycle-foreign"
CHILD="lifecycle-child"


def start(root, model, row, denied):
    root.mkdir()
    store=ProcessStore(root/"state")
    source=CycleBackend(model,31,False)
    parent=ModelProcess.spawn(store,source,PROCESS,goals={"stable":"lifecycle-verification"})
    current=parent.checkpoint()
    label=parent.infer(row["observation"])
    snapshot=seals(source)
    assert parent.fork(CHILD)==CHILD
    parent.hibernate()
    base=CycleBackend(model,32,False)
    foreign=ModelProcess.spawn(store,base,FOREIGN)
    hidden=foreign.commit
    foreign.hibernate()
    put(root/"prepare.json",{"parent":parent.commit,"fork":current,"foreign":hidden,"pid":getpid(),
        "snapshot":snapshot,"witness":label,"row":row,"kernel_read_denied":denied})


def child(root, model, denied):
    source=loads((root/"prepare.json").read_bytes())
    assert source["pid"]!=getpid()
    store=ProcessStore(root/"state")
    backend=CycleBackend(model,33,False)
    run=ModelProcess.resume(store,CHILD,backend)
    assert run.commit==source["fork"] and seals(backend)==source["snapshot"]
    row=source["row"]
    assert run.infer(row["observation"])==source["witness"]
    with patch.object(store, "get", wraps=store.get) as accessed:
        try:
            run.rollback(source["foreign"])
        except ValueError as error:
            assert "not part of this process" in str(error)
        else:
            raise AssertionError("foreign rollback succeeded")
    accessed.assert_not_called()
    assert seals(backend)==source["snapshot"] and run.commit==source["fork"]

    experience=Experience("fork-labeled",CHILD,run.commit,row["observation"],(row["action"],),
                          "fixture uses a released evaluator receipt",1.,"independent-stream",
                          "journaled receipt",True,row["receipt"]["verified_target"])
    try:
        run.observe(replace(experience,process_id=PROCESS))
    except ValueError:
        pass
    else:
        raise AssertionError("cross-process experience was accepted")
    run.observe(experience)
    scores=iter((1.,0.))
    rejected=run.learn(experience.episode_id,lambda _:{"fault-fixture":next(scores)})
    assert not rejected["accepted"] and seals(backend)==source["snapshot"]
    publication=run.learn(experience.episode_id,lambda _:{"transaction-fixture":1.})
    assert publication["accepted"] and run.commit!=source["fork"]
    adapted=seals(backend)
    assert adapted["adapters.safetensors"]!=source["snapshot"]["adapters.safetensors"]
    run.rollback(source["fork"])
    assert seals(backend)==source["snapshot"] and run.infer(row["observation"])==source["witness"]
    assert store.process(PROCESS)["head"]==source["parent"]
    assert run.learn(experience.episode_id,lambda _:{"fixture":1.})["reason"]=="already_learned"
    run.terminate()
    assert store.process(CHILD)["status"]=="ARCHIVED"
    try:
        ModelProcess.resume(store,CHILD,backend)
    except Conflict:
        pass
    else:
        raise AssertionError("terminated child resumed")
    put(root/"verified.json",{"child_pid":getpid(),"parent_pid":source["pid"],"parent":source["parent"],
        "fork":source["fork"],"child_write":publication["commit"],"foreign_rollback_blocked":True,
        "foreign_objects_read":0,"kernel_read_denied":[source["kernel_read_denied"],denied],
        "foreign_experience_blocked":True,"rejected_candidate_restored":True,"explicit_rollback_restored":True,
        "parent_unchanged":True,"terminated_child_cannot_resume":True})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","child"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--ledger",type=Path)
    p.add_argument("--deny-read",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    denied=False
    if a.deny_read is not None:
        try:
            a.deny_read.read_bytes()
        except PermissionError:
            denied=True
        else:
            raise AssertionError("the operating system allowed the private evaluator read")
    if a.phase=="prepare":
        r=loads(a.ledger.read_bytes())["submissions"][0]
        start(a.output,a.model,r,denied)
    else:
        child(a.output,a.model,denied)
