#!/usr/bin/env python3
"""Train matched hard- and soft-target Qwen controls from paired legal development outcomes."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import numpy as np

from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_delayed_skill_return import run, world
from scripts.run_autonomy_long_term_distillation import descriptor
from scripts.run_autonomy_physical_controller_distillation import grammar, physical
from scripts.run_autonomy_predictive_budget import future_guidance, plan
from scripts.run_autonomy_strong_policy_residual import current_values, inspect
from scripts.run_targeted_table_development import backend
from scripts.run_targeted_table_schedule import read, sha
from scripts.train_h1_audit_histories import save_json

FIT=range(106711,106719)
NEW=(106731,106732,106733)
ARMS=("frozen","hard-control","soft-control","guarded-soft","short-strong","balanced-strong")
FILES=("scripts/run_autonomy_physical_reward_distribution.py","docs/autonomy-physical-reward-distribution.md",
       "scripts/run_autonomy_delayed_skill_return.py","scripts/run_autonomy_strong_policy_residual.py",
       "scripts/run_autonomy_physical_controller_distillation.py","scripts/run_autonomy_predictive_budget.py")


def support_features(near,far):
    rows=[]
    cost=0
    for seed in FIT:
        traces,scores,measured=inspect(near,far,world(seed,8))
        grouped={}
        for value,score in zip(traces,scores,strict=True):
            key=tuple(value[:42])
            index=int(value[42:52].argmax())
            ref=int(value[52:62].argmax())
            group=grouped.setdefault(key,(ref,{}))
            group[1][index]=float(score)
        for feature,(control,choices) in grouped.items():
            options=np.full(10,-np.inf)
            for a,r in choices.items():
                options[a]=r
            truth=(int(np.argmax(options)) if options.max()>0 else control)
            rows.append({"traits":list(feature),"options":[float(v) if np.isfinite(v) else None for v in options],
                         "prior":control,"hard":truth,"source_seed":seed})
        cost+=measured
        print(seed,len(grouped),"legal paired development decisions",flush=True)
    rng=np.random.default_rng(106710)
    selected={}
    for action in range(10):
        candidates=[i for i,row in enumerate(rows) if row["hard"]==action]
        for idx in rng.permutation(candidates)[:24]:
            selected[int(idx)]=rows[int(idx)]
    models=list(selected.values())
    if not models or any(row["options"][row["hard"]] is None for row in models):
        raise ValueError("an inadmissible development target")
    return {"real_program_rollout_tasks":cost,"cases":models}


def learn(net,rows,codes,mode):
    import torch

    balanced = np.random.default_rng(106710)
    optimizer=net.fast_optimizer
    account=[]
    for epoch in range(2):
        order=balanced.permutation(len(rows))
        for first in range(0,len(order),12):
            batch=order[first:first+12]
            optimizer.zero_grad(set_to_none=True)
            length=0
            losses=[]
            for index in batch:
                row=rows[index]
                logits,n,_=physical(net,row["traits"],codes)
                if mode=="hard-control":
                    loss=-logits.log_softmax(0)[row["hard"]]
                else:
                    gains=torch.tensor([-40. if v is None else v for v in row["options"]],device=net.device)
                    posterior=(gains/1.20).softmax(0)
                    loss=-(posterior*logits.log_softmax(0)).sum()
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite physical controller gradient")
                (loss/len(batch)).backward()
                length+=n
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_([param for group in optimizer.param_groups for param in group["params"]],1.)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            account.append({"steps":1,"backwards":len(batch),"tokens":length,"mean_loss":sum(losses)/len(batch)})
        print(mode,epoch+1,"real training pass",flush=True)
    return account


def session(near,far,net,formats,arm):
    import torch

    collected={}
    for seed in NEW:
        evidence=[]
        settings=(0.,.06) if arm=="short-strong" else (.6,.12)
        prior="balanced" if arm=="balanced-strong" else "short"
        def control(clock,weights,used,workload):
            rule=plan(near,far,settings,prior,clock,weights,used,workload)
            if arm.endswith("-strong"):
                return rule
            desc=descriptor(clock,weights,used,workload)
            with torch.inference_mode():
                logits,n,stamp=physical(net,desc,formats)
            rank=logits.cpu().numpy()
            if arm=="guarded-soft":
                utility=current_values(near,clock,weights)
                order=np.argsort(-utility,kind="stable")[:3]
                fence={0,9,*map(int,order),9 if rule is None else rule}
                reference=9 if rule is None else rule
                preferred=max(sorted(fence),key=lambda k:rank[k])
                selected=preferred if rank[preferred]-rank[reference]>.35 else reference
            else:
                selected=int(rank.argmax())
            evidence.append({"clock":clock,"budget_before":used,"true_forward":rank.tolist(),
                             "tokens":n,"prompt":stamp,"action":selected})
            return None if selected==9 else selected
        actual=run(world(seed,20),"phase-rule",(.35,.25,.17),policy=control)
        collected[str(seed)]={**actual,"ledger":evidence}
        print(arm,seed,actual["correct"],actual["paid"],flush=True)
    return collected


def pilot(folder,model):
    import torch

    if model.resolve().name!=QWEN2:
        raise ValueError("physical rank comparison requires original pinned backbone")
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("freeze causal labels and physical methods before development")
    folder.mkdir(parents=True,exist_ok=True)
    method=folder/"method.json"
    contract={"source":{f:sha(Path(f).read_bytes()) for f in FILES},
              "development":list(FIT),"comparison":list(NEW),"arms":list(ARMS),"model":QWEN2}
    if method.exists() and read(method)!=contract:
        raise ValueError("frozen model, cohorts or source changed")
    if not method.exists():
        save_json(method,contract)
    now,far=future_guidance()
    sampler=folder/"development.json"
    if not sampler.exists():
        save_json(sampler,support_features(now,far))
    rows=read(sampler)["cases"]
    torch.manual_seed(106710)
    net=backend(model)
    format_id=grammar(net)
    initial=net.snapshot()
    trials={}
    for mode in ARMS:
        current=folder/f"{mode}.json"
        if mode in ("hard-control","soft-control"):
            meter=folder/f"train-{mode}.json"
            persisted=folder/f"{mode}-weights"
            if not meter.exists():
                net.restore(initial)
                stats=learn(net,rows,format_id,mode)
                persisted.mkdir(exist_ok=True)
                payload=net.snapshot()
                for name,data in payload.items():
                    path=persisted/name
                    partial=path.with_suffix(path.suffix+".partial")
                    partial.write_bytes(data)
                    partial.replace(path)
                save_json(meter,{"steps":stats,"digest":{k:sha(v) for k,v in payload.items()}})
            expected=read(meter)["digest"]
            cached={key:(persisted/key).read_bytes() for key in expected}
            if {k:sha(v) for k,v in cached.items()}!=expected:
                raise ValueError("physical controller snapshot mismatch")
            net.restore(cached)
        if not current.exists():
            save_json(current,session(now,far,net,format_id,mode))
        trials[mode]=read(current)
    net.unload()
    summary={arm:{k:sum(row[k] for row in batch.values()) for k in ("correct","old","paid")}
             for arm,batch in trials.items()}
    save_json(folder/"result.json",{"phase":"paired-development-physical-action-training","summary":summary})
    print(summary,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--folder",type=Path,required=True)
    args=cli.parse_args()
    pilot(args.folder,args.model)


if __name__=="__main__":
    main()
