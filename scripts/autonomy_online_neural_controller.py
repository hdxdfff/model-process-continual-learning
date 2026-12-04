"""Bounded real Qwen learning and retention driven by purchased verifier facts."""
from __future__ import annotations


import numpy as np

from scripts.run_autonomy_delayed_skill_return import CODE,OPS
from scripts.run_autonomy_predictive_budget import future_guidance,plan
from scripts.run_autonomy_support_identity import PurchaseControl
from scripts.run_targeted_table_schedule import read,sha

FAST_SLOTS=(9,17,23)
MERGE_SLOTS=(48,98)
LIMITS={"fast_updates":4,"slow_trials":2,"training_examples":8,"prompt_limit":240}
DIGITS=tuple(map(str,range(CODE)))


def affine(raw):
    start=int(raw[0])
    delta=[int((raw[1<<(OPS-1-j)]-start)%CODE) for j in range(OPS)]
    projected=(start+sum((((np.arange(len(raw))>>(OPS-1-j))&1)*coef)
                         for j,coef in enumerate(delta)))%CODE
    if not np.array_equal(projected,raw):
        raise ValueError("expected a declared affine program")
    return start,delta


def fact_text(period,kind,field,style):
    if kind=="code":
        phrases=(f"Binding period {period}. Report its encoding offset modulo 7.",
                 f"Which value is the active label shift in window {period}? Give the residue 0 to 6.",
                 f"For environment epoch {period}, output the verified codec displacement.",
                 f"In window {period}, label = (canonical value + offset) mod 7. Give the offset.",
                 f"Canonical and emitted codes differ by what residue in calibration period {period}?")
    else:
        phrases=(f"Semantics period {period}. Report the binary setting of primitive {field}.",
                 f"Give the current bit for operation {field} in window {period}.",
                 f"Under epoch {period}, which of 0 and 1 is correct for state bit {field}?",
                 f"Evaluate primitive {field} alone in environment window {period}.",
                 f"At period {period}, state bit {field} takes what integer value?")
    return phrases[style]+" Reply with only one number."


def task_text(clock,raw):
    offset,coefficients=affine(raw)
    phase=clock//25+1
    valid=[f"{k}*b{n+1}" for n,k in enumerate(coefficients) if k]
    if (phase-1)%2:
        return f"Window {phase}. Reduce {offset} + {' + '.join(valid)} modulo seven. Apply that window's primitive bits. Give the canonical value before encoding."
    return f"Using the primitive bits in epoch {phase}, give canonical residue for ({offset} + {' + '.join(valid)}) mod 7. Do not apply the label shift."


def snapshot_hash(blobs):
    return {name:sha(blob) for name,blob in blobs.items()}


class OnlineActor:
    def __init__(self,net,choice,adapter,saved=None):
        import torch

        from scripts.run_autonomy_physical_controller_distillation import grammar

        self.net=net
        self.choice=choice
        self.buy=PurchaseControl("physical-both")
        self.near,self.far=future_guidance()
        self.alignment=grammar(net)
        tokens=[net.tokenizer.encode(x,add_special_tokens=False) for x in DIGITS]
        if any(len(x)!=1 for x in tokens) or len({x[0] for x in tokens})!=len(tokens):
            raise ValueError("seven distinct answer tokens are required")
        self.allowed=torch.tensor([one[0] for one in tokens],device=net.device)
        initial=read(adapter/"train-soft-control.json")["digest"]
        blobs={k:(adapter/"soft-control-weights"/k).read_bytes() for k in initial}
        if snapshot_hash(blobs)!=initial:
            raise ValueError("verified initial controller bytes changed")
        net.restore(blobs)
        self.initial=net.snapshot()
        self.tasks=[]
        self.supports=[]
        self.events=[]
        self.policy=[]
        self.finished_phases=set()
        self.selected=set()
        self.last_merges=[]
        self.token_bill={"decoding":0,"purchase":0,"anchor":0,"train":0,"consolidate":0,"probe":0}
        if saved:
            for k in ("tasks","supports","events","policy","token_bill","last_merges"):
                setattr(self,k,saved[k])
            self.finished_phases=set(saved["finished_phases"])
            self.selected=set(saved["selected"])
            self.buy.period=saved["purchase_period"]
            self.buy.keys=set(saved["purchased_epoch"])

    def records(self):
        return {k:getattr(self,k) for k in ("tasks","supports","events","policy","token_bill","last_merges")} | {
            "finished_phases":sorted(self.finished_phases),"selected":sorted(self.selected),
            "purchase_period":self.buy.period,"purchased_epoch":sorted(self.buy.keys)}

    def tokens(self,text):
        q=self.net.prompt(text)+"\nValue:"
        ids=self.net.tokenizer.encode(q,add_special_tokens=False)
        if not 0<len(ids)<=LIMITS["prompt_limit"]:
            raise ValueError("task exceeded the frozen prompt cap")
        return ids,sha(q.encode())

    def _model(self,ids):
        import torch

        batch=torch.tensor([ids],device=self.net.device)
        result=self.net.model(input_ids=batch,use_cache=False,logits_to_keep=1)
        return result.logits[0,-1].index_select(0,self.allowed).float()

    def values(self,text,bill):
        import torch

        ids,digest=self.tokens(text)
        with torch.inference_mode():
            pred=self._model(ids).cpu().numpy()
        self.token_bill[bill]+=len(ids)
        return pred,digest

    def acquisition(self,clock,belief,used,load):
        import torch

        from scripts.run_autonomy_long_term_distillation import descriptor
        from scripts.run_autonomy_physical_controller_distillation import physical

        plain=plan(self.near,self.far,(.6,.12),"balanced",clock,belief,used,load)
        fallback=9 if plain is None else plain
        with torch.inference_mode():
            score,n,digest=physical(self.net,descriptor(clock,belief,used,load),self.alignment)
        result=score.cpu().numpy()
        favored=max((0,9,fallback),key=lambda a:result[a])
        raw=int(favored if result[favored]-result[fallback]>.35 else fallback)
        actual=self.buy.step(clock,used,raw,fallback)
        self.policy.append({"clock":clock,"logits":result.tolist(),"raw":raw,"fallback":fallback,"chosen":actual,
                            "tokens":n,"prompt":digest})
        self.token_bill["purchase"]+=n
        return None if actual==9 else actual

    def remember(self,clock,selected,value):
        if self.supports and clock<=self.supports[-1][0]:
            raise ValueError("non-monotonic verified experience")
        lane="skill" if selected else "code"
        self.supports.append([clock,lane,selected,int(value)])

    @staticmethod
    def verbal(ticket,style):
        at,lane,field,_=ticket
        return fact_text(at//25+1,lane,field,style)

    def learn(self,receipt):
        import torch
        from torch.nn.functional import kl_div

        ids=[self.tokens(self.verbal(receipt,j))[0] for j in range(2)]
        target=receipt[-1]
        with torch.no_grad():
            teacher=[self._model(row).softmax(0).detach() for row in ids]
        optim=self.net.fast_optimizer
        optim.zero_grad(set_to_none=True)
        loss=0.
        try:
            for prompt,prior in zip(ids,teacher,strict=True):
                vals=self._model(prompt).log_softmax(0)
                item=.5*(-vals[target]+.1*kl_div(vals,prior,reduction="sum"))
                if not torch.isfinite(item):
                    raise FloatingPointError("nonfinite paid-receipt update")
                item.backward()
                loss+=float(item.detach())
            torch.nn.utils.clip_grad_norm_([p for g in optim.param_groups for p in g["params"]],1.)
            optim.step()
        finally:
            optim.zero_grad(set_to_none=True)
        count=sum(map(len,ids))
        self.token_bill["anchor"]+=count
        self.token_bill["train"]+=count+2
        return {"loss":loss,"backwards":2,"train_tokens":count+2}

    def assess(self,selected):
        result={}
        for item in selected:
            scores,digest=self.values(self.verbal(item,2),"consolidate")
            target=item[-1]
            loss=float(np.logaddexp.reduce(scores.astype(float))-scores[target])
            result[str(item[0])]={"guess":int(scores.argmax()),"loss":loss,"correct":int(scores.argmax())==target,
                                  "prompt":digest,"lane":item[1]}
        return result

    def consolidate(self,clock):
        from scripts.autonomy_candidate_updates import compact_to_slow

        trusted=[x for x in self.supports if x[0] in self.selected][-4:]
        if not trusted or self.last_merges and trusted[-1][0]<=self.last_merges[-1]:
            self.events.append({"clock":clock,"action":"retain","reason":"no-new-verified-update"})
            return
        before=self.net.snapshot()
        prior=self.assess(trusted)
        compact_to_slow(self.net)
        fresh=self.assess(trusted)
        keep=all(fresh[k]["loss"]<=p["loss"]+.05 and (not p["correct"] or fresh[k]["correct"])
                 for k,p in prior.items())
        if not keep:
            self.net.restore(before)
            if snapshot_hash(self.net.snapshot())!=snapshot_hash(before):
                raise ValueError("retention did not roll back the complete private state")
        self.last_merges.append(trusted[-1][0])
        self.events.append({"clock":clock,"action":"consolidate" if keep else "retain","attempt":True,
                            "receipts":[x[0] for x in trusted],"before":prior,"after":fresh,
                            "snapshot":snapshot_hash(self.net.snapshot())})

    def decide(self,clock,belief,raw,dist,delay):
        phase,pos=divmod(clock,25)
        if self.choice=="adaptive":
            if pos in FAST_SLOTS and phase not in self.finished_phases:
                relevant=[x for x in self.supports if x[0]//25==phase and x[0] not in self.selected]
                if relevant and len(self.finished_phases)<LIMITS["fast_updates"]:
                    item=max(relevant,key=lambda x:(x[1]=="skill",x[0]))
                    scores,digest=self.values(self.verbal(item,2),"anchor")
                    if int(scores.argmax())!=item[-1] or pos==FAST_SLOTS[-1]:
                        cost=self.learn(item)
                        self.events.append({"clock":clock,"action":"fast-update","receipt":item[0],"certificate":digest,**cost})
                        self.finished_phases.add(phase)
                        self.selected.add(item[0])
            if clock in MERGE_SLOTS:
                self.consolidate(clock)
        score,digest=self.values(task_text(clock,raw),"decoding")
        pure=np.exp(score-score.max()).astype(float)
        pure/=pure.sum()
        offsets=belief.sum(axis=0)
        proposed=sum(offsets[i]*np.roll(pure,i) for i in range(CODE))
        result=np.log(np.maximum(dist,1e-13))+.18*np.log(np.maximum(proposed,1e-13))
        ordinary=int(dist.argmax())
        actual=ordinary if dist[ordinary]>=.82 else int(result.argmax())
        self.tasks.append({"clock":clock,"baseline":ordinary,"chosen":actual,"prompt":digest,
                           "logits":score.tolist(),"base":dist.tolist()})
        return actual

    def no_retrieval(self,items):
        out=[]
        warmed=self.net.snapshot()
        for mode in ("warmed","reset"):
            if mode=="reset":
                self.net.restore(self.initial)
            guesses=[]
            for phase,lane,field,style in items:
                scores,digest=self.values(fact_text(phase,lane,field,style),"probe")
                guesses.append({"choice":int(scores.argmax()),"logits":scores.tolist(),"prompt":digest})
            out.append(guesses)
        self.net.restore(warmed)
        if snapshot_hash(self.net.snapshot())!=snapshot_hash(warmed):
            raise ValueError("private intervention did not restore the deployed state")
        return {"warmed":out[0],"reset":out[1]}
