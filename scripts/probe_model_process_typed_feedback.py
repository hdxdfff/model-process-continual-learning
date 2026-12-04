"""Run a metered first integration of numeric feedback, paired publish and rollback."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from model_process import Experience, ModelProcess, ProcessStore
from mpbench.h1_workload import LABELS, Task
from scripts.audit_model_process_semantic_transfer import DIGITS, TARGET, render
from scripts.audit_model_process_delayed_task_interface import authorized_binding
from scripts.model_process_cycle_workload import file_hash, fingerprint, put, seal_reads
from scripts.verify_model_process_cycle_study import read, semantics


STEPS = 12
ARMS = ("retained", "published")
VERSION = "typed-verified-numeric-feedback-pilot-v1"


def source(previous, seed):
    cohort = previous/"cohorts"/str(seed)
    entry, = (row for row in read(previous/"registration.json")["cohorts"] if row["seed"] == seed)
    folder = previous/"runs"/str(seed)/"anchored"
    ledger = read(folder/"ledger.json")["submissions"]
    audit = read(previous/"ledger-audit.json")
    assert audit["registration"] == file_hash(previous/"registration.json")
    expected = audit["histories"][str(seed)]["anchored"]["ledger_sha256"]
    assert file_hash(folder/"state"/"metadata.sqlite") == expected
    for name in ("public","audit-public"):
        assert file_hash(cohort/f"{name}.json") == entry["objects"][name]
    stream = read(cohort/"public.json")["stream"]
    tasks = read(cohort/"audit-public.json")["audit"]
    code = authorized_binding(stream,ledger)
    cells = []
    for cycle in range(STEPS):
        index = cycle*5+1
        task, event = stream[index],ledger[index]
        certificate = event["receipt"]["verified_target"]
        assert certificate in LABELS
        assert event["task_id"] == task["task_id"] and event["release_clock"] <= (cycle+1)*5
        digit, = (r for r,label in code[task["protocol"]].items() if label == certificate)
        cells.append({"task":task,"target":digit,"released":event["release_clock"],"evidence":fingerprint(event)})
    return cohort, cells, tasks


def engine(snapshot, seed):
    import torch
    from torch.nn import functional as F
    from mpbench.h1_qwen import H1Backend
    from scripts.probe_factorial_bottleneck import get_backend
    from model_process import BaseRef
    from model_process.neural import base_fingerprint

    class NumericBackend(H1Backend):
        def __init__(self, core, identity):
            super().__init__(core.model,core.tokenizer,identity)
            ids = [self.tokenizer.encode(i,add_special_tokens=False) for i in DIGITS]
            assert all(len(i)==1 for i in ids) and len({i[0] for i in ids})==4
            self.digits = torch.tensor([i[0] for i in ids],device=self.device)

        def numeric_logits(self, observation):
            sequence=self.tokenizer.encode(observation,add_special_tokens=False)
            assert 0<len(sequence)<=320
            ids=torch.tensor([sequence],device=self.device)
            logits=self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0,-1].float()
            return logits.index_select(0,self.digits),len(sequence)

        def infer(self, observation):
            with torch.inference_mode():
                logits,_=self.numeric_logits(observation)
                return [round(x,9) for x in logits.softmax(0).cpu().tolist()]

        def update_fast(self, examples, steps):
            sample, = examples
            assert steps==1 and sample.target in DIGITS
            fit=self.fast_optimizer
            fit.zero_grad(set_to_none=True)
            try:
                logits,count=self.numeric_logits(sample.prompt)
                target=torch.tensor([DIGITS.index(sample.target)],device=self.device)
                loss=F.cross_entropy(logits.unsqueeze(0),target)
                assert torch.isfinite(loss)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(
                    [p for group in fit.param_groups for p in group["params"]],1.,error_if_nonfinite=True)
                fit.step()
                return {"loss":float(loss.detach().cpu()),"gradient":float(norm.detach().cpu()),
                        "inputs":count,"forward_sequences":1,"backward_sequences":1}
            finally:
                fit.zero_grad(set_to_none=True)

    assert snapshot.resolve().name==TARGET
    torch.manual_seed(seed)
    core=get_backend(snapshot)
    return NumericBackend(core,BaseRef("Qwen/Qwen3.5-2B",TARGET,base_fingerprint(core.model)))


def digest_state(net):
    return {key:sha256(value).hexdigest() for key,value in net.snapshot().items()}


def run(root, previous, model, seed):
    import torch

    old, arrivals, held = source(previous,seed)
    blocked = seal_reads((old/"evaluator.json",old/"audit-private.json"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    net = engine(model,seed)
    st = ProcessStore(root/"state")
    parent = ModelProcess.spawn(st,net,"typed-parent",goals={"experiment": VERSION})
    original = parent.commit
    baseline = digest_state(net)
    children = {arm:parent.fork("typed-"+arm) for arm in ARMS}
    public = [net.prompt(text)+"Value: " for _,text in render(held,"far_verbal")]
    initial = [parent.infer(text) for text in public]
    results = {}
    for arm, identity in children.items():
        process = ModelProcess.resume(st,identity,net)
        state_at_spawn = process.commit
        assert digest_state(net)==baseline
        history = []
        for item in arrivals:
            task = item["task"]
            _, text = render([task],"far_verbal")[0]
            prompt = net.prompt(text)+"Value: "
            obs = Experience(task["task_id"],identity,process.commit,prompt,(), "previously released digit",
                             1.0,"sealed reference ledger",item["evidence"],True,item["target"])
            process.observe(obs)
            previous_digest = digest_state(net)
            evaluations = []
            def judge(_):
                evaluations.append(len(evaluations))
                return {"engineering_publication":-float(arm=="retained" and len(evaluations)==2)}
            result = process.learn(obs.episode_id,judge,max_drop=0.)
            assert evaluations==[0,1] and result["accepted"]==(arm=="published")
            after = digest_state(net)
            if arm=="retained":
                assert previous_digest==after==baseline
            else:
                assert previous_digest["adapters.safetensors"]!=after["adapters.safetensors"]
            history.append({"id":obs.episode_id,"release_clock":item["released"],"head":process.commit,
                            "accepted":result["accepted"],"metrics":result["metrics"]})
        selected = [process.infer(text) for text in public]
        anchored_before_rollback = process.commit
        process.rollback(state_at_spawn)
        assert digest_state(net)==baseline
        assert [process.infer(text) for text in public]==initial
        results[arm]={"updates":history,"predictions":selected,"pre_rollback_head":anchored_before_rollback,
                      "rollback_head":process.commit,"restored_all":True}
    assert results["retained"]["predictions"]==initial
    assert results["retained"]["updates"][0]["metrics"]==results["published"]["updates"][0]["metrics"]
    assert st.process(parent.process_id)["head"]==original
    assert ModelProcess.resume(st,parent.process_id,net).commit==original and digest_state(net)==baseline
    put(root/"capture.json",{"source":file_hash(previous/"registration.json"),
        "guarded":blocked,"seed":seed,"registered_batches":fingerprint(arrivals),"baseline":baseline,
        "held_public":file_hash(old/"audit-public.json"),"arms":results,"initial":initial,
        "base":net.base_ref.to_dict(),"parent_identity":parent.process_id,"parent_head":original,
        "revision":check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "max_cuda_bytes":torch.cuda.max_memory_allocated(),"engineering":True})


def score(root, previous, seed):
    old, arrivals, _ = source(previous,seed)
    tape = read(root/"capture.json")
    assert tape["guarded"]==["audit-private.json","evaluator.json"]
    assert tape["registered_batches"]==fingerprint(arrivals)
    assert tape["held_public"]==file_hash(old/"audit-public.json")
    held = read(old/"audit-public.json")["audit"]
    expected=[semantics(row)[0] for row in held]
    result={}
    for name,logs in tape["arms"].items():
        assert logs["restored_all"] and len(logs["updates"])==STEPS
        for update, reference in zip(logs["updates"],arrivals,strict=True):
            assert update["id"]==reference["task"]["task_id"] and update["release_clock"]==reference["released"]
            assert update["metrics"]["backward_sequences"]==1 and update["metrics"]["gradient"]>0
        probabilities=logs["predictions"]
        count=sum(max(range(4),key=p.__getitem__)==y for p,y in zip(probabilities,expected,strict=True))
        result[name]={"correct":count,"n":len(held),"backwards":STEPS,
                      "updates":sum(x["accepted"] for x in logs["updates"]),
                      "tokens":sum(x["metrics"]["inputs"] for x in logs["updates"])}
    assert result["retained"]["tokens"]==result["published"]["tokens"]
    put(root/"score.json",{"capture":file_hash(root/"capture.json"),"engineering":True,"arms":result})
    print(result,flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("run","score"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--model",type=Path)
    args=p.parse_args()
    if args.phase=="run":
        run(args.study,args.previous,args.model,args.seed)
    else:
        score(args.study,args.previous,args.seed)


if __name__=="__main__":
    main()
