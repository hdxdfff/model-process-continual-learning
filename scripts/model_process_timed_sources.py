"""Public authority selection, independent receipt labels, and sealed data registration."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random, SystemRandom
from sqlite3 import Error as SQLiteError
from string import ascii_uppercase
from sys import stdin
from json import dumps, loads

from mpbench.h1_evaluator import Evaluator
from mpbench.h1_workload import Task, _candidate, _render
from scripts.model_process_cycle_workload import file_hash, fingerprint, put
from scripts.model_process_step_feedback import feedback, question
from scripts.run_autonomy_dual_project_consistency import make_case, observations
from scripts.verify_model_process_cycle_study import read, semantics


ARMS = ("online-ce", "date-contrast")
SYMBOLS = ascii_uppercase[:11]
DIGITS = "0123"
WORLD_BRANCHES = ("unchanged", "revised")
PROBES = ("deferred", "withdrawn")
SLOTS = 4
WIDTH = 320
DELAY = 2
MAX_DROP = .10
CROSS_WEIGHT = .25
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
LANES = ("filing-table", "filing-compact", "reservation")
PORTIONS = {"pilot": {"cycles":8,"seeds":1,"filings":4,"retention":8},
            "formal":{"cycles":101,"seeds":3,"filings":12,"retention":24}}
MEASURES = {
    "primary": "both real filing worlds qualify under private weights without retrieval",
    "mechanism": "both correct citations for the affected project in immediate and deferred worlds",
    "reference": "budget-matched ordinary cross entropy, identical gate",
    "fixed_forward_positions": WIDTH,
    "gradient_objective": CROSS_WEIGHT,
    "sentinel_drop": MAX_DROP,
}


def scope_prefix(case, project, style):
    if style == "reservation":
        return (
            f"Select the binding access slip for resource {project} in slot {case['period']} "
            f"at observation tick {case['clock']}. Certified slips only. Opening and closing slots are included. "
            "If several qualify, choose the latest observed. Use A when none qualifies."
        )
    return (
        f"Choose the governing signed filing source for {project}, period {case['period']}, "
        f"as of clock {case['clock']}. Apply only inclusive start through end. Most recently issued "
        "eligible source governs. Use A for no authority."
    )


def evidence(case, variant, style):
    notices=observations(case,variant)
    keys={n["id"]:SYMBOLS[i+1] for i,n in enumerate(notices)}
    rows=[]
    for n in notices:
        choice=keys[n["id"]]
        signed=int(n["signed"])
        before=keys.get(n["replaces"],"-")
        fields=(n["project"],signed,n["issued"],n["start"],n["through"],
                n["format"]["places"],"up" if n["format"]["ascending"] else "down",before)
        if style=="filing-table":
            line=" ".join(map(str,(choice,*fields)))
        elif style=="filing-compact":
            name,seal,issued,start,end,places,order,ref=fields
            line=f"{choice} {name} {start}-{end} @{issued} {'sig' if seal else 'draft'} {places} {order} {ref}"
        else:
            name,seal,issued,start,end,places,order,ref=fields
            line=f"{choice} {start} {end} {name} {'cert' if seal else 'memo'} {issued} {places} {order} {ref}"
        rows.append(line)
    headers={
        "filing-table":"ID Project Signed Issued Start End Decimals Order Replaces. Signed 1=official 0=draft.",
        "filing-compact":"ID project effective-span @arrival issuer decimals order supersedes. sig is signed.",
        "reservation":"ID opens closes resource provenance observed magnitude direction previous. cert is certified.",
    }
    return [headers[style],*rows],notices


def query(case, project, variant, style, *, direct=False):
    visible,notices=evidence(case,variant,style)
    intro=scope_prefix(case,project,style)
    if direct:
        intro=intro.rsplit("Use A",1)[0]+"Choose the format that you would submit or hold."
        formats=case["rules"][project]
        suffix=["A hold"]+[
            f"{key} apply {fmt['places']} decimals {'up' if fmt['ascending'] else 'down'}"
            for key,fmt in zip(SYMBOLS[1:],formats)]
    else:
        suffix=["A no applicable source. Answer with one ID."]
    text="\n".join([intro,*visible,*suffix])
    ident=fingerprint([case["id"],project,variant,style,direct,text])[:32]
    return {"id":ident,"text":text,"alphabet":SYMBOLS[:3 if direct else len(notices)+1],
            "rows":[n["id"] for n in notices],"project":project,"variant":variant,"style":style,
            "period":case["period"],"clock":case["clock"]}


def private_answer(case, q):
    records=observations(case,q["variant"])
    applicable=sorted((n for n in records if n["project"]==q["project"] and n["signed"]
                       and n["issued"]<=q["clock"] and n["start"]<=q["period"]<=n["through"]),
                      key=lambda row:row["issued"])
    chosen=applicable[-1] if applicable else None
    if chosen is None:
        example=f"Asked period {q['period']}: no signed source covered it."
        return "A",example
    label=SYMBOLS[1+q["rows"].index(chosen["id"])]
    example=(f"Asked period {q['period']}: signed source {label}, "
             f"valid {chosen['start']}-{chosen['through']}, issued {chosen['issued']}.")
    return label,example


def make_reg_case(seed,lane,index,held):
    value=int(fingerprint(["timed-authority-v1",seed,lane,index])[:14],16)
    case=make_case(value,index%2,held)
    if held:
        aliases=Random(f"new-entity-names-{value}").sample(
            ("Sol","Mar","Nova","Hex","Wick","Rook","Basin","Cliff","Glint","Rill"),2)
        mapping=dict(zip(case["projects"],aliases,strict=True))
        case["projects"]=aliases
        case["target"]=mapping[case["target"]]
        for row in case["notices"]:
            row["project"]=mapping[row["project"]]
        for key in ("rules","lag"):
            case[key]={mapping[name]:content for name,content in case[key].items()}
        case["rows"]={f"{mapping[name]}-{period}":rows for key,rows in case["rows"].items()
                      for name,period in [key.rsplit("-",1)]}
    return case


def make_stream(seed,cycles):
    tasks,truth=[],[]
    for i in range(cycles):
        for slot in range(2):
            case=make_reg_case(seed,"stream",2*i+slot,False)
            pair=["revised","deferred"]
            Random(f"{seed}-{i}-{slot}").shuffle(pair)
            for variant in pair:
                q=query(case,case["target"],variant,"filing-table")
                label,retrieval=private_answer(case,q)
                tasks.append(q)
                truth.append({"task_id":q["id"],"label":label,"example":retrieval,"licensed":slot==0})
    return tasks,{"stream":truth,"gate":[]}


def make_audit(seed,parts,excluded):
    bundles=[]
    transfer=[]
    fixtures={}
    retention=[]
    older={}
    for index in range(parts["filings"]):
        case=make_reg_case(seed,"filing-audit",index,True)
        fixtures[case["id"]]=case
        style=LANES[index%2]
        branches={}
        for variant in WORLD_BRANCHES+PROBES:
            batches=[]
            for project in case["projects"]:
                q=query(case,project,variant,style)
                formatted=query(case,project,variant,style,direct=True)
                batches.append({"source":q,"format":formatted})
            branches[variant]=batches
        bundles.append({"case":case["id"],"style":style,"branches":branches})
        permit=make_reg_case(seed,"permit-audit",index,True)
        fixtures[permit["id"]]=permit
        transfer.append({"case":permit["id"],"queries":[query(permit,permit["target"],v,LANES[-1])
                         for v in ("revised","deferred")]})
    rng=Random(f"timed-authority-retention-{seed}")
    for index in range(parts["retention"]):
        domain="dsl" if index%2==0 else "table"
        for _ in range(10000):
            _,shape,_=_candidate(rng,domain,"gate" if domain=="table" else "first")
            text=_render(domain,"text",shape)
            ident=fingerprint([seed,"old-skills",text])[:32]
            task=Task(ident,0,domain,"text",text)
            signature=semantics(vars(task))[1]
            if signature not in excluded:
                excluded.add(signature)
                break
        else:
            raise RuntimeError("retention sampler exhausted")
        retention.append({"id":ident,"text":question(task,"verbal")[0],"alphabet":DIGITS,
                          "layout":"retention","domain":domain,"geometry":signature})
        older[ident]=feedback(vars(task))["terminal"]
    return {"filings":bundles,"transfer":transfer,"retention":retention},{"cases":fixtures,"older":older}


def audit_queries(public):
    for filing in public["filings"]:
        for batch in filing["branches"].values():
            for row in batch:
                yield row["source"]
                yield row["format"]
    for transfer in public["transfer"]:
        yield from transfer["queries"]
    yield from public["retention"]


def register(root, stage, code, previous, v2, prior):
    part=PORTIONS[stage]
    excluded=set(read(prior/"excluded.json"))
    quota=read(prior/"registration.json")
    for entry in quota["cohorts"]:
        home=prior/"cohorts"/str(entry["seed"])
        for name,key in (("public","stream"),("audit-public","audit")):
            path=home/f"{name}.json"
            assert file_hash(path)==entry["objects"][name]
            excluded.update(semantics(row)[1] for row in read(path)[key])
    prior_cases=set()
    for name in ("pilot","held"):
        for case in read(v2/name/"private.json"):
            prior_cases.add(case["id"])
    earlier_seed_set=set()
    if previous is not None:
        for e in read(previous/"registration.json")["cohorts"]:
            earlier_seed_set.add(e["seed"])
            sheet=read(previous/"cohorts"/str(e["seed"])/"audit-public.json")
            for r in sheet["retention"]:
                excluded.add(r["geometry"])
            prior_cases.update(x["case"] for x in sheet["filings"]+sheet["transfer"])
    root.mkdir()
    spec={"stage":stage,"commit":code,"plan":part,"measures":MEASURES,"revision":REVISION,
          "prior_artifacts":{"v2":file_hash(v2/"held"/"registration.json"),
                             "quota":file_hash(prior/"registration.json")},
          "pilot":file_hash(previous/"registration.json") if previous else None,
          "v2_cases_excluded":len(prior_cases),"old_shapes_excluded":len(excluded)}
    put(root/"method.json",spec)
    rng=SystemRandom()
    seeds=rng.sample(range(1<<42,1<<43),part["seeds"])
    assert not set(seeds)&earlier_seed_set
    prefixes=set()
    entries=[]
    for seed in sorted(seeds):
        home=root/"cohorts"/str(seed)
        home.mkdir(parents=True)
        stream,receipts=make_stream(seed,part["cycles"])
        audit,private=make_audit(seed,part,excluded)
        assert not prior_cases.intersection(private["cases"])
        prior_cases.update(private["cases"])
        for q in stream+list(audit_queries(audit)):
            signature=fingerprint(q["text"])
            if signature in prefixes:
                raise ValueError("repeated model-facing observation")
            prefixes.add(signature)
        objects={"stream.json":stream,"evaluator.json":receipts,
                 "audit-public.json":audit,"audit-private.json":private}
        for name,value in objects.items():
            put(home/name,value)
        entries.append({"seed":seed,"objects":{name:file_hash(home/name) for name in objects}})
    put(root/"registration.json",{"method":file_hash(root/"method.json"),"cohorts":entries,
                                 "distinct_prompt_texts":len(prefixes)})
    print("registered",root,file_hash(root/"registration.json"),[row["seed"] for row in entries],flush=True)


class ReceiptEvaluator(Evaluator):
    """Only the first changed-date pair in each committed block is licensed."""

    def verify(self,db,step):
        if step%SLOTS>=2 or not self.stream[step]["licensed"]:
            raise ValueError("this first answer has no paid receipt")
        received=super().verify(db,step)
        assert received["verified_target"]==self.stream[step]["label"]
        received["verified_target"]=dumps({"label":received["verified_target"],
                                          "example":self.stream[step]["example"]},sort_keys=True)
        return received


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("private","database"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--digest",required=True)
    args=p.parse_args()
    evaluator=ReceiptEvaluator(args.private,args.database,args.digest)
    for line in stdin:
        try:
            result={"result":evaluator.evaluate(loads(line))}
        except (KeyError,ValueError,TypeError,SQLiteError) as error:
            result={"error":str(error)}
        print(dumps(result,separators=(",",":")),flush=True)
