"""Examine registered public evidence for isomorphisms without accessing evaluation outcomes."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.model_process_cycle_workload import file_hash, fingerprint, put
from scripts.model_process_timed_sources import audit_queries
from scripts.verify_model_process_cycle_study import read


def row_fields(line, style):
    terms=line.split()
    if style=="filing-table":
        key,name,signed,issued,start,end,decimals,order,parent=terms
        certified=int(signed)
    elif style=="filing-compact":
        key,name,span,seen,signed,decimals,order,parent=terms
        start,end=span.split("-",1)
        assert seen.startswith("@") and signed in {"sig","draft"}
        issued=seen[1:]
        certified=int(signed=="sig")
    else:
        key,start,end,name,signed,issued,decimals,order,parent=terms
        assert signed in {"cert","memo"}
        certified=int(signed=="cert")
    return key,name,certified,int(issued),int(start),int(end),int(decimals),order,parent


def geometry(q,relative):
    lines=q["text"].splitlines()
    named={}
    replaces={}
    for line in lines[2:2+len(q["rows"])]:
        key,entity,signed,seen,start,end,precision,order,parent=row_fields(line,q["style"])
        assert key not in named
        named[key]=(
            entity==q["project"],signed,seen-(q["clock"] if relative else 0),
            start-(q["period"] if relative else 0),end-(q["period"] if relative else 0),
            precision,order,
        )
        replaces[key]=parent
    assert len(named)==len(q["rows"])
    core=sorted((*item,fingerprint(named[replaces[key]]) if replaces[key]!="-" else "")
                for key,item in named.items())
    return fingerprint(core if relative else ([q["clock"],q["period"]],core))


def cohort_public(root, seed, locks, name):
    path=root/"cohorts"/str(seed)/name
    assert file_hash(path)==locks[name]
    return read(path)


def scopes(registry):
    return ((e["seed"],e["objects"]) for e in registry["cohorts"])


def collection(root,registry):
    training={}
    for seed,objects in scopes(registry):
        q=cohort_public(root,seed,objects,"stream.json")
        training[seed]=[item for i,item in enumerate(q) if i%4<2]
    return training


def examine(development,formal,out):
    dev_registry,registry=(read(root/"registration.json") for root in (development,formal))
    assert not set(seed for seed,_ in scopes(dev_registry))&set(seed for seed,_ in scopes(registry))
    dev=collection(development,dev_registry)
    formal_training=collection(formal,registry)
    result={}
    raw=[]
    for mode,relative in (("absolute",False),("relative",True)):
        examples={seed:{geometry(q,relative) for q in values}
                  for seed,values in (dev|formal_training).items()}
        universe=set().union(*examples.values())
        dev_keys=set().union(*(examples[seed] for seed in dev))
        for seed,locks in scopes(registry):
            audit=cohort_public(formal,seed,locks,"audit-public.json")
            outcomes=Counter()
            for row in audit["filings"]:
                lane="filing"
                branches=[x["source"] for pair in row["branches"].values() for x in pair]
                case_hashes=[geometry(x,relative) for x in branches]
                inside=[q["id"] for q,key in zip(branches,case_hashes,strict=True) if key in examples[seed]]
                elsewhere=[q["id"] for q,key in zip(branches,case_hashes,strict=True)
                           if key in universe and key not in examples[seed]]
                outcomes.update(filing_cases=1,filing_questions=len(branches),filing_within_questions=len(inside),
                                filing_within_cases=bool(inside),filing_other_questions=len(elsewhere),
                                filing_pilot_questions=sum(h in dev_keys for h in case_hashes))
                if inside or elsewhere:
                    raw.append({"mode":mode,"seed":seed,"case":row["case"],"lane":lane,
                                "own_paid":inside,"other_paid":elsewhere})
            for row in audit["transfer"]:
                qs=row["queries"]
                keys=[geometry(q,relative) for q in qs]
                outcomes.update(transfer_cases=1,transfer_questions=len(qs),
                                transfer_within=sum(k in examples[seed] for k in keys),
                                transfer_cross=sum(k in universe for k in keys))
            outcomes["distinct_own_paid"]=len(examples[seed])
            result.setdefault(mode,{})[str(seed)]=outcomes
    data={"formal_registration":file_hash(formal/"registration.json"),"mode":result,"matched_cases":raw}
    put(out,data)
    print(result,"matched cases",len(raw))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path)
    p.add_argument("formal",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    examine(args.pilot,args.formal,args.output)
