"""Round-trip the public views and attest that rendering preserves every question."""

from argparse import ArgumentParser
from ast import Add, BinOp, Constant, Mult, Sub, parse
from collections import Counter
from operator import add, mul, sub
from pathlib import Path
from re import fullmatch

from mpbench.h1_workload import Task
from scripts.audit_model_process_semantic_transfer import inputs, near_answer, public_parts, verbal
from scripts.model_process_cycle_workload import file_hash, put
from scripts.verify_model_process_cycle_study import read, semantics


def expression(node):
    if isinstance(node,Constant) and type(node.value) is int:
        return node.value, []
    assert isinstance(node,BinOp) and isinstance(node.right,Constant) and type(node.right.value) is int
    operator={Add:"ADD",Sub:"SUB",Mult:"MUL"}[type(node.op)]
    number, steps = expression(node.left)
    return number, [*steps,[operator,node.right.value]]


def normalized(row):
    task=Task(**row)
    output=verbal(task)
    *lines, question=output.splitlines()
    if task.domain=="dsl":
        head, = lines
        match=fullmatch(r"Evaluate this expression in integers: (.+)\.",head)
        assert match is not None
        assert question=="What is the nonnegative remainder when the result is divided by 4?"
        result, operations=expression(parse(match[1],mode="eval").body)
        orig, steps = public_parts(task)
        assert orig==result and operations==[list(r) for r in steps]
        for operation,n in operations:
            result={"ADD":add,"SUB":sub,"MUL":mul}[operation](result,n)
        return result%4
    check=fullmatch(
        r"Among rows with key (equal to|greater than or equal to) (\d+), select the (largest|smallest) value\. "
        r"If no row matches, use zero\. What is the nonnegative remainder of that value when divided by 4\?",
        question,
    )
    assert check
    comparator,key,operation=check.groups()
    rows=[]
    for index,line in enumerate(lines,1):
        match=fullmatch(r"Row (\d+): key (\d+), value (\d+)\.",line)
        assert match and int(match[1])==index
        rows.append([int(match[2]),int(match[3])])
    equality=comparator=="equal to"
    selector=("MAX" if operation=="largest" else "MIN","EQ" if equality else "GE",int(key))
    assert list(selector)+[rows]==public_parts(task)
    active=[v for k,v in rows if (k==int(key) if equality else k>=int(key))]
    return (max(active,default=0) if operation=="largest" else min(active,default=0))%4


def visible_table(row):
    *lines, rule, tail = row["normalized"].splitlines()
    assert tail=="What is its value?"
    assert ("largest" in rule)==row["largest"]
    assert ("For a tie" in rule)==(row["family"]==0)
    decoded=[]
    for line in lines:
        match=fullmatch(r"Team ([VN]), area ([YZ]), rank (\d+), tie (\d+), value (\d+)\.",line)
        assert match
        team,area,rank,tie,value=match.groups()
        decoded.append({"team":team,"area":area,"rank":int(rank),"tie":int(tie),"value":int(value)})
    assert decoded==row["rows"]
    digit=near_answer(decoded,row["family"],row["largest"])
    assert 0<=digit<4


def verify(root):
    _, registration=inputs(root)
    counts=Counter()
    for row in registration["cohorts"]:
        path=root/"cohorts"/str(row["seed"])/"public.json"
        assert file_hash(path)==row["public"]
        sheet=read(path)
        for item in sheet["far"]:
            assert normalized(item)==semantics(item)[0]
            counts[(item["domain"],item["protocol"])]+=1
        for item in sheet["near"]:
            visible_table(item)
            counts[("near",str(item["family"]))]+=1
    groups={f"{domain}/{source}":n for (domain,source),n in sorted(counts.items())}
    assert groups=={"dsl/json":192,"dsl/text":192,"near/0":96,"near/1":96,"table/json":96,"table/text":96}
    return {"registration":file_hash(root/"registration.json"),"counts":groups,
            "truth_file_used":False,"preserved_questions":sum(counts.values())}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    proof=verify(args.study)
    put(args.output,proof)
    print(proof,flush=True)


if __name__=="__main__":
    main()
