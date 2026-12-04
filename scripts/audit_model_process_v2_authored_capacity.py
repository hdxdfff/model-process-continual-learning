"""Compute the v2 headroom with perfect self-review and finite repair time."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import cache
from itertools import product
from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.analyze_autonomy_filing_delayed_bound import period_spec, period_values
from scripts.analyze_autonomy_filing_information_bound import local_contract
from scripts.audit_autonomy_v2_global_allowance import clock_blocks, variants
from scripts.autonomy_dual_project_world import canonical, make_world, report_cells
from scripts.autonomy_v2_authored_world import AuthoredFiling, available, forecast
from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_autonomy_dual_project_action_interventions import sent_key
from scripts.run_autonomy_v2_authored_filings import interval
from scripts.verify_autonomy_v2_complementary_self_assessment import expected
from scripts.verify_model_process_cycle_study import read

CLOCKS = 128
BUDGET = 8
WIDTH = 8


def splice(cells, i, replacement):
    return cells[:i] + (replacement,) + cells[i+1:]


@cache
def authored_values(specification, correct, continuation):
    """Allow timing and candidate correctness to be known, never latent authority."""
    worlds = tuple(product(*(authority for authority, *_ in specification)))

    @cache
    def solve(tick, possible, drafts, audited, sent, budget):
        if tick == WIDTH:
            reward = sum(sent[2*i+rule] >= 0 for w in possible for i, rule in enumerate(worlds[w]))
            return reward + len(possible)*continuation[budget]

        visible = [
            i for i, (_, _, _, _, notice, _) in enumerate(specification)
            if audited & (1 << i) or (notice is not None and notice <= tick)
            or any(0 <= when <= tick for when in sent[2*i:2*i+2])
        ]
        groups = defaultdict(list)
        for w in possible:
            groups[tuple(worlds[w][i] for i in visible)].append(w)
        if len(groups)>1:
            return sum(solve(tick,tuple(group),drafts,audited,sent,budget) for group in groups.values())

        def step(drafts=drafts, audited=audited, sent=sent, budget=budget):
            return solve(tick+1,possible,drafts,audited,sent,budget)

        best = step()
        for i, (_, opened, due, proposed, notice, lag) in enumerate(specification):
            if not opened <= tick <= due:
                continue
            known = worlds[possible[0]][i] if i in visible else None
            records = sent[2*i:2*i+2]
            if known is not None and 0 <= records[known] <= tick:
                continue
            draft = drafts[i]
            checked = bool(audited & (1 << i))
            if draft >= 0 and draft % 2 and records[draft//2] < 0:
                best = max(best,step(sent=splice(sent,2*i+draft//2,tick+lag)))
            if budget and any(when>tick for when in records):
                fast = tuple(min(when,tick+1) if when>=0 else when for when in records)
                best = max(best,step(sent=sent[:2*i]+fast+sent[2*i+2:],budget=budget-1))
            if tick == due:
                continue
            rules = {0}
            if (proposed is not None and proposed<=tick) or known==1:
                rules.add(1)
            for rule in rules:
                new = 2*rule + int(correct[i] or checked)
                if new != draft:
                    best = max(best,step(drafts=splice(drafts,i,new)))
            if budget and draft >= 0 and not checked:
                best = max(best,step(audited=audited|(1<<i),budget=budget-1))
        return best

    all_worlds = tuple(range(len(worlds)))
    values = tuple(solve(0,all_worlds,(-1,-1),0,(-1,-1,-1,-1),remaining)/len(worlds)
                   for remaining in range(len(continuation)))
    solve.cache_clear()
    return values


def bound(blocks, correct):
    continuation = (0.0,) * (BUDGET+1)
    for (start,jobs), repaired in reversed(tuple(zip(blocks,correct,strict=True))):
        specification = period_spec(jobs,start,start+WIDTH,local_contract,report_cells)
        continuation = authored_values(specification,repaired,continuation)
        assert list(continuation)==sorted(continuation)
    return continuation[BUDGET]


def symbolic_block(world, start, jobs, budget, objects):
    choices = {job["id"]:job["finding"] for job in jobs}
    engine = AuthoredFiling(dict(world,jobs=jobs,clock_limit=start+WIDTH,check_limit=budget),objects,choices)
    engine.state["clock"] = start
    sent = set()
    while engine.state["clock"] < start+WIDTH:
        board = engine.view()
        menu = available(board, engine.offered(board), sent)
        action,_ = forecast(board,menu,dict.fromkeys(choices,1.0))
        token = sent_key(board,action)
        if token is not None:
            sent.add(token)
        engine.step(action)
    return len(engine.state["accepted"]), engine.state["used"]


def symbolic_expected(world, blocks, objects):
    remaining = {BUDGET:1.0}
    accepted = 0.0
    for start,jobs in blocks:
        outcomes = tuple(variants(jobs))
        moved = defaultdict(float)
        for available_budget,probability in remaining.items():
            for alternative in outcomes:
                delivered,spent = symbolic_block(world,start,alternative,available_budget,objects)
                probability_world = probability/len(outcomes)
                accepted += delivered*probability_world
                moved[available_budget-spent] += probability_world
        assert sum(moved.values())==1.0
        remaining = moved
    return accepted


def physical_witness(world, start, jobs, candidates, objects):
    """Enumerate the original DOCX engine's public-view tree for a wrong draft."""
    alternatives = tuple(variants(jobs))
    continuation = (0.0,.25)
    quota = 1
    shaped = [dict(world,jobs=option,clock_limit=start+WIDTH,check_limit=quota)
              for option in alternatives]
    endings = len(shaped)

    @cache
    def solve(nodes):
        engines = [AuthoredFiling(shaped[w],objects,candidates,loads(state)) for w,state in nodes]
        if engines[0].state["clock"]==start+WIDTH:
            return sum(len(e.state["accepted"])+continuation[quota-e.state["used"]] for e in engines)
        groups = defaultdict(list)
        for node,engine in zip(nodes,engines,strict=True):
            groups[canonical(engine.view())].append(node)
        if len(groups)>1:
            return sum(solve(tuple(group)) for group in groups.values())
        menu = engines[0].offered(engines[0].view())
        best = 0.
        for action in menu:
            next_nodes = []
            for w,state in nodes:
                engine = AuthoredFiling(shaped[w],objects,candidates,loads(state))
                engine.step(action)
                next_nodes.append((w,canonical(engine.state)))
            best = max(best,solve(tuple(next_nodes)))
            if best == len(nodes)*(2+continuation[-1]):
                break
        return best

    starting = []
    for w,scenario in enumerate(shaped):
        engine = AuthoredFiling(scenario,objects,candidates)
        engine.state["clock"] = start
        starting.append((w,canonical(engine.state)))
    observed = solve(tuple(starting))/endings
    actual_correct = tuple(candidates[j["id"]]==j["finding"] for j in jobs)
    spec = period_spec(jobs,start,start+WIDTH,local_contract,report_cells)
    exact = authored_values(spec,actual_correct,continuation)[quota]
    assert observed==exact
    states = solve.cache_info().currsize
    solve.cache_clear()
    return {"start":start,"correct":actual_correct,"indistinguishable_worlds":endings,
            "real_engine_value":observed,"abstract_value":exact,"receipt_states":states}


def analyze(root, output):
    reg = read(root/"registration.json")
    saved = read(root/"delivery/verification.json")
    extended = reg.get("budget_valuation")
    sealed_count = dict(extended["cohorts"])["sealed"] if extended else 8
    policy = "trained-calibrated_tail" if extended else "trained-calibrated"
    assert saved["verified"] and saved["registration"]==file_hash(root/"registration.json")
    sealed = read(root/"capture-seal.json")
    assert file_hash(root/"capture-seal.json")==saved["capture"]
    assert all(file_hash(root/path)==digest for path,digest in sealed.items())
    assert file_hash(root/"public.json")==reg["public"] and file_hash(root/"evaluator.json")==reg["private"]
    public, labels = read(root/"public.json"), read(root/"evaluator.json")
    by_history = defaultdict(list)
    for i,row in enumerate(public):
        by_history[row["history"]].append(i)
    passed={row["history"]:row for row in saved["histories"]}
    forecasts={}
    for actor in reg["weights"]:
        seed=actor["seed"]
        forecasts[seed]=read(root/"capture"/str(seed)/"trained/outputs.json")["first"]
        assert len(forecasts[seed])==len(public)
    histories=[]
    witnesses={}
    with TemporaryDirectory(prefix="authored-bound-") as scratch:
        objects=Path(scratch)
        for record in labels["histories"]:
            if record["cohort"]!="sealed":
                continue
            name=record["history"]
            world=make_world(record["seed"],periods=16,calendar=record["style"])
            world["check_limit"]=BUDGET
            indices=by_history[name]
            for job,i in zip(world["jobs"],indices,strict=True):
                row=public[i]
                assert job["id"]==row["job"] and labels["expected"][row["id"]]==expected(row)
                job.update(problem=row,finding=expected(row))
            blocks=tuple(clock_blocks(world))
            perfect=bound(blocks,((True,True),)*16)
            continuation=(0.0,)*(BUDGET+1)
            for start,jobs in reversed(blocks):
                spec=period_spec(jobs,start,start+WIDTH,local_contract,report_cells)
                continuation=period_values(spec,WIDTH,continuation)
            assert continuation[BUDGET]==perfect
            symbolic=symbolic_expected(world,blocks,objects)
            actors=[]
            for managed in passed[name]["actors"]:
                seed=managed["seed"]
                probabilities=forecasts[seed]
                picks={public[i]["job"]:str(max(range(4),key=probabilities[i].__getitem__)) for i in indices}
                correct=tuple(tuple(picks[j["id"]]==j["finding"] for j in jobs) for _,jobs in blocks)
                assert sum(sum(flags) for flags in correct)==managed["first"]["trained"]
                oracle=bound(blocks,correct)
                assert oracle<=perfect+1e-9
                type_=record["style"]
                if type_ not in witnesses:
                    witness=next(((start,jobs) for (start,jobs),flags in zip(blocks,correct,strict=True)
                                  if not all(flags) and any(job["category"]=="conflict" for job in jobs)),None)
                    if witness is not None:
                        start,jobs=witness
                        w=physical_witness(world,start,jobs,{job["id"]:picks[job["id"]] for job in jobs},objects)
                        witnesses[type_]={**w,"history":name,"actor":seed}
                actors.append({"seed":seed,"correct_drafts":managed["first"]["trained"],
                               "perfect_review_bound":oracle,
                               "observed_calibrated":managed["delivery"][policy]["accepted"]})
            histories.append({"history":name,"style":record["style"],"actors":actors,"symbolic_expected":symbolic,
                              "symbolic_observed":passed[name]["symbolic"]["accepted"],"perfect_author_bound":perfect})
    assert len(histories)==sealed_count and len(witnesses)==2
    def avg(row, field):
        return sum(actor[field] for actor in row["actors"])/len(row["actors"])
    comparisons={
        "perfect_review_minus_symbolic":interval(histories,lambda row:avg(row,"perfect_review_bound")-row["symbolic_expected"],100/32),
        "perfect_author_minus_symbolic":interval(histories,lambda row:row["perfect_author_bound"]-row["symbolic_expected"],100/32),
        "perfect_author_minus_fixed_drafts":interval(histories,lambda row:row["perfect_author_bound"]-avg(row,"perfect_review_bound"),100/32),
    }
    put(output,{"verification":file_hash(root/"delivery/verification.json"),"registration":saved["registration"],
                "fixed_candidates_only":True,"clock":CLOCKS,"check_limit":BUDGET,"witnesses":witnesses,"histories":histories,
                "comparisons":comparisons,"fixed_candidate_public_brier":saved["confidence_brier"]["public"]})
    print(comparisons)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--closed-study",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    analyze(args.closed_study,args.output)
