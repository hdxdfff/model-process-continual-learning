"""DOCX filing with an independently checked model-authored finding."""

from collections import namedtuple
from functools import cache
from math import isfinite

from scripts.autonomy_dual_project_world import Filing, actual_content, canonical, pair, render, report_cells
from scripts.run_autonomy_dual_project_action_interventions import DUPLICATE, notices, rules_for


WAIT = {"kind":"wait"}
CHECK_PRICE = .025
Job = namedtuple("Job", ("due", "rules", "draft_rule", "verified_content"))


def filing_paragraphs(job, finding):
    return [*job["problem"]["question"].splitlines(), f"Finding value {finding}"]


class AuthoredFiling(Filing):
    def __init__(self, world, objects, choices, checkpoint=None, *, read_only=False):
        super().__init__(world,objects,checkpoint,read_only=read_only)
        self.choices=choices
        assert set(self.jobs)==set(choices)

    def draft_bytes(self, job, rule):
        ident=job["id"]
        receipt=self.state["checks"].get(ident)
        if receipt is not None:
            assert receipt["visible"]<=self.state["clock"]
        finding=self.choices[ident] if receipt is None else receipt["finding"]
        assert finding in "0123" and len(finding)==1
        return render(job,rule,paragraphs=filing_paragraphs(job,finding)), {"finding":finding}

    def audit_receipt(self, job, now):
        return super().audit_receipt(job,now) | {"finding":job["finding"]}

    def approves(self, job, content):
        lines,table=report_cells(job,job["required"])
        return actual_content(content)==(lines+filing_paragraphs(job,job["finding"]),table)

    def offered(self, view):
        actions=super().offered(view)
        for job in view["jobs"]:
            checked=next((row for row in reversed(job["notices"]) if "finding" in row),None)
            draft=job["draft"]
            if checked is not None and draft is not None and draft["finding"]!=checked["finding"]:
                assert list(actions).count(WAIT)==1
                actions.insert(-1,{"kind":"draft","id":job["id"],"rule":draft["rule"]})
        return actions


def available(board, legal, sent):
    current=rules_for(board)
    reasons=notices(board,legal,sent)
    by_id={job["id"]:job for job in board["jobs"]}
    actions=[]
    for action,trace in zip(legal,reasons,strict=True):
        kind=action["kind"]
        if kind=="wait":
            actions.append(action)
            continue
        job=by_id[action["id"]]
        if job["pending"] or kind=="status" or DUPLICATE in trace:
            continue
        if job["id"] not in current and all(row["scope"]=="previous" for row in job["notices"]):
            continue
        if trace or (kind in ("draft","check") and board["clock"]>=job["due"]):
            continue
        actions.append(action)
    return actions


def forecast(board, actions, chances, *, future_values=None):
    """Use current public state and an optional development-only future budget table."""
    if future_values is not None:
        assert len(future_values)==board["budget"]+1 and all(isfinite(score) for score in future_values)
    current=rules_for(board)
    actionable={action["id"] for action in actions if action["kind"]!="wait"}
    jobs=sorted((job for job in board["jobs"] if job["id"] in actionable),key=lambda j:j["id"])
    guesses,states=[],[]
    for job in jobs:
        ident=job["id"]
        rules=tuple(sorted({pair(current[ident])} if ident in current else {pair(row["rule"]) for row in job["notices"]}))
        assert 1<=len(rules)<=2
        draft=job["draft"]
        verified=next((row["finding"] for row in job["notices"] if "finding" in row),None)
        fit=None if verified is None else (draft is not None and draft["finding"]==verified)
        states.append(Job(job["due"],rules,None if draft is None else pair(draft["rule"]),fit))
        quality=chances[ident]
        assert isfinite(quality) and 0<=quality<=1
        guesses.append(quality)
    def substitute(active, i, job):
        return active[:i]+(job,)+active[i+1:]

    def result(kind, time, budget, active, position=None, rule=None):
        if kind=="wait":
            return value(time+1,budget,active)
        job=active[position]
        q=guesses[position] if job.verified_content is None else float(job.verified_content)
        if kind=="submit":
            return q/len(job.rules)+value(time+1,budget,substitute(active,position,None))
        if kind=="draft":
            reset=True if job.verified_content is not None else None
            new=job._replace(draft_rule=rule,verified_content=reset)
            return value(time+1,budget,substitute(active,position,new))
        assert kind=="check"
        return sum(probability*value(time+1,budget-1,substitute(
            active,position,job._replace(rules=(spec,),verified_content=passed)))
            for spec in job.rules for probability,passed in ((q,True),(1-q,False)) if probability>0
        )/len(job.rules)-CHECK_PRICE

    @cache
    def value(now, budget, active):
        if not any(job is not None and now<=job.due for job in active):
            return 0. if future_values is None else future_values[budget]
        best=result("wait",now,budget,active)
        for i,job in enumerate(active):
            if job is None or now>job.due:
                continue
            if job.draft_rule in job.rules:
                best=max(best,result("submit",now,budget,active,i))
            if now>=job.due:
                continue
            for rule in job.rules:
                if job.draft_rule!=rule or job.verified_content is False:
                    best=max(best,result("draft",now,budget,active,i,rule))
            if job.draft_rule is not None and budget and job.verified_content is None:
                best=max(best,result("check",now,budget,active,i))
        return best

    state=tuple(states)
    index={job["id"]:i for i,job in enumerate(jobs)}
    scores=[]
    for action in actions:
        kind=action["kind"]
        scores.append(round(result(kind,board["clock"],board["budget"],state,index.get(action.get("id")),
                                   pair(action["rule"]) if kind=="draft" else None),12))
    value.cache_clear()
    priority={"submit":0,"check":1,"draft":2,"wait":3}
    ordinal=min(range(len(actions)),key=lambda i:(-scores[i],priority[actions[i]["kind"]],canonical(actions[i])))
    return actions[ordinal], scores
