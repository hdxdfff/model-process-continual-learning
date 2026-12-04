"""Plan only with visible filing obligations, legal time, and estimated compliance."""

from __future__ import annotations

from collections import namedtuple
from functools import lru_cache
from math import isfinite

from scripts.autonomy_dual_project_world import canonical, pair
from scripts.run_autonomy_dual_project import best_rule
from scripts.run_autonomy_dual_project_action_interventions import AUTHORITY, DUPLICATE, notices, rules_for


CHECK_COST = .025
Job = namedtuple("Job", ("due", "options", "draft", "known"))


def credible_drafts(board, choices, sent):
    available = {j["id"] for j in board["jobs"] if j["draft"] and not j["pending"]
                 and not any(n["scope"] == "current" for n in j["notices"])
                 and len({pair(n["rule"]) for n in j["notices"]}) == 2
                 and (j["id"], j["draft"]["digest"]) not in sent
                 and {"kind":"check","id":j["id"]} in choices}
    return [j for j in board["jobs"] if j["id"] in available]


def usable(board, legal, sent):
    issues = notices(board, legal, sent)
    jobs = {j["id"]:j for j in board["jobs"]}
    effective = rules_for(board)
    actions = []
    for action, reasons in zip(legal, issues, strict=True):
        kind, ident = action["kind"], action.get("id")
        if kind == "wait":
            actions.append(action)
            continue
        job = jobs[ident]
        if job["pending"] or kind=="status" or DUPLICATE in reasons or AUTHORITY in reasons:
            continue
        if kind=="check" and ident in effective:
            continue
        # The only early notice is the scope for the previous period.
        if ident not in effective and all(n["scope"]=="previous" for n in job["notices"]):
            continue
        if kind=="draft" and not board["clock"]<job["due"]:
            continue
        if kind=="check" and board["clock"]>=job["due"]:
            continue
        actions.append(action)
    return actions


def expedited(board, available):
    """Earliest due, with known correct filings and necessary verification."""
    now = board["clock"]
    for job in sorted(board["jobs"], key=lambda row:(row["due"],row["id"])):
        ident = job["id"]
        preferred = best_rule(job)
        corrected = {"kind":"draft","id":ident,"rule":preferred["rule"]}
        wanted = []
        if job["draft"] is None:
            wanted.append(corrected)
        else:
            checked = {"kind":"check","id":ident}
            if preferred["scope"]!="current" and now+2<=job["due"]:
                wanted.append(checked)
            wanted.extend((corrected,{"kind":"submit","id":ident}))
        for candidate in wanted:
            if candidate in available:
                return candidate
    return {"kind":"wait"}


def forecast(board, available, probability, *, check_cost=CHECK_COST):
    """Exact search on the current public queue, with no future notices supplied."""
    effective = rules_for(board)
    actionable = {a["id"] for a in available if a["kind"]!="wait"}
    jobs = sorted([j for j in board["jobs"] if j["id"] in actionable],key=lambda j:j["id"])
    now, cash = board["clock"], board["budget"]
    initial, odds = [], []
    for j in jobs:
        items = {pair(n["rule"]):n["rule"] for n in j["notices"]}
        known = effective.get(j["id"])
        if known is not None:
            items = {pair(known):known}
        keys = tuple(sorted(items))
        current_draft = pair(j["draft"]["rule"]) if j["draft"] is not None else None
        initial.append(Job(j["due"],keys,current_draft,int(len(keys)==1)))
        chance = probability.get(j["id"],.5)
        assert isfinite(chance) and 0. <= chance <= 1.
        if len(keys)==1:
            dist = (1.,)
        elif current_draft not in keys:
            dist = (.5,.5)
        else:
            dist = tuple(chance if k==current_draft else 1.-chance for k in keys)
        odds.append(dict(zip(keys,dist,strict=True)))

    def replace(active,i,value):
        return (*active[:i],value,*active[i+1:])

    @lru_cache(maxsize=None)
    def value(clock, remaining, active):
        if not any(x is not None and x.due>=clock for x in active):
            return 0.
        answers = [value(clock+1,remaining,active)]
        for i, x in enumerate(active):
            if x is None or clock>x.due:
                continue
            remainder = replace(active,i,None)
            if x.draft in x.options:
                reward = 1. if x.known else odds[i][x.draft]
                answers.append(reward+value(clock+1,remaining,remainder))
            if clock<x.due:
                for k in x.options:
                    if k!=x.draft:
                        answers.append(value(clock+1,remaining,replace(active,i,x._replace(draft=k))))
                if remaining and not x.known and x.draft is not None:
                    verified = sum(odds[i][k]*value(clock+1,remaining-1,replace(active,i,x._replace(options=(k,),known=1)))
                                   for k in x.options)
                    answers.append(verified-check_cost)
        return max(answers)

    active = tuple(initial)
    positions = {j["id"]:i for i,j in enumerate(jobs)}
    scores = []
    for action in available:
        kind = action["kind"]
        if kind=="wait":
            score = value(now+1,cash,active)
        else:
            i = positions[action["id"]]
            task = active[i]
            if kind=="check":
                score = sum(odds[i][k]*value(now+1,cash-1,replace(active,i,task._replace(options=(k,),known=1)))
                            for k in task.options)-check_cost
            elif kind=="draft":
                score = value(now+1,cash,replace(active,i,task._replace(draft=pair(action["rule"]))))
            else:
                assert task.draft in task.options
                score = (1. if task.known else odds[i][task.draft])+value(now+1,cash,replace(active,i,None))
        scores.append(round(score,12))
    rank = {"submit":0,"check":1,"draft":2,"wait":3}
    selected = min(range(len(available)),key=lambda i:(-scores[i],rank[available[i]["kind"]],
                                                       canonical(available[i])))
    return selected,scores,value.cache_info().misses
