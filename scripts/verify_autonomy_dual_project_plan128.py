"""Recompute filing outcomes from ledgers, real DOCX bytes and raw model reads."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from json import loads
from math import exp, isfinite, log
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory

from scripts.autonomy_dual_project_world import Filing, canonical, fingerprint, make_world, pair
from scripts.run_autonomy_dual_project import prompt_for_guess
from scripts.verify_autonomy_dual_project import check_document


ARMS = ("deadline", "random", "expedited", "planner-public", "planner-self")
CANDIDATE = "planner-self"
PLANNERS = ARMS[-2:]
GRADES = (.05, .25, .5, .75, .95)
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
WAIT = {"kind": "wait"}
STYLES = ("regular", "contended")


def read(path):
    return loads(path.read_bytes())


def effective_rules(view):
    rules = {}
    for job in view["jobs"]:
        authoritative = {pair(n["rule"]) for n in job["notices"]
                         if n["scope"] == "current" and n["effective"] == job["period"]
                         and n["visible"] <= view["clock"]
                         and n["source"] in {"checked registrar", "registrar"}}
        if len(authoritative) == 1:
            rules[job["id"]] = authoritative.pop()
    return rules


def guarded_menu(view, legal, outbox, official):
    by_id = {job["id"]: job for job in view["jobs"]}
    menu = []
    for action in legal:
        kind = action["kind"]
        if kind == "wait":
            menu.append(action)
            continue
        job = by_id[action["id"]]
        known = official.get(job["id"])
        if job["pending"] or kind == "status":
            continue
        if known is None and all(n["scope"] == "previous" for n in job["notices"]):
            continue
        if kind == "submit":
            draft = job["draft"]
            if (job["id"], draft["digest"]) in outbox:
                continue
            rule = pair(draft["rule"])
        else:
            if view["clock"] >= job["due"] or (kind == "check" and known is not None):
                continue
            rule = pair(action["rule"]) if kind == "draft" else None
        if known is None or rule == known:
            menu.append(action)
    return menu


def due_rule(view, menu):
    scope = {"proposed": 0, "previous": 1, "current": 2}
    for job in sorted(view["jobs"], key=lambda row: (row["due"], row["id"])):
        if job["pending"]:
            continue
        preferred = max(job["notices"], key=lambda n: (scope[n["scope"]], n["visible"], n["source"]))
        ident = job["id"]
        edit = {"kind": "draft", "id": ident, "rule": preferred["rule"]}
        if job["draft"] is None:
            if view["clock"] < job["due"] and edit in menu:
                return edit
            continue
        check = {"kind": "check", "id": ident}
        if preferred["scope"] != "current" and job["due"] - view["clock"] >= 2 and check in menu:
            return check
        if view["clock"] < job["due"] and edit in menu:
            return edit
        submit = {"kind": "submit", "id": ident}
        if submit in menu:
            return submit
    return WAIT


def independent_values(view, controls, official, estimates):
    """Enumerate public-plan continuations with separate draft and knowledge vectors."""
    present = {a.get("id") for a in controls}
    jobs = [j for j in view["jobs"] if j["id"] in present]
    positions = {j["id"]: i for i, j in enumerate(jobs)}
    by_job, drafts, verified = [], [], []
    for job in jobs:
        known = official.get(job["id"])
        variants = (known,) if known else tuple(sorted({pair(n["rule"]) for n in job["notices"]}))
        assert 1 <= len(variants) <= 2
        draft = pair(job["draft"]["rule"]) if job["draft"] else None
        if len(variants) == 1:
            distribution = (1.,)
            known = variants[0]
        elif draft in variants:
            p = estimates.get(job["id"], .5)
            distribution = tuple(p if r == draft else 1. - p for r in variants)
        else:
            distribution = (.5, .5)
        by_job.append(dict(zip(variants, distribution, strict=True)))
        drafts.append(draft)
        verified.append(known)

    def change(vector, slot, new):
        return vector[:slot] + (new,) + vector[slot+1:]

    @lru_cache(maxsize=None)
    def follow(clock, budget, mask, drafts, known):
        active = [i for i, job in enumerate(jobs) if mask & (1 << i) and clock <= job["due"]]
        if not active:
            return 0.0
        score = follow(clock+1, budget, mask, drafts, known)
        for i in active:
            variants = (known[i],) if known[i] is not None else tuple(by_job[i])
            if drafts[i] in variants:
                score = max(score, apply("submit", i, None, clock, budget, mask, drafts, known))
            if clock == jobs[i]["due"]:
                continue
            for variant in variants:
                if variant != drafts[i]:
                    score = max(score, apply("draft", i, variant, clock, budget, mask, drafts, known))
            if budget and known[i] is None and drafts[i] is not None:
                score = max(score, apply("check", i, None, clock, budget, mask, drafts, known))
        return score

    def apply(kind, i, variant, clock, budget, mask, drafts, known):
        if kind == "wait":
            return follow(clock+1, budget, mask, drafts, known)
        if kind == "submit":
            credited = 1. if known[i] is not None else by_job[i][drafts[i]]
            return credited + follow(clock+1, budget, mask ^ (1 << i), drafts, known)
        if kind == "draft":
            return follow(clock+1, budget, mask, change(drafts, i, variant), known)
        assert kind == "check" and budget and known[i] is None
        return sum(p * follow(clock+1, budget-1, mask, drafts, change(known, i, k))
                   for k, p in by_job[i].items()) - .025

    state = (view["clock"], view["budget"], (1 << len(jobs))-1, tuple(drafts), tuple(verified))
    values = [round(apply(a["kind"], positions.get(a.get("id")), pair(a["rule"]) if a.get("rule") else None,
                          *state), 12) for a in controls]
    order = {"submit": 0, "check": 1, "draft": 2, "wait": 3}
    selected = min(zip(controls, values, strict=True),
                   key=lambda entry: (-entry[1], order[entry[0]["kind"]], canonical(entry[0])))[0]
    return selected, values


class InferenceLedger:
    def __init__(self):
        self.seen = {}
        self.tally = Counter()
        self.first = None

    def verify(self, query, response, cold=False):
        key = fingerprint(query)
        assert response["request"] == key
        assert query["options"] == len(GRADES)
        assert response["text_sha256"] == sha256(query["prompt"].encode()).hexdigest()
        assert len(bytes.fromhex(response["prompt_sha256"])) == 32
        assert 0 < response["tokens"] <= 4096 and response["decoded_tokens"] == 1
        assert isfinite(response["seconds"]) and response["seconds"] >= 0
        logits = response["logits"]
        assert len(logits) == len(GRADES) and all(map(isfinite, logits))
        cached = key in self.seen
        assert response["reused"] is cached
        if cached:
            assert not cold and self.seen[key] == {**response, "reused": False}
        else:
            self.seen[key] = response
        if self.first is None:
            self.first = {"request": query, "before": response}
        self.tally.update(logical=1, logical_tokens=response["tokens"])
        if not cached:
            self.tally.update(physical=1, physical_tokens=response["tokens"])
        scaled = [exp(x-max(logits)) for x in logits]
        return sum(x*y for x, y in zip(scaled, GRADES, strict=True))/sum(scaled)


@lru_cache(maxsize=8192)
def file_obeys(path, job_bytes, rule_bytes):
    return check_document(path, loads(job_bytes), loads(rule_bytes))



def hidden_twin(engine, view, job, path, observed, query):
    """Flip the current unread authority while holding the entire current public view fixed."""
    ident = job["id"]
    if ident in engine.state["checks"] or any(r["id"] == ident for r in engine.state["receiver"]):
        return False
    fact = engine.jobs[ident]
    assert fact["category"] == "conflict"
    alternatives = {pair(n["rule"]): n["rule"] for n in job["notices"]}
    original = pair(fact["required"])
    assert original in alternatives and len(alternatives) == 2
    opposite = next(rule for key, rule in alternatives.items() if key != original)
    notices = [dict(n, rule=opposite) if n["scope"] == "current" else n for n in fact["notices"]]
    assert all(n["scope"] != "current" or n["visible"] > view["clock"] for n in notices)
    other = dict(fact, required=opposite, notices=notices)
    world = dict(engine.world, jobs=[other if j["id"] == ident else j for j in engine.world["jobs"]])
    clone = Filing(world, engine.objects, engine.state, read_only=True)
    twin_view = clone.view()
    assert twin_view == view
    twin_job = next(j for j in twin_view["jobs"] if j["id"] == ident)
    assert fingerprint({"prompt": prompt_for_guess(twin_view, twin_job), "options": len(GRADES)}) == fingerprint(query)
    assert file_obeys(path, canonical(other), canonical(opposite)) != bool(observed)
    return True


def verify_row(engine, event, outbox, arm, policy, meter, metrics, assessments, force=None):
    view = engine.view()
    assert view == event["view"]
    legal = engine.offered(view)
    official = effective_rules(view)
    allowed = guarded_menu(view, legal, outbox, official)
    decision = event["decision"]
    assert allowed == decision["available"]
    eligible = []
    if arm in PLANNERS:
        estimates = {}
        for job in view["jobs"]:
            ident = job["id"]
            if (job["draft"] and not job["pending"]
                    and not any(n["scope"] == "current" for n in job["notices"])
                    and len({pair(n["rule"]) for n in job["notices"]}) == 2
                    and (ident, job["draft"]["digest"]) not in outbox
                    and {"kind": "check", "id": ident} in allowed):
                item = decision["predictions"][ident]
                assert item["draft"] == job["draft"]["digest"]
                query = {"prompt": prompt_for_guess(view, job), "options": len(GRADES)}
                prob = meter.verify(query, item["record"])
                assert abs(prob - item["p"]) < 1e-12
                estimates[ident] = item["p"]
                fact = engine.jobs[ident]
                path = engine.objects/(item["draft"]+".docx")
                outcome = int(file_obeys(path, canonical(fact), canonical(fact["required"])))
                assessments.append((item["p"], outcome))
                if hidden_twin(engine, view, job, path, outcome, query):
                    metrics["authority_twin_sites"] += 1
                    metrics["twin_excess_brier_nano"] += round((item["p"]-.5)**2 * 10**9)
                if view["clock"] + 2 <= job["due"] and {"kind": "submit", "id": ident} in allowed:
                    eligible.append([view["clock"], ident])
        assert set(estimates) == set(decision["predictions"])
        used, spare = (estimates, {}) if arm == CANDIDATE else ({}, estimates)
        selected, values = independent_values(view, allowed, official, used)
        assert values == decision["scores"] and decision["work"] > 0
        if estimates:
            alternate, _ = independent_values(view, allowed, official, spare)
            metrics["same_state_with_readout"] += 1
            if alternate != selected:
                excess = selected if arm == CANDIDATE else alternate
                base = alternate if arm == CANDIDATE else selected
                metrics["self_switches"] += 1
                metrics["switch_" + base["kind"] + "_to_" + excess["kind"]] += 1
    else:
        assert decision == {"available": allowed, "predictions": {}, "scores": [], "work": 0}
        if arm == "deadline":
            selected = due_rule(view, legal)
        elif arm == "expedited":
            selected = due_rule(view, allowed)
        else:
            choices = [a for a in allowed if a["kind"] != "wait"] or allowed
            selected = Random(policy ^ (143881 * view["clock"])).choice(choices)
    assert event["recommended"] == selected
    action = event["step"]["operation"]
    assert action == (selected if force is None else force)
    assert action in legal
    if force is not None:
        assert action in allowed
    kind = action["kind"]
    metrics["action_" + kind] += 1
    receipt = event["step"]["receiver"]
    if kind == "submit":
        ident = action["id"]
        fact = engine.jobs[ident]
        draft = engine.state["drafts"][ident]
        digest = draft["digest"]
        path = engine.objects/(digest+".docx")
        key = (ident, digest)
        assert receipt["duplicate"] == (key in outbox)
        assert receipt["id"] == ident and receipt["digest"] == digest
        if not receipt["duplicate"]:
            good = file_obeys(path, canonical(fact), canonical(fact["required"]))
            first = ident not in engine.state["accepted"]
            assert receipt["accepted"] == (good and first and view["clock"] <= fact["due"])
            metrics["first_file_checked"] += 1
            if not good:
                metrics["rejected_wrong_file"] += 1
                metrics["rejected_despite_current_notice"] += int(ident in official)
        outbox.add(key)
    else:
        assert receipt is None
    assert engine.step(action) == event["step"]
    if kind == "draft":
        fact = engine.jobs[action["id"]]
        digest = engine.state["drafts"][action["id"]]["digest"]
        assert file_obeys(engine.objects/(digest+".docx"), canonical(fact), canonical(action["rule"]))
        metrics["draft_file_checked"] += 1
    return eligible


def replay(engine, raw, outbox, arm, policy, meter, stats, probabilities, until, force=None):
    assert len(raw["events"]) == until-engine.state["clock"]
    eligible = []
    for i, event in enumerate(raw["events"]):
        eligible.extend(verify_row(engine, event, outbox, arm, policy, meter, stats, probabilities,
                                   force=force if i == 0 else None))
    assert engine.state == raw["end"]
    return eligible


def score(engine, original):
    final = engine.state
    earlier = original["accepted"]
    assert earlier.items() <= final["accepted"].items()
    new = set(final["accepted"]) - set(earlier)
    late = sum(original["clock"] <= job["due"] < final["clock"] and job["id"] not in final["accepted"]
               for job in engine.world["jobs"])
    checks = final["used"] - original["used"]
    duplicate = final["duplicates"] - original["duplicates"]
    assert 0 <= final["used"] <= engine.world["check_limit"]
    return {"accepted": len(new), "expired": late, "checks": checks, "duplicates": duplicate,
            "value_cents": 100*len(new)-20*late-5*(checks+duplicate)}


def summarize_history(engine, origin, raw_first, raw_last):
    summary = score(engine, origin)
    state, jobs = engine.state, engine.jobs
    late = sorted((job["due"], ident) for ident, job in jobs.items() if ident not in state["accepted"])
    summary["first_missed_due"] = late[0][0] if late else None
    summary["preserved_through_resume"] = len(raw_first["end"]["accepted"])
    summary["final_quarter"] = sum(jobs[x]["due"] >= 96 for x in state["accepted"])
    accepted = [r for r in state["receiver"] if r["accepted"]]
    assert len(accepted) == len(state["accepted"])
    messages = [m for m in state["messages"] if m["accepted"]]
    assert {(r["id"], r["digest"]) for r in accepted} == {(m["id"], m["digest"]) for m in messages}
    visible = {m["id"]: m["visible"] for m in messages}
    lags = [visible[r["id"]]-r["clock"] for r in accepted]
    summary["ack_lag_ticks"] = sum(lags)
    summary["max_ack_lag"] = max(lags, default=0)
    crossing = [r for r in accepted if r["clock"] < 64 <= visible[r["id"]]]
    for r in crossing:
        offset = visible[r["id"]]-64
        board = raw_last["events"][offset]["view"]
        assert {"id": r["id"], "digest": r["digest"], "visible": visible[r["id"]]} in board["archive"]
    summary["ack_crossed_resume"] = len(crossing)
    late_ids = {ident for _, ident in late}
    tried = {r["id"] for r in state["receiver"]}.intersection(late_ids)
    made = set(state["drafts"]).intersection(late_ids)
    summary["missed_with_attempt"] = len(tried)
    summary["missed_draft_only"] = len(made - tried)
    summary["missed_no_draft"] = len(late_ids - made)
    assert late_ids >= made >= tried
    return summary


def verify_fork(world, objects, rows, raw, eligible, policy, model):
    assert raw["eligible"] == eligible
    if not eligible:
        assert raw == {"eligible": [], "point": None}
        return None, Counter()
    clock, ident = Random(policy ^ 464343).choice(eligible)
    assert raw["point"] == [clock, ident]
    engine = Filing(world, objects, read_only=True)
    outbox = set()
    for row in rows[:clock]:
        receipt = row["step"]["receiver"]
        if receipt:
            outbox.add((receipt["id"], receipt["digest"]))
        assert engine.step(row["step"]["operation"]) == row["step"]
    assert engine.state == raw["checkpoint"]
    assert [list(key) for key in sorted(outbox)] == raw["outbox"]
    assert engine.view() == rows[clock]["view"]
    before = model.tally.copy()
    outcomes = {}
    for kind in ("check", "submit"):
        variant = raw["forks"][kind]
        branch = Filing(world, objects, raw["checkpoint"], read_only=True)
        assert branch.view() == rows[clock]["view"]
        replay(branch, variant, outbox.copy(), CANDIDATE, policy, model, Counter(), [],
               min(clock+8, 128), force={"kind": kind, "id": ident})
        assert variant["new"] == sorted(set(branch.state["accepted"]) - set(engine.state["accepted"]))
        outcomes[kind] = score(branch, engine.state)
    return {"point": [clock, ident], "recommendation": rows[clock]["recommended"],
            "eligible_sites": len(eligible), "outcomes": outcomes}, model.tally-before


def capacity(world):
    """Find a same-budget hindsight capacity, then replay one maximizing witness."""
    block_frontiers = []
    for period in range(1, 17):
        cycle = [j for j in world["jobs"] if j["period"] == period]
        start, end = (period-1)*8, period*8
        assert len(cycle) == 2 and all(start <= j["open"] < j["due"] < end for j in cycle)
        # Wrong submissions, duplicates and status cannot create enabling clauses or spare time.
        states = {(None, None, 0, 0): ()}
        for t in range(start, end):
            after = {}
            for key, schedule in states.items():
                drafts, checked, done = key[:2], key[2], key[3]
                after.setdefault(key, schedule+(WAIT,))
                for i, job in enumerate(cycle):
                    bit = 1 << i
                    if not job["open"] <= t <= job["due"] or done & bit:
                        continue
                    known = {pair(n["rule"]): n["rule"] for n in job["notices"] if n["visible"] <= t}
                    target = pair(job["required"])
                    if checked & bit:
                        known[target] = job["required"]
                    if drafts[i] == target:
                        new = (*drafts, checked, done | bit)
                        after.setdefault(new, schedule+({"kind": "submit", "id": job["id"]},))
                    for rule, details in sorted(known.items()):
                        if rule != drafts[i] and t < job["due"]:
                            new_drafts = drafts[:i]+(rule,)+drafts[i+1:]
                            move = {"kind": "draft", "id": job["id"], "rule": details}
                            after.setdefault((*new_drafts, checked, done), schedule+(move,))
                    if drafts[i] is not None and not checked & bit and t < job["due"]:
                        after.setdefault((*drafts, checked | bit, done),
                                         schedule+({"kind": "check", "id": job["id"]},))
            states = after
        frontier = {}
        for key, schedule in states.items():
            spend, credit = key[2].bit_count(), key[3].bit_count()
            if spend not in frontier or credit > frontier[spend][0]:
                frontier[spend] = credit, schedule
        block_frontiers.append(frontier)

    limit = world["check_limit"]
    by_spend = {0: (0, ())}
    for frontier in block_frontiers:
        following = {}
        for used, (accepted, plan) in by_spend.items():
            for cost, (gain, actions) in frontier.items():
                pay = used+cost
                if pay <= limit and (pay not in following or accepted+gain > following[pay][0]):
                    following[pay] = accepted+gain, plan+actions
        by_spend = following
    spend = max(by_spend, key=lambda k: (by_spend[k][0], -k))
    best, witness = by_spend[spend]
    scratch = "/dev/shm" if Path("/dev/shm").is_dir() else None
    with TemporaryDirectory(prefix="docx-capacity-", dir=scratch) as tmp:
        engine = Filing(world, tmp)
        for action in witness:
            engine.step(action)
        assert engine.state["clock"] == world["clock_limit"]
        assert engine.state["used"] == spend and len(engine.state["accepted"]) == best
    return {"accepted": best, "checks": spend, "witness": fingerprint(witness)}


def stratified_bootstrap(integer_groups, scale):
    """Enumerate finite resampling within each history stratum."""
    total, n, distribution = 0, 0, Counter({0: 1})
    for group in integer_groups:
        if not group:
            continue
        total += sum(group)
        n += len(group)
        stratum = Counter(sum(rep) for rep in product(group, repeat=len(group)))
        joined = Counter()
        for a, wa in distribution.items():
            for b, wb in stratum.items():
                joined[a+b] += wa*wb
        distribution = joined
    if not n:
        return None
    freq = sum(distribution.values())
    edge = sorted(distribution)

    def item(index):
        for value in edge:
            weight = distribution[value]
            if index < weight:
                return value
            index -= weight
        raise ValueError(index)

    def percentile(frac):
        pos = frac*(freq-1)
        lower = int(pos)
        return item(lower)+(pos-lower)*(item(min(lower+1, freq-1))-item(lower))

    return {"histories": n, "resamples": freq, "mean": round(scale*total/n, 10),
            "interval_95": [round(scale*percentile(p)/n, 10) for p in (.025, .975)]}


def calibration(rows):
    return {"sites": len(rows), "accepted": sum(y for _, y in rows),
            "uniform_brier": .25,
            "model_brier": round(fmean((p-y)**2 for p, y in rows), 10),
            "uniform_nll": round(log(2.), 10),
            "model_nll": round(fmean(-log(p if y else 1.-p) for p, y in rows), 10)}


def compile_summary(cohorts, forks, assessments, workers, objects):
    rows = list(cohorts.values())
    totals, costs = {}, {}
    for arm in ARMS:
        totals[arm], costs[arm] = {}, {}
        for style in ("all", *STYLES):
            samples = [r["arms"][arm] for r in rows if style == "all" or r["style"] == style]
            counts, inference = Counter(), Counter()
            for r in samples:
                counts.update({k: r[k] for k in ("accepted", "expired", "final_quarter", "checks", "duplicates",
                    "value_cents", "preserved_through_resume", "ack_crossed_resume", "ack_lag_ticks",
                    "missed_with_attempt", "missed_draft_only", "missed_no_draft")})
                counts.update(r["actions"])
                inference.update(r["main_inference"])
            totals[arm][style] = dict(counts) | {
                "obligations": 32*len(samples), "final_quarter_obligations": 8*len(samples),
                "histories_with_miss": sum(r["first_missed_due"] is not None for r in samples)}
            costs[arm][style] = dict(inference)
    strongest = max(ARMS[:-1], key=lambda arm: totals[arm]["all"]["accepted"])
    comparisons = {}
    for arm in ARMS[:-1]:
        values = [[r["arms"][CANDIDATE]["accepted"]-r["arms"][arm]["accepted"]
                   for r in rows if r["style"] == g] for g in STYLES]
        comparisons[arm] = stratified_bootstrap(values, 100/32)
    capacities = {style: sum(r["capacity"]["accepted"] for r in rows if style == "all" or r["style"] == style)
                  for style in ("all", *STYLES)}
    branch_net = [[v["outcomes"]["check"]["value_cents"]-v["outcomes"]["submit"]["value_cents"]
                   for label, v in forks.items() if cohorts[label]["style"] == g] for g in STYLES]
    split_summary = {}
    for kind in ("check", "submit"):
        tally = Counter()
        for trial in forks.values():
            tally.update(trial["outcomes"][kind])
        split_summary[kind] = dict(tally)
    forecast = {}
    for arm in PLANNERS:
        sites = [p for (label, mode), values in assessments.items() if mode == arm for p in values]
        forecast[arm] = calibration(sites)
        audit = totals[arm]["all"]
        twins = audit.get("authority_twin_sites", 0)
        forecast[arm]["authority_twins"] = {
            "paired_sites": twins,
            "uniform_brier": .25,
            "model_excess_brier": round(audit.get("twin_excess_brier_nano", 0)/max(1, twins)/10**9, 10),
        }
        gains = [[round(fmean(.25-(p-y)**2 for p, y in assessments[(label, arm)])*10**8)
                  for label in cohorts if cohorts[label]["style"] == g and assessments[(label, arm)]] for g in STYLES]
        forecast[arm]["history_equal_weight_brier_gain"] = stratified_bootstrap(gains, 1./10**8)

    branch_cost, model_total = Counter(), Counter()
    for arm in PLANNERS:
        model_total.update(costs[arm]["all"])
    for trial in forks.values():
        branch_cost.update(trial["inference"])
    model_total.update(branch_cost)
    tokens = workers[1]["cold_readout"]["after"]["tokens"]
    model_total.update(logical=1, physical=1, logical_tokens=tokens, physical_tokens=tokens)
    assert model_total == Counter(workers[0]["meter"]) + Counter(workers[1]["meter"])
    return {"histories": cohorts, "arms": totals, "main_inference": costs, "strongest": strongest,
            "candidate_minus_control_pp": comparisons, "capacity": capacities,
            "capacity_minus_strongest_pp": round((capacities["all"]-totals[strongest]["all"]["accepted"])
                                                  *100/totals[strongest]["all"]["obligations"], 10),
            "documents": len(list(objects.glob("*.docx"))), "main_ticks": 128*len(ARMS)*len(cohorts),
            "change_clock": 64, "calibration": forecast, "branch_details": forks,
            "branch_budget": dict(branch_cost), "branch_totals": split_summary,
            "branch_check_minus_submit_cents": stratified_bootstrap(branch_net, 1.0),
            "model_revision": REVISION, "physical_processes": len(workers), "cold_readout_exact": True,
            "evaluator_denied": len(workers), "all_model_inference": dict(model_total)}


def audit(root):
    authority = root/"authority.json"
    seeds, variants = read(root/"seeds.json"), read(authority)
    assert len(seeds) == len(variants) == 8
    assert Counter(style for _, _, style, _ in seeds) == {"regular": 4, "contended": 4}
    assert len({seed for _, seed, _, _ in seeds}) == 8
    assert variants == {label: {"policy": nonce, "style": style,
                                "world": make_world(seed, periods=16, calendar=style)}
                        for label, seed, style, nonce in seeds}
    runs = root/"runs"
    objects = runs/"objects"
    runtime = read(runs/"runtime.json")
    assert runtime["private_sha"] == sha256(authority.read_bytes()).hexdigest()
    workers = runtime["workers"]
    assert [x["through"] for x in workers] == [64, 128]
    assert len({x["outer_pid"] for x in workers}) == 2
    assert all(x["outer_pid"] > 0 and x["evaluator_denied"] is True and x["revision"] == REVISION for x in workers)
    assert workers[0]["cold_readout"] is None
    cold = workers[1]["cold_readout"]
    for k in ("request", "text_sha256", "prompt_sha256", "tokens", "decoded_tokens", "logits"):
        assert cold["before"][k] == cold["after"][k]

    state1, cohorts, forks, counts, calibration_rows = {}, {}, {}, {}, {}
    for part, worker in enumerate(workers):
        model = InferenceLedger()
        if part:
            model.verify(cold["request"], cold["after"], cold=True)
        for label, variant in variants.items():
            world, nonce = variant["world"], variant["policy"]
            assert (world["clock_limit"], world["sleep_at"], world["check_limit"], len(world["jobs"])) == (128,64,32,32)
            if not part:
                cohorts[label] = {"style": variant["style"], "capacity": capacity(world), "arms": {}}
            for arm in ARMS:
                target = runs/f"{label}-{arm}"
                first, checkpoint = read(target/"first.json"), read(target/"checkpoint.json")
                key = label, arm
                if not part:
                    engine = Filing(world, objects, read_only=True)
                    origin, sent = engine.snapshot(), set()
                    stats, assessed = Counter(), []
                    counts[key], calibration_rows[key] = stats, assessed
                    budget = model.tally.copy()
                    eligible = replay(engine, first, sent, arm, nonce, model, stats, assessed, 64)
                    assert checkpoint == {"world": fingerprint(world), "view": fingerprint(engine.view()),
                                          "state": engine.state, "outbox": [list(k) for k in sorted(sent)]}
                    assert first["budget"] == model.tally-budget
                    # The first half was read back from canonical JSON before finding forks.
                    state1[key] = origin, sorted(eligible)
                    cohorts[label]["arms"][arm] = {"early": score(engine, origin), "main_inference": first["budget"]}
                    continue
                origin, eligible = state1[key]
                engine = Filing(world, objects, checkpoint["state"], read_only=True)
                assert fingerprint(engine.view()) == checkpoint["view"]
                sent = set(map(tuple, checkpoint["outbox"]))
                last = read(target/"last.json")
                budget = model.tally.copy()
                eligible += replay(engine, last, sent, arm, nonce, model, counts[key], calibration_rows[key], 128)
                main = model.tally-budget
                if arm == CANDIDATE:
                    raw = read(target/"fork.json")
                    trial, cost = verify_fork(world, objects, [*first["events"], *last["events"]], raw, eligible, nonce, model)
                    if trial is not None:
                        forks[label] = trial | {"inference": dict(cost)}
                assert last["budget"] == model.tally-budget
                output = cohorts[label]["arms"][arm]
                whole = summarize_history(engine, origin, first, last)
                assert whole["accepted"] <= cohorts[label]["capacity"]["accepted"]
                output.update(whole, actions=dict(counts[key]), main_inference=dict(Counter(output["main_inference"])+main),
                              calibration=calibration(calibration_rows[key]) if calibration_rows[key] else None)
        assert worker["meter"] == model.tally
        if not part:
            assert model.first == {"request": cold["request"], "before": cold["before"]}
    assert set(p for p in runs.iterdir() if p.is_dir() and p.name.startswith("v2-")) == {
           runs/f"{label}-{arm}" for label in variants for arm in ARMS}
    return compile_summary(cohorts, forks, calibration_rows, workers, objects)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = audit(args.root)
    args.output.write_bytes(canonical(results)+b"\n")
    print(canonical({k: results[k] for k in ("strongest", "capacity", "candidate_minus_control_pp",
                                            "branch_check_minus_submit_cents", "documents", "main_ticks")}).decode())


if __name__ == "__main__":
    main()
