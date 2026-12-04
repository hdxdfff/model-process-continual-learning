"""Give each calendar period future timing but keep fair conflict resolutions hidden."""

from argparse import ArgumentParser
from functools import lru_cache
from itertools import product
from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.autonomy_dual_project_world import Filing, canonical, pair
from scripts.run_autonomy_dual_project import deadline


def local_contract(job):
    previous = next(n for n in job["notices"] if n["scope"] == "previous")
    issuer = next((n for n in job["notices"] if n["scope"] == "current"), None)
    proposal = next((n for n in job["notices"] if n["scope"] == "proposed"), None)
    notice_tick = issuer["visible"] if issuer else None
    first_rule = pair(previous["rule"])
    if job["category"] == "routine":
        assert pair(issuer["rule"]) == first_rule and notice_tick == job["open"]
        return (0,), None, notice_tick
    if job["category"] == "signed":
        assert pair(issuer["rule"]) != first_rule and notice_tick == job["open"]+1
        return (1,), notice_tick, notice_tick
    assert job["category"] == "conflict" and pair(proposal["rule"]) != first_rule
    assert proposal["visible"] == job["open"] and (notice_tick is None or notice_tick > job["open"])
    return (0, 1), job["open"], notice_tick


def period_upper(jobs, start, end):
    contracts = tuple(map(local_contract, jobs))
    alternatives = tuple(product(*(r for r, _, _ in contracts)))
    all_worlds = tuple(range(len(alternatives)))

    def split(possible, slot):
        groups = tuple(tuple(k for k in possible if alternatives[k][slot] == x) for x in (0, 1))
        return [(rule, group, len(group)/len(possible)) for rule, group in enumerate(groups) if group]

    @lru_cache(maxsize=None)
    def upper(clock, possible, drafts, checked, done):
        if clock == end or done == 3:
            return float(done.bit_count())
        for i, (_, _, reveal_at) in enumerate(contracts):
            # An automatic notice releases the exact rule before the action.
            if reveal_at == clock:
                outcomes = split(possible, i)
                if len(outcomes) > 1:
                    return sum(prob*upper(clock, group, drafts, checked, done) for _, group, prob in outcomes)

        score = upper(clock+1, possible, drafts, checked, done)
        for i, j in enumerate(jobs):
            bit = 1 << i
            if done & bit or not j["open"] <= clock <= j["due"]:
                continue
            outcomes = split(possible, i)
            if drafts[i] >= 0:
                # Instant disclosure from every submission relaxes the true delayed receipt.
                submit = sum(prob*upper(clock+1, group, drafts, checked, done | bit if drafts[i] == r else done)
                             for r, group, prob in outcomes)
                score = max(score, submit)
            if clock == j["due"]:
                continue
            _, variant_at, _ = contracts[i]
            visible = {0}
            if variant_at is not None and variant_at <= clock:
                visible.add(1)
            if checked & bit:
                assert len(outcomes) == 1
                visible.add(outcomes[0][0])
            for r in visible - {drafts[i]}:
                edited = drafts[:i]+(r,)+drafts[i+1:]
                score = max(score, upper(clock+1, possible, edited, checked, done))
            if drafts[i] >= 0 and not checked & bit:
                audited = sum(prob*upper(clock+1, group, drafts, checked | bit, done)
                              for _, group, prob in outcomes)
                score = max(score, audited)
        return score

    h = upper(start, all_worlds, (-1, -1), 0, 0)
    hindsight = [upper(start, (k,), (-1, -1), 0, 0) for k in all_worlds]
    assert 0 <= h <= sum(hindsight)/len(hindsight) <= 2
    assert 4*h == round(4*h)
    return h, hindsight


def replay_deadline(template, jobs, start, end, authority, objects):
    realized = []
    for j, outcome in zip(jobs, authority, strict=True):
        candidates = [n for n in j["notices"] if n["scope"] == "previous"]
        candidates += [n for n in j["notices"] if n["scope"] == "proposed" or
                       (j["category"] == "signed" and n["scope"] == "current")]
        requirement = candidates[outcome]["rule"]
        notices = [dict(n, rule=requirement) if n["scope"] == "current" else n for n in j["notices"]]
        realized.append(dict(j, required=requirement, notices=notices))
    world = dict(template, jobs=realized, clock_limit=end)
    engine = Filing(world, objects)
    engine.state["clock"] = start
    for _ in range(start, end):
        view = engine.view()
        engine.step(deadline(view, engine.offered(view)))
    assert engine.state["used"] <= 2
    return len(engine.state["accepted"])


def run(root):
    authorities = loads((root/"authority.json").read_bytes())
    verified = loads((root/"audit.json").read_bytes())
    histories = {}
    scratch = "/dev/shm" if Path("/dev/shm").is_dir() else None
    for label, item in authorities.items():
        world = item["world"]
        assert world["check_limit"] == len(world["jobs"]) == 32
        cycles = []
        perfect_ref, observed_ref = 0., 0
        for period in range(1, 17):
            start, end = (period-1)*8, period*8
            jobs = [j for j in world["jobs"] if j["period"] == period]
            assert len(jobs) == 2 and all(start <= j["open"] < j["due"] < end for j in jobs)
            expected_best, fully_informed = period_upper(jobs, start, end)
            states = list(product(*(local_contract(j)[0] for j in jobs)))
            outcome = tuple(int(j["required"] != j["notices"][0]["rule"]) for j in jobs)
            realized_index = states.index(outcome)
            perfect_ref += fully_informed[realized_index]
            with TemporaryDirectory(prefix="filing-clock-bound-", dir=scratch) as objects:
                scores = [replay_deadline(world, jobs, start, end, bits, objects) for bits in states]
            expected_baseline = sum(scores)/len(scores)
            assert expected_baseline <= expected_best
            observed_ref += scores[realized_index]
            cycles.append({"expected_upper": expected_best, "latent_combinations": len(states),
                           "expected_deadline": expected_baseline, "realized_deadline": scores[realized_index],
                           "revealed_upper": sum(fully_informed)/len(fully_informed)})
        assert perfect_ref == verified["histories"][label]["capacity"]["accepted"]
        assert observed_ref == verified["histories"][label]["arms"]["deadline"]["accepted"]
        histories[label] = {"style": item["style"], "periods": cycles, "realized_deadline": observed_ref,
                            "expected_upper": sum(x["expected_upper"] for x in cycles),
                            "expected_deadline": sum(x["expected_deadline"] for x in cycles)}
    totals = {style: sum(v["expected_upper"] for v in histories.values() if style == "all" or v["style"] == style)
              for style in ("all", "regular", "contended")}
    expected_deadline = {style: sum(v["expected_deadline"] for v in histories.values()
                                   if style == "all" or v["style"] == style) for style in totals}
    best = verified["arms"][verified["strongest"]]["all"]
    return {"histories": histories, "expected_upper": totals, "observed_best": best["accepted"],
            "expected_deadline": expected_deadline,
            "headroom_to_matched_expected_deadline_pp": round(
                100*(totals["all"]-expected_deadline["all"])/best["obligations"], 10),
            "headroom_to_observed_best_pp": round(100*(totals["all"]-best["accepted"])/best["obligations"], 10),
            "expected_shortfall_even_with_relaxations": best["obligations"]-totals["all"]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = run(args.root)
    args.output.write_bytes(canonical(data)+b"\n")
    print(canonical({k: v for k, v in data.items() if k != "histories"}).decode())


if __name__ == "__main__":
    main()
