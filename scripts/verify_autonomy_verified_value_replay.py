"""Independent table interpreter, matched budgets and physical snapshot custody."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

DIGITS = "0123"
ARMS = ("reordered", "target-matched", "recoded")
STAGES = ("first", "second", "slow")
FAMILIES = ("ordered","filtered","old-copy","old-set")
OLD = FAMILIES[2:]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def interpret(task):
    family = task["family"]
    if family == "old-copy":
        return str(dict(task["registers"])[task["names"][0]])
    if family == "old-set":
        return str(task["set"])
    if family == "ordered":
        domain = [r for r in task["rows"] if r[:2] == ["J","K"]]
        top_rank = (max if task["high"] else min)(r[2] for r in domain)
        row = sorted((r for r in domain if top_rank == r[2]), key=lambda r:r[3])[-1]
    else:
        assert family == "filtered"
        domain = [r for r in task["rows"] if r[2] >= 2 and (r[0] == "J" or r[1] == "K")]
        row = sorted(domain, key=lambda r:r[3])[-1 if task["high"] else 0]
    return str(row[4])


def replay(world, labels, row, arm):
    first, other = ({"id":n,"task":world["tasks"][n],"target":labels[n]} for n in row["receipts"])
    assert first["task"]["rows"] != other["task"]["rows"]
    delta = row["offset"]
    assert 1 <= delta <= 3 and int(other["target"]) == (int(first["target"])+delta) % 4
    source = other if arm == "target-matched" else first
    decoded = source["task"]
    changed = delta if arm == "recoded" else 0
    rows = []
    for i in (2,3,4,5,0,1):
        t,z,r,k,v = decoded["rows"][i]
        rows.append([t,z,r,k,(v+changed)%4])
    transformed = dict(decoded,rows=rows)
    target = str((int(source["target"])+changed)%4)
    assert interpret(transformed) == target
    return [first, {"task":transformed,"target":target}]


def check_update(record, mode, n):
    result = record["update"]
    assert result["examples"] == n and result["trained_state"] == mode
    assert len(result["losses"]) == 1 and isfinite(result["losses"][0])
    assert record["fast_zeroed"] == (mode == "slow")
    budget = record["training_tokens"]
    assert len(budget)==n and all(type(k) is int and 0<k<=1024 for k in budget)
    return budget


def check_snapshot(snapshot, folder, prefix, fast_zero):
    assert set(snapshot) == {"adapters.safetensors","optimizer.safetensors","optimizer.json","config.json"}
    assert (folder / prefix).is_dir()
    members = {n:(folder/prefix/n) for n in snapshot}
    assert all(sha(path) == snapshot[n] for n,path in members.items())
    blob = members["adapters.safetensors"].read_bytes()
    end = 8 + int.from_bytes(blob[:8],"little")
    header = json.loads(blob[8:end])
    def changed(group):
        found = []
        for name, block in header.items():
            if name.endswith(group+".B"):
                lo, hi = block["data_offsets"]
                assert 0 <= lo < hi <= len(blob)-end and block["shape"][1] == 4
                found.append(any(blob[end+lo:end+hi]))
        assert found
        return any(found)
    assert changed(".fast") == (not fast_zero)
    assert changed(".slow") == fast_zero
    return sum(path.stat().st_size for path in members.values())


def check_probes(world, labels, candidates, scored):
    assert set(scored) == set(candidates) and len(scored) == len(candidates)
    totals = dict.fromkeys(FAMILIES,0)
    n_tokens = 0
    for key in candidates:
        record = scored[key]
        raw = record["logits"]
        assert len(raw)==4 and all(map(isfinite,raw))
        assert record["answer"] == DIGITS[max(range(len(raw)), key=raw.__getitem__)]
        assert 0 < record["input_tokens"] <= 1024 and len(record["prompt_sha256"]) == 64
        totals[world["tasks"][key]["family"]] += record["answer"] == labels[key]
        n_tokens += record["input_tokens"]
    return totals, n_tokens


def score_one(root, snapshots, seed, world, truth, audit):
    assert set(world["tasks"]) == set(truth)
    assert all(interpret(task)==truth[key] for key,task in world["tasks"].items())
    sources = world["initial"] + world["old"]
    for receipt in world["sequences"]:
        sources += receipt["receipts"] + receipt["table"]
        assert len(receipt["table"])==24 and len(receipt["receipts"])==2
    assert len(sources)==len(set(sources))==len(truth) and len(world["old"])==8
    result = read(root/"runs"/f"{seed}.json")
    assert result["seed"] == seed and result["warm_receipts"] == world["initial"]
    assert result["worker"]["denied"] == ["schedule.json","evaluator.json"]
    assert result["host_pid"] != audit["host_pid"]
    assert result["worker"]["base"] == audit["worker"]["base"]
    assert set(result["branches"]) == set(ARMS)
    assert result["worker"]["initial"]["adapters.safetensors"] != result["warm"]["adapter_sha256"]
    assert result["warm_state"]["adapters.safetensors"] == result["warm"]["adapter_sha256"]
    warm_train = check_update(result["warm"],"fast",3)
    warmed, input_tokens = check_probes(world,truth,world["old"],result["warm_probes"])
    storage = check_snapshot(result["warm_state"],snapshots,result["warm_name"],False)
    predictions = {x:{} for x in STAGES}
    metered = {"warm":{"calls": len(world["old"]),"input_tokens":input_tokens,
                      "training_tokens":sum(warm_train),"optimizer_steps":1,"examples":3}}
    lengths = {}
    query_ids = [phase["table"] + world["old"] for phase in world["sequences"]]
    rescue = audit["trials"][str(seed)]
    for arm, branch in result["branches"].items():
        assert branch["start"] == result["warm_state"]
        assert [r["stage"] for r in branch["phases"]]==list(STAGES[:2])
        prev = branch["start"]["adapters.safetensors"]
        train_lengths, n_tokens, forward_calls = [], 0, 0
        for i,(registered,observed) in enumerate(zip(world["sequences"],branch["phases"],strict=True)):
            assert observed["receipts"] == registered["receipts"]
            expected = replay(world,truth,registered,arm)
            assert observed["batch"] == expected
            checked = observed["update"]
            train_lengths.append(check_update(checked,"fast",2))
            assert prev != checked["adapter_sha256"]
            prev = checked["adapter_sha256"]
            tallies, tokens = check_probes(world,truth,query_ids[i],observed["probes"])
            predictions[registered["stage"]][arm] = tallies
            n_tokens += tokens
            forward_calls += len(query_ids[i])
        anchor = world["initial"][-1]
        assert branch["slow_batch"] == expected + [{"id":anchor,"task":world["tasks"][anchor],"target":truth[anchor]}]
        train_lengths.append(check_update(branch["slow"],"slow",3))
        assert branch["slow_state"]["adapters.safetensors"] == branch["slow"]["adapter_sha256"] != prev
        storage += check_snapshot(branch["slow_state"],snapshots,branch["slow_name"],True)
        tallies, tokens = check_probes(world,truth,query_ids[-1],branch["slow_probes"])
        predictions["slow"][arm] = tallies
        n_tokens += tokens
        forward_calls += len(query_ids[-1])
        lengths[arm] = train_lengths
        cold = rescue[arm]
        assert cold["state"] == branch["slow_state"]
        ids = [world["sequences"][-1]["table"][0],world["old"][0]]
        assert cold["probes"] == {key:branch["slow_probes"][key] for key in ids}
        _, cold_tokens = check_probes(world,truth,ids,cold["probes"])
        metered[arm] = {"calls":forward_calls,"input_tokens":n_tokens,
                        "training_tokens":sum(map(sum,train_lengths)),"optimizer_steps":3,"examples":7,
                        "cold_calls":len(ids),"cold_tokens":cold_tokens}
    assert lengths[ARMS[0]] == lengths[ARMS[1]] == lengths[ARMS[2]]
    return {"warm":warmed,"stages":predictions,"cost":metered,"snapshot_bytes":storage}


def ci(draws, observed):
    return {"effect_pp":round(float(observed),8),
            "interval_95_pp":[round(float(x),8) for x in np.quantile(draws,[.025,.975])]}


def summarize(rows):
    selection = np.random.default_rng(471153).integers(0,len(rows),(20_000,len(rows)))
    scores = {}
    for phase in STAGES:
        per_family = {arm:{key:sum(r["stages"][phase][arm][key] for r in rows) for key in FAMILIES}
                      for arm in ARMS}
        table = np.array([[sum(r["stages"][phase][arm][key] for key in FAMILIES[:2])
                           for arm in ARMS] for r in rows])
        each = len(rows)*24
        total = table.sum(axis=0)
        random = table[selection].sum(axis=1)
        compare = {}
        for i, comparator in enumerate(ARMS[:2]):
            compare[comparator] = ci(100*(random[:,2]-random[:,i])/each,100*(total[2]-total[i])/each)
        compare["strongest"] = ci(100*(random[:,2]-random[:,:2].max(axis=1))/each,
                                  100*(total[2]-total[:2].max())/each)
        old_loss = {}
        for arm in ARMS:
            family_delta = {k:sum(r["stages"][phase][arm][k]-r["warm"][k] for r in rows) for k in OLD}
            old_loss[arm] = {"mean_pp":round(100*sum(family_delta.values())/(8*len(rows)),8),
                             "by_family_pp":{key:round(100*x/(4*len(rows)),8) for key,x in family_delta.items()},
                             "worst_history_family_pp":min(25*(r["stages"][phase][arm][key]-r["warm"][key])
                                                           for r in rows for key in OLD)}
        scores[phase] = {"table":dict(zip(ARMS,map(int,total),strict=True)), "table_per_arm":each,
                         "per_family":per_family,"recoded_vs":compare,"old_vs_warm":old_loss}
    primary = scores["second"]["recoded_vs"]["strongest"]
    slow = scores["slow"]["recoded_vs"]["strongest"]
    passed = (primary["effect_pp"]>=2. and primary["interval_95_pp"][0]>0.
              and slow["effect_pp"]>=0. and scores["slow"]["old_vs_warm"]["recoded"]["mean_pp"]>=-3.)
    costs = {}
    for mode in ("warm",*ARMS):
        costs[mode] = dict(sum((Counter(row["cost"][mode]) for row in rows),Counter()))
    return {"stages":scores,"candidate_entry":passed,"summed_costs":costs,
            "by_history":rows,"snapshot_bytes":sum(r["snapshot_bytes"] for r in rows)}


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("root","snapshots","output"):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    method = read(args.root/"method.json")
    assert set(method["arms"]) == set(ARMS) and len(set(method["seeds"]))==len(method["seeds"])==8
    assert all(1_923_000_000 <= k < 1_988_000_000 for k in method["seeds"])
    assert method["scope"]=="physical development support fork"
    assert method["model_revision"]=="15852e8c16360a2fea060d615a32b45270f8a8fc"
    assert method["input_limit"]==1024 and method["development_threshold_pp"]==2.
    assert method["training_steps_per_arm"] == dict.fromkeys(STAGES,1)
    assert all(sha(Path(name))==ref for name,ref in method["files"].items())
    inputs = read(args.root/"input.json")
    assert all(sha(args.root/name)==ref for name,ref in inputs.items())
    world, private = read(args.root/"schedule.json"), read(args.root/"evaluator.json")
    cold = read(args.root/"runs"/"cold.json")
    assert cold["worker"]["denied"] == ["schedule.json","evaluator.json"]
    assert cold["worker"]["revision"]==method["model_revision"]
    assert set(cold["trials"]) == set(world) == set(private["truth"]) == set(map(str,method["seeds"]))
    by = [score_one(args.root,args.snapshots,n,world[str(n)],private["truth"][str(n)],cold)
          for n in method["seeds"]]
    result = {
        "commit":method["commit"],"history_seeds":method["seeds"],"cold_restored":len(method["seeds"])*len(ARMS),
        "warm_old":{key:sum(row["warm"][key] for row in by) for key in OLD},
        "local_derived_replay":summarize(by),
    }
    args.output.write_bytes(json.dumps(result,sort_keys=True,separators=(",",":")).encode("utf-8")+b"\n")
    print("All histories and physical snapshots verified.",len(by),flush=True)
    print("Future table first answers",result["local_derived_replay"]["stages"]["second"],flush=True)
    print("Slow-only table and old domain",result["local_derived_replay"]["stages"]["slow"],flush=True)
    print("Candidate entry into a physical recurrent stream",result["local_derived_replay"]["candidate_entry"],flush=True)


if __name__ == "__main__":
    main()
