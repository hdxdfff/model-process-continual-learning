"""Reconstruct typed receipts, learning budgets and blind scores from sealed artifacts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from json import loads
from math import isclose
from pathlib import Path
from sqlite3 import Row, connect
from statistics import mean

from scripts.audit_model_process_semantic_transfer import bootstrap
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put
from scripts.model_process_step_feedback import ARMS, MAX_TOKENS, TRAIN_INPUTS, parse_target
from scripts.run_model_process_step_feedback import best, inputs, units
from scripts.verify_model_process_cycle_study import read, semantics


def check_truth(item):
    """Recompute the full answer and auxiliary label from the serialized public input."""
    terminal, geometry, family = semantics(item)
    encoded = item["body"]
    if item["protocol"] == "json":
        row = loads(encoded)
    else:
        header, *body = encoded.splitlines()
        if item["domain"] == "dsl":
            row = [int(header.split()[-1]), [[op,int(n)] for op,n in map(str.split, body)]]
        else:
            reducer, sign, limit = header.split()
            row = [reducer,sign,int(limit),[list(map(int, t.split())) for t in body]]
    if item["domain"] == "dsl":
        value, operations = row
        for instruction, n in operations[:2]:
            if instruction == "ADD":
                value += n
            elif instruction == "SUB":
                value -= n
            elif instruction == "MUL":
                value *= n
            else:
                raise ValueError(instruction)
        kind, answer = "midpoint", value%4
    else:
        operation, policy, boundary, rows = row
        eligible = [i for i,(key,_) in enumerate(rows)
                    if (key==boundary if policy=="EQ" else key>=boundary)]
        order = sorted(eligible, key=lambda i: (rows[i][1] if operation=="MIN" else -rows[i][1], i))
        kind, answer = "row", order[0]+1 if order else 0
    return {"id":item["task_id"],"terminal":terminal,"kind":kind,"intermediate":answer}, geometry, family


def dataset(folder, entry, count, excluded):
    data = {}
    for name, value in entry["objects"].items():
        path = folder / f"{name}.json"
        assert file_hash(path) == value
        data[name] = read(path)
    train, labels = data["public"]["stream"], data["evaluator"]["stream"]
    held, truth = data["audit-public"]["audit"], data["audit-private"]["audit"]
    assert len(train) == len(labels) == count and len(held) == len(truth) == 96
    trained = set()
    shapes = set()
    ids = set()
    groups = Counter()
    for partition, public, private in (("train",train,labels),("held",held,truth)):
        for item, note in zip(public,private,strict=True):
            expected, geometry, family = check_truth(item)
            assert note["task_id"] == item["task_id"] and expected == note["proof"]
            assert geometry not in excluded and geometry not in shapes and item["task_id"] not in ids
            shapes.add(geometry)
            ids.add(item["task_id"])
            if partition == "train":
                trained.add(family)
                assert note["label"] == str(expected["terminal"])
            else:
                assert note["geometry"] == geometry
                assert (note["lane"] == "retention") == (family in trained)
                groups[item["protocol"],family,expected["terminal"]] += 1
    assert len(groups)==48 and set(groups.values())=={2}
    excluded.update(shapes)
    return train,labels,held,truth


def digest_text(observation):
    return sha256(observation.encode("utf-8")).hexdigest()


def canonical_state(folder, ref, heads):
    tree = folder / "state" / "objects"
    node = tree / ref
    assert file_hash(node) == ref
    commit = read(node)
    assert commit["objects"] == heads
    for part in heads.values():
        assert file_hash(tree/part) == part


def sealed_online(folder, method, entry, arm, tasks, truth):
    ranges = method["boundaries"]
    first, last = (read(folder/f"session-{n:03d}.json") for n in ranges)
    assert first["pid"]!=last["pid"] and first["witness"]==last["resumed_witness"]
    assert first["until"]==last["from"]==ranges[0] and last["until"]==ranges[-1] and first["from"]==0
    initial = read(folder/"initial.json")
    assert initial["base"]["revision"] == method["base"]
    assert last["state"]["accepted_updates"] == ranges[-1] and first["state"]["accepted_updates"] == ranges[0]
    assert last["blocked"] == sorted(("audit-private.json","audit-public.json","evaluator.json")*method["new_histories"])
    for event in (initial, first, last):
        canonical_state(folder,event["head"],event["snapshot"])
    data = folder/"state"/"metadata.sqlite"
    wal = data.with_name(data.name+"-wal")
    assert not wal.exists() or wal.stat().st_size==0
    with closing(connect(data.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        db.row_factory = Row
        proc, = [dict(p) for p in db.execute("SELECT id,head,status FROM processes")]
        assert proc == {"id":f"steps-{entry['seed']}-{arm}","head":last["head"],"status":"HIBERNATED"}
        cursor, clock, definition = db.execute("SELECT cursor, clock, body FROM stream_manifest").fetchone()
        record = loads(definition)
        assert cursor==len(tasks) and clock==cursor+DELAY and record["delay"]==DELAY
        assert record["task_ids"]==[item["task_id"] for item in tasks] and record["budgets"]==method["budget"]
        attempts = []
        for raw in db.execute("SELECT * FROM stream_attempts ORDER BY id"):
            item = dict(raw)
            assert item["status"]=="done"
            for name in ("reserved","actual","outcome"):
                item[name] = loads(item[name])
            assert item["reserved"] == item["actual"]
            attempts.append(item)
        submitted = []
        for raw in db.execute("""SELECT s.*,a.head FROM stream_submissions s JOIN stream_attempts a
                                 ON a.id=s.attempt ORDER BY step"""):
            item = dict(raw)
            item["receipt"]=loads(item["receipt"])
            item["task_id"]=record["task_ids"][item["step"]]
            submitted.append(item)
        learned = dict(db.execute("SELECT episode_id,learned_commit FROM experiences"))
    export = read(folder/"ledger.json")
    assert export["attempts"]==attempts[:-1] and export["submissions"]==submitted
    assert attempts[-1]["kind"]=="probe" and attempts[-1]["outcome"]=={"resume_witness":last["witness"]}
    revealed = set()
    completed = seen_predict = 0
    totals, count = Counter(), Counter()
    pairs, correct = [], Counter()
    representative_heads = set()
    for op in attempts:
        kind = op["kind"]
        index = op["step"]
        totals.update(op["actual"])
        count[kind]+=1
        if kind == "predict":
            assert index==seen_predict
            item = submitted[index]
            assert item["attempt"]==op["id"] and item["release_clock"]==index+1+DELAY
            seen_predict+=1
        elif kind == "verify":
            assert index < seen_predict and index not in revealed
            current = seen_predict + (DELAY if completed==method["cycles"] else 0)
            assert submitted[index]["release_clock"] <= current
            released = submitted[index]["receipt"]
            assert parse_target(released["verified_target"]) == truth[index]["proof"]
            assert released["correct"] == (submitted[index]["action"] == truth[index]["label"])
            revealed.add(index)
        elif kind == "learn":
            first_step = completed*TASKS
            assert index==first_step and seen_predict==(completed+1)*TASKS
            assert {first_step,first_step+1} <= revealed
            note = read(folder/f"cycle-{completed+1:03d}.json")
            assert note["cycle"]==completed+1
            update = note["update"]
            assert update["source_steps"]==[first_step,first_step+1]
            assert update["primary"]==tasks[first_step]["task_id"] and update["secondary"]==tasks[first_step+1]["task_id"]
            source = truth[first_step+1]["proof"]
            metrics = update["metrics"]
            terminal = truth[first_step]["proof"]["terminal"]
            expected = source["intermediate"] if arm=="steps" else source["terminal"]
            cap = 9 if arm=="steps" and source["kind"]=="row" else 4
            assert metrics["row_targets"]==[terminal,expected] and metrics["row_alphabets"]==[4,cap]
            assert metrics["secondary"]==source["id"]
            assert metrics["rows"]==2 and metrics["optimizer_steps"]==1 and metrics["gradient"]>0
            assert metrics["view"]==("step" if arm=="steps" else "verbal")
            assert isclose(metrics["loss"],mean(metrics["row_losses"]),rel_tol=2.e-6,abs_tol=2.e-7)
            lengths = update["candidate_lengths"]
            assert len(lengths)==3 and all(0<n<=MAX_TOKENS for n in lengths)
            assert metrics["windows"]==((max(lengths)+15)//16)*16
            actual = [lengths[0], lengths[2] if arm=="steps" else lengths[1]]
            assert metrics["row_input_tokens"]==actual
            assert units(actual,metrics["windows"],training=True)==update["cost"]==op["actual"]
            assert digest_text(submitted[index]["observation"]) == metrics["row_prompt_sha256"][0]
            if arm=="terminal":
                assert digest_text(submitted[index+1]["observation"]) == metrics["row_prompt_sha256"][1]
            assert learned[update["primary"]]==note["head"]
            assert op["outcome"]=={"learned_commit":note["head"],**update}
            commit_path = folder/"state"/"objects"/note["head"]
            assert file_hash(commit_path)==note["head"]
            commit = read(commit_path)
            assert commit["metadata"]["metrics"]==metrics and commit["state"]["accepted_updates"]==completed+1
            head = commit["parent"]
            if completed not in (0,ranges[0]):
                assert head in representative_heads
            else:
                assert head==(initial["head"] if completed==0 else first["head"])
            representative_heads.add(note["head"])
            assert len(note["forecasts"])==TASKS
            for k,pred in enumerate(note["forecasts"],first_step):
                prior = submitted[k]
                p = pred["probability"]
                assert len(p)==4 and all(0<=v<=1 for v in p) and abs(sum(p)-1)<2.e-6
                assert pred["step"]==k and pred["id"]==prior["task_id"] and pred["action"]==str(best(p))==prior["action"]
                correct[tasks[k]["domain"]] += int(prior["receipt"]["correct"])
            pairs.append({"steps":update["source_steps"],"lengths":lengths,"width":metrics["windows"],
                          "target_ids":[update["primary"],update["secondary"]],
                          "primary_prompt":metrics["row_prompt_sha256"][0]})
            completed+=1
    assert seen_predict==len(tasks)==len(revealed)==len(submitted) and completed==len(learned)==method["cycles"]
    assert count==Counter(predict=cursor,verify=cursor,learn=completed,probe=3)
    assert all({k:totals[k] for k in method["budget"]}==last[key] for key in ("charged","measured"))
    return {"n":cursor,"correct":sum(correct.values()),"by_domain":dict(correct),"used":last["measured"],
            "attempts":len(attempts),"db_sha256":file_hash(data),"first":first["head"],"last":last["head"],
            "initial":initial["snapshot"]}, pairs, submitted


def score_view(rows, tasks, truths, view):
    total = defaultdict(Counter)
    costs = Counter()
    for row, task, truth in zip(rows,tasks,truths,strict=True):
        assert row["id"]==task["task_id"] and 0<row["tokens"]<=row["padded"]<=MAX_TOKENS
        assert len(row["prompt_sha256"])==64
        proof = truth["proof"]
        digit = proof["intermediate"] if view=="step" else proof["terminal"]
        cap = 9 if view=="step" and proof["kind"]=="row" else 4
        p = row["p"]
        assert len(p)==cap and all(0<=v<=1 for v in p) and abs(sum(p)-1)<2.e-6
        correct = best(p)==digit
        for key in ("all",task["domain"],truth["lane"],task["domain"]+"/"+truth["lane"]):
            total[key]["n"]+=1
            total[key]["correct"]+=correct
        costs.update(forward_sequences=1,input_tokens=row["tokens"],padded_tokens=row["padded"])
    assert costs["forward_sequences"]==len(tasks)
    return {"groups":{k:dict(v) for k,v in total.items()},"cost":dict(costs)}


def score(root, output):
    method, registry = inputs(root)
    excluded = root/"excluded.json"
    assert file_hash(excluded)==method["exclusion"]
    seen = set(read(excluded))
    initial_count = len(seen)
    assert initial_count==method["prior_geometries"]
    evidence={}
    for entry in registry["cohorts"]:
        label = str(entry["seed"])
        dir = root/"cohorts"/label
        tasks,releases,held,truth=dataset(dir,entry,method["cycles"]*TASKS,seen)
        tape=read(root/f"forecast-{label}.json")
        assert tape["registration"]==file_hash(root/"registration.json") and tape["seed"]==entry["seed"]
        assert tape["guarded"]==sorted(("audit-private.json","evaluator.json")*method["new_histories"])
        frozen={view:score_view(tape["frozen"][view],held,truth,view) for view in TRAIN_INPUTS}
        initial_prompts={view:[q["prompt_sha256"] for q in tape["frozen"][view]] for view in TRAIN_INPUTS}
        references=tape["rag_sources"]
        rag=score_view(tape["rag"],held,truth,"verbal")
        for example,query in zip(references,held,strict=True):
            assert example["id"]==query["task_id"]
            i=example["source"]
            if i is not None:
                assert 0<=i<len(tasks) and tasks[i]["domain"]==query["domain"]
        phases={}
        arms={}
        anchors={}
        for arm in ARMS:
            folder=root/"runs"/label/arm
            value, pairs, deliveries=sealed_online(folder,method,entry,arm,tasks,releases)
            assert tape["frozen_snapshot"]==value["initial"]
            if arm=="terminal":
                for example in references:
                    if example["source"] is not None:
                        item=deliveries[example["source"]]
                        assert item["release_clock"]<=len(tasks)+DELAY and item["receipt"]["verified_target"]
            anchors[arm]=pairs
            phases[arm]=value
            per_arm={}
            for number in method["boundaries"]:
                saved=read(folder/f"session-{number:03d}.json")
                panel=tape["learned"][arm][str(number)]
                assert panel["head"]==saved["head"] and panel["snapshot"]==saved["snapshot"]
                expected=TRAIN_INPUTS if number==method["cycles"] else ("verbal",)
                assert set(panel["forecast"])==set(expected)
                per_arm[str(number)]={}
                for view in expected:
                    rows=panel["forecast"][view]
                    assert [r["prompt_sha256"] for r in rows]==initial_prompts[view]
                    per_arm[str(number)][view]=score_view(rows,held,truth,view)
            arms[arm]=per_arm
        assert anchors["terminal"]==anchors["steps"]
        same=("forward_sequences","forward_calls","forward_padded","backward_sequences","backward_padded",
              "receipt_calls","retrieved_examples")
        assert all(phases["terminal"]["used"][name]==phases["steps"]["used"][name] for name in same)
        evidence[label]={"stream":phases,"frozen":frozen,"rag":rag,"rag_retrieved":sum(x["source"] is not None for x in references),
                         "heads":arms,"forecast_sha":file_hash(root/f"forecast-{label}.json")}
    endpoint=str(method["cycles"])
    total={}
    for view in TRAIN_INPUTS:
        combined={}
        for mode in ("frozen","rag",*ARMS):
            if mode=="rag" and view!="verbal":
                continue
            def select(history):
                if mode=="frozen":
                    return history["frozen"][view]
                if mode=="rag":
                    return history["rag"]
                return history["heads"][mode][endpoint][view]
            groups=defaultdict(Counter)
            for history in evidence.values():
                for key,value in select(history)["groups"].items():
                    groups[key].update(value)
            combined[mode]={key:dict(value) for key,value in groups.items()}
        total[view]=combined
    differences = []
    for history in evidence.values():
        a,b=(history["heads"][arm][endpoint]["verbal"]["groups"]["transfer"] for arm in ARMS)
        differences.append(100*(b["correct"]-a["correct"])/a["n"])
    count = sum(v["attempts"] for group in evidence.values() for v in group["stream"].values())
    result={"registration":file_hash(root/"registration.json"),"engineering":method["engineering"],
            "new_geometries":len(seen)-initial_count,"prior_geometries":initial_count,"ledger_operations":count,
            "primary":{"pp":round(mean(differences),6),"history_pp":differences,"interval_pp":bootstrap(differences)},
            "pooled":total,"histories":evidence}
    put(output,result)
    print("Primary",result["primary"],"ledger",count,flush=True)
    for metric,h in total.items():
        print(metric, {arm:{k:v for k,v in row.items() if k in ("all","transfer","table/transfer","dsl/transfer")}
                       for arm,row in h.items()},flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    score(a.study,a.output)


if __name__=="__main__":
    main()
