"""Spend a fixed verification budget on a fresh model-process stream."""

from argparse import ArgumentParser
from contextlib import contextmanager
from json import loads
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from sqlite3 import connect
from statistics import mean
from subprocess import PIPE, Popen, check_output
from sys import executable, stdin, stdout

from mpbench.h1_workload import LABELS
from scripts.audit_model_process_readout_state import cases
from scripts.audit_model_process_semantic_transfer import bootstrap
from scripts.autonomy_dual_project_world import canonical
from scripts.model_process_cycle_workload import PROTOCOLS, file_hash, fingerprint, put, seal_reads
from scripts.model_process_instance_forecast import ROLES, independent_answers, load_split, probability, public_rows, registry
from scripts.run_model_process_instance_forecast import add_panel, capture, method
from scripts.verify_model_process_cycle_study import read


LANE = "verification"
BLOCK = 4
QUESTIONS = 48
CUT = 24
SIGNALS = ("public", "raw-probability", "output", "internal")
ARMS = ("last", "random", *SIGNALS)
FILES = ("scripts/run_model_process_verification_allocation.py","docs/model-process-verification-allocation.md")


def config(root):
    entry = root/LANE/"budget-method.json"
    spec = read(entry)
    assert spec["files"] == {name:file_hash(Path(name)) for name in FILES}
    assert spec["model_method"] == file_hash(root/"method.json")
    assert spec["calibration"] == file_hash(root/"calibration.json")
    assert registry(root,LANE)[1]["budget_method"] == file_hash(entry)
    return spec


def signals(row, calibration):
    return {"raw-probability":max(row["p"]),**{
        arm:probability(calibration["arms"][arm]["weights"],row,arm)
        for arm in ("public","output","internal")
    }}


def cutoffs(root):
    policy = read(root/"calibration.json")
    estimates = {mode:[] for mode in SIGNALS}
    for _, paired, _ in load_split(root,"dev",scoring=False):
        for rows in paired.values():
            for row in rows:
                if row["view"] == "verbal":
                    for mode,value in signals(row,policy).items():
                        estimates[mode].append(value)
    return {mode:sorted(row)[len(row)//4] for mode,row in estimates.items()}


def register(root):
    method(root)
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    previous = registry(root,"held-far")[1]
    excluded = set(read(root/"held-exclusions.json")["far"])
    assert len(excluded) == 10461
    for entry in previous["pairs"]:
        observed = root/"held-far"/"panels"/entry["id"]/"public.json"
        assert file_hash(observed) == entry["public"]
        for _,shape in independent_answers(read(observed)).values():
            assert shape not in excluded
            excluded.add(shape)
    assert len(excluded)==10605
    output=root/LANE
    output.mkdir()
    put(output/"excluded.json",sorted(excluded))
    put(output/"budget-method.json",{"files":{name:file_hash(Path(name)) for name in FILES},
                                      "calibration":file_hash(root/"calibration.json"),
                                      "model_method":file_hash(root/"method.json"),"cutoffs":cutoffs(root),
                                      "prior":file_hash(output/"excluded.json"),"block":BLOCK,"stop":CUT,
                                      "arms":ARMS,"primary":"internal vs raw probability total success with 12 checks"})
    mask = set()
    while len(mask)<3:
        mask.add(4_327_000_000+randbelow(400_000))
    nonce=token_hex(24)
    dummy={p:dict(zip(map(str,range(4)),LABELS,strict=True)) for p in PROTOCOLS}
    entries=[]
    for seed, source in zip(sorted(mask),previous["pairs"],strict=True):
        rows,_=cases(seed,nonce,excluded,dummy)
        panel={"far":[item["task"] for item in rows],"near":[]}
        entries.append(add_panel(root,LANE,str(seed),panel,source["weights"]))
    assert len(excluded)==10605+3*QUESTIONS
    put(output/"registration.json",{"method":file_hash(root/"method.json"),
                                      "budget_method":file_hash(output/"budget-method.json"),
                                      "nonce":nonce,"pairs":entries})
    print("Budget verification registered",file_hash(output/"registration.json"),sorted(mask),flush=True)


def authority_data(root, open_truth):
    values = {}
    _, spec = registry(root,LANE)
    for pair in spec["pairs"]:
        key=pair["id"]
        folder=root/LANE/"panels"/key
        public=folder/"public.json"
        assert file_hash(public)==pair["public"]
        panel=read(public)
        order=[identity for identity,_,_ in public_rows(panel)]
        assert len(order)==QUESTIONS
        expected=None
        if open_truth:
            truth=folder/"truth.json"
            assert file_hash(truth)==pair["truth"]
            expected=read(truth)
            assert expected==independent_answers(panel)
        values[key]=(order,expected)
    return values


def packet(stream,value):
    stream.write(canonical(value).decode()+"\n")
    stream.flush()


def read_packet(stream):
    text=stream.readline()
    if not text:
        raise EOFError("verification service closed before providing a receipt")
    return loads(text)


def transact(db, request, possible):
    fields={"history","role","arm","position","task","draft","check"}
    assert set(request)==fields
    history, role, arm = (request[k] for k in ("history","role","arm"))
    assert history in possible and role in ROLES and arm in ARMS
    cursor, draft, choice = (request[k] for k in ("position","draft","check"))
    order,truth=possible[history]
    assert type(cursor) is int and 0<=cursor<len(order) and request["task"]==order[cursor]
    assert type(draft) is int and 0<=draft<4 and type(choice) is bool
    track="/".join((history,role,arm))
    encoded=canonical(request)
    with db:
        prior=db.execute("SELECT request, receipt FROM actions WHERE track=? AND position=?",(track,cursor)).fetchone()
        if prior:
            assert prior[0]==encoded
            return loads(prior[1])
        ready=db.execute("SELECT COUNT(*) FROM actions WHERE track=?",(track,)).fetchone()[0]
        assert ready==cursor
        previous=db.execute("SELECT COALESCE(SUM(cost),0) FROM actions WHERE track=? AND position>=?",
                            (track,cursor//BLOCK*BLOCK)).fetchone()[0]
        assert previous+int(choice)<=1
        if cursor%BLOCK==BLOCK-1:
            assert previous+int(choice)==1
        receipt=None
        if choice:
            receipt={"task":order[cursor],"digit":truth[order[cursor]][0],
                     "proof":fingerprint(["held-certificate",order[cursor],truth[order[cursor]]])}
        response={"task":order[cursor],"cost":int(choice),"certificate":receipt,
                  "submitted":receipt["digit"] if receipt else draft}
        db.execute("INSERT INTO actions(track,position,cost,request,receipt) VALUES(?,?,?,?,?)",
                   (track,cursor,int(choice),encoded,canonical(response)))
    return response


def service(root):
    config(root)
    possible=authority_data(root,True)
    journal=root/LANE/"authority.sqlite"
    with connect(journal,timeout=10) as db:
        db.execute("CREATE TABLE IF NOT EXISTS actions("
                   "track TEXT NOT NULL, position INTEGER NOT NULL, cost INT NOT NULL,"
                   "request BLOB NOT NULL, receipt BLOB NOT NULL, PRIMARY KEY(track,position))")
        packet(stdout,{"registry":file_hash(root/LANE/"registration.json")})
        for text in stdin:
            request=loads(text)
            if request is None:
                return
            packet(stdout,transact(db,request,possible))


@contextmanager
def authority(root, label):
    flags=[executable,"-B","-m","scripts.run_model_process_verification_allocation","authority","--study",str(root)]
    with (root/LANE/f"service-{label}.log").open("x",encoding="utf-8") as log:
        with Popen(flags,stdin=PIPE,stdout=PIPE,stderr=log,text=True,encoding="utf-8") as child:
            try:
                assert read_packet(child.stdout)=={"registry":file_hash(root/LANE/"registration.json")}
                yield child
                packet(child.stdin,None)
                assert child.wait(timeout=20)==0
            finally:
                if child.poll() is None:
                    child.terminate()


def ask(child, request):
    packet(child.stdin,request)
    return read_packet(child.stdout)


def input_streams(root):
    for entry,paired,_ in load_split(root,LANE,scoring=False):
        for role in ROLES:
            rows = [row for row in paired[role] if row["view"]=="verbal"]
            assert len(rows)==QUESTIONS
            for arm in ARMS:
                yield (entry["id"],role,arm),rows


def actions(key, rows, policy, thresholds):
    history,role,arm=key
    spent=False
    for position,row in enumerate(rows):
        slot=position%BLOCK
        if slot==0:
            spent=False
        if arm in SIGNALS:
            selected=signals(row,policy)[arm]<=thresholds[arm]
        elif arm=="random":
            selected=slot==Random(f"budget-random-v1/{history}/{position//BLOCK}").randrange(BLOCK)
        else:
            selected=False
        check=not spent and (selected or slot==BLOCK-1)
        spent=spent or check
        yield {"history":history,"role":role,"arm":arm,"position":position,"task":row["id"],
               "draft":row["action"],"check":check}


def execute(root):
    state=config(root)
    policy=read(root/"calibration.json")
    target=root/LANE
    assert not (target/"actions.json").exists() and not (target/"authority.sqlite").exists()
    assert state["cutoffs"]==cutoffs(root)
    _, spec=registry(root,LANE)
    denied = seal_reads(target/"panels"/entry["id"]/"truth.json" for entry in spec["pairs"])
    queries={}
    for key,rows in input_streams(root):
        queries["/".join(key)]=list(actions(key,rows,policy,state["cutoffs"]))
    results={}
    pids=[]
    with authority(root,"first") as child:
        pids.append(child.pid)
        for identity,requests in queries.items():
            results[identity]=[ask(child,request) for request in requests[:CUT]]
    repeated=0
    with authority(root,"resume") as child:
        pids.append(child.pid)
        assert len(set(pids))==2
        for identity,requests in queries.items():
            for earlier, original in zip(requests[:BLOCK],results[identity][:BLOCK],strict=True):
                assert ask(child,earlier)==original
                repeated+=1
            results[identity].extend(ask(child,request) for request in requests[CUT:])
    put(target/"actions.json",{"predictions":file_hash(target/"tape.json"),"denied":denied,
                                "service_pids":pids,"idempotent_replays":repeated,
                                "publication":results})
    put(target/"actions-seal.json",{"outputs":file_hash(target/"actions.json"),
                                     "journal":file_hash(target/"authority.sqlite")})
    print("Verification allocations committed",len(results),"processes",pids,"idempotent",repeated,flush=True)


def replay(root, output):
    state=config(root)
    policy=read(root/"calibration.json")
    assert state["cutoffs"] == cutoffs(root)
    target=root/LANE
    publication=read(target/"actions.json")
    assert publication["denied"]==["truth.json"]*3 and publication["predictions"]==file_hash(target/"tape.json")
    assert len(set(publication["service_pids"]))==2 and publication["idempotent_replays"]==144
    seal=read(target/"actions-seal.json")
    assert seal=={"outputs":file_hash(target/"actions.json"),"journal":file_hash(target/"authority.sqlite")}
    possible=authority_data(root,True)
    disjoint=set(read(target/"excluded.json"))
    assert len(disjoint)==10605 and state["prior"]==file_hash(target/"excluded.json")
    for _,truth in possible.values():
        for _,shape in truth.values():
            assert shape not in disjoint
            disjoint.add(shape)
    assert len(disjoint)==10749
    results={}
    database=(target/"authority.sqlite").resolve().as_uri()+"?mode=ro&immutable=1"
    with connect(database,uri=True) as db:
        assert db.execute("SELECT COUNT(*) FROM actions").fetchone()[0]==1728
        for key, rows in input_streams(root):
            path="/".join(key)
            history,role,arm=key
            _,truth=possible[history]
            reconstructed=list(actions(key,rows,policy,state["cutoffs"]))
            logged=list(db.execute("SELECT request,receipt,cost FROM actions WHERE track=? ORDER BY position",(path,)))
            correct, initial, recovered, checked=0,0,0,0
            replies=publication["publication"][path]
            for req, receipt_data, reply in zip(reconstructed,logged,replies,strict=True):
                encoded, recorded, cost=receipt_data
                assert req==loads(encoded) and reply==loads(recorded)
                task=req["task"]
                gold=truth[task][0]
                check=req["check"]
                assert cost==reply["cost"]==int(check)
                assert reply["task"]==task
                if check:
                    assert reply["certificate"]=={"task":task,"digit":gold,
                            "proof":fingerprint(["held-certificate",task,truth[task]])}
                    assert reply["submitted"]==gold
                else:
                    assert reply["certificate"] is None and reply["submitted"]==req["draft"]
                initial+=int(req["draft"]==gold)
                correct+=int(reply["submitted"]==gold)
                recovered+=int(check and req["draft"]!=gold)
                checked+=cost
            assert checked==QUESTIONS//BLOCK and correct==initial+recovered
            results.setdefault(history,{}).setdefault(role,{})[arm]={"answer":correct,"prior":initial,
                                                                      "check":checked,"rescued":recovered}
    total={arm:{field:sum(roles[role][arm][field] for roles in results.values() for role in ROLES)
                for field in ("answer","prior","check","rescued")} for arm in ARMS}
    assert {r["check"] for r in total.values()}=={72}
    assert len({r["prior"] for r in total.values()})==1
    comparisons={}
    for opponent in ARMS[:-1]:
        gains=[100*sum(group[role]["internal"]["answer"]-group[role][opponent]["answer"] for role in ROLES)/(2*QUESTIONS)
               for group in results.values()]
        comparisons[opponent]={"pp":round(mean(gains),8),"history_pp":gains,"interval":bootstrap(gains)}
    tape=read(target/"tape.json")
    forward=sum(len(state) for result in tape["pairs"] for state in result["predictions"].values())
    assert forward==576
    data={"registration":file_hash(target/"registration.json"),"publication":seal["outputs"],"history":results,
          "total":total,"n":288,"compared_with_internal":comparisons,"independent_checks_per_arm":72,
          "candidate_sequences":forward,"verified_transactions":1728,"authority_cold_recovery":True}
    put(output,data)
    print("Budget verdict",total,comparisons,flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for verb in ("register","capture","execute","authority","score"):
        q=sub.add_parser(verb)
        q.add_argument("--study",type=Path,required=True)
        if verb=="capture":
            q.add_argument("--model",type=Path,required=True)
        if verb=="score":
            q.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.study.resolve()
    if a.mode=="register":
        register(root)
    elif a.mode=="capture":
        config(root)
        capture(root,LANE,a.model)
    elif a.mode=="execute":
        execute(root)
    elif a.mode=="authority":
        service(root)
    else:
        replay(root,a.output)


if __name__=="__main__":
    main()
