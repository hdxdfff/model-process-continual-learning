"""Transfer sealed numeric operator weights into fresh actual v2 report filings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import fsum
from os import getpid
from pathlib import Path
from random import Random
from secrets import randbelow
from subprocess import check_output
from sys import stderr

from model_process import ModelProcess, ProcessStore
from model_process.isolated_backend import serve_backend
from scripts.autonomy_dual_project_world import make_world
from scripts.autonomy_v2_authored_world import AuthoredFiling
from scripts.capture_autonomy_v2_authored_filings import CHECK_BUDGET, COHORTS, HISTORY_SIZE, STYLES, task_geometry
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_v2_calibration import (
    CLOCKS_PER_CHECK, CONFIDENCE_CUTS, PRIOR_WEIGHT, VARIANTS, adjusted, fit_residual, pace,
)
from scripts.model_process_v2_budget_valuation import (
    VALUED_VARIANTS, VALUE_COHORTS, development_samples, fit_future_values, future_row,
)
from scripts.model_process_v2_neural_author import NeuralAuthor, VERSION
from scripts.run_autonomy_v2_authored_filings import advance, delivery_counts, feature, independent_receipts, interval
from scripts.run_model_process_numeric_cell import encode, learned_digest, worker_start
from scripts.run_model_process_paid_binding import payload
from scripts.run_model_process_step_feedback import best
from scripts.run_targeted_table_confirmatory_audit import new_table
from scripts.verify_autonomy_v2_complementary_self_assessment import expected
from scripts.verify_model_process_cycle_study import read


MODULE="scripts.run_model_process_v2_neural_author"
FILES=("scripts/model_process_v2_neural_author.py","scripts/run_model_process_v2_neural_author.py",
    "scripts/model_process_numeric_cell.py","scripts/run_model_process_numeric_cell.py",
    "scripts/run_autonomy_v2_authored_filings.py","scripts/autonomy_v2_authored_world.py",
    "scripts/capture_autonomy_v2_authored_filings.py","scripts/run_targeted_table_confirmatory_audit.py",
    "scripts/autonomy_dual_project_world.py","scripts/verify_autonomy_dual_project.py",
    "src/model_process/runtime.py","src/model_process/isolated_backend.py","docs/model-process-v2-neural-author.md",
    "scripts/model_process_v2_calibration.py","docs/model-process-v2-calibrated-filing.md",
    "scripts/model_process_v2_budget_valuation.py","scripts/audit_model_process_v2_authored_capacity.py",
    "scripts/analyze_autonomy_filing_delayed_bound.py","scripts/analyze_autonomy_filing_information_bound.py",
    "docs/model-process-v2-budget-valuation.md")
OUTPUTS=("trained-own","trained-public","trained-peer","frozen-public")


def hashes():
    return {name:file_hash(Path(name)) for name in FILES}


def import_weights(numeric,root):
    proof=read(numeric/"verification.json")
    registry=read(numeric/"registration.json")
    assert proof["verified"] and proof["registration"]==file_hash(numeric/"registration.json")
    sources=[]
    for record in registry["cohorts"]:
        if record["regime"]!="crossed":
            continue
        seed=record["seed"]
        folder=numeric/"runs"/str(seed)/"shared-trace"
        seal=read(folder/"sealed.json")
        last=seal["resume"][-1]
        commit,state=payload(folder,last["head"])
        assert commit["objects"]==last["state"] and seal["predictions"]==file_hash(folder/"forecasts.json")
        destination=root/"sources"/str(seed)
        destination.mkdir(parents=True)
        for name,blob in state.items():
            (destination/name).write_bytes(blob)
        expected_parts={key:file_hash(destination/key) for key in state}
        assert expected_parts==commit["objects"]
        sources.append({"seed":seed,"head":last["head"],"objects":expected_parts})
    assert len(sources)==3
    return sources


def register(args):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root=args.output
    root.mkdir()
    sources=import_weights(args.numeric,root)
    before=read(args.prior/"registration.json")
    old_public=args.prior/"public.json"
    assert file_hash(old_public)==before["public"]
    excluded=set(before["prior_geometries"])
    excluded.update(task_geometry(row["question"]) for row in read(old_public))
    follow_up = None
    used = set()
    if args.follow_up is not None:
        earlier = args.follow_up
        pre = read(earlier / "registration.json")
        recap = read(earlier / "delivery/verification.json")
        earlier_source = file_hash(earlier / "registration.json")
        assert recap["verified"] and recap["registration"] == earlier_source
        assert file_hash(earlier / "public.json") == pre["public"]
        earlier_private = read(earlier / "evaluator.json")
        assert file_hash(earlier / "evaluator.json") == pre["private"]
        excluded.update(row["geometry"] for row in read(earlier / "public.json"))
        used.update(row["seed"] for row in earlier_private["histories"])
        follow_up = {
            "earlier": earlier_source,
            "earlier_result": file_hash(earlier / "delivery/verification.json"),
            "calibration_cutpoints": CONFIDENCE_CUTS,
            "prior_weight": PRIOR_WEIGHT,
            "clocks_per_check": CLOCKS_PER_CHECK,
            "variants": VARIANTS,
        }
    ancestor_registrations = {}
    for ancestor in args.exclude_study:
        pinned = read(ancestor / "registration.json")
        assert file_hash(ancestor/"public.json")==pinned["public"]
        assert file_hash(ancestor/"evaluator.json")==pinned["private"]
        excluded.update(pinned.get("excluded", ()))
        excluded.update(row["geometry"] for row in read(ancestor/"public.json"))
        used.update(row["seed"] for row in read(ancestor/"evaluator.json")["histories"])
        ancestor_registrations[ancestor.name] = file_hash(ancestor/"registration.json")
    cohorts = VALUE_COHORTS if args.budget_valuation else COHORTS
    assert not args.budget_valuation or (follow_up and len(ancestor_registrations)>=2)
    seen=set(excluded)
    public=[]
    private={"histories":[],"expected":{}}
    for partition,count in cohorts:
        for i in range(count):
            style=STYLES[int(i>=count//2)]
            seed=randbelow(2**62-1)+1
            while seed in used:
                seed=randbelow(2**62-1)+1
            used.add(seed)
            rng=Random(f"{VERSION}:{seed}")
            tasks=[(f,v) for f in (0,1) for v in range(4) for _ in range(4)]
            rng.shuffle(tasks)
            name=f"{partition}-{i+1:02d}"
            world=make_world(seed,periods=16,calendar=style)
            for job,(family,digit) in zip(world["jobs"],tasks,strict=True):
                while True:
                    _,_,question=new_table(rng,family,digit)
                    shape=task_geometry(question)
                    if shape not in seen:
                        seen.add(shape)
                        break
                from hashlib import sha256
                row={"history":name,"job":job["id"],"id":sha256(question.encode()).hexdigest(),
                     "question":question,"geometry":shape,"family":family}
                assert expected(row)==str(digit)
                public.append(row)
                private["expected"][row["id"]]=str(digit)
            private["histories"].append({"history":name,"seed":seed,"cohort":partition,"style":style})
    put(root/"public.json",public)
    put(root/"evaluator.json",private)
    (root/"evaluator.json").chmod(0o600)
    registration = {"version":VERSION,"files":hashes(),"weights":sources,
        "numeric_parent":file_hash(args.numeric/"registration.json"),"prior":file_hash(args.prior/"registration.json"),
        "excluded":sorted(excluded),"public":file_hash(root/"public.json"),"private":file_hash(root/"evaluator.json"),
        "follow_up": follow_up,
        "runtime":"same visible v2 planning and physical receiver; authors use learned numeric operators",
        "compare":"same learned author own probability vs public difficulty; full symbolic author reference"}
    if args.budget_valuation:
        registration["budget_valuation"] = {
            "cohorts":cohorts,"ancestors":ancestor_registrations,"variants":VALUED_VARIANTS,
            "conditions":["same job clocks, receipt delays and eight checks","continuation fitted only on development"],
            "primary":"calibrated own forecast with future budget against symbolic references with the same absolute quota",
            "threshold_delivery_pp":5,
        }
    put(root/"registration.json",registration)
    print("V2 TRANSFER REGISTERED",file_hash(root/"registration.json"),len(public),flush=True)


def worker(args):
    import torch
    from model_process.isolated_backend import serve_backend

    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("DENIED",path.name,file=stderr,flush=True)
        else:
            raise AssertionError("worker could read evaluator")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("CPU READY",getpid(),file=stderr,flush=True)
    serve_backend(NeuralAuthor(args.seed))


def capture(args,reg):
    root=args.output
    public_path=root/"public.json"
    assert file_hash(public_path)==reg["public"]
    public=read(public_path)
    for registered in reg["weights"]:
        seed=registered["seed"]
        for mode in ("trained","frozen"):
            folder=root/"capture"/str(seed)/mode
            folder.mkdir(parents=True)
            store=ProcessStore(folder/"state")
            protected=[root/"registration.json",root/"evaluator.json",store.root/"metadata.sqlite"]
            private=root/"sources"/str(seed)
            protected.extend(private/name for name in registered["objects"])
            forecasts,workers=[],[]
            for number,block in enumerate((public[:len(public)//2],public[len(public)//2:]),1):
                engine,log=worker_start(args,folder,seed,mode,number,protected,module=MODULE)
                with engine:
                    if number==1:
                        if mode=="trained":
                            snap={name:(private/name).read_bytes() for name in registered["objects"]}
                            engine.restore(snap)
                            assert learned_digest(engine)==registered["objects"]
                        process=ModelProcess.spawn(store,engine,"v2-"+mode,{"provenance":registered["head"]})
                        exact=learned_digest(engine)
                    else:
                        process=ModelProcess.resume(store,"v2-"+mode,engine)
                        assert learned_digest(engine)==exact
                        question=encode({"questions":[public[0]["question"]]})
                        assert process.infer(question)==[forecasts[0]]
                    for offset in range(0,len(block),16):
                        batch=[row["question"] for row in block[offset:offset+16]]
                        out=process.infer(encode({"questions":batch}))
                        assert all(len(p)==4 and abs(fsum(p)-1)<1.e-8 for p in out)
                        forecasts.extend(out)
                    pid=engine.pid
                    process.hibernate()
                assert not Path(f"/proc/{pid}").exists()
                assert log.read_text().count("DENIED ")==len(protected) and engine.worker_pid==pid
                workers.append({"pid":pid,"log":file_hash(log),"denied":len(protected),"head":process.commit})
            assert workers[0]["pid"]!=workers[1]["pid"]
            put(folder/"outputs.json",{"provenance":registered["head"],"workers":workers,"state":exact,
                                       "first":forecasts,"registration":file_hash(root/"registration.json")})
            print("V2 AUTHOR SEALED",seed,mode,len(forecasts),flush=True)
    produced={path.relative_to(root).as_posix():file_hash(path) for path in (root/"capture").glob("*/*/outputs.json")}
    assert len(produced)==6
    put(root/"capture-seal.json",produced)


def fit(public,answers):
    by_family,by_group=defaultdict(list),defaultdict(list)
    for i,row in enumerate(public):
        if not row["history"].startswith("development-"):
            continue
        correct=str(best(answers[i]))==expected(row)
        by_family[row["family"]].append(correct)
        by_group[feature(row)].append(correct)
    assert sum(map(len,by_family.values()))==128
    families={family:(sum(ys)+4)/(len(ys)+8) for family,ys in by_family.items()}
    groups={name:(sum(ys)+8*families[int(name.startswith("filter"))])/(len(ys)+8)
            for name,ys in by_group.items()}
    return families,groups


def outcome(root,reg,*,replay=False):
    sealing=read(root/"capture-seal.json")
    assert len(sealing)==6 and all(file_hash(root/file)==value for file,value in sealing.items())
    assert file_hash(root/"evaluator.json")==reg["private"] and file_hash(root/"public.json")==reg["public"]
    public,private=read(root/"public.json"),read(root/"evaluator.json")
    shapes=[task_geometry(row["question"]) for row in public]
    assert shapes==[row["geometry"] for row in public] and len(shapes)==len(set(shapes))
    assert set(shapes).isdisjoint(reg["excluded"])
    forecasts,priors={},{}
    seeds=[p["seed"] for p in reg["weights"]]
    for actor in seeds:
        for mode in ("trained","frozen"):
            path=root/"capture"/str(actor)/mode/"outputs.json"
            row=read(path)
            assert row["registration"]==file_hash(root/"registration.json") and len(row["first"])==len(public)
            assert row["workers"][0]["pid"]!=row["workers"][1]["pid"]
            for i,worker in enumerate(row["workers"],1):
                log=path.parent/f"worker-{i}.log"
                assert file_hash(log)==worker["log"] and log.read_text().count("DENIED ")==worker["denied"]
            forecasts[actor,mode]=row["first"]
            priors[actor,mode]=fit(public,row["first"])
    index=defaultdict(list)
    for i,row in enumerate(public):
        index[row["history"]].append(i)
    follow_up = reg.get("follow_up")
    variants = OUTPUTS + VARIANTS if follow_up else OUTPUTS
    valuation = reg.get("budget_valuation")
    if valuation:
        assert valuation["variants"] == list(VALUED_VARIANTS)
        variants += VALUED_VARIANTS
    residuals = {}
    if follow_up:
        assert follow_up["variants"] == list(VARIANTS)
        for j, seed in enumerate(seeds):
            peer = seeds[(j+1) % len(seeds)]
            author = forecasts[seed, "trained"]
            residuals[seed] = (
                fit_residual(public, author, author, expected, best),
                fit_residual(public, author, forecasts[peer, "trained"], expected, best),
            )
    folder=root/"delivery"
    store=folder/"objects"
    if not replay:
        folder.mkdir()
        store.mkdir()
    future = {}
    if valuation:
        training = development_samples(public,private,{seed:forecasts[seed,"trained"] for seed in seeds})
        future={identifier:fit_future_values(rows) for identifier,rows in training.items()}
        values_path=folder/"development-future-values.json"
        if replay:
            assert encode(future)==encode(read(values_path))
        else:
            put(values_path,future)
    histories,objects=[],set()
    for history in private["histories"]:
        if history["cohort"]!="sealed":
            continue
        world=make_world(history["seed"],periods=16,calendar=history["style"])
        world["check_limit"]=CHECK_BUDGET
        rows=[public[i] for i in index[history["history"]]]
        assert [r["job"] for r in rows]==[job["id"] for job in world["jobs"]]
        truth=[expected(row) for row in rows]
        assert truth==[private["expected"][row["id"]] for row in rows]
        assert Counter((row["family"],y) for row,y in zip(rows,truth,strict=True))=={
               (family,str(c)):4 for family in (0,1) for c in range(4)}
        for job,row,y in zip(world["jobs"],rows,truth,strict=True):
            job["problem"]=row
            job["finding"]=y
        parts=[]
        for j,seed in enumerate(seeds):
            peer=seeds[(j+1)%len(seeds)]
            values={}
            findings={}
            probabilities={"own":[],"peer":[],"public":[]}
            if follow_up:
                probabilities.update(calibrated=[], calibrated_peer=[])
            for mode in ("trained","frozen"):
                fam,groups=priors[seed,mode]
                guesses={}
                selection={}
                for i,row,y in zip(index[history["history"]],rows,truth,strict=True):
                    guess=forecasts[seed,mode][i]
                    digit=best(guess)
                    selected=row["job"]
                    selection[selected]=str(digit)
                    q=groups.get(feature(row),fam[row["family"]])
                    guesses[selected]={"public":q,"own":guess[digit],"peer":forecasts[peer,"trained"][i][digit]}
                    if mode=="trained":
                        if follow_up:
                            own_fit, peer_fit = residuals[seed]
                            guesses[selected].update(
                                calibrated=adjusted(row, guess[digit], q, own_fit),
                                calibrated_peer=adjusted(row, guesses[selected]["peer"], q, peer_fit),
                            )
                        for name in probabilities:
                            probabilities[name].append((guesses[selected][name]-int(str(digit)==y))**2)
                findings[mode]=sum(a==b for a,b in zip(selection.values(),truth,strict=True))
                values[mode]=(selection,guesses)
            outcomes={}
            for variant in variants:
                mode,policy=variant.split("-")
                picks,prob=values[mode]
                save_dir=folder/f"{history['history']}-{seed}-{variant}"
                table = future[str(seed)] if policy.endswith("_tail") else None
                result,docs=case(world,store,picks,prob,policy,save_dir,replay,table=table)
                outcomes[variant]=result
                objects.update(docs)
            parts.append({"seed":seed,"first":findings,"delivery":outcomes,
                          "brier":{k:round(fsum(v)/len(v),12) for k,v in probabilities.items()}})
        exact={r["job"]:v for r,v in zip(rows,truth,strict=True)}
        perfect={r["job"]:{"public":1.0} for r in rows}
        result,files=case(world,store,exact,perfect,"symbolic",folder/(history["history"]+"-symbolic"),replay)
        objects.update(files)
        row = {**history,"actors":parts,"symbolic":result}
        if follow_up:
            result, files = case(world, store, exact, perfect, "symbolic_paced",
                                 folder / (history["history"] + "-symbolic_paced"), replay)
            row["symbolic_paced"] = result
            objects.update(files)
        if valuation:
            result,files=case(world,store,exact,perfect,"symbolic_tail",
                              folder/(history["history"]+"-symbolic_tail"),replay,table=future["symbolic"])
            row["symbolic_tail"]=result
            objects.update(files)
        histories.append(row)
        print("V2 TRANSFER DELIVERED",history["history"],flush=True)
    expected_count=dict(valuation["cohorts"])["sealed"] if valuation else 8
    assert len(histories)==expected_count and objects=={p.name for p in store.glob("*.docx")}
    output=report(histories,objects,root,variants)
    if replay:
        assert read(folder/"verification.json")==output
    else:
        put(folder/"verification.json",output)
    print("V2 TRANSFER VERIFIED",file_hash(folder/"verification.json"),flush=True)


def case(world,objects,picks,prob,mode,folder,replay, *, table=None):
    engine=AuthoredFiling(world,objects,picks,read_only=replay)
    if not replay:
        folder.mkdir()
    paced = mode.endswith("_paced")
    name = mode.removesuffix("_paced").removesuffix("_tail")
    continuation = None if table is None else lambda clock, budget:future_row(table,clock,budget)
    trace,midpoint,end=advance(engine,prob,name,None if replay else folder,
                              budget_at_clock=pace if paced else None,future_budget=continuation)
    if replay:
        assert trace==read(folder/"events.json") and end==read(folder/"end.json")
        assert encode(midpoint)==encode(read(folder/"midpoint.json"))
    else:
        put(folder/"events.json",trace)
        put(folder/"end.json",end)
    docs,independent=independent_receipts(world,objects,trace,picks)
    assert independent==end
    return delivery_counts(world,trace,end),docs


def report(histories,objects,root,variants):
    totals={name:Counter() for name in variants}
    for row in histories:
        for actor in row["actors"]:
            for name,meter in actor["delivery"].items():
                totals[name].update({k:v for k,v in meter.items() if k!="actions"})
    gain={}
    for control in ("trained-public","trained-peer","frozen-public"):
        gain[control]=interval(histories,lambda r:sum(a["delivery"]["trained-own"]["accepted"]-
                                  a["delivery"][control]["accepted"] for a in r["actors"]),100/(3*HISTORY_SIZE))
    gain["symbolic"]=interval(histories,lambda r:sum(a["delivery"]["trained-own"]["accepted"]
                                             for a in r["actors"])-3*r["symbolic"]["accepted"],100/(3*HISTORY_SIZE))
    calibration={key:round(fsum(a["brier"][key] for row in histories for a in row["actors"])/(3*len(histories)),12)
                 for key in ("own","public","peer")}
    loss_effects={key:interval(histories,lambda r:fsum(a["brier"][key]-a["brier"]["own"] for a in r["actors"])/3,1)
                  for key in ("public","peer")}
    additional = {}
    if "trained-calibrated" in variants:
        def compare(row, experiment, control):
            return sum(actor["delivery"][experiment]["accepted"] - actor["delivery"][control]["accepted"]
                       for actor in row["actors"])

        comparisons = (
            ("trained-calibrated", "trained-own"),
            ("trained-calibrated", "trained-public"),
            ("trained-calibrated", "trained-calibrated_peer"),
            ("trained-own_paced", "trained-own"),
            ("trained-public_paced", "trained-public"),
            ("trained-calibrated_paced", "trained-calibrated"),
            ("trained-calibrated_paced", "trained-public_paced"),
        )
        additional["follow_up_gain"] = {
            experiment + "/" + control: interval(
                histories, lambda row: compare(row, experiment, control), 100/(3*HISTORY_SIZE))
            for experiment, control in comparisons
        }
        additional["follow_up_brier_gain"] = {
            key: interval(histories, lambda row: fsum(a["brier"][key] - a["brier"]["calibrated"]
                          for a in row["actors"])/3, 1)
            for key in ("own", "public", "calibrated_peer")
        }
        additional["symbolic_paced"] = sum(row["symbolic_paced"]["accepted"] for row in histories)
        for key in ("calibrated", "calibrated_peer"):
            calibration[key] = round(fsum(a["brier"][key] for row in histories for a in row["actors"])
                                     /(3*len(histories)), 12)
    if "trained-calibrated_tail" in variants:
        valued = "trained-calibrated_tail"
        metric=("accepted","last_quarter","used","duplicates","rejected")
        additional["symbolic_tail"]={f:sum(r["symbolic_tail"][f] for r in histories) for f in metric}
        additional["future_values"]=file_hash(root/"delivery/development-future-values.json")
        additional["budget_valuation_gain"]={
            control:interval(histories,lambda row:compare(row,valued,control),100/(3*HISTORY_SIZE))
            for control in ("trained-calibrated","trained-public_tail","trained-calibrated_peer_tail")
        }
        for control in ("symbolic","symbolic_paced","symbolic_tail"):
            additional["budget_valuation_gain"][control]=interval(histories,lambda row:sum(
                a["delivery"][valued]["accepted"] for a in row["actors"]
            )-3*row[control]["accepted"],100/(3*HISTORY_SIZE))
    return {"verified":True,**additional,"registration":file_hash(root/"registration.json"),"capture":file_hash(root/"capture-seal.json"),
            "histories":histories,"totals":totals,"gain":gain,"confidence_brier":calibration,
            "brier_comparison_minus_own":loss_effects,"documents":len(objects),
            "symbolic":sum(r["symbolic"]["accepted"] for r in histories),
            "drafts":{name:sum(a["first"][name] for r in histories for a in r["actors"]) for name in ("trained","frozen")}}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","capture","score","replay","worker"))
    for leaf in ("output","numeric","prior","follow-up","source","launcher"):
        cli.add_argument("--"+leaf,type=Path)
    for leaf in ("site","library","private","exclude-study"):
        cli.add_argument("--"+leaf,type=Path,action="append",default=[])
    cli.add_argument("--budget-valuation",action="store_true")
    cli.add_argument("--seed",type=int)
    cli.add_argument("--arm")
    args=cli.parse_args()
    if args.mode=="worker":
        worker(args)
    elif args.mode=="register":
        register(args)
    else:
        reg=read(args.output/"registration.json")
        assert reg["files"]==hashes()
        if args.mode=="capture":
            capture(args,reg)
        else:
            outcome(args.output,reg,replay=args.mode=="replay")
