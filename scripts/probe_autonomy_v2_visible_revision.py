"""Counterfactual action probes for already visible revisions in sealed traces."""

from argparse import ArgumentParser
from pathlib import Path

from model_process import ProcessStore
from model_process.residency import ResidentSlot
from scripts.autonomy_dual_project_world import Filing, canonical, fingerprint, make_world
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.run_autonomy_dual_project_action_interventions import rules_for
from scripts.run_autonomy_v2_direct_duties import action_request, digest, read, save


def cases(evidence, registration, diagnostic):
    old = read(diagnostic)["model-self"]["records"]
    wanted = {(r["history"],r["id"]) for r in old if r["visible_public_fit"] is False}
    requests = {}
    for spec in read(registration)["histories"]:
        tape = evidence / f"{spec['id']}-model-self"
        events = [*read(tape/"first.json"),*read(tape/"last.json")]
        world = make_world(spec["seed"],periods=16,calendar=spec["style"])
        filing = Filing(world,evidence/"objects",read_only=True)
        for row in events:
            view = filing.view()
            current = rules_for(view)
            head = row["decision"]
            for job in view["jobs"]:
                token = spec["id"],job["id"]
                if token not in wanted or token in requests or job["draft"] is None:
                    continue
                rule = current.get(job["id"])
                edit = {"kind":"draft","id":job["id"],"rule":rule}
                if rule is None or job["draft"]["rule"] == rule or edit not in head["options"]:
                    continue
                if view["clock"] + 1 > job["due"]:
                    continue
                target = next((j for j in view["jobs"] if j["id"]==head["focus"]),None)
                original = action_request(view,head["options"],target,head["p"])
                assert fingerprint(original)==head["choice"]["request"]
                instruction = (f"Visible required revision: change {job['id']} to "
                               f"{canonical(rule).decode()} before filing by clock {job['due']}.")
                named = original | {"text":original["text"].replace("State: ",instruction+"\nState: ",1)}
                requests[token] = {
                    "history":spec["id"],"job":job["id"],"clock":view["clock"],"required_action":edit,
                    "remaining":job["due"]-view["clock"]+1,"options":head["options"],
                    "baseline":original,"emphasized":named,"recorded_logits":head["choice"]["logits"],
                }
            assert filing.step(row["step"]["operation"])==row["step"]
    return sorted(wanted), [requests[key] for key in sorted(requests)]


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("evidence","registration","diagnostic","weights","source","launcher","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("site","library"):
        p.add_argument("--"+name,type=Path,action="append",default=[])
    args=p.parse_args()
    sought, study=cases(args.evidence,args.registration,args.diagnostic)
    root=args.output
    root.mkdir()
    save(root/"requests.json",{"targeted":sought,"feasible":study,"frozen_trajectory":digest(args.registration)})
    assert study
    store=ProcessStore(root/"store")
    actor="sealed-v2-revision-probe"
    workers=QwenWorkers(root,args.source.resolve(),
                        (args.registration,args.diagnostic,store.root/"metadata.sqlite"),
                        {actor:{"seed":59231,"arm":"revision-probe"}},args,
                        worker_module="scripts.run_autonomy_v2_direct_duties")
    outcomes=[]
    with ResidentSlot(store,workers.launch) as slot:
        active=slot.activate(actor,goals={"task":"read-only unchanged-world action comparison"})
        for i,item in enumerate(study):
            order=("baseline","emphasized") if i%2==0 else ("emphasized","baseline")
            response={name:active.infer(canonical(item[name]).decode()) for name in order}
            assert response["baseline"]["logits"]==item["recorded_logits"]
            options=item["options"]
            chosen={}
            for name,row in response.items():
                assert row["padded_positions"]==item[name]["width"]
                code=max(range(len(options)),key=row["logits"].__getitem__)
                chosen[name]=options[code]
            outcomes.append({"history":item["history"],"job":item["job"],"clock":item["clock"],
                             "required_action":item["required_action"],"actual_choices":chosen,
                             "measurements":response})
    report={"total_unfiled_visibly_wrong":len(sought),"feasible_snapshots":len(outcomes),
            "baseline_corrective_edits":sum(row["actual_choices"]["baseline"]==row["required_action"] for row in outcomes),
            "emphasized_corrective_edits":sum(row["actual_choices"]["emphasized"]==row["required_action"] for row in outcomes),
            "actual_worker":list(workers.evidence(3)),"outcomes":outcomes}
    save(root/"result.json",report)
    print(canonical({k:v for k,v in report.items() if k not in ("outcomes","actual_worker")}).decode(),flush=True)


if __name__=="__main__":
    main()
