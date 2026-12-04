"""Fork held-off deployments using the already-sealed development scores by identity."""

from argparse import ArgumentParser
from pathlib import Path

from model_process import ProcessStore
from scripts.capture_autonomy_v2_authored_filings import EXPERTS, HISTORY_SIZE
from scripts.run_autonomy_v2_authored_filings import interval
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.run_autonomy_v2_receipt_review import FROZEN, LEARNED
from scripts.verify_autonomy_v2_receipt_review import store_pointers, verified_object


def choices(development):
    return {
        actor: LEARNED if evidence[LEARNED]<min(evidence[FROZEN],evidence["external"]) else FROZEN
        for actor,evidence in development["by_author"].items()
    }


def apply(root,output,check_only=False):
    gate_path = root/"development-gate"/"sealed.json"
    gate = read(gate_path)
    selected = choices(gate)
    assert set(selected)==set(EXPERTS)
    registered = read(root/"registration.json")
    parent = read(root/"captured"/"sealed.json")
    source = root/"captured"/"store"/"objects"
    if check_only:
        before = read(output/"publication.json")
        assert before["development_seal"]==digest(gate_path) and before["choices"]==selected
    else:
        output.mkdir()
        store = ProcessStore(output/"store")
        for actor,kind in selected.items():
            ident = f"local-gate-{actor}"
            states = {mode:{name:verified_object(source,key).read_bytes() for name,key in parent["sources"][f"{mode}-{actor}"].items()}
                      for mode in (FROZEN,kind)}
            metadata = {"development_seal":digest(gate_path),"objective":"own held-development Brier"}
            initial = store.spawn(ident,registered["base"],states[FROZEN],metadata)
            if kind==LEARNED:
                store.publish(ident,initial,states[kind],{"kind":"individual development acceptance",
                             "scores":gate["by_author"][actor]},metadata)
        save(output/"publication.json",{"choices":selected,"development_seal":digest(gate_path)})
    pointers = store_pointers(output/"store"/"metadata.sqlite")
    objects = output/"store"/"objects"
    manifests = {}
    for actor,kind in selected.items():
        ident = f"local-gate-{actor}"
        head,tick = pointers[ident]
        commit = read(verified_object(objects,head))
        assert commit["objects"]==parent["sources"][f"{kind}-{actor}"]
        assert commit["process_id"]==ident and tick==1+int(kind==LEARNED)
        if tick==2:
            before = read(verified_object(objects,commit["parent"]))
            assert before["objects"]==parent["sources"][f"{FROZEN}-{actor}"]
        manifests[actor] = {"head":head,"generation":tick}
    baseline = read(root/"filings"/"summary.json")
    original = "own" if gate["selected"]==LEARNED else "raw"
    applied = {actor:"own" if kind==LEARNED else "raw" for actor,kind in selected.items()}
    def gain(history,comp):
        return sum(history["delivery"][f"{a}-{mode}"]["accepted"]-history["delivery"][f"{a}-{comp}"]["accepted"]
                   for a,mode in applied.items())
    comparisons = {label:interval(baseline["histories"],lambda h:gain(h,arm),100/(2*HISTORY_SIZE))
                   for label,arm in (("pooled",original),("public","public"),("external","external"))}
    result = {"current":manifests,"selected":selected,"comparison_pp":comparisons,
              "delivery":{a:baseline["delivery"][f"{a}-{arm}"]["accepted"] for a,arm in applied.items()},
              "score":digest(root/"filings"/"summary.json")}
    if check_only:
        assert result==read(output/"summary.json")
    else:
        save(output/"summary.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--replay",action="store_true")
    a = p.parse_args()
    apply(a.root,a.output,a.replay)
