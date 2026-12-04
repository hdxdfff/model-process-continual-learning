"""Freeze the self-forecast rule before capturing new questions from unseen model states."""

from argparse import ArgumentParser
from hashlib import sha256
from json import loads
from pathlib import Path
from random import Random
from re import findall
from secrets import randbelow, token_hex
from subprocess import check_output
from tarfile import open as open_tar
from time import monotonic

from mpbench.h1_workload import LABELS
from scripts.audit_model_process_readout_state import cases
from scripts.audit_model_process_semantic_transfer import TARGET, near_case, near_geometry, render
from scripts.model_process_cycle_workload import PROTOCOLS, file_hash, fingerprint, put, seal_reads
from scripts.model_process_instance_forecast import (
    BATCH_SIZE, DIMENSIONS, INFERENCE_WIDTH, PENALTIES, PROJECTION_SEED, ROLES, VIEWS,
    calibrate, choose_records, independent_answers, public_rows, registry, summarize_pairs, tape_rows,
)
from scripts.verify_model_process_cycle_study import read, semantics


V2_ARCHIVE = "d10d3269ef90a061cd093e58cd8eb169e8e3a023dc0fc85adafc6898d506ac62"
V2_PLAN = "4e44da0e4e67238a9a0d7e5750adf43238598974a255c48a2d2ea60990dc885e"
SPLITS = ("dev", "held-far", "held-v2")
FILES = (
    "scripts/run_model_process_instance_forecast.py",
    "scripts/model_process_instance_forecast.py",
    "scripts/audit_model_process_readout_state.py",
    "scripts/audit_model_process_semantic_transfer.py",
    "scripts/run_targeted_table_development.py",
    "scripts/run_targeted_table_confirmatory_audit.py",
    "scripts/probe_factorial_bottleneck.py",
    "scripts/model_process_step_backend.py",
    "scripts/model_process_cycle_workload.py",
    "scripts/verify_model_process_cycle_study.py",
    "src/model_process/neural.py",
    "src/mpbench/h1_qwen.py",
    "src/mpbench/h1_workload.py",
    "docs/model-process-instance-forecast.md",
)
V2_INPUTS = ("train.json", "qualify-public.json", "assay-public.json", "training-ledger.json")


def frozen_files():
    return {path:file_hash(Path(path)) for path in FILES}


def method(root):
    saved = read(root/"method.json")
    assert saved["files"] == frozen_files() and saved["revision"] == TARGET
    return saved


def bind_parts(folder, config, tag, base, objects, addressed=False):
    names = {name:digest if addressed else name for name,digest in objects.items()}
    assert {name:file_hash(folder/path) for name,path in names.items()} == objects
    return {"folder":str(folder),"config":config,"tag":tag,"base":base,"objects":objects,"paths":names}


def add_panel(root, split, pair_id, panel, weights):
    folder = root/split/"panels"/pair_id
    folder.mkdir(parents=True)
    keys = independent_answers(panel)
    assert len({x[1] for x in keys.values()}) == len(keys)
    put(folder/"public.json", panel)
    put(folder/"truth.json", keys)
    (folder/"truth.json").chmod(0o600)
    assert weights[0]["config"] == weights[1]["config"]
    assert weights[0]["base"] == weights[1]["base"]
    assert weights[0]["objects"] != weights[1]["objects"]
    return {"id":pair_id,"public":file_hash(folder/"public.json"),"truth":file_hash(folder/"truth.json"),
            "weights":weights}


def init(root, bridge, donor, steps, v2_archive):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    source = read(bridge/"registration.json")
    assert source["method"] == file_hash(bridge/"method.json")
    assert len(source["cohorts"]) == 12
    assert file_hash(v2_archive) == V2_ARCHIVE
    references = {
        "bridge-registration":file_hash(bridge/"registration.json"),
        "bridge-donor":file_hash(bridge/"donor-manifest.json"),
        "step-registration":file_hash(steps/"registration.json"),
        "step-held":file_hash(steps/"blind-before-score.sha256"),
        "v2-archive":V2_ARCHIVE,
    }
    root.mkdir()
    put(root/"method.json",{"files":frozen_files(),"revision":TARGET,"v2":V2_PLAN,"references":references,
                           "dimensions":DIMENSIONS,"penalties":PENALTIES,"width":INFERENCE_WIDTH,
                           "views":VIEWS,"inference_batch":BATCH_SIZE,"primary":"held-far adjusted swap Brier",
                           "condition":"same public task and solver output; no version feature",
                           "primary_choice":"internal versus output-only in equal two-view compute"})
    trained = read(bridge/"donor-manifest.json")["streams"]
    assert file_hash(donor/"snapshots"/"manifest.json") == references["bridge-donor"]
    pairs = []
    for entry in source["cohorts"]:
        key, lineage = str(entry["seed"]), entry["donor"]
        public = bridge/"cohorts"/key/"public.json"
        assert file_hash(public) == entry["public"]
        ancestor = trained[lineage]
        weights = [bind_parts(donor/"snapshots"/lineage/tag,"h1",tag,ancestor["base"],
                              ancestor["arms"][tag]["objects"])
                   for tag in ("initial","learned")]
        pairs.append(add_panel(root,"dev",key,read(public),weights))
    put(root/"dev"/"registration.json",{"method":file_hash(root/"method.json"),"pairs":pairs,
                                         "references":references["bridge-registration"]})
    print("Development registration sealed",file_hash(root/"dev"/"registration.json"),flush=True)


def extract_v2(root, path):
    assert file_hash(path) == V2_ARCHIVE
    folder = root/"frozen-v2"
    folder.mkdir()
    with open_tar(path,"r:gz") as package:
        def member(name):
            with package.extractfile("./v2/"+name) as content:
                return content.read()
        for name in V2_INPUTS:
            (folder/name).write_bytes(member(name))
        ledger = read(folder/"training-ledger.json")
        for tag in ("sort","filter"):
            dest = folder/tag
            dest.mkdir()
            for name, checksum in ledger["ledger"][tag]["objects"].items():
                raw = member("weights/"+tag+"/"+name)
                assert sha256(raw).hexdigest() == checksum
                (dest/name).write_bytes(raw)
    return folder


def recorded_near(payload):
    if isinstance(payload,list):
        for item in payload:
            yield from recorded_near(item)
    elif isinstance(payload,dict):
        if "question" in payload:
            yield payload["question"]
        else:
            for value in payload.values():
                yield from recorded_near(value)


def near_exclusion(bridge, v2):
    marked = set(read(bridge/"prior.json")["near"])
    for row in read(bridge/"registration.json")["cohorts"]:
        panel = read(bridge/"cohorts"/str(row["seed"])/"public.json")
        for task in panel["near"]:
            marked.update((near_geometry(task["rows"],task["family"],task["largest"]),
                           fingerprint(task["normalized"])))
    old = set()
    for name in V2_INPUTS[:-1]:
        old.update(recorded_near(read(v2/name)))
    assert len(old)==768
    for sentence in old:
        fields = ("team","area","rank","tie","value")
        parsed = findall(r"Team ([VN]), area ([YZ]), rank (\d+), tie (\d+), value ([0-3])\.",sentence)
        rows = [dict(zip(fields,[t,a,int(r),int(u),int(v)],strict=True)) for t,a,r,u,v in parsed]
        assert len(rows) == 6
        group = int("For a tie" not in sentence)
        marked.update((near_geometry(rows,group,"largest" in sentence),fingerprint(sentence)))
    return marked


def far_exclusion(steps):
    previous = read(steps/"method.json")
    removed = steps/"excluded.json"
    assert file_hash(removed)==previous["exclusion"]
    prior = set(read(removed))
    for item in read(steps/"registration.json")["cohorts"]:
        base = steps/"cohorts"/str(item["seed"])
        for name, key in (("public","stream"),("audit-public","audit")):
            path = base/f"{name}.json"
            assert file_hash(path)==item["objects"][name]
            for row in read(path)[key]:
                geometry = semantics(row)[1]
                assert geometry not in prior
                prior.add(geometry)
    assert len(prior)==10461
    return prior


def held(root, bridge, steps, v2_archive):
    saved = method(root)
    policy = read(root/"calibration.json")
    assert policy==calibrate(root)
    references = saved["references"]
    assert references["step-registration"] == file_hash(steps/"registration.json")
    assert references["step-held"] == file_hash(steps/"blind-before-score.sha256")
    assert references["bridge-registration"] == file_hash(bridge/"registration.json")
    v2 = extract_v2(root,v2_archive)
    far, near = far_exclusion(steps), near_exclusion(bridge,v2)
    put(root/"held-exclusions.json",{"far":sorted(far),"near":sorted(near)})
    sources = read(steps/"registration.json")["cohorts"]
    readouts = read(v2/"training-ledger.json")
    identity = readouts["device"]["base"]
    assert identity["revision"]==TARGET
    experts = [bind_parts(v2/tag,"h1",tag,identity,readouts["ledger"][tag]["objects"])
               for tag in ("sort","filter")]
    nonce = token_hex(24)
    query_seeds = set()
    while len(query_seeds) < 3:
        query_seeds.add(4_326_000_000+randbelow(400_000))
    dummy = {form:dict(zip(map(str,range(4)),LABELS,strict=True)) for form in PROTOCOLS}
    pairs_far, pairs_near = [], []
    for seed, old in zip(sorted(query_seeds),sources,strict=True):
        ancestor = steps/"runs"/str(old["seed"])
        weights = []
        for role in ("terminal","steps"):
            trace=ancestor/role
            last=read(trace/"session-100.json")
            initial=read(trace/"initial.json")
            assert last["state"]["accepted_updates"] == 100 and last["until"] == 100
            weights.append(bind_parts(trace/"state"/"objects","step",role,initial["base"],last["snapshot"],True))
        fresh, _ = cases(seed,nonce,far,dummy)
        tests, _ = near_case(seed,nonce,near)
        pairs_far.append(add_panel(root,"held-far",str(seed),{"far":[x["task"] for x in fresh],"near":[]},weights))
        pairs_near.append(add_panel(root,"held-v2",str(seed),{"near":tests,"far":[]},experts))
    envelope = {"method":file_hash(root/"method.json"),"calibration":fingerprint(policy),
                "exclusions":file_hash(root/"held-exclusions.json"),"nonce":nonce}
    assert len(far)==10461+3*48
    for split,pairs in (("held-far",pairs_far),("held-v2",pairs_near)):
        put(root/split/"registration.json", dict(envelope,pairs=pairs))
        print(split,"registered",file_hash(root/split/"registration.json"),sorted(query_seeds),flush=True)


def near_raw(task):
    columns = ("team","area","rank","tie","value")
    table = [[row[field] for field in columns] for row in task["rows"]]
    direction = "largest" if task["largest"] else "smallest"
    qualifier = (f"Keep rows where team = V and area = Y. Take the {direction} rank. Prefer the larger tie."
                 if task["family"]==0 else
                 f"Keep rows with rank >= 2 and either team = V or area = Y. Take the {direction} tie.")
    block = "\n".join(" ".join(map(str,row)) for row in table)
    return "Columns: team area rank tie value\n"+block+"\n"+qualifier+"\nWhat is the selected value?"


def requests(net, panel):
    far = {view:dict(render(panel["far"],"far_"+view)) for view in VIEWS}
    for identity,bucket,task in public_rows(panel):
        for view in VIEWS:
            if bucket.startswith("near:"):
                user = task["normalized"] if view=="verbal" else near_raw(task)
                user += "\nReturn the task result as a single digit."
            else:
                user = far[view][identity]
            prompt = net.tokenizer.apply_chat_template([{"role":"user","content":user}],tokenize=False,
                            add_generation_prompt=True,enable_thinking=False)+"Value: "
            tokens = net.tokenizer.encode(prompt,add_special_tokens=False)
            assert 0 < len(tokens) <= INFERENCE_WIDTH
            yield (identity,bucket,view,sha256(prompt.encode()).hexdigest(),tokens)


def neural_reads(net, jobs, torch, projection):
    tokenizer = net.tokenizer
    codes = [tokenizer.encode(str(i),add_special_tokens=False) for i in range(4)]
    assert all(len(x)==1 for x in codes) and len({x[0] for x in codes})==4
    index = torch.tensor([x[0] for x in codes],device=net.device)
    results = []
    with torch.inference_mode():
        for start in range(0,len(jobs),BATCH_SIZE):
            pack = jobs[start:start+BATCH_SIZE]
            width = max(len(x[-1]) for x in pack)
            padded = [[tokenizer.pad_token_id]*(width-len(row[-1]))+row[-1] for row in pack]
            mask = torch.arange(width,device=net.device)[None,:] >= (
                width-torch.tensor([len(x[-1]) for x in pack],device=net.device)[:,None])
            position = (mask.long().cumsum(1)-1).clamp_min(0)
            prediction = net.model(input_ids=torch.tensor(padded,device=net.device),attention_mask=mask.long(),
                                   position_ids=position,use_cache=False,output_hidden_states=True,logits_to_keep=1)
            logits = prediction.logits[:,-1].float()
            chosen = logits.index_select(1,index)
            posterior = chosen.softmax(-1).cpu().tolist()
            mass = (chosen.logsumexp(-1)-logits.logsumexp(-1)).exp().cpu().tolist()
            hidden = torch.nn.functional.normalize(prediction.hidden_states[-1][:,-1].float(),dim=1)
            if not projection:
                generator = torch.Generator(device="cpu").manual_seed(PROJECTION_SEED)
                signs = torch.randint(0,2,(hidden.shape[1],DIMENSIONS),generator=generator,dtype=torch.int8)
                projection.append((signs.float()*2-1).to(net.device)/(DIMENSIONS**0.5))
            projected = (hidden@projection[0]).cpu().tolist()
            for (identity,bucket,view,digest,tokens),p,m,h in zip(pack,posterior,mass,projected,strict=True):
                p = [round(x,10) for x in p]
                results.append({"id":identity,"bucket":bucket,"view":view,"prompt":digest,"tokens":len(tokens),
                                "width":width,"p":p,"mass":round(m,10),"h":[round(x,10) for x in h],
                                "action":max(range(4),key=p.__getitem__)})
    return results


def bytes_for(spec):
    home = Path(spec["folder"])
    state = {name:(home/path).read_bytes() for name,path in spec["paths"].items()}
    assert {name:sha256(raw).hexdigest() for name,raw in state.items()} == spec["objects"]
    return state


def state_digest(net):
    return {name:sha256(raw).hexdigest() for name,raw in net.snapshot().items()}


def capture(root, split, model):
    import torch
    from scripts.run_targeted_table_development import backend
    from scripts.model_process_step_backend import StepBackend

    method(root)
    path, register = registry(root,split)
    tape = root/split/"tape.json"
    assert not tape.exists()
    started = monotonic()
    guarded = seal_reads(root/split/"panels"/e["id"]/"truth.json" for e in register["pairs"])
    torch.set_num_threads(1)
    torch.manual_seed(95039)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    kind = register["pairs"][0]["weights"][0]["config"]
    assert model.resolve().name==TARGET
    net = StepBackend(model,95039) if kind=="step" else backend(model)
    net.model.eval()
    projection = []
    results = []
    for entry in register["pairs"]:
        panel_path = root/split/"panels"/entry["id"]/"public.json"
        assert file_hash(panel_path)==entry["public"]
        panel = read(panel_path)
        prepared = list(requests(net,panel))
        frames, predictions = {}, {}
        for role,spec in zip(ROLES,entry["weights"],strict=True):
            assert spec["config"] == kind and net.base_ref.to_dict() == spec["base"]
            net.restore(bytes_for(spec))
            frames[role] = state_digest(net)
            assert frames[role] == spec["objects"]
            predictions[role] = neural_reads(net,prepared,torch,projection)
            assert state_digest(net) == frames[role]
        item = {"id":entry["id"],"frame":frames,"predictions":predictions}
        tape_rows(item,panel,entry)
        results.append(item)
        print(split,"captured",entry["id"],"forward positions",sum(r["width"] for a in predictions.values() for r in a),flush=True)
    put(tape,{"registration":file_hash(path),"split":split,"pairs":results,"guarded":guarded,
              "state_width":projection[0].shape[0],"projection":sha256(projection[0].cpu().numpy().tobytes()).hexdigest(),
              "seconds":round(monotonic()-started,6),"peak_cuda_bytes":torch.cuda.max_memory_allocated()})
    put(root/split/"tape-seal.json",{"registration":file_hash(path),"tape":file_hash(tape)})
    print(split,"tape sealed",file_hash(tape),flush=True)


def decide(root):
    method(root)
    calibration = read(root/"calibration.json")
    for split in SPLITS[1:]:
        # A choice consumes the same material for each method and must be frozen before adjudication.
        _, registered = registry(root,split)
        seal_reads(root/split/"panels"/e["id"]/"truth.json" for e in registered["pairs"])
        choices = root/split/"decisions.json"
        put(choices,choose_records(root,split,calibration))
        put(root/split/"decisions-seal.json",{"choices":file_hash(choices),
                                             "registration":file_hash(root/split/"registration.json"),
                                             "tape":file_hash(root/split/"tape.json")})


def score(root,output):
    method(root)
    calibration = read(root/"calibration.json")
    assert calibration==calibrate(root)
    excluded = root/"held-exclusions.json"
    pools = {name:set(ref) for name,ref in read(excluded).items()}
    result, capture_cost = {}, {}
    projection_hashes = set()
    for split in SPLITS:
        tape = read(root/split/"tape.json")
        projection_hashes.add((tape["projection"],tape["state_width"]))
        batches = [state for row in tape["pairs"] for state in row["predictions"].values()]
        capture_cost[split] = {"sequences":sum(map(len,batches)),
                               "batches":sum((len(state)+BATCH_SIZE-1)//BATCH_SIZE for state in batches),
                               "tokens":sum(row["tokens"] for state in batches for row in state),
                               "positions":sum(row["width"] for state in batches for row in state),
                               "wall_seconds":tape["seconds"],"peak_cuda_bytes":tape["peak_cuda_bytes"]}
        if split=="dev":
            continue
        registration = registry(root,split)[1]
        assert registration["exclusions"]==file_hash(excluded)
        prior = pools["far" if split=="held-far" else "near"]
        count = 0
        for entry in registration["pairs"]:
            panel=read(root/split/"panels"/entry["id"]/"public.json")
            answers=independent_answers(panel)
            for _,geometry in answers.values():
                assert geometry not in prior
                prior.add(geometry)
                count+=1
        assert count==(144 if split=="held-far" else 48)
        choices = root/split/"decisions.json"
        assert read(root/split/"decisions-seal.json")=={
            "choices":file_hash(choices),"registration":file_hash(root/split/"registration.json"),
            "tape":file_hash(root/split/"tape.json")}
        chosen = read(choices)
        result[split]=summarize_pairs(root,split,chosen)
        results = result[split]
        results["geometry_count"]=count
        results["decisions_sha256"]=file_hash(root/split/"decisions.json")
    assert len(projection_hashes)==1
    assert [capture_cost[x]["sequences"] for x in SPLITS] == [3072,576,192]
    put(output,{"calibration":file_hash(root/"calibration.json"),"results":result,
                "physical_cost":capture_cost})
    print({arm:{"forecast":value["forecast"],"choice":value["choice"]} for arm,value in result.items()},flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for command in ("init","capture","fit","held","decide","score"):
        p=sub.add_parser(command)
        p.add_argument("--study",type=Path,required=True)
        if command in ("init","held"):
            p.add_argument("--bridge",type=Path,required=True)
            p.add_argument("--steps",type=Path,required=True)
            p.add_argument("--v2",type=Path,required=True)
        if command=="init":
            p.add_argument("--donor",type=Path,required=True)
        if command=="capture":
            p.add_argument("--model",type=Path,required=True)
            p.add_argument("--split",choices=SPLITS,required=True)
        if command=="score":
            p.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    root=a.study.resolve()
    if a.command=="init":
        init(root,a.bridge.resolve(),a.donor.resolve(),a.steps.resolve(),a.v2.resolve())
    elif a.command=="capture":
        capture(root,a.split,a.model)
    elif a.command=="fit":
        method(root)
        put(root/"calibration.json",calibrate(root))
        print("Calibration sealed",file_hash(root/"calibration.json"),flush=True)
    elif a.command=="held":
        held(root,a.bridge.resolve(),a.steps.resolve(),a.v2.resolve())
    elif a.command=="decide":
        decide(root)
    else:
        score(root,a.output)


if __name__=="__main__":
    main()
