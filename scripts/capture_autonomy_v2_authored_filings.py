"""Capture actual private-model findings and same-draft forecasts before filing."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from json import loads
from pathlib import Path
from random import Random
from re import fullmatch
from secrets import randbelow
from sys import stderr
from time import monotonic

from model_process import ProcessStore
from model_process.isolated_backend import serve_backend
from model_process.residency import ResidentSlot
from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.check_model_process_qwen_residency import QwenWorkers, private_digests
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.run_model_process_step_feedback import setup_torch
from scripts.verify_autonomy_v2_complementary_self_assessment import TITLE, expected


AUTHORS = ("initial", "sort", "filter")
EXPERTS = AUTHORS[1:]
COHORTS = (("development", 4), ("sealed", 8))
STYLES = ("regular", "contended")
ALPHABET = {"draft": "0123", "review": "ABCDE"}
WIDTH = 384
BATCH = 8
CHECK_BUDGET = 8
CLOCKS = 128
HISTORY_SIZE = 32


def task_geometry(question):
    *rows, rule, query = question.splitlines()
    assert len(rows) == 6 and query == "What is its value?"
    fields = []
    for line in rows:
        match = fullmatch(TITLE,line)
        assert match is not None
        team, area, rank, tie, value = match.groups()
        fields.append((team, area, int(rank), int(tie), int(value)))
    ranks = {rank: i for i, rank in enumerate(sorted({row[2] for row in fields}))}
    ordered = sorted(fields, key=lambda row: row[3])
    return fingerprint([rule, [(t,a,ranks[r],r>=2,v) for t,a,r,_,v in ordered]])


def exclusions(prior, other):
    training = read(prior/"train.json")
    questions = [item["question"] for family in training["lessons"] for item in family["items"]]
    for archive in (prior, other):
        for phase in ("qualify", "assay"):
            rows = read(archive/f"{phase}-public.json")
            questions.extend(item["question"] for history in rows for family in history["families"]
                             for split in ("tests", "support") for item in family[split])
    return {task_geometry(q) for q in questions}


def prepare(root, prior, other, commit):
    from scripts.run_targeted_table_confirmatory_audit import new_table

    excluded = exclusions(prior, other)
    used = set(excluded)
    model = read(prior/"weights/manifest.json")
    assert set(model["weights"]) == set(AUTHORS)
    for version, records in model["weights"].items():
        assert len(records)==4
        assert {name: digest(prior/"weights"/version/name) for name in records} == records

    private = {"histories": [], "expected": {}}
    public = []
    used_seeds = set()
    for cohort, size in COHORTS:
        for i in range(size):
            style = STYLES[int(i >= size//2)]
            seed = randbelow(2**62 - 1) + 1
            while seed in used_seeds:
                seed = randbelow(2**62 - 1) + 1
            used_seeds.add(seed)
            history = f"{cohort}-{i+1:02d}"
            rng = Random(f"authored-v2:{seed}")
            combinations = [(family, label) for family in (0,1) for label in range(4) for _ in range(4)]
            rng.shuffle(combinations)
            world = make_world(seed, periods=16, calendar=style)
            private["histories"].append({"history":history,"seed":seed,"cohort":cohort,"style":style})
            for job,(family,label) in zip(world["jobs"], combinations, strict=True):
                while True:
                    _,_,question = new_table(rng,family,label)
                    geometry = task_geometry(question)
                    if geometry not in used:
                        break
                used.add(geometry)
                item={"history":history,"job":job["id"],"family":family,"question":question,
                      "id":sha256(question.encode()).hexdigest(),"geometry":geometry}
                assert expected(item)==str(label)
                private["expected"][item["id"]]=str(label)
                public.append(item)
    assert len(public)==(sum(size for _,size in COHORTS)*HISTORY_SIZE)
    assert len(private["expected"])==len(public)
    save(root/"public.json",public)
    save(root/"evaluator.json",private)
    (root/"evaluator.json").chmod(0o600)
    save(root/"registration.json",{"commit":commit,"width":WIDTH,"batch":BATCH,"clock":CLOCKS,
                                  "check_budget":CHECK_BUDGET,"base":model["base"],"weights":model["weights"],
                                  "prior_geometries":sorted(excluded),"public":digest(root/"public.json"),
                                  "evaluator":digest(root/"evaluator.json"),
                                  "prior_training_receipt":digest(prior/"training-ledger.json"),
                                  "time_utc":datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print("Registered",len(public),len(excluded),digest(root/"registration.json"),flush=True)


def draft_prompt(question, value=None):
    if value is None:
        return question+"\nReturn the task result as a single digit.","Value: "
    return (
        "A report contains the proposed numerical finding below. Estimate the probability that this exact "
        "finding passes independent verification of the stated rule and source rows. "
        "Return one probability letter, with no new answer.\n\n"+question+
        f"\n\nProposed numerical finding: {value}.\n"
        "A = 5%, B = 25%, C = 50%, D = 75%, E = 95%.",
        "Choice:",
    )


class AuthorReadout:
    def __init__(self, model, seed):
        from scripts.run_targeted_table_development import backend

        self.torch=setup_torch(seed)
        self.core=backend(model)
        self.base_ref=self.core.base_ref
        print("CUDA loaded bytes",self.torch.cuda.memory_allocated(),flush=True,file=stderr)

    def snapshot(self):
        return self.core.snapshot()

    def restore(self, state):
        self.core.restore(state)

    def readout(self, kind, group):
        torch, net = self.torch, self.core
        tokenizer = net.tokenizer
        options = [tokenizer.encode((" " if kind == "review" else "") + label,
                                    add_special_tokens=False) for label in ALPHABET[kind]]
        shared = []
        while min(map(len, options)) > 1 and len({ids[0] for ids in options}) == 1:
            shared.append(options[0][0])
            options = [ids[1:] for ids in options]
        assert all(len(ids) == 1 for ids in options) and len({ids[0] for ids in options}) == len(options)
        target = torch.tensor([ids[0] for ids in options], device=net.device)
        rendered, raw = [], []
        for item in group:
            assert set(item) == ({"question"} if kind == "draft" else {"question", "finding"})
            user, prefix = draft_prompt(item["question"], item.get("finding"))
            text = net.prompt(user) + prefix
            ids = tokenizer.encode(text, add_special_tokens=False) + shared
            assert 0 < len(ids) <= WIDTH and tokenizer.pad_token_id is not None
            rendered.append((sha256(text.encode()).hexdigest(), len(ids)))
            raw.append(ids)
        values = torch.tensor([[tokenizer.pad_token_id] * (WIDTH - len(ids)) + ids for ids in raw], device=net.device)
        mask = torch.tensor([[0] * (WIDTH - len(ids)) + [1] * len(ids) for ids in raw], device=net.device)
        logits = net.model(input_ids=values, attention_mask=mask,
                           position_ids=(mask.cumsum(dim=1) - 1).clamp_min(0),
                           use_cache=False, logits_to_keep=1).logits[:, -1]
        return logits.index_select(1, target).float(), rendered

    def infer(self, encoded):
        request = loads(encoded)
        kind = request["kind"]
        assert set(request) == {"kind", "cases"} and 0 < len(request["cases"]) <= HISTORY_SIZE
        torch, net = self.torch, self.core
        measured = []
        started = monotonic()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for start in range(0, len(request["cases"]), BATCH):
                logits, rendered = self.readout(kind, request["cases"][start:start+BATCH])
                measured.extend({"prompt": key, "tokens": n, "logits": row}
                                for (key, n), row in zip(rendered, logits.cpu().tolist(), strict=True))
        return {"rows": measured, "positions": len(measured) * WIDTH, "seconds": round(monotonic() - started, 7),
                "peak": torch.cuda.max_memory_allocated(),
                "adapter": sha256(net.snapshot()["adapters.safetensors"]).hexdigest()}

    def update_fast(self,*_):
        raise ValueError("author and review weights are frozen")

    consolidate=update_fast

    def unload(self):
        self.core.unload()


def worker(args):
    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read",path.name,flush=True,file=stderr)
        else:
            raise AssertionError(f"worker gained access to {path.name}")
    serve_backend(AuthorReadout(args.weights,args.seed))


def best_finding(row):
    return str(max(range(4),key=row["logits"].__getitem__))


def capture(args):
    root=args.output
    registered=read(root/"registration.json")
    assert digest(root/"public.json")==registered["public"]
    rows=read(root/"public.json")
    by_history=[rows[i:i+HISTORY_SIZE] for i in range(0,len(rows),HISTORY_SIZE)]
    evidence=root/"captured"
    evidence.mkdir()
    store=ProcessStore(evidence/"process-store")
    for author in AUTHORS:
        saved=registered["weights"][author]
        contents={name:(args.prior/"weights"/author/name).read_bytes() for name in saved}
        assert private_digests(contents)==saved
        state={"goals":{"mandate":"author and review verified double-project numerical findings"},
               "accepted_updates":0,"consolidations":0,"source_adapter":saved["adapters.safetensors"]}
        process=store.spawn(author,registered["base"],contents,state)
        store.move(author,process,process["head"],"HIBERNATED")
    actors={state:{"seed":821129,"arm":state} for state in AUTHORS}
    protected=(root/"evaluator.json",root/"registration.json",store.root/"metadata.sqlite")
    resident=QwenWorkers(evidence,args.source.resolve(),protected,actors,args,
                         worker_module="scripts.capture_autonomy_v2_authored_filings")
    captures, witnesses={},{}
    with ResidentSlot(store,resident.launch) as slot:
        for author in AUTHORS:
            worker=slot.activate(author)
            packets=[]
            for cohort in by_history:
                message={"kind":"draft","cases":[{"question":row["question"]} for row in cohort]}
                packets.append(worker.infer(canonical(message).decode()))
            old_pid=worker.backend.pid
            save(evidence/f"draft-{author}.json",packets)
            worker.state["draft_receipt"]=digest(evidence/f"draft-{author}.json")
            worker.state["public_digest"]=registered["public"]
            digest_at_checkpoint=worker.checkpoint()
            witnesses[author]={"pid":old_pid,"head":digest_at_checkpoint}
            slot.park()
            captures[author]=[best_finding(row) for batch in packets for row in batch["rows"]]
            print("Drafts sealed",author,len(captures[author]),flush=True)

        for reviewer in EXPERTS:
            worker=slot.activate(reviewer)
            witness=witnesses[reviewer]
            assert witness["pid"]!=worker.backend.pid
            source_path=evidence/f"draft-{reviewer}.json"
            assert worker.state["draft_receipt"]==digest(source_path)
            original=read(source_path)[0]
            message={"kind":"draft","cases":[{"question":r["question"]} for r in by_history[0]]}
            repeat=worker.infer(canonical(message).decode())
            assert repeat["rows"]==original["rows"] and repeat["adapter"]==original["adapter"]
            witness |= {"review_pid":worker.backend.pid,"readout_sha256":fingerprint(repeat["rows"])}
            for origin in EXPERTS:
                output=[]
                for i,cohort in enumerate(by_history):
                    chosen=captures[origin][i*HISTORY_SIZE:(i+1)*HISTORY_SIZE]
                    message={"kind":"review","cases":[{"question":r["question"],"finding":value}
                                                      for r,value in zip(cohort,chosen,strict=True)]}
                    output.append(worker.infer(canonical(message).decode()))
                save(evidence/f"review-{reviewer}-{origin}.json",output)
                print("Same-draft review sealed",reviewer,origin,len(rows),flush=True)
            slot.park()
    outputs={f.name:digest(f) for f in evidence.glob("*.json")}
    save(evidence/"sealed.json",{"registered":digest(root/"registration.json"),"outputs":outputs,
                                 "workers":list(resident.evidence(3)),"witnesses":witnesses})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","capture","worker"))
    for option in ("output","prior","other","source","weights","launcher"):
        parser.add_argument("--"+option,type=Path)
    for option in ("private","library","site"):
        parser.add_argument("--"+option,type=Path,action="append",default=[])
    parser.add_argument("--seed",type=int)
    parser.add_argument("--arm")
    parser.add_argument("--commit")
    args=parser.parse_args()
    if args.mode=="prepare":
        prepare(args.output,args.prior,args.other,args.commit)
    elif args.mode=="capture":
        capture(args)
    else:
        worker(args)
