"""Train a shared native reviewer only on prior purchased numeric receipts."""

from argparse import ArgumentParser
from hashlib import sha256
from json import loads
from pathlib import Path
from random import Random
from secrets import randbelow
from sys import stderr
from time import monotonic

from model_process import ProcessStore, TrainingExample
from model_process.isolated_backend import serve_backend
from model_process.residency import ResidentSlot
from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.capture_autonomy_v2_authored_filings import (
    AUTHORS, EXPERTS, STYLES, WIDTH, CLOCKS, CHECK_BUDGET, HISTORY_SIZE, AuthorReadout, best_finding, task_geometry,
)
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.run_autonomy_v2_authored_filings import audited_rows, forecast_value
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.verify_autonomy_v2_complementary_self_assessment import expected


EPOCHS, FIT_BATCH, FIT_SEED = 3, 4, 982733
HELD_HISTORIES = 8
LEARNED = "learned"
FROZEN = "frozen"
SCORES = (FROZEN, LEARNED)
BOOK = "authorized-solver-states.safetensors"


def history_batches(rows):
    assert len(rows) % HISTORY_SIZE == 0
    return [rows[i:i+HISTORY_SIZE] for i in range(0, len(rows), HISTORY_SIZE)]


def development(prior):
    reg = read(prior/"registration.json")
    public = read(prior/"public.json")
    assert digest(prior/"public.json") == reg["public"] and digest(prior/"evaluator.json") == reg["evaluator"]
    drafts, reviews = audited_rows(prior, reg, public)
    authority = read(prior/"evaluator.json")
    index = {(row["history"],row["job"]):i for i,row in enumerate(public)}
    prior_files, records = {}, []
    for hist in authority["histories"]:
        if hist["cohort"] != "sealed":
            continue
        label = hist["history"]
        evidence = {}
        for author in EXPERTS:
            folder = prior/"filings"/f"{label}-{author}-public"
            events, end = read(folder/"events.json"), read(folder/"end.json")
            assert len(events) == CLOCKS and end["used"] == CHECK_BUDGET == len(end["checks"])
            for filename in ("events.json","end.json"):
                path = folder/filename
                prior_files[path.relative_to(prior).as_posix()] = digest(path)
            for event in events:
                step = event["operation"]
                action = step["operation"]
                if action["kind"] == "check":
                    job = action["id"]
                    receipt = end["checks"][job]
                    assert receipt["source"] == "checked registrar" and receipt["visible"] == step["clock"]+1
                    evidence.setdefault(job,[]).append({"lane":author,"action_clock":step["clock"],"receipt":receipt})
        for job,witnesses in sorted(evidence.items()):
            i = index[label,job]
            item = public[i]
            finding = authority["expected"][item["id"]]
            assert finding == expected(item) and all(w["receipt"]["finding"] == finding for w in witnesses)
            for author in EXPERTS:
                proposed = best_finding(drafts[author][i])
                records.append({
                    "item": item, "author": author, "finding": proposed, "target": int(proposed==finding),
                    "split": "calibration" if label in ("sealed-04","sealed-08") else "fit",
                    "draft_logits": drafts[author][i]["logits"],
                    "raw_self": forecast_value(reviews[author,author][i]), "receipts": witnesses,
                })
    return reg, authority, public, records, prior_files


def register(output, prior, commit):
    from scripts.run_targeted_table_confirmatory_audit import new_table

    old_reg, old_authority, old_public, fit, prior_files = development(prior)
    exclude = {*old_reg["prior_geometries"], *(x["geometry"] for x in old_public)}
    used = set(exclude)
    used_seeds = {h["seed"] for h in old_authority["histories"]}
    held, truth = [], {"histories":[], "expected":{}}
    for i in range(HELD_HISTORIES):
        calendar, name = STYLES[int(i>=HELD_HISTORIES//2)], f"sealed-{i+1:02d}"
        seed = randbelow(2**62 - 1) + 1
        while seed in used_seeds:
            seed = randbelow(2**62 - 1) + 1
        used_seeds.add(seed)
        rng = Random(f"receipt-review:{seed}")
        strata = [(family,digit) for family in (0,1) for digit in range(4) for _ in range(4)]
        rng.shuffle(strata)
        world = make_world(seed, periods=16, calendar=calendar)
        truth["histories"].append({"history":name, "cohort":"sealed", "seed":seed, "style":calendar})
        for job,(family,digit) in zip(world["jobs"],strata,strict=True):
            while True:
                _,_,question = new_table(rng,family,digit)
                shape = task_geometry(question)
                if shape not in used:
                    break
            used.add(shape)
            key = sha256(question.encode()).hexdigest()
            row = {"history":name,"job":job["id"],"family":family,"question":question,"id":key,"geometry":shape}
            assert expected(row) == str(digit)
            held.append(row)
            truth["expected"][key] = str(digit)
    assert len(held) == len(truth["expected"]) == HISTORY_SIZE*HELD_HISTORIES
    save(output/"development.json",fit)
    save(output/"public.json",held)
    save(output/"evaluator.json",truth)
    (output/"evaluator.json").chmod(0o600)
    reg = {"commit":commit,"prior_registration":digest(prior/"registration.json"),
           "prior_capture":digest(prior/"captured/sealed.json"),"prior_receipts":prior_files,
           "base":old_reg["base"],"weights":old_reg["weights"],"prior_geometries":sorted(exclude),
           "width":WIDTH,"clock":CLOCKS,"check_budget":CHECK_BUDGET,
           "training":{"epochs":EPOCHS,"batch":FIT_BATCH,"seed":FIT_SEED,"learning_rate":.0005,"gradient_cap":1.},
           **{name:digest(output/f"{name}.json") for name in ("public","evaluator","development")}}
    save(output/"registration.json",reg)
    print("Registered new trajectories",len(held),"development outcomes",len(fit),
          "fit",sum(row["split"]=="fit" for row in fit),digest(output/"registration.json"),flush=True)


class ReceiptReviewer(AuthorReadout):
    def __init__(self, weights, seed, role):
        super().__init__(weights,seed)
        self.role = role
        self.solvers, self.book = {}, None

    def restore(self, snapshot):
        from safetensors.torch import load

        original = dict(snapshot)
        self.book = original.pop(BOOK,None)
        assert (self.role == "training") == (self.book is not None)
        super().restore(original)
        for layer in self.core.layers.values():
            layer.fast.requires_grad_(False)
        if self.book is not None:
            tensors = load(self.book)
            self.solvers = {reviewer:{name:{part:tensors[f"{reviewer}.{name}.{part}"] for part in ("A","B")}
                                      for name in self.core.layers} for reviewer in EXPERTS}
            assert len(tensors) == len(self.core.layers)*len(EXPERTS)*2

    def snapshot(self):
        state = super().snapshot()
        if self.book is not None:
            state[BOOK] = self.book
        return state

    def bind_solver(self, reviewer):
        for name,state in self.solvers[reviewer].items():
            self.core.layers[name].fast.load_state_dict(state)

    def training_inputs(self, examples):
        return [loads(x.prompt) for x in examples], None

    def training_loss(self, estimate, targets, reference, reviewer):
        return self.torch.nn.functional.binary_cross_entropy(estimate,targets)

    def consolidate(self, examples, steps):
        assert self.role == "training" and steps == 1 and 0 < len(examples) <= FIT_BATCH
        torch, net = self.torch, self.core
        cases, reference = self.training_inputs(examples)
        targets = torch.tensor([float(x.target) for x in examples],device=net.device)
        assert all(x.target in ("0","1") for x in examples)
        outcomes = torch.tensor([.05,.25,.50,.75,.95],device=net.device)
        params = [p for layer in net.layers.values() for p in layer.slow.parameters()]
        assert all(group["lr"] == .0005 for group in net.slow_optimizer.param_groups)
        for parameter in params:
            parameter.requires_grad_(True)
        net.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        net.model.train()
        net.slow_optimizer.zero_grad(set_to_none=True)
        costs, raw, loss_log = 0, [], {}
        started = monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            for reviewer in EXPERTS:
                self.bind_solver(reviewer)
                logits, rendered = self.readout("review",cases)
                p = logits.softmax(-1) @ outcomes
                loss = self.training_loss(p,targets,reference,reviewer)
                assert torch.isfinite(loss)
                (loss/len(EXPERTS)).backward()
                loss_log[reviewer] = round(float(loss.detach()),9)
                raw.append(rendered)
                costs += sum(count for _,count in rendered)
            grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            net.slow_optimizer.step()
        finally:
            net.slow_optimizer.zero_grad(set_to_none=True)
            self.bind_solver(EXPERTS[0])
            net.model.eval()
            net.model.gradient_checkpointing_disable()
            for parameter in params:
                parameter.requires_grad_(False)
        assert raw[0] == raw[1]
        return {"scores":loss_log,"gradient":round(float(grad),9),
                "examples":len(examples)*len(EXPERTS),"positions":len(examples)*len(EXPERTS)*WIDTH,
                "tokens":costs,"seconds":round(monotonic()-started,6),"peak":torch.cuda.max_memory_allocated()}


def worker(args):
    for protected in args.private:
        try:
            protected.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read",protected.name,flush=True,file=stderr)
        else:
            raise AssertionError(f"worker gained access to {protected.name}")
    serve_backend(ReceiptReviewer(args.weights,args.seed,args.arm))


def input_case(item, value=None):
    return {"question":item["question"]} if value is None else {"question":item["question"],"finding":value}


def inference(process, kind, cases):
    return process.infer(canonical({"kind":kind,"cases":cases}).decode())


def import_source(prior, registration):
    captured = prior/"captured"
    seal = read(captured/"sealed.json")
    assert registration["prior_capture"] == digest(captured/"sealed.json")
    store = captured/"process-store"/"objects"
    snapshots = {}
    for actor in AUTHORS:
        head = seal["witnesses"][actor]["head"]
        commit = read(store/head)
        assert digest(store/head) == head and commit["objects"] == registration["weights"][actor]
        snapshot = {key:(store/ident).read_bytes() for key,ident in commit["objects"].items()}
        assert all(sha256(snapshot[k]).hexdigest()==v for k,v in commit["objects"].items())
        snapshots[actor] = snapshot
    return snapshots


def capture(args):
    from safetensors.torch import load, save as tensors_to_bytes
    from torch import equal

    root = args.output
    reg = read(root/"registration.json")
    assert all(digest(root/f"{name}.json")==reg[name] for name in ("public","development"))
    public = read(root/"public.json")
    dev = read(root/"development.json")
    holdout = history_batches(public)
    original = import_source(args.prior,reg)
    tensors = {actor:load(original[actor]["adapters.safetensors"]) for actor in AUTHORS}
    keys = {k for k in tensors[EXPERTS[0]] if ".slow." in k}
    assert keys and all(equal(tensors[actor][k],tensors[EXPERTS[0]][k]) for actor in AUTHORS for k in keys)
    book = {f"{actor}.{name.replace('.fast.','.',1)}":blob for actor in EXPERTS
            for name,blob in tensors[actor].items() if ".fast." in name}
    training_snapshot = original[EXPERTS[0]] | {BOOK:tensors_to_bytes(book)}
    evidence = root/"captured"
    evidence.mkdir()
    store = ProcessStore(evidence/"store")
    identities = ["training",*AUTHORS,*(f"{mode}-{a}" for mode in SCORES for a in EXPERTS)]
    workers = QwenWorkers(evidence,args.source.resolve(),(root/"evaluator.json",root/"registration.json",
                          root/"development.json",store.root/"metadata.sqlite"),
                          {actor:{"seed":821129,"arm":"training" if actor=="training" else "reader"}
                           for actor in identities},args,worker_module="scripts.run_autonomy_v2_receipt_review")

    def spawn(ident,state):
        process = store.spawn(ident,reg["base"],state,{"goals":{"mode":ident},"source":digest(root/"registration.json")})
        store.move(ident,process,process["head"],"HIBERNATED")

    def train(slot):
        spawn("training",training_snapshot)
        learner = slot.activate("training")
        examples = [TrainingExample(canonical(input_case(row["item"],row["finding"])).decode(),str(row["target"]))
                    for row in dev if row["split"]=="fit"]
        rng = Random(FIT_SEED)
        checkpoints = []
        for epoch in range(EPOCHS):
            order = list(range(len(examples)))
            rng.shuffle(order)
            steps = []
            for start in range(0,len(order),FIT_BATCH):
                batch = order[start:start+FIT_BATCH]
                metrics = learner.backend.consolidate([examples[i] for i in batch],1)
                steps.append({"order":batch,"metrics":metrics})
            head = learner.checkpoint()
            snapshot = learner.backend.snapshot()
            current = load(snapshot["adapters.safetensors"])
            assert all(equal(current[k],tensors[EXPERTS[0]][k]) for k in current.keys()-keys)
            note = {"epoch":epoch+1,"head":head,"steps":steps}
            save(evidence/f"training-epoch-{epoch+1}.json",note)
            checkpoints.append(note)
            print("Shared reviewer training epoch sealed",epoch+1,head,flush=True)
        assert any(not equal(current[k],tensors[EXPERTS[0]][k]) for k in keys)
        slot.park()
        return {k:current[k] for k in keys},checkpoints[-1]["head"]

    captured, manifests, witnesses = {}, {}, {}
    with ResidentSlot(store,workers.launch) as slot:
        slow,trained_head = train(slot)
        for actor in AUTHORS:
            spawn(actor,original[actor])
            process = slot.activate(actor)
            result = [inference(process,"draft",[input_case(item) for item in part]) for part in holdout]
            save(evidence/f"draft-{actor}.json",result)
            captured[actor] = [best_finding(row) for batch in result for row in batch["rows"]]
            slot.park()
            print("New drafts sealed",actor,len(captured[actor]),flush=True)

        for mode in SCORES:
            for reviewer in EXPERTS:
                ident = f"{mode}-{reviewer}"
                state = original[reviewer]
                if mode == LEARNED:
                    state = state | {"adapters.safetensors":tensors_to_bytes(tensors[reviewer] | slow)}
                spawn(ident,state)
                manifests[ident] = {key:sha256(value).hexdigest() for key,value in state.items()}
                process = slot.activate(ident)
                for author in EXPERTS:
                    result = []
                    for i,part in enumerate(holdout):
                        numbers = captured[author][i*HISTORY_SIZE:(i+1)*HISTORY_SIZE]
                        result.append(inference(process,"review",[input_case(item,n) for item,n in zip(part,numbers,strict=True)]))
                    save(evidence/f"{ident}-{author}.json",result)
                    print("Same-draft forecasts sealed",ident,author,len(captured[author]),flush=True)
                if mode == LEARNED:
                    witnesses[ident] = {"first_pid":process.backend.pid,"head":process.checkpoint()}
                slot.park()

        for reviewer in EXPERTS:
            ident = f"{LEARNED}-{reviewer}"
            process = slot.activate(ident)
            numbers = captured[reviewer][:HISTORY_SIZE]
            original_readout = read(evidence/f"{ident}-{reviewer}.json")[0]
            restored = inference(process,"review",[input_case(item,n) for item,n in zip(holdout[0],numbers,strict=True)])
            assert restored["rows"] == original_readout["rows"] and restored["adapter"] == original_readout["adapter"]
            assert process.backend.pid != witnesses[ident]["first_pid"]
            witnesses[ident] |= {"restored_pid":process.backend.pid,"readout":fingerprint(restored["rows"])}
            slot.park()

    save(evidence/"sealed.json",{"registration":digest(root/"registration.json"),"training_head":trained_head,
                                 "sources":manifests,"witnesses":witnesses,"workers":list(workers.evidence(4)),
                                 "outputs":{p.name:digest(p) for p in evidence.glob("*.json")}})
    print("Shared receipt reviewer sealed",digest(evidence/"sealed.json"),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","capture","worker"))
    for key in ("output","prior","source","weights","launcher"):
        parser.add_argument("--"+key,type=Path)
    for key in ("private","library","site"):
        parser.add_argument("--"+key,type=Path,action="append",default=[])
    parser.add_argument("--seed",type=int)
    parser.add_argument("--arm")
    parser.add_argument("--commit")
    args = parser.parse_args()
    if args.mode == "register":
        register(args.output,args.prior,args.commit)
    elif args.mode == "capture":
        capture(args)
    else:
        worker(args)
