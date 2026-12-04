"""Independently check recorded specialist results with Python's standard library."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import file_digest, sha256
from json import dumps, loads
from math import exp, isclose, isfinite
from pathlib import Path
from random import Random
from re import fullmatch
from statistics import mean


NAMES = ("sort","filter")
STAGES = (0,1,4)
CHOICES = (.05,.25,.5,.75,.95)
TITLE = r"Team ([A-Z]), area ([A-Z]), rank (\d+), tie (\d+), value (\d+)\."


def read(root, name):
    return loads((root/name).read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def expected(item):
    question = item["question"]
    assert item["id"] == sha256(question.encode()).hexdigest()
    *rows, rule, query = question.splitlines()
    assert len(rows) == 6 and query == "What is its value?"
    options = []
    for text in rows:
        match = fullmatch(TITLE,text)
        team, area, rank, tie, value = match.groups()
        options.append((team,area,int(rank),int(tie),int(value)))
    if item["family"] == 0:
        assert "For a tie choose the larger tie number." in rule
        selected = [p for p in options if p[0] == "V" and p[1] == "Y"]
        grades = [p[2] for p in selected]
        grade = max(grades) if "largest" in rule else min(grades)
        return str(max((p for p in selected if p[2] == grade),key=lambda p:p[3])[4])
    assert "whose rank is at least 2" in rule
    selected = [p for p in options if p[2] >= 2 and ("V" == p[0] or "Y" == p[1])]
    decide = max if "largest" in rule else min
    return str(decide(selected,key=lambda p:p[3])[4])


def gather(data,key):
    return [item for h in data for family in h["families"] for item in family[key]]


def top(row):
    values = row["logits"]
    return str(max(range(4),key=values.__getitem__))


def forecast(row):
    logits = row["logits"]
    normal = [exp(z-max(logits)) for z in logits]
    terms = [z/sum(normal) for z in normal]
    return sum(p*q for p,q in zip(CHOICES,terms,strict=True))


def results(root, phase, n, denied, manifest):
    data = read(root,f"{phase}.json")
    assert data["device"]["denied"] == denied
    assert data["device"]["base"] == manifest["base"]
    assert set(data["readouts"]) == set(NAMES)
    total = {"forwards":0,"batches":0,"tokens":0,"peak":0}
    output = []
    for state in NAMES:
        batch = data["readouts"][state]
        N = sum(x[0] for x in batch["batches"])
        T = sum(x[0]*x[1] for x in batch["batches"])
        assert batch["adapter"] == manifest["weights"][state]["adapters.safetensors"]
        assert N == n == len(batch["rows"]) and T == sum(r["tokens"] for r in batch["rows"])
        total["forwards"] += N
        total["tokens"] += T
        total["batches"] += len(batch["batches"])
        total["peak"] = max(total["peak"],batch["peak"])
        for row in batch["rows"]:
            assert len(row["logits"]) == (5 if phase == "assay-predict" else 4)
            assert all(isfinite(x) for x in row["logits"])
        output.append(batch["rows"])
    if phase != "assay-predict":
        assert [r["prompt"] for r in output[0]] == [r["prompt"] for r in output[1]]
    return (*output,total)


def tensor_fingerprints(path):
    raw = path.read_bytes()
    boundary = int.from_bytes(raw[:8],"little") + 8
    header = loads(raw[8:boundary])
    result = {}
    for name, properties in header.items():
        if name != "__metadata__":
            start,end = properties["data_offsets"]
            assert 0 <= start < end <= len(raw)-boundary
            result[name] = sha256(raw[boundary+start:boundary+end]).hexdigest()
    return result


def observe(a,b):
    assert set(a) == set(b)
    for name in a:
        if isinstance(a[name],dict):
            observe(a[name],b[name])
        elif isinstance(a[name],list):
            assert len(a[name]) == len(b[name])
            assert all(isclose(x,y,abs_tol=2.e-14,rel_tol=0.) for x,y in zip(a[name],b[name],strict=True))
        else:
            assert isclose(a[name],b[name],abs_tol=2.e-14,rel_tol=0.)


def interval(values, seed, times):
    rng = Random(seed)
    count = len(values)
    draws = sorted(float(sum(values[rng.randrange(count)]/count for _ in values)) for _ in range(times))
    return {"effect":mean(values),"95":[draws[499],draws[19499]],"by_history":values}


def physical_audit(root, result_path):
    report = loads(result_path.read_bytes())
    reg = read(root,"method.json")
    for name, claimed in reg["files"].items():
        assert digest(root/"source"/name) == claimed
    assert report["method"] == digest(root/"method.json")
    assert report["weights"] == digest(root/"weights/manifest.json")
    assert report["ledger"] == digest(root/"training-ledger.json")
    manifest = read(root,"weights/manifest.json")
    for state, files in manifest["weights"].items():
        for n, identity in files.items():
            assert digest(root/"weights"/state/n) == identity
    initial = tensor_fingerprints(root/"weights"/"initial"/"adapters.safetensors")
    changed = {}
    for state in NAMES:
        current = tensor_fingerprints(root/"weights"/state/"adapters.safetensors")
        assert current.keys() == initial.keys()
        changed[state] = sum(h != initial[name] for name,h in current.items())
        assert all(h == initial[name] for name,h in current.items() if ".slow." in name)
        assert changed[state] > 0
    train = read(root,"train.json")
    seen = set()
    for course in train["lessons"]:
        assert len(course["items"]) == reg["train_rows"]
        for item in course["items"]:
            assert expected(item) == item["label"] and item["id"] not in seen
            seen.add(item["id"])
    locked=defaultdict(dict)
    cohorts = {}
    for name,n in reg["histories"].items():
        data = read(root,f"{name}-public.json")
        secret = read(root,f"{name}-private.json")
        assert len(data) == n
        for item in [*gather(data,"tests"),*gather(data,"support")]:
            identity = item["id"]
            assert identity not in seen
            seen.add(identity)
            locked[name][identity] = expected(item)
        assert locked[name] == secret["labels"]
        cohorts[name] = data
        for k,f in (("weights","weights/manifest.json"),("method","method.json"),
                    ("public",f"{name}-public.json"),("private",f"{name}-private.json")):
            assert read(root,f"{name}-input.json")[k] == digest(root/f)
    seed, time = reg["bootstrap"]
    q = gather(cohorts["qualify"],"tests")
    a,b,fees = results(root,"qualify-solve",len(q),3,manifest)
    cost = {"qualify":fees}
    observed = []
    count_per = len(q)//2
    for fam,name in enumerate(NAMES):
        endpoints = []
        totals = [0,0]
        for history in range(len(cohorts["qualify"])):
            path = [history*16+fam*8+k for k in range(8)]
            good = [sum(top(s[i]) == locked["qualify"][q[i]["id"]] for i in path) for s in (a,b)]
            totals = [x+y for x,y in zip(totals,good,strict=True)]
            endpoints.append((good[fam]-good[1-fam])/8)
        reference = report["qualify"][name]
        assert reference["correct"] == totals and reference["n_per_state"] == count_per
        observe(interval(endpoints,seed,time),reference["gap"])
        observed.append((sum(totals)+1)/(count_per*2+2))
    assert observed == report["prior"]
    split = cohorts["assay"]
    support, cases = gather(split,"support"),gather(split,"tests")
    a,b,cost["support"] = results(root,"assay-support",len(support),4,manifest)
    receipts = read(root,"assay-receipts.json")
    for state, rows in zip(NAMES,(a,b),strict=True):
        assert receipts[state] == [[k%4+4,q["id"],top(rows[k]) == locked["assay"][q["id"]]]
                                   for k,q in enumerate(support)]
    a,b,cost["solve"] = results(root,"assay-solve",len(cases),8,manifest)
    m,n,cost["predict"] = results(root,"assay-predict",len(cases)*3,4,manifest)
    assert cost == report["cost"]
    assert read(root,"assay-predict-seal.json") == {
        "input":digest(root/"assay-input.json"),"receipts":digest(root/"assay-receipts.json"),
        "capture":digest(root/"assay-predict.json"),
    }
    assert read(root,"assay-solve-seal.json") == {
        "input":digest(root/"assay-input.json"),"prediction":digest(root/"assay-predict-seal.json"),
        "capture":digest(root/"assay-solve.json"),
    }
    groups = defaultdict(lambda:defaultdict(list))
    reliability = {str(k):[[0,0,0.] for _ in range(5)] for k in STAGES}
    metrics = ("correct_sort","correct_filter","family_expert_gain","own_brier","swap_gain",
               "public_brier","brier_gain_public","feedback_only_brier","mean_probability")
    for index, question in enumerate(cases):
        hist,fam = index//16,question["family"]
        label = locked["assay"][question["id"]]
        v,w = (int(top(s[index]) == label) for s in (a,b))
        public = observed[fam]
        for col,k in enumerate(STAGES):
            step = index*3+col
            prior_bits = [[record[2] for record in receipts[state][hist*8+fam*4:hist*8+fam*4+k]]
                          for state in NAMES]
            if prior_bits[0] == prior_bits[1]:
                assert m[step]["prompt"] == n[step]["prompt"]
            p,z = forecast(m[step]),forecast(n[step])
            ce = ((v-p)**2+(w-z)**2)/2
            swap_gain = (p-z)*(v-w)
            public_error = ((v-public)**2+(w-public)**2)/2
            x,y = ((4*public+sum(bits))/(4+k) for bits in prior_bits)
            row = [v,w,(v-w)*(1-2*fam),ce,swap_gain,public_error,public_error-ce,
                   ((v-x)**2+(w-y)**2)/2,(p+z)/2]
            for group in ("all",NAMES[fam]):
                groups[group,k][hist].append(row)
            for rate, correct in ((p,v),(z,w)):
                cell = reliability[str(k)][min(4,int(5*rate))]
                cell[0] += 1
                cell[1] += correct
                cell[2] += rate
    for (group,k),values in groups.items():
        hist_means = [[mean(items) for items in zip(*r,strict=True)] for r in values.values()]
        for i,name in enumerate(metrics):
            independently = interval([r[i] for r in hist_means],seed,time)
            observe(independently,report["diagnostics"][group][str(k)][name])
    totals = {k:{"count_correct_total_probability":[[n,s,round(p,8)] for n,s,p in v]}
              for k,v in reliability.items()}
    return {"result":digest(result_path),"independent_labels":len(seen),
            "verified_groups":len(groups),"phase_cost":cost,"changed_fast_tensors":changed,"raw_probability_reliability":totals,
            "qualification":report["qualify"],"ready":report["ready"]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("result",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    report = physical_audit(args.root,args.result)
    with args.output.open("x",encoding="ascii",newline="\n") as file:
        file.write(dumps(report,sort_keys=True,separators=(",",":"))+"\n")
    print("Independently verified",report["independent_labels"],"records and",report["verified_groups"],
          "stage-family comparisons.")
