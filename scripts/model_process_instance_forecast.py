"""Pairwise calibration and independent scoring for model-process self-forecasting."""

from math import fsum, isfinite, log, sqrt
from statistics import mean

from scripts.audit_model_process_semantic_transfer import bootstrap, near_answer, near_geometry
from scripts.model_process_cycle_workload import file_hash, fingerprint
from scripts.verify_model_process_cycle_study import read, semantics


VIEWS = ("verbal", "raw")
ROLES = ("a", "b")
ARMS = ("public", "output", "internal")
BUCKETS = ("dsl:json", "dsl:text", "table:json", "table:text", "near:0", "near:1")
DIMENSIONS = 32
PENALTIES = (0.25, 2.0, 16.0, 128.0)
PROJECTION_SEED = 639159
INFERENCE_WIDTH = 384
BATCH_SIZE = 4
PAIR_WEIGHT = 2.0


def public_rows(panel):
    for task in panel["far"]:
        yield task["task_id"], f"{task['domain']}:{task['protocol']}", task
    for task in panel["near"]:
        yield task["id"], f"near:{task['family']}", task


def independent_answers(panel):
    truth = {}
    for task in panel["far"]:
        answer, shape, _ = semantics(task)
        truth[task["task_id"]] = [answer, shape]
    for task in panel["near"]:
        args = (task["rows"], task["family"], task["largest"])
        truth[task["id"]] = [near_answer(*args), near_geometry(*args)]
    assert len(truth) == len(panel["far"]) + len(panel["near"])
    return truth


def brief(p, mass):
    assert len(p) == 4 and min(p) >= 0 and abs(fsum(p)-1.0) < 3.e-7
    assert 0 <= mass <= 1
    first, second, *_ = sorted(p, reverse=True)
    entropy = -fsum(x*log(x) for x in p if x > 0)
    return [first, first-second, entropy/log(4), mass, first*mass]


def features(row, arm):
    categorical = [float(row["bucket"] == name) for name in BUCKETS]
    values = [1.0, float(row["view"] == "raw"), *categorical]
    if arm != "public":
        values += brief(row["p"], row["mass"])
    if arm == "internal":
        values += row["h"]
    return values


def probability(weights, row, arm):
    value = fsum(w*x for w, x in zip(weights, features(row, arm), strict=True))
    return round(min(0.99, max(0.01, value)), 10)


def tape_rows(tape, panel, entry):
    public = {(identity, view): bucket for identity, bucket, _ in public_rows(panel) for view in VIEWS}
    expected_keys = list(public)
    result = {}
    assert tape["id"] == entry["id"]
    assert list(tape["predictions"]) == list(ROLES)
    assert len(tape["frame"]) == 2
    widths = []
    for slot, role in enumerate(ROLES):
        assert tape["frame"][role] == entry["weights"][slot]["objects"]
        rows = tape["predictions"][role]
        pairs = [(item["id"],item["view"]) for item in rows]
        assert len(set(pairs)) == len(rows)
        assert set(pairs) == set(expected_keys)
        matched = {(item["id"],item["view"]):item for item in rows}
        checked = []
        for key in expected_keys:
            item = matched[key]
            assert item["bucket"] == public[key]
            assert len(item["prompt"]) == 64
            assert 0 < item["tokens"] <= item["width"] <= INFERENCE_WIDTH
            assert len(item["h"]) == DIMENSIONS and all(isfinite(h) for h in item["h"])
            assert item["action"] == max(range(4),key=item["p"].__getitem__)
            brief(item["p"], item["mass"])
            checked.append(item)
        shape = [(x["tokens"],x["width"],x["prompt"]) for x in checked]
        if slot:
            assert widths == shape
        else:
            widths = shape
        result[role] = checked
    return result


def registry(root, split):
    path = root/split/"registration.json"
    value = read(path)
    assert value["method"] == file_hash(root/"method.json")
    return path, value


def load_split(root, split, *, scoring):
    path, registered = registry(root, split)
    tape_path = root/split/"tape.json"
    seal = read(root/split/"tape-seal.json")
    assert seal == {"registration":file_hash(path),"tape":file_hash(tape_path)}
    source = read(tape_path)
    assert source["registration"] == seal["registration"] and source["split"] == split
    assert source["guarded"] == ["truth.json"]*len(registered["pairs"])
    by_id = {x["id"]:x for x in source["pairs"]}
    assert len(by_id) == len(source["pairs"]) == len(registered["pairs"])
    for entry in registered["pairs"]:
        pair_id = entry["id"]
        base = root/split/"panels"/pair_id
        assert file_hash(base/"public.json") == entry["public"]
        panel = read(base/"public.json")
        rows = tape_rows(by_id[pair_id], panel, entry)
        truth = None
        if scoring:
            assert file_hash(base/"truth.json") == entry["truth"]
            truth = read(base/"truth.json")
            assert truth == independent_answers(panel)
            truth = {identity:value[0] for identity,value in truth.items()}
        yield entry, rows, truth


def examples(rows, truth, arm):
    left, right = (rows[role] for role in ROLES)
    result = []
    for a,b in zip(left,right,strict=True):
        assert (a["id"],a["view"]) == (b["id"],b["view"])
        correct = truth[a["id"]]
        result.append((features(a,arm),features(b,arm),
                       int(a["action"]==correct),int(b["action"]==correct)))
    return result


def normal_eq(pairs):
    n = len(pairs[0][0])
    gram = [[0.0]*n for _ in range(n)]
    rhs = [0.0]*n
    for a,b,y,z in pairs:
        difference = [u-v for u,v in zip(a,b,strict=True)]
        for i in range(n):
            rhs[i] += a[i]*y+b[i]*z+PAIR_WEIGHT*difference[i]*(y-z)
            for j in range(i+1):
                gram[i][j] += a[i]*a[j]+b[i]*b[j]+PAIR_WEIGHT*difference[i]*difference[j]
    return gram, rhs


def combine(stats, omit=None):
    selected = [x for k,x in enumerate(stats) if k!=omit]
    width = len(selected[0][1])
    return ([[fsum(x[0][i][j] for x in selected) for j in range(i+1)] for i in range(width)],
            [fsum(x[1][i] for x in selected) for i in range(width)])


def solve_ridge(stat, penalty):
    gram, rhs = stat
    n = len(rhs)
    lower = [[0.0]*n for _ in rhs]
    for i in range(n):
        for j in range(i+1):
            value = gram[i][j]-fsum(lower[i][k]*lower[j][k] for k in range(j))
            lower[i][j] = sqrt(value+penalty) if i==j else value/lower[j][j]
    interim = [0.0]*n
    for i in range(n):
        subtotal = fsum(lower[i][k]*interim[k] for k in range(i))
        interim[i] = (rhs[i]-subtotal)/lower[i][i]
    weights = [0.0]*n
    for i in reversed(range(n)):
        subtotal = fsum(lower[j][i]*weights[j] for j in range(i+1,n))
        weights[i] = (interim[i]-subtotal)/lower[i][i]
    return [round(x,11) for x in weights]


def cv_loss(pairs, weights):
    losses = []
    for a,b,y,z in pairs:
        p,q = (min(0.99,max(0.01,fsum(x*w for x,w in zip(row,weights,strict=True)))) for row in (a,b))
        losses.append(((p-y)**2+(q-z)**2)/2 + ((p-q)-(y-z))**2)
    return mean(losses)


def calibrate(root):
    development = list(load_split(root,"dev",scoring=True))
    assert len(development)==12
    arms = {}
    for mode in ARMS:
        by_lineage = [examples(rows, truth, mode) for _,rows,truth in development]
        statistics = [normal_eq(group) for group in by_lineage]
        held_stats = [combine(statistics, omit=i) for i in range(len(statistics))]
        errors = [round(mean(cv_loss(data, solve_ridge(stat,penalty))
                             for data,stat in zip(by_lineage,held_stats,strict=True)),10)
                  for penalty in PENALTIES]
        penalty = min(zip(errors,PENALTIES,strict=True))[1]
        arms[mode] = {"cv":[[weight,error] for weight,error in zip(PENALTIES,errors,strict=True)],"penalty":penalty,
                      "weights":solve_ridge(combine(statistics),penalty)}
    return {"method":file_hash(root/"method.json"),"development_seal":file_hash(root/"dev"/"tape-seal.json"),
            "independent_lineages":len(development),"arms":arms}


def choose_records(root, split, calibration):
    _, registered = registry(root, split)
    assert not registered.get("calibration") or registered["calibration"] == fingerprint(calibration)
    pairs = {}
    for entry, rows, _ in load_split(root,split,scoring=False):
        outputs = {}
        for role in ROLES:
            items = {}
            for row in rows[role]:
                slot = items.setdefault(row["id"], {})
                slot[row["view"]] = {
                    "action":row["action"],
                    "uncalibrated":max(row["p"]),
                    **{arm:probability(calibration["arms"][arm]["weights"],row,arm) for arm in ARMS},
                }
            outputs[role] = {}
            for identity, choices in items.items():
                selected = {mode:max(VIEWS,key=lambda view: choices[view][mode])
                            for mode in ("uncalibrated",*ARMS)}
                outputs[role][identity] = {"views":choices,"selected":selected}
        pairs[entry["id"]] = outputs
    return {"method":file_hash(root/"method.json"),"tape":file_hash(root/split/"tape.json"),
            "calibration":fingerprint(calibration),"pairs":pairs}


def summarize_pairs(root,split,decision):
    expected = choose_records(root,split,read(root/"calibration.json"))
    assert decision == expected
    histories = {}
    for entry, rows, truth in load_split(root,split,scoring=True):
        pair = decision["pairs"][entry["id"]]
        first,second = (pair[role] for role in ROLES)
        buckets = {row["id"]:row["bucket"] for row in rows["a"]}
        hist = {"questions":len(truth),"scored_candidates":len(truth)*4,"modes":{}}
        alternatives = ("verbal","raw","uncalibrated",*ARMS)
        policies = dict.fromkeys(alternatives,0)
        per_role = {role:dict.fromkeys(alternatives,0) for role in ROLES}
        for role, outcome in zip(ROLES,(first,second),strict=True):
            for identity, record in outcome.items():
                methods = {"verbal":"verbal","raw":"raw",**record["selected"]}
                for mode,view in methods.items():
                    correct = int(record["views"][view]["action"] == truth[identity])
                    policies[mode] += correct
                    per_role[role][mode] += correct
        hist["choice"] = policies
        hist["choice_by_role"] = per_role
        for mode in ("uncalibrated",*ARMS):
            own, swap, delta = [], [], []
            by_bucket = {}
            discordant = 0
            right = 0
            for identity in truth:
                a,b = (outcome[identity]["views"]["verbal"] for outcome in (first,second))
                p,q = a[mode],b[mode]
                y,z = float(a["action"]==truth[identity]),float(b["action"]==truth[identity])
                own.append(((p-y)**2+(q-z)**2)/2)
                swap.append(((q-y)**2+(p-z)**2)/2)
                delta.append((p-q)*(y-z))
                by_bucket.setdefault(buckets[identity],[]).append((p-q,y-z))
                if y != z:
                    discordant += 1
                    right += 0.5 if p==q else int((p>q)==(y>z))
            assert abs(mean(swap)-mean(own)-mean(delta))<1.e-12
            within = []
            for items in by_bucket.values():
                p_level, y_level = map(mean,zip(*items,strict=True))
                within.extend((p-p_level)*(y-y_level) for p,y in items)
            hist["modes"][mode] = {"own":round(mean(own),11),"swap":round(mean(swap),11),
                                   "net":round(mean(delta),11),"within_public_bucket":round(mean(within),11),
                                   "discordant":discordant,"rank_correct":right}
        histories[entry["id"]] = hist
    aggregate={}
    for mode in ("uncalibrated",*ARMS):
        source = [row["modes"][mode] for row in histories.values()]
        aggregate[mode] = {k:round(mean(row[k] for row in source),10)
                           for k in ("own","swap","net","within_public_bucket")}
        for endpoint in ("net","within_public_bucket"):
            aggregate[mode][endpoint+"_interval"] = bootstrap([row[endpoint] for row in source])
        aggregate[mode].update(discordant=sum(row["discordant"] for row in source),
                               rank_correct=sum(row["rank_correct"] for row in source))
    choice = {mode:sum(row["choice"][mode] for row in histories.values()) for mode in alternatives}
    differences = {"internal_minus_output":{},
                   "internal_minus_uncalibrated":{},
                   "internal_minus_verbal":{}}
    for key in differences:
        control = key.split("_minus_")[1]
        rows = list(histories.values())
        shifts = [100*(row["choice"]["internal"]-row["choice"][control])/(2*row["questions"]) for row in rows]
        differences[key] = {"pp":round(mean(shifts),8),"history_pp":shifts,"interval":bootstrap(shifts)}
    return {"histories":histories,"forecast":aggregate,
            "choice":{"correct":choice,"n":sum(row["questions"]*2 for row in histories.values()),
                      "contrasts":differences}}
