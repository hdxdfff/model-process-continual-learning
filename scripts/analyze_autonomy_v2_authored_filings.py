"""Diagnose actual authored-filing receipts after the frozen scoring pass."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from scripts.autonomy_dual_project_world import make_world
from scripts.autonomy_v2_authored_world import filing_paragraphs
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.verify_autonomy_dual_project import check_document


WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
EXPERTS = ("sort", "filter")
POLICIES = ("own", "public")


def solve_public(item):
    *lines, rule, query = item["question"].splitlines()
    assert len(lines) == 6 and query == "What is its value?"
    strength = -1 if "largest" in rule else 1
    choices = []
    for line in lines:
        team, area, rank, tie, value = (part.split()[-1].rstrip(".") for part in line.split(","))
        rank, tie = int(rank), int(tie)
        if item["family"] == 0 and team == "V" and area == "Y":
            choices.append((strength * rank, -tie, value))
        if item["family"] == 1 and rank >= 2 and (team == "V" or area == "Y"):
            choices.append((strength * tie, 0, value))
    return min(choices)[-1]


@cache
def document_value(path):
    assert digest(path) == path.stem
    with ZipFile(path) as bundle:
        root = ElementTree.fromstring(bundle.read("word/document.xml"))
    paragraphs = root.findall(f"{WORD}body/{WORD}p")
    last = "".join(word.text or "" for word in paragraphs[-1].iter(WORD+"t"))
    assert last in {f"Finding value {value}" for value in "0123"}
    return last[-1]


def operations(folder):
    return [row["operation"]["operation"] for row in read(folder/"events.json")]


def changed_actions(folders, ends):
    own, public = (operations(folders[policy]) for policy in POLICIES)
    own_checks, public_checks = ({op["id"] for op in rows if op["kind"] == "check"} for rows in (own, public))
    own_delivered, public_delivered = (set(ends[policy]["accepted"]) for policy in POLICIES)
    return {
        "changed_slots": sum(a != b for a, b in zip(own, public, strict=True)),
        "own_only_checks": len(own_checks - public_checks),
        "public_only_checks": len(public_checks - own_checks),
        "own_only_accepted": len(own_delivered - public_delivered),
        "public_only_accepted": len(public_delivered - own_delivered),
    }


def diagnose(root, result):
    public = read(root/"public.json")
    authority = read(root/"evaluator.json")
    independent = {item["id"]: solve_public(item) for item in public}
    assert independent == authority["expected"]
    suite = read(result/"summary.json")
    first = {}
    for author in EXPERTS:
        rows = [r for batch in read(root/"captured"/f"draft-{author}.json") for r in batch["rows"]]
        first[author] = {}
        for item, row in zip(public, rows, strict=True):
            first[author][item["history"], item["job"]] = str(max(range(4), key=row["logits"].__getitem__))
    movement = {author: Counter() for author in EXPERTS}
    causes = {f"{author}-{policy}": Counter() for author in EXPERTS for policy in POLICIES}
    witnesses = []
    for history in suite["histories"]:
        name = history["history"]
        world = make_world(history["seed"], periods=16, calendar=history["style"])
        jobs = {job["id"]: job for job in world["jobs"]}
        for item in public:
            if item["history"] == name:
                jobs[item["job"]]["problem"] = item
        reversed_receipts = {author: {} for author in EXPERTS}
        for author in EXPERTS:
            folders = {policy: result/f"{name}-{author}-{policy}" for policy in POLICIES}
            ends = {policy: read(folder/"end.json") for policy, folder in folders.items()}
            movement[author].update(changed_actions(folders, ends))
            for policy, end in ends.items():
                count = causes[f"{author}-{policy}"]
                for receipt in end["receiver"]:
                    if receipt["duplicate"]:
                        continue
                    job = jobs[receipt["id"]]
                    solution = independent[job["problem"]["id"]]
                    document = result/"objects"/(receipt["digest"]+".docx")
                    found = document_value(document)
                    layout = check_document(document,job,job["required"],paragraphs=filing_paragraphs(job,found))
                    assert receipt["accepted"] == (layout and found == solution)
                    if not receipt["accepted"]:
                        count["number_only" if layout else ("layout_only" if found == solution else "layout_and_number")] += 1
                    if policy == "public" and layout and found == first[author][name, job["id"]]:
                        reversed_receipts[author][job["id"], receipt["clock"]] = receipt | {"first_value": found}
        sort, mixed = (reversed_receipts[author] for author in EXPERTS)
        for receipt in sorted(sort.keys() & mixed.keys()):
            left, right = sort[receipt], mixed[receipt]
            if left["accepted"] == right["accepted"]:
                continue
            ident, clock = receipt
            job = jobs[ident]
            witnesses.append({"history": name, "job": ident, "clock": clock, "due": job["due"],
                              "required_format": job["required"], "public_correct_value": independent[job["problem"]["id"]],
                              "sort": left, "filter": right})
    assert witnesses
    for arm, cause in causes.items():
        assert sum(cause.values()) == suite["delivery"][arm]["rejected"]
    return {"independent_public_solutions": len(independent), "action_changes": movement, "rejection_causes": causes,
            "same_clock_format_number_witnesses": len(witnesses), "first_witness": witnesses[0]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, diagnose(args.root, args.result))
