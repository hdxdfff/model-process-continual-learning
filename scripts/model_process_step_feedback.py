"""Public question views and an authorized typed feedback evaluator."""

from argparse import ArgumentParser
from contextlib import contextmanager
from json import dumps, loads
from operator import add, mul, sub
from pathlib import Path
from sqlite3 import Error as SQLiteError
from subprocess import PIPE, Popen
from sys import executable, stdin

from model_process.store import canonical
from mpbench.h1_workload import Task
from scripts.audit_model_process_semantic_transfer import public_parts, render, verbal
from scripts.model_process_cycle_workload import file_hash
from scripts.verify_model_process_cycle_study import read, semantics


VERSION = "verified-step-feedback-v1"
ARMS = ("terminal", "steps")
DIGITS = "012345678"
MAX_TOKENS = 320
TRAIN_INPUTS = ("verbal", "raw", "step")
OPS = {"ADD": add, "SUB": sub, "MUL": mul}


def step_of(task):
    parsed = public_parts(task)
    if task.domain == "dsl":
        state, instructions = parsed
        for operation, operand in instructions[:2]:
            state = OPS[operation](state, operand)
        return "midpoint", state % 4
    operation, predicate, boundary, rows = parsed
    eligible = [(index, value) for index, (key, value) in enumerate(rows, 1)
                if (key == boundary if predicate == "EQ" else key >= boundary)]
    if not eligible:
        return "row", 0
    reducer = max if operation == "MAX" else min
    return "row", reducer(eligible, key=lambda pair: pair[1])[0]


def target(value):
    return canonical(value).decode("utf-8")


def parse_target(value):
    envelope = loads(value)
    assert set(envelope) == {"id", "terminal", "kind", "intermediate"}
    assert type(envelope["terminal"]) is int and 0 <= envelope["terminal"] < 4
    assert envelope["kind"] in ("midpoint", "row")
    cap = 4 if envelope["kind"] == "midpoint" else 9
    assert type(envelope["intermediate"]) is int and 0 <= envelope["intermediate"] < cap
    assert envelope["id"]
    return envelope


def feedback(record):
    task = Task(**record)
    terminal, _, _ = semantics(record)
    kind, step = step_of(task)
    return {"id": task.task_id, "terminal": terminal, "kind": kind, "intermediate": step}


def question(task, view):
    if view in ("verbal", "raw"):
        _, text = render([vars(task)], "far_" + view)[0]
        return text, 4
    if view != "step":
        raise ValueError(view)
    source = verbal(task)
    body, _, _ = source.rpartition("\n")
    if task.domain == "dsl":
        return (
            body + "\nStart from the innermost expression and carry out its first two operations. "
            "Return only its nonnegative remainder modulo four, as one digit.",
            4,
        )
    suffix = " What is the nonnegative remainder of that value when divided by 4?"
    assert source.endswith(suffix)
    return (
        source.removesuffix(suffix) + "\nFor equal qualifying values select the smallest row number. "
        "Return that row number, or 0 if no row qualifies. Return only the row number.",
        9,
    )


def past_shapes(retention, bridge, engineering=None):
    from scripts.audit_model_process_semantic_transfer import reference_geometries

    marked = reference_geometries(retention)
    registry = read(bridge / "registration.json")
    assert registry["method"] == file_hash(bridge / "method.json")
    for cohort in registry["cohorts"]:
        public = bridge / "cohorts" / str(cohort["seed"]) / "public.json"
        assert file_hash(public) == cohort["public"]
        for row in read(public)["far"]:
            item = semantics(row)[1]
            assert item not in marked
            marked.add(item)
    assert len(marked) == 8517
    if engineering is not None:
        reg = read(engineering / "registration.json")
        for entry in reg["cohorts"]:
            base = engineering / "cohorts" / str(entry["seed"])
            for name, key in (("public", "stream"), ("audit-public", "audit")):
                path = base / f"{name}.json"
                assert file_hash(path) == entry["objects"][name]
                for row in read(path)[key]:
                    item = semantics(row)[1]
                    assert item not in marked
                    marked.add(item)
    return marked


def dataset(seed, nonce, seen, cycles):
    from scripts.run_model_process_delayed_qualification import family_task_data

    public, _, first_audit, first_truth = family_task_data(seed, nonce, seen)
    # Draw a second independent held panel. Its extra stream is never exposed.
    _, _, second_audit, second_truth = family_task_data(seed, nonce + "/panel-two", seen)
    public["stream"] = public["stream"][:cycles*5]
    receipts = []
    for row in public["stream"]:
        proof = feedback(row)
        receipts.append({"task_id": row["task_id"], "label": str(proof["terminal"]), "proof": proof})
    held = first_audit["audit"] + second_audit["audit"]
    observed = first_truth["audit"] + second_truth["audit"]
    private = []
    for row, verified in zip(held, observed, strict=True):
        assert row["task_id"] == verified["task_id"]
        private.append({"task_id": row["task_id"], "lane": verified["lane"],
                        "geometry": verified["fingerprint"], "proof": feedback(row)})
    return (public, {"stream": receipts, "gate": []}, {"audit": held}, {"audit": private})


@contextmanager
def assessor(private, database, digest):
    command = [executable, "-B", "-m", "scripts.model_process_step_feedback",
               "--private", str(private), "--database", str(database), "--digest", digest]
    with Popen(command, stdin=PIPE, stdout=PIPE, text=True) as process:
        def evaluate(operation, attempt):
            process.stdin.write(dumps({"operation": operation, "attempt": attempt}) + "\n")
            process.stdin.flush()
            response = process.stdout.readline()
            if not response:
                raise RuntimeError("typed evaluator disconnected")
            document = loads(response)
            if "error" in document:
                raise RuntimeError(document["error"])
            return document["result"]

        try:
            yield evaluate
        finally:
            process.stdin.close()


def main():
    from mpbench.h1_evaluator import Evaluator

    class StepEvaluator(Evaluator):
        def verify(self, db, step):
            issued = super().verify(db, step)
            reference = self.stream[step]
            proof = reference["proof"]
            assert issued["verified_target"] == str(proof["terminal"]) and proof["id"] == reference["task_id"]
            issued["verified_target"] = target(proof)
            return issued

    p = ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--database", type=Path, required=True)
    p.add_argument("--digest", required=True)
    args = p.parse_args()
    evaluator = StepEvaluator(args.private, args.database, args.digest)
    for line in stdin:
        try:
            response = {"result": evaluator.evaluate(loads(line))}
        except (KeyError, ValueError, TypeError, SQLiteError) as error:
            response = {"error": str(error)}
        print(dumps(response, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
