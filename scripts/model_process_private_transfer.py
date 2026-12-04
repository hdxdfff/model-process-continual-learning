"""Import only registered numerical cells and build a legal step-retrieval control."""

from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from scripts.model_process_cycle_workload import file_hash
from scripts.model_process_protocol_factor import compose, mapping
from scripts.verify_model_process_cycle_study import read


INHERITED_POLICIES = (
    "posterior-inherited-fixed5", "posterior-inherited-active5", "posterior-inherited-active4",
)
TRANSFER_POLICIES = ("posterior-fixed5", "posterior-active5", *INHERITED_POLICIES, "frozen")
JOINT_DONOR_LOCAL_FIXED = "posterior-inherited-joint-local-fixed5"
LOCAL_DONOR_JOINT_FIXED = "posterior-inherited-local-joint-fixed5"
LOCAL_DONOR_LOCAL_FIXED = "posterior-inherited-local-fixed5"
LOCAL_DONOR_LOCAL_ACTIVE = "posterior-inherited-local-active5"
JOINT_DONOR_JOINT_FIXED = "posterior-inherited-fixed5"
JOINT_DONOR_JOINT_ACTIVE = "posterior-inherited-active5"
RAG_ACTIVE = "rag-active5"
RETRIEVAL_MODES = ("frozen", RAG_ACTIVE)
ACQUISITION_POLICIES = (LOCAL_DONOR_LOCAL_FIXED, LOCAL_DONOR_LOCAL_ACTIVE, *RETRIEVAL_MODES)
LOCAL_POLICIES = (LOCAL_DONOR_LOCAL_FIXED, LOCAL_DONOR_LOCAL_ACTIVE, JOINT_DONOR_LOCAL_FIXED)
LOCAL_DONOR_POLICIES = (LOCAL_DONOR_LOCAL_FIXED, LOCAL_DONOR_LOCAL_ACTIVE, LOCAL_DONOR_JOINT_FIXED)
CROSSED_TRANSFER_POLICIES = (
    JOINT_DONOR_JOINT_FIXED, JOINT_DONOR_LOCAL_FIXED, LOCAL_DONOR_JOINT_FIXED,
    LOCAL_DONOR_LOCAL_FIXED, JOINT_DONOR_JOINT_ACTIVE, LOCAL_DONOR_LOCAL_ACTIVE, "frozen",
)
ORIGIN_TRAINED = "origin-cells.safetensors"
ORIGIN_INITIAL = "origin-initial.safetensors"
ORIGIN_SUPPORT = "origin-support.json"
ORIGIN_LOCAL = "origin-local.safetensors"
ORIGIN_FILES = (ORIGIN_TRAINED, ORIGIN_INITIAL, ORIGIN_SUPPORT)
RETRIEVAL_READS = 128


def origin_location(policy):
    if policy in LOCAL_DONOR_POLICIES:
        return ORIGIN_LOCAL, ("local", "head")
    if policy in INHERITED_POLICIES or policy == JOINT_DONOR_LOCAL_FIXED:
        return ORIGIN_TRAINED, ("head",)
    return ORIGIN_INITIAL, ("initial",)


def source_checks(cohort, entry):
    origin = entry.get("origin")
    if origin is None:
        return ()
    expected = set(ORIGIN_FILES)
    if "local" in origin:
        expected.add(ORIGIN_LOCAL)
    assert set(origin["files"]) == expected
    for name, digest in origin["files"].items():
        assert file_hash(cohort / name) == digest
    return tuple(cohort / name for name in sorted(expected))


def cells_only(weights):
    return {name: value for name, value in weights.items() if name.startswith("cell.")}


def carry(backend, path):
    from safetensors.torch import load, save

    snapshot = backend.snapshot()
    initial = load(snapshot["weights.safetensors"])
    learned = load(Path(path).read_bytes())
    assert set(learned) == set(cells_only(initial))
    for name, value in learned.items():
        assert value.shape == initial[name].shape and value.dtype == initial[name].dtype
    snapshot["weights.safetensors"] = save(initial | learned)
    backend.restore(snapshot)


def step_observations(row, packet):
    """Yield supervised transition keys and outcomes from a verified trace."""
    from scripts.model_process_numeric_cell import EMPTY, inputs

    domain, parts = inputs(row)
    trace = packet["trace"]
    if domain == "dsl":
        path = trace["residues"]
        assert path[0] == parts[0]
        for (op, argument), current, result in zip(parts[1], path[:-1], path[1:], strict=True):
            yield ("arithmetic", op, argument, current), result
        return
    reducer, predicate, rows = parts
    for (difference, value), selected, previous, take in zip(
        rows, trace["selected"], trace["previous"], trace["take"], strict=True
    ):
        yield ("predicate", predicate, difference), selected
        if selected:
            key = 23 if previous == EMPTY else value - previous + 11
            yield ("reducer", reducer, key), take


class StepRetrieval:
    """A bounded index of step examples supplied by purchased teaching receipts."""

    def __init__(self, prior):
        self.index = defaultdict(Counter)
        self.codes = defaultdict(dict)
        self.next = 0
        for entry in prior:
            self.learn_steps(entry["item"], entry["receipt"])

    def learn_steps(self, row, packet):
        for key, result in step_observations(row, packet):
            self.index[key][result] += 1

    def receive(self, row, packet):
        self.learn_steps(row, packet)
        code = self.codes[packet["scope"]]
        assert code.setdefault(packet["digit"], packet["label"]) == packet["label"]
        self.next += 1

    def binding(self, scope):
        return mapping(self.codes.get(scope, {}))

    def infer(self, row, base, *, assess_coverage=False):
        from scripts.model_process_numeric_cell import EMPTY, inputs

        reads = 0

        def retrieve(key, choices):
            nonlocal reads
            reads += 1
            counts = self.index.get(key, {})
            weights = [counts.get(i, 0) + 0.01 for i in range(choices)]
            total = fsum(weights)
            return [value / total for value in weights], bool(counts)

        domain, parts = inputs(row)
        if domain == "dsl":
            start, program = parts
            belief = [float(digit == start) for digit in range(4)]
            supported = belief.copy() if assess_coverage else None
            for op, argument in program:
                rows = [retrieve(("arithmetic", op, argument, current), 4) for current in range(4)]
                belief = [fsum(p * d[i] for p, (d, _) in zip(belief, rows, strict=True)) for i in range(4)]
                if supported is not None:
                    supported = [
                        fsum(p * d[i] for p, (d, observed) in zip(supported, rows, strict=True) if observed)
                        for i in range(4)
                    ]
        else:
            reducer, predicate, table = parts
            state = [0.0] * EMPTY + [1.0]
            supported = state.copy() if assess_coverage else None
            for delta, value in table:
                selection, predicate_observed = retrieve(("predicate", predicate, delta), 2)
                selected = selection[1]
                rows = [
                    retrieve(("reducer", reducer, 23 if j == EMPTY else value - j + 11), 2)
                    for j in range(EMPTY + 1)
                ]
                taken = [selected * options[1] for options, _ in rows]
                moved = fsum(p * q for p, q in zip(state, taken, strict=True))
                state = [p * (1 - q) for p, q in zip(state, taken, strict=True)]
                state[value] += moved
                if supported is not None:
                    if predicate_observed:
                        moved = fsum(p * q for p, q, (_, observed) in zip(supported, taken, rows, strict=True)
                                     if observed)
                        # An unselected row does not reveal a reducer transition.
                        supported = [p * (1 - (q if observed else selected))
                                     for p, q, (_, observed) in zip(supported, taken, rows, strict=True)]
                        supported[value] += moved
                    else:
                        supported = [0.0] * (EMPTY + 1)
            belief = [fsum(p for j, p in enumerate(state) if j % 4 == i) for i in range(4)]
        assert reads <= RETRIEVAL_READS
        digit = [round(p, 12) for p in belief]
        answer = {"digit": digit, "code": compose(digit, self.binding(row["scope"])), "reads": reads}
        if supported is not None:
            missing = 1.0 - fsum(supported)
            assert -1e-8 <= missing <= 1.0 + 1e-8
            answer["unseen_transition_probability"] = min(1.0, max(0.0, missing))
        return answer

def purchase_view(mode, row, answer, retrieval):
    if mode == RAG_ACTIVE:
        return {"digit": answer["rag"]["digit"], "binding": retrieval.binding(row["scope"])}
    return answer


def origin_retrieval(cohort, entry):
    return StepRetrieval(read(cohort / ORIGIN_SUPPORT)) if "origin" in entry else None
