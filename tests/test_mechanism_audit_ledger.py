import copy
import json
import tempfile
import unittest
from pathlib import Path

from mpbench.h1_audit_journal import audit_journal
from mpbench.mechanism_audit_workload import make_heldout
from scripts.predict_mechanism_audit import factored_requests, run_arm
from scripts.score_mechanism_audit import require_complete, summarize, verify_export
from scripts.seal_mechanism_audit import ARMS
from scripts.train_mechanism_audit_histories import PLAN


class FakeBackend:
    def prompt(self, request):
        return request

    def tokens(self, request):
        return len(request.split())


class MechanismLedgerTests(unittest.TestCase):
    def test_complete_paired_verification_rejects_missing_or_edited_rows(self):
        plan = json.loads(Path(PLAN).read_bytes())
        plan.update(history_seeds=[101, 102], per_value=1, queries_per_domain_and_protocol=8, bootstrap_draws=100)
        public, truth = make_heldout(plan, "b" * 64)
        answers = {row["id"]: row for row in truth}
        values = {}
        for record in public:
            for query in record["queries"]:
                request, cue = factored_requests(query, record["support"])
                answer = answers[query["id"]]
                self.assertIn(query["binding_probe"], cue)
                values[request] = answer["digit"]

        def chooser(_backend, request, alphabet, **_):
            return values[request] if request in values else alphabet[0]

        identity = {"test": "fake blind run"}
        streams = {str(seed): {"arms": {arm: {"objects": {"adapters.safetensors": arm}} for arm in ARMS}}
                   for seed in plan["history_seeds"]}
        with tempfile.TemporaryDirectory() as directory:
            with audit_journal(directory, identity, plan) as ledger:
                for seed in plan["history_seeds"]:
                    for arm in ARMS:
                        rows = [r for r in public if r["seed"] == seed]
                        run_arm(FakeBackend(), ledger, seed, arm, rows, plan, chooser)
                        ledger.verify_arm(seed, arm, arm, arm)
                export = {"arms": ledger.arms(), "predictions": ledger.records(), "identity": identity}
            db = Path(directory) / "ledger.sqlite"
            verify_export(db, export, identity)
            rows, costs = require_complete(plan, public, export, streams)
            result = summarize(plan, rows, truth)
            for arm in ARMS:
                self.assertEqual(result["primary"]["pooled"][arm], {"correct": 64, "n": 64})
                self.assertEqual(costs["101"][arm]["calls_completed"], 160)
            self.assertFalse(result["decision"]["h2_entry"])
            self.assertTrue(result["decision"]["excludes_practical_gain"])

            edited = copy.deepcopy(export)
            edited["predictions"].pop()
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_export(db, edited, identity)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                require_complete(plan, public, edited, streams)

            edited = copy.deepcopy(export)
            row = next(item for item in edited["predictions"] if item["readout"] == "factored")
            row["answer"] = "A" if row["answer"] != "A" else "B"
            with self.assertRaisesRegex(ValueError, "public compiler"):
                require_complete(plan, public, edited, streams)


if __name__ == "__main__":
    unittest.main()
