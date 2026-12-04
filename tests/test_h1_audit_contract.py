import json
import tempfile
import unittest
from pathlib import Path

from model_process.store import Conflict
from mpbench.h1_audit_journal import audit_journal
from mpbench.h1_audit_workload import make_audit
from scripts.score_h1_audit import require_complete, summarize

PLAN = json.loads(Path("configs/h1-independent-audit.json").read_text())
FIXTURE = {**PLAN, "history_seeds": [41001, 41002], "bootstrap_replicates": 100}


class AuditContractTests(unittest.TestCase):
    def test_crash_recovery_preserves_reservations_and_first_submissions(self):
        key = (41001, "initial", "id-1", 4, "factored")
        with tempfile.TemporaryDirectory() as directory:
            with audit_journal(directory, {"fixture": True}, FIXTURE) as ledger:
                ledger.begin(key, "sealed prompt", 2, 50)
            with audit_journal(directory, {"fixture": True}, FIXTURE) as ledger:
                self.assertEqual(ledger.records()[0]["status"], "interrupted")
                ticket = ledger.begin(key, "sealed prompt", 2, 50)
                ledger.submit(ticket, "A", 49, 200, intermediate="1")
                self.assertIsNone(ledger.begin(key, "sealed prompt", 2, 50))
                self.assertEqual(sum(row["model_calls"] for row in ledger.records()), 4)
                with self.assertRaisesRegex(Conflict, "prompt changed"):
                    ledger.begin(key, "changed prompt", 2, 50)
            with self.assertRaisesRegex(Conflict, "identity changed"):
                with audit_journal(directory, {"fixture": False}, FIXTURE):
                    self.fail("must not reopen a ledger on different inputs")

    def fixture_results(self):
        public, private = make_audit(FIXTURE, "test only evaluator seed")
        label = {row["id"]: row["label"] for row in private}
        predictions, arms = [], []
        manifest = {"streams": {}}
        for seed in FIXTURE["history_seeds"]:
            refs = {}
            for arm in ("initial", "learned"):
                refs[arm] = {"objects": {"adapters.safetensors": arm}}
                arms.append({"seed": seed, "arm": arm, "adapter_sha256": arm})
                for record in public:
                    if record["seed"] != seed:
                        continue
                    for query in record["queries"]:
                        jobs = [(q, "direct") for q in FIXTURE["support_sizes"]] + [(4, "factored")]
                        for q, mode in jobs:
                            correct = label[query["id"]]
                            choice = correct if arm == "learned" else ("A" if correct != "A" else "B")
                            predictions.append({
                                "seed": seed, "arm": arm, "query_id": query["id"], "q": q, "readout": mode,
                                "prompt_sha256": query["id"], "answer": choice, "status": "done",
                                "model_calls": 1 if mode == "direct" else 2, "upper_tokens": 20,
                                "actual_tokens": 18, "elapsed_us": 200,
                                "intermediate": None if mode == "direct" else "0",
                            })
            manifest["streams"][str(seed)] = {"arms": refs}
        return public, private, {"predictions": predictions, "arms": arms}, manifest

    def test_complete_pair_uses_history_as_the_bootstrap_unit(self):
        public, private, predictions, manifest = self.fixture_results()
        keys, cost = require_complete(FIXTURE, public, predictions, manifest)
        result = summarize(FIXTURE, keys, private, cost)
        self.assertEqual(result["history_count"], 2)
        self.assertEqual(result["primary_accuracy"], {"initial": 0.0, "learned": 1.0})
        self.assertEqual(result["primary_paired_95_percent_interval"], [1.0, 1.0])
        self.assertEqual(result["measured_audit_costs"]["learned"]["calls_completed"], 768)

    def test_incomplete_or_prompt_changed_audit_cannot_open_answers(self):
        public, _, predictions, manifest = self.fixture_results()
        omitted = predictions["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            require_complete(FIXTURE, public, predictions, manifest)
        predictions["predictions"].append({**omitted, "prompt_sha256": "changed"})
        with self.assertRaisesRegex(ValueError, "nonidentical prompts"):
            require_complete(FIXTURE, public, predictions, manifest)


if __name__ == "__main__":
    unittest.main()
