import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model_process.store import canonical
from mpbench.h1_audit_journal import audit_journal
from mpbench.mechanism_workload import binding_from_support
from scripts.run_targeted_table_confirmatory_audit import ARMS, PLAN, score, workload


def digest(data):
    return hashlib.sha256(data).hexdigest()


class TableConfirmatoryScoringTests(unittest.TestCase):
    def test_reveal_follows_complete_paired_predictions(self):
        plan = json.loads(Path(PLAN).read_bytes())
        plan.update(history_seeds=[96401, 96402], bootstrap_draws=50)
        nonce = "5" * 64
        records, answers = workload(plan, nonce)
        truth = {answer["id"]: answer["label"] for answer in answers}
        identity = {"test": "complete factorial readout"}
        snapshots = {str(seed): {"arms": {arm: {"objects": {"adapters.safetensors": arm}} for arm in ARMS}}
                     for seed in plan["history_seeds"]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lane = root / "sealed"
            (lane / "evaluator").mkdir(parents=True)
            private = canonical({"nonce": nonce, "answers": answers}) + b"\n"
            (lane / "public.json").write_bytes(canonical({
                "nonce_sha256": digest(bytes.fromhex(nonce)), "evaluator_sha256": digest(private)
            }) + b"\n")
            for include_last in (False, True):
                blind = root / "blind"
                with audit_journal(blind, identity, plan) as ledger:
                    for world in records:
                        binding = binding_from_support(world["support"])
                        reverse = {value: key for key, value in binding.items()}
                        for i, query in enumerate(world["queries"]):
                            if not include_last and i == 0:
                                continue
                            for arm in ARMS:
                                key = world["seed"], arm, query["id"], 4, "digit"
                                request = ledger.begin(key, "a" * 64, 1, 50)
                                if request is not None:
                                    label = truth[query["id"]]
                                    ledger.submit(request, label, 50, 1, intermediate=reverse[label])
                        for arm in ARMS:
                            ledger.verify_arm(world["seed"], arm, arm, arm)
                    exported = {"identity": identity, "arms": ledger.arms(), "predictions": ledger.records()}
                (blind / "predictions.json").write_bytes(canonical(exported) + b"\n")
                with patch("scripts.run_targeted_table_confirmatory_audit.inputs",
                           return_value=(plan, records, snapshots, identity)):
                    if include_last:
                        (lane / "evaluator" / "answers.json").write_bytes(private)
                        score(root)
                        result = json.loads((root / "result.json").read_bytes())
                        self.assertEqual(result["blind_calls_completed"], 256)
                        self.assertEqual(result["effects"]["table"]["mean_pp"], 0)
                        self.assertFalse(result["h2_entry"])
                    else:
                        with self.assertRaisesRegex(ValueError, "required before reveal"):
                            score(root)


if __name__ == "__main__":
    unittest.main()
