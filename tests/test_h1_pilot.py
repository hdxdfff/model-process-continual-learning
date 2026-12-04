import hashlib
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from model_process.store import canonical
from mpbench.h1_workload import SEEDS, development
from scripts.run_h1_development import CONDITIONS, run_condition
from test_model_process_runtime import ToyBackend


class PilotBackend(ToyBackend):
    def prompt(self, observation):
        return observation

    def tokens(self, observation):
        return len(observation.split())

    def infer(self, observation):
        return "A"


class H1PilotTests(unittest.TestCase):
    def test_paired_first_answers_feedback_and_training_costs(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            public, private = development(SEEDS[0])
            path = output / "evaluator.json"
            content = canonical({key: [asdict(row) for row in rows] for key, rows in private.items()})
            path.write_bytes(content)
            manifest = {"digests": {"evaluator": hashlib.sha256(content).hexdigest()}}
            task_ids = [task.task_id for task in public["stream"]]
            for condition in CONDITIONS:
                with self.subTest(condition=condition):
                    run = run_condition(PilotBackend(), output / condition, path, manifest,
                                        public["stream"], public["gate"], condition)
                    self.assertEqual(run["n"], 100)
                    self.assertEqual(run["state"]["cursor"], 100)
                    self.assertEqual(run["state"]["pending"], [])
                    self.assertEqual([row["task_id"] for row in run["submissions"]], task_ids)
                    self.assertEqual(run["first_correct"], sum(a.label == "A" for a in private["stream"]))
                    self.assertEqual(run["state"]["measured"]["receipt_calls"], 100)
                    train_steps = 20 if condition == "lora-replay" else 0
                    self.assertEqual(run["state"]["measured"]["train_steps"], train_steps)
                    calls = 164 + train_steps * 16
                    self.assertEqual(run["state"]["measured"]["inference_calls"], calls)
                    self.assertEqual(run["state"]["charged"], run["state"]["measured"])
                    self.assertEqual(run["state"]["measured"]["retrieved_examples"] > 0, condition == "retrieve")
                    self.assertEqual(len([a for a in run["attempts"] if a["kind"] == "probe"]), 8)


if __name__ == "__main__":
    unittest.main()
