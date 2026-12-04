import tempfile
import unittest
from pathlib import Path

from model_process import ProcessStore
from model_process.store import canonical
from scripts.prepare_mechanism_study import SEEDS, materialize
from scripts.run_mechanism_matched import run_trial, sha
from test_model_process_runtime import ToyBackend


class FixedBackend(ToyBackend):
    def prompt(self, text):
        return text

    def tokens(self, text):
        return len(text.split())


class MechanismMatchedRunnerTests(unittest.TestCase):
    def test_identical_observations_and_durable_transformed_receipts(self):
        public, private = materialize(SEEDS[0])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            answers = root / "answers.json"
            blob = canonical(private)
            answers.write_bytes(blob)
            manifest = {"digests": {"evaluator": sha(blob)}}
            reports = {}
            for condition in ("native-label", "canonical-value"):
                output = root / condition
                report = run_trial(FixedBackend(), output, answers, manifest, public, condition,
                                   lambda _backend, _text, options, **_kwargs: options[0])
                reports[condition] = report
                self.assertEqual(report["n"], 100)
                self.assertEqual(report["state"]["pending"], [])
                self.assertEqual(report["state"]["measured"]["train_steps"], 20)
                self.assertEqual(report["state"]["charged"], report["state"]["measured"])
                store = ProcessStore(output / "store")
                task_id = public["stream"][4]["task_id"]
                experience, learned_head = store.experience("mechanism-" + condition, task_id)
                self.assertIsNotNone(learned_head)
                target = private["stream"][4]["label" if condition == "native-label" else "digit"]
                self.assertEqual(experience.target, target)
                if condition == "native-label":
                    self.assertTrue(experience.observation.endswith("Label: "))
                else:
                    self.assertTrue(experience.observation.endswith("Value: "))
            keep = lambda report: [(r["task_id"], r["observation"], r["action"], r["receipt"]["correct"])
                                   for r in report["submissions"]]
            self.assertEqual(keep(reports["native-label"]), keep(reports["canonical-value"]))


if __name__ == "__main__":
    unittest.main()
