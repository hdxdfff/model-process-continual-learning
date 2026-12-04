import json
from pathlib import Path
import unittest

from model_process.store import canonical
from mpbench.weight_memory_workload import make_study


class WeightMemoryWorkloadTests(unittest.TestCase):
    def test_round_trip_and_paired_protocols(self):
        plan = json.loads(Path("configs/weight-memory-audit.json").read_bytes())
        plan["history_seeds"] = [53001]
        archives = {"53001": {d: {p: [] for p in plan["protocols"]} for d in plan["domains"]}}
        public, answers = make_study(plan, "1" * 64, archives)
        self.assertEqual(len(answers), 64)
        self.assertEqual(len({r["id"] for r in answers}), 64)
        self.assertEqual(canonical(public), canonical(json.loads(canonical(public))))
        self.assertEqual(canonical(answers), canonical(json.loads(canonical(answers))))
        self.assertEqual({q["normalized"] for q in public[0]["queries"]},
                         {q["normalized"] for q in public[1]["queries"]})
        self.assertTrue(all("label" not in q for row in public for q in row["queries"]))


if __name__ == "__main__":
    unittest.main()
