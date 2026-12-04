import json
from pathlib import Path
import unittest

from model_process.store import canonical
from scripts.run_targeted_table_confirmatory_audit import PLAN, workload


class TargetedTableConfirmatoryTests(unittest.TestCase):
    def test_balanced_verified_tables_and_paired_protocol_views(self):
        plan = json.loads(Path(PLAN).read_bytes())
        plan["history_seeds"] = [96401]
        public, evaluator = workload(plan, "2" * 64)
        answers = {item["id"]: item for item in evaluator}
        for view in public:
            code = dict(view["support"])
            by_domain = {d: [] for d in plan["domains"]}
            for task in view["queries"]:
                expected = answers[task["id"]]
                by_domain[task["domain"]].append(expected["label"])
                if task["domain"] != "table":
                    continue
                rows = task["wire"]
                if view["protocol"] == "column-arrays":
                    rows = [dict(zip(rows["fields"], fields, strict=True)) for fields in rows["table"]]
                rule = task["rule"]
                if expected["family"] == 0:
                    direction = 1 if "largest rank" in rule else -1
                    pool = [r for r in rows if (r["team"], r["area"]) == ("V", "Y")]
                    sorted_rows = sorted(pool, key=lambda r: (direction * r["rank"], r["tie"]), reverse=True)
                else:
                    pool = [r for r in rows if "V" == r["team"] or "Y" == r["area"]]
                    sorted_rows = sorted([r for r in pool if r["rank"] >= 2],
                                         key=lambda r: r["tie"], reverse="largest tie" in rule)
                self.assertEqual(code[str(sorted_rows[0]["value"])], expected["label"])
            for values in by_domain.values():
                self.assertEqual(len(values), 16)
                self.assertTrue(all(values.count(letter) == 4 for letter in "ABCD"))
        self.assertEqual({q["normalized"] for q in public[0]["queries"]},
                         {q["normalized"] for q in public[1]["queries"]})
        self.assertEqual(canonical(public), canonical(json.loads(canonical(public))))


if __name__ == "__main__":
    unittest.main()
