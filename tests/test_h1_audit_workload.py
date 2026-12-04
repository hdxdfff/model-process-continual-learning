import json
import unittest
from collections import Counter
from pathlib import Path

from mpbench.h1_audit_workload import make_audit, query_prompt
from mpbench.h1_workload import DSL, TABLE

PLAN = json.loads(Path("configs/h1-independent-audit.json").read_text())
FIXTURE_PLAN = {**PLAN, "history_seeds": [41001, 41002]}


class AuditWorkloadTests(unittest.TestCase):
    def test_separate_balanced_protocols_and_novel_families(self):
        public, private = make_audit(FIXTURE_PLAN, "test-only fixture nonce")
        self.assertEqual(len(public), 4)
        self.assertEqual(len(private), 96)
        identifiers = [task["id"] for record in public for task in record["queries"]]
        self.assertEqual(len(set(identifiers)), 96)
        self.assertEqual(set(identifiers), {row["id"] for row in private})
        dev_families = {
            "-".join((domain, *pattern)) for domain, families in (("dsl", DSL), ("table", TABLE))
            for patterns in families.values() for pattern in patterns
        }
        self.assertTrue(dev_families.isdisjoint(row["family"] for row in private))
        counts = Counter((r["seed"], r["protocol"], r["domain"], r["label"]) for r in private)
        self.assertEqual(set(counts.values()), {3})

    def test_supports_are_nested_and_query_answers_are_not_projected(self):
        public, private = make_audit(FIXTURE_PLAN, "second test-only nonce")
        for record in public:
            self.assertEqual(len(record["support"]), 16)
            self.assertEqual({s["public_remainder"] for s in record["support"][:4]}, set(range(4)))
            for task in record["queries"]:
                self.assertEqual(set(task), {"id", "domain", "problem"})
                prompts = [query_prompt(record, task, q) for q in PLAN["support_sizes"]]
                self.assertNotIn(" -> ", prompts[0])
                self.assertTrue(all(task["id"] not in text for text in prompts))
                for q, text in zip(PLAN["support_sizes"], prompts, strict=True):
                    self.assertEqual(text.count(" -> "), q)
        self.assertNotEqual(private, make_audit(FIXTURE_PLAN, "another fixture nonce")[1])
        self.assertEqual((public, private), make_audit(FIXTURE_PLAN, "second test-only nonce"))


if __name__ == "__main__":
    unittest.main()
