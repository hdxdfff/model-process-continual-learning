import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from model_process.store import canonical
from mpbench.mechanism_audit_workload import FAMILIES, make_heldout
from mpbench.mechanism_workload import FAMILIES as VISIBLE_FAMILIES, binding_from_support

PLAN = json.loads(Path("configs/mechanism-independent-audit.json").read_text())
TEST_PLAN = {**PLAN, "history_seeds": PLAN["history_seeds"][:2]}


class MechanismAuditWorkloadTests(unittest.TestCase):
    def test_paired_semantics_with_new_families_and_protocols(self):
        public, private = make_heldout(TEST_PLAN, "fixture seed, never used for the audit")
        self.assertEqual(len(public), 4)
        self.assertEqual(len(private), 128)
        new_families = {value for family_set in FAMILIES.values() for value in family_set}
        seen = {value for lane in VISIBLE_FAMILIES.values() for family_set in lane.values() for value in family_set}
        self.assertTrue(new_families.isdisjoint(seen))
        self.assertEqual({row["family"] for row in private}, new_families)
        self.assertEqual(len({q["id"] for r in public for q in r["queries"]}), 128)
        self.assertEqual(set(Counter((a["seed"], a["protocol"], a["domain"], a["digit"]) for a in private).values()), {4})
        answers = {a["id"]: a for a in private}
        for first, second in zip(public[::2], public[1::2], strict=True):
            a = {q["pair"]: q for q in first["queries"]}
            b = {q["pair"]: q for q in second["queries"]}
            self.assertEqual(a.keys(), b.keys())
            for case in a:
                self.assertEqual(a[case]["normalized"], b[case]["normalized"])
                self.assertNotEqual(a[case]["raw"], b[case]["raw"])
                self.assertEqual(answers[a[case]["id"]]["digit"], answers[b[case]["id"]]["digit"])
        for lane in public:
            mapping = binding_from_support(lane["support"])
            for q in lane["queries"]:
                self.assertEqual(set(q), {"id", "pair", "domain", "raw", "normalized", "binding_probe"})
                self.assertEqual(mapping[q["binding_probe"]], answers[q["id"]]["binding_label"])

    def test_reveal_rebuilds_both_projections(self):
        a = make_heldout(TEST_PLAN, "fixture salt A")
        b = make_heldout(TEST_PLAN, "fixture salt A")
        self.assertEqual(canonical(a), canonical(b))
        self.assertNotEqual(hashlib.sha256(canonical(a)).digest(),
                            hashlib.sha256(canonical(make_heldout(TEST_PLAN, "fixture salt B"))).digest())


if __name__ == "__main__":
    unittest.main()
