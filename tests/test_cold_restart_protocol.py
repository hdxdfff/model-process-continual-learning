import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_model_process_cold_restart import ROOT, compare, digest, frozen_sources


class ColdRestartProtocolTests(unittest.TestCase):
    def record(self):
        return {"boot": {"boot_id": "boot-before"}, "process_id": "mp-cold", "head": "head",
                "base": {"hash": "base"}, "objects": {"adapter": "hash"}, "parts": {"fast": "hash"},
                "state": {"goals": {}}, "sources": {"runtime": "hash"}, "environment": {"torch": "pinned"},
                "outputs": {"input": "fixed"}}

    def test_warm_interpreter_does_not_count_as_cold(self):
        value = self.record()
        with self.assertRaisesRegex(ValueError, "not a cold restart"):
            compare(value, value, {"boot_id": "boot-before"})

    def test_only_exact_state_passes(self):
        expected = self.record()
        self.assertTrue(compare(expected, copy.deepcopy(expected), {"boot_id": "boot-after"})["passed"])
        for key in ("head", "base", "objects", "parts", "state", "sources", "environment", "outputs"):
            actual = copy.deepcopy(expected)
            actual[key] = "changed"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare(expected, actual, {"boot_id": "boot-after"})

    def test_frozen_runtime_sources_match_manifest(self):
        baseline = json.loads((ROOT / "docs/runtime-v0.1-freeze.json").read_text())
        snapshot = ROOT / "research/runtime-v0.1/source"
        checkout = {}
        for name, expected in baseline["sources"].items():
            self.assertEqual(digest((snapshot / name).read_bytes()), expected, name)
            checkout[name] = digest((ROOT / name).read_bytes())

        if checkout == baseline["sources"]:
            sources = frozen_sources()
            self.assertEqual({name: sources[name] for name in checkout}, baseline["sources"])
        else:
            with self.assertRaisesRegex(ValueError, "runtime differs from runtime-v0.1"):
                frozen_sources()


if __name__ == "__main__":
    unittest.main()
