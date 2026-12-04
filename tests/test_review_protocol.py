import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("review_runner", ROOT / "scripts/run_review_supervised.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ReviewProtocolTests(unittest.TestCase):
    def test_failed_and_heldout_examples_never_update(self):
        self.assertFalse(runner.accept_review(False, "online-lora"))
        self.assertFalse(runner.accept_review(True, "rag"))
        self.assertTrue(runner.accept_review(True, "online-lora"))

    def test_budget_counts_serialized_archive_including_escaping(self):
        memory = []
        item = 'quoted "text" with newline\n'
        budget = len(runner.serialize_archive([item]))
        runner.append_bounded(memory, item, budget)
        self.assertEqual(runner.archive_bytes(memory), budget)
        runner.append_bounded(memory, item, budget)
        self.assertEqual(memory, [item])
        self.assertLessEqual(runner.archive_bytes(memory), budget)
        self.assertEqual(json.loads(runner.serialize_archive(memory)), memory)

    def test_oversized_entry_and_invalid_budget(self):
        memory = []
        runner.append_bounded(memory, "x" * 1000, 10)
        self.assertEqual(memory, [])
        with self.assertRaises(ValueError):
            runner.append_bounded(memory, "x", 0)

    def test_retrieval_ranks_relevant_ticket_and_ties_stably(self):
        memory = ["Ticket: release context on shutdown\nCorrect label: lifecycle", "Ticket: invalidate cache after change\nCorrect label: cache"]
        self.assertEqual(runner.retrieve(memory, "invalidate cache after change", 1), [memory[1]])
        self.assertEqual(runner.retrieve(memory, "absent", 1), [memory[0]])


if __name__ == "__main__":
    unittest.main()
