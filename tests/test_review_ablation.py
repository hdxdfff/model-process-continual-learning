import json
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_ablation_protocol as protocol
import run_review_supervised as base


def item(ticket, label):
    return f"Ticket: {ticket}\nCorrect label: {label}"


class ReviewAblationTests(unittest.TestCase):
    def test_same_size_same_timestamp_edits_ignore_stale_bytecode(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "logic.py"
            source.write_text("value = 0\n")
            os.utime(source, (1000000000, 1000000000))
            py_compile.compile(str(source), doraise=True)
            source.write_text("value = 1\n")
            os.utime(source, (1000000000, 1000000000))
            with protocol.isolated_test_bytecode():
                result = subprocess.run([sys.executable, "-c", "import logic; assert logic.value == 1"],
                                        cwd=folder, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_single_and_fixed_share_top_one(self):
        memory = [item("shutdown resource", "lifecycle"), item("cache revision", "cache")]
        for mode in ("fixed", "single"):
            self.assertEqual(protocol.select_reviews(memory, "cache revision", mode), [memory[1]])

    def test_balanced_keeps_best_per_available_label_and_stable_order(self):
        memory = [item("cache revision", "cache"), item("cache", "cache"),
                  item("resource shutdown", "lifecycle"), item("owner", "ownership")]
        result = protocol.select_reviews(memory, "cache revision", "balanced")
        self.assertEqual(result, [memory[0], memory[2], memory[3]])
        self.assertEqual(len(set(map(protocol.review_label, result))), len(result))

    def test_balanced_does_not_invent_missing_categories(self):
        memory = [item("owner", "ownership")] * 8
        self.assertEqual(len(protocol.select_reviews(memory, "owner", "balanced")), 1)
        self.assertEqual(protocol.select_reviews([], "cache", "single"), [])

    def test_feedback_archive_excludes_heldout_even_when_it_fits(self):
        tasks = [{"project_id": "train", "ticket": "train", "latent_rule": "cache"},
                 {"project_id": "held", "ticket": "secret", "latent_rule": "lifecycle"}]
        memory = protocol.feedback_archive(tasks, "held", 10000)
        self.assertEqual(memory, [item("train", "cache")])

    def test_feedback_archive_respects_serialized_cap(self):
        tasks = [{"project_id": "train", "ticket": "first", "latent_rule": "cache"},
                 {"project_id": "train", "ticket": "second", "latent_rule": "cache"}]
        budget = base.archive_bytes([item("second", "cache")])
        memory = protocol.feedback_archive(tasks, "held", budget)
        self.assertEqual(memory, [item("second", "cache")])
        self.assertLessEqual(base.archive_bytes(memory), budget)

    def test_count_matching_is_unique_evenly_spaced_and_label_independent(self):
        for count in range(46):
            indices = protocol.update_indices(45, count)
            self.assertEqual(len(indices), count)
            self.assertTrue(all(0 <= i < 45 for i in indices))
        self.assertEqual(protocol.update_indices(6, 3), {1, 3, 5})
        with self.assertRaises(ValueError):
            protocol.update_indices(3, 4)

    def test_invalid_mode_and_label_fail_closed(self):
        with self.assertRaises(ValueError):
            protocol.select_reviews([], "cache", "typo")
        with self.assertRaises(ValueError):
            protocol.review_label("Correct label: nonsense")

    def test_resume_rejects_incompatible_results(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.json"
            context = {"source_hashes": {"a": "hash"}, "career_files": {}}
            self.assertFalse(protocol.valid_existing(path, context, "rag-single-success"))
            result = {
                "protocol_version": protocol.PROTOCOL, "condition": "rag-single-success",
                "source_hashes": context["source_hashes"], "career_files": {},
                "code_hashes": protocol.code_hashes(),
            }
            protocol.write_json(path, result)
            self.assertTrue(protocol.valid_existing(path, context, "rag-single-success"))
            result["source_hashes"] = {}
            protocol.write_json(path, result)
            with self.assertRaises(ValueError):
                protocol.valid_existing(path, context, "rag-single-success")
