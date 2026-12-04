import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_model_process_paid_neural_retrieval import READOUT_WINDOW, sealed_windows


class NeuralRetrievalWindowsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.counts = {"stream": READOUT_WINDOW - 1, "terminal": 2, "old_before": 1}
        self.first = [["stream", i, {"task_id": f"stream-{i}"}] for i in range(READOUT_WINDOW - 1)]
        self.first.append(["terminal", 0, {"task_id": "terminal-0"}])
        self.second = [["terminal", 1, {"task_id": "terminal-1"}],
                       ["old_before", 0, {"task_id": "old-0"}]]

    def seal(self, number, rows, pid):
        log = self.directory / f"worker-{number:03d}.log"
        log.write_text("Kernel denied evaluator read\n" * 8)
        path = self.directory / f"window-{number:03d}.json"
        put(path, {
            "registration": "test-digest", "seed": 31, "state": "warm-frozen",
            "first_row": READOUT_WINDOW * (number - 1), "rows": rows, "elapsed_ns": 3_000_000,
            "worker": {"pid": pid, "log": log.name, "log_sha256": file_hash(log),
                       "allocated_cuda": 1, "reaped": True, "kernel_denied": 8, "time_ns": 2_000_000},
        })
        return file_hash(path)

    def read_windows(self, seals):
        return sealed_windows(self.directory, "test-digest", 31, "warm-frozen", self.counts, seals)

    def test_reassembles_a_window_split_inside_an_endpoint_group(self):
        result, resources = self.read_windows([self.seal(1, self.first, 101), self.seal(2, self.second, 102)])
        self.assertEqual(resources, {"worker_loads": 2, "worker_load_ns": 4_000_000,
                                     "window_elapsed_ns": 6_000_000, "forward_calls": READOUT_WINDOW + 2})
        self.assertEqual(result["terminal"], [{"task_id": "terminal-0"}, {"task_id": "terminal-1"}])
        self.assertEqual(len(result["stream"]), READOUT_WINDOW - 1)

    def test_rejects_missing_window_even_after_a_full_first_window(self):
        with self.assertRaises(ValueError):
            self.read_windows([self.seal(1, self.first, 101)])

    def test_rejects_a_reordered_window_with_valid_hashes_and_group_counts(self):
        with self.assertRaises(AssertionError):
            self.read_windows([self.seal(1, self.first, 101),
                               self.seal(2, list(reversed(self.second)), 102)])

    def test_rejects_reused_process_identity(self):
        with self.assertRaises(AssertionError):
            self.read_windows([self.seal(1, self.first, 101), self.seal(2, self.second, 101)])

    def test_rejects_window_modified_after_its_seal(self):
        seals = [self.seal(1, self.first, 101), self.seal(2, self.second, 102)]
        (self.directory / "window-002.json").write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError, "changed registered object"):
            self.read_windows(seals)


class PairedHistoryInferenceTests(unittest.TestCase):
    def test_all_positive_differences_still_have_limited_sign_resolution(self):
        from itertools import product

        from scripts.audit_model_process_paid_neural_retrieval import paired_summary

        values = [0.02, 0.05, 0.08]
        result = paired_summary(values, list(product(range(3), repeat=3)), list(product((-1, 1), repeat=3)))
        self.assertAlmostEqual(result["difference"], 0.05)
        self.assertEqual(result["interval"], [0.02, 0.08])
        self.assertEqual(result["sign_flip_p_two_sided"], 0.25)
