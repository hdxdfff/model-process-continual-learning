import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analysis", ROOT / "scripts/analyze_qwen35_sweep.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class SweepAnalysisTests(unittest.TestCase):
    def test_passed_heldout_update_is_rejected(self):
        manifest = {"public_stream_sha256": "stream", "config": {"seed": 7}, "task_count": 1}
        result = {
            "condition": "online-lora", "task_stream_sha256": "stream", "run_seed": 7,
            "model": "model", "determinism": {"warn_only": False}, "lora_rank": 8,
            "protocol_version": "mpbench-v2-accepted-fixed-seed",
            "retention_before_train_success": 0.8, "retention_after_train_success": 0.8,
            "forgetting": 0.0,
            "records": [{"passed": True, "held_out": True, "review_loss": 1.0}],
        }
        with self.assertRaisesRegex(ValueError, "failed_update_gating"):
            analysis.validate_result(result, "online-lora", manifest, Path("career"))
