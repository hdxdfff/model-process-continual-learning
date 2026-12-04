from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpbench.generator import CareerConfig, generate_career
from mpbench.microworld import materialize_micro_repositories, write_execution_manifest


class MicroWorldTests(unittest.TestCase):
    def test_each_task_has_an_isolated_failing_selector_without_private_labels(self) -> None:
        career = generate_career(CareerConfig(tasks_per_project=6))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            executions = materialize_micro_repositories(career, output)
            write_execution_manifest(executions, output)
            manifest = (output / "executions.public.jsonl").read_text(encoding="utf-8")
            self.assertEqual(len(executions), len(career))
            self.assertNotIn("latent_rule", manifest)
            first = executions[0]
            completed = subprocess.run(
                first.test_command.split(),
                cwd=output / first.repo_relative_path,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
