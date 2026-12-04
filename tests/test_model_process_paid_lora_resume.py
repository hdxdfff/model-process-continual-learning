"""Exercise the ordinary paid LoRA controller with a real isolated toy worker."""

import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from json import loads
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_model_process_runtime import ToyBackend

from model_process import Conflict, ModelProcess
from model_process.isolated_backend import IsolatedBackend, serve_backend
from model_process.store import canonical
from mpbench.stream_ledger import StreamLedger


class PaidAnswerBackend(ToyBackend):
    def infer(self, observation):
        cases = loads(observation)["cases"]
        score = [float(index == self.value % 4) for index in range(4)]
        return [{"digit": score, "code": score, "tokens": [2, 2], "padded": 16} for _ in cases]

    def update_fast(self, examples, steps):
        super().update_fast(examples, steps)
        return {"source": loads(examples[0].target)["id"], "optimizer_steps": steps,
                "tokens": [2, 2], "padded": 16, "loss": 0.125}


class FixtureWorkerPool:
    def __init__(self, directory, completed_workers):
        self.directory = directory
        self.completed_workers = completed_workers
        self.released = []

    def launch(self, ident):
        log = self.directory / f"worker-{self.completed_workers + len(self.released) + 1:03}.log"
        with log.open("xb") as error:
            backend = IsolatedBackend(
                [sys.executable, "-B", str(Path(__file__).resolve()), "worker"],
                cwd=Path(__file__).resolve().parents[1], env=os.environ.copy(), stderr=error,
            )
        self.released.append({"pid": backend.pid, "log": log.name, "actor": ident})
        return backend

    def evidence(self, denied, *, notes=None):
        from scripts.model_process_cycle_workload import file_hash

        for note in self.released if notes is None else notes:
            assert not Path(f"/proc/{note['pid']}").exists()
            yield note | {"reaped": True, "log_sha256": file_hash(self.directory / note["log"]),
                          "kernel_denied": denied, "time_ns": 0}


@unittest.skipUnless(sys.version_info >= (3, 12) and find_spec("torch"),
                     "the paid LoRA runner requires Python 3.12 and torch")
class PaidLoRAResumeTests(unittest.TestCase):
    def setUp(self):
        from scripts import run_model_process_paid_lora as runner

        self.runner = runner
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cohort = self.root / "dataset" / "cohorts" / "41"
        self.cohort.mkdir(parents=True)
        self.configure(cycles=4, window=5)

    def configure(self, cycles, window):
        self.items = [{"task": {"task_id": f"public-{step}"}, "scope": step // 25} for step in range(5 * cycles)]
        path = self.cohort / "public.json"
        path.write_bytes(canonical({"stream": self.items}))
        self.entry = {"seed": 41, "objects": {"public": self.runner.file_hash(path)}}
        self.method = {"cycles": cycles, "resident_window": window,
                       "budget": self.runner.budget(cycles) | {"purchases": cycles, "receipt_calls": cycles}}

    def args(self, name, resume=False):
        directory = self.root / name
        if not directory.exists():
            directory.mkdir()
            self.runner.put(directory / "registration.json", {"fixture": "same schedule"})
        return SimpleNamespace(output=directory, dataset=self.root / "dataset", resume=resume)

    @contextmanager
    def assessor(self, cohort, objects, store, *, durable):
        from sqlite3 import connect

        with connect(store) as db:
            def receipt(attempt):
                step, = db.execute("SELECT step FROM stream_attempts WHERE id=?", (attempt,)).fetchone()
                target = canonical({"id": self.items[step]["task"]["task_id"]}).decode()
                return {"correct": True, "verified_target": target}

            yield receipt

    def run_arm(self, args, *, crash_after=None, after_seal=None, interrupt=None):
        runner = self.runner
        publish = runner.atomic_training_record

        def publish_then_crash(path, payload):
            if interrupt == ("before-record", path.name):
                os._exit(43)
            publish(path, payload)
            if path.name == "training-progress.json" and payload["cursor"] == crash_after:
                os._exit(43)
            if path.name == after_seal:
                os._exit(43)

        def interrupt_after(operation, event, select):
            def call(owner, *args, **kwargs):
                result = operation(owner, *args, **kwargs)
                if interrupt is not None and interrupt[0] == event and interrupt[1] == select(owner, args):
                    os._exit(43)
                return result
            return call

        def run():
            with (patch.object(runner, "workers", side_effect=lambda args, entry, folder, ident, store, mode,
                               *, timeout, completed_workers: (FixtureWorkerPool(folder, completed_workers), 0)),
                  patch.object(runner, "restore_warm_start", return_value={"warmup": "fixture"}),
                  patch.object(runner, "assessor", self.assessor),
                  patch.object(runner, "observation", side_effect=lambda item: item),
                  patch.object(runner, "atomic_training_record", publish_then_crash),
                  patch.object(StreamLedger, "begin", interrupt_after(
                      StreamLedger.begin, "reserve", lambda ledger, args: (args[0], ledger.snapshot()["cursor"]))),
                  patch.object(StreamLedger, "submit", interrupt_after(
                      StreamLedger.submit, "submit", lambda ledger, _: ledger.snapshot()["cursor"] - 1)),
                  patch.object(StreamLedger, "release", interrupt_after(
                      StreamLedger.release, "release", lambda _, args: args[1])),
                  patch.object(ModelProcess, "learn", interrupt_after(
                      ModelProcess.learn, "learn", lambda _, args: args[0])),
                  patch.object(ModelProcess, "hibernate", interrupt_after(
                      ModelProcess.hibernate, "hibernate", lambda _, args: None))):
                runner.run(args, self.method, self.entry)

        if crash_after is None and after_seal is None and interrupt is None:
            run()
            return
        pid = os.fork()
        if pid == 0:
            try:
                run()
            except BaseException:
                from traceback import print_exc
                print_exc()
                os._exit(97)
            os._exit(99)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 43)

    def branch(self, args):
        return self.runner.run_folder(args.output, self.entry["seed"], self.runner.MODE)

    def compare(self, resumed, uninterrupted):
        branch, control = self.branch(resumed), self.branch(uninterrupted)
        self.assertEqual((branch / "ledger.json").read_bytes(), (control / "ledger.json").read_bytes())
        actual = self.runner.read(branch / "training.json")
        expected = self.runner.read(control / "training.json")
        for field in ("first", "paid", "released", "prefixes"):
            self.assertEqual(actual[field], expected[field])
        for first, second in zip(actual["segments"], expected["segments"], strict=True):
            fields = ("stop", "head", "snapshot", "witness", "spent")
            self.assertEqual([first[field] for field in fields], [second[field] for field in fields])
        self.assertEqual(len({note["pid"] for note in actual["workers"]}), 4)
        self.assertEqual(len(actual["first"]), 20)
        self.assertEqual(len(actual["released"]), 4)

    def test_cold_resume_after_a_sealed_window_matches_uninterrupted_stream(self):
        self.run_arm(self.args("control"))
        initial = self.args("resume")
        self.run_arm(initial, crash_after=5)
        branch = self.branch(initial)
        first_log = (branch / "worker-001.log").read_bytes()
        self.assertFalse((branch / "training-seal.json").exists())
        reopened = self.args("resume", resume=True)
        self.run_arm(reopened)
        self.assertEqual((branch / "worker-001.log").read_bytes(), first_log)
        self.compare(reopened, self.args("control"))
        sealed = (branch / "training-seal.json").read_bytes()
        self.run_arm(reopened)
        self.assertEqual((branch / "training-seal.json").read_bytes(), sealed)

    def test_restart_inside_windows_reconstructs_committed_stream_operations(self):
        control = self.args("control")
        self.run_arm(control)
        resumed = self.args("partial")
        branch = self.branch(resumed)
        self.run_arm(resumed, interrupt=("submit", 0))
        self.assertFalse((branch / "training-progress.json").exists())
        resumed = self.args("partial", resume=True)
        self.run_arm(resumed, interrupt=("release", "public-5"))
        self.assertEqual(self.runner.read(branch / "training-progress.json")["cursor"], 5)
        self.run_arm(resumed, interrupt=("learn", "public-15"))
        self.assertEqual(self.runner.read(branch / "training-progress.json")["cursor"], 15)
        self.run_arm(resumed)

        actual = self.runner.read(branch / "training.json")
        expected = self.runner.read(self.branch(control) / "training.json")
        for field in ("first", "paid", "released", "prefixes"):
            self.assertEqual(actual[field], expected[field])
        self.assertEqual(len(actual["workers"]), 4)
        self.assertEqual([note["start"] for note in actual["replaced_workers"]], [0, 5, 15])
        self.assertEqual(len({note["pid"] for note in actual["workers"] + actual["replaced_workers"]}), 7)
        for resumed_segment, control_segment in zip(actual["segments"], expected["segments"], strict=True):
            self.assertEqual({k: v for k, v in resumed_segment.items() if k != "seconds"},
                             {k: v for k, v in control_segment.items() if k != "seconds"})

        ledger = self.runner.read(branch / "ledger.json")
        baseline = self.runner.read(self.branch(control) / "ledger.json")
        self.assertEqual(ledger["submissions"], baseline["submissions"])
        recovered = []
        for row in ledger["attempts"]:
            if row["outcome"].pop("recovered", False):
                recovered.append(row["step"])
        self.assertEqual(recovered, [15])
        for pair in zip(ledger["attempts"], baseline["attempts"], strict=True):
            for row in pair:
                del row["generation"]
            self.assertEqual(*pair)

    def test_restart_after_model_hibernation_finishes_seal_without_a_new_worker(self):
        initial = self.args("hibernated")
        self.run_arm(initial, crash_after=5)
        branch = self.branch(initial)
        resumed = self.args("hibernated", resume=True)
        self.run_arm(resumed, interrupt=("hibernate", None))
        self.assertEqual(self.runner.read(branch / "training-progress.json")["cursor"], 5)
        self.run_arm(resumed)
        trace = self.runner.read(branch / "training.json")
        self.assertTrue((branch / "training-seal.json").is_file())
        self.assertEqual([note["log"] for note in trace["workers"]],
                         [f"worker-{index:03}.log" for index in range(1, 5)])
        self.assertIsNone(trace["segments"][1]["seconds"])
        self.assertIsNotNone(trace["segments"][1]["witness"])
        ledger = self.runner.read(branch / "ledger.json")
        self.assertEqual([row["outcome"]["purpose"] for row in ledger["attempts"]
                          if row["kind"] == "probe" and row["step"] is None],
                         ["before-hibernation", "restored"])

    def test_restart_between_final_artifacts_reuses_all_trained_windows(self):
        self.configure(cycles=60, window=25)
        initial = self.args("finalize")
        self.run_arm(initial, after_seal="training.json")
        branch = self.branch(initial)
        self.assertFalse((branch / "training-seal.json").exists())
        trace = self.runner.read(branch / "training.json")
        reopened = self.args("finalize", resume=True)
        self.run_arm(reopened)
        self.assertEqual(self.runner.read(branch / "training.json"), trace)
        self.assertTrue((branch / "training-seal.json").is_file())

    def test_unsettled_prediction_keeps_its_reservation_after_restart(self):
        from model_process import ProcessStore

        initial = self.args("reserved")
        self.run_arm(initial, interrupt=("reserve", ("predict", 19)))
        branch = self.branch(initial)
        with self.assertRaisesRegex(Conflict, "experiment budget exhausted"):
            self.run_arm(self.args("reserved", resume=True))
        with ProcessStore(branch / "state").connect() as db:
            interrupted = db.execute("SELECT status, actual FROM stream_attempts WHERE kind='predict' AND step=19")
            self.assertEqual([tuple(row) for row in interrupted], [("interrupted", None)])
            self.assertEqual(db.execute("SELECT cursor FROM stream_manifest").fetchone()[0], 19)
        self.assertFalse((branch / "training-seal.json").exists())

    def test_rejects_a_worker_without_durable_launch_identity(self):
        initial = self.args("startup")
        self.run_arm(initial, interrupt=("before-record", "worker-001.started.json"))
        branch = self.branch(initial)
        self.assertTrue((branch / "worker-001.log").exists())
        with self.assertRaisesRegex(Conflict, "cannot establish worker identity"):
            self.run_arm(self.args("startup", resume=True))
        self.assertFalse((branch / "worker-002.log").exists())

    def test_rejects_a_second_controller_before_opening_another_worker(self):
        from fcntl import LOCK_EX, LOCK_NB, flock

        initial = self.args("locked")
        self.run_arm(initial, crash_after=5)
        branch = self.branch(initial)
        checkpoint = (branch / "training-progress.json").read_bytes()
        with (branch / ".training-controller.lock").open("a+b") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            with self.assertRaisesRegex(Conflict, "already has a controller"):
                self.run_arm(self.args("locked", resume=True))
        self.assertEqual((branch / "training-progress.json").read_bytes(), checkpoint)
        self.assertFalse((branch / "worker-002.log").exists())

    def test_refuses_a_checkpoint_whose_model_has_already_advanced(self):
        from model_process import ModelProcess, ProcessStore

        initial = self.args("advanced")
        self.run_arm(initial, crash_after=5)
        branch = self.branch(initial)
        ModelProcess.resume(ProcessStore(branch / "state"), "paid-lora-41", PaidAnswerBackend())
        with self.assertRaisesRegex(Conflict, "beyond the last sealed training window"):
            self.run_arm(self.args("advanced", resume=True))
        self.assertFalse((branch / "worker-002.log").exists())


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    serve_backend(PaidAnswerBackend())
