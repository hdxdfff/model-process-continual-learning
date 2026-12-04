import os
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest.mock import patch

from test_model_process_runtime import ToyBackend

from model_process import Conflict, ModelProcess, ProcessStore
from mpbench.stream_ledger import open_stream


class StreamLedgerTests(unittest.TestCase):
    tasks = ("opaque-a", "opaque-f", "opaque-k")
    budget = {"predict": 10, "verify": 5, "train": 4}
    identity = {"split": "development", "revision": "generator-test-v1"}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = ProcessStore(self.root)
        self.process = ModelProcess.spawn(self.store, ToyBackend(), "stream-test")
        self.base = self.process.commit

    def stream(self, **overrides):
        args = dict(task_ids=self.tasks, delay=1, budgets=self.budget, identity=self.identity)
        return open_stream(self.store, "stream-test", **(args | overrides))

    def first(self, ledger, step, text="predicted", *, prediction=None):
        attempt = ledger.begin("predict", {"predict": 2}, step=step)
        ledger.submit(attempt, f"prompt-{step}", text, {"predict": 1}, prediction=prediction)

    def receipt(self, ledger, step, target="verified answer"):
        attempt = ledger.begin("verify", {"verify": 1}, step=step)
        ledger.release(attempt, self.tasks[step], {"verify": 1},
                       correct=False, verified_target=target)

    def crash(self, run):
        pid = os.fork()
        if not pid:
            try:
                with self.stream() as ledger:
                    run(ledger)
                    os._exit(19)
            except BaseException:
                traceback.print_exc()
                os._exit(99)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 19)

    def test_delay_task_identity_and_metering(self):
        with self.stream() as ledger:
            self.first(ledger, 0)
            with self.assertRaisesRegex(Conflict, "not due"):
                ledger.begin("verify", {"verify": 1}, step=0)
            with self.assertRaisesRegex(Conflict, "released verified"):
                ledger.begin("learn", {"train": 1}, step=0)
            self.first(ledger, 1)
            attempt = ledger.begin("verify", {"verify": 1}, step=0)
            with self.assertRaisesRegex(Conflict, "task ID"):
                ledger.release(attempt, self.tasks[1], {"verify": 1}, correct=True)
            ledger.release(attempt, self.tasks[0], {"verify": 1},
                           correct=False, verified_target="correction")
            self.assertEqual(ledger.experience(0).target, "correction")
            self.assertEqual(ledger.records()["submissions"][0]["receipt"]["correct"], False)
            with self.assertRaisesRegex(Conflict, "already released"):
                ledger.begin("verify", {"verify": 1}, step=0)
            self.assertEqual(ledger.snapshot()["charged"], {"predict": 4, "verify": 1, "train": 0})

    def test_paid_authorization_can_recover_and_retry_after_cursor_advances(self):
        with self.stream(budgets=self.budget | {"purchases":1}) as ledger:
            self.first(ledger, 0)
            paid = ledger.purchase_feedback(0)
            self.first(ledger, 1)
        with self.stream(budgets=self.budget | {"purchases":1}) as ledger:
            self.assertEqual(ledger.purchase_feedback(0), paid)
            self.assertEqual(ledger.pending_paid_feedback(), [{"step":0,"attempt":paid,"release_clock":2}])
            self.assertEqual(ledger.snapshot()["charged"]["purchases"], 1)
            self.assertEqual(ledger.snapshot()["measured"]["purchases"], 1)
            with self.assertRaisesRegex(Conflict, "purchase budget exhausted"):
                ledger.purchase_feedback(1)
            self.receipt(ledger, 0)
            self.assertEqual(ledger.pending_paid_feedback(), [])
            self.assertEqual(ledger.purchase_feedback(0), paid)

    def test_failed_paid_authorization_and_charge_roll_back_together(self):
        import sqlite3

        with self.stream(budgets=self.budget | {"purchases":1}) as ledger:
            self.first(ledger, 0)
            with self.store.transaction() as db:
                db.execute("""CREATE TRIGGER fail_payment BEFORE INSERT ON stream_paid_feedback
                    BEGIN SELECT RAISE(ABORT, 'injected authorization failure'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "injected authorization failure"):
                ledger.purchase_feedback(0)
            self.assertEqual(ledger.snapshot()["charged"]["purchases"], 0)
            self.assertEqual(ledger.pending_paid_feedback(), [])
            self.assertEqual(len(ledger.records()["attempts"]), 1)

    def test_receipt_without_a_verified_target_stays_archive_only(self):
        with self.stream() as ledger:
            self.first(ledger, 0)
            self.first(ledger, 1)
            self.receipt(ledger, 0, target=None)
            self.assertFalse(ledger.experience(0).eligible)
            with self.assertRaisesRegex(Conflict, "verified feedback"):
                ledger.begin("learn", {"train": 1}, step=0)

    def test_crash_after_charge_leaves_cursor_and_cannot_refund_budget(self):
        self.crash(lambda ledger: ledger.begin("predict", {"predict": 9}, step=0))
        with self.stream() as ledger:
            state = ledger.snapshot()
            self.assertEqual(state["cursor"], 0)
            self.assertEqual(state["charged"]["predict"], 9)
            self.assertEqual(state["measured"]["predict"], 0)
            self.assertEqual(ledger.records()["attempts"][0]["status"], "interrupted")
            with self.assertRaisesRegex(Conflict, "budget exhausted"):
                ledger.begin("predict", {"predict": 2}, step=0)
            attempt = ledger.begin("predict", {"predict": 1}, step=0)
            ledger.submit(attempt, "prompt", "retry", {"predict": 1})
            self.assertEqual(ledger.snapshot()["charged"]["predict"], 10)

    def test_crash_after_prediction_preserves_first_submission_and_pending(self):
        answer = {"digit": [0.125, 0.5, 0.25, 0.125], "code": [0.1, 0.2, 0.6, 0.1]}
        self.crash(lambda ledger: self.first(ledger, 0, "first attempt", prediction=answer))
        restored = ModelProcess.resume(self.store, "stream-test", ToyBackend())
        with self.stream() as ledger:
            state = ledger.snapshot()
            self.assertEqual(state["process"]["head"], restored.commit)
            self.assertEqual((state["cursor"], state["clock"]), (1, 1))
            self.assertEqual(state["pending"], [{"step": 0, "release_clock": 2, "task_id": self.tasks[0]}])
            records = ledger.records()
            self.assertEqual(records["submissions"][0]["action"], "first attempt")
            self.assertEqual(records["attempts"][0]["head"], self.base)
            self.assertEqual(records["attempts"][0]["outcome"], {"submitted": True, "prediction": answer})
            with self.assertRaisesRegex(Conflict, "next unsubmitted"):
                ledger.begin("predict", {"predict": 1}, step=0)
            with self.assertRaisesRegex(Conflict, "not due"):
                ledger.begin("verify", {"verify": 1}, step=0)
            self.first(ledger, 1)
            self.assertEqual(ledger.records()["attempts"][1]["outcome"], {"submitted": True})

    def test_crash_after_model_commit_reconciles_and_rollback_keeps_feedback(self):
        with self.stream() as ledger:
            for step in (0, 1):
                self.first(ledger, step)
            self.receipt(ledger, 0)

        def train(ledger):
            ledger.begin("learn", {"train": 2}, step=0)
            self.process.observe(ledger.experience(0))
            result = self.process.learn(self.tasks[0], lambda _: {"gate": 1.0})
            self.assertTrue(result["accepted"])

        self.crash(train)
        restored = ModelProcess.resume(self.store, "stream-test", ToyBackend())
        self.assertEqual(restored.backend.value, 1)
        with self.stream() as ledger:
            self.assertEqual(ledger.records()["attempts"][-1]["status"], "recovered")
            self.assertEqual(ledger.records()["attempts"][-1]["outcome"]["learned_commit"], restored.commit)
            restored.rollback(self.base)
            self.assertEqual(restored.backend.value, 0)
            self.assertEqual(ledger.snapshot()["cursor"], 2)
            self.assertEqual(ledger.snapshot()["charged"]["train"], 2)
            with self.assertRaisesRegex(Conflict, "already consumed"):
                ledger.begin("learn", {"train": 1}, step=0)

    def test_metered_crash_after_model_commit_recovers_original_cost_once(self):
        with self.stream() as ledger:
            self.first(ledger, 0)
            self.first(ledger, 1)
            self.receipt(ledger, 0)

        def train(ledger):
            ledger.begin("learn", {"train": 2}, step=0)
            self.process.observe(ledger.experience(0))
            result = self.process.learn(self.tasks[0], lambda _: {"gate": 1.0})
            self.assertTrue(result["accepted"])

        self.crash(train)
        restored = ModelProcess.resume(self.store, "stream-test", ToyBackend())
        with self.assertRaisesRegex(ValueError, "cost exceeds"):
            with self.stream(learning_cost=lambda _: {"train": 3}):
                self.fail("an invalid recovery cost was accepted")
        with self.stream() as ledger:
            self.assertEqual(ledger.records()["attempts"][-1]["status"], "recovered")
            self.assertEqual(ledger.snapshot()["measured"]["train"], 0)
        with self.stream(learning_cost=lambda metrics: {"train": metrics["steps"]}) as ledger:
            recorded = ledger.records()["attempts"][-1]
            self.assertEqual(recorded["status"], "done")
            self.assertEqual(recorded["outcome"], {
                "learned_commit": restored.commit, "metrics": {"steps": 1}, "recovered": True,
            })
            self.assertEqual(ledger.snapshot()["charged"]["train"], 2)
            self.assertEqual(ledger.snapshot()["measured"]["train"], 1)
            self.assertEqual(restored.backend.value, 1)
            with self.assertRaisesRegex(Conflict, "already consumed"):
                ledger.begin("learn", {"train": 1}, step=0)
        with self.stream(learning_cost=lambda _: self.fail("an already settled cost was billed again")) as ledger:
            self.assertEqual(ledger.snapshot()["measured"]["train"], 1)

    def test_failed_settlement_leaves_no_partial_submission(self):
        with self.stream() as ledger:
            attempt = ledger.begin("predict", {"predict": 2}, step=0)
            original = ledger._settle

            def fail_after_writes(*args):
                original(*args)
                raise OSError("injected pre-commit write failure")

            answer = {"code": [0.3, 0.7]}
            with patch.object(ledger, "_settle", side_effect=fail_after_writes):
                with self.assertRaisesRegex(OSError, "pre-commit"):
                    ledger.submit(attempt, "prompt", "first answer", {"predict": 1}, prediction=answer)
            self.assertEqual(ledger.snapshot()["cursor"], 0)
            self.assertEqual(ledger.records()["submissions"], [])
            self.assertIsNone(ledger.records()["attempts"][0]["outcome"])
            ledger.submit(attempt, "prompt", "first answer", {"predict": 1}, prediction=answer)
            self.assertEqual(ledger.snapshot()["cursor"], 1)
            self.assertEqual(ledger.records()["attempts"][0]["outcome"]["prediction"], answer)

    def test_stale_model_version_cannot_commit_prediction(self):
        with self.stream() as ledger:
            attempt = ledger.begin("predict", {"predict": 1}, step=0)
            ModelProcess.resume(self.store, "stream-test", ToyBackend())
            with self.assertRaisesRegex(Conflict, "version changed"):
                ledger.submit(attempt, "prompt", "stale", {"predict": 1})
            self.assertEqual(ledger.snapshot()["cursor"], 0)
            ledger.cancel(attempt, "stale process")
            self.first(ledger, 0)

    def test_final_delivery_requires_completed_stream_and_frozen_manifest(self):
        with self.stream() as ledger:
            with self.assertRaisesRegex(Conflict, "already has a writer"):
                with self.stream():
                    self.fail("two simultaneous stream writers")
            with self.assertRaisesRegex(Conflict, "unsubmitted"):
                ledger.drain_clock()
            for step in range(3):
                self.first(ledger, step)
            with self.assertRaisesRegex(Conflict, "not due"):
                ledger.begin("verify", {"verify": 1}, step=2)
            ledger.drain_clock()
            self.receipt(ledger, 2)
            self.assertEqual(ledger.snapshot()["clock"], 4)
        with self.assertRaisesRegex(Conflict, "manifest changed"):
            with self.stream(task_ids=self.tasks[::-1]):
                self.fail("a different stream reopened the existing run")


if __name__ == "__main__":
    unittest.main()
