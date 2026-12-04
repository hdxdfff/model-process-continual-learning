import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_process import BaseRef, Conflict, Experience, ModelProcess, ProcessStore, Validation
from model_process.verifier import run_verifier


BASE = BaseRef("test-base", "immutable-test-v1", "a" * 64)


class ToyBackend:
    base_ref = BASE

    def __init__(self):
        self.value = 0
        self.optimizer = 0
        self.rng = 0
        self.unloaded = False

    def snapshot(self):
        return {"state.json": json.dumps([self.value, self.optimizer, self.rng]).encode()}

    def restore(self, snapshot):
        self.value, self.optimizer, self.rng = json.loads(snapshot["state.json"])

    def infer(self, observation):
        return self.value

    def update_fast(self, examples, steps):
        self.value += steps
        self.optimizer += steps
        self.rng += 1
        return {"steps": steps}

    consolidate = update_fast

    def unload(self):
        self.unloaded = True


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ProcessStore(self.temp.name)
        self.backend = ToyBackend()
        self.process = ModelProcess.spawn(self.store, self.backend, "mp-test")

    def episode(self, key="e1", **kwargs):
        values = dict(episode_id=key, process_id=self.process.process_id,
                      parent_commit=self.process.commit, observation="task", actions=("act",),
                      outcome="external tests passed", reward=1., verifier="pytest",
                      evidence="exit=0", passed=True, target="verified repair")
        values.update(kwargs)
        result = Experience(**values)
        self.process.observe(result)
        return result

    def test_accepted_update_and_exact_restart_without_archive(self):
        self.episode()
        result = self.process.learn("e1", lambda b: {"general": 1.})
        self.assertTrue(result["accepted"])
        self.assertEqual(self.backend.value, 1)
        self.process.hibernate()
        self.assertTrue(self.backend.unloaded)
        # A new store and backend simulate a fresh interpreter/machine.
        store = ProcessStore(self.temp.name)
        backend = ToyBackend()
        restored = ModelProcess.resume(store, "mp-test", backend)
        store.replay = lambda *a, **k: self.fail("inference accessed archive")
        self.assertEqual(restored.infer("new task"), 1)
        self.assertEqual(backend.optimizer, 1)

    def test_rejection_restores_optimizer_rng_and_head(self):
        self.episode()
        original, head = self.backend.snapshot(), self.process.commit
        result = self.process.learn("e1", lambda b: {"general": 1. - b.value}, max_drop=.01)
        self.assertFalse(result["accepted"])
        self.assertEqual(self.backend.snapshot(), original)
        self.assertEqual(self.process.commit, head)
        self.assertIsNone(self.store.experience("mp-test", "e1")[1])

    def test_exception_restores_candidate(self):
        self.episode()
        original = self.backend.snapshot()
        def evaluate(backend):
            if backend.value:
                raise RuntimeError("broken evaluator")
            return {"general": 1.}
        with self.assertRaises(RuntimeError):
            self.process.learn("e1", evaluate)
        self.assertEqual(self.backend.snapshot(), original)

    def test_publication_io_error_restores_candidate_and_leaves_head_unchanged(self):
        self.episode()
        original, head = self.backend.snapshot(), self.process.commit
        def broken_publish(*args, **kwargs):
            self.store.put(b"unreferenced crash object")
            raise OSError("disk write failed")
        self.store.publish = broken_publish
        with self.assertRaises(OSError):
            self.process.learn("e1", lambda b: {"general": 1.})
        self.assertEqual(self.backend.snapshot(), original)
        self.assertEqual(self.store.process("mp-test")["head"], head)
        self.assertIsNone(self.store.experience("mp-test", "e1")[1])

    def test_failed_spawn_does_not_leave_a_process_without_a_head(self):
        backend = ToyBackend()
        backend.snapshot = lambda: {"not-json": b"snapshot"}
        with self.assertRaises(TypeError):
            ModelProcess.spawn(self.store, backend, "mp-broken", goals={"invalid": object()})
        with self.assertRaises(KeyError):
            self.store.process("mp-broken")

    def test_goals_survive_resume_and_foreign_rollback_rejected(self):
        self.process.state["goals"] = {"role": "coder", "budget": 12}
        self.process.checkpoint()
        restored = ModelProcess.resume(self.store, "mp-test", ToyBackend())
        self.assertEqual(restored.state["goals"], {"role": "coder", "budget": 12})
        other = ModelProcess.spawn(self.store, ToyBackend(), "mp-other")
        original = restored.backend.snapshot()
        with self.assertRaises(ValueError):
            restored.rollback(other.commit)
        self.assertEqual(restored.backend.snapshot(), original)

    def test_foreign_rollback_denied_before_reading_any_checkpoint_object(self):
        foreign_backend = ToyBackend()
        foreign_backend.value = 99
        foreign = ModelProcess.spawn(self.store, foreign_backend, "mp-foreign")
        original, head = self.backend.snapshot(), self.process.commit
        with patch.object(self.store, "get", wraps=self.store.get) as reads:
            with self.assertRaisesRegex(ValueError, "commit is not part of this process"):
                self.process.rollback(foreign.commit)
        reads.assert_not_called()
        self.assertEqual(self.backend.snapshot(), original)
        self.assertEqual(self.process.commit, head)

    def test_nonfinite_or_missing_sentinels_fail_closed(self):
        self.episode()
        for scores in ({}, {"general": float("nan")}):
            with self.assertRaises(ValueError):
                self.process.learn("e1", lambda b: scores)
            self.assertEqual(self.backend.value, 0)

    def test_duplicate_observe_idempotent_conflicting_content_rejected(self):
        experience = self.episode()
        self.process.observe(experience)
        with self.assertRaises(Conflict):
            self.process.observe(replace(experience, target="different"))

    def test_unknown_parent_or_wrong_process_rejected(self):
        experience = self.episode()
        with self.assertRaises(ValueError):
            self.process.observe(replace(experience, process_id="mp-other"))
        with self.assertRaises(ValueError):
            self.process.observe(replace(experience, episode_id="e2", parent_commit="b" * 64))

    def test_failed_unverified_and_uncertain_are_archive_only(self):
        for index, kwargs in enumerate(({"passed": False}, {"passed": None},
                                        {"evidence": ""}, {"target": None}, {"reward": .1})):
            episode = self.episode(str(index), **kwargs)
            result = self.process.learn(episode.episode_id, lambda b: self.fail("must not evaluate"))
            self.assertEqual(result["reason"], "archive_only")
        self.assertEqual(self.backend.value, 0)

    def test_candidate_activity_is_transient_and_hibernate_is_durable(self):
        self.episode()
        states = []
        self.process.learn("e1", lambda b: states.append(self.process.status) or {"general": 1.})
        self.assertEqual(states, ["LEARNING", "LEARNING"])
        self.assertEqual(self.process.status, "RUNNING")
        self.process.hibernate()
        self.assertEqual(self.process.status, "HIBERNATED")
        self.assertEqual(self.store.process("mp-test")["status"], "HIBERNATED")

    def test_already_learned_is_not_reapplied(self):
        self.episode()
        self.process.learn("e1", lambda b: {"general": 1.})
        self.assertEqual(self.process.learn("e1", None)["reason"], "already_learned")

    def test_fork_isolated_heads_and_rollback(self):
        old = self.process.commit
        fork = self.process.fork("mp-child")
        child = ModelProcess.resume(self.store, fork, ToyBackend())
        self.episode()
        self.process.learn("e1", lambda b: {"general": 1.})
        self.assertEqual(child.infer("task"), 0)
        self.process.rollback(old)
        self.assertEqual(self.backend.value, 0)

    def test_consolidation_is_transactional_and_has_replay_provenance(self):
        self.episode()
        result = self.process.consolidate(lambda b: {"general": 1.}, steps=4)
        self.assertTrue(result["accepted"])
        manifest = self.store.commit(self.process.commit)
        self.assertEqual(manifest["metadata"]["replay_ids"], ["e1"])
        self.assertEqual(manifest["state"]["consolidations"], 1)

    def test_session_fencing_and_resume(self):
        stale = self.process
        current = ModelProcess.resume(self.store, "mp-test", ToyBackend())
        with self.assertRaises(Conflict):
            stale.infer("task")
        self.assertEqual(current.infer("task"), 0)

    def test_concurrent_publication_rejects_and_restores_candidate(self):
        self.episode()
        original = self.backend.snapshot()
        def evaluate(backend):
            if backend.value:
                self.store.move("mp-test", self.process.ref, self.process.commit)
            return {"general": 1.}
        with self.assertRaises(Conflict):
            self.process.learn("e1", evaluate)
        self.assertEqual(self.backend.snapshot(), original)
        self.assertEqual(self.process.state["accepted_updates"], 0)

    def test_corrupt_object_and_path_traversal_fail(self):
        digest = self.store.put(b"known bytes")
        with self.assertRaises(ValueError):
            self.store.get("../../etc/passwd")
        (self.store.objects / digest).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.store.get(digest)

    def test_base_mismatch_refused_and_terminated_not_resumable(self):
        wrong = ToyBackend()
        wrong.base_ref = replace(BASE, sha256="b" * 64)
        with self.assertRaises(ValueError):
            ModelProcess.resume(self.store, "mp-test", wrong)
        self.process.terminate()
        with self.assertRaises(Conflict):
            ModelProcess.resume(self.store, "mp-test", ToyBackend())

    def test_verifier_success_failure_timeout_and_no_shell(self):
        good = run_verifier([sys.executable, "-c", "assert 2 + 2 == 4"], self.temp.name)
        bad = run_verifier([sys.executable, "-c", "raise SystemExit(1)"], self.temp.name)
        timeout = run_verifier([sys.executable, "-c", "import time; time.sleep(2)"],
                               self.temp.name, timeout=.02)
        self.assertTrue(good.passed)
        self.assertFalse(bad.passed)
        self.assertTrue(json.loads(timeout.evidence)["timed_out"])

    def test_invalid_reward_and_validation(self):
        with self.assertRaises(ValueError):
            self.episode(reward=float("nan"))
        with self.assertRaises(ValueError):
            Validation({"a": 1.}, {"b": 1.})


if __name__ == "__main__":
    unittest.main()
