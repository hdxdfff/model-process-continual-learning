"""Regress per-store admission, stale sessions, and failure cleanup for one slot."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from model_process import BaseRef, Conflict, ProcessStore
from model_process.residency import ResidentSlot


class LocalBackend:
    base_ref = BaseRef("fixture", "v1", "0" * 64)

    def __init__(self, live, tag):
        if live:
            raise AssertionError("a second backend started before releasing the first")
        self.live = live
        self.tag = tag
        live.add(tag)
        self.fails = False
        self.close_fails = False
        self.value = b"initial"

    def snapshot(self):
        if self.fails:
            raise RuntimeError("fixture endpoint failed")
        return {"value": self.value}

    def restore(self, state):
        self.value = state["value"]

    def infer(self, prompt):
        return self.value

    def unload(self):
        pass

    def close(self):
        if self.close_fails:
            raise RuntimeError("reap could not be confirmed")
        self.live.discard(self.tag)


@unittest.skipUnless(sys.platform.startswith("linux"), "resident slot uses Linux lock semantics")
class SlotTests(unittest.TestCase):
    def setUp(self):
        self.root = TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.store = ProcessStore(Path(self.root.name))
        self.live = set()
        self.launch = lambda tag: LocalBackend(self.live, tag)

    def test_switch_and_external_lease_are_exclusive(self):
        with ResidentSlot(self.store, self.launch) as slot:
            start = slot.activate("one")
            start.backend.value = b"learned"
            self.assertIs(slot.activate("one"), start)
            with self.assertRaises(Conflict):
                with ResidentSlot(self.store, self.launch):
                    pass
            other = slot.activate("two")
            self.assertEqual(other.infer("x"), b"initial")
            self.assertEqual(self.live, {"two"})
            with self.assertRaises(Conflict):
                start.infer("stale")
            self.assertEqual(slot.activate("one").infer("x"), b"learned")
        self.assertFalse(self.live)
        self.assertEqual(self.store.process("one")["status"], "HIBERNATED")
        with ResidentSlot(self.store, self.launch) as second:
            self.assertEqual(second.activate("one").infer("x"), b"learned")

    def test_failed_checkpoint_releases_worker_and_restores_prior_head(self):
        with ResidentSlot(self.store, self.launch) as slot:
            start = slot.activate("one")
            committed = start.commit
            start.backend.value = b"unpublished"
            start.backend.fails = True
            with self.assertRaisesRegex(RuntimeError, "endpoint failed"):
                slot.park()
            self.assertFalse(self.live)
            self.assertIsNone(slot.current)
            self.assertEqual(self.store.process("one")["head"], committed)
            resumed = slot.activate("one")
            self.assertEqual(resumed.infer("x"), b"initial")
            with self.assertRaises(Conflict):
                start.infer("stale")

    def test_can_wake_a_process_parked_through_its_public_runtime(self):
        with ResidentSlot(self.store, self.launch) as slot:
            old = slot.activate("one")
            old.hibernate()
            resumed = slot.activate("one")
            self.assertIsNot(resumed, old)
            resumed.terminate()
            with self.assertRaises(Conflict):
                slot.activate("one")
            self.assertEqual(slot.activate("two").infer("x"), b"initial")
        self.assertFalse(self.live)

    def test_cleanup_failure_retains_exclusive_lease(self):
        slot = ResidentSlot(self.store, self.launch)
        with self.assertRaisesRegex(RuntimeError, "reap could not be confirmed"):
            with slot:
                active = slot.activate("one")
                active.backend.close_fails = True
        try:
            with self.assertRaises(Conflict):
                with ResidentSlot(self.store, self.launch):
                    pass
        finally:
            active.backend.close_fails = False
            slot.close()
        self.assertFalse(self.live)
        with ResidentSlot(self.store, self.launch):
            pass
