from __future__ import annotations

import copy
import json
import threading
import uuid
from typing import Protocol

from .records import BaseRef, Experience, Validation
from .store import Conflict, ProcessStore


class Backend(Protocol):
    base_ref: BaseRef

    def snapshot(self) -> dict[str, bytes]: ...
    def restore(self, snapshot: dict[str, bytes]) -> None: ...
    def infer(self, observation: str): ...
    def update_fast(self, examples, steps: int): ...
    def consolidate(self, examples, steps: int): ...
    def unload(self) -> None: ...


class ModelProcess:
    """Single-session runtime; separate sessions are fenced by store generations.

    Evaluation callbacks return nonempty, higher-is-better sentinel scores.
    They must not train or access the experience archive during inference.
    """

    def __init__(self, store, process_id, backend, ref, state):
        self.store, self.process_id, self.backend = store, process_id, backend
        self.ref, self.state = ref, state
        self.lock = threading.RLock()
        self.activity = ref["status"]

    @classmethod
    def spawn(cls, store: ProcessStore, backend: Backend, process_id=None, goals=None):
        process_id = process_id or "mp-" + uuid.uuid4().hex[:16]
        state = {"goals": goals or {}, "accepted_updates": 0, "consolidations": 0}
        ref = store.spawn(process_id, backend.base_ref.to_dict(), backend.snapshot(), state)
        return cls(store, process_id, backend, ref, state)

    @classmethod
    def resume(cls, store, process_id, backend):
        ref = store.process(process_id)
        if ref["status"] == "ARCHIVED":
            raise Conflict("terminated processes cannot resume")
        if json.loads(ref["base"]) != backend.base_ref.to_dict():
            raise ValueError("base model/revision/hash/schema mismatch; migration required")
        if not ref["head"]:
            raise Conflict("spawn was incomplete")
        backend.restore(store.snapshot(ref["head"]))
        store.move(process_id, ref, ref["head"], "RUNNING")
        ref = {**ref, "status": "RUNNING", "generation": ref["generation"] + 1}
        return cls(store, process_id, backend, ref,
                   store.commit(ref["head"])["state"])

    @property
    def commit(self):
        return self.ref["head"]

    @property
    def status(self):
        return self.activity

    def _ready(self):
        current = self.store.process(self.process_id)
        if current != self.ref or self.ref["status"] != "RUNNING":
            raise Conflict("session stale or not running; resume required")

    def _advanced(self, digest, status="RUNNING"):
        # Never adopt a later worker's head after our own successful publication.
        self.ref = {**self.ref, "head": digest, "status": status,
                    "generation": self.ref["generation"] + 1}

    def infer(self, observation):
        with self.lock:
            self._ready()
            # No archive is passed to the backend: closed-brain by construction.
            return self.backend.infer(observation)

    def observe(self, experience: Experience):
        if experience.process_id != self.process_id:
            raise ValueError("experience belongs to another process")
        self.store.observe(experience)

    def _update(self, kind, examples, evaluate, steps, max_drop, episode_id=None, replay_ids=None):
        self._ready()
        if type(steps) is not int or not 1 <= steps <= 256:
            raise ValueError("steps must be an integer in [1, 256]")
        original = self.backend.snapshot()
        old_state = copy.deepcopy(self.state)
        self.activity = "LEARNING" if kind == "learn" else "CONSOLIDATING"
        try:
            before = dict(evaluate(self.backend))
            if kind == "learn":
                metrics = self.backend.update_fast(examples, steps)
            else:
                metrics = self.backend.consolidate(examples, steps)
            after = evaluate(self.backend)
            validation = Validation(before, after, max_drop)
            if not validation.accept:
                self.backend.restore(original)
                return {"accepted": False, "commit": self.commit,
                        "validation": validation.to_dict(), "metrics": metrics}
            key = "accepted_updates" if kind == "learn" else "consolidations"
            self.state[key] += 1
            metadata = {"kind": kind, "episode_id": episode_id, "replay_ids": replay_ids,
                        "steps": steps, "validation": validation.to_dict(), "metrics": metrics}
            digest = self.store.publish(self.process_id, self.ref, self.backend.snapshot(),
                                        metadata, self.state, episode_id=episode_id)
            self._advanced(digest)
            return {"accepted": True, "commit": self.commit,
                    "validation": validation.to_dict(), "metrics": metrics}
        except BaseException:
            self.state = old_state
            self.backend.restore(original)
            raise
        finally:
            self.activity = self.ref["status"]

    def learn(self, episode_id, evaluate, *, steps=1, max_drop=.02):
        with self.lock:
            self._ready()
            experience, learned = self.store.experience(self.process_id, episode_id)
            if learned or not experience.eligible:
                return {"accepted": False, "reason": "already_learned" if learned else "archive_only"}
            return self._update("learn", [experience.example()], evaluate, steps, max_drop,
                                episode_id=episode_id)

    def consolidate(self, evaluate, *, steps=4, max_drop=.02, replay_limit=128, seed=0):
        with self.lock:
            self._ready()
            episodes = self.store.replay(self.process_id, replay_limit, seed)
            if not episodes:
                return {"accepted": False, "reason": "empty_replay"}
            return self._update("consolidate", [e.example() for e in episodes], evaluate,
                                steps, max_drop, replay_ids=[e.episode_id for e in episodes])

    def checkpoint(self):
        with self.lock:
            self._ready()
            digest = self.store.publish(self.process_id, self.ref, self.backend.snapshot(),
                                        {"kind": "checkpoint"}, self.state)
            self._advanced(digest)
            return self.commit

    def rollback(self, commit):
        with self.lock:
            self._ready()
            target = self.store.snapshot_for(self.process_id, commit)
            original = self.backend.snapshot()
            try:
                self.backend.restore(target)
                self.store.move(self.process_id, self.ref, commit)
            except BaseException:
                self.backend.restore(original)
                raise
            self.state = self.store.commit(commit)["state"]
            self._advanced(commit)

    def fork(self, new_id=None):
        with self.lock:
            self._ready()
            new_id = new_id or "mp-" + uuid.uuid4().hex[:16]
            self.store.fork(self.process_id, new_id, self.ref)
            return new_id

    def _stop(self, status):
        with self.lock:
            self._ready()
            digest = self.store.publish(self.process_id, self.ref, self.backend.snapshot(),
                                        {"kind": status.lower()}, self.state, status=status)
            self._advanced(digest, status)
            self.activity = status
            self.backend.unload()

    def hibernate(self):
        self._stop("HIBERNATED")

    def terminate(self):
        self._stop("ARCHIVED")

    def migrate(self, *_args, **_kwargs):
        raise NotImplementedError("v0 refuses direct delta reuse across base models; replay migration required")
