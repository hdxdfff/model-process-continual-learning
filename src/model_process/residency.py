"""Share one isolated backend slot among durable processes using a local store."""

from threading import RLock

from .runtime import ModelProcess
from .store import Conflict


class ResidentSlot:
    """Admit at most one running backend among controllers using this store.

    The injected launch function returns a closeable isolated backend. The
    exclusive lease is scoped to the local store and lasts until context exit.
    """

    def __init__(self, store, launch):
        self.store = store
        self.launch = launch
        self._lease = None
        self._lock = RLock()
        self.current = None

    def __enter__(self):
        from fcntl import LOCK_EX, LOCK_NB, flock

        with self._lock:
            if self._lease is not None:
                raise Conflict("the resident slot is already open")
            lease = (self.store.root / "resident-slot.lock").open("a+b")
            try:
                flock(lease, LOCK_EX | LOCK_NB)
            except BlockingIOError as error:
                lease.close()
                raise Conflict("the store already has a resident controller") from error
            except BaseException:
                lease.close()
                raise
            self._lease = lease
            return self

    def activate(self, process_id, *, goals=None):
        """Park the previous process, then create or restore this process."""
        with self._lock:
            if self._lease is None:
                raise Conflict("open the resident slot before activation")
            if (self.current is not None and self.current.process_id == process_id
                    and self.current.ref["status"] == "RUNNING"):
                return self.current
            try:
                recorded = self.store.process(process_id)
            except KeyError:
                recorded = None
            if recorded is not None and recorded["status"] == "ARCHIVED":
                raise Conflict("an archived process cannot occupy the slot")
            self.park()
            backend = self.launch(process_id)
            try:
                active = (
                    ModelProcess.spawn(self.store, backend, process_id, goals)
                    if recorded is None else ModelProcess.resume(self.store, process_id, backend)
                )
            except BaseException:
                backend.close()
                raise
            self.current = active
            return active

    def park(self):
        """Persist the active model and release its worker before another launch."""
        with self._lock:
            if self.current is None:
                return
            process = self.current
            try:
                with process.lock:
                    if process.ref["status"] == "RUNNING":
                        process.hibernate()
            finally:
                process.backend.close()
                self.current = None

    def close(self):
        """Release the lease after worker cleanup, retaining it if cleanup fails."""
        with self._lock:
            try:
                self.park()
            finally:
                if self.current is None and self._lease is not None:
                    self._lease.close()
                    self._lease = None

    def __exit__(self, *_):
        self.close()
