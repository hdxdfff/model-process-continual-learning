"""Run a model backend across an inherited, bounded local channel on Linux."""

from base64 import b64decode, b64encode
from dataclasses import asdict
from json import dumps, loads
from socket import socketpair
from struct import Struct
from subprocess import DEVNULL, Popen, TimeoutExpired
from threading import RLock

from .records import BaseRef, TrainingExample


_HEADER = Struct(">I")
_MAX_PAYLOAD = 16 * 1024 * 1024


class BackendUnavailable(RuntimeError):
    """The model worker channel failed and must be recreated from committed state."""


def _read_exact(channel, size):
    data = bytearray(size)
    pending = memoryview(data)
    while pending:
        received = channel.recv_into(pending)
        if received == 0:
            raise EOFError("model worker closed its channel")
        pending = pending[received:]
    return data


def _receive(channel):
    size, = _HEADER.unpack(_read_exact(channel, _HEADER.size))
    if not 0 < size <= _MAX_PAYLOAD:
        raise ValueError("bad model worker frame size")
    value = loads(_read_exact(channel, size))
    if not isinstance(value, dict):
        raise ValueError("model worker frames must be JSON objects")
    return value


def _send(channel, value):
    payload = dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if not 0 < len(payload) <= _MAX_PAYLOAD:
        raise ValueError("model worker frame exceeds the size limit")
    channel.sendall(_HEADER.pack(len(payload)) + payload)


def _encode_snapshot(snapshot):
    return {name: b64encode(value).decode("ascii") for name, value in snapshot.items()}


def _decode_snapshot(snapshot):
    return {name: b64decode(value, validate=True) for name, value in snapshot.items()}


class IsolatedBackend:
    """A ModelProcess backend whose worker receives data over one socket.

    The caller supplies the operating-system launch policy. Paths and the durable
    process store stay with the controller.
    """

    def __init__(self, command, *, cwd, env, stderr, timeout=30):
        if timeout <= 0:
            raise ValueError("model worker timeout must be positive")
        self._lock = RLock()
        self._channel, peer = socketpair()
        self._channel.settimeout(timeout)
        self._process = None
        try:
            # The sandbox deliberately closes descriptors above stderr.
            self._process = Popen(command, cwd=cwd, env=env, stdin=peer,
                                  stdout=DEVNULL, stderr=stderr)
            peer.close()
            hello = _receive(self._channel)
            self.base_ref = BaseRef(**hello["base_ref"])
            self.worker_pid = hello["pid"]
        except BaseException:
            peer.close()
            self.close()
            raise

    def _call(self, method, **values):
        with self._lock:
            if self._channel is None:
                raise BackendUnavailable("model worker is closed")
            try:
                _send(self._channel, {"method": method, "data": values})
                response = _receive(self._channel)
            except (OSError, EOFError, ValueError) as error:
                self.close()
                raise BackendUnavailable("model worker channel failed") from error
            if "error" in response:
                raise RuntimeError(response["error"])
            if set(response) != {"result"}:
                self.close()
                raise BackendUnavailable("invalid model worker response")
            return response["result"]

    @property
    def pid(self):
        return self._process.pid

    def snapshot(self):
        return _decode_snapshot(self._call("snapshot"))

    def restore(self, snapshot):
        self._call("restore", snapshot=_encode_snapshot(snapshot))

    def infer(self, observation):
        return self._call("infer", observation=observation)

    def update_fast(self, examples, steps):
        return self._call("update_fast", examples=[asdict(row) for row in examples], steps=steps)

    def consolidate(self, examples, steps):
        return self._call("consolidate", examples=[asdict(row) for row in examples], steps=steps)

    def unload(self):
        try:
            self._call("unload")
        finally:
            self.close()

    def close(self):
        with self._lock:
            if self._channel is not None:
                self._channel.close()
                self._channel = None
            child = self._process
            if child is None:
                return
            try:
                child.wait(timeout=3)
            except TimeoutExpired:
                child.kill()
                child.wait(timeout=3)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def serve_backend(backend):
    """Serve only the backend contract on the descriptor provided by the controller."""
    from os import getpid
    from socket import socket

    def train(operation, data):
        return operation([TrainingExample(**example) for example in data["examples"]], data["steps"])

    operations = {
        "infer": lambda data: backend.infer(data["observation"]),
        "snapshot": lambda _: _encode_snapshot(backend.snapshot()),
        "restore": lambda data: backend.restore(_decode_snapshot(data["snapshot"])),
        "update_fast": lambda data: train(backend.update_fast, data),
        "consolidate": lambda data: train(backend.consolidate, data),
        "unload": lambda _: backend.unload(),
    }
    with socket(fileno=0) as channel:
        _send(channel, {"base_ref": backend.base_ref.to_dict(), "pid": getpid()})
        while True:
            try:
                request = _receive(channel)
            except EOFError:
                return
            try:
                method = request["method"]
                result = operations[method](request["data"])
                _send(channel, {"result": result})
            except Exception as error:
                _send(channel, {"error": f"{type(error).__name__}: {error}"})
            else:
                if method == "unload":
                    return
