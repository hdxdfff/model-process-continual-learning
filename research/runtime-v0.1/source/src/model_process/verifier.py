"""Opt-in local verifier for trusted repositories, not a sandbox."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VerifierResult:
    passed: bool
    evidence: str


def run_verifier(command: list[str], cwd, *, timeout=60):
    """Run an explicitly selected verifier; never execute commands from LLM text.

    Untrusted repositories must be isolated by the caller (e.g. Docker). This
    helper does not grant process goals or permissions to an OS subprocess.
    """
    if not command or not all(isinstance(arg, str) and arg for arg in command):
        raise ValueError("an explicit argv is required")
    path = Path(cwd).resolve(strict=True)
    if not path.is_dir() or not 0 < timeout <= 300:
        raise ValueError("invalid verifier directory or timeout")
    start = time.monotonic()
    with tempfile.TemporaryFile() as output:
        child = subprocess.Popen(command, cwd=path, stdout=output, stderr=output,
                                 shell=False, start_new_session=True)
        timed_out = False
        def kill_group():
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out, code = True, None
            kill_group()
        except BaseException:
            kill_group()
            raise
        output.seek(0)
        digest = hashlib.sha256()
        tail = b""
        for chunk in iter(lambda: output.read(1024 * 1024), b""):
            digest.update(chunk)
            tail = (tail + chunk)[-8192:]
        passed = code == 0
    evidence = json.dumps({"argv": command, "cwd": str(path), "returncode": code,
                           "timed_out": timed_out, "duration": time.monotonic() - start,
                           "output_sha256": digest.hexdigest(),
                           "output_tail": tail.decode("utf-8", errors="replace")},
                          sort_keys=True)
    return VerifierResult(passed, evidence)
