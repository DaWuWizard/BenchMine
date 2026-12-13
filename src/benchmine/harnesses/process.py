"""Bounded stdio for non-interactive Harness subprocesses (POSIX)."""

from __future__ import annotations

import json
import math
import os
import re
import selectors
import signal
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Protocol

from benchmine.scoring import ENV_ERROR_KINDS, TIMEOUT, ToolFailureError

MAX_INPUT = 256 * 1024
MAX_OUTPUT = 16 * 1024 * 1024
_BASE_ENV = {
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME",
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
    "https_proxy", "http_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
}


class HarnessError(ToolFailureError):
    def __init__(self, reason: str, *, kind: str = ToolFailureError.env_error_kind) -> None:
        # Inspect stores the exception message without its env_error_kind attribute.
        super().__init__(f"harness_error [{kind}]: {reason}")
        self.env_error_kind = kind


def harness_error_kind(message: str) -> str | None:
    error = re.search(r"\bharness_error \[([a-z_]+)\]:", message)
    return error[1] if error and error[1] in ENV_ERROR_KINDS else None


class CancelSignal(Protocol):
    def is_set(self) -> bool: ...


class Cancellation:
    def __init__(self, *events: CancelSignal | None) -> None:
        self.events = events

    def is_set(self) -> bool:
        return any(event is not None and event.is_set() for event in self.events)


class Process:
    def __init__(self, child: subprocess.Popen[bytes], timeout: float, cancel: CancelSignal | None) -> None:
        self.child = child
        self.deadline = time.monotonic() + timeout
        self.cancel = cancel
        self.buffer = bytearray()
        self.received = 0

    def check(self) -> float:
        if self.cancel is not None and self.cancel.is_set():
            raise HarnessError("harness-cancelled")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise HarnessError("harness-timeout", kind=TIMEOUT)
        return remaining

    def _ready(self, fd: int, mode: int) -> None:
        with selectors.DefaultSelector() as selector:
            selector.register(fd, mode)
            while not selector.select(min(self.check(), 0.1)):
                pass

    def send(self, payload: dict[str, Any]) -> None:
        data = memoryview((json.dumps(payload, ensure_ascii=False) + "\n").encode())
        if len(data) > MAX_INPUT:
            raise HarnessError("harness-input-too-large")
        assert self.child.stdin is not None
        fd = self.child.stdin.fileno()
        while data:
            self._ready(fd, selectors.EVENT_WRITE)
            try:
                data = data[os.write(fd, data):]
            except BlockingIOError:
                continue
            except OSError:
                raise HarnessError("harness-stdin-failed") from None

    def _read(self) -> bytes:
        assert self.child.stdout is not None
        fd = self.child.stdout.fileno()
        self._ready(fd, selectors.EVENT_READ)
        try:
            data = os.read(fd, 65536)
        except OSError:
            raise HarnessError("harness-stdout-failed") from None
        self.received += len(data)
        if self.received > MAX_OUTPUT:
            raise HarnessError("harness-output-too-large")
        return data

    def event(self) -> dict[str, Any]:
        while (end := self.buffer.find(b"\n")) < 0:
            data = self._read()
            if not data:
                self.finish()
                raise HarnessError("harness-incomplete-output")
            self.buffer.extend(data)
        line = bytes(self.buffer[:end])
        del self.buffer[:end + 1]
        try:
            result = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeError, RecursionError):
            raise HarnessError("harness-invalid-json") from None
        if not isinstance(result, dict):
            raise HarnessError("harness-invalid-json")
        return result

    def output(self) -> str:
        if self.child.stdin is not None:
            self.child.stdin.close()
        while data := self._read():
            self.buffer.extend(data)
        self._wait_for_exit()
        try:
            return self.buffer.decode("utf-8")
        except UnicodeError:
            raise HarnessError("harness-invalid-output") from None

    def finish(self) -> None:
        if self.child.stdin is not None:
            self.child.stdin.close()
        if self.buffer or self._read():
            raise HarnessError("harness-unexpected-trailing-output")
        self._wait_for_exit()

    def _wait_for_exit(self) -> None:
        while self.child.poll() is None:
            time.sleep(min(0.05, self.check()))
        if self.child.returncode != 0:
            raise HarnessError("harness-process-failed")


@contextmanager
def start_process(
    argv: list[str], *, timeout: float, cancel: CancelSignal | None = None,
    native_env: tuple[str, ...] = (),
) -> Iterator[Process]:
    if os.name != "posix":
        raise HarnessError("harness-unsupported-platform")
    if not math.isfinite(timeout) or timeout <= 0:
        raise HarnessError("harness-invalid-timeout")
    if cancel is not None and cancel.is_set():
        raise HarnessError("harness-cancelled")
    # Use a system temp root independent of the caller's cwd and TMPDIR.
    with tempfile.TemporaryDirectory(prefix="benchmine-harness-", dir="/tmp") as temp:
        cwd = Path(temp).resolve()
        # Preserve CLI-native config locations. Unrelated inherited settings can
        # modify startup, override auth, or enable an unreviewed integration.
        env = {name: os.environ[name] for name in _BASE_ENV.union(native_env) if name in os.environ}
        env["TMPDIR"] = str(cwd)
        try:
            child = subprocess.Popen(
                argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, start_new_session=True, bufsize=0,
            )
        except OSError:
            raise HarnessError("harness-start-failed") from None
        try:
            assert child.stdin is not None
            os.set_blocking(child.stdin.fileno(), False)
            yield Process(child, timeout, cancel)
        finally:
            # The CLI and any descendants in its process group share the deadline.
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            if child.stdin is not None:
                child.stdin.close()
            if child.stdout is not None:
                child.stdout.close()
