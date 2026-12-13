"""Text generation via the user's own authenticated CLI."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Protocol

from benchmine.client import CompletionResult
from benchmine.harnesses.process import CancelSignal, HarnessError, ProcessScope

# The first release admits only public suites with local text-only scorers.
TEXT_SUITES = frozenset({"gpqa_diamond", "ifbench", "ceval_hard"})
MODE = "text-no-tools"
PROBE_TIMEOUT = 20
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+@-]{0,179}\Z")
SMOKE_PROMPT = "Return exactly the word LANTERN in capitals."
SMOKE_ANSWER = "LANTERN"


@dataclass(frozen=True)
class Identity:
    harness: str
    harness_version: str
    model_id: str
    thinking: str
    harness_mode: str = MODE


class Adapter(Protocol):
    def models(self) -> list[str]: ...

    def resolve(self, model: str, thinking: str) -> Identity: ...

    def complete(
        self, identity: Identity, prompt: str, system: str, *,
        timeout: float, cancel: CancelSignal | None = None,
    ) -> CompletionResult: ...


@dataclass(frozen=True)
class Target:
    adapter: Adapter
    identity: Identity

    @property
    def label(self) -> str:
        identity = self.identity
        return f"{identity.harness}@{identity.harness_version}:{identity.model_id}:{identity.thinking}"

    # Output paths and logs use one component even when the CLI model has slashes.
    @property
    def alias(self) -> str:
        identity = self.identity
        key = json.dumps([identity.harness, identity.harness_version, identity.model_id,
                          identity.thinking, identity.harness_mode])
        digest = hashlib.sha256(key.encode()).hexdigest()[:20]
        return f"harness-{self.identity.harness}-{digest}"


@dataclass(frozen=True)
class Install:
    name: str
    executable: str
    version: str
    unavailable: str = ""
    factory: Callable[[], Adapter] | None = None

    def adapter(self) -> Adapter:
        if self.factory is None:
            raise HarnessError(f"{self.name} {self.version or '-'} {self.unavailable or 'harness-unsupported-version'}")
        return self.factory()


NAMES = ("pi", "codex", "claude", "qwen", "kimi")
NATIVE_ENV = {
    "pi": ("PI_CODING_AGENT_DIR",),
    "codex": ("CODEX_HOME",),
    "claude": ("CLAUDE_CONFIG_DIR",),
    "qwen": ("QWEN_HOME",),
    "kimi": ("KIMI_CODE_HOME",),
}
_VERSIONS = {
    "pi": r"(\d+\.\d+\.\d+)",
    "codex": r"codex-cli (\d+\.\d+\.\d+)",
    "claude": r"(\d+\.\d+\.\d+) \(Claude Code\)",
    "qwen": r"(\d+\.\d+\.\d+)",
    "kimi": r"(\d+\.\d+\.\d+)",
}
_UNAVAILABLE_VERSIONS = {
    ("codex", "0.177.3"): "harness-no-supported-tool-free-mode",
    ("claude", "2.1.346"): "harness-oauth-mode-can-run-managed-hooks",
    ("qwen", "0.29.10"): "harness-qwen-no-verified-isolated-text-mode",
    ("kimi", "0.29.1"): "harness-kimi-session-persistence-required",
    ("kimi", "2.10.0"): "harness-kimi-session-persistence-required",
}


def capture_scopes(cancel: CancelSignal) -> Mapping[str, ProcessScope]:
    return {name: ProcessScope.capture(NATIVE_ENV[name], cancel=cancel) for name in NAMES}


def inspect_install(name: str, *, scope: ProcessScope | None = None) -> Install:
    scope = scope if scope is not None else ProcessScope.capture(NATIVE_ENV[name])
    executable = scope.which(name)
    if not executable:
        return Install(name, "", "", "harness-not-installed")
    try:
        executable = str(Path(executable).resolve())
        with scope.start([executable, "--version"], timeout=PROBE_TIMEOUT) as process:
            raw_version = process.output().strip()
        version = re.fullmatch(_VERSIONS[name], raw_version)
        if version is None:
            return Install(name, executable, "", "harness-unknown-version")
        version = version[1]
        if (name, version) != ("pi", "1.10.0"):
            reason = _UNAVAILABLE_VERSIONS.get((name, version), "harness-unsupported-version")
            return Install(name, executable, version, reason)
        from benchmine.harnesses.pi import Pi

        with scope.start([executable, "--help"], timeout=PROBE_TIMEOUT) as process:
            help_text = process.output()
        if not Pi.supports_help(help_text):
            return Install(name, executable, version, "harness-missing-isolation-flags")
        return Install(name, executable, version, factory=partial(Pi, executable, version, scope))
    except HarnessError as exc:
        return Install(name, executable, "", str(exc))


def resolve_target(name: str, model: str = "", thinking: str = "", *, scope: ProcessScope | None = None) -> Target:
    if name not in NAMES:
        raise HarnessError("harness-unknown-cli")
    if model and not MODEL_ID.fullmatch(model):
        raise HarnessError("harness-invalid-model-id")
    adapter = inspect_install(name, scope=scope).adapter()
    return Target(adapter, adapter.resolve(model, thinking))
