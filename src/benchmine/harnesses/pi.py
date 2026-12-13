"""Pi 1.10.0 RPC adapter."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from benchmine.client import CompletionResult, strip_thinking_tags
from benchmine.harnesses import Identity, MODEL_ID, NATIVE_ENV, PROBE_TIMEOUT
from benchmine.harnesses.process import CancelSignal, HarnessError, Process, start_process
from benchmine.scoring import NO_OUTPUT, SAMPLE_LIMIT
from benchmine.session_import.redaction import redact_text

_ISOLATION = (
    "--no-tools", "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates",
    "--no-themes", "--no-context-files", "--no-approve", "--no-session", "--offline",
)
_SYSTEM = "Answer the user's question directly."
THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")


def _event(process: Process) -> dict[str, Any]:
    event = process.event()
    if str(event.get("type", "")).startswith(("tool_execution", "extension_", "compaction_")):
        raise HarnessError("harness-isolation-violation")
    update = event.get("assistantMessageEvent")
    if isinstance(update, dict) and str(update.get("type", "")).startswith("toolcall_"):
        raise HarnessError("harness-isolation-violation")
    return event


def _request(process: Process, command: str) -> dict[str, Any]:
    process.send({"id": command, "type": command})
    while True:
        event = _event(process)
        if event.get("type") == "response" and event.get("id") == command:
            data = event.get("data")
            if event.get("success") is not True or not isinstance(data, dict):
                raise HarnessError("harness-pi-rpc-rejected")
            return data


def _identity(process: Process, version: str) -> Identity:
    state = _request(process, "get_state")
    if state.get("sessionFile") is not None or state.get("messageCount") != 0:
        raise HarnessError("harness-not-a-fresh-ephemeral-session")
    model = state.get("model")
    if not isinstance(model, dict):
        raise HarnessError("harness-pi-no-model-or-auth")
    provider = model.get("provider")
    model_id = model.get("id")
    thinking = state.get("thinkingLevel")
    if not all(isinstance(value, str) and MODEL_ID.fullmatch(value) for value in (provider, model_id)):
        raise HarnessError("harness-invalid-model-metadata")
    if model.get("api") == "pi-virtual" or thinking not in THINKING_LEVELS:
        raise HarnessError("harness-unresolved-model-or-thinking")
    return Identity("pi", version, f"{provider}/{model_id}", thinking)


def _final_message(event: dict[str, Any], identity: Identity, started: float) -> CompletionResult:
    messages = event.get("messages")
    if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
        raise HarnessError("harness-invalid-answer")
    answers = [message for message in messages if message.get("role") == "assistant"]
    if len(answers) != 1:
        raise HarnessError("harness-unexpected-turn-count")
    answer = answers[0]
    if answer.get("stopReason") == "length":
        raise HarnessError("harness-answer-truncated", kind=SAMPLE_LIMIT)
    if answer.get("stopReason") != "stop":
        raise HarnessError("harness-pi-request-failed")
    if f"{answer.get('provider')}/{answer.get('model')}" != identity.model_id:
        raise HarnessError("harness-model-changed")
    blocks = answer.get("content")
    if not isinstance(blocks, list) or not all(isinstance(block, dict) for block in blocks):
        raise HarnessError("harness-invalid-answer")
    if any(block.get("type") not in ("text", "thinking") for block in blocks):
        raise HarnessError("harness-non-text-answer-block")
    text_blocks = [block.get("text") for block in blocks if block.get("type") == "text"]
    if not all(isinstance(text, str) for text in text_blocks):
        raise HarnessError("harness-invalid-answer")
    content, _ = strip_thinking_tags("".join(text_blocks))
    # Unbalanced reasoning markers make it impossible to identify the final answer.
    if "<think" in content.lower() or "</think" in content.lower():
        raise HarnessError("harness-ambiguous-answer")
    if not content:
        raise HarnessError("harness-empty-answer", kind=NO_OUTPUT)
    _, redactions = redact_text(content)
    if any(kind not in {"email", "path", "hex"} for kind in redactions.counts):
        raise HarnessError("harness-sensitive-output")
    usage = answer.get("usage")
    usage = usage if isinstance(usage, dict) else {}

    def tokens(field: str) -> int:
        value = usage.get(field)
        return value if type(value) is int and value >= 0 else 0

    return CompletionResult(
        content, "", time.monotonic() - started,
        tokens("input") + tokens("cacheRead") + tokens("cacheWrite"), tokens("output"),
    )


@dataclass(frozen=True)
class Pi:
    executable: str
    version: str

    @staticmethod
    def supports_help(text: str) -> bool:
        return all(flag in text for flag in (*_ISOLATION, "--mode", "rpc", "--model", "--thinking",
                                             "--system-prompt", "--append-system-prompt"))

    def _command(self, system: str, model: str = "", thinking: str = "") -> list[str]:
        # Pi treats a system-prompt argument as a filename when it exists.
        # Prefix the suite instructions so they cannot name an existing file.
        system = f"{_SYSTEM}\n\n{system}" if system else _SYSTEM
        if "\0" in system or len(system.encode()) > 32000:
            raise HarnessError("harness-system-prompt-too-large-or-invalid")
        command = [self.executable, *_ISOLATION, "--system-prompt", system, "--append-system-prompt", " ",
                   "--mode", "rpc"]
        if model:
            command.extend(("--model", model))
        if thinking:
            command.extend(("--thinking", thinking))
        return command

    def models(self) -> list[str]:
        with start_process(self._command(""), timeout=PROBE_TIMEOUT, native_env=NATIVE_ENV["pi"]) as process:
            data = _request(process, "get_available_models")
            process.finish()
        models = data.get("models")
        if not isinstance(models, list):
            raise HarnessError("harness-invalid-model-catalog")
        names = []
        for model in models:
            if not isinstance(model, dict) or model.get("api") == "pi-virtual":
                continue
            provider, model_id = model.get("provider"), model.get("id")
            if all(isinstance(value, str) and MODEL_ID.fullmatch(value) for value in (provider, model_id)):
                names.append(f"{provider}/{model_id}")
        return sorted(set(names))

    def resolve(self, model: str, thinking: str) -> Identity:
        if thinking and thinking not in THINKING_LEVELS:
            raise HarnessError("harness-unsupported-thinking-level")
        with start_process(self._command("", model, thinking), timeout=PROBE_TIMEOUT, native_env=NATIVE_ENV["pi"]) as process:
            identity = _identity(process, self.version)
            process.finish()
        if model and model not in (identity.model_id, identity.model_id.split("/", 1)[1]):
            raise HarnessError("harness-pi-model-must-match-exactly")
        # The local Qwen Think benchmark uses xhigh. Pi reports the clamped level.
        model_name = identity.model_id.lower()
        if "qwen" in model_name and "think" in model_name and identity.thinking != "xhigh":
            if thinking == "xhigh":
                raise HarnessError("harness-qwen-xhigh-unavailable")
            return self.resolve(model, "xhigh")
        return identity

    def complete(
        self, identity: Identity, prompt: str, system: str, *,
        timeout: float, cancel: CancelSignal | None = None,
    ) -> CompletionResult:
        started = time.monotonic()
        argv = self._command(system, identity.model_id, identity.thinking)
        with start_process(argv, timeout=timeout, cancel=cancel, native_env=NATIVE_ENV["pi"]) as process:
            if _identity(process, self.version) != identity:
                raise HarnessError("harness-model-or-thinking-changed")
            process.send({"id": "question", "type": "prompt", "message": prompt})
            acknowledged = False
            result = None
            while True:
                event = _event(process)
                match event.get("type"):
                    case "response" if event.get("id") == "question":
                        if event.get("success") is not True or event.get("data") != {"disposition": "started"}:
                            raise HarnessError("harness-pi-no-usable-auth-or-prompt-rejected")
                        acknowledged = True
                    case "agent_end":
                        if result is not None or event.get("willRetry"):
                            raise HarnessError("harness-unexpected-retry")
                        result = _final_message(event, identity, started)
                    case "agent_settled":
                        if not acknowledged or result is None or event.get("aborted") is not False:
                            raise HarnessError("harness-incomplete-answer")
                        process.finish()
                        return result
