"""OpenClaw 的本地 JSONL 会话适配器。

本机路径（见调研报告 1.8）：
    $OPENCLAW_STATE_DIR/agents/<agentId>/sessions/<uuid>.jsonl
默认状态目录是 `~/.openclaw`；`OPENCLAW_PROFILE` 会切成 `~/.openclaw-<profile>`，
`OPENCLAW_HOME` 可以改 home 基线。这里一律尊重环境变量，不硬编码 `~`。
`.checkpoint.*.jsonl` 和 `.trajectory.jsonl` 是旁路 trace，跳过。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator

from benchmine.session_import.base import (
    AdapterContext,
    BaseAdapter,
    _first_events,
    has_keys,
    path_within_root,
    sorted_candidates,
    text_from_content,
)
from benchmine.session_import.types import Detection


class OpenClawAdapter(BaseAdapter):
    """只读 OpenClaw 普通会话；不读 trajectory/checkpoint 的附带文件。"""

    source = "openclaw"
    display_name = "OpenClaw"
    adapter_version = 1
    supported_versions = ("2", "3")

    def scan_roots(self, ctx: AdapterContext) -> tuple[Path, ...]:
        """按 STATE_DIR > PROFILE > HOME 的优先级找 agents 目录。"""
        configured = ctx.env.get("OPENCLAW_STATE_DIR") or ""
        if configured:
            base = Path(configured).expanduser()
        else:
            home_base = Path(ctx.env.get("OPENCLAW_HOME") or ctx.home).expanduser()
            profile = ctx.env.get("OPENCLAW_PROFILE") or ""
            base = home_base / (f".openclaw-{profile}" if profile else ".openclaw")
        return (base / "agents",)

    def candidate_files(self, root: Path) -> Iterator[Path]:
        """只枚举 agents/*/sessions/*.jsonl。"""
        if not root.is_dir():
            return
        candidates: list[Path] = []
        for path in root.glob("*/sessions/*.jsonl"):
            if ".checkpoint." in path.name or ".trajectory" in path.name:
                continue
            if not path_within_root(path, root):
                continue
            candidates.append(path)
        yield from sorted_candidates(candidates)

    def detect(self, path: Path) -> Detection:
        """路径像普通会话，且文件头有 type/id 就算 match。"""
        if path.suffix != ".jsonl" or "sessions" not in path.parts:
            return "no"
        if ".checkpoint." in path.name or ".trajectory" in path.name:
            return "no"
        try:
            events = _first_events(path, count=6)
        except Exception:
            return "maybe"
        known = {"session", "message", "model_change", "thinking_level_change", "custom"}
        if any(has_keys(event, "type", "id") and event.get("type") in known for event in events):
            return "match"
        return "no"

    def session_id(self, event: dict[str, Any], path: Path) -> str:
        """和 pi 一样，只有 header 的 id 才是会话 ID。"""
        if event.get("type") != "session":
            return ""
        value = event.get("id")
        return value if isinstance(value, str) else ""

    def role(self, event: dict[str, Any]) -> str:
        if event.get("type") != "message":
            return ""
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        role = message.get("role")
        return role if role in {"user", "assistant"} else ""

    def timestamp(self, event: dict[str, Any]) -> str:
        value = event.get("timestamp")
        if isinstance(value, str):
            return value
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        value = message.get("timestamp")
        return value if isinstance(value, str) else ""

    def version(self, event: dict[str, Any]) -> str:
        value = event.get("version")
        if isinstance(value, (str, int)):
            return str(value)
        return ""

    def cwd(self, event: dict[str, Any]) -> str:
        value = event.get("cwd")
        return value if isinstance(value, str) else ""

    def text(self, event: dict[str, Any]) -> str:
        return text_from_content(event, ("message",))

    def turn_id(self, event: dict[str, Any], index: int) -> str:
        value = event.get("id")
        return value if isinstance(value, str) else ""


def default_context() -> AdapterContext:
    """给独立使用适配器的脚本一个方便的环境构造。"""
    return AdapterContext(env=dict(os.environ), home=Path.home())
