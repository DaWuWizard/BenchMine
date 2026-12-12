"""Codex CLI 的本地 rollout 适配器（含 .jsonl.zst 解压）。

本机路径（见调研报告 1.2）：
    $CODEX_HOME/sessions/YYYY/MM/DD/rollout-*.jsonl(.zst)
    $CODEX_HOME/archived_sessions/rollout-*.jsonl(.zst)
默认 `$CODEX_HOME` 是 `~/.codex`。归档里的重名会话会在 registry 里去重，
保留活跃 sessions 下的那一份。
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


class CodexAdapter(BaseAdapter):
    """只读 Codex rollout；zstd 解码失败会标 needs-zstd，不会裸跑。"""

    source = "codex"
    display_name = "Codex CLI"
    adapter_version = 1
    supported_versions = ("0",)

    def scan_roots(self, ctx: AdapterContext) -> tuple[Path, ...]:
        """尊重 CODEX_HOME；活跃会话和归档都要扫。"""
        configured = ctx.env.get("CODEX_HOME") or ""
        base = Path(configured).expanduser() if configured else ctx.home / ".codex"
        return base / "sessions", base / "archived_sessions"

    def candidate_files(self, root: Path) -> Iterator[Path]:
        """只认 rollout-*.jsonl 和 rollout-*.jsonl.zst。"""
        if not root.is_dir():
            return
        patterns = ("rollout-*.jsonl", "rollout-*.jsonl.zst")
        paths: list[Path] = []
        for pattern in patterns:
            paths.extend(root.rglob(pattern))
        candidates = [
            path
            for path in set(paths)
            if path_within_root(path, root)
        ]
        yield from sorted_candidates(candidates)

    def detect(self, path: Path) -> Detection:
        """路径像 rollout，且开头事件有 ordinal/payload/type 就算 match。"""
        if not path.name.startswith("rollout-") or not (
            path.name.endswith(".jsonl") or path.name.endswith(".jsonl.zst")
        ):
            return "no"
        try:
            events = _first_events(path, count=6)
        except Exception:
            # 常见原因是本机没装 zstd：仍让它进入列表并标 needs-zstd。
            return "maybe"
        if any(has_keys(event, "ordinal", "payload", "type") for event in events):
            return "match"
        return "no"

    def session_id(self, event: dict[str, Any], path: Path) -> str:
        # 只有 session_meta 的 id 才是会话 ID；response_item.id 是轮次 ID。
        if event.get("type") != "session_meta":
            return ""
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        value = payload.get("session_id") or payload.get("id")
        return value if isinstance(value, str) else ""

    def role(self, event: dict[str, Any]) -> str:
        """只数 response_item.message，避免和 item_completed 事件重复计数。"""
        if event.get("type") != "response_item":
            return ""
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        if payload.get("type") != "message":
            return ""
        role = payload.get("role")
        return role if role in {"user", "assistant"} else ""

    def timestamp(self, event: dict[str, Any]) -> str:
        value = event.get("timestamp")
        if isinstance(value, str):
            return value
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        value = payload.get("timestamp")
        return value if isinstance(value, str) else ""

    def version(self, event: dict[str, Any]) -> str:
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        value = payload.get("cli_version")
        return value if isinstance(value, str) else ""

    def cwd(self, event: dict[str, Any]) -> str:
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        value = payload.get("cwd")
        return value if isinstance(value, str) else ""

    def text(self, event: dict[str, Any]) -> str:
        return text_from_content(event, ("payload",))

    def turn_id(self, event: dict[str, Any], index: int) -> str:
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        value = payload.get("id")
        return value if isinstance(value, str) else ""


def default_context() -> AdapterContext:
    """给独立使用适配器的脚本一个方便的环境构造。"""
    return AdapterContext(env=dict(os.environ), home=Path.home())
