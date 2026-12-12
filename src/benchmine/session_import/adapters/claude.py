"""Claude Code 的本地 JSONL 会话适配器。

本机路径（见调研报告 1.1）：
    $CLAUDE_CONFIG_DIR/projects/<编码后的 cwd>/<sessionId>.jsonl
默认 `$CLAUDE_CONFIG_DIR` 是 `~/.claude`。`.orphaned`、`.superseded`、
`subagents/`、`tool-results/` 都是轮转/附件，不是主会话，直接跳过。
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


class ClaudeAdapter(BaseAdapter):
    """只读 Claude Code transcript；不访问 Claude 的云端接口。"""

    source = "claude"
    display_name = "Claude Code"
    adapter_version = 1
    supported_versions = ("1", "2")

    def scan_roots(self, ctx: AdapterContext) -> tuple[Path, ...]:
        """尊重 CLAUDE_CONFIG_DIR；没配就用 home 下的默认目录。"""
        configured = ctx.env.get("CLAUDE_CONFIG_DIR") or ""
        base = Path(configured).expanduser() if configured else ctx.home / ".claude"
        return (base / "projects",)

    def candidate_files(self, root: Path) -> Iterator[Path]:
        """只枚举 `projects/<project>/<session>.jsonl` 这种主会话文件。"""
        if not root.is_dir():
            return
        candidates: list[Path] = []
        for path in root.glob("*/*.jsonl"):
            name = path.name
            if ".orphaned" in name or ".superseded" in name:
                continue
            if path.parent.name in {"subagents", "tool-results"}:
                continue
            # 指向根目录外的符号链接一律跳过，避免读到不该读的本机文件。
            if not path_within_root(path, root):
                continue
            candidates.append(path)
        yield from sorted_candidates(candidates)

    def detect(self, path: Path) -> Detection:
        """路径在 projects 下，且文件头有 sessionId/type 就算 match。"""
        if path.suffix != ".jsonl" or len(path.parts) < 3:
            return "no"
        if path.parent.parent.name != "projects":
            return "no"
        try:
            events = _first_events(path, count=6)
        except Exception:
            return "maybe"
        if events and all(has_keys(event, "sessionId", "type") for event in events):
            return "match"
        if any(has_keys(event, "sessionId", "type") for event in events):
            return "maybe"
        return "no"

    def session_id(self, event: dict[str, Any], path: Path) -> str:
        value = event.get("sessionId")
        return value if isinstance(value, str) else ""

    def role(self, event: dict[str, Any]) -> str:
        """工具结果也挂在 user 事件下，但不能算「用户说的话」。"""
        kind = event.get("type")
        if kind not in {"user", "assistant"}:
            return ""
        if kind == "user" and "toolUseResult" in event:
            return ""
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        content = message.get("content")
        if kind == "user" and isinstance(content, list):
            if all(isinstance(item, dict) and item.get("type") == "tool_result" for item in content):
                return ""
        return kind

    def timestamp(self, event: dict[str, Any]) -> str:
        value = event.get("timestamp")
        return value if isinstance(value, str) else ""

    def version(self, event: dict[str, Any]) -> str:
        value = event.get("version")
        return value if isinstance(value, str) else ""

    def cwd(self, event: dict[str, Any]) -> str:
        value = event.get("cwd")
        return value if isinstance(value, str) else ""

    def text(self, event: dict[str, Any]) -> str:
        return text_from_content(event, ("message",))

    def turn_id(self, event: dict[str, Any], index: int) -> str:
        value = event.get("uuid")
        return value if isinstance(value, str) else ""


def default_context() -> AdapterContext:
    """给独立使用适配器的脚本一个方便的环境构造。"""
    return AdapterContext(env=dict(os.environ), home=Path.home())
