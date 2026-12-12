"""pi 的本地会话 JSONL 适配器。

本机路径（见调研报告 1.5）：
    $PI_CODING_AGENT_SESSION_DIR/<编码后的 cwd>/<ISO时间>_<id>.jsonl
若没设 SESSION_DIR，则用 $PI_CODING_AGENT_DIR/sessions，默认 `~/.pi/agent/sessions`。
首行是 session header，后续靠 id / parentId 串成一棵树；我们按时间顺序读，
不猜树的含义，遇到不认识的版本号直接停手。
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


class PiAdapter(BaseAdapter):
    """只读 pi session 文件；不调用 pi 的执行器，也不联网。"""

    source = "pi"
    display_name = "pi"
    adapter_version = 1
    supported_versions = ("2", "3")

    def scan_roots(self, ctx: AdapterContext) -> tuple[Path, ...]:
        """会话目录可被两个环境变量覆盖，按报告的优先级处理。"""
        session_dir = ctx.env.get("PI_CODING_AGENT_SESSION_DIR") or ""
        if session_dir:
            return (Path(session_dir).expanduser(),)
        agent_dir = ctx.env.get("PI_CODING_AGENT_DIR") or ""
        base = Path(agent_dir).expanduser() if agent_dir else ctx.home / ".pi" / "agent"
        return (base / "sessions",)

    def candidate_files(self, root: Path) -> Iterator[Path]:
        """只枚举会话目录下的 .jsonl；checkpoint/trajectory 留给别的适配器。"""
        if not root.is_dir():
            return
        candidates: list[Path] = []
        for path in root.rglob("*.jsonl"):
            if ".checkpoint." in path.name or ".trajectory" in path.name:
                continue
            if not path_within_root(path, root):
                continue
            candidates.append(path)
        yield from sorted_candidates(candidates)

    def detect(self, path: Path) -> Detection:
        """文件头要有 type/id；session header 或 message 事件都可以作证据。"""
        if path.suffix != ".jsonl":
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
        """只有 session header 的 id 才是会话 ID；message.id 是轮次 ID。"""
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
