"""会话导入模块的通用数据类型。

给新手的说明：
不同 Agent（Claude Code、Codex、pi、OpenClaw）把聊天存成不同的 JSONL。
我们不让每个命令都去猜字段，而是先把它们统一成下面这几个小对象。
最关键的一条规矩是：**列表阶段只放元数据，不放正文**。
正文要等用户用 `--from-session` 明确选中之后才会读进来。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# detect() 的三种结论：
#   match = 路径和文件头都对得上，可以放心交给适配器；
#   maybe = 有点像，但证据不够，只提示、不自动解析；
#   no    = 明显不是本适配器的文件，直接跳过。
Detection = Literal["match", "maybe", "no"]


@dataclass(frozen=True)
class SessionMetrics:
    """列表阶段能便宜拿到的统计数字，用来粗筛「值不值得挖」。"""

    user_turns: int = 0
    assistant_turns: int = 0
    tool_calls: int = 0
    file_changes: int = 0
    commits: int = 0
    duration_sec: int = 0

    @property
    def turn_count(self) -> int:
        """用户轮 + 助手轮就是这次会话的轮数。"""
        return self.user_turns + self.assistant_turns


@dataclass(frozen=True)
class SessionRef:
    """一条可挖会话的「名片」：只有引用和统计，没有一句话正文。"""

    source: str
    source_version: str
    session_id: str
    project_key: str
    cwd: str
    started_at: str
    ended_at: str
    metrics: SessionMetrics
    byte_size: int
    path_ref: str
    # 内部用的扫描根目录；打开正文前可再做一次符号链接边界校验。
    root_ref: str = ""
    confidence: Detection = "match"
    degradation_reasons: tuple[str, ...] = ()

    def to_public_dict(self) -> dict[str, Any]:
        """给命令行/JSON 输出用的安全版本。

        刻意不带 `path_ref` 和 `cwd`：那两个字段只是程序内部用来再次打开文件的钥匙，
        打印出来会把用户本机目录暴露到聊天、日志或网页报告里。
        """
        return {
            "source": self.source,
            "source_version": self.source_version,
            "session_id": self.session_id,
            "project": self.project_key,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "turns": self.metrics.turn_count,
            "duration_sec": self.metrics.duration_sec,
            "tool_calls": self.metrics.tool_calls,
            "file_changes": self.metrics.file_changes,
            "commits": self.metrics.commits,
            "byte_size": self.byte_size,
            "confidence": self.confidence,
            "degradation_reasons": list(self.degradation_reasons),
        }


@dataclass(frozen=True)
class NormalizedTurn:
    """选中之后解析出来的一轮对话，正文已经脱敏。"""

    turn_id: str
    index: int
    role: str
    timestamp: str
    text: str
    tool_calls: tuple[str, ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HealthReport:
    """`sessions doctor` 的结果：只报数字和原因码，不报任何正文。"""

    source: str
    roots: tuple[str, ...]
    files_seen: int = 0
    files_matched: int = 0
    sessions: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        """输出时把本机绝对路径换成 `~` 开头，避免泄露完整目录。"""
        return {
            "source": self.source,
            "roots": [_short_path(p) for p in self.roots],
            "files_seen": self.files_seen,
            "files_matched": self.files_matched,
            "sessions": self.sessions,
            "reasons": dict(self.reasons),
        }


def _short_path(path: str) -> str:
    """把 home 目录缩写为 `~`，只在 doctor 输出里用。"""
    from pathlib import Path

    try:
        home = Path.home()
        p = Path(path)
        if p == home or home in p.parents:
            return "~/" + str(p.relative_to(home))
    except OSError:
        pass
    return str(path)
