"""自动发现并导入本机 Harness 会话的薄核心。

隐私承诺（写在这里给后来改代码的人看）：
1. `list_sessions()` 只看元数据和结构 key，不产出正文；
2. `parse_turns()` 只在用户明确 `--from-session` 之后调用，并且先脱敏；
3. 正文只交给本机模型；注册表里没有网络调用。
"""

from benchmine.session_import.base import (
    BLOCKED_REASONS,
    AdapterContext,
    SessionListOptions,
)
from benchmine.session_import.jsonl import ReadLimits
from benchmine.session_import.funnel import coarse_filter
from benchmine.session_import.registry import (
    ADAPTERS,
    doctor_sessions,
    find_session,
    list_sessions,
    locate_session,
    match_session,
    parse_turns,
    source_ids,
)
from benchmine.session_import.types import (
    HealthReport,
    NormalizedTurn,
    SessionMetrics,
    SessionRef,
)

__all__ = [
    "ADAPTERS",
    "BLOCKED_REASONS",
    "AdapterContext",
    "HealthReport",
    "NormalizedTurn",
    "ReadLimits",
    "SessionListOptions",
    "SessionMetrics",
    "SessionRef",
    "coarse_filter",
    "doctor_sessions",
    "find_session",
    "list_sessions",
    "locate_session",
    "match_session",
    "parse_turns",
    "source_ids",
]
