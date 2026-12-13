"""环境错误与计分模块：把「模型真答错」和「网络/限流/超时导致没测成」分开处理。

注意「没测成」不只有报错一种：单题跑满时限被框架掐断、请求回来但空无一字，
这两种在 inspect-ai 里既不报错也会被Judge打 0 分，历史上就是这样把超时算成了答错。
所以判环境错误时除了看报错文字，还要看「样本有没有被掐断标记」和「有没有输出」。

为什么要单独一个模块（给不懂代码的人看）：
第一版里 DeepSeek 被限流（HTTP 429）拉低过分——那是网络问题，不是模型笨。
所以每一道题的每次尝试（attempt）跑完后，这里先判断这次失败属于哪一种：
  1. 环境错误（429 限流 / 超时 / 连不上 / 服务端 5xx）：这次尝试直接作废，
     既不记 0 分也不记 1 分，单独存进 env_errors 列表，可以之后重跑；
  2. 正常失败（模型答错了 / 格式不对）：记 0 分，正常计入总分。
最后算分时只用「有效尝试」，环境错误单独汇报，不影响分数。

数据流向：
  各 runner 里每次调用模型 -> attempt 字典（带 error 字段）
  -> finalize_items() 逐题重算分数、标出哪些题因环境错误没测成
  -> category_score() 只对有成绩的题求平均
  -> collect_env_errors() 汇出「哪些题因为环境问题没测到」的清单
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


# ==============================================================================
# 环境错误的四种类型：靠报错文字里的关键词判断，不需要模型或额外依赖
# ==============================================================================

RATE_LIMIT = "rate_limit"  # 429 / 限流 / 配额用尽
TIMEOUT = "timeout"  # 请求超时、思考时间超限
CONNECTION = "connection"  # 连不上服务、连接被重置、DNS 失败
SERVER_ERROR = "server_error"  # 服务端 5xx（500/502/503/504）
TOOL_FAILURE = "tool_failure"  # 测评工具本身没跑起来（如 pi 非零退出），同样不算模型答错
JUDGE_PARSE_ERROR = "judge_parse_error"  # 评委回来的话不是能读的 JSON（被截断、格式错），不能赖被测模型
SAMPLE_LIMIT = "sample_limit"  # 单题被测评框架掐断（消息数 / token / 上下文超限），模型没答完
NO_OUTPUT = "no_output"  # 请求回来了但一个字都没有（网关吞了、连接被掐），不能当成答错
SANDBOX = "sandbox"  # 隔离沙盒起不来（不是 macOS / 没有 sandbox-exec / 探测失败），这一题不能裸跑

TASK_CONFIG = "task_config"  # 无法从题目配置确认可信验收输入或通过预期

ENV_ERROR_KINDS = (
    RATE_LIMIT,
    TIMEOUT,
    CONNECTION,
    SERVER_ERROR,
    TOOL_FAILURE,
    JUDGE_PARSE_ERROR,
    SAMPLE_LIMIT,
    NO_OUTPUT,
    SANDBOX,
    TASK_CONFIG,
)


class ToolFailureError(RuntimeError):
    """测评工具自己坏了（缺依赖、vibeband/解释器起不来、分值读不懂）：环境错误，不算模型答错。

    异常带 env_error_kind 属性，classify_env_error 直接归类；就算属性丢了，
    消息里的 tool_failure 标记也能兜住。
    """

    env_error_kind = TOOL_FAILURE

_RATE_LIMIT_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "rate-limit",
    "too many requests",
    "quota",
    "限流",
    "exceeded your current quota",
)
_TIMEOUT_MARKERS = (
    "timeout",
    "timed out",
    "readtimeout",
    "connecttimeout",
    "deadline exceeded",
    "超时",
)
_CONNECTION_MARKERS = (
    "connection error",
    "connectionerror",
    "connection refused",
    "connection reset",
    "connection aborted",
    "broken pipe",
    "max retries exceeded",
    "name or service not known",
    "nodename nor servname",
    "failed to establish a new connection",
    "server disconnected",
    "remote end closed",
    "eof occurred",
    "连不上",
    "连接失败",
)
_SERVER_MARKERS = (
    "internal server error",
    "bad gateway",
    "service unavailable",
    "gateway time-out",
    "gateway timeout",
    "502",
    "503",
    "504",
    "500 internal",
)

# 评委 / 沙盒这类「测评工具自己坏了」的错误：inspect-ai 只把异常文字记进样本，
# 类型（env_error_kind）到不了上层，所以在异常文字里留一个固定标记，靠它认出来。
_JUDGE_MARKERS = ("judge_parse_error", "评委回复解析失败", "评委返回的不是完整 json")
_TOOL_MARKERS = ("tool_failure", "harness_error", "sandbox 不可用", "sandbox_unavailable")


def classify_env_error(err: Any) -> str | None:
    """判断一次失败是不是环境错误，是则返回类型（rate_limit/timeout/connection/server_error），否则 None。

    参数 err 可以是异常对象、错误字符串，或 inspect-ai 的 error 对象。
    先判断顺序有讲究：429 文字里有时同时出现 "retry" 等词，限流优先级最高；
    超时其次（连接超时也算超时，比笼统的连接错误更准确）。
    """
    if err is None:
        return None
    if isinstance(err, BaseException):
        text = f"{type(err).__name__} {err}"
        kind_attr = getattr(err, "env_error_kind", None)
        if kind_attr in ENV_ERROR_KINDS:
            return str(kind_attr)
    elif isinstance(err, dict):
        text = " ".join(str(err.get(k, "")) for k in ("error", "message", "kind"))
        kind_attr = err.get("env_error_kind")
        if kind_attr in ENV_ERROR_KINDS:
            return str(kind_attr)
    else:
        text = str(err)

    lowered = text.lower()
    for markers, kind in (
        (_RATE_LIMIT_MARKERS, RATE_LIMIT),
        (_TIMEOUT_MARKERS, TIMEOUT),
        (_CONNECTION_MARKERS, CONNECTION),
        (_SERVER_MARKERS, SERVER_ERROR),
        (_JUDGE_MARKERS, JUDGE_PARSE_ERROR),
        (_TOOL_MARKERS, TOOL_FAILURE),
        (("task_config", "题目配置"), TASK_CONFIG),
    ):
        if any(marker in lowered for marker in markers):
            return kind
    return None


# ==============================================================================
# 逐题重算分数：环境错误的尝试作废，只用有效尝试算这一题的成绩
# ==============================================================================


def attempt_is_env_error(attempt: dict[str, Any]) -> bool:
    """单次尝试是否因环境问题作废：优先看 runner 已标好的标记，否则按错误文字再判一次。"""
    if attempt.get("env_error") is True:
        return True
    return classify_env_error(attempt.get("error")) is not None


def finalize_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐题重算分数：把环境错误的尝试剔出计分范围，返回补好统计字段的新列表。

    每题新增/更新的字段：
      graded      这一题有没有有效成绩（false = 全都是环境错误，这题没测成）
      graded_runs 参与计分的尝试次数
      env_runs    因环境问题作废的尝试次数
      score       只用有效尝试算出来的分（没测成时为 None，不算 0 分）
    """
    finalized: list[dict[str, Any]] = []
    for item in items:
        attempts = list(item.get("attempts") or [])
        graded_scores: list[float] = []
        env_count = 0
        for attempt in attempts:
            if attempt_is_env_error(attempt):
                env_count += 1
                continue
            graded_scores.append(float(attempt.get("score") or 0.0))
        new_item = dict(item)
        new_item["graded_runs"] = len(graded_scores)
        new_item["env_runs"] = env_count
        new_item["graded"] = bool(graded_scores)
        new_item["score"] = round(sum(graded_scores) / len(graded_scores), 4) if graded_scores else None
        finalized.append(new_item)
    return finalized


def category_score(items: list[dict[str, Any]]) -> float | None:
    """整类分数：只对有成绩的题求平均；一道题都没测成时返回 None（不是 0）。"""
    scores = [float(item["score"]) for item in items if item.get("graded") and item.get("score") is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def collect_env_errors(category: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """汇出本类里所有环境错误记录，供成绩单和 SQLite 历史单独存放、之后重跑。"""
    records: list[dict[str, Any]] = []
    for item in items:
        for attempt in item.get("attempts") or []:
            kind = attempt.get("env_error_kind") or classify_env_error(attempt.get("error"))
            if kind is None and not attempt.get("env_error"):
                continue
            records.append(
                {
                    "category": category,
                    "task_id": str(item.get("id", "")),
                    "title": str(item.get("title", "")),
                    "repeat": int(attempt.get("repeat") or 0),
                    "kind": str(kind or "unknown"),
                    "detail": str(attempt.get("error") or "")[:500],
                }
            )
    return records


def env_error_kinds(records: list[dict[str, Any]]) -> dict[str, int]:
    """按类型统计环境错误条数，如 {"rate_limit": 3, "timeout": 1}。"""
    counts: dict[str, int] = {}
    for rec in records:
        kind = str(rec.get("kind", "unknown"))
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def build_category_result(
    *,
    category: str,
    layer: str,
    display_name: str,
    items: list[dict[str, Any]],
    repeats: int,
    total_elapsed: float,
    total_calls: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把逐题结果合成统一的成绩单结构（个人层各类别共用）。

    errors 字段现在只表示「模型真答错或程序判失败」的次数；
    环境错误另记在 env_errors 与 env_error_counts，不参与计分。
    """
    finalized = finalize_items(items)
    env_records = collect_env_errors(category, finalized)
    graded_items = [item for item in finalized if item.get("graded")]
    score = category_score(finalized)
    # 超时率单列：超时是「没测成」，不能悄悄混进分数，也不能从报告里消失。
    # 个人层按尝试次数算；公开层会把自己的 timeout_count / timeout_total 盖进来（按样本算）。
    timeout_count = sum(1 for rec in env_records if rec.get("kind") == TIMEOUT)
    timeout_total = sum(len(item.get("attempts") or []) for item in finalized)
    result: dict[str, Any] = {
        "category": category,
        "layer": layer,
        "display_name": display_name,
        # 一道题都没测成时记 None，避免和「全答错」混为一谈
        "score": score if score is not None else 0.0,
        "score_measured": score is not None,
        "task_count": len(finalized),
        "graded_task_count": len(graded_items),
        "repeats": repeats,
        "avg_elapsed_sec": round(total_elapsed / max(total_calls, 1), 3),
        "total_elapsed_sec": round(total_elapsed, 3),
        "errors": sum(1 for item in finalized for attempt in item.get("attempts") or [] if not attempt_is_env_error(attempt) and not attempt.get("passed")),
        "env_errors": len(env_records),
        "env_error_counts": env_error_kinds(env_records),
        "env_error_records": env_records,
        "timeout_count": timeout_count,
        "timeout_total": timeout_total,
        "timeout_rate": round(timeout_count / max(timeout_total, 1), 4),
        "items": finalized,
        # 逐题得分：跨模型比较只算大家都判过分的同一批题时要用
        "question_scores": {
            str(item.get("id")): round(float(item["score"]), 4)
            for item in finalized
            if item.get("graded") and item.get("score") is not None
        },
    }
    if extra:
        result.update(extra)
    return result
