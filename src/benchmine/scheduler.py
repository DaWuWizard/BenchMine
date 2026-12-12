"""评测调度：额度池排队、渠道并发上限、限流指数退避。

这一层只管「什么时候跑、同时跑几个、撞限流等多久」，不碰题库、档位、计分和成绩单：

  * 额度池（quota_pool）：同一个池里的模型/任务必须排队，避免同一套餐被两个模型同时耗尽；
    没标注额度池时按「厂家 + 地址」归并，默认保守。
  * 渠道上限（max_connections / category_parallelism）：category_parallelism 没写就 1 类串行；
    max_connections 是可选的硬上限，写了才占渠道闸门并均摊到各类目；没写就不额外限流。
  * 限流退避：整类因为 429 没测到时指数等待后自动重跑，等待秒数写回类目结果，
    分数仍由原来的 scoring / runner 计算，等待本身不影响成绩。
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

from benchmine.config import ModelConfig
from benchmine.scoring import RATE_LIMIT, classify_env_error

logger = logging.getLogger(__name__)

T = TypeVar("T")

# 保守默认值：不配置就保持以前「一个接一个」的行为
DEFAULT_MAX_CONNECTIONS = 1
DEFAULT_CATEGORY_PARALLELISM = 1
# 退避默认：2s -> 4s -> 8s（最多 4 次尝试，即最多等 2+4+8=14s）
DEFAULT_BACKOFF_INITIAL_SEC = 2.0
DEFAULT_BACKOFF_MULTIPLIER = 2.0
DEFAULT_BACKOFF_MAX_SEC = 60.0
DEFAULT_BACKOFF_ATTEMPTS = 4


def channel_key(model_cfg: ModelConfig) -> tuple[str, str]:
    """渠道并发上限的键：同一厂家同一渠道（没渠道名就用地址）共享一个闸门。"""
    channel = (model_cfg.channel or model_cfg.base_url or "").strip()
    return (model_cfg.vendor, channel)


def quota_pool_key(model_cfg: ModelConfig) -> str:
    """额度池的键：显式标注优先；没标注就按厂家 + 地址归并。"""
    explicit = (model_cfg.quota_pool or "").strip()
    if explicit:
        return explicit
    return f"{model_cfg.vendor or 'unknown'}::{model_cfg.base_url or ''}"


def channel_connections(model_cfg: ModelConfig) -> int:
    """这个渠道允许的同时连接数（默认 1）。"""
    value = model_cfg.max_connections
    return DEFAULT_MAX_CONNECTIONS if value is None else max(1, int(value))


def category_parallelism(model_cfg: ModelConfig) -> int:
    """同一模型允许多少个类目同时跑（默认 1）。"""
    return max(DEFAULT_CATEGORY_PARALLELISM, int(model_cfg.category_parallelism or 1))


def per_category_connections(model_cfg: ModelConfig, parallel: int) -> int:
    """并行跑 N 个类目时，每个类目分到的连接数，避免 N 个任务各自占满渠道上限。"""
    return max(1, channel_connections(model_cfg) // max(1, parallel))


class QuotaPoolGate:
    """同一个额度池里串行：用可重入锁，单个模型内部嵌套等待不会自锁。"""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    @contextmanager
    def hold(self, key: str) -> Iterator[None]:
        with self._guard:
            lock = self._locks.setdefault(key, threading.RLock())
        with lock:
            yield


class ChannelGate:
    """同一渠道的连接闸门：不同额度池但共用渠道时也不会超过 max_connections。"""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._semaphores: dict[tuple[str, str], threading.Semaphore] = {}

    def _semaphore(self, key: tuple[str, str], capacity: int) -> threading.Semaphore:
        with self._guard:
            existing = self._semaphores.get(key)
            if existing is None:
                existing = threading.Semaphore(capacity)
                self._semaphores[key] = existing
            return existing

    @contextmanager
    def hold(self, key: tuple[str, str], capacity: int) -> Iterator[None]:
        semaphore = self._semaphore(key, capacity)
        semaphore.acquire()
        try:
            yield
        finally:
            semaphore.release()


# 进程内共用同一组闸门：compare 里多个模型和多个类目都从这里过
quota_gate = QuotaPoolGate()
channel_gate = ChannelGate()


def _backoff_setting(model_cfg: ModelConfig, key: str, default: float | int) -> float | int:
    value = (model_cfg.rate_limit_backoff or {}).get(key, default)
    return default if value is None else value  # type: ignore[return-value]


def _with_wait_metadata(result: Any, *, waited_sec: float, attempts: int) -> Any:
    """把等待记录附加到类目结果上（只加元数据，不改分数/分母）。"""
    if not isinstance(result, dict):
        return result
    decorated = dict(result)
    decorated["rate_limit_wait_sec"] = round(waited_sec, 3)
    decorated["rate_limit_attempts"] = attempts
    if waited_sec:
        previous = decorated.get("rate_limit_wait_detail") or ""
        decorated["rate_limit_wait_detail"] = (
            f"{previous}；" if previous else ""
        ) + f"限流后指数退避等待 {waited_sec:.1f} 秒（共尝试 {attempts} 次）"
    return decorated


def execute_with_backoff(
    call: Callable[[], T],
    model_cfg: ModelConfig,
    *,
    category: str = "",
    sleep: Callable[[float], None] | None = None,
) -> T:
    """调用一个类目执行函数；整类撞限流时指数退避后重试，并记下等待时长。

    等待只发生在「整类没测到」的情况下。补跑仍限流时照原规则记为环境错误，
    但结果里会带上 rate_limit_wait_sec / rate_limit_attempts，不会再一句「环境错误」就放弃。
    """
    do_sleep = sleep or time.sleep
    attempts = max(1, int(_backoff_setting(model_cfg, "attempts", DEFAULT_BACKOFF_ATTEMPTS)))
    delay = max(0.0, float(_backoff_setting(model_cfg, "initial_sec", DEFAULT_BACKOFF_INITIAL_SEC)))
    multiplier = max(1.0, float(_backoff_setting(model_cfg, "multiplier", DEFAULT_BACKOFF_MULTIPLIER)))
    cap = max(delay, float(_backoff_setting(model_cfg, "max_sec", DEFAULT_BACKOFF_MAX_SEC)))

    waited = 0.0
    used = 0
    result: Any = None
    for attempt in range(1, attempts + 1):
        used = attempt
        result = call()
        if not is_rate_limited_result(result):
            break
        if attempt >= attempts:
            logger.warning(
                "限流重试已用尽 model=%s category=%s attempts=%d waited=%.1fs",
                model_cfg.alias,
                category,
                attempts,
                waited,
            )
            break
        logger.warning(
            "整类撞限流，指数退避后重跑 model=%s category=%s attempt=%d wait=%.1fs",
            model_cfg.alias,
            category,
            attempt,
            delay,
        )
        do_sleep(delay)
        waited += delay
        delay = min(delay * multiplier, cap)
    return _record_wait(result, waited=waited, attempts=used)


def is_rate_limited_result(result: Any) -> bool:
    """只有「整类没测到 + 限流」才值得重跑整类；部分题测到了就保留原成绩。"""
    if not isinstance(result, dict) or result.get("score_measured"):
        return False
    counts = result.get("env_error_counts") or {}
    if isinstance(counts, dict) and counts.get(RATE_LIMIT):
        return True
    records = result.get("env_error_records") or []
    if any(isinstance(rec, dict) and rec.get("kind") == RATE_LIMIT for rec in records):
        return True
    return classify_env_error(result.get("error")) == RATE_LIMIT


def _record_wait(result: Any, *, waited: float, attempts: int) -> Any:
    return _with_wait_metadata(result, waited_sec=waited, attempts=attempts)


@contextmanager
def channel_slot(model_cfg: ModelConfig, parallel: int = 1) -> Iterator[ModelConfig]:
    """占住一个渠道连接槽，并给出这个类目应该使用的连接数上限。

    用 replace 复制配置，不改原始 ModelConfig；公开层 runner 读的正是 max_connections。
    没写 max_connections 时原样交出配置：既不占渠道闸门，也不把 None 改成默认 1。
    """
    from dataclasses import replace

    if model_cfg.max_connections is None:
        # 没写连接上限就没有渠道硬闸门：让 category_parallelism 自己决定并行度，
        # 也别把 None 改成默认 1（否则会卡成串行，并盖掉 public 层的同名配置）。
        yield model_cfg
        return

    capacity = channel_connections(model_cfg)
    per_job = per_category_connections(model_cfg, parallel)
    with channel_gate.hold(channel_key(model_cfg), capacity):
        yield replace(model_cfg, max_connections=per_job)


__all__ = [
    "ChannelGate",
    "QuotaPoolGate",
    "category_parallelism",
    "channel_connections",
    "channel_gate",
    "channel_key",
    "channel_slot",
    "execute_with_backoff",
    "is_rate_limited_result",
    "per_category_connections",
    "quota_gate",
    "quota_pool_key",
]
