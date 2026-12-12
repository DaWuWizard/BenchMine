"""会话源的注册表：按 id 找到适配器，统一去重、开关和查找。

为什么不让 CLI 直接 import 四个适配器：
后面再加一个源时，只改这里一行注册表；CLI、粗筛和报告都自动认识它。
未知 source 一律拒绝，防止有人把随便一个 *.jsonl 塞进来当对话。

按 ID 定位走 `locate_session()`：只看文件名和文件头，命中就停，
不会为了匹配一个 ID 把全部会话的元数据都扫一遍。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from benchmine.session_import.adapters import (
    ClaudeAdapter,
    CodexAdapter,
    OpenClawAdapter,
    PiAdapter,
)
from benchmine.session_import.base import (
    AdapterContext,
    BaseAdapter,
    SessionListOptions,
    filename_matches,
)
from benchmine.session_import.jsonl import ReadLimits
from benchmine.session_import.types import HealthReport, NormalizedTurn, SessionRef

logger = logging.getLogger(__name__)

ADAPTERS: tuple[BaseAdapter, ...] = (
    ClaudeAdapter(),
    CodexAdapter(),
    PiAdapter(),
    OpenClawAdapter(),
)
ADAPTER_BY_ID = {adapter.source: adapter for adapter in ADAPTERS}


def source_ids() -> tuple[str, ...]:
    """给 CLI 的 --help 用。"""
    return tuple(adapter.source for adapter in ADAPTERS)


def _parse_sources(sources: str | Sequence[str] | None) -> tuple[str, ...]:
    """接受 `claude,pi` 或 `['claude','pi']` 两种写法。"""
    if sources is None:
        return source_ids()
    if isinstance(sources, str):
        items = [part.strip() for part in sources.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in sources if str(part).strip()]
    unknown = [item for item in items if item not in ADAPTER_BY_ID]
    if unknown:
        raise ValueError(f"未知会话来源 {', '.join(unknown)}；可选: {', '.join(source_ids())}")
    return tuple(dict.fromkeys(items))


def _enabled(config: Mapping[str, Any] | None, source: str) -> bool:
    """配置里可以把某个源关掉；默认全开。"""
    cfg = dict((config or {}).get("session_import") or {})
    switches = cfg.get("sources")
    if not isinstance(switches, dict) or source not in switches:
        return True
    return bool(switches[source])


def _context(env: Mapping[str, str] | None, home: Path | None) -> AdapterContext:
    """构造扫描上下文；环境变量只从参数或 os.environ 来。"""
    return AdapterContext(env=dict(env if env is not None else os.environ), home=home or Path.home())


def _roots_for(
    adapter: BaseAdapter,
    ctx: AdapterContext,
    root_overrides: Mapping[str, Path] | None,
) -> tuple[Path, ...]:
    """拿到这个源要扫的根目录；override 只给测试和显式指定用。"""
    override = dict(root_overrides or {}).get(adapter.source)
    return (override,) if override is not None else adapter.scan_roots(ctx)


def list_sessions(
    sources: str | Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    options: SessionListOptions | None = None,
    config: Mapping[str, Any] | None = None,
    root_overrides: Mapping[str, Path] | None = None,
) -> list[SessionRef]:
    """列出可挖会话（只读元数据，不读正文；按 mtime 排序取最新）。"""
    opts = options or SessionListOptions()
    ctx = _context(env, home)
    picked = _parse_sources(sources)
    found: list[SessionRef] = []
    for source in picked:
        if not _enabled(config, source):
            continue
        adapter = ADAPTER_BY_ID[source]
        for root in _roots_for(adapter, ctx, root_overrides):
            if not root.exists():
                # 根目录不存在是正常情况（没装这个工具），跳过且不报错。
                continue
            found.extend(adapter.list_sessions(root, opts))
            if opts.limit is not None and len(found) >= opts.limit * 2:
                break
        if opts.limit is not None and len(found) >= opts.limit * 2:
            break
    deduped = _dedupe(found)
    return deduped[: opts.limit] if opts.limit is not None else deduped


def _mtime(ref: SessionRef) -> float:
    """用源文件 mtime 决定「最新」；拿不到就当 0。"""
    try:
        return Path(ref.path_ref).stat().st_mtime
    except OSError:
        return 0.0


def _dedupe(refs: Iterable[SessionRef]) -> list[SessionRef]:
    """同一会话可能在归档、轮转文件里出现多次，只留最可信的一份。"""
    best: dict[tuple[str, str], SessionRef] = {}
    for ref in refs:
        key = (ref.source, ref.session_id)
        old = best.get(key)
        if old is None or _trust_score(ref) > _trust_score(old):
            best[key] = ref
    return sorted(
        best.values(),
        key=lambda r: (_mtime(r), r.started_at or "", r.source, r.session_id),
        reverse=True,
    )


def _trust_score(ref: SessionRef) -> tuple[int, int, int, str]:
    """未降级 > 活跃目录 > 文件大 > 路径字典序，避免猜哪份是「真的」。"""
    canonical = 1 if "/archived_sessions/" not in ref.path_ref else 0
    degraded = 0 if ref.degradation_reasons else 1
    return (-degraded, canonical, ref.byte_size, ref.path_ref)


def _normalize_source_filter(source: str | Sequence[str] | None) -> str | None:
    """CLI 传进来的是列表；只有一个来源时才能当成精确过滤条件。"""
    if source is None:
        return None
    parsed = _parse_sources(source)
    return parsed[0] if len(parsed) == 1 else None


def _split_query(query: str, source: str | Sequence[str] | None) -> tuple[str, str | None]:
    """把 `source:id` 拆成 ID 和来源；ID 里带冒号时仍可用 --source 指定。"""
    text = (query or "").strip()
    wanted_source = _normalize_source_filter(source)
    if ":" in text and wanted_source is None:
        prefix, _, text = text.partition(":")
        wanted_source = prefix
    if not text:
        raise LookupError("session id 不能为空")
    if wanted_source and wanted_source not in ADAPTER_BY_ID:
        raise LookupError(f"未知会话来源 {wanted_source!r}")
    return text, wanted_source


def match_session(refs: Sequence[SessionRef], query: str, source: str | None = None) -> SessionRef:
    """从已经列好的元数据里挑一条；不做二次扫描，也不会读正文。"""
    text, wanted_source = _split_query(query, source)
    if wanted_source:
        refs = [r for r in refs if r.source == wanted_source]
    exact = [r for r in refs if r.session_id == text]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise LookupError(f"会话 ID {text} 在多个来源里重复，请加 --source 指定")
    prefix = [r for r in refs if r.session_id.startswith(text) and len(text) >= 8]
    if len(prefix) == 1:
        return prefix[0]
    if len(prefix) > 1:
        sample = ", ".join(f"{r.source}:{r.session_id[:12]}" for r in prefix[:5])
        raise LookupError(f"会话 ID 前缀 {text} 不唯一（{sample}），请给完整 ID 或加 --source")
    raise LookupError(f"找不到会话 {text}；先跑 `benchmine sessions list` 看可用 ID")


def locate_session(
    query: str,
    *,
    source: str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    config: Mapping[str, Any] | None = None,
    root_overrides: Mapping[str, Path] | None = None,
    limits: ReadLimits | None = None,
) -> SessionRef:
    """按 ID 直接定位；优先看文件名，必要时只读每个文件开头，不做全量列表。"""
    text, wanted_source = _split_query(query, source)
    picked = (wanted_source,) if wanted_source else source_ids()
    ctx = _context(env, home)
    refs: list[SessionRef] = []

    # 第一遍：文件名命中 ID 的文件，通常一条就够（Claude/pi/OpenClaw 都把 ID 写在文件名里）。
    for source_id in picked:
        if not _enabled(config, source_id):
            continue
        adapter = ADAPTER_BY_ID[source_id]
        for root in _roots_for(adapter, ctx, root_overrides):
            if not root.exists():
                continue
            for path in adapter.candidate_files(root):
                if not filename_matches(path, text):
                    continue
                ref = adapter.locate_in_file(path, root, text, limits=limits)
                if ref is not None:
                    refs.append(ref)

    # 第二遍：Codex 这类会话 ID 可能只在文件头里；只读前 200 个事件，命中即停。
    if not refs and len(text) >= 8:
        for source_id in picked:
            if not _enabled(config, source_id):
                continue
            adapter = ADAPTER_BY_ID[source_id]
            for root in _roots_for(adapter, ctx, root_overrides):
                if not root.exists():
                    continue
                for path in adapter.candidate_files(root):
                    ref = adapter.locate_in_file(path, root, text, limits=limits)
                    if ref is not None:
                        refs.append(ref)

    return match_session(_dedupe(refs), query, source)


def find_session(
    query: str,
    *,
    source: str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    config: Mapping[str, Any] | None = None,
    root_overrides: Mapping[str, Path] | None = None,
) -> SessionRef:
    """兼容旧调用：现在也走按 ID 直接定位，不再先列全量会话。"""
    return locate_session(
        query,
        source=source,
        env=env,
        home=home,
        config=config,
        root_overrides=root_overrides,
    )


def parse_turns(
    ref: SessionRef,
    start: int = 0,
    end: int | None = None,
    *,
    limits: ReadLimits | None = None,
    max_turns: int | None = None,
) -> list[NormalizedTurn]:
    """选中之后才读正文；版本门控在适配器里做。"""
    adapter = ADAPTER_BY_ID.get(ref.source)
    if adapter is None:
        raise LookupError(f"未知会话来源 {ref.source!r}")
    return adapter.parse_turns(ref, start=start, end=end, limits=limits, max_turns=max_turns)


def doctor_sessions(
    sources: str | Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    config: Mapping[str, Any] | None = None,
    root_overrides: Mapping[str, Path] | None = None,
    limits: ReadLimits | None = None,
) -> list[HealthReport]:
    """按源输出体检结果；只含计数和原因码。"""
    picked = _parse_sources(sources)
    ctx = _context(env, home)
    reports: list[HealthReport] = []
    for source in picked:
        if not _enabled(config, source):
            continue
        adapter = ADAPTER_BY_ID[source]
        roots = [r for r in _roots_for(adapter, ctx, root_overrides) if r.exists()]
        if not roots:
            reports.append(HealthReport(source=source, roots=(), reasons={"root-missing": 1}))
            continue
        # doctor 只看元数据；路径不存在不是错误，根目录缺失单独记原因码。
        for root in roots:
            reports.append(adapter.doctor(ctx, roots=(root,), limits=limits))
    return reports
