"""所有会话适配器共用的骨架。

为什么要有这一层：
四个 Agent 的 JSONL 字段名不一样，但「列目录 → 看文件头 → 数元数据 → 选中后取正文」
的顺序是一样的。把顺序写在这里，每个适配器只需要回答几个小问题：
根目录在哪、什么文件算我的、哪一条是用户说的、版本字段叫什么。

隐私闸门也在这一层：`list_sessions()` 只会产出 SessionRef（没有正文），
并且只 streaming 数结构键、不驻留正文；`parse_turns()` 才读正文，先脱敏再返回。
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from benchmine.session_import.errors import SchemaUnknownError, SessionImportError
from benchmine.session_import.jsonl import (
    DEFAULT_LIMITS,
    ReadLimits,
    collect_text,
    count_reasons,
    count_structural_signals,
    iter_events,
    summarize_timestamps,
)
from benchmine.session_import.redaction import redact_text
from benchmine.session_import.types import (
    Detection,
    HealthReport,
    NormalizedTurn,
    SessionMetrics,
    SessionRef,
)

logger = logging.getLogger(__name__)

# 这些降级原因意味着「不能拿这个文件挖题」：版本不明、文件太大、内容损坏或没版本字段。
BLOCKED_REASONS = frozenset(
    {"schema-unknown", "version-missing", "too-large", "parse-partial", "needs-zstd"}
)


@dataclass(frozen=True)
class AdapterContext:
    """扫描时需要的环境。env 来自 os.environ，home 用 Path.home()。"""

    env: Mapping[str, str]
    home: Path


@dataclass(frozen=True)
class SessionListOptions:
    """列表命令的可选限制；fake 数据和 CLI 都能用。"""

    limit: int | None = None
    max_files: int | None = None
    include_degraded: bool = True
    limits: ReadLimits | None = None


@dataclass
class _FileMetadata:
    """扫描一个文件时暂存的元数据，不会流出本模块。"""

    session_id: str
    cwd: str
    project_key: str
    version: str
    timestamps: list[str]
    metrics: SessionMetrics
    reasons: list[str]


class BaseAdapter:
    """小适配器基类；子类只要填字段和几个小方法。"""

    source = ""
    display_name = ""
    adapter_version = 1
    supported_versions: tuple[str, ...] = ()

    # ---- 子类必须实现的钩子 -------------------------------------------------

    def scan_roots(self, ctx: AdapterContext) -> tuple[Path, ...]:
        """返回要扫的根目录；不存在也没关系，调用方会跳过。"""
        raise NotImplementedError

    def detect(self, path: Path) -> Detection:
        """看路径和文件头判断是不是自己的文件（绝不看正文值）。"""
        raise NotImplementedError

    def candidate_files(self, root: Path) -> Iterator[Path]:
        """按本工具的文件命名规则枚举候选文件（已按 mtime 从新到旧排好）。"""
        raise NotImplementedError

    def session_id(self, event: dict[str, Any], path: Path) -> str:
        """从事件里取会话 ID；取不到就交给调用方用文件名兜底。"""
        return ""

    def role(self, event: dict[str, Any]) -> str:
        """返回 user / assistant / 空字符串。"""
        return ""

    def timestamp(self, event: dict[str, Any]) -> str:
        """取时间戳字符串（只取元数据字段）。"""
        return ""

    def version(self, event: dict[str, Any]) -> str:
        """取格式版本字段；没有就返回空字符串。"""
        return ""

    def cwd(self, event: dict[str, Any]) -> str:
        """取工作目录（内部索引用，不打印）。"""
        return ""

    def text(self, event: dict[str, Any]) -> str:
        """从已选中的事件里取正文；这里才会真的读 content。"""
        return ""

    def turn_id(self, event: dict[str, Any], index: int) -> str:
        """取一轮的稳定 ID。"""
        return ""

    def tool_names(self, event: dict[str, Any]) -> tuple[str, ...]:
        """取工具名（结构元数据，不是用户输入）。"""
        names: list[str] = []
        for obj in _walk_objects(event):
            kind = obj.get("type")
            if isinstance(kind, str) and kind in {
                "tool_use", "tool_call", "toolCall", "function_call", "functionCall"
            }:
                name = obj.get("name")
                if isinstance(name, str) and name not in names:
                    names.append(name[:60])
        return tuple(names[:8])

    def usage(self, event: dict[str, Any]) -> dict[str, Any]:
        """取 token 统计；只保留数字，避免把奇怪对象带进报告。"""
        raw = event.get("message") if isinstance(event.get("message"), dict) else None
        if raw is None and isinstance(event.get("payload"), dict):
            raw = event["payload"]
        if not isinstance(raw, dict):
            raw = event
        source = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        return {k: v for k, v in source.items() if isinstance(v, (int, float))}

    # ---- 版本门控 -----------------------------------------------------------

    def version_supported(self, version: str) -> bool:
        """主版本不在白名单里就返回 False；调用方必须 fail-closed。"""
        if not version or not self.supported_versions:
            return True
        major = str(version).split(".", 1)[0]
        return major in self.supported_versions

    # ---- 列表阶段：只拿元数据 -----------------------------------------------

    def list_sessions(
        self,
        root: Path,
        options: SessionListOptions | None = None,
    ) -> Iterator[SessionRef]:
        """列出可挖会话；这个方法的返回值里保证没有正文。"""
        opts = options or SessionListOptions()
        seen = 0
        emitted = 0
        for path in self.candidate_files(root):
            if opts.max_files is not None and seen >= opts.max_files:
                break
            seen += 1
            detection = self.detect(path)
            if detection == "no":
                continue
            meta = self._scan_file_metadata(path, root, detection, limits=opts.limits)
            if not opts.include_degraded and meta.reasons:
                continue
            yield self._make_ref(path, root, meta, detection)
            emitted += 1
            if opts.limit is not None and emitted >= opts.limit:
                return

    def locate_in_file(
        self,
        path: Path,
        root: Path,
        query: str,
        *,
        limits: ReadLimits | None = None,
        max_events: int = 200,
    ) -> SessionRef | None:
        """按 ID 在一个文件里找会话；命中就停，不做整文件全量扫描。"""
        detection = self.detect(path)
        if detection == "no":
            return None
        meta = self._scan_file_metadata(
            path,
            root,
            detection,
            limits=limits,
            target_query=query,
            max_events=max_events,
        )
        if meta is None:
            return None
        return self._make_ref(path, root, meta, detection)

    def _make_ref(self, path: Path, root: Path, meta: _FileMetadata, detection: Detection) -> SessionRef:
        """把暂存元数据变成对外的 SessionRef（依然没有正文）。"""
        try:
            stat = path.stat()
        except OSError:
            stat = None
        started, ended, duration = summarize_timestamps(meta.timestamps)
        return SessionRef(
            source=self.source,
            source_version=meta.version,
            session_id=meta.session_id,
            project_key=meta.project_key,
            cwd=meta.cwd,
            started_at=started,
            ended_at=ended,
            metrics=SessionMetrics(
                user_turns=meta.metrics.user_turns,
                assistant_turns=meta.metrics.assistant_turns,
                tool_calls=meta.metrics.tool_calls,
                file_changes=meta.metrics.file_changes,
                commits=meta.metrics.commits,
                duration_sec=duration,
            ),
            byte_size=stat.st_size if stat else 0,
            path_ref=str(path),
            root_ref=str(root),
            confidence=detection,
            degradation_reasons=tuple(dict.fromkeys(meta.reasons)),
        )

    def _scan_file_metadata(
        self,
        path: Path,
        root: Path,
        detection: Detection,
        *,
        limits: ReadLimits | None = None,
        target_query: str | None = None,
        max_events: int | None = None,
    ) -> _FileMetadata:
        """逐事件 streaming 数结构信号；正文字符串看完键名就丢，不驻留。"""
        session_id = ""
        cwd = ""
        version = ""
        timestamps: list[str] = []
        users = assistants = tools = files = commits = 0
        reasons: list[str] = []
        if detection == "maybe":
            reasons.append("detect-maybe")
        matched = target_query is None

        try:
            for event_index, event in enumerate(iter_events(path, limits, root=root)):
                if max_events is not None and event_index >= max_events:
                    break
                found_id = self.session_id(event, path)
                if found_id:
                    session_id = found_id
                    if target_query and _id_matches(found_id, target_query):
                        matched = True
                        # 命中后仍读完这段有界窗口，确保拿到 version 等元数据；
                        # max_events 保证不会为了一个 ID 扫完整份会话。
                found_cwd = self.cwd(event)
                if found_cwd:
                    cwd = found_cwd
                found_version = self.version(event)
                if found_version and not version:
                    version = str(found_version)
                stamp = self.timestamp(event)
                if stamp:
                    timestamps.append(stamp)
                role = self.role(event)
                if role == "user":
                    users += 1
                elif role == "assistant":
                    assistants += 1
                t, f, c = count_structural_signals(event)
                tools += t
                files += f
                commits += c
        except SessionImportError as exc:
            # 文件坏了/超限了也标一个名字和原因码，但 add 会拦住它，不让解析正文。
            logger.debug("跳过会话文件 path=%s reason=%s", path.name, exc.reason)
            if target_query is not None:
                return None
            return _FileMetadata(
                session_id=_fallback_session_id(path),
                cwd="",
                project_key=_friendly_project(path, root),
                version="",
                timestamps=[],
                metrics=SessionMetrics(),
                reasons=[exc.reason],
            )

        if target_query is not None and not matched:
            return None
        if not version:
            # 没写版本也是一种降级：和 schema-unknown 一样停手，不猜格式。
            reasons.append("version-missing")
        elif not self.version_supported(version):
            reasons.append("schema-unknown")
        return _FileMetadata(
            session_id=session_id or _fallback_session_id(path),
            cwd=cwd,
            project_key=_project_key(cwd, path, root),
            version=version,
            timestamps=timestamps,
            metrics=SessionMetrics(
                user_turns=users,
                assistant_turns=assistants,
                tool_calls=tools,
                file_changes=files,
                commits=commits,
            ),
            reasons=reasons,
        )

    # ---- 选中之后：才读正文 -------------------------------------------------

    def parse_turns(
        self,
        ref: SessionRef,
        start: int = 0,
        end: int | None = None,
        *,
        limits: ReadLimits | None = None,
        max_turns: int | None = None,
    ) -> list[NormalizedTurn]:
        """读取选定会话的一段对话。

        `start` / `end` 是源文件里的事件下标（不是 NormalizedTurn 的下标），
        这样即使开头有 session header 之类的非对话事件，start=2 也能取到正确轮次。
        """
        if set(ref.degradation_reasons) & BLOCKED_REASONS:
            raise SchemaUnknownError(
                f"{ref.source} 会话 {ref.session_id} 处于降级状态"
                f"（{', '.join(ref.degradation_reasons)}），已停手，不猜格式也不读可能损坏的正文。"
            )
        path = Path(ref.path_ref)
        root = Path(ref.root_ref) if ref.root_ref else None
        turns: list[NormalizedTurn] = []
        for event_index, event in enumerate(iter_events(path, limits, root=root)):
            if event_index < start:
                continue
            if end is not None and event_index >= end:
                break
            role = self.role(event)
            if role not in {"user", "assistant"}:
                continue
            # `--turn-limit` 说的是「对话轮数」，不是源文件事件数。
            if max_turns is not None and len(turns) >= max_turns:
                break
            output_index = len(turns)
            raw_text = self.text(event)
            # 关键：脱敏发生在构造 NormalizedTurn 之前，后面拿到的都是安全文本。
            clean_text, _ = redact_text(raw_text)
            provenance = {
                "source": ref.source,
                "session_id": ref.session_id,
                "path_ref": ref.path_ref,
            }
            turns.append(
                NormalizedTurn(
                    turn_id=self.turn_id(event, output_index) or f"{ref.session_id}:{output_index}",
                    index=output_index,
                    role=role,
                    timestamp=self.timestamp(event),
                    text=clean_text[:20000],
                    tool_calls=self.tool_names(event),
                    usage=self.usage(event),
                    provenance=provenance,
                )
            )
        return turns

    # ---- doctor：只输出计数和原因码 -----------------------------------------

    def doctor(
        self,
        ctx: AdapterContext,
        roots: tuple[Path, ...] | None = None,
        *,
        limits: ReadLimits | None = None,
    ) -> HealthReport:
        """体检根目录、文件头和版本；只报数字和原因码，不报任何正文。"""
        found_roots = roots if roots is not None else self.scan_roots(ctx)
        roots = tuple(str(r) for r in found_roots if r.exists())
        reasons: Counter[str] = Counter()
        files_seen = files_matched = sessions = 0
        for raw_root in roots:
            root = Path(raw_root)
            for path in self.candidate_files(root):
                files_seen += 1
                try:
                    detection = self.detect(path)
                    meta = self._scan_file_metadata(path, root, detection, limits=limits)
                except SessionImportError as exc:
                    reasons[exc.reason] += 1
                    continue
                if detection == "no":
                    reasons["unknown-schema"] += 1
                    continue
                files_matched += 1
                blocked = [r for r in meta.reasons if r in BLOCKED_REASONS]
                if blocked:
                    for reason in blocked:
                        reasons[reason] += 1
                    continue
                sessions += 1
        return HealthReport(
            source=self.source,
            roots=roots,
            files_seen=files_seen,
            files_matched=files_matched,
            sessions=sessions,
            reasons=count_reasons(list(reasons.elements())),
        )


def _walk_objects(value: Any) -> Iterator[dict[str, Any]]:
    """递归遍历字典，给 tool_names() 用。"""
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_objects(child)


def _id_matches(found: str, query: str) -> bool:
    """支持完整 ID 和够长的前缀；太短的前缀不猜。"""
    if found == query:
        return True
    return len(query) >= 8 and found.startswith(query)


def path_within_root(path: Path, root: Path) -> bool:
    """符号链接绕过根目录的一律跳过；root 本身也算在里面。"""
    try:
        resolved_path = path.resolve()
        resolved_root = root.resolve()
    except OSError:
        return False
    return resolved_path == resolved_root or resolved_root in resolved_path.parents


def sorted_candidates(paths: Iterator[Path] | list[Path]) -> list[Path]:
    """按 mtime 从新到旧排；`--limit N` 才能真的取最新 N 条。"""
    def mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    return sorted(paths, key=mtime, reverse=True)


def filename_matches(path: Path, query: str) -> bool:
    """先用文件名粗过滤，减少按 ID 定位时要打开的文件数。"""
    stem = path.name
    for suffix in (".jsonl.zst", ".jsonl"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return _id_matches(stem, query) or query in stem


def _fallback_session_id(path: Path) -> str:
    """文件名兜底：去掉 `.jsonl.zst` / `.jsonl` 后缀。"""
    name = path.name
    for suffix in (".jsonl.zst", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _friendly_project(path: Path, root: Path) -> str:
    """从父目录名做一个不带用户名的项目标签。"""
    parent = path.parent.name
    if parent in {root.name, ""}:
        parent = path.name
    parts = [p for p in parent.replace("--", "-").split("-") if p]
    if len(parts) >= 2 and parts[0] in {"Users", "home"}:
        # 编码目录通常长这样：-Users-wumu2-Desktop-AI-BenchMine；用户名不能出现在列表里。
        parts = parts[2:]
    return "-".join(parts[-4:]) or "unknown"


def _project_key(cwd: str, path: Path, root: Path) -> str:
    """优先用 cwd 的最后几段，拿不到就用父目录名；绝不显示用户名。"""
    if cwd:
        cleaned = cwd.rstrip("/\\")
        parts = [p for p in cleaned.replace("\\", "/").split("/") if p and p not in {".", ".."}]
        # 典型 home 路径是 Users/<用户名>/... 或 home/<用户名>/...，前两段丢掉。
        if len(parts) >= 2 and parts[0] in {"Users", "home"}:
            parts = parts[2:]
        if parts:
            return "/".join(parts[-2:])
    return _friendly_project(path, root)


def _first_events(path: Path, count: int = 12, *, limits: ReadLimits | None = None) -> list[dict[str, Any]]:
    """detect() 只看开头几行，避免为了判断文件类型把整个文件读完。"""
    events: list[dict[str, Any]] = []
    for event in iter_events(path, limits or DEFAULT_LIMITS):
        events.append(event)
        if len(events) >= count:
            break
    return events


def has_keys(event: dict[str, Any], *keys: str) -> bool:
    """判断顶层 key 是否都在；detect() 只看 key，不看 value。"""
    return all(key in event for key in keys)


def text_from_content(event: dict[str, Any], holder_keys: tuple[str, ...]) -> str:
    """从常见 message/payload.content 结构里取 text 字段。"""
    for key in holder_keys:
        holder = event.get(key)
        if isinstance(holder, dict):
            found = collect_text(holder, keys=("text",))
            if found:
                return found
            content = holder.get("content")
            if isinstance(content, str):
                return content
    return collect_text(event, keys=("text",))
