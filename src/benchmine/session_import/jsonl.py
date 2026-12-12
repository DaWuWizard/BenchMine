"""读取 JSONL / JSONL.zst 的公共小工具。

设计取舍：
我们没有写一个「看见 *.jsonl 就硬解析」的通用扫描器。这里只负责把一行 JSON 变成字典，
以及从字典里数一些**结构信号**（有没有工具调用、有没有改文件/提交的痕迹）。
所有 `content` / `message` / `text` 的文字只会被当成字符串短暂读进来，
数完键就丢掉；列表阶段不会把它们放进 SessionRef，也不会打印出来。

安全上限：会话文件可能特别大，zstd 解压后还可能更大。这里 streaming 计数，
超过 `ReadLimits` 就抛 `too-large`，不把整个文件读进内存，也不继续解析。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from benchmine.session_import.errors import (
    NeedsZstdError,
    ParsePartialError,
    TooLargeError,
)

# 只认这些「工具调用」结构名；工具结果不算，避免一次调用被数两遍。
TOOL_CALL_TYPES = {
    "tool_use",
    "tool_call",
    "toolCall",
    "function_call",
    "functionCall",
    "command_execution",
}
# 只数键名，不读值。出现这些键说明这一条事件带着改文件的证据。
FILE_KEYS = {
    "changed_files",
    "file_changes",
    "file_path",
    "filePath",
    "files_modified",
    "patch",
    "patch_text",
    "unified_diff",
}
COMMIT_KEYS = {"commit", "commits", "commit_hash", "git_commit"}

# 默认值故意留得比真实对话大，但一定有界；测试可以传更小的 ReadLimits。
DEFAULT_MAX_FILE_BYTES = 128 * 1024 * 1024
DEFAULT_MAX_DECOMPRESSED_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES = 8 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True)
class ReadLimits:
    """会话读取的三道保险：压缩文件大小、解压后总量、单行长度。"""

    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_decompressed_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES


DEFAULT_LIMITS = ReadLimits()


def _within_root(path: Path, root: Path) -> bool:
    """打开前再查一次：path 的解析结果必须仍在 root 内。"""
    try:
        resolved_path = path.resolve()
        resolved_root = root.resolve()
    except OSError:
        return False
    return resolved_path == resolved_root or resolved_root in resolved_path.parents


def iter_events(
    path: Path,
    limits: ReadLimits | None = None,
    *,
    root: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """逐行产出 JSON 对象；`.jsonl.zst` 会按需解压，全程流式且有上限。

    给了 `root` 就再 resolve 校验一次路径确实在根目录内，防止符号链接绕过边界。
    """
    limits = limits or DEFAULT_LIMITS
    if root is not None and not _within_root(path, root):
        raise ParsePartialError(f"会话文件路径 {path.name} 不在扫描根目录内，已跳过")
    try:
        if path.stat().st_size > limits.max_file_bytes:
            raise TooLargeError(
                f"{path.name} 文件超过 {limits.max_file_bytes} 字节上限，已跳过"
            )
    except OSError as exc:
        raise ParsePartialError(f"打不开会话文件 {path.name}: {type(exc).__name__}") from exc

    with _binary_stream(path, limits) as stream:
        for line_no, line in enumerate(_iter_limited_lines(stream, limits, path.name), start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ParsePartialError(f"{path.name} 第 {line_no} 行不是合法 JSON") from exc
            if not isinstance(event, dict):
                raise ParsePartialError(f"{path.name} 第 {line_no} 行不是 JSON 对象")
            yield event


@contextmanager
def _binary_stream(path: Path, limits: ReadLimits) -> Iterator[Any]:
    """把普通文件和 zstd 解压流统一成一个支持 read() 的对象。"""
    if path.name.endswith(".zst"):
        with _zstd_stream(path, limits) as stream:
            yield stream
        return
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise ParsePartialError(f"打不开会话文件 {path.name}: {type(exc).__name__}") from exc
    with handle:
        yield handle


@contextmanager
def _zstd_stream(path: Path, limits: ReadLimits) -> Iterator[Any]:
    """解压 .zst：优先 Python 包，没装就用系统 zstd；两条路都有同样上限。"""
    try:
        import zstandard  # type: ignore[import-not-found]
    except ImportError:
        zstandard = None
    if zstandard is not None:
        # 只包裹「创建解压流」；消费方抛出的 ParsePartialError / TooLargeError
        # 必须原样向上传递，不能被误报成「解压失败」。
        try:
            handle = path.open("rb")
            reader = zstandard.ZstdDecompressor().stream_reader(handle)
        except Exception as exc:
            raise ParsePartialError(
                f"初始化 zstd 解压 {path.name} 失败（{type(exc).__name__}）"
            ) from exc
        try:
            yield reader
        finally:
            reader.close()
            handle.close()
        return

    binary = shutil.which("zstd")
    if not binary:
        raise NeedsZstdError(
            f"需要解压 {path.name}，但本机既没有 zstandard Python 包，也没有 zstd 命令"
        )
    proc = subprocess.Popen(  # noqa: S603 - 固定命令 + 路径参数，没有 shell
        [binary, "-dc", "--stdout", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout = proc.stdout
    assert stdout is not None
    try:
        yield stdout
    except BaseException:
        # 超限时提前退出：先把子进程停掉，避免它继续往管道里写。
        if proc.poll() is None:
            proc.kill()
        stdout.close()
        proc.wait(timeout=10)
        raise
    else:
        stderr = proc.stderr.read() if proc.stderr else b""
        code = proc.wait(timeout=10)
        stdout.close()
        if code != 0:
            # 只记退出码和固定长度的原因摘要，不把可能含正文的 stderr 原样打出去。
            raise ParsePartialError(f"zstd 解压 {path.name} 失败（退出码 {code}）")


def _iter_limited_lines(stream: Any, limits: ReadLimits, label: str) -> Iterator[bytes]:
    """分块读字节，边读边数；单行或总量超限立刻停。

    用 `search_from` 记住上次查到哪儿，避免每来一块都从头重扫缓冲区。
    """
    total = 0
    buffer = bytearray()
    line_start = 0
    search_from = 0
    while True:
        try:
            chunk = stream.read(_CHUNK_BYTES)
        except TooLargeError:
            raise
        except Exception as exc:  # 解压流读坏了，只记异常类型
            raise ParsePartialError(f"读取 {label} 失败（{type(exc).__name__}）") from exc
        if not chunk:
            break
        total += len(chunk)
        if total > limits.max_decompressed_bytes:
            raise TooLargeError(
                f"{label} 解压后超过 {limits.max_decompressed_bytes} 字节上限，已跳过"
            )
        buffer.extend(chunk)
        # 还没遇到换行且已经超长：立刻停，不等整块读完或下一次换行。
        if len(buffer) - line_start > limits.max_line_bytes:
            # 这一块里若有换行，先看换行前的那一行是否也超限。
            newline = buffer.find(b"\n", search_from)
            if newline < 0:
                raise TooLargeError(f"{label} 单行超过 {limits.max_line_bytes} 字节上限，已跳过")
        while True:
            newline = buffer.find(b"\n", search_from)
            if newline < 0:
                search_from = len(buffer)
                break
            if newline + 1 - line_start > limits.max_line_bytes:
                raise TooLargeError(f"{label} 单行超过 {limits.max_line_bytes} 字节上限，已跳过")
            # 只复制这一行，不 bytes() 整个缓冲区。
            yield bytes(buffer[line_start : newline + 1])
            del buffer[: newline + 1]
            search_from = 0
            line_start = 0
            if len(buffer) > limits.max_line_bytes:
                raise TooLargeError(f"{label} 单行超过 {limits.max_line_bytes} 字节上限，已跳过")
    if buffer:
        if len(buffer) > limits.max_line_bytes:
            raise TooLargeError(f"{label} 单行超过 {limits.max_line_bytes} 字节上限，已跳过")
        yield bytes(buffer)


def iter_objects(value: Any) -> Iterator[dict[str, Any]]:
    """递归遍历 JSON 里的所有字典（只看结构，不碰字符串内容）。"""
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from iter_objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_objects(child)


def count_structural_signals(event: dict[str, Any]) -> tuple[int, int, int]:
    """返回一个事件里的 (工具调用数, 改文件数, 提交数)。"""
    tools = files = commits = 0
    for obj in iter_objects(event):
        kind = obj.get("type")
        # 有的工具结果会把 type 写成对象/列表；它不是结构签名，跳过即可。
        if isinstance(kind, str) and kind in TOOL_CALL_TYPES:
            tools += 1
        if FILE_KEYS.intersection(obj):
            files += 1
        if COMMIT_KEYS.intersection(obj):
            commits += 1
    return tools, files, commits


def collect_text(value: Any, *, keys: tuple[str, ...] = ("text",)) -> str:
    """从事件里收集正文片段；只取指定键的字符串，不把工具参数算进正文。"""
    pieces: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in keys and isinstance(child, str):
                    pieces.append(child)
                else:
                    walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    return "\n".join(pieces).strip()


def parse_timestamp(value: Any) -> datetime | None:
    """把常见 ISO 时间字符串转成 UTC 时间；坏值返回 None，不抛异常。"""
    if not isinstance(value, str) or len(value) < 10:
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def summarize_timestamps(values: list[str]) -> tuple[str, str, int]:
    """给出开始、结束和时长（秒）；时间缺失时不猜，留空字符串。"""
    parsed = [p for p in (parse_timestamp(v) for v in values) if p is not None]
    if not parsed:
        return "", "", 0
    first, last = min(parsed), max(parsed)
    return first.isoformat(), last.isoformat(), max(0, int((last - first).total_seconds()))


def count_reasons(reasons: list[str]) -> dict[str, int]:
    """把原因码列表变成计数，给 doctor 输出用。"""
    from collections import Counter

    return dict(Counter(reasons))
