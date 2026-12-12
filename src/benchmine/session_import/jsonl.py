"""读取 JSONL / JSONL.zst 的公共小工具。

设计取舍：
我们没有写一个「看见 *.jsonl 就硬解析」的通用扫描器。这里只负责把一行 JSON 变成字典，
以及从字典里数一些**结构信号**（有没有工具调用、有没有改文件/提交的痕迹）。
所有 `content` / `message` / `text` 的文字只会被当成字符串短暂读进来，
数完键就丢掉；列表阶段不会把它们放进 SessionRef，也不会打印出来。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import contextmanager
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from benchmine.session_import.errors import NeedsZstdError, ParsePartialError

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


def iter_events(path: Path) -> Iterator[dict[str, Any]]:
    """逐行产出 JSON 对象；`.jsonl.zst` 会按需解压。"""
    with _event_lines(path) as lines:
        for line_no, line in enumerate(lines, start=1):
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
def _event_lines(path: Path) -> Iterator[Iterator[bytes]]:
    """把普通文件和 zstd 流统一成可 `with` 的字节行迭代器。"""
    if path.name.endswith(".zst"):
        generator = _iter_zstd_lines(path)
        try:
            yield generator
        finally:
            generator.close()
        return
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise ParsePartialError(f"打不开会话文件 {path.name}: {exc}") from exc
    with handle:
        yield handle


def _iter_zstd_lines(path: Path) -> Iterator[bytes]:
    """解压 .zst：优先用 Python 包，没装就用系统 zstd 命令。"""
    try:
        import zstandard  # type: ignore[import-not-found]
    except ImportError:
        zstandard = None
    if zstandard is not None:
        try:
            with path.open("rb") as raw:
                with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                    yield from reader
            return
        except (OSError, RuntimeError, ValueError) as exc:  # 坏包继续尝试 CLI
            last_error: Exception = exc
    else:
        last_error = RuntimeError("zstandard 包未安装")

    binary = shutil.which("zstd")
    if not binary:
        raise NeedsZstdError(
            f"需要解压 {path.name}，但本机既没有 zstandard Python 包，也没有 zstd 命令"
        ) from last_error
    proc = subprocess.Popen(  # noqa: S603 - 固定命令 + 路径参数，没有 shell
        [binary, "-dc", "--stdout", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        yield from proc.stdout
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read() if proc.stderr else b""
        code = proc.wait(timeout=10)
        if code != 0:
            raise ParsePartialError(
                f"zstd 解压 {path.name} 失败：{stderr.decode('utf-8', 'replace')[:200]}"
            )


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
    return dict(Counter(reasons))
