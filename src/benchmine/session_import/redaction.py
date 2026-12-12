"""把对话正文交给本机模型之前做的脱敏。

为什么单独写一个模块：
脱敏不是「顺手 replace 一下」就够了。密钥、邮箱、URL 和绝对路径长得都不一样，
漏掉任何一类都可能把本机隐私带进题目草稿。这里把所有替换集中在一处，
以后加规则只改这里，并且测试只需要盯着这一个函数。

注意：这里只改文本，不联网、不写文件。计数只用于 `report` 显示，不记录被替换的内容。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# 先替换「字段名 = 值」这种带上下文的密钥，再替换裸 token，避免把字段名也吃掉。
_ASSIGNED_SECRET = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|token|secret|password|passwd|authorization|bearer)"
    r"(\s*[:=]\s*)([\"']?)([A-Za-z0-9_\-./+=]{8,})([\"']?)"
)
_BARE_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL = re.compile(r"\bhttps?://[^\s<>\"'`]+", re.IGNORECASE)
# 只处理明显的绝对路径（含 home、Windows 盘符或 `~`），保留 `src/foo.py` 这种相对路径。
_PATH = re.compile(
    r"(?<![\w/])(?:/(?:Users|home|private|tmp|var|opt|Volumes)/[^\s<>\"'`(),;]+"
    r"|~/[^\s<>\"'`(),;]+"
    r"|[A-Za-z]:\\?[^\s<>\"'`(),;]+)"
)


@dataclass
class RedactionReport:
    """各类隐私被替换了几次（不保存原文）。"""

    counts: dict[str, int] = field(default_factory=dict)

    def merged(self, other: "RedactionReport") -> "RedactionReport":
        """把多轮对话的计数合并，方便汇总报告。"""
        merged = Counter(self.counts)
        merged.update(other.counts)
        return RedactionReport(dict(merged))


def redact_text(text: str) -> tuple[str, RedactionReport]:
    """返回脱敏后的文本和替换计数。"""
    counts: Counter[str] = Counter()

    def _assigned(match: re.Match[str]) -> str:
        # 保留 key 名，只把 value 换掉；这样模型还能看出「这里原来有个密钥」。
        counts["secret"] += 1
        quote_before = match.group(3)
        quote_after = match.group(5)
        return f"{match.group(1)}{match.group(2)}{quote_before}[REDACTED_SECRET]{quote_after}"

    def _simple(kind: str, placeholder: str):
        def replace(match: re.Match[str]) -> str:
            counts[kind] += 1
            return placeholder

        return replace

    cleaned = _ASSIGNED_SECRET.sub(_assigned, text or "")
    cleaned = _BARE_SECRET.sub(_simple("secret", "[REDACTED_SECRET]"), cleaned)
    cleaned = _EMAIL.sub(_simple("email", "[REDACTED_EMAIL]"), cleaned)
    cleaned = _URL.sub(_simple("url", "[REDACTED_URL]"), cleaned)
    cleaned = _PATH.sub(_simple("path", "[REDACTED_PATH]"), cleaned)
    return cleaned, RedactionReport(dict(counts))
