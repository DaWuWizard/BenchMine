"""把对话正文交给本机模型之前做的脱敏。

给新手的说明：
真实对话里可能夹着密钥、JWT、私钥、带特殊字符的密码和本机绝对路径。
只挡 `api_key=...` 这种老写法不够，所以这里把常见形态集中处理。
替换时只留下占位符和计数；被替换的内容既不写日志，也不进报告。

顺序很重要：先处理整块私钥和带前缀的 token，再处理通用字段赋值，
最后才处理 URL / 路径 / 长 hex，避免一个秘密被切成几段后漏掉。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

_SECRET_KEY_WORDS = (
    r"api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|id[_-]?token|"
    r"token|secret|password|passwd|pwd|authorization"
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"
    r"[\s\S]*?-----END (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"
)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]{0,})?\b")
_GOOGLE_KEY = re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")
_BEARER = re.compile(r"(?i)\b(Authorization\s*:\s*Bearer\s+)([^\s,;'\"`<>]{1,500})")
_URL_CREDENTIAL = re.compile(r"(?i)\b(https?://)([^\s/@:]+):([^\s/@]+)@")
# 带引号的密码允许空格和 ! # @ 等符号，且不允许跨过另一个引号。
_QUOTED_ASSIGNED_SECRET = re.compile(
    rf"\b({_SECRET_KEY_WORDS})\b(\s*[:=]\s*)(?P<q>[\"'])([^\"']{{1,200}})(?P=q)",
    re.IGNORECASE,
)
# 不带引号的值允许 ! # @ $ % 等，遇到空白/逗号/分号就停，避免吃掉整句话。
_ASSIGNED_SECRET = re.compile(
    rf"\b({_SECRET_KEY_WORDS})\b(\s*[:=]\s*)(?!\[REDACTED)([^\s,;'\"`]{{8,200}})",
    re.IGNORECASE,
)
_BARE_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL = re.compile(r"\bhttps?://[^\s<>\"'`]+", re.IGNORECASE)
# 任何以 / 开头的多段绝对路径都要脱敏；/etc /root /mnt 这类常见根即使只有一段也算。
_PATH = re.compile(
    r"(?<![\w/])("
    r"/(?:Users|home|root|etc|mnt|private|tmp|var|opt|Volumes)(?:/[^\s<>\"'`(),;]+)*"
    r"|~/[^\s<>\"'`(),;]+"
    r"|/[^\s<>\"'`(),;]+/[^\s<>\"'`(),;]+"
    r")"
)
_LONG_HEX = re.compile(r"(?<![\w])[0-9a-fA-F]{32,}(?![\w])")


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

    def counted(kind: str, placeholder: str) -> Callable[[re.Match[str]], str]:
        """生成一个「计数 + 换成占位符」的小函数。"""
        def replace(_match: re.Match[str]) -> str:
            counts[kind] += 1
            return placeholder

        return replace

    cleaned = _PRIVATE_KEY.sub(counted("private_key", "[REDACTED_PRIVATE_KEY]"), text or "")
    cleaned = _JWT.sub(counted("jwt", "[REDACTED_JWT]"), cleaned)
    cleaned = _GOOGLE_KEY.sub(counted("google_key", "[REDACTED_GOOGLE_KEY]"), cleaned)
    bearer_count = len(_BEARER.findall(text or ""))
    if bearer_count:
        counts["bearer"] += bearer_count
    cleaned = _BEARER.sub(lambda m: f"{m.group(1)}[REDACTED_BEARER]", cleaned)
    credential_count = len(_URL_CREDENTIAL.findall(text or ""))
    if credential_count:
        counts["credential"] += credential_count
    cleaned = _URL_CREDENTIAL.sub(lambda m: f"{m.group(1)}[REDACTED_CREDENTIAL]@", cleaned)

    def _quoted(match: re.Match[str]) -> str:
        counts["secret"] += 1
        return f"{match.group(1)}{match.group(2)}[REDACTED_SECRET]"

    def _assigned(match: re.Match[str]) -> str:
        counts["secret"] += 1
        return f"{match.group(1)}{match.group(2)}[REDACTED_SECRET]"

    cleaned = _QUOTED_ASSIGNED_SECRET.sub(_quoted, cleaned)
    cleaned = _ASSIGNED_SECRET.sub(_assigned, cleaned)
    cleaned = _BARE_SECRET.sub(counted("secret", "[REDACTED_SECRET]"), cleaned)
    cleaned = _EMAIL.sub(counted("email", "[REDACTED_EMAIL]"), cleaned)
    def _url_replace(match: re.Match[str]) -> str:
        counts["url"] += 1
        # URL 里刚标过「账号:密码@」时保留这个标记，方便报告里区分是哪一类隐私。
        if "[REDACTED_CREDENTIAL]" in match.group(0):
            return "[REDACTED_CREDENTIAL]@[REDACTED_URL]"
        return "[REDACTED_URL]"

    cleaned = _URL.sub(_url_replace, cleaned)
    cleaned = _PATH.sub(counted("path", "[REDACTED_PATH]"), cleaned)
    cleaned = _LONG_HEX.sub(counted("hex", "[REDACTED_HEX]"), cleaned)
    return cleaned, RedactionReport(dict(counts))
