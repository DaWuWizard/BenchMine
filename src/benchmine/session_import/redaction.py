"""把对话正文交给本机模型之前做的脱敏。

给新手的说明：
真实对话里既可能夹着密钥、JWT、私钥、Cookie 和 URL 凭据，也可能夹着我们
**必须保留**的东西：相对路径、API 路由、git 提交号、sha256、代码赋值。
所以这里的规则分两类：
  1. 有明确证据（键名、前缀、格式）时宁可多脱敏；
  2. 只像普通代码/文档时原样保留，避免把挖题要用的上下文抹掉。

替换时只留下占位符和计数；被替换的内容既不写日志，也不进报告。
"""

from __future__ import annotations

import getpass
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

# 键名允许前后缀和引号：MY_SECRET_TOKEN、"password"、aws_secret_access_key 都要认出来。
_SECRET_CORE = (
    r"api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|id[_-]?token|"
    r"secret|password|passwd|pwd|token|authorization"
)
_KEY_PATTERN = rf"[\"']?[A-Za-z0-9_]*(?:{_SECRET_CORE})[A-Za-z0-9_]*[\"']?"
# 任何 PRIVATE KEY BLOCK（RSA / OPENSSH / PGP ...）都要整块抹掉；缺 END 也抹到末尾。
_PRIVATE_KEY_BEGIN = r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
_PRIVATE_KEY_END = r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
_PRIVATE_KEY = re.compile(rf"{_PRIVATE_KEY_BEGIN}[\s\S]*(?:{_PRIVATE_KEY_END}|$)")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]{0,})?\b")
_GOOGLE_KEY = re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")
_AUTH_BEARER = re.compile(r"(?i)\b(Authorization\s*[:=]\s*Bearer\s+)([^\s,;'\"`<>]{4,500})")
_BARE_BEARER = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._~+/=-]{6,500})")
_AUTH_BASIC = re.compile(r"(?i)\b(Authorization\s*[:=]\s*Basic\s+)([A-Za-z0-9+/=]{8,500})")
_COOKIE = re.compile(r"(?i)\b(Cookie|Set-Cookie)(\s*:\s*)([^\r\n]{1,500})")
_SLACK_WEBHOOK = re.compile(r"https://hooks\.slack\.com/services/[^\s<>\"'`]+", re.IGNORECASE)
# 连接串的 scheme 不止 http(s)：postgres/mysql/amqp/redis/mongodb 等都要认。
_URL_CREDENTIAL = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^\s/@:]+):([^\s/@]+)@")
# redis://:pw@host 这种空用户名连接串，原来的 user:pw@ 规则抓不到。
_URL_EMPTY_USER = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)(:)([^\s/@]+)@")
_URL = re.compile(r"\bhttps?://[^\s<>\"'`]+", re.IGNORECASE)
# 普通 ?key=value 只换值，不整条抹 URL；key 本身仍按敏感参数名处理。
_SENSITIVE_QUERY_PARAM = re.compile(
    r"(?i)([?&](?:token|access_token|api[_-]?key|key|secret|password|sig)=)([^&#\s]*)"
)
_CURL_USER = re.compile(r"(?i)\b(curl\s+[^\n]*?\s?-u(?:ser)?\s+)([^\s'\"]+)")
_MYSQL_PASSWORD = re.compile(r"(?i)\b((?:mysql|mysqldump)(?:\s+[^\n]*?)?\s+-p)([^\s]+)")
_NETRC = re.compile(r"(?im)\b(login\s+)(\S+)(\s+password\s+)(\S+)")
_ASSIGNED_QUOTED = re.compile(
    rf"(?P<key>{_KEY_PATTERN})(?P<sep>\s*[:=]\s*)(?P<q>[\"'])(?P<value>[^\"'\r\n]{{1,200}})(?P=q)",
    re.IGNORECASE,
)
_ASSIGNED_BARE = re.compile(
    rf"(?P<key>{_KEY_PATTERN})(?P<sep>\s*[:=]\s*)(?P<value>[^\s,;'\"`<>(){{}}]{{1,200}})",
    re.IGNORECASE,
)
_BARE_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# 只处理「系统目录白名单」或含当前用户名的绝对路径；不要碰 /api/users、/v1/chat/completions。
_USERNAME = re.escape(getpass.getuser() or os.environ.get("USER") or os.environ.get("USERNAME") or "")
_PATH_SYSTEM_ROOTS = r"(?:Users|home|root|etc|mnt|var|opt|private|tmp|Volumes)"
_PATH_SEGMENT = r"[^\s<>\"'`(),;]+"
_PATH = re.compile(
    rf"(?<![\w/])(?:"
    rf'/{_PATH_SYSTEM_ROOTS}(?:/{_PATH_SEGMENT})*'
    + (rf'|/{_USERNAME}(?:/{_PATH_SEGMENT})*' if _USERNAME else "")
    + rf'|~/{_PATH_SEGMENT}'
    + rf'|[A-Za-z]:\\(?:{_PATH_SEGMENT}\\?)*'
    + rf'|\\\\[^\s\\/]+(?:\\[^\s\\/]+)+'
    + r")"
)
_LONG_HEX = re.compile(r"(?<![\w])[0-9a-fA-F]{32,}(?![\w])")
_HASH_CONTEXT = re.compile(r"(?i)commit|sha|hash|md5|digest|checksum")

# 这些值明显是代码在取配置，不是秘密本身；抹掉会把题目上下文弄坏。
_CODE_VALUE = re.compile(
    r"(?i)^(?:none|null|true|false|getpass|os\.|env\.|environ|self\.|config\.|settings\.|process\.env)"
)
_KNOWN_PREFIXES = (
    "sk-", "sk_live_", "sk_test_", "rk_live_", "rk_test_", "pk_live_", "pk_test_",
    "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "akia", "xox", "aza", "eyj",
    "bearer ", "basic ",
)
_TYPE_NAMES = re.compile(
    r"(?i)^(?:str|int|bool|float|bytes|bytearray|dict|list|tuple|set|frozenset|complex|object|"
    r"any|optional|union|literal|callable|none|true|false)(?:\[[^\]]*\])?$"
)
_DOTTED_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")


@dataclass
class RedactionReport:
    """各类隐私被替换了几次（不保存原文）。"""

    counts: dict[str, int] = field(default_factory=dict)

    def merged(self, other: "RedactionReport") -> "RedactionReport":
        """把多轮对话的计数合并，方便汇总报告。"""
        merged = Counter(self.counts)
        merged.update(other.counts)
        return RedactionReport(dict(merged))


def _is_password_key(key: str) -> bool:
    """password / pwd / passwd 这类键名即使值很短也要挡。"""
    lowered = key.lower()
    return "password" in lowered or "passwd" in lowered or lowered.endswith("pwd")


def _looks_like_secret(
    key: str,
    value: str,
    sep: str = "=",
    *,
    quoted: bool = False,
    followed_by: str = "",
) -> bool:
    """判断赋值右侧到底像不像秘密，避免把普通句子/代码赋值抹掉。"""
    text = value.strip()
    if not text or text.startswith("[REDACTED"):
        return False
    # 类型名、点分标识符、紧跟 ( 或 [ 的写法都是代码，不是秘密字面量。
    if (_TYPE_NAMES.match(text) or _DOTTED_IDENTIFIER.match(text)
            or text.endswith("[") or followed_by in {"(", "["}):
        return False
    # `password = getpass.getpass()`、None、os.environ.get(...) 都是代码，不是秘密值。
    if "(" in text or ")" in text or _CODE_VALUE.match(text):
        return False
    lowered = text.lower()
    if any(lowered.startswith(prefix) for prefix in _KNOWN_PREFIXES):
        return True
    has_digit = bool(re.search(r"\d", text))
    has_letter = bool(re.search(r"[A-Za-z]", text))
    secret_like = (len(text) >= 6 and has_digit and has_letter) or (
        len(text) >= 8
        and (
            bool(re.search(r"[^A-Za-z0-9]", text))
            or (bool(re.search(r"[A-Z]", text)) and bool(re.search(r"[a-z]", text)))
        )
    )
    if _is_password_key(key):
        # 短值规则只对 `=` 或引号内字面量生效；`password: required field` 要保留。
        if quoted or sep.strip() == "=":
            return bool(re.search(r"\S", text))
        return secret_like
    # token: validation 这种纯字母普通词不抹；长度够且像随机串才抹。
    return secret_like


def redact_text(text: str) -> tuple[str, RedactionReport]:
    """返回脱敏后的文本和替换计数。"""
    counts: Counter[str] = Counter()

    def bump(kind: str, amount: int = 1) -> None:
        """只记正数，避免报告里出现一堆 0 计数。"""
        if amount:
            counts[kind] += amount

    def counted(kind: str, placeholder: str) -> Callable[[re.Match[str]], str]:
        """生成一个「计数 + 换成占位符」的小函数。"""
        def replace(_match: re.Match[str]) -> str:
            counts[kind] += 1
            return placeholder

        return replace

    cleaned = text or ""

    # 1) 整块（或缺结尾）的私钥、带固定前缀的 token 先处理。
    cleaned = _PRIVATE_KEY.sub(counted("private_key", "[REDACTED_PRIVATE_KEY]"), cleaned)
    cleaned = _JWT.sub(counted("jwt", "[REDACTED_JWT]"), cleaned)
    cleaned = _GOOGLE_KEY.sub(counted("google_key", "[REDACTED_GOOGLE_KEY]"), cleaned)
    cleaned = _BARE_SECRET.sub(counted("secret", "[REDACTED_SECRET]"), cleaned)

    # 2) Bearer / Cookie / Slack webhook 这类有明确前缀的会话凭据。
    auth_count = len(_AUTH_BEARER.findall(cleaned))
    if auth_count:
        counts["bearer"] += auth_count
    cleaned = _AUTH_BEARER.sub(lambda m: f"{m.group(1)}[REDACTED_BEARER]", cleaned)
    bare_count = len(_BARE_BEARER.findall(cleaned))
    if bare_count:
        counts["bearer"] += bare_count
    cleaned = _BARE_BEARER.sub(lambda m: f"{m.group(1)}[REDACTED_BEARER]", cleaned)
    basic_count = len(_AUTH_BASIC.findall(cleaned))
    if basic_count:
        counts["bearer"] += basic_count
    cleaned = _AUTH_BASIC.sub(lambda m: f"{m.group(1)}[REDACTED_BASIC]", cleaned)
    cookie_count = len(_COOKIE.findall(cleaned))
    if cookie_count:
        counts["cookie"] += cookie_count
    cleaned = _COOKIE.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED_COOKIE]", cleaned)
    cleaned = _SLACK_WEBHOOK.sub(counted("webhook", "[REDACTED_WEBHOOK]"), cleaned)
    cleaned = _NETRC.sub(
        lambda m: f"{m.group(1)}[REDACTED_CREDENTIAL]{m.group(3)}[REDACTED_SECRET]",
        cleaned,
    )
    bump("credential", len(_NETRC.findall(text or "")))
    cleaned = _CURL_USER.sub(lambda m: f"{m.group(1)}[REDACTED_CREDENTIAL]", cleaned)
    bump("credential", len(_CURL_USER.findall(text or "")))
    cleaned = _MYSQL_PASSWORD.sub(lambda m: f"{m.group(1)}[REDACTED_SECRET]", cleaned)
    bump("secret", len(_MYSQL_PASSWORD.findall(text or "")))

    # 3) URL：只在带 user:pw@ 或 token/key/secret 查询参数时才整条抹掉。
    credential_count = len(_URL_CREDENTIAL.findall(cleaned))
    if credential_count:
        counts["credential"] += credential_count
    cleaned = _URL_CREDENTIAL.sub(lambda m: f"{m.group(1)}[REDACTED_CREDENTIAL]@", cleaned)
    cleaned = _URL_EMPTY_USER.sub(lambda m: f"{m.group(1)}[REDACTED_CREDENTIAL]@", cleaned)
    bump("credential", len(_URL_EMPTY_USER.findall(text or "")))

    def _url_replace(match: re.Match[str]) -> str:
        url = match.group(0)
        if "[REDACTED_CREDENTIAL]" in url:
            counts["url"] += 1
            return "[REDACTED_CREDENTIAL]@[REDACTED_URL]"
        # 只换敏感查询参数的值：?q=hello 这类普通参数要保留。
        replaced, changed = _SENSITIVE_QUERY_PARAM.subn(
            lambda m: f"{m.group(1)}[REDACTED_PARAM]",
            url,
        )
        if changed:
            counts["url_param"] += changed
        return replaced

    cleaned = _URL.sub(_url_replace, cleaned)

    # 4) 键值对：键名允许前后缀和引号，值要「像秘密」才抹。
    current = cleaned

    def _assigned(match: re.Match[str], quote: str = "", *, quoted: bool = False) -> str:
        key, sep, value = match.group("key"), match.group("sep"), match.group("value")
        followed_by = current[match.end() : match.end() + 1]
        if not _looks_like_secret(key, value, sep, quoted=quoted, followed_by=followed_by):
            return match.group(0)
        counts["secret"] += 1
        return f"{key}{sep}{quote}[REDACTED_SECRET]{quote}"

    cleaned = _ASSIGNED_QUOTED.sub(
        lambda m: _assigned(m, m.group("q"), quoted=True),
        cleaned,
    )
    current = cleaned
    cleaned = _ASSIGNED_BARE.sub(lambda m: _assigned(m), cleaned)

    cleaned = _EMAIL.sub(counted("email", "[REDACTED_EMAIL]"), cleaned)
    cleaned = _PATH.sub(counted("path", "[REDACTED_PATH]"), cleaned)

    # 5) 长 hex：40/64 位本身放行；commit/sha/hash 附近也放行，只抹无上下文的随机长串。
    def _hex_replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if len(token) in {40, 64}:
            return token
        start, end = match.span()
        if _HASH_CONTEXT.search(cleaned[max(0, start - 80) : min(len(cleaned), end + 80)]):
            return token
        counts["hex"] += 1
        return "[REDACTED_HEX]"

    cleaned = _LONG_HEX.sub(_hex_replace, cleaned)
    return cleaned, RedactionReport(dict(counts))
