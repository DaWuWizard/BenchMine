"""会话导入模块统一使用的异常。"""


class SessionImportError(RuntimeError):
    """基线异常：带一个给 CLI 显示用的原因码。"""

    reason = "session-import-error"

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        if reason:
            self.reason = reason


class SchemaUnknownError(SessionImportError):
    """遇到没见过的格式版本：宁可停手，也不猜字段。"""

    reason = "schema-unknown"


class NeedsZstdError(SessionImportError):
    """Codex 的 .zst 文件需要 zstd 解码器。"""

    reason = "needs-zstd"


class ParsePartialError(SessionImportError):
    """文件里有些行坏了；列表可以降级展示，但解析正文要停手。"""

    reason = "parse-partial"


class TooLargeError(SessionImportError):
    """文件、解压后总量或单行超过安全上限；标 too-large 并跳过。"""

    reason = "too-large"
