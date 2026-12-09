"""示例验收测试：模型改完代码后才被注入隔离副本，用来判断改动是否真的满足需求。

写法要点（给想出题的人）：
- 只测「需求里写明的行为」，不要测实现细节（函数内部怎么写的不该管）；
- 边界情况一定要测（0、负数、None、刚好等于上限）；
- 用 pytest 的普通 assert，不要依赖网络或外部服务。
"""

from __future__ import annotations

import pytest

from textutils import truncate


def test_short_text_is_unchanged():
    assert truncate("hello", 10) == "hello"


def test_exact_length_is_unchanged():
    assert truncate("hello", 5) == "hello"


def test_long_text_is_cut_and_suffixed():
    assert truncate("hello world", 8) == "hello w…"


def test_custom_suffix():
    assert truncate("hello world", 8, suffix="...") == "hello..."


def test_limit_shorter_than_suffix_returns_suffix_only():
    assert truncate("hello world", 2) == "…"


def test_none_returns_empty_string():
    assert truncate(None, 5) == ""


@pytest.mark.parametrize("bad_limit", [0, -1, 1.5, "5"])
def test_invalid_limit_raises(bad_limit):
    with pytest.raises(ValueError):
        truncate("hello", bad_limit)


def test_has_docstring():
    assert truncate.__doc__