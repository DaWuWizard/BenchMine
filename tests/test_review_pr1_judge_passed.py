"""复核 PR #1 时发现的第一处「评委说不通过、却被记成通过」。

评委偶尔会回 {"passed": "false"}（带引号的字符串）。Python 里 bool("false") 是 True，
非空字符串一律为真，于是评委说的「不通过」被读成通过、这一题白送满分。
修法是 passed 按字面真假值解析；认不出的写法（null / 列表 / 「可能吧」）不猜，
按评委回复解析失败处理：先重问一次，还不行就记环境错误、这一题作废不记分。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from benchmine.config import ModelConfig  # noqa: E402
from benchmine.judge_runner import (  # noqa: E402
    JUDGE_PARSE_RETRIES,
    JudgeParseError,
    _extract_judge_json,
    score_with_judge,
)
from benchmine.scoring import classify_env_error  # noqa: E402


def _model(alias: str, vendor: str = "tencent") -> ModelConfig:
    return ModelConfig(
        alias=alias,
        display_name=f"{alias} 模型",
        vendor=vendor,
        base_url="http://127.0.0.1:3425/v1",
        model=f"{alias}/model",
    )


def _ask_judge(candidate_output: str = "候选回答") -> dict[str, Any]:
    return score_with_judge(
        _model("judge"),
        task_prompt="写一份复盘",
        key_points=["要点一"],
        pass_rules=["必须给出耗时数字"],
        candidate_output=candidate_output,
    )


def _stub_judge(monkeypatch, replies: list[str]) -> list[int]:
    """把评委模型换成固定回复（最后一次回复会一直重复）；返回调用次数记录。"""
    import benchmine.judge_runner as jr

    calls: list[int] = []

    def fake_call(cfg, messages, **kw):
        calls.append(1)

        class _Res:
            elapsed_sec = 1.0
            reasoning = ""
            content = replies[min(len(calls) - 1, len(replies) - 1)]

        return _Res()

    monkeypatch.setattr(jr, "call_chat_completion", fake_call)
    return calls


# ==============================================================================
# 一、passed 是字符串时按字面真假值解析
# ==============================================================================


def test_quoted_false_string_is_not_a_pass():
    """评委回 "false" 必须判不通过：bool("false") 是 True，直接 bool() 会白送分。"""
    verdict = _extract_judge_json('{"passed": "false", "level": 0, "reason": "缺耗时数字"}')
    assert verdict["passed"] is False


def test_quoted_true_string_is_a_pass():
    """反向也要对："true" 判通过，别把字符串一律读成 False。"""
    assert _extract_judge_json('{"passed": "true", "level": 2}')['passed'] is True


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("false", False),
        ("False", False),
        ("  false  ", False),
        ("no", False),
        ("0", False),
        ("FAIL", False),
        ("true", True),
        ("yes", True),
        ("1", True),
        ("pass", True),
        (True, True),
        (False, False),
        (1, True),
        (0, False),
    ],
)
def test_passed_is_parsed_by_its_literal_truthiness(raw: Any, expected: bool):
    """各种写法都按字面真假值解析，解析完永远是真正的布尔值。"""
    verdict = _extract_judge_json(json.dumps({"passed": raw, "level": 2 if expected else 0}))
    assert verdict["passed"] is expected
    assert isinstance(verdict["passed"], bool)


@pytest.mark.parametrize("raw", ["null", None, [], {}, "可能吧", "不确定"])
def test_unreadable_passed_counts_as_a_judge_parse_failure(raw: Any):
    """认不出的写法不猜对错，按评委解析失败处理（重问，最后作废不记分）。"""
    with pytest.raises(JudgeParseError) as exc:
        _extract_judge_json(json.dumps({"passed": raw, "level": 1}))
    assert "passed" in str(exc.value)
    assert classify_env_error(exc.value) == "judge_parse_error"


def test_a_quoted_false_verdict_scores_zero(monkeypatch):
    """整条链路：评委说不通过，这一题记 0 分，不是 1 分。"""
    _stub_judge(monkeypatch, ['{"passed": "false", "level": 0, "reason": "没给耗时数字"}'])
    verdict = _ask_judge()
    assert verdict["passed"] is False
    assert verdict["score"] == 0.0


def test_unreadable_verdict_is_retried_then_dropped(monkeypatch):
    """认不出的 passed：先重问一次，还是认不出就抛环境错误，这一题不记分。"""
    calls = _stub_judge(monkeypatch, ['{"passed": "可能吧"}'])
    with pytest.raises(JudgeParseError):
        _ask_judge()
    assert len(calls) == 1 + JUDGE_PARSE_RETRIES