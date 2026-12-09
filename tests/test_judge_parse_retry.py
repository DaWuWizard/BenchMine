"""评委回复解析失败（截断 / 格式错）的回归测试。

为什么要有这组测试：真跑长文汇报题时遇到过——评委模型回来的 JSON 写到一半被截断，
被测模型的好答案被记成 0 分。现在的规矩是：解析失败先重问评委一次，还不行就记成
环境错误（judge_parse_error），该题作废不记分、在成绩单里单独列出。
"""

from __future__ import annotations

import json

import pytest

from benchmine.config import ModelConfig
from benchmine.judge_runner import (
    JUDGE_PARSE_RETRIES,
    JudgeParseError,
    _extract_judge_json,
    score_with_judge,
)
from benchmine.scoring import ENV_ERROR_KINDS, JUDGE_PARSE_ERROR, classify_env_error

_GOOD_JSON = json.dumps(
    {"passed": True, "level": 2, "matched_points": ["要点一"], "missing_points": [], "reason": "整体符合要求"},
    ensure_ascii=False,
)


def _model(alias: str, vendor: str = "tencent") -> ModelConfig:
    return ModelConfig(
        alias=alias,
        display_name=f"{alias} 模型",
        vendor=vendor,
        base_url="http://127.0.0.1:3425/v1",
        model=f"{alias}/model",
    )


def _ask_judge(task_prompt: str, key_points: list[str], pass_rules: list[str], candidate_output: str):
    return score_with_judge(
        _model("judge"),
        task_prompt=task_prompt,
        key_points=key_points,
        pass_rules=pass_rules,
        candidate_output=candidate_output,
    )


# ==============================================================================
# 一、什么样的回复算「解析不了」
# ==============================================================================


def test_truncated_judge_reply_raises_the_env_error_class():
    """评委写到一半被截断：抛 JudgeParseError，而不是让普通异常混过去。"""
    with pytest.raises(JudgeParseError) as exc:
        _extract_judge_json('{"passed": true, "level": 2, "matched_points": ["要')
    # 错误文字要能让人看懂是评委的问题、并把原文片段带出来
    assert "评委" in str(exc.value)
    assert "matched_points" in str(exc.value)


def test_judge_reply_without_passed_field_raises_too():
    """回了 JSON 但缺 passed 字段：同样算评委没给出可用结论。"""
    with pytest.raises(JudgeParseError) as exc:
        _extract_judge_json('{"level": 2, "reason": "看起来不错"}')
    assert "passed" in str(exc.value)


def test_judge_parse_error_counts_as_an_env_error():
    """judge_parse_error 要进环境错误清单，并被 classify_env_error 认出来。"""
    assert JUDGE_PARSE_ERROR in ENV_ERROR_KINDS
    assert classify_env_error(JudgeParseError("评委返回的不是完整 JSON")) == "judge_parse_error"
    # 光看文字（比如从历史库里读回来的字符串）也能认出来
    assert classify_env_error({"env_error_kind": "judge_parse_error"}) == "judge_parse_error"


# ==============================================================================
# 二、解析失败时先重试一次
# ==============================================================================


def test_judge_reply_is_asked_once_more_when_the_first_one_is_broken(monkeypatch):
    """第一次回复是残段、第二次是好的：应该重问一次并正常判分。"""
    import benchmine.judge_runner as jr

    calls: list[str] = []

    def fake_call(cfg, messages, **kw):
        calls.append(str(messages[-1]["content"])[:20])

        class _Res:
            pass

        res = _Res()
        res.elapsed_sec = 1.0
        # 坏 JSON 里带一段能被 re.search(r"\{.*\}") 抓到的花括号，模拟真实的半截回复
        res.content = '{"passed":' if len(calls) == 1 else _GOOD_JSON
        res.reasoning = ""
        return res

    monkeypatch.setattr(jr, "call_chat_completion", fake_call)

    verdict = _ask_judge("写一份复盘", ["要点一"], [], "候选回答")
    assert len(calls) == 1 + JUDGE_PARSE_RETRIES
    assert verdict["passed"] is True
    assert verdict["judge_retries"] == 1  # 成绩单里能看到重试了一次


def test_giving_up_after_one_retry(monkeypatch):
    """两次都是残段：只重问一次（不再多试），然后抛 JudgeParseError。"""
    import benchmine.judge_runner as jr

    calls: list[int] = []

    def fake_call(cfg, messages, **kw):
        calls.append(1)

        class _Res:
            content = '{"passed": tru'
            reasoning = ""
            elapsed_sec = 1.0

        return _Res()

    monkeypatch.setattr(jr, "call_chat_completion", fake_call)

    with pytest.raises(JudgeParseError):
        _ask_judge("写一份复盘", ["要点一"], [], "候选回答")
    assert len(calls) == 2  # 一次原始调用 + 一次重试，到此为止


def test_a_good_first_reply_is_not_asked_again(monkeypatch):
    """第一次就能解析：不该多花一次评委调用。"""
    import benchmine.judge_runner as jr

    calls: list[int] = []

    def fake_call(cfg, messages, **kw):
        calls.append(1)

        class _Res:
            content = _GOOD_JSON
            reasoning = ""
            elapsed_sec = 1.0

        return _Res()

    monkeypatch.setattr(jr, "call_chat_completion", fake_call)
    verdict = _ask_judge("写一份复盘", ["要点一"], [], "候选回答")
    assert len(calls) == 1
    assert verdict["judge_retries"] == 0


# ==============================================================================
# 三、跑整套题时：评委坏了不能算被测模型答错
# ==============================================================================


def _write_tasks(root):
    import yaml

    path = root / "private" / "zh_report" / "tasks.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "tasks": [
                    {
                        "id": "B07",
                        "title": "线上故障复盘报告",
                        "prompt": "写一份 500 字复盘",
                        "key_points": ["要点一"],
                        "pass_rules": ["必须出现二级标题"],
                    }
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return path


def test_broken_judge_makes_the_task_an_env_error_not_a_wrong_answer(tmp_path, monkeypatch):
    """评委两次都给残段：这一题记环境错误、不计分，成绩单里单独列出。"""
    from benchmine.judge_runner import run_judged_eval

    tasks_file = _write_tasks(tmp_path)
    judge_calls: list[int] = []

    def fake_call(cfg, messages, **kw):
        class _Res:
            content = '{"passed": tru'
            reasoning = ""
            elapsed_sec = 2.0

        # 被测模型的回复本身是完整的
        if cfg.alias == "qwen4":
            class _Good:
                content = "## 现象\n故障 35 分钟，已恢复。"
                reasoning = ""
                elapsed_sec = 30.0

            return _Good()
        judge_calls.append(1)
        return _Res()

    monkeypatch.setattr("benchmine.judge_runner.call_chat_completion", fake_call)

    result = run_judged_eval(
        _model("qwen4", vendor="alibaba"),
        _model("judge"),
        tasks_file,
        category="zh_report",
        display_name="中文汇报",
        repeats=1,
    )

    assert result["env_errors"] == 1
    assert result["env_error_counts"].get("judge_parse_error") == 1
    # 评委被问了两次（原始一次 + 重试一次）后才放弃
    assert len(judge_calls) == 1 + JUDGE_PARSE_RETRIES
    # 关键：没有被算成「答错」
    assert result["errors"] == 0
    # 一道题都没测成 → score_measured 为 False，而不是 0 分
    assert result["score_measured"] is False
    record = (result["env_error_records"] or [])[0]
    assert record["kind"] == "judge_parse_error"
    assert "评委" in str(record.get("detail", ""))