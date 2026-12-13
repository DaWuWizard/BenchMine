"""PR #3 第二轮「必须改」的回归测试（每条修复点至少一条测试）。

  1. GPQA 等字母分值（C/I/P）按 inspect 口径换算，不能 float 失败就记 0 分；
     认不出的分值记 tool_failure 环境错误，绝不悄悄记 0。
  2. IFEval 跑之前备好 nltk 数据；判分器崩（缺 punkt）记环境错误，不算答错。
  3. vibeband 起不来是测评工具坏了：记 tool_failure 环境错误，不算模型没通过 check。
  4. 报告展示：每个类目写「做对 X / 判分 Y，超时未测 Z（共 N）」；
     模型比较与总分只按各模型都判过分的同一批题算并写明题数，原始分保留。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import music_runner as mr  # noqa: E402
from benchmine import public_banks as pb  # noqa: E402
from benchmine import public_runner as pr  # noqa: E402
from benchmine.compare_runner import ModelRun, render_comparison_table  # noqa: E402
from benchmine.compare_runner import build_comparison as _build_comparison  # noqa: E402
from benchmine.compare_runner import common_category_scores  # noqa: E402
from benchmine.config import ModelConfig  # noqa: E402
from benchmine.scoring import TOOL_FAILURE, ToolFailureError, classify_env_error  # noqa: E402


class _Obj:
    def __init__(self, **kw: Any) -> None:
        for key, value in kw.items():
            setattr(self, key, value)


def _sample(idx: int, value: Any, *, task_id: str | None = None, completion: str = "答案"):
    scores = {"mcq_scorer": _Obj(value=value)} if value is not None else {}
    return _Obj(
        id=task_id or f"s{idx}",
        epoch=1,
        error=None,
        limit=None,
        output=_Obj(completion=completion, stop_reason=None),
        scores=scores,
        total_time=10.0,
    )


def _log(samples: list[Any]) -> Any:
    return _Obj(
        samples=samples,
        status="success",
        results=_Obj(
            total_samples=len(samples),
            scores=[_Obj(scored_samples=len(samples), metrics={"accuracy": _Obj(value=0.0)})],
        ),
    )


def _model(alias: str) -> ModelConfig:
    return ModelConfig(
        alias=alias, display_name=alias, vendor="v", base_url="http://127.0.0.1:1/v1", model=alias
    )


# ==============================================================================
# 1. 字母分值：GPQA 的逐题分是 C/I，float() 失败不能当 0 分
# ==============================================================================


def test_letter_scores_are_converted_per_inspect_convention():
    """C=1、I=0、P=0.5、N=0（inspect 的 value_to_float 口径），数字字符串照旧。"""
    assert pr._score_value_to_float("C") == 1.0
    assert pr._score_value_to_float("I") == 0.0
    assert pr._score_value_to_float("P") == 0.5
    assert pr._score_value_to_float("N") == 0.0
    assert pr._score_value_to_float("c") == 1.0
    assert pr._score_value_to_float("8") == 8.0
    assert pr._score_value_to_float(0.25) == 0.25


def test_gpqa_letter_scores_give_the_real_score_not_zero():
    """全对的 GPQA 日志（逐题 C）是 100%，不是 0%——这正是实测踩到的坑。"""
    all_c = [_sample(i, "C", task_id=f"q{i}") for i in range(12)]
    score, _ = pr._extract_primary_score(_log(all_c), "gpqa_diamond", set())
    assert score == 1.0

    mixed = [
        _sample(0, "C", task_id="q0"),
        _sample(1, "C", task_id="q1"),
        _sample(2, "I", task_id="q2"),
        _sample(3, "P", task_id="q3"),
    ]
    score, _ = pr._extract_primary_score(_log(mixed), "gpqa_diamond", set())
    assert score == pytest.approx((1.0 + 1.0 + 0.0 + 0.5) / 4)


def test_letter_scores_end_to_end_through_run_public_suite(monkeypatch):
    """整条链路：字母分日志 -> run_public_suite 报出真实分数，不是 0.000。"""
    from benchmine.config import ModelConfig as _MC

    letters = [_sample(i, "C", task_id=f"q{i}") for i in range(10)]

    monkeypatch.setattr(pr, "inspect_eval", lambda *a, **k: [_log(letters)])
    monkeypatch.setattr(pr, "_build_public_task", lambda suite_id, cfg, *_a, **_kw: (_Obj(config=None), 10))
    monkeypatch.setattr(pr, "ensure_local_bypass", lambda: None)

    result = pr.run_public_suite(
        _MC(alias="m", display_name="m", vendor="v", base_url="http://127.0.0.1:1/v1", model="m"),
        "gpqa_diamond",
        {"display_name": "GPQA Diamond"},
        log_dir=Path("."),
    )
    assert result["score"] == 1.0
    assert result["graded_task_count"] == 10
    assert result["question_scores"] == {f"q{i}": 1.0 for i in range(10)}


def test_sample_score_value_converts_letters_too():
    """_sample_score_value（老日志退路用）同样要认字母分。"""
    assert pr._sample_score_value(_Obj(scores={"x": _Obj(value="C")})) == 1.0
    assert pr._sample_score_value(_Obj(scores={"x": _Obj(value="I")})) == 0.0
    assert pr._sample_score_value(_Obj(scores={"x": _Obj(value="P")})) == 0.5


def test_unreadable_score_value_is_tool_failure_not_zero():
    """认不出的分值记 tool_failure 环境错误、不进分母——绝不悄悄记 0。"""
    samples = [_sample(0, 1.0, task_id="q0"), _sample(1, "MAYBE", task_id="q1")]
    found = pr._sample_env_errors(_log(samples))
    assert [rec["kind"] for _, rec in found] == [TOOL_FAILURE]
    assert "读不懂" in found[0][1]["detail"]
    score, _ = pr._extract_primary_score(_log(samples), "gpqa_diamond", {idx for idx, _ in found})
    assert score == 1.0  # q1 被剔掉，不被那个 0 拉低


# ==============================================================================
# 2. IFEval：跑前备好 nltk 数据；判分器崩记环境错误
# ==============================================================================


@pytest.fixture
def local_ifeval_dataset(monkeypatch):
    from openbench.datasets import ifeval

    records = [{
        "key": 1,
        "prompt": "Say hi with at least one uppercase word.",
        "instruction_id_list": ["change_case:capital_word_frequency"],
        "kwargs": [{"capital_relation": "at least", "capital_frequency": 1}],
    }]
    monkeypatch.setattr(ifeval, "load_dataset", lambda *args, **kwargs: records)


def test_ifeval_task_ensures_nltk_data_and_guards_scorer(monkeypatch, local_ifeval_dataset):
    from benchmine import public_banks as _pb

    calls: list[int] = []
    monkeypatch.setattr(_pb, "ensure_nltk_data", lambda **kw: calls.append(1))
    task, _limit = pr._build_public_task("ifeval", {"limit": 2})
    assert calls, "IFEval 前没有备 nltk 数据"

    # 判分器崩（比如 punkt 缺失）要被 guard 包成 harness_error/tool_failure
    from openbench.scorers import ifeval as ifeval_scorers

    def boom(self, response: str) -> bool:
        raise LookupError("Resource punkt_tab not found")

    monkeypatch.setattr(ifeval_scorers.CapitalWordFrequencyChecker, "check_following", boom)
    state = SimpleNamespace(
        metadata={
            "instruction_id_list": ["change_case:capital_word_frequency"],
            "kwargs": [{"capital_relation": "at least", "capital_frequency": 1}],
        },
        output=SimpleNamespace(completion="HELLO world"),
        input_text="say hi",
    )
    with pytest.raises(Exception) as excinfo:
        asyncio.run(task.scorer[0](state, None))
    assert classify_env_error(excinfo.value) == "tool_failure"
    assert "harness_error" in str(excinfo.value)


def test_ifeval_scorer_crash_via_env_errors_is_not_a_wrong_answer(monkeypatch, local_ifeval_dataset):
    """走到 _sample_env_errors 的口径：IFEval 判分器崩溃的样本是环境错误、不进分母。"""
    from benchmine import public_banks as _pb

    monkeypatch.setattr(_pb, "ensure_nltk_data", lambda **kw: None)
    task, _limit = pr._build_public_task("ifeval", {"limit": 1})
    from openbench.scorers import ifeval as ifeval_scorers

    def boom(self, response: str) -> bool:
        raise LookupError("Resource punkt_tab not found")

    monkeypatch.setattr(ifeval_scorers.CapitalWordFrequencyChecker, "check_following", boom)
    state = SimpleNamespace(
        metadata={
            "instruction_id_list": ["change_case:capital_word_frequency"],
            "kwargs": [{"capital_relation": "at least", "capital_frequency": 1}],
        },
        output=SimpleNamespace(completion="HELLO world"),
        input_text="say hi",
    )
    with pytest.raises(Exception) as excinfo:
        asyncio.run(task.scorer[0](state, None))
    sample = _sample(0, None, task_id="q0")
    sample.error = _Obj(value=str(excinfo.value))
    found = pr._sample_env_errors(_log([sample]))
    assert [rec["kind"] for _, rec in found] == [TOOL_FAILURE]


# ==============================================================================
# 3. vibeband 起不来：tool_failure 环境错误，不是模型没通过 check
# ==============================================================================


def test_missing_vibeband_is_tool_failure_env_error(tmp_path):
    song = tmp_path / "x.song.yaml"
    song.write_text("tempo: 120\n", encoding="utf-8")
    with pytest.raises(ToolFailureError) as excinfo:
        mr.run_vibeband_check("no-such-vibeband-binary", song)
    assert classify_env_error(excinfo.value) == "tool_failure"


def test_run_music_eval_without_vibeband_fails_fast_as_env_error(tmp_path):
    with pytest.raises(ToolFailureError) as excinfo:
        mr.run_music_eval(_model("m"), tmp_path, "no-such-vibeband-binary", repeats=1)
    assert classify_env_error(excinfo.value) == "tool_failure"


def test_vibeband_crash_during_run_marks_attempt_env_error(monkeypatch, tmp_path):
    """跑题途中 vibeband 崩了：这次尝试作废记环境错误，不能记 0 分当答错。"""
    task_dir = tmp_path / "m1"
    task_dir.mkdir()
    (task_dir / "task.yaml").write_text(
        "id: m1\ntitle: 小曲\nrules: {}\n", encoding="utf-8"
    )
    (task_dir / "instruction.md").write_text("写一首四小节的曲子", encoding="utf-8")
    monkeypatch.setattr(
        mr,
        "call_chat_completion",
        lambda *a, **k: SimpleNamespace(content="```yaml\ntempo: 120\nbars: 4\n```\n", elapsed_sec=1.0),
    )
    # 预检时 vibeband 要能在位，真正崩在跑题途中的 check 上
    monkeypatch.setattr(mr.shutil, "which", lambda name: "/usr/bin/true")

    def boom(*a, **k):
        raise ToolFailureError("tool_failure: vibeband 起不来")

    monkeypatch.setattr(mr, "run_vibeband_check", boom)
    result = mr.run_music_eval(_model("m"), tmp_path, "vibeband", repeats=1)
    attempt = result["items"][0]["attempts"][0]
    assert attempt["env_error"] is True
    assert attempt["env_error_kind"] == "tool_failure"
    assert result["graded_task_count"] == 0
    assert result["score_measured"] is False


# ==============================================================================
# 4. 报告展示：做对/判分/超时未测；比较与总分只按同一批题
# ==============================================================================


def _cat(
    category: str,
    question_scores: dict[str, float],
    *,
    total: int,
    still_timeout: int = 0,
) -> dict[str, Any]:
    graded = len(question_scores)
    ids = list(question_scores)
    return {
        "category": category,
        "layer": "public",
        "display_name": category.upper(),
        "score": round(sum(question_scores.values()) / max(graded, 1), 4) if question_scores else 0.0,
        "score_measured": True,
        "task_count": total,
        "graded_task_count": graded,
        "repeats": 1,
        "avg_elapsed_sec": 1.0,
        "total_elapsed_sec": 10.0,
        "errors": 0,
        "env_errors": total - graded,
        "env_error_counts": {"timeout": total - graded},
        "env_error_records": [
            {"category": category, "task_id": f"q{i}", "title": "", "repeat": 1, "kind": "timeout", "detail": "掐断"}
            for i in range(graded, total)
        ],
        "question_scores": question_scores,
        # 补跑仍超时的题：进分母记 0、报告单列
        "timeout_retries": [
            {
                "task_id": ids[i],
                "repeat": 1,
                "outcome": "still_timeout",
                "detail": "补跑仍超时",
                "first_pass": {"calls": []},
                "retry": None,
            }
            for i in range(graded - still_timeout, graded)
        ],
    }


def test_detail_shows_correct_graded_untested_total():
    """每个类目写「做对 X / 判分 Y，超时未测 Z（共 N）」。"""
    # 12 题：7 对 + 3 题补跑仍超时（记 0 进分母）+ 2 题环境错误未测
    scores = {**{f"q{i}": 1.0 for i in range(7)}, **{f"q{i}": 0.0 for i in range(7, 10)}}
    cat = _cat("gpqa_diamond", scores, total=12, still_timeout=3)
    run = ModelRun(alias="m", run_data={"categories": [cat], "total_elapsed_sec": 60.0})
    text = render_comparison_table([run])
    assert "做对 7 / 判分 10，超时未测 3（共 12）" in text
    assert "另 2 题环境错误未测" in text


def test_comparison_and_total_only_use_common_questions():
    """比较与总分只按各模型都判过分的同一批题算，写明题数；原始分保留。"""
    # A 判了 q0-q8（对 6），B 判了 q3-q11（对 8）；共同题是 q3-q8（6 题）
    a_scores = {f"q{i}": (1.0 if i < 6 else 0.0) for i in range(9)}
    b_scores = {**{f"q{i}": 1.0 for i in range(3, 9)}, "q9": 0.0, "q10": 1.0, "q11": 1.0}
    a = ModelRun(alias="a", run_data={"categories": [_cat("gpqa_diamond", a_scores, total=12)], "total_elapsed_sec": 60.0})
    b = ModelRun(alias="b", run_data={"categories": [_cat("gpqa_diamond", b_scores, total=12)], "total_elapsed_sec": 60.0})

    rows = _build_comparison([a, b])
    row = rows[0]
    # 同批题 = q3..q8：a 3/6，b 6/6——用同批题分判「该用谁」，不是拿原始分 66.7% vs 88.9%
    assert row["common_count"] == 6
    assert row["common_scores"]["a"] == pytest.approx(0.5)
    assert row["common_scores"]["b"] == pytest.approx(1.0)
    assert row["winner"] == "b"
    assert row["gap_pp"] == pytest.approx(50.0)
    # 原始分保留（成绩单里分数保留 4 位小数）
    assert row["scores"]["a"] == pytest.approx(round(6 / 9, 4))
    assert row["scores"]["b"] == pytest.approx(round(8 / 9, 4))

    text = render_comparison_table([a, b])
    assert "同批题 6 题" in text
    assert "原始分 66.7%" in text
    assert "做对 6 / 判分 9" in text
    # 总分也按同批题：a 0.5、b 1.0
    assert common_category_scores([a, b]) == {"a": 0.5, "b": 1.0}


def test_no_common_questions_means_no_winner():
    """两个模型判过的题完全不相交：不判「该用谁」，也不进总分。"""
    a = ModelRun(alias="a", run_data={"categories": [_cat("ifeval", {"q0": 1.0, "q1": 1.0}, total=2)], "total_elapsed_sec": 1.0})
    b = ModelRun(alias="b", run_data={"categories": [_cat("ifeval", {"q2": 0.0, "q3": 0.0}, total=2)], "total_elapsed_sec": 1.0})
    rows = _build_comparison([a, b])
    assert rows[0]["winner"] is None
    assert rows[0]["common_count"] == 0
    assert common_category_scores([a, b]) == {}
    text = render_comparison_table([a, b])
    assert "无共同题" in text


# ==============================================================================
# 5. 超时补跑（大巫定的新算分规则：放宽时限补跑一次，仍超时记 0 并单列）
# ==============================================================================


def _timed_sample(idx: int, task_id: str) -> Any:
    s = _sample(idx, None, task_id=task_id, completion="")
    s.limit = _Obj(type="time", limit=900.0)
    return s


def _fake_task(task_ids: list[str]) -> Any:
    from inspect_ai.dataset import Sample
    from inspect_ai.solver import generate

    return SimpleNamespace(
        dataset=[Sample(id=tid, input="x") for tid in task_ids],
        solver=[generate()],
        scorer=None,
        config=None,
        epochs=1,
        name="demo",
    )


def test_timed_out_question_is_retried_and_graded_from_retry():
    """撞时限的题自动补跑一次（放宽时限），补跑结果就是这一题的成绩。"""
    original = _timed_sample(0, "q0")
    log = _Obj(samples=[original], status="success", results=_Obj(total_samples=1, scores=[]))
    retry_sample = _sample(0, 1.0, task_id="q0")
    seen: dict[str, Any] = {}

    def fake_run_eval(task: Any, limit: int | None, time_limit: int) -> Any:
        seen["limit"] = limit
        seen["time_limit"] = time_limit
        return _Obj(samples=[retry_sample])

    records, still = pr._retry_timed_out_samples(
        _fake_task(["q0"]), log, run_eval=fake_run_eval, retry_time_limit=1800
    )
    assert seen["time_limit"] == 1800
    assert records[0]["outcome"] == "recovered"
    assert still == set()
    assert log.samples[0] is retry_sample  # 按补跑结果计分


def test_retry_still_timeout_counts_zero_in_denominator():
    """补跑仍超时：算没做出来，进分母记 0，报告单列——不是环境错误剔除。"""
    original = _timed_sample(0, "q0")
    log = _Obj(samples=[original], status="success", results=_Obj(total_samples=1, scores=[]))

    def fake_run_eval(task: Any, limit: int | None, time_limit: int) -> Any:
        return _Obj(samples=[_timed_sample(0, "q0")])

    records, still = pr._retry_timed_out_samples(
        _fake_task(["q0"]), log, run_eval=fake_run_eval, retry_time_limit=1800
    )
    assert records[0]["outcome"] == "still_timeout"
    assert still == {0}
    # 不算环境错误：留在分母里记 0
    assert pr._sample_env_errors(log, skip_indexes=still) == []
    score, _ = pr._extract_primary_score(log, "gpqa_diamond", set())
    assert score == 0.0


def test_run_public_suite_retries_timeouts_with_doubled_limit(monkeypatch):
    """整条链路：超时题补跑用 sample_time_limit_sec 的两倍，成绩按补跑结果。"""
    from benchmine.config import ModelConfig as _MC

    log1 = _log([_timed_sample(0, "q0"), _sample(1, 1.0, task_id="q1")])
    log2 = _log([_sample(0, 1.0, task_id="q0")])
    calls: list[Any] = []

    def fake_eval(task: Any, **kw: Any) -> list[Any]:
        calls.append(kw.get("time_limit"))
        return [log2 if len(calls) > 1 else log1]

    monkeypatch.setattr(pr, "inspect_eval", fake_eval)
    monkeypatch.setattr(pr, "_build_public_task", lambda *a, **k: (_fake_task(["q0", "q1"]), 2))
    monkeypatch.setattr(pr, "ensure_local_bypass", lambda: None)

    result = pr.run_public_suite(
        _MC(alias="m", display_name="m", vendor="v", base_url="http://127.0.0.1:1/v1", model="m"),
        "gpqa_diamond",
        {"display_name": "GPQA Diamond", "sample_time_limit_sec": 900},
        log_dir=Path("."),
    )
    assert calls == [900, 1800], "补跑要用放宽后的时限（默认两倍）"
    assert result["score"] == 1.0
    assert result["graded_task_count"] == 2
    assert result["timeout_retries"][0]["outcome"] == "recovered"


def test_rate_limit_is_still_env_error_and_not_retried(monkeypatch):
    """限流仍是环境错误、不计分，也不触发超时补跑。"""
    from benchmine.config import ModelConfig as _MC

    err_sample = _sample(0, None, task_id="q0")
    err_sample.error = _Obj(value="429 Too Many Requests")
    log = _log([err_sample, _sample(1, 1.0, task_id="q1")])
    calls: list[Any] = []

    def fake_eval(task: Any, **kw: Any) -> list[Any]:
        calls.append(kw.get("time_limit"))
        return [log]

    monkeypatch.setattr(pr, "inspect_eval", fake_eval)
    monkeypatch.setattr(pr, "_build_public_task", lambda *a, **k: (_fake_task(["q0", "q1"]), 2))
    monkeypatch.setattr(pr, "ensure_local_bypass", lambda: None)

    result = pr.run_public_suite(
        _MC(alias="m", display_name="m", vendor="v", base_url="http://127.0.0.1:1/v1", model="m"),
        "gpqa_diamond",
        {"display_name": "GPQA Diamond", "sample_time_limit_sec": 900},
        log_dir=Path("."),
    )
    assert len(calls) == 1, "限流不该触发补跑"
    assert result["env_errors"] == 1
    assert result["score"] == 1.0  # 只按真正测到的 q1 算


def test_timeout_diagnostics_record_calls_and_say_streaming_unsupported():
    """超时题的取证：每次请求耗时/重试/输出量；挂死那次如实说明拿不到半截输出。"""
    sample = _Obj(
        id="q0",
        epoch=1,
        error=None,
        limit=_Obj(type="time", limit=900.0),
        output=_Obj(completion="", stop_reason=None),
        scores={},
        total_time=900.0,
        events=[
            _Obj(
                event="model",
                output=_Obj(completion="写到一半", usage=_Obj(output_tokens=12), time=300.0),
                retries=1,
                error="429 Too Many Requests",
                timestamp=None,
                completed=None,
            )
        ],
    )
    diag = pr._timeout_diagnostics(sample)
    call = diag["calls"][0]
    assert call["elapsed_sec"] == 300.0
    assert call["retries"] == 1
    assert "429" in call["retry_reason"]
    assert call["output_chars"] == 4
    assert call["output_tokens"] == 12
    assert diag["partial_output"] is None
    assert "0.3.125" in diag["partial_output_note"]


def test_timeout_retry_sec_is_configurable():
    import yaml

    bench_cfg = yaml.safe_load(Path("configs/benchmarks.yaml").read_text(encoding="utf-8"))
    assert int(bench_cfg["public"]["timeout_retry_sec"]) == 1800
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "自动补跑一次" in readme
    assert "timeout_retry_sec" in readme
