"""复核 PR #1 时发现的三处「剔除样本反而把分数抬高」的问题。

PR #1 的方向是对的（超时不再当答错），但剔除规则有三处会系统性地给模型加分，
而且这些加分都发生在「被剔除的正好是难题」的那一侧。三条测试都对着当前分支跑会失败：

  1. 空输出被无条件归为 no_output 环境错误。
     模型自己把输出额度烧完（stop_reason=max_tokens / length）时正文也是空的，
     这种是模型没答完，不是环境没测成；算环境错误就等于把「额度不够」的题直接抹掉。
     修法方向：_classify_sample 在 completion 为空时再看 output.stop_reason
     （max_tokens / length / content_filter 之类）= 模型侧失败，计入分母当答错；
     只有完全没有任何模型侧痕迹的空回复（网关吞了、连接被掐）才算 no_output。

  2. 跨模型「题目是否一致」只比题数（graded_task_count），不比题号。
     两个模型都测了 8 道，但超时掉的分别是 q1/q2 和 q7/q8 时，比的是两套不同的题；
     现在照样判「该用谁」，还进「总分只算共有类目」。这正是「超时多、剩下的都是易题」
     把总分和排名抬高那条路。修法方向：same_questions 要求题号集合一致
     （env_error_records 里已经有 task_id，可以据此还原各自实际测到的题号）。

  3. 有效题数（task_count / graded_task_count）按样本数算，重复次数 > 1 时同一道题
     被算成多道题。于是 1 道题跑 3 次就能满足 min_graded_samples=3，
     拿到「测到了 3 道题」的结论 —— 而 PR #1 同时把 public.repeats 接进了 epochs，
     重复真的会发生了。修法方向：有效题数、总题数与「无结论」阈值都按题号去重。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import compare_runner as cr  # noqa: E402
from benchmine import public_runner as pr  # noqa: E402
from benchmine.scoring import NO_OUTPUT, TIMEOUT  # noqa: E402


# ==============================================================================
# 假的 inspect-ai 日志（跟 tests/test_env_error_vs_wrong_answer.py 同一套形状）
# ==============================================================================


class _Obj:
    """把字典变成能 getattr 的假对象（inspect-ai 的日志对象就是这么用的）。"""

    def __init__(self, **kw: Any) -> None:
        for key, value in kw.items():
            setattr(self, key, value)


def _sample(
    idx: int,
    value: float | None,
    *,
    task_id: str | None = None,
    epoch: int = 1,
    limited: str | None = None,
    completion: str = "答案",
    stop_reason: str | None = None,
    error: Any = None,
) -> Any:
    scores = {"mcq_scorer": _Obj(value=value)} if value is not None else {}
    return _Obj(
        id=task_id or f"s{idx}",
        epoch=epoch,
        error=error,
        limit=_Obj(type=limited, limit=150.0) if limited else None,
        output=_Obj(completion=completion, stop_reason=stop_reason),
        scores=scores,
        total_time=10.0,
    )


def _log(samples: list[Any]) -> Any:
    scored = [s for s in samples if s.scores]
    correct = sum(1 for s in scored if float(s.scores["mcq_scorer"].value or 0) >= 1.0)
    return _Obj(
        samples=samples,
        status="success",
        results=_Obj(
            total_samples=len(samples),
            scores=[
                _Obj(
                    scored_samples=len(scored),
                    metrics={"accuracy": _Obj(value=(correct / len(scored)) if scored else 0.0)},
                )
            ],
        ),
    )


# ==============================================================================
# 1. 模型自己把输出额度烧完导致的空输出，是答错，不是没测成
# ==============================================================================


def test_empty_output_cut_by_max_tokens_counts_as_a_wrong_answer():
    """stop_reason=max_tokens / length 的空回复算模型没答完，必须留在分母里。

    现实中很常见：思考型模型把 16384 额度全用在思考上，正文一个字都没写出来。
    这种题不是「环境没测成」，放宽额度或换模型就能答对，算成环境错误等于免掉这道题。
    """
    samples = [
        _sample(0, 1.0),
        _sample(1, 0.0, completion="", stop_reason="max_tokens"),
        _sample(2, 0.0, completion="", stop_reason="length"),
    ]
    log = _log(samples)

    found = pr._sample_env_errors(log)
    assert found == [], f"被输出额度截断的空回复不该记环境错误，却记了 {[rec['kind'] for _, rec in found]}"

    score, _ = pr._extract_primary_score(log, "gpqa_diamond", {idx for idx, _ in found})
    # 3 道题里只答对 1 道：1/3，而不是把两道截断的抹掉变成 1.0
    assert round(score, 4) == round(1 / 3, 4)


def test_empty_output_without_any_model_side_mark_is_still_an_env_error():
    """没有模型侧痕迹的空回复（网关吞了、连接被掐）仍然算环境错误 —— 修复不能过界。"""
    log = _log([_sample(0, 1.0), _sample(1, 0.0, completion="")])
    found = pr._sample_env_errors(log)
    assert [rec["kind"] for _, rec in found] == [NO_OUTPUT]


# ==============================================================================
# 2. 题数一样但题目不一样，不能判「该用谁」，也不能进总分
# ==============================================================================


def _run(alias: str, score: float, dropped_task_ids: list[str], *, graded: int = 8, total: int = 10) -> cr.ModelRun:
    """构造一份「10 道抽题、8 道测到、2 道超时被剔除」的成绩单。"""
    cat = {
        "category": "gpqa_diamond",
        "display_name": "GPQA Diamond",
        "layer": "public",
        "score": score,
        "score_measured": True,
        "task_count": total,
        "graded_task_count": graded,
        "env_errors": len(dropped_task_ids),
        "env_error_records": [
            {"category": "gpqa_diamond", "task_id": tid, "title": "", "repeat": 1, "kind": TIMEOUT, "detail": ""}
            for tid in dropped_task_ids
        ],
    }
    return cr.ModelRun(
        alias=alias,
        run_data={"categories": [cat], "total_elapsed_sec": 60.0, "overall_score": score},
    )


def test_models_that_dropped_different_questions_are_not_compared():
    """A 超时掉了 q1/q2、B 超时掉了 q7/q8：题数都是 8，但比的不是同一套题。

    这时不能给「该用谁」（A 的 0.625 是在它剩下的 8 道题上算的，B 的 0.5 在另外 8 道上）。
    """
    runs = [
        _run("model-a", 0.625, ["q1", "q2"]),
        _run("model-b", 0.5, ["q7", "q8"]),
    ]
    row = cr.build_comparison(runs)[0]

    assert row["same_questions"] is False, "题号不同、只是题数碰巧一样，不能当成同一套题"
    assert row["winner"] is None, f"不该判「该用谁」，却判给了 {row['winner']}"
    assert "gpqa_diamond" not in cr.shared_categories(runs), "这套题不能进「共有类目」"
    assert cr.common_category_scores(runs) == {}, "总分不能拿两套不同的题算出来"


def test_models_that_dropped_the_same_questions_can_still_be_compared():
    """修复不能过界：剔掉的题号也一样的两个模型，仍要正常判「该用谁」。"""
    runs = [
        _run("model-a", 0.75, ["q1", "q2"]),
        _run("model-b", 0.5, ["q1", "q2"]),
    ]
    row = cr.build_comparison(runs)[0]

    assert row["same_questions"] is True
    assert row["winner"] == "model-a"
    assert "gpqa_diamond" in cr.shared_categories(runs)


# ==============================================================================
# 3. 同一道题重复跑，不能当成多道题通过「有效题下限」
# ==============================================================================


def test_one_question_repeated_three_times_is_not_three_graded_questions(monkeypatch):
    """2 道抽题、repeats=3：q1 三次都对、q2 三次都超时。

    实际只测到 1 道题，够不上 min_graded_samples=3，必须标「无结论」；
    现在按样本数算成 3 道有效题，于是 1 道题给出一个 100% 的确定结论。
    """
    from benchmine.config import ModelConfig

    samples = [_sample(0, 1.0, task_id="q1", epoch=e) for e in (1, 2, 3)]
    samples += [_sample(1, 0.0, task_id="q2", epoch=e, limited="time", completion="") for e in (1, 2, 3)]

    monkeypatch.setattr(pr, "inspect_eval", lambda *args, **kwargs: [_log(samples)])
    monkeypatch.setattr(pr, "_build_public_task", lambda suite_id, cfg, *_a, **_kw: (_Obj(config=None), 2))
    monkeypatch.setattr(pr, "ensure_local_bypass", lambda: None)

    cfg = ModelConfig(alias="m", display_name="m", vendor="v", base_url="http://127.0.0.1:1/v1", model="m")
    result = pr.run_public_suite(cfg, "gpqa_diamond", {}, repeats=3, log_dir=Path("."))

    assert result["repeats"] == 3
    assert result["graded_task_count"] == 1, "q1 跑了 3 次仍然只是 1 道题"
    assert result["score_measured"] is False, "1 道题的 100% 不能当成测到了"
    assert result["insufficient_samples"] is True
