"""「超时不能算答错」的回归测试。

起因（首轮 7 模型对比的证据，见 ~/Desktop/AI/BenchMine/runs/inspect_logs）：
  * 单题时限只有 150 秒，思考型模型跑不完，inspect-ai 把样本掐断：
    sample.limit = {type: 'time', limit: 150.0}、completion 为空、sample.error 是 None。
    旧代码只看 sample.error，于是这 55 道被掐断的题被 Judge 打了 0 分、
    既进了分母、报告里还写「环境错误 0」。
  * 公开层 max_tokens 写死 4096，实测有样本 4096 额度里光思考就用掉 4071 token，
    正文只写出开头就被截断——这是引擎截断，不是模型答错。
  * 计划表写「×2 次」，实际 run_public_suite 写死 epochs=1 只跑一次。

一条测试对应一个修复点：
  1. 被掐断 / 空输出的样本算环境错误，不进分数也不进分母
  2. 模型真答错照样扣分（别把修复做成「什么都不扣」）
  3. 有效题太少标「无结论」
  4. 单题时限 900 秒、单类时限相应放宽、公开层输出额度放宽
  5. 计划里的重复次数与实际跑的次数同源，不会一边 ×2 一边 ×1
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import compare_runner as cr  # noqa: E402
from benchmine import public_runner as pr  # noqa: E402
from benchmine.plan import build_plan  # noqa: E402
from benchmine.profile import UserProfile  # noqa: E402
from benchmine.report import render_markdown_report  # noqa: E402
from benchmine.scoring import NO_OUTPUT, SAMPLE_LIMIT, TIMEOUT  # noqa: E402


# ==============================================================================
# 假的 inspect-ai 日志：对象长得跟 EvalLog / EvalSample 一样，但不需要真的跑测评
# ==============================================================================


class _Obj:
    """把字典变成能 getattr 的假对象（inspect-ai 的日志对象就是这么用的）。"""

    def __init__(self, **kw: Any) -> None:
        for key, value in kw.items():
            setattr(self, key, value)


def _sample(idx: int, value: float | None, *, limited: str | None = None, completion: str = "答案", error: Any = None):
    scores = {"mcq_scorer": _Obj(value=value)} if value is not None else {}
    return _Obj(
        id=f"s{idx}",
        epoch=1,
        error=error,
        limit=_Obj(type=limited, limit=150.0) if limited else None,
        output=_Obj(completion=completion),
        scores=scores,
        total_time=10.0,
    )


def _log(samples: list[Any]) -> Any:
    scored = [s for s in samples if s.scores]
    correct = sum(1 for s in scored if float(s.scores["mcq_scorer"].value or 0) >= 1.0)
    total = len(samples)
    return _Obj(
        samples=samples,
        status="success",
        results=_Obj(
            total_samples=total,
            scores=[
                _Obj(
                    scored_samples=len(scored),
                    metrics={"accuracy": _Obj(value=(correct / len(scored)) if scored else 0.0)},
                )
            ],
        ),
    )


# ==============================================================================
# 1. 被掐断 / 空输出的样本算环境错误
# ==============================================================================


def test_timed_out_samples_are_env_errors_not_wrong_answers():
    """10 道题里 7 道跑满时限被掐断：那 7 道记环境错误，分数只按剩下 3 道算。"""
    samples = [_sample(i, 1.0 if i < 2 else 0.0) for i in range(3)] + [
        _sample(10 + i, 0.0, limited="time", completion="") for i in range(7)
    ]
    log = _log(samples)

    found = pr._sample_env_errors(log)
    kinds = {rec["kind"] for _, rec in found}
    assert len(found) == 7
    assert kinds == {TIMEOUT}
    assert all("掐断" in rec["detail"] for _, rec in found)

    score, _ = pr._extract_primary_score(log, "gpqa_diamond", {idx for idx, _ in found})
    # 有效的 3 道题里对了 2 道 -> 2/3，而不是被 7 个超时 0 分拉到 2/10
    assert round(score, 4) == round(2 / 3, 4)


def test_empty_output_without_error_is_also_an_env_error():
    """请求回来但一个字都没有：归 no_output 环境错误，不当成答错。"""
    samples = [_sample(0, 1.0), _sample(1, 0.0, completion="   ")]
    log = _log(samples)

    found = pr._sample_env_errors(log)
    assert [rec["kind"] for _, rec in found] == [NO_OUTPUT]
    score, _ = pr._extract_primary_score(log, "ceval", {idx for idx, _ in found})
    assert score == 1.0


def test_other_sample_limits_are_env_errors_too():
    """被消息数 / token 预算掐断同样不是答错（归 sample_limit）。"""
    log = _log([_sample(0, 1.0), _sample(1, 0.0, limited="message", completion="")])
    found = pr._sample_env_errors(log)
    assert [rec["kind"] for _, rec in found] == [SAMPLE_LIMIT]


def test_real_wrong_answers_still_cost_points():
    """修复不能过头：模型真答错（有输出、判 0 分）照样扣分。"""
    log = _log([_sample(0, 1.0), _sample(1, 0.0), _sample(2, 0.0), _sample(3, 1.0)])
    found = pr._sample_env_errors(log)
    assert found == []
    score, _ = pr._extract_primary_score(log, "gpqa_diamond", set())
    assert score == 0.5


def test_real_error_that_is_not_an_env_error_still_counts_as_error():
    """非环境类的报错（比如题目本身坏了）仍算 errors，不算环境错误。

    这条顺便卡住一个很容易踩的坑：判断只能看报错文字，不能看对象的名字或地址。
    """
    bad = _sample(0, None, completion="", error=_Obj(value="题目缺少目标答案"))
    log = _log([_sample(1, 1.0), bad])
    found = pr._sample_env_errors(log)
    assert found == []
    env_count = len(found)
    other_errors = sum(1 for s in log.samples if s.error is not None) - env_count
    assert other_errors == 1


def test_all_samples_timed_out_means_no_score_not_zero():
    """一整类全超时：分数记 0 但 score_measured=False，不能读成「全答错」。"""
    log = _log([_sample(i, 0.0, limited="time", completion="") for i in range(4)])
    found = pr._sample_env_errors(log)
    score, _ = pr._extract_primary_score(log, "gpqa_diamond", {idx for idx, _ in found})
    assert score == 0.0
    assert pr._too_few_samples(0, 4, pr.DEFAULT_MIN_GRADED_SAMPLES, pr.DEFAULT_MIN_GRADED_RATIO) is False


# ==============================================================================
# 2. 有效题太少 -> 无结论
# ==============================================================================


def test_too_few_valid_samples_is_flagged_as_no_conclusion():
    """抽 10 道只剩 3 道有效：题太少，标无结论。"""
    assert pr._too_few_samples(3, 10, 3, 0.5) is True
    assert pr._too_few_samples(2, 10, 3, 0.5) is True
    assert pr._too_few_samples(4, 10, 3, 0.5) is True  # 有效比例不到一半
    assert pr._too_few_samples(5, 10, 3, 0.5) is False  # 刚好一半，算测到了
    assert pr._too_few_samples(6, 10, 3, 0.5) is False
    assert pr._too_few_samples(3, 3, 3, 0.5) is False


def test_no_conclusion_reason_says_how_many_questions_were_left():
    reason = pr._no_conclusion_reason(3, 10, 3, 0.5)
    assert "3/10" in reason
    assert pr._no_conclusion_reason(8, 10, 3, 0.5) == ""


def test_run_public_suite_marks_no_conclusion_when_samples_are_few(monkeypatch):
    """整条链路：run_public_suite 拿到「大半超时」的日志时，成绩标无结论并列出环境错误。"""
    from benchmine.config import ModelConfig

    timed_out = [_sample(i, 1.0 if i == 0 else 0.0) for i in range(2)] + [
        _sample(20 + i, 0.0, limited="time", completion="") for i in range(8)
    ]

    def fake_eval(*args, **kwargs):
        return [_log(timed_out)]

    monkeypatch.setattr(pr, "inspect_eval", fake_eval)
    monkeypatch.setattr(pr, "_build_public_task", lambda suite_id, cfg: (_Obj(config=None), 10))
    monkeypatch.setattr(pr, "ensure_local_bypass", lambda: None)

    result = pr.run_public_suite(
        ModelConfig(alias="m", display_name="m", vendor="v", base_url="http://127.0.0.1:1/v1", model="m"),
        "gpqa_diamond",
        {"display_name": "GPQA Diamond"},
        log_dir=Path("."),
    )
    assert result["task_count"] == 10
    assert result["graded_task_count"] == 2
    assert result["env_errors"] == 8
    assert result["env_error_counts"][TIMEOUT] == 8
    assert result["score_measured"] is False
    assert result["insufficient_samples"] is True
    assert "2/10" in result["no_conclusion_reason"]


# ==============================================================================
# 3. 时限与输出额度
# ==============================================================================


def test_single_question_limit_is_900_seconds():
    """单题时限提到 900 秒（配置和代码默认值都要改，缺一处就会退回 150 秒）。"""
    bench_cfg = yaml.safe_load(Path("configs/benchmarks.yaml").read_text(encoding="utf-8"))
    public = bench_cfg["public"]
    assert int(public["request_timeout_sec"]) == 900
    assert int(public["sample_time_limit_sec"]) == 900
    assert pr.DEFAULT_REQUEST_TIMEOUT_SEC == 900
    # 代码里不能再留下 150 秒的兜底
    source = Path("src/benchmine/public_runner.py").read_text(encoding="utf-8")
    assert '"sample_time_limit_sec", 150' not in source


def test_category_timeout_is_widened_with_the_question_limit():
    """单类时限跟着放宽：单题 900 秒 × 十几道题，1800 秒会把正常跑完的类目判超时。"""
    bench_cfg = yaml.safe_load(Path("configs/benchmarks.yaml").read_text(encoding="utf-8"))
    category_timeout = float(bench_cfg["category_timeout_sec"])
    assert category_timeout > 1800
    assert cr.DEFAULT_CATEGORY_TIMEOUT_SEC == category_timeout
    # 至少容得下「单题时限 × 默认档常见题量」的一半，不然一定会误判超时
    assert category_timeout >= int(bench_cfg["public"]["sample_time_limit_sec"]) * 4


def test_public_output_budget_does_not_truncate_thinking_models():
    """公开层输出额度放宽到不会截断思考（原来是 4096，思考就用掉了 4071）。"""
    bench_cfg = yaml.safe_load(Path("configs/benchmarks.yaml").read_text(encoding="utf-8"))
    public = bench_cfg["public"]
    assert int(public["max_tokens"]) >= 8192
    # 单个套件不该再各自写死一个更小的额度盖住全层设置
    for suite_id, suite_cfg in public.items():
        if isinstance(suite_cfg, dict) and "max_tokens" in suite_cfg:
            assert int(suite_cfg["max_tokens"]) >= int(public["max_tokens"]), suite_id


# ==============================================================================
# 4. 计划写几次、实际就跑几次
# ==============================================================================


def test_plan_and_runner_agree_on_public_repeats():
    """计划里的「×N 次」和实际跑的次数必须同源：公开层默认 1 次，配置改了就一起变。"""
    profile = UserProfile(purposes=("coding",), time_budget_min=600)

    default_plan = build_plan(profile, tier="default", bench_cfg=_bench_cfg(), fit_budget=False)
    public_cats = [c for c in default_plan.categories if c.layer == "public"]
    assert public_cats and all(c.repeats == 1 for c in public_cats)

    two_plan = build_plan(profile, tier="default", bench_cfg=_bench_cfg(public_repeats=2), fit_budget=False)
    assert all(c.repeats == 2 for c in two_plan.categories if c.layer == "public")


def test_runner_uses_plan_repeats_as_epochs(monkeypatch):
    """run_public_suite 真的按 repeats 乘 epochs，报告里的 repeats 也说真话。"""
    from benchmine.config import ModelConfig

    seen: dict[str, Any] = {}

    def fake_eval(task, **kwargs):
        seen["epochs"] = task.epochs
        return [_log([_sample(0, 1.0)])]

    monkeypatch.setattr(pr, "inspect_eval", fake_eval)
    monkeypatch.setattr(pr, "_build_public_task", lambda suite_id, cfg: (_Obj(config=None), 5))
    monkeypatch.setattr(pr, "ensure_local_bypass", lambda: None)

    cfg = ModelConfig(alias="m", display_name="m", vendor="v", base_url="http://127.0.0.1:1/v1", model="m")
    result = pr.run_public_suite(cfg, "gpqa_diamond", {}, repeats=2, log_dir=Path("."))
    assert seen["epochs"] == 2
    assert result["repeats"] == 2


def test_execute_category_passes_plan_repeats_to_public_suite(tmp_path: Path, monkeypatch):
    """execute_category 把计划里的重复次数、单题时限、有效题下限原样传给公开层 runner。"""
    from benchmine.plan import CategoryPlan

    seen: dict[str, Any] = {}

    def fake_run_public_suite(model_cfg, suite_id, suite_cfg, **kwargs):
        seen.update(kwargs)
        seen["suite_cfg"] = suite_cfg
        return {"category": suite_id, "score": 0.5, "score_measured": True, "task_count": 2}

    monkeypatch.setattr(cr, "run_public_suite", fake_run_public_suite)
    cat = CategoryPlan(
        category="gpqa_diamond",
        display_name="GPQA Diamond",
        layer="public",
        limit=4,
        repeats=3,
        required=True,
        est_sec=10.0,
    )
    cr.execute_category(
        _model(),
        cat,
        root=tmp_path,
        bench_cfg=_bench_cfg(),
        overrides={"limit": 4},
    )
    assert seen["repeats"] == 3
    assert seen["request_timeout_sec"] == 900
    assert seen["min_graded_samples"] == 3
    assert seen["min_graded_ratio"] == 0.5
    # 公开层共用默认值要铺到套件配置里（输出额度、单题时限）
    assert seen["suite_cfg"]["max_tokens"] == 16384
    assert seen["suite_cfg"]["sample_time_limit_sec"] == 900


def test_execute_category_survives_a_public_config_without_the_new_keys(tmp_path: Path, monkeypatch):
    """老配置（没有 max_tokens / 时限 / 下限这些键）也不能拿 None 去盖内置默认值。"""
    from benchmine.plan import CategoryPlan

    seen: dict[str, Any] = {}

    def fake_run_public_suite(model_cfg, suite_id, suite_cfg, **kwargs):
        seen.update(kwargs)
        seen["suite_cfg"] = suite_cfg
        return {"category": suite_id, "score": 0.5, "score_measured": True, "task_count": 2}

    monkeypatch.setattr(cr, "run_public_suite", fake_run_public_suite)
    cat = CategoryPlan(
        category="gpqa_diamond",
        display_name="GPQA Diamond",
        layer="public",
        limit=4,
        repeats=1,
        required=True,
        est_sec=10.0,
    )
    cr.execute_category(
        _model(),
        cat,
        root=tmp_path,
        bench_cfg={"public": {"gpqa_diamond": {"limit": 4}}},
        overrides={},
    )
    assert seen["request_timeout_sec"] == pr.DEFAULT_REQUEST_TIMEOUT_SEC
    assert "max_tokens" not in seen["suite_cfg"]
    assert seen["min_graded_samples"] == pr.DEFAULT_MIN_GRADED_SAMPLES


# ==============================================================================
# 5. 报告要看得见环境错误与「无结论」
# ==============================================================================


def test_report_lists_env_errors_and_no_conclusion():
    """成绩单：超时的题列成环境错误表，有效题太少的类目标「无结论」。"""
    run_data = {
        "model_alias": "m1",
        "model_display_name": "模型一",
        "model_id": "m1",
        "finished_at": "2026-12-11T09:00:00",
        "total_elapsed_sec": 60.0,
        "overall_score": 0.5,
        "categories": [
            {
                "category": "livecodebench",
                "display_name": "LiveCodeBench",
                "layer": "public",
                "score": 0.0,
                "score_measured": False,
                "task_count": 10,
                "graded_task_count": 3,
                "repeats": 1,
                "avg_elapsed_sec": 900.0,
                "errors": 0,
                "env_errors": 7,
                "insufficient_samples": True,
                "no_conclusion_reason": "只测到 3/10 道题",
                "env_error_records": [
                    {"task_id": "abc400_d", "kind": TIMEOUT, "detail": "单题被框架掐断（限制类型 time，额度 150.0）"}
                ],
            }
        ],
    }
    md = render_markdown_report(run_data, {})
    assert "无结论" in md
    assert "## 二、环境错误" in md
    assert "abc400_d" in md
    assert "timeout" in md
    # 明细表要有「有效题」和「环境错误」两列，读报告的人一眼看得出被吞了几道题
    assert "| 有效题 |" in md and "| 环境错误 |" in md


def test_comparison_table_shows_no_conclusion_instead_of_a_dash():
    """并排对比表里，有效题太少的格子写「无结论」，不是一个让人猜的 "-"。"""
    run = cr.ModelRun(
        alias="m1",
        run_data={
            "total_elapsed_sec": 10.0,
            "categories": [
                {
                    "category": "livecodebench",
                    "display_name": "LiveCodeBench",
                    "score": 0.0,
                    "score_measured": False,
                    "insufficient_samples": True,
                    "task_count": 10,
                    "graded_task_count": 3,
                    "avg_elapsed_sec": 1.0,
                    "errors": 0,
                }
            ],
        },
        skipped=[],
    )
    table = cr.render_comparison_table([run])
    assert "无结论" in table


def test_env_error_summary_counts_timeouts(monkeypatch, capsys):
    """终端摘要：超时条数要如实报出来（以前这里是「环境错误 0」）。"""
    run = cr.ModelRun(
        alias="m1",
        run_data={
            "total_elapsed_sec": 10.0,
            "categories": [
                {
                    "category": "livecodebench",
                    "display_name": "LiveCodeBench",
                    "score": 0.0,
                    "score_measured": False,
                    "insufficient_samples": True,
                    "task_count": 10,
                    "graded_task_count": 3,
                    "env_errors": 7,
                    "env_error_counts": {TIMEOUT: 7},
                    "env_error_records": [
                        {"task_id": f"q{i}", "repeat": 1, "kind": TIMEOUT, "detail": "单题被框架掐断"} for i in range(7)
                    ],
                }
            ],
        },
        skipped=[],
    )
    text = cr.render_env_errors([run])
    assert "7 次环境问题" in text
    assert "timeout×7" in text
    assert "有效题 3/10" in text


# ==============================================================================
# 小工具
# ==============================================================================


def _model():
    from benchmine.config import ModelConfig

    return ModelConfig(alias="m", display_name="m", vendor="v", base_url="http://127.0.0.1:1/v1", model="m")


def _bench_cfg(public_repeats: int = 1) -> dict[str, Any]:
    return {
        "public": {
            "gpqa_diamond": {"limit": 12},
            "livecodebench": {"limit": 10},
            "ifeval": {"limit": 16},
            "max_connections": 1,
            "request_timeout_sec": 900,
            "sample_time_limit_sec": 900,
            "max_tokens": 16384,
            "repeats": public_repeats,
            "min_graded_samples": 3,
            "min_graded_ratio": 0.5,
        },
        "personal": {"coding_dir": "private/coding"},
    }