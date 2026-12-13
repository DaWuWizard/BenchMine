"""HY4 Flash 审查（3/5 分）指出的 7 个问题的回归测试。

一条测试对应一个修复点，防止以后改回去：
  1. --only 子集不能跟全量基线比；基线 σ=0 时掉一题不判降质
  2. 逐题对比要跳过没测到的题（环境错误不算「以前对现在错」）
  3. 提前停减题后，总分只按共有的同题类目算
  4. add 只写 private/，敏感素材试做只能走本机模型
  5. 题库指纹要把题面算进去，并写进每次成绩
  6. pi 非零退出算环境错误，不算模型答错
  7. history 趋势取最新 N 条
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import cli, quick, web_report  # noqa: E402
from benchmine.add_task import DraftSource, TaskDraft, assert_source_allowed, trial_run  # noqa: E402
from benchmine.bench_version import question_fingerprint  # noqa: E402
from benchmine.coding_runner import run_coding_eval  # noqa: E402
from benchmine.compare_runner import (  # noqa: E402
    ModelRun,
    build_comparison,
    common_category_scores,
    render_comparison_table,
)
from benchmine.history import HistoryStore  # noqa: E402
from benchmine.plan import CategorySpec  # noqa: E402
from benchmine.scoring import TOOL_FAILURE, build_category_result, category_score, finalize_items  # noqa: E402


# ==============================================================================
# 1. --only 子集 vs 全量基线；σ 下限
# ==============================================================================


def _model_cfg(alias: str, base_url: str):
    from benchmine.client import ModelConfig

    return ModelConfig(alias=alias, display_name=alias, vendor="本地", base_url=base_url, model=alias)


def _result(**kw) -> quick.QuickResult:
    base = dict(
        model_alias="qwen4",
        channel="magpie/omlx",
        started_at="2026-12-09T10:00:00",
        elapsed_sec=1.0,
        score=0.9,
        correct=18,
        total=20,
        latency_sec=1.0,
        output_chars=100.0,
        reasoning_chars=10.0,
        refusals=0,
        format_errors=0,
    )
    base.update(kw)
    return quick.QuickResult(**base)


def _baseline(**kw) -> quick.Baseline:
    base = dict(
        model_alias="qwen4",
        channel="magpie/omlx",
        runs=3,
        mean_score=0.9,
        std_score=0.02,
        mean_latency_sec=1.0,
        mean_output_chars=100.0,
        anchor_count=20,
        fingerprint="abc123",
        task_key="fullkey",
    )
    base.update(kw)
    return quick.Baseline(**base)


def test_subset_run_is_not_compared_with_full_set_baseline():
    """--only 跑 3 道题时，不能拿全量 20 道题的基线判降质。"""
    subset = _result(total=3, correct=1, score=0.333, task_key="subsetkey", fingerprint="abc123")
    verdict = quick.judge_verdict(subset, _baseline())
    assert verdict.verdict == quick.VERDICT_NO_BASELINE
    assert any("两套题不一样" in text for text in verdict.reasons)

    # 同一套题的基线就可以比
    same = quick.judge_verdict(_result(score=0.9, task_key="subsetkey"), _baseline(task_key="subsetkey"))
    assert same.verdict == quick.VERDICT_NORMAL


def test_zero_sigma_baseline_does_not_call_one_lost_question_degraded():
    """基线三次成绩相同（σ=0）时，掉一道题不该直接判降质。"""
    flat = _baseline(std_score=0.0, mean_score=1.0)
    lost_one = _result(score=0.95, correct=19, total=20, fingerprint="abc123")
    verdict = quick.judge_verdict(lost_one, flat)
    assert verdict.verdict != quick.VERDICT_DEGRADED
    assert verdict.sigma is not None and verdict.sigma <= quick.SUSPECT_SIGMAS
    assert any("最小波动" in text for text in verdict.reasons)


def test_baseline_is_stored_per_question_subset(tmp_path: Path):
    """同一个模型的全量基线和子集基线分开存，互不覆盖。"""
    db = tmp_path / "history.sqlite"
    with HistoryStore(db) as store:
        store.save_baseline(_baseline(task_key="full").to_row())
        store.save_baseline(_baseline(task_key="subset", runs=1, mean_score=0.5, anchor_count=3).to_row())
        assert store.latest_baseline("qwen4", "magpie/omlx", task_key="full")["anchor_count"] == 20
        assert store.latest_baseline("qwen4", "magpie/omlx", task_key="subset")["anchor_count"] == 3
        # 没有这个题集的基线时返回 None，不会退回全量那条
        assert store.latest_baseline("qwen4", "magpie/omlx", task_key="other") is None


# ==============================================================================
# 2. 逐题对比跳过没测到的题
# ==============================================================================


def test_env_error_question_is_not_counted_as_regression():
    """这次因为 429 没测到的题，不算「以前对现在错」。"""
    before = [{"task_id": "A01", "title": "算错", "graded": 1, "score": 1.0}]
    after = [{"id": "A01", "title": "算错", "graded": False, "score": None, "detail": "429 too many requests"}]
    assert quick.per_question_diff(before, after) == []

    # 上一次没测到也一样跳过
    prev_unmeasured = [{"task_id": "A01", "title": "算错", "graded": 0, "score": None}]
    now_ok = [{"id": "A01", "title": "算错", "graded": True, "score": 1.0}]
    assert quick.per_question_diff(prev_unmeasured, now_ok) == []

    # 真答错的还是要报出来
    real = [{"id": "A01", "title": "算错", "graded": True, "score": 0.0, "detail": "答案不对"}]
    assert [r["task_id"] for r in quick.per_question_diff(before, real)] == ["A01"]


# ==============================================================================
# 3. 提前停之后总分怎么比
# ==============================================================================


def _run(alias: str, cats: list[tuple[str, float, int]]) -> ModelRun:
    categories = [
        {
            "category": name,
            "layer": "public",
            "display_name": name,
            "score": score,
            "score_measured": True,
            "task_count": count,
            "graded_task_count": count,
        }
        for name, score, count in cats
    ]
    return ModelRun(
        alias=alias,
        run_data={"model_alias": alias, "total_elapsed_sec": 60.0, "categories": categories},
    )


def test_early_stop_totals_only_use_shared_same_size_categories():
    """提前停减题后，总分只按「大家都测到且题数一样」的类目算。"""
    a = _run("qwen4", [("gpqa_diamond", 0.9, 12), ("ifeval", 0.8, 10)])
    b = _run("hy4", [("gpqa_diamond", 0.6, 12), ("ifeval", 1.0, 5)])  # ifeval 被减到 5 题

    rows = build_comparison([a, b])
    by_cat = {row["category"]: row for row in rows}
    assert by_cat["gpqa_diamond"]["same_questions"] is True
    assert by_cat["gpqa_diamond"]["winner"] == "qwen4"
    # 题数不同：不判「该用谁」
    assert by_cat["ifeval"]["same_questions"] is False
    assert by_cat["ifeval"]["winner"] is None
    assert by_cat["ifeval"]["task_counts"] == {"qwen4": 10, "hy4": 5}

    # 总分只按 gpqa_diamond 算，不会被「5 道题满分」抬高
    totals = common_category_scores([a, b])
    assert totals == {"qwen4": 0.9, "hy4": 0.6}

    text = render_comparison_table([a, b])
    assert "题数不同" in text
    # 总分标签写明只按同批题（大家都判过分的同一批题）算
    assert "同批题" in text


def test_comparison_table_shows_question_counts():
    """表格里要看得出每个分数是几道题测出来的。"""
    a = _run("qwen4", [("ifeval", 0.8, 10)])
    b = _run("hy4", [("ifeval", 1.0, 5)])
    text = render_comparison_table([a, b])
    assert "80.0%(10题)" in text and "100.0%(5题)" in text


# ==============================================================================
# 4. add 只写 private/、敏感素材试做只能本机
# ==============================================================================


def test_sensitive_source_refuses_cloud_trial_model():
    """从真实项目挖的题，试做不能走云端模型。"""
    source = DraftSource(kind="repo", label="某个真实项目的 PR", text="内部订单服务的分表逻辑", sensitive=True)
    local = _model_cfg("qwen4", "http://127.0.0.1:3425/v1")
    cloud = _model_cfg("hy4", "https://api.example.com/v1")

    assert_source_allowed(source, local)  # 本机：放行
    with pytest.raises(PermissionError):
        assert_source_allowed(source, cloud)  # 云端：拒绝


def test_add_refuses_dest_outside_private(tmp_path: Path, capsys):
    """add --dest examples 会被拒绝：私人题不能写进仓库。"""
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "models": {"qwen4": {"model": "qwen4", "base_url": "http://127.0.0.1:3425/v1"}},
                "judge": {"model": "judge", "base_url": "http://127.0.0.1:3425/v1"},
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    bench = yaml.safe_load(Path("configs/benchmarks.yaml").read_text(encoding="utf-8"))
    bench.setdefault("personal", {})["zh_report_file"] = "private/zh_report/tasks.yaml"
    (cfg / "benchmarks.yaml").write_text(yaml.safe_dump(bench, allow_unicode=True), encoding="utf-8")

    args = type(
        "Args",
        (),
        {
            "type": "zh_report",
            "describe": "把内部周报改写成一篇文章",
            "from_repo": "",
            "pr": "",
            "from_chat": "",
            "task_model": "",
            "trial_model": "",
            "no_trial": True,
            "dest": "examples/zh_report",
            "yes": True,  # 就算说了 yes 也不许写进仓库
            "non_interactive": True,
        },
    )()
    assert cli._cmd_add(args, tmp_path) == 2
    assert "只写 private/" in capsys.readouterr().err


# ==============================================================================
# 5. 题库指纹要算题面
# ==============================================================================


def _bench_with_one_personal_task(root: Path, prompt: str) -> dict:
    tasks_dir = root / "private" / "zh_report"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "tasks.yaml").write_text(
        yaml.safe_dump({"tasks": [{"id": "Z01", "title": "写周报", "prompt": prompt}]}, allow_unicode=True),
        encoding="utf-8",
    )
    return {"personal": {"zh_report_file": "private/zh_report/tasks.yaml"}, "public": {}, "tiers": {}}


def test_fingerprint_changes_when_only_the_question_text_changes(tmp_path: Path):
    """题号没变、题干改了，也要算换题（指纹变化）。"""
    before = question_fingerprint(tmp_path, _bench_with_one_personal_task(tmp_path, "写一份本周的数据周报"))
    after = question_fingerprint(tmp_path, _bench_with_one_personal_task(tmp_path, "写一份本周的用户增长周报"))
    assert before != after

    # 题面一模一样时指纹稳定，不会每次都变
    assert question_fingerprint(tmp_path, _bench_with_one_personal_task(tmp_path, "写一份本周的用户增长周报")) == after


def test_run_records_the_bench_fingerprint(tmp_path: Path):
    """每次成绩都要带上题库指纹，事后才知道比的是不是同一套题。"""
    db = tmp_path / "history.sqlite"
    run_data = {
        "model_alias": "qwen4",
        "bench_version": "2026.12.09-r1",
        "bench_fingerprint": "deadbeef1234",
        "started_at": "2026-12-09T10:00:00",
        "finished_at": "2026-12-09T10:05:00",
        "total_elapsed_sec": 1.0,
        "overall_score": 0.5,
        "categories": [],
    }
    with HistoryStore(db) as store:
        store.record_run(run_data)
        row = store.latest_run("qwen4")
    assert row["bench_fingerprint"] == "deadbeef1234"
    assert row["bench_version"] == "2026.12.09-r1"


# ==============================================================================
# 6. pi 非零退出算环境错误
# ==============================================================================


def test_pi_non_zero_exit_is_an_env_error_not_a_wrong_answer(monkeypatch, tmp_path: Path):
    """pi 挂了（429/超时/崩溃）不能记成答错，要把这一题作废。"""
    coding_dir = tmp_path / "private" / "coding"
    task_dir = coding_dir / "bugfix"
    task_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'id = "C01"\ntitle = "修个 bug"\nrepo_path = ""\nbase_commit = ""\ntest_cmd = "pytest"\n'
        'expected_test_count = 1\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("把 off-by-one 修掉\n", encoding="utf-8")

    import benchmine.coding_runner as cr

    # 这条测的是「pi 非零退出算环境错误」，与沙盒是否可用无关：把探测固定成可用
    monkeypatch.setattr(cr, "probe_sandbox", lambda: "/usr/bin/sandbox-exec")
    monkeypatch.setattr(cr.TaskSandbox, "validate", lambda self: None)
    monkeypatch.setattr(cr, "_prepare_isolated_repo", lambda task, workdir: workdir.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(
        cr,
        "_run_pi_agent",
        lambda *a, **k: (1, "", "Error: 429 Too Many Requests"),
    )
    monkeypatch.setattr(cr, "_test_paths", lambda *_: (Path("tests/test_fixture.py"),))
    monkeypatch.setattr(cr, "_discover_pytest_config", lambda *_: None)
    monkeypatch.setattr(cr, "_trusted_expectation", lambda *_: 1)
    monkeypatch.setattr(cr, "_run_acceptance_tests", lambda *a, **k: (True, "ok"))

    from benchmine.client import ModelConfig

    cat = run_coding_eval(_model_cfg("qwen4", "http://127.0.0.1:3425/v1"), coding_dir, repeats=1)

    # 一道题都没测成：分数是「没测到」，不是 0 分
    assert cat["score_measured"] is False
    assert cat["graded_task_count"] == 0
    assert cat["env_errors"] == 1
    assert cat["env_error_counts"] == {"rate_limit": 1}
    assert cat["errors"] == 0  # 不算答错


def test_tool_failure_kind_is_excluded_from_scoring():
    """工具故障也算环境错误，不该把类目分数拉到 0。"""
    items = [
        {"id": "C01", "attempts": [{"passed": False, "score": 0.0, "env_error": True, "env_error_kind": TOOL_FAILURE}]}
    ]
    finalized = finalize_items(items)
    assert finalized[0]["graded"] is False
    assert category_score(finalized) is None


# ==============================================================================
# 7. 趋势取最新 N 条
# ==============================================================================


def test_score_trend_returns_the_latest_n_runs(tmp_path: Path):
    """跑了 10 次以后，趋势要取最新的 3 次（旧的不要）。"""
    db = tmp_path / "history.sqlite"
    with HistoryStore(db) as store:
        for i in range(10):
            store.record_run(
                {
                    "model_alias": "qwen4",
                    "started_at": f"2026-12-{i + 1:02d}T10:00:00",
                    "finished_at": f"2026-12-{i + 1:02d}T10:05:00",
                    "overall_score": round(0.5 + i * 0.01, 4),
                    "categories": [],
                }
            )
        points = store.score_trend("qwen4", limit=3)

    assert len(points) == 3
    # 最新三条是 12-08 / 12-09 / 12-10，按时间正序返回
    assert [str(p["finished_at"])[:10] for p in points] == ["2026-12-08", "2026-12-09", "2026-12-10"]
    assert points[-1]["score"] == pytest.approx(0.59)


def test_category_trend_also_takes_latest(tmp_path: Path):
    """按类目看趋势时同样取最新的 N 条。"""
    db = tmp_path / "history.sqlite"
    with HistoryStore(db) as store:
        for i in range(5):
            run_id = store.record_run(
                {
                    "model_alias": "qwen4",
                    "started_at": f"2026-12-{i + 1:02d}T10:00:00",
                    "finished_at": f"2026-12-{i + 1:02d}T10:05:00",
                    "overall_score": 0.5,
                    "categories": [
                        {
                            "category": "ifeval",
                            "layer": "public",
                            "display_name": "IFEval",
                            "score": 0.5 + i * 0.05,
                            "score_measured": True,
                            "task_count": 4,
                        }
                    ],
                }
            )
            assert run_id > 0
        points = store.score_trend("qwen4", category="ifeval", limit=2)
    assert [str(p["finished_at"])[:10] for p in points] == ["2026-12-04", "2026-12-05"]


def test_history_and_diff_exclude_unmeasured_scores(tmp_path: Path):
    import json

    from benchmine.report import compare_two_runs

    empty = {"category": "coding", "score": 0.0, "score_measured": False, "task_count": 1, "graded_task_count": 0}
    measured = {**empty, "score_measured": True, "graded_task_count": 1}
    with HistoryStore(tmp_path / "results.sqlite") as store:
        legacy = store.record_run({"model_alias": "fixture", "categories": [empty]})
        # Older databases stored 0.0 together with score_measured=0.
        store.conn.execute("UPDATE categories SET score = 0 WHERE run_id = ?", (legacy,))
        store.record_run({"model_alias": "fixture", "categories": [measured]})
        assert [item["score"] for item in store.score_trend("fixture", category="coding")] == [0.0]
        assert store.run_categories(legacy)[0]["graded_task_count"] == 0
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"model_alias": "fixture", "categories": [empty]}), encoding="utf-8")
    b.write_text(json.dumps({"model_alias": "fixture", "categories": [{**measured, "score": 1.0}]}), encoding="utf-8")
    comparison = compare_two_runs(a, b)
    assert not comparison["passed"]
    assert comparison["categories"] == []
    assert comparison["unmeasured_categories"] == ["coding"]
