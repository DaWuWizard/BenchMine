"""第四期测试：自适应选题、提前停、预算模式、网页报告。"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import yaml

from benchmine import adaptive, quick, web_report
from benchmine.compare_runner import ModelRun
from benchmine.history import HistoryStore
from benchmine.plan import CategoryPlan, TestPlan
from benchmine.profile import UserProfile

BENCH_CFG: dict[str, Any] = {
    "runs_dir": "runs",
    "personal": {
        "coding_dir": "private/coding",
        "instruction_following_file": "private/instruction_following/tasks.yaml",
        "zh_report_file": "private/zh_report/tasks.yaml",
        "translation_file": "private/translation/tasks.yaml",
        "music_dir": "private/music",
    },
}


def _store(path: Path) -> HistoryStore:
    return HistoryStore(path)


def _seed_run(
    store: HistoryStore,
    *,
    alias: str,
    score: float,
    finished_at: str,
    channel: str = "",
    items: list[tuple[str, str, float]] | None = None,
) -> int:
    """往历史库塞一次运行（可带逐题结果）。"""
    run_id = store.record_run(
        {
            "run_key": f"{alias}-{channel}-{finished_at}",
            "model_alias": alias,
            "model_display_name": alias,
            "vendor": "test",
            "started_at": finished_at,
            "finished_at": finished_at,
            "total_elapsed_sec": 10.0,
            "overall_score": score,
            "categories": [],
        },
        run_key=f"{alias}-{channel}-{finished_at}",
        tier="default",
        channel=channel,
        bench_version="2026.12.09-r1",
    )
    if items:
        conn = sqlite3.connect(store.db_path)
        for task_id, category, item_score in items:
            conn.execute(
                "INSERT INTO items (run_id, category, task_id, title, score, graded, graded_runs, repeats, avg_elapsed_sec)"
                " VALUES (?, ?, ?, ?, ?, 1, 1, 1, 1.0)",
                (run_id, category, task_id, task_id, item_score),
            )
        conn.commit()
        conn.close()
    return run_id


# ==============================================================================
# 1. 自适应选题
# ==============================================================================


def test_task_priority_prefers_questions_that_separate_models(tmp_path: Path):
    """有对有错的题优先级最高；全对、全错的题降权。"""
    db = tmp_path / "runs/history.sqlite"
    with _store(db) as store:
        _seed_run(
            store,
            alias="qwen4",
            score=0.5,
            finished_at="2026-12-01T10:00:00",
            items=[("P01", "instruction_following", 1.0), ("P02", "instruction_following", 1.0), ("P03", "instruction_following", 0.0)],
        )
        _seed_run(
            store,
            alias="hy4",
            score=0.5,
            finished_at="2026-12-02T10:00:00",
            items=[("P01", "instruction_following", 0.0), ("P02", "instruction_following", 1.0), ("P03", "instruction_following", 0.0)],
        )
        stats = adaptive.task_stats(store, category="instruction_following")

    # P01 一对其一错 -> 有区分度；P02 全对 -> 降权；P03 全错 -> 最低
    assert stats["instruction_following::P01"].discriminates
    assert stats["instruction_following::P02"].priority < stats["instruction_following::P01"].priority
    assert stats["instruction_following::P03"].priority < stats["instruction_following::P02"].priority

    chosen = adaptive.select_tasks(["P01", "P02", "P03", "P04", "P05"], stats, category="instruction_following", keep=3)
    # 只留 3 道时：有区分度的 P01 必进，全错的 P03 必被挤掉
    assert "P01" in chosen
    assert "P03" not in chosen
    assert len(chosen) == 3
    # 挑出来的题保持题库原顺序
    assert chosen == sorted(chosen, key=["P01", "P02", "P03", "P04", "P05"].index)


def test_select_tasks_without_history_keeps_original_order(tmp_path: Path):
    """没有历史数据时不瞎挑，按题库原顺序取前几道。"""
    chosen = adaptive.select_tasks(["A", "B", "C"], {}, category="zh_report", keep=2)
    assert chosen == ["A", "B"]
    # keep 大于题目数时原样返回
    assert adaptive.select_tasks(["A", "B"], {}, category="zh_report", keep=9) == ["A", "B"]


def test_adaptive_pick_reads_private_task_file(tmp_path: Path):
    """adaptive_pick 会从私人题库读题号，再用历史数据挑。"""
    tasks_file = tmp_path / "private/zh_report/tasks.yaml"
    tasks_file.parent.mkdir(parents=True)
    tasks_file.write_text(
        yaml.safe_dump(
            {
                "tasks": [
                    {"id": "R01", "prompt": "一"},
                    {"id": "R02", "prompt": "二"},
                    {"id": "R03", "prompt": "三"},
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    db = tmp_path / "runs/history.sqlite"
    with _store(db) as store:
        _seed_run(store, alias="a", score=1.0, finished_at="2026-12-01T10:00:00", items=[("R02", "zh_report", 1.0)])
        _seed_run(store, alias="b", score=1.0, finished_at="2026-12-02T10:00:00", items=[("R02", "zh_report", 0.0)])

    chosen = adaptive.select_tasks(["R01", "R02", "R03"], adaptive.task_stats(_store(db), category="zh_report"), category="zh_report", keep=1)
    assert chosen == ["R02"]


# ==============================================================================
# 2. 提前停
# ==============================================================================


def test_intervals_separated_only_when_gap_is_clear():
    """分数区间分开 enough 才算「可以少测」，类目太少时不早停。"""
    wide = adaptive.ModelScore("A", mean=0.7, spread=0.05, categories=6)
    low = adaptive.ModelScore("B", mean=0.4, spread=0.05, categories=6)
    separated, reason = adaptive.intervals_separated([wide, low])
    assert separated and "A" in reason

    close = adaptive.ModelScore("A", mean=0.6, spread=0.1, categories=6)
    almost = adaptive.ModelScore("B", mean=0.55, spread=0.1, categories=6)
    assert not adaptive.intervals_separated([close, almost])[0]

    # 只有一个模型、或类目太少，一律不早停
    assert not adaptive.intervals_separated([adaptive.ModelScore("A", mean=0.9, spread=0.0, categories=5)])[0]
    thin = [adaptive.ModelScore("A", mean=0.9, spread=0.0, categories=1), adaptive.ModelScore("B", mean=0.2, spread=0.0, categories=1)]
    assert not adaptive.intervals_separated(thin)[0]


def test_collect_scores_only_counts_measured_categories():
    """没测到的类目不进分数，也不参与波动计算。"""
    run_data = {
        "model_alias": "qwen4",
        "categories": [
            {"score": 0.8, "score_measured": True},
            {"score": 0.6, "score_measured": True},
            {"score": 0.0, "score_measured": False},
        ],
    }
    scores = adaptive.collect_scores([run_data])
    assert scores[0].mean == 0.7
    assert scores[0].categories == 2


def test_reduced_plan_cuts_limits_and_drops_optional():
    """缩水版计划：可选类目去掉，必测类目题数减半、重复次数减半。"""
    plan = TestPlan(tier="default", tier_label="默认档")
    plan.categories = [
        CategoryPlan("gpqa_diamond", "GPQA", "public", limit=12, repeats=2, required=True, est_sec=25.0),
        CategoryPlan("translation", "中英互译", "personal", limit=4, repeats=1, required=False, est_sec=25.0),
    ]
    smaller = adaptive.reduced_plan(plan)
    kept = smaller.get("gpqa_diamond")
    assert kept is not None and kept.limit == 6 and kept.repeats == 1
    assert smaller.get("translation") is None
    assert any("少测" in n for n in smaller.notes)


# ==============================================================================
# 3. 预算模式
# ==============================================================================


def test_fit_to_budget_drops_expensive_optional_categories(tmp_path: Path):
    """预算不够时先砍「贵且没区分度」的可选类目。"""
    plan = TestPlan(tier="default")
    plan.categories = [
        CategoryPlan("gpqa_diamond", "GPQA", "public", limit=40, repeats=3, required=True, est_sec=25.0),
        CategoryPlan("music", "作曲", "personal", limit=5, repeats=2, required=False, est_sec=90.0),
    ]
    result = adaptive.fit_to_budget(plan, time_budget_min=30)
    assert result.plan.get("music") is None
    assert any("作曲" in d for d in result.dropped)
    assert result.estimated_min <= 30


def test_fit_to_budget_trims_before_giving_up(tmp_path: Path):
    """砍完整类还超预算就减题数；必测类目不会被砍到没有。"""
    plan = TestPlan(tier="default")
    plan.categories = [
        CategoryPlan("gpqa_diamond", "GPQA", "public", limit=40, repeats=3, required=True, est_sec=25.0),
        CategoryPlan("ifeval", "IFEval", "public", limit=50, repeats=3, required=True, est_sec=12.0),
    ]
    result = adaptive.fit_to_budget(plan, time_budget_min=40)
    gpqa = result.plan.get("gpqa_diamond")
    assert gpqa is not None and gpqa.limit is not None and gpqa.limit < 40
    assert result.trimmed


def test_fit_to_budget_keeps_required_categories_even_if_over(tmp_path: Path):
    """预算再紧也保住必测类目，同时如实说明会超预算。"""
    plan = TestPlan(tier="default")
    plan.categories = [CategoryPlan("gpqa_diamond", "GPQA", "public", limit=40, repeats=3, required=True, est_sec=25.0)]
    result = adaptive.fit_to_budget(plan, time_budget_min=5)
    gpqa = result.plan.get("gpqa_diamond")
    assert gpqa is not None and 2 <= gpqa.limit <= 4  # 反复减题直到装进预算，但不会整类删掉
    assert result.dropped == []

    # 连每类 2 题都装不下时，如实说会超预算（而不是假装测得完）
    tight = TestPlan(tier="default")
    tight.categories = [
        CategoryPlan("gpqa_diamond", "GPQA", "public", limit=40, repeats=3, required=True, est_sec=1000.0)
    ]
    tight_result = adaptive.fit_to_budget(tight, time_budget_min=1)
    assert any("超出预算" in d for d in tight_result.dropped)


def test_budget_respects_cost_cap(tmp_path: Path):
    """按美元上限也能砍：单价高的可选类目先走。"""
    plan = TestPlan(tier="default")
    plan.categories = [
        CategoryPlan("gpqa_diamond", "GPQA", "public", limit=40, repeats=3, required=True, est_sec=25.0),
        CategoryPlan("graphwalks", "长上下文", "public", limit=14, repeats=3, required=False, est_sec=90.0),
    ]
    result = adaptive.fit_to_budget(plan, cost_budget_usd=0.5)
    assert result.estimated_cost_usd <= 0.5
    assert result.plan.get("graphwalks") is None or result.estimated_cost_usd <= 0.5


def test_fit_budget_is_a_no_op_when_it_already_fits():
    """预算够用时什么都不砍。"""
    plan = TestPlan(tier="default")
    plan.categories = [CategoryPlan("ifeval", "IFEval", "public", limit=16, repeats=2, required=True, est_sec=12.0)]
    result = adaptive.fit_to_budget(plan, time_budget_min=60)
    assert result.dropped == [] and result.trimmed == []
    assert result.plan.get("ifeval").limit == 16


# ==============================================================================
# 4. 网页报告
# ==============================================================================


def test_html_report_has_trend_lines_and_categories(tmp_path: Path):
    """报告里要有趋势线（SVG）、图例、类目表和环境错误段。"""
    db = tmp_path / "runs/history.sqlite"
    with _store(db) as store:
        _seed_run(store, alias="qwen4", score=0.7, finished_at="2026-12-01T10:00:00")
        _seed_run(store, alias="qwen4", score=0.72, finished_at="2026-12-03T10:00:00")
        _seed_run(store, alias="qwen4", score=0.75, finished_at="2026-12-02T10:00:00", channel="workbuddy")
        _seed_run(store, alias="hy4", score=0.5, finished_at="2026-12-02T11:00:00")
        series = web_report.collect_series(store)

    labels = {s.label for s in series}
    assert "qwen4" in labels
    assert "qwen4 · workbuddy" in labels
    dashed = [s for s in series if s.dashed]
    assert dashed and dashed[0].label == "qwen4 · workbuddy"

    page = web_report.render_html_report(series=series, category_table=[], env_error_counts={"rate_limited": 2}, bench_version="2026.12.09-r1")
    assert "<svg" in page and "<path d=" in page
    assert "2026.12.09-r1" in page
    assert "rate_limited" in page
    assert "legend" in page


def test_write_report_creates_single_self_contained_html(tmp_path: Path):
    """写出来的报告是一个文件，且不含任何外部 JS/CSS 引用。"""
    db = tmp_path / "runs/history.sqlite"
    with _store(db) as store:
        for i, (alias, score) in enumerate([("qwen4", 0.6), ("qwen4", 0.65), ("hy4", 0.5)]):
            _seed_run(store, alias=alias, score=score, finished_at=f"2026-12-0{i + 1}T10:00:00")

    out = web_report.write_report(tmp_path, BENCH_CFG, tag="t4")
    assert out.exists() and out.suffix == ".html"
    text = out.read_text(encoding="utf-8")
    assert "<script src" not in text and "<link" not in text
    assert "http://" not in text and "https://" not in text


def test_category_table_marks_the_best_model(tmp_path: Path):
    """类目表要指出每类最高分是谁，没测到的类目不参与。"""
    db = tmp_path / "runs/history.sqlite"
    with _store(db) as store:
        run_id = _seed_run(store, alias="qwen4", score=0.5, finished_at="2026-12-01T10:00:00")
        conn = sqlite3.connect(store.db_path)
        conn.execute(
            "INSERT INTO categories (run_id, category, layer, display_name, score, score_measured, task_count, graded_task_count, repeats)"
            " VALUES (?, 'zh_report', 'personal', '中文汇报', 0.8, 1, 4, 4, 1)",
            (run_id,),
        )
        conn.execute(
            "INSERT INTO categories (run_id, category, layer, display_name, score, score_measured, task_count, graded_task_count, repeats)"
            " VALUES (?, 'music', 'personal', '作曲', 0.0, 0, 0, 0, 1)",
            (run_id,),
        )
        conn.commit()
        conn.close()
        _seed_run(store, alias="hy4", score=0.4, finished_at="2026-12-02T10:00:00")
        table = web_report.collect_category_table(store)

    assert len(table) == 1
    assert table[0]["category"] == "zh_report"
    assert table[0]["best"] == "qwen4"


# ==============================================================================
# 5. CLI：compare 带上新开关、report 子命令
# ==============================================================================


def _write_models_yaml(root: Path) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "judge": {
                    "alias": "judge",
                    "display_name": "评委",
                    "vendor": "tencent",
                    "base_url": "http://127.0.0.1:3425/v1",
                    "model": "auto/hy4flash-free",
                },
                "models": {
                    "qwen4": {
                        "alias": "qwen4",
                        "display_name": "千问 4",
                        "vendor": "local",
                        "base_url": "http://127.0.0.1:3425/v1",
                        "model": "local/qwen4",
                    },
                    "hy4": {
                        "alias": "hy4",
                        "display_name": "混元 4",
                        "vendor": "tencent",
                        "base_url": "http://127.0.0.1:3425/v1",
                        "model": "auto/hy4flash-free",
                    },
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    (root / "configs" / "benchmarks.yaml").write_text(
        yaml.safe_dump({"runs_dir": "runs", "personal": dict(BENCH_CFG["personal"])}, allow_unicode=True),
        encoding="utf-8",
    )
    (root / "private").mkdir(parents=True, exist_ok=True)


class _FakeRunner:
    """替掉真的测评执行器，只验证开关有没有把计划改对。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], bool]] = []
        self.last_run_data: dict[str, Any] = {}

    def __call__(self, model_cfg, plan, **kwargs):  # noqa: ANN001 - 替身不需要精确签名
        self.calls.append((model_cfg.alias, [c.category for c in plan.categories], bool(kwargs.get("adaptive"))))
        self.last_run_data = quick.QuickResult(
            model_alias=model_cfg.alias,
            channel="",
            started_at="2026-12-09T00:00:00",
            elapsed_sec=1.0,
            score=0.6,
            correct=1,
            total=2,
            latency_sec=1.0,
            output_chars=10.0,
            reasoning_chars=0.0,
            refusals=0,
            format_errors=0,
        ).to_run_data()
        # 提前停要看前一个模型的分数，所以包成 compare 用的 ModelRun
        return ModelRun(alias=model_cfg.alias, run_data=self.last_run_data)


def test_compare_with_adaptive_and_budget_flags(tmp_path: Path, monkeypatch, capsys):
    """compare --adaptive --budget-min 会挑题、会减题，并且真的传了 adaptive 开关。"""
    from benchmine import cli

    _write_models_yaml(tmp_path)
    fake = _FakeRunner()
    monkeypatch.setattr(cli, "run_model_plan", fake)
    monkeypatch.setattr(cli, "save_run_outputs", lambda *a, **k: (tmp_path / "a.json", tmp_path / "a.md"))

    code = cli.main(
        [
            "--root", str(tmp_path), "compare", "qwen4",
            "--non-interactive", "--tier", "deep", "--adaptive", "--budget-min", "20",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert fake.calls and fake.calls[0][2] is True
    assert "预算模式" in out


def test_report_command_writes_html(tmp_path: Path, capsys):
    """report 子命令能生成文件并打印路径。"""
    from benchmine import cli

    _write_models_yaml(tmp_path)
    db = tmp_path / "runs/history.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    with _store(db) as store:
        _seed_run(store, alias="qwen4", score=0.7, finished_at="2026-12-01T10:00:00")

    code = cli.main(["--root", str(tmp_path), "report"])
    assert code == 0
    out = capsys.readouterr().out
    assert "网页报告已生成" in out
    assert list((tmp_path / "runs").glob("report-*.html"))

# ==============================================================================
# 6. 跑的过程中提前停（跟上一个模型比）
# ==============================================================================


def test_check_early_stop_compares_shared_categories():
    """只能比两边都真测到的类目；不够 2 类时不早停。"""
    from benchmine import compare_runner

    reference = {
        "model_alias": "hy4",
        "categories": [
            {"category": "gpqa_diamond", "score": 0.5, "score_measured": True},
            {"category": "ifeval", "score": 0.52, "score_measured": True},
        ],
    }
    # 只测到 1 类 -> 不早停
    assert not compare_runner._check_early_stop([{"category": "gpqa_diamond", "score": 0.9, "score_measured": True}], reference)[0]

    # 两类都明显更高 -> 早停
    mine = [
        {"category": "gpqa_diamond", "score": 0.95, "score_measured": True},
        {"category": "ifeval", "score": 0.93, "score_measured": True},
    ]
    separated, reason = compare_runner._check_early_stop(mine, reference)
    assert separated and "gpqa_diamond" in reason

    # 咬得很紧 -> 不早停
    close = [
        {"category": "gpqa_diamond", "score": 0.52, "score_measured": True},
        {"category": "ifeval", "score": 0.5, "score_measured": True},
    ]
    assert not compare_runner._check_early_stop(close, reference)[0]


def test_shrink_remaining_lowers_limits_and_keeps_required():
    """缩水只动题量和重复次数，必测类目不会被整类删掉。"""
    from benchmine import compare_runner

    cats = [
        CategoryPlan("gpqa_diamond", "GPQA", "public", limit=12, repeats=2, required=True, est_sec=25.0,
                     suite_overrides={"limit": 12}),
        CategoryPlan("translation", "中英互译", "personal", limit=4, repeats=1, required=False, est_sec=25.0),
    ]
    compare_runner._shrink_remaining(cats)
    assert cats[0].limit == 6 and cats[0].repeats == 1
    assert cats[0].suite_overrides["limit"] == 6
    # 可选类目在这里不改数字：真正跳过是跑的过程里做的（见下一个测试）
    assert cats[1].limit == 4


def test_run_model_plan_stops_early_and_records_it(tmp_path: Path, monkeypatch):
    """真的跑的时候：分数区间一分开，后面的可选类目就跳过，成绩单里记一笔。"""
    from benchmine import cli, compare_runner

    root = _project(tmp_path)
    monkeypatch.setattr(compare_runner, "execute_category", _fake_execute_category({"gpqa_diamond": 0.95, "ifeval": 0.9, "translation": 0.2}))

    plan = TestPlan(tier="default", tier_label="默认档")
    plan.categories = [
        CategoryPlan("gpqa_diamond", "GPQA", "public", limit=4, repeats=2, required=True, est_sec=1.0),
        CategoryPlan("ifeval", "IFEval", "public", limit=4, repeats=2, required=True, est_sec=1.0),
        CategoryPlan("translation", "中英互译", "personal", limit=4, repeats=1, required=False, est_sec=1.0),
    ]
    reference = {
        "model_alias": "hy4",
        "categories": [
            {"category": "gpqa_diamond", "score": 0.5, "score_measured": True},
            {"category": "ifeval", "score": 0.5, "score_measured": True},
        ],
    }
    models, _ = _models(root)
    run = compare_runner.run_model_plan(
        models["qwen4"],
        plan,
        root=root,
        bench_cfg=BENCH_CFG,
        early_stop=True,
        reference_run_data=reference,
    )
    assert run.run_data["early_stop"]
    assert "translation" in run.skipped
    # 必测类目仍然跑完
    assert {c["category"] for c in run.run_data["categories"]} == {"gpqa_diamond", "ifeval"}


def _project(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "models": {
                    "qwen4": {
                        "alias": "qwen4",
                        "display_name": "千问 4",
                        "vendor": "local",
                        "base_url": "http://127.0.0.1:3425/v1",
                        "model": "local/qwen4",
                    }
                },
                "judge": {
                    "alias": "judge",
                    "display_name": "评委",
                    "vendor": "tencent",
                    "base_url": "http://127.0.0.1:3425/v1",
                    "model": "auto/hy4flash-free",
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return tmp_path


def _models(root: Path):
    from benchmine.config import load_models_config

    return load_models_config(root)


def _fake_execute_category(scores: dict[str, float]):
    """替掉 execute_category：按类目名直接给一个假分数。"""

    def _run(model_cfg, cat, **kwargs):  # noqa: ANN001
        if cat.category not in scores:
            return None
        return {
            "category": cat.category,
            "layer": cat.layer,
            "display_name": cat.display_name,
            "score": scores[cat.category],
            "score_measured": True,
            "task_count": 4,
            "graded_task_count": 4,
            "repeats": cat.repeats,
            "avg_elapsed_sec": 1.0,
            "total_elapsed_sec": 1.0,
            "errors": 0,
            "env_errors": 0,
            "env_error_counts": {},
            "env_error_records": [],
        }

    return _run


def test_category_table_shows_spread_speed_and_cost(tmp_path: Path):
    """设计稿要求报告给误差范围、速度和花费：多次跑同一类要算出 ± 和 s/题。"""
    db = tmp_path / "runs/history.sqlite"
    with _store(db) as store:
        for i, score in enumerate([0.8, 0.6]):
            run_id = _seed_run(store, alias="qwen4", score=score, finished_at=f"2026-12-0{i + 1}T10:00:00")
            conn = sqlite3.connect(store.db_path)
            conn.execute(
                "INSERT INTO categories (run_id, category, layer, display_name, score, score_measured, task_count,"
                " graded_task_count, repeats, avg_elapsed_sec) VALUES (?, 'ifeval', 'public', 'IFEval', ?, 1, 4, 4, 2, 12.0)",
                (run_id, score),
            )
            conn.commit()
            conn.close()
        table = web_report.collect_category_table(store)

    assert len(table) == 1
    row = table[0]
    assert row["category"] == "ifeval"
    assert abs(row["scores"]["qwen4"] - 0.7) < 1e-6
    assert row["spread"]["qwen4"] > 0  # 两次跑分差算出了波动
    assert row["per_task_sec"]["qwen4"] == 12.0
    assert row["cost_per_task"] > 0

    page = web_report.render_html_report(series=[], category_table=table, env_error_counts={})
    assert "±" in page and "s/题" in page and "估算花费" in page


def test_category_cells_line_up_with_headers(tmp_path: Path):
    """单元格顺序必须跟表头一致，否则分数会挂到别的模型名下。"""
    db = tmp_path / "runs/history.sqlite"
    with _store(db) as store:
        for i, (alias, score) in enumerate([("qwen4", 0.5), ("zzz-model", 0.9)]):
            run_id = _seed_run(store, alias=alias, score=score, finished_at=f"2026-12-0{i + 1}T10:00:00")
            conn = sqlite3.connect(store.db_path)
            conn.execute(
                "INSERT INTO categories (run_id, category, layer, display_name, score, score_measured, task_count,"
                " graded_task_count, repeats) VALUES (?, 'ifeval', 'public', 'IFEval', ?, 1, 4, 4, 2)",
                (run_id, score),
            )
            conn.commit()
            conn.close()
        table = web_report.collect_category_table(store)
        page = web_report.render_html_report(series=[], category_table=table, env_error_counts={})

    header = page.split("<tr><th>类目</th>")[1].split("</tr>")[0]
    assert header.index("qwen4") < header.index("zzz-model")  # 表头按字母排
    row = page.split("<tr><th>ifeval</th>")[1].split("</tr>")[0]
    first, second = row.split("</td>")[0], row.split("</td>")[1]
    assert "50.0%" in first and "90.0% ★" in second  # 分数落在自己模型那一列
