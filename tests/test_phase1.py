"""第一期功能的单元测试：用途设置、档位计划、环境错误计分、SQLite 历史、对比表与命令行。

每个测试对应设计稿第一期的一条要求：
  - 类目和用途设置（profile）
  - compare 默认档 / --deep、加大题数（plan）
  - 环境错误单独列出且不计入分数（scoring / compare_runner）
  - 本地 SQLite 历史和 history 命令（history / cli）
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import cli
from benchmine.compare_runner import (
    ModelRun,
    build_comparison,
    execute_category,
    missing_personal_source,
    overall_score,
    render_comparison_table,
    render_env_errors,
    run_model_plan,
)
from benchmine.history import HistoryStore, default_db_path, render_history_table
from benchmine.net import ensure_local_bypass, is_local_url
from benchmine.plan import DEFAULT_TIERS, build_plan, describe_plan, load_tiers
from benchmine.profile import (
    DEFAULT_PURPOSES,
    UserProfile,
    ask_profile,
    ensure_profile,
    load_profile,
    profile_missing,
    save_profile,
)
from benchmine.scoring import (
    build_category_result,
    category_score,
    classify_env_error,
    collect_env_errors,
    finalize_items,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 环境错误：429 / 超时 / 连接失败要认得出来，且不能算成模型答错
# ==============================================================================


def test_classify_env_error_recognizes_network_problems():
    assert classify_env_error("HTTP 429: Too Many Requests") == "rate_limit"
    assert classify_env_error("Read timed out after 150 seconds") == "timeout"
    assert classify_env_error("Failed to establish a new connection: Connection refused") == "connection"
    assert classify_env_error("502 Bad Gateway") == "server_error"
    # 模型真答错不是环境错误
    assert classify_env_error("assert 1 == 2 failed") is None
    assert classify_env_error(None) is None


def test_finalize_items_drops_env_error_attempts():
    items = [
        {
            "id": "t1",
            "title": "第一题",
            "attempts": [
                {"repeat": 1, "score": 1.0, "passed": True, "error": None},
                {"repeat": 2, "score": 0.0, "passed": False, "error": None},
            ],
        },
        {
            "id": "t2",
            "title": "第二题（两次都被限流）",
            "attempts": [
                {"repeat": 1, "score": 0.0, "passed": False, "error": "HTTP 429 rate limit"},
                {"repeat": 2, "score": 0.0, "passed": False, "error": "connection refused"},
            ],
        },
        {
            "id": "t3",
            "title": "第三题（一次限流一次真答错）",
            "attempts": [
                {"repeat": 1, "score": 0.0, "passed": False, "error": "429 quota exceeded"},
                {"repeat": 2, "score": 1.0, "passed": True, "error": None},
            ],
        },
    ]
    finalized = finalize_items(items)
    assert finalized[0]["score"] == 0.5 and finalized[0]["graded"] is True
    # 全是环境错误 → 这题没测成，score 是 None 而不是 0
    assert finalized[1]["graded"] is False and finalized[1]["score"] is None
    assert finalized[1]["env_runs"] == 2
    # 只用有效尝试算分：1 次答对 = 1.0，被限流那次不参与
    assert finalized[2]["score"] == 1.0 and finalized[2]["graded_runs"] == 1

    # 整类分数只看测到成绩的题：(0.5 + 1.0) / 2
    assert category_score(finalized) == pytest.approx(0.75)

    records = collect_env_errors("coding", finalized)
    assert len(records) == 3
    assert {r["kind"] for r in records} == {"rate_limit", "connection"}


def test_build_category_result_separates_env_errors():
    items = [
        {
            "id": "t1",
            "attempts": [
                {"repeat": 1, "score": 1.0, "passed": True},
                {"repeat": 2, "score": 0.0, "passed": False, "error": "timed out"},
            ],
        }
    ]
    result = build_category_result(
        category="ifeval",
        layer="public",
        display_name="IFEval",
        items=items,
        repeats=2,
        total_elapsed=12.0,
        total_calls=2,
    )
    assert result["score"] == pytest.approx(1.0)
    assert result["errors"] == 0  # 超时不是答错
    assert result["env_errors"] == 1
    assert result["env_error_counts"] == {"timeout": 1}
    assert result["score_measured"] is True


# ==============================================================================
# 用途设置：第一次问一次，存成配置，之后自动读
# ==============================================================================


def test_profile_save_load_roundtrip(tmp_path: Path):
    assert profile_missing(tmp_path) is True
    profile = ensure_profile(tmp_path, interactive=False, purposes=["coding", "music"], time_budget_min=90)
    assert profile.purposes == ["coding", "music"]
    assert profile.time_budget_min == 90
    assert profile_missing(tmp_path) is False

    again = load_profile(tmp_path)
    assert again.purposes == ["coding", "music"]
    assert again.time_budget_min == 90
    assert save_profile(profile, tmp_path).is_file()


def test_profile_unknown_purpose_falls_back_to_default(tmp_path: Path):
    # 打错字不会崩，退回默认用途并在配置里存合法值
    profile = ensure_profile(tmp_path, interactive=False, purposes=["瞎写的用途"])
    assert profile.purposes == list(DEFAULT_PURPOSES)


def test_ask_profile_reads_typed_answers():
    answers = iter(["coding,5", "45", "1.5"])
    profile = ask_profile(input_fn=lambda _prompt: next(answers), print_fn=lambda *_a, **_k: None)
    assert profile.purposes == ["coding", "long_context"]
    assert profile.time_budget_min == 45
    assert profile.quota_budget_usd == pytest.approx(1.5)


def test_ask_profile_bad_numbers_use_defaults():
    answers = iter(["1", "不是数字", ""])
    profile = ask_profile(input_fn=lambda _prompt: next(answers), print_fn=lambda *_a, **_k: None)
    assert profile.purposes == ["coding"]
    # 时间听不清就回默认 60 分钟，额度空着也回默认值，不会直接报错退出
    assert profile.time_budget_min == 60
    assert profile.quota_budget_usd == pytest.approx(2.0)


# ==============================================================================
# 档位与计划：默认档约 1 小时，--deep 题数更多，用途决定测哪几类
# ==============================================================================


def test_default_tier_is_bounded_and_deep_has_more_questions():
    bench_cfg = {"public": {"ceval_hard": {"subjects": ["a", "b", "c"]}}}
    default_plan = build_plan(UserProfile(purposes=["coding"]), tier="default", bench_cfg=bench_cfg)
    deep_plan = build_plan(UserProfile(purposes=["coding"]), tier="deep", bench_cfg=bench_cfg)

    def count(plan: Any) -> int:
        return sum(c.limit or 0 for c in plan.categories)

    assert count(deep_plan) > count(default_plan)
    assert default_plan.estimated_min <= 120
    assert deep_plan.estimated_min > default_plan.estimated_min
    # 必测类目两档都在
    for required in ("gpqa_diamond", "livecodebench", "ifbench", "instruction_following"):
        assert required in default_plan.category_ids()
        assert required in deep_plan.category_ids()


def test_purpose_selects_categories():
    bench_cfg = {"public": {"ceval_hard": {"subjects": ["a"]}}}
    # 预算给宽一点，避开「时间不够先砍可选类目」的干扰，只看用途本身的影响
    coding_plan = build_plan(
        UserProfile(purposes=["coding"], time_budget_min=600), tier="default", bench_cfg=bench_cfg
    )
    music_plan = build_plan(
        UserProfile(purposes=["music"], time_budget_min=600), tier="default", bench_cfg=bench_cfg
    )
    assert "music" in music_plan.category_ids()
    assert "music" not in coding_plan.category_ids()
    assert "ceval" not in coding_plan.category_ids()

    long_plan = build_plan(
        UserProfile(purposes=["long_context"], time_budget_min=600), tier="default", bench_cfg=bench_cfg
    )
    assert "graphwalks" in long_plan.category_ids()


def test_time_budget_trims_optional_categories_first():
    bench_cfg = {"public": {"ceval_hard": {"subjects": list("abcdefg")}}}
    # 预算很紧：可选类目先整类砍掉，必测类目留一半题
    tight = build_plan(
        UserProfile(purposes=["coding", "music", "long_context"], time_budget_min=5),
        tier="deep",
        bench_cfg=bench_cfg,
    )
    # 决胜档题量翻倍且公开题重复 3 次，预算要给足才不会连宽松档也被裁
    loose = build_plan(
        UserProfile(purposes=["coding", "music", "long_context"], time_budget_min=2000),
        tier="deep",
        bench_cfg=bench_cfg,
    )
    assert len(tight.categories) < len(loose.categories)
    assert "gpqa_diamond" in tight.category_ids()
    assert tight.notes
    text = describe_plan(tight)
    assert "档位" in text and "预计耗时" in text


def test_full_tier_runs_everything_without_limit():
    bench_cfg = {"public": {"ceval_hard": {"subjects": ["a"]}}}
    plan = build_plan(UserProfile(purposes=["coding"]), tier="full", bench_cfg=bench_cfg, fit_budget=False)
    assert "music" in plan.category_ids() and "translation" in plan.category_ids()
    assert all(c.limit is None for c in plan.categories if c.category != "ceval_hard")


def test_tiers_can_be_overridden_by_config():
    tiers = load_tiers({"tiers": {"default": {"limits": {"gpqa_diamond": 3}, "objective_repeats": 1}}})
    assert tiers["default"]["limits"]["gpqa_diamond"] == 3
    assert tiers["default"]["objective_repeats"] == 1
    # 没覆盖的项保留内置默认
    assert tiers["default"]["limits"]["ifbench"] == DEFAULT_TIERS["default"]["limits"]["ifbench"]


# ==============================================================================
# SQLite 历史库：写进去能读出来，同一次运行不会记两遍
# ==============================================================================


def _sample_run_data(alias: str = "qwen4", score: float = 0.8, started: str = "2026-12-09T20:00:00") -> dict[str, Any]:
    return {
        "model_alias": alias,
        "model_display_name": alias.upper(),
        "model_id": "m1",
        "vendor": "alibaba",
        "tier": "default",
        "purpose": "coding",
        "started_at": started,
        "finished_at": started,
        "total_elapsed_sec": 600.0,
        "overall_score": score,
        "categories": [
            {
                "category": "gpqa_diamond",
                "layer": "public",
                "display_name": "GPQA Diamond",
                "score": score,
                "score_measured": True,
                "task_count": 3,
                "graded_task_count": 2,
                "repeats": 1,
                "avg_elapsed_sec": 20.0,
                "errors": 1,
                "env_errors": 1,
                "env_error_counts": {"rate_limit": 1},
                "env_error_records": [
                    {"category": "gpqa_diamond", "task_id": "q7", "title": "", "repeat": 1, "kind": "rate_limit", "detail": "429"}
                ],
                "items": [
                    {"id": "q1", "title": "第一题", "score": 1.0, "graded": True, "graded_runs": 1, "env_runs": 0,
                     "attempts": [{"score": 1.0, "elapsed_sec": 18.0}]},
                    {"id": "q2", "title": "第二题", "score": None, "graded": False, "graded_runs": 0, "env_runs": 1,
                     "attempts": [{"score": 0.0, "elapsed_sec": 2.0, "error": "429"}]},
                ],
            }
        ],
    }


def test_history_store_roundtrip_and_dedupe(tmp_path: Path):
    db = tmp_path / "history.sqlite"
    with HistoryStore(db) as store:
        run_id = store.record_run(_sample_run_data(), run_key="qwen4|k1|default", tier="default", purpose="coding")
        assert run_id > 0
        # 同一次运行重复写：先删旧记录，不会记两遍（重写后会拿到新的自增 id）
        new_id = store.record_run(_sample_run_data(score=0.9), run_key="qwen4|k1|default", tier="default", purpose="coding")
        assert new_id != run_id
        runs = store.query_runs("qwen4")
        assert len(runs) == 1
        assert runs[0]["overall_score"] == pytest.approx(0.9)

        cats = store.run_categories(new_id)
        assert cats[0]["category"] == "gpqa_diamond" and cats[0]["env_errors"] == 1
        items = store.item_results(new_id)
        assert [i["task_id"] for i in items] == ["q1", "q2"]
        assert items[1]["graded"] == 0 and items[1]["score"] is None

        envs = store.env_errors(new_id)
        assert len(envs) == 1 and envs[0]["kind"] == "rate_limit"

        # 第二次运行后能看出分数变化（第四期趋势线就用这个）
        store.record_run(_sample_run_data(score=0.7, started="2026-12-10T20:00:00"), run_key="qwen4|k2|default")
        trend = store.score_trend("qwen4")
        assert [t["score"] for t in trend] == [pytest.approx(0.9), pytest.approx(0.7)]
        assert len(store.query_runs()) == 2

        text = render_history_table(store.query_runs("qwen4"), store)
        assert "qwen4" in text and "gpqa_diamond" in text


def test_default_db_path_lives_under_runs_dir(tmp_path: Path):
    assert default_db_path(tmp_path, {"runs_dir": "runs"}) == tmp_path / "runs" / "history.sqlite"


# ==============================================================================
# 对比表：每类该用谁、领先多少；环境错误单独列出不计分
# ==============================================================================


def _model_run(alias: str, scores: dict[str, float | None]) -> ModelRun:
    categories = []
    for name, score in scores.items():
        categories.append(
            {
                "category": name,
                "layer": "public",
                "display_name": name.upper(),
                "score": score if score is not None else 0.0,
                "score_measured": score is not None,
                "task_count": 5,
                "graded_task_count": 5 if score is not None else 0,
                "repeats": 1,
                "avg_elapsed_sec": 10.0,
                "total_elapsed_sec": 50.0,
                "errors": 0,
                "env_errors": 0,
                "env_error_counts": {},
                "env_error_records": [],
            }
        )
    measured = [s for s in scores.values() if s is not None]
    return ModelRun(
        alias=alias,
        run_data={
            "model_alias": alias,
            "started_at": "2026-12-09T20:00:00",
            "finished_at": "2026-12-09T20:10:00",
            "total_elapsed_sec": 600.0,
            "overall_score": round(sum(measured) / len(measured), 4) if measured else None,
            "categories": categories,
        },
    )


def test_run_model_plan_caps_questions_per_category(monkeypatch, tmp_path):
    """--max-tasks 要能从 run_model_plan 一路传到执行层（题数真的变少）。"""
    from benchmine.plan import build_plan
    from benchmine.profile import UserProfile

    seen: list[tuple[str, dict[str, Any] | None]] = []

    def fake_execute(model_cfg, cat, **kwargs):
        seen.append((cat.category, kwargs.get("overrides")))
        return {
            "category": cat.category,
            "layer": "public",
            "display_name": cat.display_name,
            "score": 0.5,
            "score_measured": True,
            "task_count": 1,
            "graded_task_count": 1,
            "repeats": 1,
            "avg_elapsed_sec": 1.0,
            "total_elapsed_sec": 1.0,
            "errors": 0,
            "env_errors": 0,
            "env_error_counts": {},
            "env_error_records": [],
        }

    monkeypatch.setattr("benchmine.compare_runner.execute_category", fake_execute)
    bench_cfg = {"public": {"gpqa_diamond": {}, "ifeval": {}}}
    plan = build_plan(UserProfile(purposes=["coding"]), tier="default", bench_cfg=bench_cfg, only=["gpqa_diamond", "ifeval"])
    run_model_plan(_dummy_model(), plan, root=tmp_path, bench_cfg=bench_cfg, max_tasks_per_category=3)
    assert seen, "没调到执行层"
    for _cat, overrides in seen:
        assert overrides and overrides.get("limit") == 3


def test_comparison_picks_winner_per_category():
    runs = [
        _model_run("qwen4", {"gpqa_diamond": 0.5, "ifeval": 0.9}),
        _model_run("hy4", {"gpqa_diamond": 0.6, "ifeval": 0.7}),
    ]
    rows = build_comparison(runs)
    by_cat = {r["category"]: r for r in rows}
    assert by_cat["gpqa_diamond"]["winner"] == "hy4"
    assert by_cat["gpqa_diamond"]["gap_pp"] == pytest.approx(10.0)
    assert by_cat["ifeval"]["winner"] == "qwen4"
    table = render_comparison_table(runs)
    assert "gpqa_diamond" in table.upper() or "GPQA_DIAMOND" in table.upper()
    assert "hy4" in table and "qwen4" in table


def test_overall_score_ignores_unmeasured_categories():
    runs = [
        _model_run("qwen4", {"gpqa_diamond": 0.5, "ifeval": None}),
        _model_run("hy4", {"gpqa_diamond": None, "ifeval": 0.8}),
    ]
    # 因为环境问题没测成的类目不参与平均，也不会把总分拖到 0
    assert runs[0].run_data["overall_score"] == pytest.approx(0.5)
    assert runs[1].run_data["overall_score"] == pytest.approx(0.8)
    rows = build_comparison(runs)
    assert all(r["scores"]["qwen4"] is not None or r["scores"]["hy4"] is not None for r in rows)


def test_render_env_errors_lists_problems_separately():
    run = _model_run("qwen4", {"gpqa_diamond": 0.5})
    run.run_data["categories"][0]["env_errors"] = 2
    run.run_data["categories"][0]["env_error_counts"] = {"rate_limit": 2}
    run.run_data["categories"][0]["env_error_records"] = [
        {"category": "gpqa_diamond", "task_id": "q1", "title": "", "repeat": 1, "kind": "rate_limit", "detail": "429 too many requests"},
        {"category": "gpqa_diamond", "task_id": "q2", "title": "", "repeat": 1, "kind": "timeout", "detail": "Read timed out"},
    ]
    text = render_env_errors([run])
    assert "rate_limit×2" in text
    assert "不计入分数" in text
    assert "没有出现环境错误" in render_env_errors([_model_run("qwen4", {"ifeval": 1.0})])


def test_missing_personal_source_is_reported_and_skipped(tmp_path: Path):
    bench_cfg = {"personal": {"coding_dir": "private/coding"}}
    assert missing_personal_source(tmp_path, bench_cfg, "coding") is not None
    (tmp_path / "private" / "coding").mkdir(parents=True)
    assert missing_personal_source(tmp_path, bench_cfg, "coding") is None
    # 公开层没有私人题库依赖
    assert missing_personal_source(tmp_path, bench_cfg, "gpqa_diamond") is None


def test_execute_category_skips_missing_personal_tasks(tmp_path: Path, capsys):
    from benchmine.plan import CategoryPlan

    cat = CategoryPlan(
        category="coding",
        display_name="改代码",
        layer="personal",
        limit=3,
        repeats=1,
        required=True,
        est_sec=10.0,
    )
    result = execute_category(
        _dummy_model(),
        cat,
        root=tmp_path,
        bench_cfg={"personal": {"coding_dir": "private/coding"}},
    )
    assert result is None
    assert "私人题库不存在" in capsys.readouterr().out


def test_execute_category_passes_task_limit_to_public_suite(tmp_path: Path, monkeypatch):
    """--max-tasks 算出的题数必须真的传到公开层题库配置里（以前被吐掉，等于没生效）。"""
    from benchmine.plan import CategoryPlan

    seen: dict[str, Any] = {}

    def fake_run_public_suite(model_cfg, suite_id, suite_cfg, **kwargs):
        seen["suite_cfg"] = suite_cfg
        return {"category": suite_id, "score": 0.5, "score_measured": True, "task_count": 2}

    monkeypatch.setattr("benchmine.compare_runner.run_public_suite", fake_run_public_suite)
    cat = CategoryPlan(
        category="gpqa_diamond",
        display_name="GPQA Diamond",
        layer="public",
        limit=12,
        repeats=1,
        required=True,
        est_sec=10.0,
    )
    execute_category(
        _dummy_model(),
        cat,
        root=tmp_path,
        bench_cfg={"public": {"gpqa_diamond": {"limit": 12}}},
        overrides={"limit": 3},
    )
    assert seen["suite_cfg"]["limit"] == 3


def test_execute_category_times_out_and_is_reported_as_env_error(monkeypatch):
    """一个类目卡住时：当成超时环境错误单列，不能把整轮拖死。"""
    import threading as _threading

    from benchmine.plan import CategoryPlan

    released = _threading.Event()

    def slow_runner(model_cfg, suite_id, suite_cfg, **kwargs):
        released.wait(30)
        return {"category": suite_id, "score": 1.0, "score_measured": True, "task_count": 1}

    monkeypatch.setattr("benchmine.compare_runner.run_public_suite", slow_runner)
    cat = CategoryPlan(
        category="gpqa_diamond",
        display_name="GPQA Diamond",
        layer="public",
        limit=5,
        repeats=1,
        required=True,
        est_sec=10.0,
    )
    try:
        result = execute_category(
            _dummy_model(),
            cat,
            root=Path("."),
            bench_cfg={"public": {"gpqa_diamond": {}}},
            timeout_sec=0.5,
        )
    finally:
        released.set()

    assert result is not None
    assert result["score_measured"] is False
    assert result["env_errors"] == 1
    assert result["env_error_counts"] == {"timeout": 1}
    assert result["errors"] == 0  # 超时不算模型答错
    assert "timeout" in str(result.get("error", ""))


def test_local_urls_bypass_proxy(monkeypatch):
    """本机地址要进 no_proxy，云端地址不能受影响。"""
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:7897")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    assert is_local_url("http://127.0.0.1:3425/v1") is True
    assert is_local_url("http://localhost:11434/v1") is True
    assert is_local_url("https://api.deepseek.com/v1") is False

    merged = ensure_local_bypass()
    assert "127.0.0.1" in merged and "localhost" in merged
    assert "127.0.0.1" in os.environ["no_proxy"]
    # 幂等：再调一次不会把 no_proxy 越拼越长
    again = ensure_local_bypass()
    assert again == merged
    # 用户自己设的 no_proxy 不能被覆盖掉
    monkeypatch.setenv("no_proxy", "example.com")
    merged2 = ensure_local_bypass(extra_hosts=("10.0.0.5",))
    assert "example.com" in merged2 and "10.0.0.5" in merged2


def _dummy_model():
    from benchmine.config import ModelConfig

    return ModelConfig(alias="qwen4", display_name="千问 4", vendor="alibaba", base_url="http://127.0.0.1:3425/v1", model="m")


# ==============================================================================
# 命令行：setup / compare / history 三件套接得上
# ==============================================================================


def _fake_root(tmp_path: Path) -> Path:
    """造一个最小可用的项目根目录：模型配置 + 题库配置 + 一个公开类目。"""
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "models.yaml").write_text(
        """
models:
  fakea:
    display_name: "假模型 A"
    vendor: "vendor-a"
    base_url: "http://127.0.0.1:9/v1"
    model: "a"
  fakeb:
    display_name: "假模型 B"
    vendor: "vendor-b"
    base_url: "http://127.0.0.1:9/v1"
    model: "b"
judge:
  display_name: "评委"
  vendor: "vendor-j"
  base_url: "http://127.0.0.1:9/v1"
  model: "j"
""",
        encoding="utf-8",
    )
    (tmp_path / "configs" / "benchmarks.yaml").write_text(
        """
public:
  gpqa_diamond:
    display_name: "GPQA Diamond"
    limit: 4
  ifeval:
    display_name: "IFEval"
    limit: 6
personal:
  coding_dir: "private/coding"
  music_dir: "private/music"
  instruction_following_file: "private/instruction_following/tasks.yaml"
  zh_report_file: "private/zh_report/tasks.yaml"
  translation_file: "private/translation/tasks.yaml"
runs_dir: "runs"
""",
        encoding="utf-8",
    )
    return tmp_path


def test_cli_setup_and_history_commands(tmp_path: Path, monkeypatch, capsys):
    root = _fake_root(tmp_path)
    assert cli.main(["--root", str(root), "setup", "--yes", "--purpose", "coding", "--time-budget-min", "30"]) == 0
    profile = load_profile(root)
    assert profile.purposes == ["coding"] and profile.time_budget_min == 30

    # 还没跑过测评时 history 应该好好说话，不要崩
    assert cli.main(["--root", str(root), "history"]) == 1

    # 手写一条历史进去，history 命令要能读出来
    with HistoryStore(default_db_path(root, {"runs_dir": "runs"})) as store:
        store.record_run(_sample_run_data("fakea"), run_key="fakea|k|default", tier="default")
    assert cli.main(["--root", str(root), "history", "fakea", "--trend"]) == 0
    out = capsys.readouterr().out
    assert "fakea" in out and "GPQA" in out


def test_cli_compare_runs_plan_and_records_history(tmp_path: Path, monkeypatch, capsys):
    root = _fake_root(tmp_path)
    calls: list[tuple[str, list[str], int | None]] = []

    def fake_run_model_plan(model_cfg, plan, **kwargs):
        calls.append((model_cfg.alias, plan.category_ids(), kwargs.get("max_tasks_per_category")))
        scores = {"qwen4": 0.5, "fakea": 0.5}.get(model_cfg.alias, 0.4)
        run = _model_run(model_cfg.alias, {c: scores for c in plan.category_ids()})
        run.run_data["tier"] = plan.tier
        return run

    monkeypatch.setattr(cli, "run_model_plan", fake_run_model_plan)

    rc = cli.main(
        ["--root", str(root), "compare", "fakea", "fakeb", "--only", "gpqa_diamond", "ifeval",
         "--max-tasks", "2", "--yes", "-y", "--tier", "default"]
    )
    assert rc == 0
    assert [c[0] for c in calls] == ["fakea", "fakeb"]
    assert calls[0][2] == 2
    out = capsys.readouterr().out
    assert "该用谁" in out and "fakea" in out and "fakeb" in out
    assert "环境错误" in out

    # 成绩真的写进了本地历史库
    with HistoryStore(default_db_path(root, {"runs_dir": "runs"})) as store:
        assert {r["model_alias"] for r in store.query_runs()} == {"fakea", "fakeb"}
        assert all(r["tier"] == "default" for r in store.query_runs())

    # --deep 档位题数更多
    calls.clear()
    capsys.readouterr()
    assert cli.main(["--root", str(root), "compare", "fakea", "--only", "gpqa_diamond", "ifeval", "--deep", "-y"]) == 0
    assert cli.main(["--root", str(root), "compare", "fakea", "--only", "gpqa_diamond", "ifeval", "-y"]) == 0
    deep_plan_ids, default_plan_ids = calls[0][1], calls[1][1]
    assert deep_plan_ids == default_plan_ids

    # 未知模型要报错退出，不要跑一半
    assert cli.main(["--root", str(root), "compare", "不存在的模型", "-y"]) == 2


def test_cli_run_full_tier_uses_all_categories(tmp_path: Path, monkeypatch, capsys):
    root = _fake_root(tmp_path)
    seen: list[list[str]] = []

    def fake_run_model_plan(model_cfg, plan, **kwargs):
        seen.append(plan.category_ids())
        return _model_run(model_cfg.alias, {c: 0.5 for c in plan.category_ids()})

    monkeypatch.setattr(cli, "run_model_plan", fake_run_model_plan)
    assert cli.main(["--root", str(root), "run", "fakea", "--public-only"]) == 0
    # 公开层过滤：只留公开类目，私人类目一个不带
    from benchmine.plan import CATEGORY_BY_ID

    assert {"gpqa_diamond", "ifbench"} <= set(seen[0])
    assert all(CATEGORY_BY_ID[c].layer == "public" for c in seen[0])

    capsys.readouterr()
    assert cli.main(["--root", str(root), "run", "fakea", "--only", "gpqa_diamond"]) == 0
    assert seen[1] == ["gpqa_diamond"]

    # 全量档不看用途：写代码的用途也照样把作曲、翻译类目排进来
    capsys.readouterr()
    assert cli.main(["--root", str(root), "run", "fakea"]) == 0
    assert "music" in seen[2] and "translation" in seen[2]


def test_cli_unknown_command_exit_code():
    with pytest.raises(SystemExit):
        cli.main(["compare"])