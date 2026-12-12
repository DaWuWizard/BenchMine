"""新题库方案 v1：三档、区分度筛题、超时率与版本不混比（全部离线，不调用模型）。"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from benchmine.config import load_benchmarks_config
from benchmine.discrimination import apply_to_plan, discriminative_ids, screen_questions
from benchmine.plan import build_plan, pick_deep_models
from benchmine.profile import UserProfile
from benchmine.report import render_markdown_report
from benchmine.scoring import build_category_result

ROOT = Path(__file__).resolve().parents[1]


def _write_run(runs_dir: Path, alias: str, scores: dict[str, float], *, version: str = "v1", tier: str = "default"):
    data = {
        "model_alias": alias,
        "model_id": alias,
        "model_display_name": alias,
        "tier": tier,
        "bench_version": version,
        "bench_fingerprint": "fp1",
        "overall_score": sum(scores.values()) / max(len(scores), 1),
        "finished_at": "2026-12-12T00:00:00",
        "categories": [
            {
                "category": "gpqa_diamond",
                "display_name": "GPQA Diamond",
                "score": sum(scores.values()) / max(len(scores), 1),
                "score_measured": True,
                "task_count": len(scores),
                "graded_task_count": len(scores),
                "repeats": 1,
                "question_scores": scores,
            }
        ],
    }
    (runs_dir / f"run-{alias}-{version}.json").write_text(json.dumps(data), encoding="utf-8")


def test_tiers_match_v1_plan():
    cfg = load_benchmarks_config(ROOT)
    quick = build_plan(UserProfile(purposes=["coding"]), tier="quick", bench_cfg=cfg, fit_budget=False)
    default = build_plan(
        UserProfile(purposes=["coding", "zh_writing"]), tier="default", bench_cfg=cfg, fit_budget=False
    )
    deep = build_plan(UserProfile(purposes=["coding", "zh_writing"]), tier="deep", bench_cfg=cfg, fit_budget=False)

    assert 10 <= quick.estimated_min <= 30
    assert quick.tier_label.startswith("快筛")
    assert "淘汰" in "".join(quick.notes)
    # IFEval 已并入 IFBench：三档里都不再单列
    assert "ifeval" not in quick.category_ids() + default.category_ids() + deep.category_ids()
    assert default.get("gpqa_diamond").limit == 80
    assert default.get("livecodebench").limit == 48
    assert default.get("ifbench").limit == 80
    assert default.get("writingbench_zh").limit == 30
    assert default.get("ceval_hard").limit == 32
    # 决胜：题量翻倍、重复 3 次
    for cid in ("gpqa_diamond", "livecodebench", "ifbench", "writingbench_zh", "ceval_hard"):
        assert deep.get(cid).limit == 2 * default.get(cid).limit
        assert deep.get(cid).repeats == 3


def test_hard_config_uses_1800s_first_round_and_90_day_window():
    from benchmine.public_runner import _contest_cutoff

    public = load_benchmarks_config(ROOT)["public"]
    assert public["livecodebench"]["window_days"] == 90
    for cid in ("gpqa_diamond", "livecodebench", "ifbench", "ceval_hard"):
        assert public[cid]["sample_time_limit_sec"] == 1800
        assert public[cid]["timeout_retry_sec"] == 3600
    assert len(public["ceval_hard"]["subjects"]) == 8
    assert public["ifeval"]["enabled"] is False

    # 快照最新比赛日是 2025-04-06，90 天窗口要跟着快照走，不能用墙钟时间取到空集
    rows = [{"contest_date": "2025-02-01T00:00:00"}, {"contest_date": "2025-04-06T00:00:00"}]
    assert _contest_cutoff(rows, {"window_days": 90, "min_contest_date": "2025-01-01"}) == "2025-01-06"
    assert _contest_cutoff(rows, {"window_days": 90, "min_contest_date": "2025-02-01"}) == "2025-02-01"


def test_discrimination_drops_all_right_and_all_wrong(tmp_path: Path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_run(runs, "a", {"q1": 1.0, "q2": 0.0, "q3": 1.0, "q4": 0.0})
    _write_run(runs, "b", {"q1": 1.0, "q2": 0.0, "q3": 0.0, "q4": 1.0})
    _write_run(runs, "c", {"q1": 1.0, "q2": 0.0, "q3": 1.0, "q4": 0.0})
    # 旧版本的题不能混进来
    _write_run(runs, "old", {"q5": 1.0, "q6": 0.0}, version="v0")

    cfg = {"runs_dir": "runs", "discrimination": {"tier": "default"}}
    result = screen_questions(tmp_path, cfg)["gpqa_diamond"]
    assert result.all_right_ids == ["q1"]
    assert result.all_wrong_ids == ["q2"]
    assert discriminative_ids(tmp_path, cfg, "gpqa_diamond") == ["q3", "q4"]

    plan = build_plan(UserProfile(purposes=["coding"]), tier="default", bench_cfg=cfg, fit_budget=False)
    apply_to_plan(plan, tmp_path, cfg)
    picked = plan.get("gpqa_diamond").suite_overrides["preferred_question_ids"]
    assert picked == ["q3", "q4"]
    assert "有区分度" in "".join(plan.notes)

    deep = build_plan(UserProfile(purposes=["coding"]), tier="deep", bench_cfg=cfg, fit_budget=False)
    apply_to_plan(deep, tmp_path, cfg)
    assert "preferred_question_ids" not in deep.get("gpqa_diamond").suite_overrides


def test_preferred_ids_make_fixed_subset_pick_discriminative_questions():
    from benchmine.public_banks import fixed_subset

    class S:
        def __init__(self, sid: str):
            self.id = sid

    samples = [S(x) for x in ("a", "b", "c", "d", "e")]
    picked = [s.id for s in fixed_subset(samples, 3, 1, "ifbench", preferred_ids={"c"})]
    assert "c" in picked
    assert len(picked) == 3


def test_deep_picks_top_three_from_comparison(tmp_path: Path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "bench_version.yaml").write_text(
        "version: v1\nfingerprint: fp1\nhistory: []\n", encoding="utf-8"
    )
    runs = tmp_path / "runs"
    runs.mkdir()
    for alias, score in (("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)):
        _write_run(runs, alias, {"q1": score})
    kept, note = pick_deep_models(["a", "b", "c", "d"], runs, {"runs_dir": "runs"}, limit=3)
    assert kept == ["a", "b", "c"]
    assert "前三" in note


def test_timeout_rate_is_reported_separately():
    items = [
        {
            "id": "t1",
            "attempts": [
                {"score": 0.0, "error": "sample exceeded 1800s timeout", "env_error_kind": "timeout"},
                {"score": 1.0, "passed": True},
            ],
        },
        {"id": "t2", "attempts": [{"score": 0.0, "passed": True}]},
    ]
    cat = build_category_result(
        category="gpqa_diamond", layer="public", display_name="GPQA", items=items,
        repeats=1, total_elapsed=10, total_calls=3,
    )
    assert cat["timeout_count"] == 1
    assert abs(cat["timeout_rate"] - 1 / 3) < 1e-3
    assert cat["score"] == 0.5  # 首轮超时已补跑成功，这次不算答错

    run = {
        "model_alias": "m", "model_display_name": "M", "finished_at": "now",
        "bench_version": "v2", "bench_fingerprint": "fp2", "overall_score": 0.5,
        "timeout_count": 1, "timeout_total": 3, "timeout_rate": 1 / 3,
        "categories": [cat],
    }
    md = render_markdown_report(run, {})
    assert "题库版本：v2" in md
    assert "超时率" in md


def test_report_does_not_mix_bench_versions():
    cat = {
        "category": "gpqa_diamond", "display_name": "GPQA", "layer": "public",
        "score": 0.5, "score_measured": True, "task_count": 10, "graded_task_count": 10,
        "repeats": 1, "avg_elapsed_sec": 1.0, "errors": 0, "env_errors": 0,
    }
    run = {
        "model_alias": "new", "model_display_name": "新", "finished_at": "now",
        "bench_version": "v2", "bench_fingerprint": "fp2", "overall_score": 0.5,
        "categories": [cat],
    }
    old = {**run, "model_alias": "old", "model_display_name": "旧", "bench_version": "v1"}
    md = render_markdown_report(run, {"old": old})
    assert "未并排比较" in md
    assert "| old" not in md


def test_version_file_stamps_new_bank():
    from benchmine.bench_version import load_version

    data = load_version(ROOT)
    assert data["version"]
    assert len(data["fingerprint"]) == 16
