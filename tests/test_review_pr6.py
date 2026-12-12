"""复核 PR #6：筛题可用旧题库逐题结果，但分数/排名/决胜选模型绝不混旧版本。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from benchmine.bench_version import load_version
from benchmine.discrimination import apply_to_plan, discriminative_ids, screen_questions
from benchmine.plan import build_plan, pick_deep_models
from benchmine.profile import UserProfile
from benchmine.report import render_markdown_report

CURRENT = "2026.12.12-r1"
CURRENT_FP = "new"
OLD1 = "2026.12.09-r1"
OLD1_FP = "old1"
OLD2 = "2026.12.09-r2"
OLD2_FP = "old2"


def _write_version(root: Path) -> None:
    (root / "configs").mkdir(exist_ok=True)
    (root / "configs" / "bench_version.yaml").write_text(
        "\n".join(
            [
                f"version: {CURRENT}",
                f"fingerprint: {CURRENT_FP}",
                "updated_at: '2026-12-12T14:18:52'",
                "history:",
                f"- version: {OLD1}",
                f"  fingerprint: {OLD1_FP}",
                f"- version: {OLD2}",
                f"  fingerprint: {OLD2_FP}",
            ]
        ),
        encoding="utf-8",
    )


def _run(
    alias: str,
    scores: dict[str, float],
    version: str,
    fingerprint: str,
    *,
    overall: float = 0.5,
    finished_at: str = "2026-12-01T00:00:00",
) -> dict:
    return {
        "model_alias": alias,
        "model_display_name": alias,
        "tier": "default",
        "bench_version": version,
        "bench_fingerprint": fingerprint,
        "finished_at": finished_at,
        "overall_score": overall,
        "categories": [
            {
                "category": "gpqa_diamond",
                "display_name": "GPQA Diamond",
                "score": overall,
                "score_measured": True,
                "task_count": len(scores),
                "graded_task_count": len(scores),
                "repeats": 1,
                "question_scores": scores,
            }
        ],
    }


def _write_run(runs: Path, data: dict) -> None:
    (runs / f"{data['model_alias']}-{data['bench_version']}.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )


def test_current_version_only_even_when_old_is_majority(tmp_path: Path, caplog):
    """有本轮成绩时只认当前版本+指纹，票数多也压不过本轮。"""
    _write_version(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    for alias in ("old-a", "old-b", "old-c"):
        _write_run(runs, _run(alias, {"q_old": 1.0, "q_old2": 0.0}, OLD2, OLD2_FP))
    _write_run(runs, _run("a", {"q_new": 1.0, "q_new2": 0.0}, CURRENT, CURRENT_FP))
    _write_run(runs, _run("b", {"q_new": 0.0, "q_new2": 0.0}, CURRENT, CURRENT_FP))
    # 版本号是当前版但指纹对不上：不能冒充本轮成绩
    _write_run(runs, _run("wrong", {"q_bad": 1.0}, CURRENT, "bogus"))

    with caplog.at_level(logging.WARNING):
        result = screen_questions(
            tmp_path, {"runs_dir": "runs"}, cfg={"models": ["old-a", "old-b", "old-c", "a", "b", "wrong"]}
        )["gpqa_diamond"]
    assert (result.version, result.fingerprint) == (CURRENT, CURRENT_FP)
    assert set(result.stats) == {"q_new", "q_new2"}
    assert result.fallback_note == ""
    assert "q_old" not in discriminative_ids(tmp_path, {"runs_dir": "runs"}, "gpqa_diamond")
    assert not any("筛题参考了旧版本" in rec.message for rec in caplog.records)


def test_fallback_uses_latest_old_version_with_matching_fingerprint(tmp_path: Path, caplog):
    """本轮没成绩：回退最近旧版，只取题号+指纹都一致的题做优先级，并写明来源。"""
    _write_version(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_run(runs, _run("old-a", {"q1": 1.0, "q2": 1.0}, OLD1, OLD1_FP))
    _write_run(runs, _run("old-b", {"q1": 0.0, "q2": 1.0}, OLD1, OLD1_FP))
    _write_run(runs, _run("a", {"q1": 1.0, "q2": 1.0}, OLD2, OLD2_FP))
    _write_run(runs, _run("b", {"q1": 0.0, "q2": 1.0}, OLD2, OLD2_FP))
    # 版本标签是旧版但指纹对不上：这道题不能用
    _write_run(runs, _run("c", {"q_bad": 1.0}, OLD2, "bogus"))

    cfg = {"runs_dir": "runs", "discrimination": {"models": ["old-a", "old-b", "a", "b", "c"]}}
    with caplog.at_level(logging.WARNING):
        result = screen_questions(tmp_path, cfg)["gpqa_diamond"]
    assert (result.version, result.fingerprint) == (OLD2, OLD2_FP)
    assert set(result.stats) == {"q1", "q2"}
    assert result.model_count == 2
    assert discriminative_ids(tmp_path, cfg, "gpqa_diamond") == ["q1"]
    assert "q_bad" not in result.stats
    assert "筛题参考了旧版本" in result.fallback_note and OLD2 in result.fallback_note
    assert any("筛题参考了旧版本" in rec.message for rec in caplog.records)

    plan = build_plan(UserProfile(purposes=["coding"]), tier="default", bench_cfg=cfg, fit_budget=False)
    apply_to_plan(plan, tmp_path, cfg)
    picked = plan.get("gpqa_diamond").suite_overrides["preferred_question_ids"]
    assert picked == ["q1"]
    assert "筛题参考了旧版本 " + OLD2 in "".join(plan.notes)
    report_run = _run("a", {"q1": 1.0}, OLD2, OLD2_FP)
    report_run["screening_notes"] = [n for n in plan.notes if "筛题参考了旧版本" in n]
    assert "筛题参考了旧版本 " + OLD2 in render_markdown_report(report_run, {})


def test_old_scores_never_enter_score_ranking_or_report(tmp_path: Path):
    """旧成绩只配抽题，不进总分、并排对比或成绩单里的排名。"""
    _write_version(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    mine = _run("new", {"q1": 0.0}, CURRENT, CURRENT_FP, overall=0.4)
    old = _run("old", {"q1": 1.0}, OLD2, OLD2_FP, overall=0.99)
    _write_run(runs, mine)
    _write_run(runs, old)
    md = render_markdown_report(mine, {"old": old})
    assert "未并排比较" in md
    assert "| old" not in md
    assert "99.0%" not in md  # 旧模型的总分也没混进本模型的对比表


def test_pick_deep_models_never_falls_back(tmp_path: Path):
    """决胜选前三只认当前版本；没有本轮成绩就返回空，不让旧分数补位。"""
    _write_version(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    for alias, score in (("a", 0.9), ("b", 0.8), ("c", 0.7)):
        _write_run(runs, _run(alias, {"q1": score}, CURRENT, CURRENT_FP, overall=score))
    _write_run(runs, _run("old", {"q1": 1.0}, OLD2, OLD2_FP, overall=1.0))

    kept, note = pick_deep_models(["a", "b", "c", "old"], runs, {"runs_dir": "runs"}, limit=3)
    assert kept == ["a", "b", "c"]
    assert CURRENT in note and "前三" in note

    for alias in ("a", "b", "c"):
        (runs / f"{alias}-{CURRENT}.json").unlink()
    kept, note = pick_deep_models(["a", "b", "c", "old"], runs, {"runs_dir": "runs"}, limit=3)
    assert kept == [], "没有当前版本成绩时不许用旧成绩挑前三"
    assert "旧版本" in note

    (tmp_path / "configs" / "bench_version.yaml").unlink()
    kept, _ = pick_deep_models(["old"], runs, {"runs_dir": "runs"}, limit=3)
    assert kept == []
    assert not load_version(tmp_path)["version"]
