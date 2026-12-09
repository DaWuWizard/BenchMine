"""BenchMine 引擎核心单元测试：覆盖配置解析、思考标签剥离、指令遵循、曲谱检查、评委校准与成绩对比。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine.client import strip_thinking_tags, write_isolated_pi_agent_dir
from benchmine.config import ModelConfig, load_benchmarks_config, load_models_config
from benchmine.if_runner import evaluate_if_response
from benchmine.judge_runner import compute_cohens_kappa, ensure_independent_judge
from benchmine.music_runner import _parse_part_notes, evaluate_music_theory_rules
from benchmine.report import collect_latest_runs, compare_two_runs, render_markdown_report


def test_strip_thinking_tags():
    cleaned, thought = strip_thinking_tags("<think>step 1\nstep 2</think>\nFinal Answer")
    assert cleaned == "Final Answer"
    assert "step 1" in thought


def test_config_loads_and_isolates_pi_agent(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    models, judge = load_models_config(root)
    assert len(models) >= 1
    # 仓库自带的模板必须保证评委和被测模型不同厂家（防止自评偏见）。
    # 注意这里查的是模板文件本身：private/models.yaml 是本机覆盖，上面可能有
    # 「被测模型和评委同厂家」的组合，那属于本机选择，真正的拦网在运行时
    # ensure_independent_judge() 里。
    import yaml

    template = yaml.safe_load((root / "configs" / "models.yaml").read_text(encoding="utf-8"))
    template_vendors = {str(cfg.get("vendor")) for cfg in (template.get("models") or {}).values()}
    assert str(template["judge"].get("vendor")) not in template_vendors

    bench = load_benchmarks_config(root)
    assert "public" in bench and "personal" in bench

    first_alias = next(iter(models))
    prov, mid = write_isolated_pi_agent_dir(models[first_alias], tmp_path / "agent")
    assert prov == "eval_provider"
    assert mid == models[first_alias].pi_model
    written = json.loads((tmp_path / "agent" / "models.json").read_text(encoding="utf-8"))
    assert written["providers"][prov]["baseUrl"] == models[first_alias].base_url


def test_instruction_following_checks():
    checks = {
        "json_object": {
            "strict_raw": True,
            "exact_keys": True,
            "required_keys": ["ok", "items"],
            "types": {"ok": "bool", "items": "list"},
            "list_len": {"items": 2},
        },
        "no_markdown_fence": True,
    }
    ok, errs = evaluate_if_response('{"ok": true, "items": ["a", "b"]}', checks)
    assert ok and not errs

    bad, errs2 = evaluate_if_response('```json\n{"ok": true, "items": ["a"]}\n```', checks)
    assert not bad and len(errs2) >= 2


def test_music_note_parser_and_rules():
    notes = _parse_part_notes("[D4 F4 A4]:w | Bb3:e C4:e r:q")
    assert ("D", 4, "w") in notes
    assert ("Bb", 3, "e") in notes

    song = {
        "tracks": [{"id": "bass", "instrument": "fingered_bass"}],
        "sections": [
            {
                "name": "verse",
                "bars": 1,
                "parts": {"bass": "D2:e A2:e D2:e A2:e F2:e C2:e D2:e A1:e"},
            }
        ],
        "form": ["verse"],
    }
    payload = {"data": {"song_info": {"tempo": 90, "meter": "4/4", "total_bars": 1}}}
    rules = {
        "expected_tempo": 90,
        "required_sections": [
            {
                "name": "verse",
                "bars": 1,
                "part_checks": [
                    {
                        "track": "bass",
                        "min_notes": 8,
                        "min_eighth_ratio": 0.8,
                        "allowed_pitch_classes": ["D", "F", "G", "A", "C"],
                        "midi_range": [28, 60],
                    }
                ],
            }
        ],
    }
    assert evaluate_music_theory_rules(song, payload, rules) == []


def test_judge_calibration_and_vendor_guard():
    m = ModelConfig("q", "Q", "alibaba", "http://127.0.0.1:8000/v1", "m")
    j_same = ModelConfig("j", "J", "alibaba", "http://127.0.0.1:3425/v1", "j")
    j_diff = ModelConfig("j", "J", "anthropic", "http://127.0.0.1:3425/v1", "j")
    with pytest.raises(ValueError):
        ensure_independent_judge(m, j_same)
    ensure_independent_judge(m, j_diff)
    assert compute_cohens_kappa([True, False, False], [True, False, False]) == pytest.approx(1.0)


def test_report_markdown_and_repeat_comparison(tmp_path: Path):
    run1 = {
        "model_alias": "qwen4",
        "model_display_name": "Qwen4",
        "model_id": "Qwen4",
        "finished_at": "2026-12-09T14:00:00",
        "total_elapsed_sec": 120.0,
        "overall_score": 0.8,
        "categories": [
            {"category": "coding", "layer": "personal", "display_name": "改代码", "score": 0.8, "task_count": 10, "repeats": 2, "avg_elapsed_sec": 10.0, "errors": 0}
        ],
    }
    run2 = {**run1, "overall_score": 0.75, "categories": [{**run1["categories"][0], "score": 0.75}]}
    p1 = tmp_path / "r1.json"
    p2 = tmp_path / "r2.json"
    p1.write_text(json.dumps(run1), encoding="utf-8")
    p2.write_text(json.dumps(run2), encoding="utf-8")

    cmp_res = compare_two_runs(p1, p2, max_diff_pp=10.0)
    assert cmp_res["passed"] is True
    assert cmp_res["categories"][0]["diff_pp"] == 5.0

    md = render_markdown_report(run1, {"qwen4": run1})
    assert "BenchMine 测评成绩单" in md
    assert "80.0%" in md


def test_collect_latest_runs_prefers_complete_run(tmp_path: Path):
    full_run = {
        "model_alias": "qwen4",
        "finished_at": "2026-12-09T17:00:00",
        "overall_score": 0.76,
        "categories": [{"category": f"c{i}", "score": 0.8} for i in range(10)],
    }
    partial_run = {
        "model_alias": "qwen4",
        "finished_at": "2026-12-09T18:00:00",
        "overall_score": 0.90,
        "categories": [{"category": "zh_report", "score": 0.9}],
    }
    (tmp_path / "full.json").write_text(json.dumps(full_run), encoding="utf-8")
    (tmp_path / "partial.json").write_text(json.dumps(partial_run), encoding="utf-8")
    latest = collect_latest_runs(tmp_path)
    assert len(latest["qwen4"]["categories"]) == 10
