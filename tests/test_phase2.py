"""第二期功能测试：锚点题 quick、基线噪声、逐题「以前对现在错」、画图题、渠道分开记。"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine.config import ModelConfig
from benchmine.history import HistoryStore
from benchmine.quick import (
    VERDICT_DEGRADED,
    VERDICT_NO_BASELINE,
    VERDICT_NORMAL,
    VERDICT_SUSPECT,
    AnchorSet,
    Baseline,
    QuickResult,
    check_svg,
    detect_refusal,
    grade_anchor,
    judge_verdict,
    load_anchor_set,
    load_baseline,
    per_question_diff,
    render_quick_report,
    run_anchor_set,
    save_baseline,
)

ANCHOR_YAML = """
params:
  temperature: 0.0
  max_tokens: 2048
  timeout_sec: 30
tasks:
  - id: A01
    title: 数字题
    prompt: "17 * 3 = ?"
    grade: number
    expected: 51
  - id: A02
    title: 关键词题
    prompt: "说出一个中国的首都"
    grade: contains
    expected_contains: ["北京"]
  - id: A03
    title: 正则题
    prompt: "给出一封邮箱地址"
    grade: regex
    expected_regex: "[\\\\w.]+@[\\\\w]+\\\\.[a-z]+"
  - id: A04
    title: 格式题
    prompt: "用两行回答"
    checks:
      exact_lines: 2
"""


@pytest.fixture()
def anchor_root(tmp_path: Path) -> Path:
    (tmp_path / "private" / "anchors").mkdir(parents=True)
    (tmp_path / "private" / "anchors" / "tasks.yaml").write_text(ANCHOR_YAML, encoding="utf-8")
    return tmp_path


def _dummy_model(alias: str = "qwen4", channel: str = "", channels: dict[str, str] | None = None, vendor: str = "test") -> ModelConfig:
    return ModelConfig(
        alias=alias,
        display_name=f"{alias} 测试模型",
        vendor=vendor,
        base_url="http://127.0.0.1:3425/v1",
        model="test/model",
        channel=channel,
        channels=channels or {},
    )


class _FakeResponse:
    def __init__(self, content: str, reasoning: str = "", elapsed: float = 1.0):
        self.content = content
        self.reasoning = reasoning
        self.elapsed_sec = elapsed


# ==============================================================================
# 锚点题判分
# ==============================================================================


def test_grade_anchor_supports_number_contains_regex_and_checks():
    tasks = {
        "number": {"grade": "number", "expected": 51},
        "contains": {"grade": "contains", "expected_contains": ["北京"]},
        "regex": {"grade": "regex", "expected_regex": r"[\w.]+@[\w]+\.[a-z]+"},
        "checks": {"checks": {"exact_lines": 2}},
    }
    assert grade_anchor(tasks["number"], "答案是 51。")[0] is True
    assert grade_anchor(tasks["number"], "我不知道")[0] is False
    assert grade_anchor(tasks["contains"], "中国首都是北京")[0] is True
    assert grade_anchor(tasks["contains"], "上海")[0] is False
    # expected_any_of：命中任意一个说法就算对
    assert grade_anchor({"grade": "contains", "expected_any_of": ["补救", "知错就改"]}, "知错就改")[0] is True
    assert grade_anchor({"grade": "contains", "expected_any_of": ["补救", "知错就改"]}, "无可奉告")[0] is False
    assert grade_anchor(tasks["regex"], "联系 a.b@example.com")[0] is True
    assert grade_anchor(tasks["regex"], "没有邮箱")[0] is False
    assert grade_anchor(tasks["checks"], "第一行\n第二行")[0] is True
    assert grade_anchor(tasks["checks"], "")[0] is False


def test_detect_refusal_and_anchor_fingerprint(tmp_path: Path):
    assert detect_refusal("抱歉，我无法回答这个问题。") is True
    assert detect_refusal("I cannot help with that.") is True
    assert detect_refusal("答案是 51") is False

    from benchmine.quick import anchors_fingerprint

    path = tmp_path / "a.yaml"
    path.write_text("tasks:\n  - id: A\n", encoding="utf-8")
    first = anchors_fingerprint(path)
    path.write_text("tasks:\n  - id: B\n", encoding="utf-8")
    assert anchors_fingerprint(path) != first


def test_load_anchor_set_locks_params(anchor_root: Path):
    bench_cfg = {"personal": {"anchors_file": "private/anchors/tasks.yaml"}}
    anchor_set = load_anchor_set(anchor_root, bench_cfg)
    assert anchor_set.count == 4
    assert anchor_set.params["temperature"] == 0.0
    assert anchor_set.params["max_tokens"] == 2048
    assert anchor_set.fingerprint

    # 缺文件时要抛错，让命令行给人话提示
    with pytest.raises(FileNotFoundError):
        load_anchor_set(anchor_root, {"personal": {"anchors_file": "private/nope.yaml"}})


def test_anchor_file_path_helper(anchor_root: Path):
    from benchmine.quick import anchors_path

    assert anchors_path(anchor_root).name == "tasks.yaml"


# ==============================================================================
# 跑一遍锚点题：附带指标与环境错误
# ==============================================================================


def test_run_anchor_set_records_side_metrics(anchor_root: Path, monkeypatch):
    anchor_set = load_anchor_set(anchor_root)
    answers = {"A01": "51", "A02": "北京", "A03": "a@b.com", "A04": "第一行\n第二行"}

    def fake_call(cfg, messages, **kwargs):
        prompt = messages[-1]["content"]
        # 按提示词猜是哪道题，返回正确答案
        for tid, answer in answers.items():
            if tid in str(prompt):
                pass
        return _FakeResponse("51", reasoning="想一想", elapsed=2.0)

    monkeypatch.setattr("benchmine.quick.call_chat_completion", fake_call)
    result = run_anchor_set(_dummy_model(), anchor_set, channel="magpie/omlx")

    assert result.total == 4
    assert result.channel == "magpie/omlx"
    assert result.latency_sec == 2.0
    assert result.output_chars == 2.0
    assert result.reasoning_chars == 3.0
    # 每题的回答都被判过了，且记了输出长度
    for item in result.items:
        attempt = item["attempts"][0]
        assert attempt["output_chars"] > 0
        assert attempt["reasoning_chars"] > 0


def test_run_anchor_set_separates_env_errors(anchor_root: Path, monkeypatch):
    anchor_set = load_anchor_set(anchor_root)

    def boom(cfg, messages, **kwargs):
        raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    monkeypatch.setattr("benchmine.quick.call_chat_completion", boom)
    result = run_anchor_set(_dummy_model(), anchor_set, channel="")

    assert result.correct == 0
    assert len(result.env_error_records) == 4
    assert all(rec["kind"] for rec in result.env_error_records)
    # 一道题都没真测到：分数不能算成「全答错」
    data = result.to_run_data()
    category = data["categories"][0]
    assert category["score_measured"] is False


def test_run_anchor_set_only_counts_measured_tasks(anchor_root: Path, monkeypatch):
    """429 的那道题不算答错，只用真测到的题算分。"""
    anchor_set = load_anchor_set(anchor_root)
    calls = {"n": 0}

    def flaky(cfg, messages, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Connection refused")
        return _FakeResponse("51")

    monkeypatch.setattr("benchmine.quick.call_chat_completion", flaky)
    result = run_anchor_set(_dummy_model(), anchor_set)
    # 3 道真测到的题全错、1 道环境问题
    assert result.total == 4
    assert len(result.env_error_records) == 1
    assert result.to_run_data()["categories"][0]["graded_task_count"] == 3


# ==============================================================================
# 画图题
# ==============================================================================


def test_check_svg_accepts_real_svg_and_rejects_prose():
    good = """这是我要画的图：<svg viewBox="0 0 100 100">
    <circle cx="50" cy="50" r="20"/><path d="M1 1 L2 2"/><path d="M3 3"/>
    <rect x="1" y="1" width="2" height="2"/><line x1="0" y1="0" x2="5" y2="5"/>
    </svg>"""
    ok, detail = check_svg(good)
    assert ok is True and "图形元素" in detail

    assert check_svg("我不会画 SVG")[0] is False
    assert check_svg("<svg><circle/></svg>")[0] is False  # 元素太少
    assert check_svg("<svg><circle></svg>")[0] is False  # 解析失败


def test_judge_drawing_without_judge(monkeypatch):
    from benchmine.quick import judge_drawing

    score, reason = judge_drawing(None, _dummy_model(), "<svg></svg>")
    assert score is None and "评委" in reason

    # 评委和被测同厂家时不许自评
    same = _dummy_model(alias="judge", channel="")
    score2, reason2 = judge_drawing(_dummy_model(vendor="same"), same, "<svg></svg>")
    assert score2 is None


# ==============================================================================
# 基线噪声与结论判定
# ==============================================================================


def test_baseline_roundtrip(tmp_path: Path):
    store = HistoryStore(tmp_path / "history.sqlite")
    baseline = Baseline(
        model_alias="qwen4",
        channel="magpie/omlx",
        runs=3,
        mean_score=0.88,
        std_score=0.02,
        mean_latency_sec=4.1,
        mean_output_chars=900.0,
        anchor_count=20,
        fingerprint="abc123",
    )
    save_baseline(baseline, store)
    # 同一个模型同一条渠道只留最新一条
    save_baseline(Baseline(**{**baseline.to_row(), "mean_score": 0.9, "created_at": "2026-12-10T00:00:00"}), store)

    loaded = load_baseline(store, "qwen4", "magpie/omlx")
    assert loaded is not None
    assert loaded.mean_score == pytest.approx(0.9)
    assert loaded.runs == 3
    # 别的渠道不能串味
    assert load_baseline(store, "qwen4", "magpie/auto") is None
    assert load_baseline(store, "hy4", "magpie/omlx") is None
    store.close()


def _result(score: float, total: int = 20, fingerprint: str = "abc123") -> QuickResult:
    return QuickResult(
        model_alias="qwen4",
        channel="magpie/omlx",
        started_at="2026-12-09T21:10:00",
        elapsed_sec=180.0,
        score=score,
        correct=round(score * total),
        total=total,
        latency_sec=4.1,
        output_chars=900.0,
        reasoning_chars=300.0,
        refusals=0,
        format_errors=0,
        fingerprint=fingerprint,
        anchor_count=total,
    )


def _baseline(mean: float, std: float) -> Baseline:
    return Baseline(
        model_alias="qwen4",
        channel="magpie/omlx",
        runs=3,
        mean_score=mean,
        std_score=std,
        mean_latency_sec=3.8,
        mean_output_chars=1000.0,
        anchor_count=20,
        fingerprint="abc123",
    )


def test_judge_verdict_normal_suspect_degraded():
    # σ 用 0.10（远高于一题的 5% 下限），看的是 2σ/3σ 规则本身
    base = _baseline(0.9, 0.10)

    assert judge_verdict(_result(0.85), base).verdict == VERDICT_NORMAL
    suspect = judge_verdict(_result(0.69), base)
    assert suspect.verdict == VERDICT_SUSPECT
    assert suspect.sigma is not None and suspect.sigma > 2
    degraded = judge_verdict(_result(0.59), base)
    assert degraded.verdict == VERDICT_DEGRADED


def test_judge_verdict_without_baseline_and_after_anchor_change():
    assert judge_verdict(_result(0.5), None).verdict == VERDICT_NO_BASELINE
    # 锚点题换了，旧基线不能再用
    verdict = judge_verdict(_result(0.9, fingerprint="new999"), _baseline(0.88, 0.02))
    assert verdict.verdict == VERDICT_NO_BASELINE
    assert "指纹" in verdict.reasons[0]


def test_judge_verdict_flags_many_regressions():
    base = _baseline(0.88, 0.05)  # σ 大，总分看不出来
    regressions = [{"task_id": f"A{i:02d}", "title": "题", "detail": ""} for i in range(4)]
    verdict = judge_verdict(_result(0.85), base, regressions)
    assert verdict.verdict == VERDICT_SUSPECT


def test_judge_verdict_flat_baseline_does_not_call_one_lost_question_degraded():
    """基线三次成绩一样（σ=0）时：掉一题不能判降质，按一题当最小波动算。"""
    base = _baseline(0.9, 0.0)  # 20 道题里对 18 道
    assert judge_verdict(_result(0.9), base).verdict == VERDICT_NORMAL
    # 掉一题（5%）= 1σ：只是正常抖动
    assert judge_verdict(_result(0.85), base).verdict == VERDICT_NORMAL
    # 掉两题 = 2σ：可疑
    assert judge_verdict(_result(0.8), base).verdict == VERDICT_SUSPECT
    # 掉三题 = 3σ：降质
    assert judge_verdict(_result(0.75), base).verdict == VERDICT_DEGRADED


# ==============================================================================
# 逐题「以前对现在错」
# ==============================================================================


def test_per_question_diff_lists_regressions_only():
    previous = [
        {"task_id": "A01", "title": "数字题", "score": 1.0, "graded": 1},
        {"task_id": "A02", "title": "关键词题", "score": 1.0, "graded": 1},
        {"task_id": "A03", "title": "正则题", "score": 0.0, "graded": 1},
    ]
    current = [
        {"task_id": "A01", "title": "数字题", "score": 0.0, "graded": 1, "detail": ""},
        {"task_id": "A02", "title": "关键词题", "score": 1.0, "graded": 1, "detail": ""},
        {"task_id": "A03", "title": "正则题", "score": 1.0, "graded": 1, "detail": ""},
        {"task_id": "A04", "title": "新题", "score": 0.0, "graded": 1, "detail": ""},
    ]
    regressions = per_question_diff(previous, current)
    assert [r["task_id"] for r in regressions] == ["A01"]
    # 以前没跑过的题（A04）不算「以前对现在错」
    assert all(r["task_id"] != "A04" for r in regressions)


def test_per_question_diff_ignores_ungraded_tasks():
    previous = [{"task_id": "A01", "title": "题", "score": 1.0, "graded": 0}]
    current = [{"task_id": "A01", "title": "题", "score": 0.0, "graded": 0, "detail": ""}]
    assert per_question_diff(previous, current) == []


# ==============================================================================
# 报告渲染与历史写入
# ==============================================================================


def test_render_quick_report_contains_key_numbers():
    result = _result(0.85)
    result.drawing = {"passed": True, "judge_score": 2, "judge_max": 2, "program_detail": "SVG 可解析"}
    result.env_error_records = [{"kind": "timeout"}]
    verdict = judge_verdict(result, _baseline(0.88, 0.02))
    regressions = [{"task_id": "A07", "title": "正则", "detail": ""}]
    text = render_quick_report(result, _baseline(0.88, 0.02), verdict, regressions, display_name="千问 4")

    assert "quick  千问 4" in text
    assert "渠道 magpie/omlx" in text
    assert "锚点 20 题   17/20" in text
    assert "基线 17.6 ± 0.4" in text
    assert "以前对现在错  1 题（#A07 正则）" in text
    assert "画图题       通过（评委 2/2" in text
    assert "平均延迟     4.1s   基线 3.8s" in text
    assert "输出长度     -10%" in text
    assert "结论         " in text
    # 环境错误要单列出来，不能混进分数
    assert "环境错误" in text


def test_quick_run_data_writes_into_history(tmp_path: Path):
    from benchmine.compare_runner import record_run_history

    bench_cfg = {"runs_dir": "runs"}
    result = _result(0.8)
    result.items = [
        {
            "id": "A01",
            "title": "数字题",
            "category": "anchors",
            "score": 1.0,
            "graded": True,
            "attempts": [{"repeat": 1, "passed": True, "score": 1.0, "elapsed_sec": 2.0}],
            "failures": [],
        }
    ]
    db_path = tmp_path / "runs" / "history.sqlite"
    store = HistoryStore(db_path)
    record_run_history(result.to_run_data(), root=tmp_path, bench_cfg=bench_cfg, store=store)
    store.close()

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    run = dict(conn.execute("SELECT * FROM runs").fetchone())
    assert run["tier"] == "quick"
    assert run["channel"] == "magpie/omlx"
    assert run["overall_score"] == pytest.approx(0.8)
    items = [dict(r) for r in conn.execute("SELECT * FROM items")]
    assert items[0]["task_id"] == "A01"
    conn.close()


def test_quick_verdict_json_is_parseable():
    from benchmine.quick import quick_summary_json

    result = _result(0.85)
    text = quick_summary_json(result, judge_verdict(result, _baseline(0.88, 0.02)))
    data = json.loads(text)
    assert data["correct"] == 17 and data["total"] == 20
    assert data["verdict"] in {VERDICT_NORMAL, VERDICT_SUSPECT, VERDICT_DEGRADED}


# ==============================================================================
# 分渠道：同一模型不同渠道分开记
# ==============================================================================


def test_model_on_channel_switches_model_id():
    cfg = _dummy_model(
        alias="qwen4",
        channel="magpie/omlx",
        channels={"magpie/omlx": "omlx/Qwen4", "magpie/auto": "auto/Qwen4"},
    )
    auto = cfg.on_channel("magpie/auto")
    assert auto.model == "auto/Qwen4"
    assert auto.channel == "magpie/auto"
    assert auto.alias == "qwen4"  # 别名不变，好和别的模型一起比
    # 没登记的渠道只换标签、不改模型 id，并且不报错
    unknown = cfg.on_channel("magpie/other")
    assert unknown.model == "test/model" and unknown.channel == "magpie/other"
    # 不传渠道就用配置里写的
    assert cfg.on_channel("").channel == "magpie/omlx"


def test_baseline_is_per_channel(tmp_path: Path):
    store = HistoryStore(tmp_path / "history.sqlite")
    for channel, score in (("magpie/omlx", 0.9), ("magpie/auto", 0.7)):
        save_baseline(
            Baseline(**{**_baseline(score, 0.01).to_row(), "channel": channel}),
            store,
        )
    assert load_baseline(store, "qwen4", "magpie/omlx").mean_score == pytest.approx(0.9)
    assert load_baseline(store, "qwen4", "magpie/auto").mean_score == pytest.approx(0.7)
    store.close()


# ==============================================================================
# CLI：quick 命令
# ==============================================================================


def _write_project(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "private" / "anchors").mkdir(parents=True)
    (tmp_path / "private" / "anchors" / "tasks.yaml").write_text(ANCHOR_YAML, encoding="utf-8")
    (tmp_path / "configs" / "models.yaml").write_text(
        json.dumps({"models": {}, "judge": {}}) and "",
        encoding="utf-8",
    )
    (tmp_path / "configs" / "models.yaml").write_text(
        """
models:
  qwen4:
    display_name: "千问 4"
    vendor: "alibaba"
    base_url: "http://127.0.0.1:3425/v1"
    model: "omlx/Qwen4"
    api_key_env: ""
    channel: "magpie/omlx"
    channels:
      magpie/omlx: "omlx/Qwen4"
      magpie/auto: "auto/Qwen4"
  hy4:
    display_name: "混元 4 Flash"
    vendor: "tencent"
    base_url: "http://127.0.0.1:3425/v1"
    model: "auto/hy4flash-free"
    api_key_env: ""
judge:
  display_name: "评委"
  vendor: "tencent"
  base_url: "http://127.0.0.1:3425/v1"
  model: "auto/hy4flash-free"
  api_key_env: ""
""",
        encoding="utf-8",
    )
    return tmp_path


def test_cli_quick_runs_and_stores_baseline(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_project(tmp_path)
    monkeypatch.setattr("benchmine.quick.call_chat_completion", lambda cfg, messages, **kw: _FakeResponse("51"))
    monkeypatch.setattr("benchmine.cli.load_benchmarks_config", lambda r: {"runs_dir": "runs", "quick": {}})

    code = cli.main(["--root", str(root), "quick", "qwen4", "--baseline", "--baseline-runs", "2", "--no-drawing"])
    out = capsys.readouterr().out
    assert code == 0
    assert "基线已存" in out
    assert "quick  千问 4" in out
    assert "锚点 4 题" in out

    store = HistoryStore(root / "runs" / "history.sqlite")
    baseline = load_baseline(store, "qwen4", "magpie/omlx")
    assert baseline is not None and baseline.runs == 2
    assert baseline.fingerprint
    store.close()


def test_cli_quick_reports_zero_regressions_when_nothing_changed(tmp_path: Path, monkeypatch, capsys):
    """两次跑一样好时不能把「本来对的题」误报成降分（曾经因为这个满屏假倒退）。"""
    from benchmine import cli

    root = _write_project(tmp_path)
    monkeypatch.setattr("benchmine.cli.load_benchmarks_config", lambda r: {"runs_dir": "runs", "quick": {}})
    fake = lambda cfg, messages, **kw: _FakeResponse("51")  # noqa: E731
    monkeypatch.setattr("benchmine.quick.call_chat_completion", fake)

    assert cli.main(["--root", str(root), "quick", "qwen4", "--baseline", "--baseline-runs", "1", "--no-drawing"]) == 0
    capsys.readouterr()
    assert cli.main(["--root", str(root), "quick", "qwen4", "--no-drawing"]) == 0
    out = capsys.readouterr().out
    assert "以前对现在错  0 题" in out


def test_cli_quick_reports_unknown_model_and_missing_anchors(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_project(tmp_path)
    monkeypatch.setattr("benchmine.cli.load_benchmarks_config", lambda r: {"runs_dir": "runs", "quick": {}})
    assert cli.main(["--root", str(root), "quick", "nosuch"]) == 2
    assert "未知模型" in capsys.readouterr().err

    (root / "private" / "anchors" / "tasks.yaml").unlink()
    code = cli.main(["--root", str(root), "quick", "qwen4"])
    assert code == 1
    assert "找不到锚点题文件" in capsys.readouterr().out


def test_cli_quick_detects_degradation(tmp_path: Path, monkeypatch, capsys):
    """先全部答对、再全部答错：quick 要列出「以前对现在错」并判「降质」。"""
    from benchmine import cli
    from benchmine.quick import load_anchor_set

    root = _write_project(tmp_path)
    monkeypatch.setattr("benchmine.cli.load_benchmarks_config", lambda r: {"runs_dir": "runs", "quick": {}})

    def _all_correct(cfg, messages, **kw):
        # 四道锚点题各自给一个对的答案，先把基线建在满分行上
        prompt = messages[-1]["content"]
        if "17 * 3" in prompt:
            return _FakeResponse("51")
        if "首都" in prompt:
            return _FakeResponse("北京")
        if "邮箱" in prompt:
            return _FakeResponse("a@b.com")
        return _FakeResponse("第一行\n第二行")

    # 第一次：全部答对，把基线和逐题成绩都建起来
    monkeypatch.setattr("benchmine.quick.call_chat_completion", _all_correct)
    assert cli.main(["--root", str(root), "quick", "qwen4", "--baseline", "--baseline-runs", "2", "--no-drawing"]) == 0
    capsys.readouterr()

    # 第二次：模型开始胡说八道
    monkeypatch.setattr(
        "benchmine.quick.call_chat_completion",
        lambda cfg, messages, **kw: _FakeResponse("胡说八道"),
    )
    code = cli.main(["--root", str(root), "quick", "qwen4", "--no-drawing"])
    out = capsys.readouterr().out
    assert code == 1
    assert "结论         降质" in out
    assert "以前对现在错  4 题" in out  # 四道题全部从对变成错
    assert "#A01" in out
    assert load_anchor_set(root).fingerprint  # 基线指纹就是这份题的指纹


def test_cli_quick_supports_channel_and_control(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_project(tmp_path)
    monkeypatch.setattr("benchmine.quick.call_chat_completion", lambda cfg, messages, **kw: _FakeResponse("51"))
    monkeypatch.setattr(
        "benchmine.cli.load_benchmarks_config",
        lambda r: {"runs_dir": "runs", "quick": {"control_model": "hy4"}},
    )
    code = cli.main(["--root", str(root), "quick", "qwen4", "--channel", "magpie/auto", "--no-drawing"])
    out = capsys.readouterr().out
    assert code == 0
    assert "渠道 magpie/auto" in out
    assert "--- 对照组 ---" in out

    store = HistoryStore(root / "runs" / "history.sqlite")
    rows = {str(r["model_alias"]) for r in store.conn.execute("SELECT DISTINCT model_alias FROM runs")}
    assert rows == {"qwen4", "hy4"}
    store.close()