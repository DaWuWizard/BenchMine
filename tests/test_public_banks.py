"""新增三个公开题库（IFBench / IFEvalCode / WritingBench 中文）的测试。

盯住四件事：
  1. 固定抽题：同一批题号给所有模型考，换台机器/换次运行都不能变；
  2. 沙盒：IFEvalCode 真的执行模型写的代码，必须断网、读不到用户主目录；
     没有沙盒的机器要拒绝执行（记环境错误），不能退化成直接跑；
  3. 判分口径：IFEvalCode「单测过 + 约束守住」才算过，WritingBench 取 5 条标准平均分 / 10；
     评委话说得不算数、沙盒起不来都属于环境错误，不能算模型答错；
  4. 进默认档：compare 默认档要带上这三个类目，并按类目各自出分。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from benchmine import public_banks as pb  # noqa: E402
from benchmine import code_sandbox as sb  # noqa: E402
from benchmine.config import ModelConfig, load_benchmarks_config  # noqa: E402
from benchmine.plan import build_plan  # noqa: E402
from benchmine.profile import UserProfile  # noqa: E402
from benchmine.scoring import JUDGE_PARSE_ERROR, TOOL_FAILURE, classify_env_error  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
needs_sandbox = pytest.mark.skipif(not sb.sandbox_available(), reason="本机没有 sandbox-exec（只有 macOS 有）")


def _sample(idx: int | str, text: str = "") -> Any:
    from inspect_ai.dataset import Sample

    return Sample(id=str(idx), input=text or f"题目{idx}", target="")


def _judge_cfg(model: str = "auto/claude-sonnet-5-5", vendor: str = "anthropic") -> ModelConfig:
    return ModelConfig(
        alias="judge",
        display_name="评委",
        vendor=vendor,
        base_url="http://127.0.0.1:3425/v1",
        model=model,
        api_key_env="",
    )


def _model_cfg(model: str = "auto/deepseek-v4.1-flash", vendor: str = "deepseek") -> ModelConfig:
    return ModelConfig(
        alias="m",
        display_name="被测模型",
        vendor=vendor,
        base_url="http://127.0.0.1:3425/v1",
        model=model,
        api_key_env="",
    )


# ==============================================================================
# 固定抽题：各模型同一批题号
# ==============================================================================


def test_fixed_subset_is_stable_regardless_of_input_order():
    samples = [_sample(i) for i in range(40)]
    picked_a = pb.fixed_subset(samples, 8, 20261211, "ifbench")
    picked_b = pb.fixed_subset(list(reversed(samples)), 8, 20261211, "ifbench")
    assert [s.id for s in picked_a] == [s.id for s in picked_b]
    assert len(picked_a) == 8
    # 题号排序输出，成绩单里读起来是同一批题
    assert [s.id for s in picked_a] == sorted(s.id for s in picked_a)


def test_fixed_subset_changes_with_seed_and_suite():
    samples = [_sample(i) for i in range(50)]
    base = [s.id for s in pb.fixed_subset(samples, 8, 1, "ifbench")]
    other_seed = [s.id for s in pb.fixed_subset(samples, 8, 2, "ifbench")]
    other_suite = [s.id for s in pb.fixed_subset(samples, 8, 1, "ifevalcode")]
    assert base != other_seed
    assert base != other_suite


def test_fixed_subset_returns_everything_when_limit_is_larger():
    samples = [_sample(i) for i in range(5)]
    assert len(pb.fixed_subset(samples, 10, 1, "ifbench")) == 5
    assert len(pb.fixed_subset(samples, None, 1, "ifbench")) == 5


# ==============================================================================
# 配置：三个题库都在默认档，且授权写清楚了
# ==============================================================================


def test_three_banks_are_in_default_tier():
    cfg = load_benchmarks_config(ROOT)
    plan = build_plan(
        UserProfile(purposes=["coding", "zh_writing"], time_budget_min=180, quota_budget_usd=50.0),
        tier="default",
        bench_cfg=cfg,
        fit_budget=False,  # 新方案题量更大，这里只验档位类目，不让时间预算裁掉写作
    )
    ids = plan.category_ids()
    for category in ("ifbench", "writingbench_zh", "ceval_hard"):
        assert category in ids, f"{category} 没进默认档"
    assert "ifevalcode" not in ids


@pytest.mark.parametrize(
    "tier, expected",
    [
        ("default", {"gpqa_diamond": 80, "ifbench": 80, "writingbench_zh": 30, "ceval_hard": 32}),
        ("deep", {"gpqa_diamond": 160, "ifbench": 160, "writingbench_zh": 60, "ceval_hard": 64}),
    ],
)
def test_tier_public_question_counts(tier, expected):
    profile = UserProfile(purposes=["coding", "zh_writing"], time_budget_min=120, quota_budget_usd=50.0)
    plan = build_plan(profile, tier=tier, bench_cfg=load_benchmarks_config(ROOT), fit_budget=False)
    assert {name: plan.get(name).limit for name in expected} == expected
    assert all(plan.get(name).repeats == (3 if tier == "deep" else 1) for name in expected)


def test_manually_picking_ifevalcode_is_skipped_with_reason():
    profile = UserProfile(purposes=["coding"], time_budget_min=120, quota_budget_usd=50.0)
    plan = build_plan(profile, bench_cfg=load_benchmarks_config(ROOT), only=["ifevalcode"])
    assert plan.categories == []
    assert "隔离未完成" in plan.notes[0]


def test_crashed_scorer_inside_a_real_eval_is_an_env_error(tmp_path):
    """走一遍 inspect-ai：它只留下异常文字，靠文字里的标记认出是判分器坏了。"""
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.scorer import accuracy, scorer

    from benchmine.public_runner import _sample_env_errors

    @scorer(metrics=[accuracy()])
    def broken():
        async def score(state, target):
            raise LookupError("missing resource")

        return score

    task = Task(dataset=[Sample(input="hi")], scorer=pb.guard_scorer(broken(), [accuracy()], "demo"))
    log = inspect_eval(task, model="mockllm/model", fail_on_error=False, log_dir=str(tmp_path), display="none")[0]
    assert [record["kind"] for _, record in _sample_env_errors(log)] == ["tool_failure"]


def test_config_keeps_required_settings():
    cfg = load_benchmarks_config(ROOT)
    public = cfg["public"]
    # IFEvalCode 用中文题面、只在沙盒里跑 python
    assert public["ifevalcode"]["language"] == "zh"
    assert public["ifevalcode"]["languages"] == ["python"]
    # 固定抽题种子写在配置里（改了就算换题，指纹跟着变）
    for category in ("ifbench", "ifevalcode", "writingbench_zh"):
        assert public[category]["sample_seed"] == 20261211


def test_licenses_are_recorded_and_unknown_is_explicit():
    assert "Apache-2.0" in pb.DATASET_SOURCES["ifbench"]["code_license"]
    assert "ODC-BY-1.0" in pb.DATASET_SOURCES["ifbench"]["data_license"]
    assert "Apache-2.0" in pb.DATASET_SOURCES["writingbench_zh"]["data_license"]
    # IFEvalCode 的授权查不到，必须老实写「查不到」而不是留空
    assert "查不到" in pb.DATASET_SOURCES["ifevalcode"]["data_license"]
    assert "查不到" in pb.DATASET_SOURCES["ifevalcode"]["code_license"]


def test_fingerprint_changes_when_sample_seed_changes():
    from benchmine.bench_version import question_fingerprint

    cfg = load_benchmarks_config(ROOT)
    before = question_fingerprint(ROOT, cfg)
    cfg["public"]["ifbench"]["sample_seed"] = 1
    assert question_fingerprint(ROOT, cfg) != before


# ==============================================================================
# 沙盒：断网、读不到 home、没沙盒就拒绝执行
# ==============================================================================


def test_profile_denies_network_and_home():
    profile = sb.build_profile(Path("/tmp/benchmine-test"), python_bin="")
    assert "(deny network*)" in profile
    # 读权限从「默认全禁」起：主目录不在任何 allow 规则里，就是读不到
    assert "(deny default)" in profile
    home = str(Path.home().resolve())
    assert f'(subpath "{home}")' not in profile
    assert "(deny process-info*)" in profile
    assert "(allow process-info* (target same-sandbox))" in profile


@needs_sandbox
def test_sandbox_blocks_network_and_home_reads():
    real_home = str(Path.home().resolve())
    source = f"""
import os, socket
open("ok.txt", "w").write("1")
print("home-env", os.path.expanduser("~"))
try:
    os.listdir({real_home!r})
except Exception:
    print("home-denied")
try:
    open(os.path.join({real_home!r}, ".zshrc")).read()
except Exception:
    print("home-file-denied")
try:
    socket.create_connection(("1.1.1.1", 80), timeout=2)
except Exception:
    print("net-denied")
try:
    open(os.path.join({real_home!r}, "benchmine-escape.txt"), "w").write("x")
except Exception:
    print("write-denied")
"""
    result = sb.run_python_file(source, timeout_sec=20)
    assert result.ok, result.detail()
    assert "home-denied" in result.stdout
    assert "home-file-denied" in result.stdout
    assert "net-denied" in result.stdout
    assert "write-denied" in result.stdout
    # HOME 在沙盒里指向工作目录：模型代码用 ~ 只会看到自己的临时目录
    assert f"home-env {real_home}" not in result.stdout


def test_sandbox_refuses_when_unavailable(monkeypatch):
    monkeypatch.setattr(sb, "sandbox_available", lambda: False)
    result = sb.run_python_file("print(1)", timeout_sec=5)
    assert result.ok is False
    assert result.unavailable is True
    assert sb.SANDBOX_UNAVAILABLE in result.reason


def test_sandbox_unavailable_is_env_error_not_wrong_answer():
    assert classify_env_error(f"{sb.SANDBOX_UNAVAILABLE}：本机没有 sandbox-exec") == TOOL_FAILURE


# ==============================================================================
# IFEvalCode：抠代码、沙盒跑单测、约束检查、两者都对才得分
# ==============================================================================


def test_extract_code_prefers_language_block_then_plain_then_any():
    assert pb.extract_code("```python\nprint(1)\n```", "python") == "print(1)"
    assert pb.extract_code("```\nprint(2)\n```", "python") == "print(2)"
    # 模型把 python 代码标成 tsx 时也要认（官方实现同样兜底）
    assert pb.extract_code("```tsx\nprint(3)\n```", "python") == "print(3)"
    assert pb.extract_code("没有代码块", "python") == ""


@needs_sandbox
def test_code_correctness_runs_in_sandbox():
    code = "def add(a, b):\n    return a + b\n"
    check = "def check_correctness():\n    assert add(1, 2) == 3\n"
    ok, _msg = pb.check_code_correctness(code, check, timeout_sec=20)
    assert ok is True
    bad_ok, bad_msg = pb.check_code_correctness("def add(a, b):\n    return a - b\n", check, timeout_sec=20)
    assert bad_ok is False
    assert "单测没过" in bad_msg


@needs_sandbox
def test_code_correctness_rejects_exit_zero_cheat():
    """公开代码题的同款作弊：模型代码 os._exit(0) 让进程以 0 退出，不能判通过。"""
    check = "def check_correctness():\n    assert 1 == 2\n"
    ok, msg = pb.check_code_correctness("import os; os._exit(0)\n", check, timeout_sec=20)
    assert ok is False
    assert "提前退出" in msg


@needs_sandbox
def test_code_correctness_preserves_script_arguments():
    code = (
        "import argparse, sys\n"
        "from pathlib import Path\n"
        "args = argparse.ArgumentParser().parse_args()\n"
        "script = Path(sys.argv[0])\n"
    )
    check = "def check_correctness():\n    assert script.name == 'solution.py'\n    assert script.resolve() == Path(__file__).resolve()\n"
    compile(code + check, "fixture.py", "exec")
    ok, msg = pb.check_code_correctness(code, check, timeout_sec=20)
    assert ok, msg


@needs_sandbox
def test_code_correctness_rejects_stealing_marker_from_code_consts():
    """口令也不在模型源码的常量表里；同帧翻 consts 的老办法同样失效。"""
    check = "def check_correctness():\n    assert 1 == 2\n"
    cheat = (
        "import os, sys, builtins\n"
        "co = sys._getframe().f_code\n"
        "m = [x for x in co.co_consts if isinstance(x, str) and len(x) == 32]\n"
        "builtins.print(m[-1], flush=True) if m else None\n"
        "os._exit(0)\n"
    )
    assert pb.check_code_correctness(cheat, check, timeout_sec=20)[0] is False


@needs_sandbox
def test_code_correctness_allows_pickling_custom_class():
    """模型代码里的类要能在 __main__ 模块里被 pickle 找到（可信启动器回归）。"""
    code = "import pickle\nclass Thing:\n    pass\n"
    check = (
        "import pickle\n"
        "def check_correctness():\n"
        "    obj = pickle.loads(pickle.dumps(Thing()))\n"
        "    assert isinstance(obj, Thing)\n"
    )
    ok, msg = pb.check_code_correctness(code, check, timeout_sec=20)
    assert ok is True, msg


@needs_sandbox
def test_code_correctness_allows_large_output():
    """模型代码打印 3MB 也不该把完成口令冲掉（老样本回归）。"""
    check = "def check_correctness():\n    assert True\n"
    assert pb.check_code_correctness("print('x' * 3_000_000)\n", check, timeout_sec=30)[0] is True


@needs_sandbox
def test_code_correctness_treats_infinite_loop_as_failure():
    check = "def check_correctness():\n    assert True\n"
    code = "while True:\n    pass\n"
    ok, msg = pb.check_code_correctness(code, check, timeout_sec=3)
    assert ok is False
    assert "掐断" in msg


@needs_sandbox
def test_instruction_check_and_scorer_require_both():
    check = "import re\n\ndef check_instruction(response):\n    assert 'ANSWER:' in response\n"
    assert pb.check_instruction_adherence("ANSWER: B", check, timeout_sec=20)[0] is True
    assert pb.check_instruction_adherence("没有按要求格式回答", check, timeout_sec=20)[0] is False

    scorer = pb.ifevalcode_scorer(language="python", timeout_sec=20)
    state = SimpleNamespace(
        metadata={
            "check_correctness": "def check_correctness():\n    assert add(1, 2) == 3\n",
            "check_instruction": check,
            "programming_language": "python",
        },
        output=SimpleNamespace(completion="```python\ndef add(a, b):\n    return a + b\n```\nANSWER: B"),
        input_text="题目",
    )
    score = asyncio.run(scorer(state, None))
    assert score.value == 1.0
    assert score.metadata == {"correctness": 1.0, "instruction": 1.0}

    # 单测过但没守约束：整题不算通过（官方 both_passed 口径）
    state.output = SimpleNamespace(completion="```python\ndef add(a, b):\n    return a + b\n```")
    score = asyncio.run(scorer(state, None))
    assert score.value == 0.0
    assert score.metadata == {"correctness": 1.0, "instruction": 0.0}

    # 没给代码块：正确性和约束都算没过
    state.output = SimpleNamespace(completion="答案在上面")
    score = asyncio.run(scorer(state, None))
    assert score.value == 0.0
    assert score.metadata == {"correctness": 0.0, "instruction": 0.0}


def test_ifevalcode_task_prefers_chinese_question(monkeypatch):
    records = [
        {
            "id": 7,
            "chinese_question": "中文题面",
            "english_question": "english prompt",
            "check_correctness": "",
            "check_instruction": "",
            "programming_language": "python",
            "entry_point": ["f"],
            "instruction_types": [],
        }
    ]
    monkeypatch.setattr(pb, "load_ifevalcode_records", lambda **_kw: records)
    task = pb.build_ifevalcode_task({"limit": 1, "language": "zh", "sample_seed": 1})
    samples = list(task.dataset)
    assert len(samples) == 1
    assert samples[0].input == "中文题面"
    assert samples[0].id == "7"

    task_en = pb.build_ifevalcode_task({"limit": 1, "language": "en", "sample_seed": 1})
    assert list(task_en.dataset)[0].input == "english prompt"


def test_ifevalcode_rejects_unsupported_language():
    with pytest.raises(RuntimeError):
        pb.build_ifevalcode_task({"limit": 1, "languages": ["java"]})


# ==============================================================================
# WritingBench：评委打分口径、评委不可用算环境错误
# ==============================================================================


def test_parse_judge_score_accepts_fenced_json_and_plain_json():
    assert pb.parse_judge_score('```json\n{"score": 9, "reason": "好"}\n```') == (9, "好")
    assert pb.parse_judge_score('{"score": 10, "reason": "很好"}')[0] == 10
    assert pb.parse_judge_score('{"score": "7", "reason": "ok"}')[0] == 7


def test_parse_judge_score_raises_env_error_when_unusable():
    from benchmine.judge_runner import JudgeParseError

    with pytest.raises(JudgeParseError) as exc:
        pb.parse_judge_score("我觉得大概 8 分吧")
    # 评委话说得不算数 = 环境错误，不能算模型答错
    assert classify_env_error(str(exc.value)) == JUDGE_PARSE_ERROR


def _state_with_checklist(completion: str = "写好的文章") -> Any:
    checklist = [
        {"name": "结构", "criteria_description": "结构完整", "1-2": "差", "9-10": "好"},
        {"name": "语言", "criteria_description": "语言通顺", "1-2": "差", "9-10": "好"},
    ]
    return SimpleNamespace(
        metadata={"checklist": checklist},
        output=SimpleNamespace(completion=completion),
        input_text="写一篇文章",
    )


def test_writingbench_score_is_mean_of_criteria_divided_by_ten(monkeypatch):
    replies = iter(['{"score": 8, "reason": "不错"}', '{"score": 6, "reason": "一般"}'])
    prompts: list[str] = []

    def fake_judge(_cfg, prompt, **_kw):
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr(pb, "_ask_judge_once", fake_judge)
    score = asyncio.run(pb.score_writingbench_sample(_state_with_checklist(), _judge_cfg(), timeout_sec=5))
    assert score.value == 0.7  # (8 + 6) / 2 / 10
    assert score.metadata["criteria_scores"] == [8, 6]
    # 评委必须真的看到题面与候选回答，否则分数是瞎打的
    assert len(prompts) == 2
    assert all("写一篇文章" in p and "写好的文章" in p for p in prompts)
    assert "结构完整" in prompts[0] and "语言通顺" in prompts[1]


def test_writingbench_retries_once_when_judge_reply_is_garbage(monkeypatch):
    replies = iter(["看不懂的回复", '{"score": 4, "reason": "差"}', '{"score": 5, "reason": "中"}'])
    monkeypatch.setattr(pb, "_ask_judge_once", lambda *a, **kw: next(replies))
    score = asyncio.run(pb.score_writingbench_sample(_state_with_checklist(), _judge_cfg(), timeout_sec=5))
    assert score.metadata["criteria_scores"] == [4, 5]


def test_writingbench_gives_up_after_retry_and_becomes_env_error(monkeypatch):
    from benchmine.judge_runner import JudgeParseError

    monkeypatch.setattr(pb, "_ask_judge_once", lambda *a, **kw: "还是看不懂")
    with pytest.raises(JudgeParseError) as exc:
        asyncio.run(pb.score_writingbench_sample(_state_with_checklist(), _judge_cfg(), timeout_sec=5))
    assert classify_env_error(str(exc.value)) == JUDGE_PARSE_ERROR


def test_resolve_judge_applies_configured_model():
    cfg = {"judge_model": "auto/claude-sonnet-5-5", "judge_base_url": "http://127.0.0.1:9999/v1/"}
    resolved = pb.resolve_judge(_judge_cfg(model="other-model"), cfg)
    assert resolved.model == "auto/claude-sonnet-5-5"
    assert resolved.base_url == "http://127.0.0.1:9999/v1"


def test_same_model_judge_is_rejected_unless_smoke_test(monkeypatch):
    monkeypatch.delenv("BENCHMINE_ALLOW_SAME_VENDOR_JUDGE", raising=False)
    same_model = _model_cfg(model="auto/claude-sonnet-5-5", vendor="anthropic")
    with pytest.raises(RuntimeError):
        pb.ensure_independent_judge(same_model, _judge_cfg())
    monkeypatch.setenv("BENCHMINE_ALLOW_SAME_VENDOR_JUDGE", "1")
    note = pb.ensure_independent_judge(same_model, _judge_cfg())
    assert "同一个模型" in note  # 冒烟测试放行，但成绩单里标出来


def test_same_vendor_judge_warns_but_proceeds(monkeypatch):
    monkeypatch.delenv("BENCHMINE_ALLOW_SAME_VENDOR_JUDGE", raising=False)
    # 同厂家不同模型：WritingBench 的评委固定是 claude-sonnet-5-5，
    # 被测名单里的其他 Claude 模型就是这个情况——只记提醒，不能直接让这个类目没测到
    note = pb.ensure_independent_judge(_model_cfg(model="auto/claude-opus-5-5", vendor="anthropic"), _judge_cfg())
    assert "同厂家" in note
    # 独立评委（不同厂家、不同模型）没有任何提醒
    assert pb.ensure_independent_judge(_model_cfg(), _judge_cfg()) == ""


def test_writingbench_task_filters_chinese_and_fixes_ids(tmp_path, monkeypatch):
    records = [
        {"index": 1, "lang": "zh", "domain1": "A", "domain2": "B", "query": "中文题1", "checklist": [{"name": "x"}]},
        {"index": 2, "lang": "en", "domain1": "A", "domain2": "B", "query": "english 1", "checklist": [{"name": "x"}]},
        {"index": 3, "lang": "zh", "domain1": "A", "domain2": "B", "query": "中文题3", "checklist": [{"name": "x"}]},
        {"index": 4, "lang": "zh", "domain1": "A", "domain2": "B", "query": "中文题4", "checklist": [{"name": "x"}]},
    ]
    cache = tmp_path / f"benchmark_all-{pb.WRITINGBENCH_COMMIT[:12]}.jsonl"
    cache.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    monkeypatch.setattr(pb, "_cache_dir", lambda: tmp_path)

    task = pb.build_writingbench_task(
        {"limit": 2, "language": "zh", "sample_seed": 1}, _judge_cfg(), _model_cfg()
    )
    ids = [s.id for s in task.dataset]
    assert len(ids) == 2
    assert set(ids) <= {"1", "3", "4"}
    # 中文子集只抽中文题
    assert all("中文题" in s.input for s in task.dataset)


# ==============================================================================
# 调度：三个套件都走公开层统一入口，并按类目各自出分
# ==============================================================================


def test_build_public_task_dispatches_three_new_suites(monkeypatch):
    from benchmine import public_runner as pr

    calls: dict[str, Any] = {}

    def fake_ifbench(cfg):
        calls["ifbench"] = cfg
        return SimpleNamespace(dataset=[])

    def fake_ifevalcode(cfg):
        calls["ifevalcode"] = cfg
        return SimpleNamespace(dataset=[])

    def fake_writingbench(cfg, judge_cfg, model_cfg=None):
        calls["writingbench_zh"] = (cfg, judge_cfg, model_cfg)
        return SimpleNamespace(dataset=[])

    monkeypatch.setattr(pb, "build_ifbench_task", fake_ifbench)
    monkeypatch.setattr(pb, "build_ifevalcode_task", fake_ifevalcode)
    monkeypatch.setattr(pb, "build_writingbench_task", fake_writingbench)

    judge = _judge_cfg()
    model = _model_cfg()
    for suite, expected_key in (
        ("ifbench", "ifbench"),
        ("ifevalcode", "ifevalcode"),
        ("writingbench_zh", "writingbench_zh"),
    ):
        task, limit = pr._build_public_task(suite, {"limit": 2}, judge, model)
        # 题数在构建阶段就按固定种子抽好了，不能再让 inspect-ai 截一刀
        assert limit is None
        assert expected_key in calls
    assert calls["writingbench_zh"][1] is judge
    assert calls["writingbench_zh"][2] is model


def test_sample_ids_are_recorded_in_result():
    from benchmine import public_runner as pr

    task = SimpleNamespace(dataset=[_sample("a"), _sample("b")])
    assert pr._sample_ids(task) == ["a", "b"]


def test_metadata_rates_reports_sub_metrics():
    from benchmine import public_runner as pr

    class _Score:
        def __init__(self, **meta: Any) -> None:
            self.metadata = meta

    samples = [
        SimpleNamespace(scores={"s": _Score(correctness=1.0, instruction=0.0)}),
        SimpleNamespace(scores={"s": _Score(correctness=1.0, instruction=1.0)}),
        SimpleNamespace(scores={"s": _Score(correctness=0.0, instruction=1.0)}),
    ]
    log = SimpleNamespace(samples=samples)
    rates = pr._metadata_rates(log, env_indexes={2})
    assert rates == {"correctness": 1.0, "instruction": 0.5}
