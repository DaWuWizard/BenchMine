"""复核 PR #1 时发现的第二处「评分口径松了却没算换题」。

题库指纹原来只算题面（题号 + 题干 + 几个判分字段），评分要点 key_points、通过规则
pass_rules 和改代码题的验收测试都不在里面。于是只把 pass_rules 放宽、或把验收测试的
断言删掉，题号与题干一个字没动，指纹不变、版本号不进位，新旧成绩还挂在同一条趋势线上比
——看着像模型变好了，其实是尺子松了。

修法是整道题的判分口径都算进指纹（出处备注这类不影响判分的字段除外），
改代码题目录里的 tests/ 也逐文件算进去；缓存与虚拟环境（__pycache__ / .venv）不算。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine.bench_version import load_version, question_fingerprint, stamp_version  # noqa: E402


# ==============================================================================
# 一、题目文件：评分要点 / 通过规则 / 参考答案都算进指纹
# ==============================================================================


def _bench_cfg() -> dict[str, Any]:
    return {"personal": {"zh_report_file": "private/zh_report/tasks.yaml"}, "public": {}, "tiers": {}}


def _write_zh_report(root: Path, **overrides: Any) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": "Z01",
        "title": "写周报",
        "prompt": "把内部周报改写成一篇文章",
        "key_points": ["要点一", "要点二"],
        "pass_rules": ["必须给出耗时数字"],
        "reference_answer": "参考文章",
    }
    task.update(overrides)
    tasks_dir = root / "private" / "zh_report"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "tasks.yaml").write_text(
        yaml.safe_dump({"tasks": [task]}, allow_unicode=True), encoding="utf-8"
    )
    return _bench_cfg()


def test_fingerprint_covers_key_points(tmp_path: Path):
    """只改评分要点：题号题干都没动，也要算换题。"""
    before = question_fingerprint(tmp_path, _write_zh_report(tmp_path))
    after = question_fingerprint(tmp_path, _write_zh_report(tmp_path, key_points=["要点一", "要点二", "要点三"]))
    assert before != after


def test_fingerprint_covers_pass_rules(tmp_path: Path):
    """只把通过规则放宽：尺子松了就算换题，否则新旧成绩会挂在同一条线上比。"""
    before = question_fingerprint(tmp_path, _write_zh_report(tmp_path))
    after = question_fingerprint(tmp_path, _write_zh_report(tmp_path, pass_rules=[]))
    assert before != after


def test_fingerprint_covers_reference_answer(tmp_path: Path):
    """参考答案也是评委判分的依据，改了要算换题。"""
    before = question_fingerprint(tmp_path, _write_zh_report(tmp_path))
    after = question_fingerprint(tmp_path, _write_zh_report(tmp_path, reference_answer="另一篇参考文章"))
    assert before != after


def test_fingerprint_is_stable_for_the_same_questions(tmp_path: Path):
    """同一套题重复算指纹要一样，不然每次跑都白白进位版本号。"""
    first = question_fingerprint(tmp_path, _write_zh_report(tmp_path))
    assert question_fingerprint(tmp_path, _write_zh_report(tmp_path)) == first


def test_source_metadata_alone_does_not_count_as_a_new_question(tmp_path: Path):
    """出处备注（来源、备注）改了不算换题：它不影响这道题怎么判分。"""
    before = question_fingerprint(tmp_path, _write_zh_report(tmp_path))
    after = question_fingerprint(tmp_path, _write_zh_report(tmp_path, source="内部周报", note="补了一句备注"))
    assert before == after


# ==============================================================================
# 二、改代码题目录：验收测试算进指纹，缓存与虚拟环境不算
# ==============================================================================


def _coding_dir(root: Path, assertion: str) -> None:
    task_dir = root / "private" / "coding" / "bugfix"
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text(
        'id = "C01"\ntitle = "修个 bug"\nrepo_path = ""\nbase_commit = ""\ntest_cmd = "pytest tests"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("给字符串工具加一个安全截断函数。\n", encoding="utf-8")
    (task_dir / "tests" / "test_truncate.py").write_text(
        f"def test_truncate():\n    assert truncate('abcdefg', 3) == {assertion}\n", encoding="utf-8"
    )


def _coding_bench_cfg() -> dict[str, Any]:
    return {"personal": {"coding_dir": "private/coding"}, "public": {}, "tiers": {}}


def test_fingerprint_covers_acceptance_tests(tmp_path: Path):
    """验收测试被改松（断言变了）而 task.toml 没动：也要算换题。"""
    _coding_dir(tmp_path, "'abc'")
    before = question_fingerprint(tmp_path, _coding_bench_cfg())
    _coding_dir(tmp_path, "'a'")  # 同一个测试文件，断言放宽
    assert question_fingerprint(tmp_path, _coding_bench_cfg()) != before


def test_caches_and_virtualenv_do_not_count_as_new_questions(tmp_path: Path):
    """题目录里的 __pycache__ / .venv 变化不算换题。"""
    _coding_dir(tmp_path, "'abc'")
    before = question_fingerprint(tmp_path, _coding_bench_cfg())
    junk = tmp_path / "private" / "coding" / "bugfix" / "__pycache__"
    junk.mkdir()
    (junk / "test_truncate.cpython-312.pyc").write_bytes(b"\x00\x01")
    venv = tmp_path / "private" / "coding" / "bugfix" / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = /x\n", encoding="utf-8")
    assert question_fingerprint(tmp_path, _coding_bench_cfg()) == before


# ==============================================================================
# 三、只改评分口径也要让版本号进位
# ==============================================================================


def test_version_bumps_when_only_the_scoring_rules_change(tmp_path: Path):
    """只放宽 pass_rules 也要让版本号进位：旧基线自动作废，不跟新尺子比。"""
    first = stamp_version(tmp_path, _write_zh_report(tmp_path), note="第一版题")
    second = stamp_version(tmp_path, _write_zh_report(tmp_path, pass_rules=[]), note="放宽通过规则")
    assert second["changed"] is True
    assert second["version"] != first["version"]
    assert second["fingerprint"] != first["fingerprint"]
    assert load_version(tmp_path)["version"] == second["version"]