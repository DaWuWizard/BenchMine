"""私人改代码题的抽题规则：确定性、覆盖新题、题数不变。

为什么要有这个文件（给不懂代码的人看）：
以前按目录名排序取前 N 题，新加的题永远排在最后，quick/default 档根本跑不到；
要覆盖新题就得改题数或靠随机数，前者拖慢默认档，后者让成绩没法前后比。
现在改成「在排序后的题里等距取 N 道」：题数不变、不用随机、最后一道新题必进。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import benchmine.bench_version as bv  # noqa: E402
import benchmine.coding_runner as cr  # noqa: E402
from benchmine.client import ModelConfig  # noqa: E402
from benchmine.plan import CODING_SELECTION_RULE, select_task_indices  # noqa: E402


def test_even_selection_covers_new_tasks_without_adding_slots():
    """9 道题：default 抽 5 道、quick 抽 2 道，都含最后一道新题，题数没变。"""
    assert select_task_indices(9, 5) == [0, 2, 4, 6, 8]
    assert select_task_indices(9, 2) == [0, 8]
    assert len(select_task_indices(9, 5)) == 5
    assert select_task_indices(9, 5)[-1] == 8


def test_selection_is_deterministic_and_handles_edge_cases():
    """同一输入永远同一输出；不限题数/题数超过总数时全取。"""
    assert select_task_indices(9, 5) == select_task_indices(9, 5)
    assert select_task_indices(9, None) == list(range(9))
    assert select_task_indices(9, 12) == list(range(9))
    assert select_task_indices(9, 1) == [0]
    assert select_task_indices(0, 5) == []


def test_selection_rule_is_in_fingerprint(monkeypatch, tmp_path: Path):
    """抽题规则变了指纹就得变，旧成绩自动不混比。"""
    import benchmine.plan as plan

    before = bv.question_fingerprint(tmp_path, {})
    monkeypatch.setattr(plan, "CODING_SELECTION_RULE", "different_rule")
    after = bv.question_fingerprint(tmp_path, {})
    assert after != before
    assert CODING_SELECTION_RULE == "evenly_spaced_v1"


def test_run_coding_eval_uses_even_selection(monkeypatch, tmp_path: Path):
    """端到端确认 runner 用的是等距抽题，而不是简单切片。"""
    coding_dir = tmp_path / "private" / "coding"
    for number in range(1, 10):
        folder = coding_dir / f"{number:02d}_task"
        folder.mkdir(parents=True)
        (folder / "task.toml").write_text(
            f'id = "PC{number:02d}"\ntitle = "task {number}"\nrepo_path = ""\n'
            'base_commit = ""\ntest_cmd = "pytest"\n',
            encoding="utf-8",
        )
        (folder / "instruction.md").write_text("做题\n", encoding="utf-8")

    class FakeProxy:
        base_url = "http://127.0.0.1:1/v1"

        def __init__(self, **kwargs):
            pass

        def start(self):
            return self

        def stop(self):
            pass

        def summary(self):
            return {}

        def endpoint(self):
            return ("127.0.0.1", 1)

    monkeypatch.setattr(cr, "probe_sandbox", lambda: "/usr/bin/sandbox-exec")
    monkeypatch.setattr(cr, "ModelProxy", FakeProxy)
    seen: list[str] = []

    def fake_attempt(model_cfg, task, **kwargs):
        seen.append(str(task["id"]))
        return {
            "repeat": kwargs["repeat"],
            "passed": True,
            "score": 1.0,
            "elapsed_sec": 0.1,
        }

    monkeypatch.setattr(cr, "_run_one_attempt", fake_attempt)
    cfg = ModelConfig(alias="m", display_name="m", vendor="本地", base_url="http://127.0.0.1:1/v1", model="m")
    cr.run_coding_eval(cfg, coding_dir, repeats=1, limit=5)
    assert seen == ["PC01", "PC03", "PC05", "PC07", "PC09"]
