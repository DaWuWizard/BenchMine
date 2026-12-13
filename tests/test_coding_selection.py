"""私人改代码题的抽题规则：确定性、默认档覆盖全部新题、quick 口径不变。

为什么要有这个文件（给不懂代码的人看）：
以前按目录名排序取前 N 题，新加的题（PC06–PC09）在默认档根本跑不到；
上一版等距抽只保证最新一道题进默认档。现在大巫拍板「加题不换题」：
默认档从 5 道改 7 道，老题仍等距抽保留 PC01/PC03/PC05，再把最新 4 道题全加进来；
quick 仍是 2 道、抽的题完全不变。全程没有随机数。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import benchmine.bench_version as bv  # noqa: E402
import benchmine.coding_runner as cr  # noqa: E402
from benchmine.client import ModelConfig  # noqa: E402
from benchmine.plan import CODING_SELECTION_RULE, select_task_indices  # noqa: E402


def test_default_selection_keeps_old_picks_and_adds_all_new_tasks():
    """9 道题：默认 7 道 = 老题等距 3 道 + 最新 4 道；quick 仍 2 道且没变。"""
    assert select_task_indices(9, 7) == [0, 2, 4, 5, 6, 7, 8]
    assert select_task_indices(9, 2) == [0, 8]
    assert len(select_task_indices(9, 7)) == 7
    # 上一版默认档抽中的老题一个都没丢
    assert set(select_task_indices(9, 5)) <= set(select_task_indices(9, 7))


def test_selection_is_deterministic_and_handles_edge_cases():
    """同一输入永远同一输出；不限题数/题数超过总数时全取。"""
    assert select_task_indices(9, 7) == select_task_indices(9, 7)
    assert select_task_indices(9, None) == list(range(9))
    assert select_task_indices(9, 12) == list(range(9))
    assert select_task_indices(9, 1) == [0]
    assert select_task_indices(0, 5) == []


def test_default_tier_limit_is_seven_in_code_and_config():
    """内置默认档和仓库配置都要把默认档改代码题数写成 7（quick 仍 2）。"""
    import yaml

    from benchmine.plan import DEFAULT_TIERS, load_tiers

    assert DEFAULT_TIERS["default"]["limits"]["coding"] == 7
    assert DEFAULT_TIERS["quick"]["limits"]["coding"] == 2
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "benchmarks.yaml").read_text(encoding="utf-8"))
    tiers = load_tiers(cfg)
    assert tiers["default"]["limits"]["coding"] == 7
    assert tiers["quick"]["limits"]["coding"] == 2


def test_selection_rule_is_in_fingerprint(monkeypatch, tmp_path: Path):
    """抽题规则变了指纹就得变，旧成绩自动不混比。"""
    import benchmine.plan as plan

    before = bv.question_fingerprint(tmp_path, {})
    monkeypatch.setattr(plan, "CODING_SELECTION_RULE", "different_rule")
    after = bv.question_fingerprint(tmp_path, {})
    assert after != before
    assert CODING_SELECTION_RULE == "new_tail_plus_even_v2"


def test_new_tail_count_is_in_fingerprint(monkeypatch, tmp_path: Path):
    """只改「最新几道全留」的个数也会换掉抽题，必须进指纹。"""
    import benchmine.plan as plan

    before = bv.question_fingerprint(tmp_path, {})
    monkeypatch.setattr(plan, "CODING_NEW_TAIL", 3)
    assert bv.question_fingerprint(tmp_path, {}) != before


def test_run_coding_eval_uses_default_selection(monkeypatch, tmp_path: Path):
    """端到端确认 runner 用的是新抽题规则，而不是简单切片。"""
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
    cr.run_coding_eval(cfg, coding_dir, repeats=1, limit=7)
    assert seen == ["PC01", "PC03", "PC05", "PC06", "PC07", "PC08", "PC09"]
