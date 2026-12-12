"""PR #5 复核：证明调度加速引入的问题（假模型，不碰网络）。"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_scheduler_launcher import _category, _fake_root, _model, _scored_result  # noqa: E402
from benchmine import cli, compare_runner  # noqa: E402
from benchmine.plan import TestPlan  # noqa: E402


def test_parallel_compare_persists_finished_models_even_if_one_crashes(tmp_path, monkeypatch):
    """并行 compare 里一个模型崩了，已经跑完的模型成绩单也必须落盘（原串行逻辑是每个模型跑完立刻存）。"""
    yaml = """
models:
  a: {vendor: v, base_url: "http://127.0.0.1:9/v1", model: a, quota_pool: pa}
  b: {vendor: v, base_url: "http://127.0.0.1:9/v1", model: b, quota_pool: pb}
judge: {vendor: j, base_url: "http://127.0.0.1:9/v1", model: j}
"""
    root = _fake_root(tmp_path, yaml)
    saved = []
    monkeypatch.setattr(cli, "save_run_outputs", lambda rd, d, tag="": (saved.append(rd["model_alias"]), (Path("x"), Path("y")))[1])
    monkeypatch.setattr(cli, "record_run_history", lambda *a, **k: None)

    def fake_run(cfg, plan, **kw):
        if cfg.alias == "b":
            time.sleep(0.3)
            raise RuntimeError("boom")
        return compare_runner.ModelRun(alias="a", run_data={"model_alias": "a", "categories": [], "overall_score": 0.5,
                                                            "started_at": "", "finished_at": "", "total_elapsed_sec": 1})
    monkeypatch.setattr(cli, "run_model_plan", fake_run)
    with pytest.raises(RuntimeError):
        cli.main(["--root", str(root), "compare", "a", "b", "-y", "--non-interactive"])
    assert saved == ["a"], "a 已跑完却没保存，b 崩溃让整批成绩丢失"


def test_unset_max_connections_does_not_serialize_parallel_categories(tmp_path, monkeypatch):
    """category_parallelism=3 但没写 max_connections：类目应真的并行，而不是被渠道闸门(默认1)卡成串行。"""
    active = peak = 0
    lock = threading.Lock()

    def fake_exec(cfg, cat, **kw):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.1)
        with lock:
            active -= 1
        return _scored_result(cat.category)

    monkeypatch.setattr(compare_runner, "execute_category", fake_exec)
    plan = TestPlan(tier="x", categories=[_category(n) for n in "abc"], estimated_min=1) if "estimated_min" in TestPlan.__dataclass_fields__ else None
    assert plan is not None
    compare_runner.run_model_plan(_model(category_parallelism=3), plan, root=tmp_path, bench_cfg={})
    assert peak > 1


def test_unset_max_connections_is_not_overridden(tmp_path, monkeypatch):
    """没写 max_connections 时，类目拿到的配置必须仍是 None，不能塞个默认 1 盖掉公开层配置。"""
    seen = []

    def fake_exec(cfg, cat, **kw):
        seen.append(cfg.max_connections)
        return _scored_result(cat.category)

    monkeypatch.setattr(compare_runner, "execute_category", fake_exec)
    plan = TestPlan(tier="x", categories=[_category(n) for n in "ab"], estimated_min=1)
    compare_runner.run_model_plan(_model(category_parallelism=2), plan, root=tmp_path, bench_cfg={})
    assert seen == [None, None]


def test_parallel_categories_keep_configured_connections_total(tmp_path, monkeypatch):
    """max_connections=4、类目并行 2：每类 2 连接，合计仍是 4；不得把总连接降到低于配置。"""
    seen = []

    def fake_exec(cfg, cat, **kw):
        seen.append(cfg.max_connections)
        return _scored_result(cat.category)

    monkeypatch.setattr(compare_runner, "execute_category", fake_exec)
    plan = TestPlan(tier="x", categories=[_category(n) for n in "ab"], estimated_min=1)
    compare_runner.run_model_plan(_model(category_parallelism=2, max_connections=4), plan, root=tmp_path, bench_cfg={})
    assert seen == [2, 2]
