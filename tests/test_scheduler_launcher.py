"""调度/并发/日志/限流等待的回归测试：只用假模型，不碰任何真实网关。"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import cli, compare_runner, scheduler  # noqa: E402
from benchmine.config import ModelConfig, load_models_config  # noqa: E402
from benchmine.launcher import launch_detached  # noqa: E402
from benchmine.plan import CategoryPlan, TestPlan  # noqa: E402
from benchmine.scoring import RATE_LIMIT  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _model(alias: str = "fake", **kwargs: Any) -> ModelConfig:
    defaults: dict[str, Any] = dict(
        alias=alias,
        display_name=alias,
        vendor="fake-vendor",
        base_url="http://127.0.0.1:9/v1",
        model="fake-model",
        api_key_env="",
    )
    defaults.update(kwargs)
    return ModelConfig(**defaults)


def _category(name: str) -> CategoryPlan:
    return CategoryPlan(
        category=name,
        display_name=name,
        layer="public",
        limit=2,
        repeats=1,
        required=True,
        est_sec=1.0,
    )


def _scored_result(category: str, score: float = 0.5) -> dict[str, Any]:
    return {
        "category": category,
        "layer": "public",
        "display_name": category,
        "score": score,
        "score_measured": True,
        "task_count": 2,
        "graded_task_count": 2,
        "repeats": 1,
        "avg_elapsed_sec": 1.0,
        "total_elapsed_sec": 2.0,
        "errors": 0,
        "env_errors": 0,
        "env_error_counts": {},
        "env_error_records": [],
    }


def _limited_result(category: str) -> dict[str, Any]:
    result = _scored_result(category, score=0.0)
    result.update(
        score_measured=False,
        env_errors=1,
        env_error_counts={RATE_LIMIT: 1},
        env_error_records=[{"category": category, "task_id": "", "kind": RATE_LIMIT, "detail": "429"}],
    )
    return result


def _fake_root(tmp_path: Path, models_yaml: str) -> Path:
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "models.yaml").write_text(models_yaml, encoding="utf-8")
    (tmp_path / "configs" / "benchmarks.yaml").write_text(
        """
public:
  gpqa_diamond: {display_name: "GPQA", limit: 2}
personal: {}
runs_dir: "runs"
""",
        encoding="utf-8",
    )
    return tmp_path


# ==============================================================================
# models.yaml：渠道级并发 + 额度池
# ==============================================================================


def test_models_yaml_channel_limits_and_quota_pool(tmp_path: Path) -> None:
    root = _fake_root(
        tmp_path,
        """
models:
  plain:
    vendor: "vendor-a"
    base_url: "http://127.0.0.1:9/v1"
    model: "plain-model"
  routed:
    vendor: "vendor-b"
    base_url: "http://127.0.0.1:9/v1"
    model: "default-model"
    quota_pool: "shared-minimax"
    channels:
      legacy: "legacy-model"
      fast:
        model: "fast-model"
        max_connections: 3
        category_parallelism: 2
        quota_pool: "fast-pool"
  pinned:
    vendor: "vendor-b"
    base_url: "http://127.0.0.1:9/v1"
    model: "ignored-model"
    channel: "fast"
    channels:
      fast:
        model: "fast-model"
        max_connections: 3
        category_parallelism: 2
        quota_pool: "fast-pool"
judge:
  vendor: "judge"
  base_url: "http://127.0.0.1:9/v1"
  model: "judge-model"
""",
    )
    models, _judge = load_models_config(root)
    plain, routed = models["plain"], models["routed"]

    # 默认保守：1 连接、1 类并行；没标池时按厂家+地址归组
    assert plain.max_connections is None
    assert scheduler.category_parallelism(plain) == 1
    assert scheduler.channel_connections(plain) == 1
    assert scheduler.quota_pool_key(plain) == "vendor-a::http://127.0.0.1:9/v1"

    assert routed.channels["legacy"] == "legacy-model"
    assert scheduler.quota_pool_key(routed) == "shared-minimax"
    fast = routed.on_channel("fast")
    assert fast.model == "fast-model"
    assert fast.max_connections == 3
    assert scheduler.category_parallelism(fast) == 2
    assert scheduler.quota_pool_key(fast) == "fast-pool"
    assert scheduler.per_category_connections(fast, 2) == 1
    # 顶层 channel: fast 时，加载配置就应用该渠道设置（compare 不走 on_channel）
    pinned = models["pinned"]
    assert pinned.max_connections == 3
    assert scheduler.category_parallelism(pinned) == 2
    assert scheduler.quota_pool_key(pinned) == "fast-pool"
    # 旧写法仍然只是换模型 id，不被新字段影响
    assert routed.on_channel("legacy").model == "legacy-model"


# ==============================================================================
# 额度池/渠道闸门
# ==============================================================================


def test_quota_pool_serializes_same_pool_but_not_different_pools() -> None:
    gate = scheduler.QuotaPoolGate()
    started: list[str] = []
    released = threading.Event()

    def run(pool: str, tag: str, ready: threading.Event) -> None:
        with gate.hold(pool):
            started.append(tag)
            ready.set()
            assert released.wait(3)

    same_ready_a, same_ready_b = threading.Event(), threading.Event()
    a = threading.Thread(target=run, args=("p", "a", same_ready_a))
    b = threading.Thread(target=run, args=("p", "b", same_ready_b))
    a.start()
    assert same_ready_a.wait(2)
    b.start()
    time.sleep(0.1)
    assert started == ["a"], "同池必须排队"
    released.set()
    a.join(2)
    b.join(2)
    assert started == ["a", "b"]

    # 不同池可以同时进入
    released.clear()
    started.clear()
    r1, r2 = threading.Event(), threading.Event()
    c = threading.Thread(target=run, args=("p1", "c", r1))
    d = threading.Thread(target=run, args=("p2", "d", r2))
    c.start()
    d.start()
    assert r1.wait(2) and r2.wait(2)
    assert sorted(started) == ["c", "d"]
    released.set()
    c.join(2)
    d.join(2)


def test_channel_gate_caps_connections() -> None:
    gate = scheduler.ChannelGate()
    active = 0
    peak = 0
    lock = threading.Lock()
    ready = [threading.Event(), threading.Event()]
    release = threading.Event()

    def run(idx: int) -> None:
        nonlocal active, peak
        with gate.hold(("vendor", "channel"), 1):
            with lock:
                active += 1
                peak = max(peak, active)
            ready[idx].set()
            assert release.wait(3)
            with lock:
                active -= 1

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    assert ready[0].wait(2)
    time.sleep(0.1)
    assert not ready[1].is_set(), "渠道连接数上限必须挡住第二个任务"
    assert peak == 1
    release.set()
    for thread in threads:
        thread.join(2)


# ==============================================================================
# 限流退避：等待、重跑、记录，但不改分数
# ==============================================================================


def test_rate_limit_backoff_waits_and_records_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(scheduler.time, "sleep", sleeps.append)
    cfg = _model(
        rate_limit_backoff={"initial_sec": 1.0, "multiplier": 2.0, "max_sec": 10.0, "attempts": 3}
    )
    answers = [_limited_result("gpqa_diamond"), _limited_result("gpqa_diamond"), _scored_result("gpqa_diamond", 0.75)]

    def call() -> dict[str, Any]:
        return answers.pop(0)

    result = scheduler.execute_with_backoff(call, cfg, category="gpqa_diamond")
    assert sleeps == [1.0, 2.0]
    assert result["score"] == 0.75
    assert result["score_measured"] is True
    assert result["rate_limit_wait_sec"] == pytest.approx(3.0)
    assert result["rate_limit_attempts"] == 3
    assert "等待 3.0 秒" in result["rate_limit_wait_detail"]


def test_rate_limit_backoff_does_not_rerun_partially_scored_category(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(scheduler.time, "sleep", sleeps.append)
    partial = _scored_result("gpqa_diamond", 0.25)
    partial["env_errors"] = 1
    partial["env_error_counts"] = {RATE_LIMIT: 1}
    calls = 0

    def call() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return partial

    result = scheduler.execute_with_backoff(call, _model(), category="gpqa_diamond")
    assert calls == 1 and sleeps == []
    assert result["score"] == 0.25


# ==============================================================================
# run_model_plan：同一模型多类目并行
# ==============================================================================


def test_run_model_plan_executes_categories_in_parallel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    names = ["gpqa_diamond", "ifeval", "ifbench"]
    plan = TestPlan(tier="default", categories=[_category(name) for name in names])
    barrier = threading.Barrier(len(names), timeout=3)
    seen: list[str] = []
    lock = threading.Lock()

    def fake_execute(model_cfg: ModelConfig, cat: CategoryPlan, **kwargs: Any) -> dict[str, Any]:
        barrier.wait()  # 只有真的并行才都能到齐
        with lock:
            seen.append(cat.category)
            assert model_cfg.max_connections == 2  # 6 条连接 / 3 类并行，均摊后每类 2
        return _scored_result(cat.category)

    monkeypatch.setattr(compare_runner, "execute_category", fake_execute)
    cfg = _model(category_parallelism=3, max_connections=6)
    run = compare_runner.run_model_plan(cfg, plan, root=tmp_path, bench_cfg={})
    assert set(seen) == set(names)
    assert [c["category"] for c in run.run_data["categories"]] == names
    assert run.run_data["overall_score"] == pytest.approx(0.5)


# ==============================================================================
# compare：不同额度池并行、同池排队
# ==============================================================================


def test_cli_compare_parallelizes_different_pools_and_queues_same_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    models_yaml = """
models:
  a:
    vendor: "v"
    base_url: "http://127.0.0.1:9/v1"
    model: "a"
    quota_pool: "pool-a"
  b:
    vendor: "v"
    base_url: "http://127.0.0.1:9/v1"
    model: "b"
    quota_pool: "pool-b"
  c:
    vendor: "v"
    base_url: "http://127.0.0.1:9/v1"
    model: "c"
    quota_pool: "pool-b"
judge:
  vendor: "judge"
  base_url: "http://127.0.0.1:9/v1"
  model: "judge"
"""
    root = _fake_root(tmp_path, models_yaml)
    active = 0
    peak = 0
    lock = threading.Lock()

    def fake_run(model_cfg: ModelConfig, plan: Any, **kwargs: Any) -> Any:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.15)
        with lock:
            active -= 1
        return compare_runner.ModelRun(
            alias=model_cfg.alias,
            run_data={
                "model_alias": model_cfg.alias,
                "started_at": "2026-12-09T20:00:00",
                "finished_at": "2026-12-09T20:10:00",
                "total_elapsed_sec": 1.0,
                "overall_score": 0.5,
                "categories": [
                    {
                        "category": "gpqa_diamond",
                        "layer": "public",
                        "display_name": "GPQA",
                        "score": 0.5,
                        "score_measured": True,
                        "task_count": 2,
                        "graded_task_count": 2,
                        "repeats": 1,
                        "errors": 0,
                        "env_errors": 0,
                        "env_error_counts": {},
                        "env_error_records": [],
                    }
                ],
            },
        )

    monkeypatch.setattr(cli, "run_model_plan", fake_run)
    assert cli.main(["--root", str(root), "compare", "a", "b", "c", "-y", "--non-interactive"]) == 0
    # pool-a 的 a 和 pool-b 的 b/c 并行，但 b/c 同池不能重叠：峰值只能是 2
    assert peak == 2


# ==============================================================================
# launch：脱离会话 + EXIT 行
# ==============================================================================


def _wait_for_exit(log_path: Path, timeout: float = 6.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log_path.is_file():
            text = log_path.read_text(encoding="utf-8")
            if "EXIT=" in text:
                return text
        time.sleep(0.05)
    raise AssertionError(f"日志里没有 EXIT 行: {log_path}")


def test_launcher_writes_exit_code_elapsed_and_keeps_child_output(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "eval.log"
    code = "import time; print('working'); time.sleep(0.2); raise SystemExit(7)"
    pid = launch_detached([sys.executable, "-c", code], log_path, root=tmp_path)
    assert pid > 0
    text = _wait_for_exit(log_path)
    assert "working" in text
    last = [line for line in text.splitlines() if line.strip()][-1]
    assert last.startswith("EXIT=7 ")
    assert "ELAPSED_SEC=" in last and "FINISHED_AT=" in last
    elapsed = float(last.split("ELAPSED_SEC=")[1].split()[0])
    assert elapsed >= 0.15


def test_launcher_records_signal_exit(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "killed.log"
    pid = launch_detached(
        [sys.executable, "-c", "import time; print('started'); time.sleep(30)"],
        log_path,
        root=tmp_path,
    )
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not (
        log_path.is_file() and "started" in log_path.read_text(encoding="utf-8")
    ):
        time.sleep(0.05)
    assert log_path.is_file() and "started" in log_path.read_text(encoding="utf-8")
    os.kill(pid, signal.SIGTERM)
    text = _wait_for_exit(log_path)
    last = [line for line in text.splitlines() if line.strip()][-1]
    assert last.startswith("EXIT=143 ")


def test_cli_launch_command_builds_wrapped_benchmine_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def fake_launch(argv: list[str], log_path: Path, *, root: Path | None) -> int:
        captured["argv"] = argv
        captured["log"] = log_path
        captured["root"] = root
        return 4242

    monkeypatch.setattr(cli, "launch_detached", fake_launch)
    log = tmp_path / "custom.log"
    rc = cli.main(
        ["--root", str(tmp_path), "launch", "--log", str(log), "compare", "fake-a", "fake-b", "-y"]
    )
    assert rc == 0
    assert captured["log"] == log.resolve()
    assert captured["argv"][:4] == [sys.executable, "-m", "benchmine.cli", "--root"]
    assert captured["argv"][-4:] == ["compare", "fake-a", "fake-b", "-y"]
