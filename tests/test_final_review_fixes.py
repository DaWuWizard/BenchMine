"""PR #3 合并前终审的 6 条必须改。

做法：本机起一个假的模型服务（OpenAI 接口），让真实的 run_public_suite / execute_category /
inspect-ai 整条链路去调它；时限按秒缩小。只有「出哪几道题」是换掉的（避免下载公开题库）。
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inspect_ai import Task  # noqa: E402
from inspect_ai.dataset import MemoryDataset, Sample  # noqa: E402
from inspect_ai.model import GenerateConfig  # noqa: E402
from inspect_ai.scorer import match  # noqa: E402
from inspect_ai.solver import generate  # noqa: E402

from benchmine import compare_runner as cr  # noqa: E402
from benchmine import public_runner as pr  # noqa: E402
from benchmine.config import ModelConfig, load_benchmarks_config  # noqa: E402
from benchmine.plan import CategoryPlan  # noqa: E402
from benchmine.report import render_markdown_report  # noqa: E402

# 假服务的回答规则：收到请求体 -> (状态码, 回答正文, finish_reason, 先等几秒)
Reply = Callable[[dict[str, Any]], tuple[int, str, str, float]]


def _ok(_body: dict[str, Any]) -> tuple[int, str, str, float]:
    return 200, "ok", "stop", 0.0


def _slow(seconds: float) -> Reply:
    return lambda _body: (200, "ok", "stop", seconds)


@pytest.fixture
def serve():
    """起假模型服务，返回 (模型配置, 收到过的请求体列表)。"""
    servers: list[ThreadingHTTPServer] = []

    def _start(reply: Reply = _ok, *, alias: str = "fake", max_tokens: int = 32768):
        seen: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                seen.append(body)
                status, content, finish, delay = reply(body)
                time.sleep(delay)
                payload = {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [
                        {"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}
                    ],
                }
                raw = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(raw)))
                    self.send_header("x-should-retry", "false")
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass  # 客户端超时先走了，属于预期

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        server.block_on_close = False
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        cfg = ModelConfig(
            alias=alias,
            display_name=alias,
            vendor="local",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="m",
            max_tokens=max_tokens,
        )
        return cfg, seen

    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()


def _use_questions(monkeypatch, *, scorer: Any = None, target: Any = "ok", count: int = 3) -> None:
    """把公开题库换成几道小题；config 里的 16384 模拟真实题库构造器自带的额度。"""

    def _build(*_args: Any, **_kwargs: Any):
        task = Task(
            dataset=MemoryDataset([Sample(id=f"q{i}", input=f"题q{i}", target=target) for i in range(count)]),
            solver=generate(),
            scorer=scorer or match(),
            config=GenerateConfig(max_tokens=16384),
        )
        return task, count

    monkeypatch.setattr(pr, "_build_public_task", _build)


def _run_suite(cfg: ModelConfig, tmp_path: Path, *, limit: int, retry: int, request: int) -> dict[str, Any]:
    return pr.run_public_suite(
        cfg,
        "ceval",
        {"sample_time_limit_sec": limit, "timeout_retry_sec": retry},
        request_timeout_sec=request,
        max_connections=3,
        log_dir=tmp_path,
    )


def _run_category(cfg: ModelConfig, tmp_path: Path, *, public: dict[str, Any], timeout_sec: float | None = None):
    cat = CategoryPlan(
        category="ceval", display_name="C-Eval", layer="public", limit=3, repeats=1, required=True, est_sec=1.0
    )
    return cr.execute_category(
        cfg,
        cat,
        root=tmp_path,
        bench_cfg={"public": {"max_connections": 3, **public}},
        overrides={},
        timeout_sec=timeout_sec,
    )


# 1. 补跑要连单次请求超时一起放宽
def test_retry_also_relaxes_the_request_timeout(serve, monkeypatch, tmp_path):
    _use_questions(monkeypatch)
    cfg, _ = serve(_slow(7))

    result = _run_suite(cfg, tmp_path, limit=4, retry=12, request=4)

    assert [r["outcome"] for r in result["timeout_retries"]] == ["recovered"] * 3
    assert result["score"] == 1.0


# 2. 补跑时间不能把整类顶过类目时限
def test_retry_time_does_not_void_the_category(serve, monkeypatch, tmp_path):
    _use_questions(monkeypatch)
    cfg, _ = serve(_slow(9))
    public = {"sample_time_limit_sec": 6, "request_timeout_sec": 6, "ceval": {"timeout_retry_sec": 14}}

    result = _run_category(cfg, tmp_path, public=public, timeout_sec=14)

    assert result["score_measured"] is True, result.get("error")
    assert result["graded_task_count"] == 3


# 3. 一个模型整轮没测到，不能让所有人的总分消失
def test_a_fully_unmeasured_model_does_not_erase_totals(serve, monkeypatch, tmp_path):
    _use_questions(monkeypatch)
    good, _ = serve(_ok, alias="good")
    limited, _ = serve(lambda _b: (429, "", "stop", 0.0), alias="limited")
    runs = [
        cr.ModelRun(
            alias=cfg.alias,
            run_data={"categories": [_run_category(cfg, tmp_path, public={})], "total_elapsed_sec": 1.0},
        )
        for cfg in (good, limited)
    ]

    assert runs[1].run_data["categories"][0]["score_measured"] is False
    assert cr.common_category_scores(runs) == {"good": 1.0}
    assert "limited 本轮一类都没测到，不参与总分排名" in cr.render_comparison_table(runs)


# 4. 补跑仍超时一律记 0，即使判分器会给空回答满分
def test_still_timeout_is_zero_even_if_scorer_rewards_an_empty_answer(serve, monkeypatch, tmp_path):
    from openbench.scorers.graphwalks import graphwalks_scorer

    _use_questions(monkeypatch, scorer=graphwalks_scorer(), target=[])
    cfg, _ = serve(_slow(30))

    result = _run_suite(cfg, tmp_path, limit=3, retry=6, request=3)

    assert [r["outcome"] for r in result["timeout_retries"]] == ["still_timeout"] * 3
    assert result["question_scores"] == {"q0": 0.0, "q1": 0.0, "q2": 0.0}
    assert result["score"] == 0.0
    assert result["metrics"]["f1"] == 0.0


# 5. 被输出上限截断的回答：不记答错、不进分母、单列写明
def test_truncated_answers_are_listed_apart(serve, monkeypatch, tmp_path):
    _use_questions(monkeypatch, count=5)

    def _reply(body: dict[str, Any]) -> tuple[int, str, str, float]:
        question = json.dumps(body["messages"], ensure_ascii=False)
        if "题q0" in question:
            return 200, "写到一半", "length", 0.0
        if "题q1" in question:
            return 200, "", "model_length", 0.0
        return 200, "ok", "stop", 0.0

    cfg, _ = serve(_reply)

    result = _run_suite(cfg, tmp_path, limit=60, retry=120, request=60)

    assert result["score"] == 1.0
    assert result["graded_task_count"] == 3
    assert result["errors"] == 0 and result["env_errors"] == 0
    assert sorted(r["task_id"] for r in result["truncated_records"]) == ["q0", "q1"]
    run_data = {"model_alias": "fake", "categories": [result], "total_elapsed_sec": 1.0}
    text = cr.summarize([cr.ModelRun(alias="fake", run_data=run_data)])
    assert "回答被输出上限截断（不记答错、不进分母）" in text
    assert "另 2 题回答被截断（不计分）" in text
    assert "回答被截断（不记答错、不进分母）" in render_markdown_report(run_data, {})


# 6. 公开题用模型配置的 max_tokens，套件显式设置时除外
@pytest.mark.parametrize(
    ("model_budget", "suite", "expected"),
    [(32768, {}, 32768), (8192, {}, 8192), (32768, {"max_tokens": 20000}, 20000)],
)
def test_public_questions_use_the_model_max_tokens(serve, monkeypatch, tmp_path, model_budget, suite, expected):
    _use_questions(monkeypatch)
    cfg, seen = serve(max_tokens=model_budget)
    public = dict(load_benchmarks_config(ROOT)["public"])
    public["ceval"] = suite

    _run_category(cfg, tmp_path, public=public)

    assert {body.get("max_tokens", body.get("max_completion_tokens")) for body in seen} == {expected}
