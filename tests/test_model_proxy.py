"""本地模型代理的单元测试：只放行「本题所测模型」的对话请求。

为什么要单独测：沙盒里唯一放通的网络出口就是这个代理，它放行多了等于白关。
这里用一个假网关记录「谁请求了什么」，验证：
  1. 本题模型的对话请求能转发到真网关；
  2. 换个模型 → 403 且不转发（不能请更强的模型代做）；
  3. 别的路径（`/v1/magpie/accounts` 之类）→ 403 且不转发；
  4. `/v1/models` 只列本题这一个模型，不暴露网关上的其它模型；
  5. 真密钥只在代理这一侧，笼子里拿到的是占位密钥。
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine.model_proxy import DUMMY_API_KEY, ModelProxy  # noqa: E402


@pytest.fixture
def upstream():
    """假网关：记录 (路径, 请求体里的模型名, Authorization 头)。"""
    seen: list[tuple[str, str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                model = str(json.loads(body or b"{}").get("model", ""))
            except ValueError:
                model = ""
            seen.append((self.path, model, str(self.headers.get("Authorization") or "")))
            payload = b'{"choices":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args) -> None:  # noqa: D102 - 不需要访问日志
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    finally:
        server.shutdown()


@pytest.fixture
def proxy(upstream):
    base_url, _seen = upstream
    with ModelProxy(upstream_base_url=base_url, api_key="sk-real-gateway-key", model="under-test") as running:
        yield running


def _post(url: str, payload: dict) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {DUMMY_API_KEY}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_the_task_model_is_forwarded(proxy, upstream):
    """本题模型的对话请求要能转发到真网关，并且带上真密钥。"""
    _base, seen = upstream
    status, _body = _post(f"{proxy.base_url}/chat/completions", {"model": "under-test", "messages": []})
    assert status == 200
    assert seen == [("/v1/chat/completions", "under-test", "Bearer sk-real-gateway-key")]


def test_another_model_is_rejected_and_not_forwarded(proxy, upstream):
    """换模型（请更强的模型代做）必须 403，而且请求根本不到网关。"""
    _base, seen = upstream
    status, _body = _post(f"{proxy.base_url}/chat/completions", {"model": "other/stronger", "messages": []})
    assert status == 403
    assert seen == []


def test_other_paths_are_rejected_and_not_forwarded(proxy, upstream):
    """网关上的别的接口（账号、用量…）一律 403，不转发。"""
    _base, seen = upstream
    for path in ("/magpie/accounts", "/chat/completions/extra", "/v1/embeddings"):
        status, _body = _post(f"{proxy.base_url}{path}", {"model": "under-test"})
        assert status == 403, path
    assert seen == []


def test_models_endpoint_only_lists_the_task_model(proxy, upstream):
    """`/v1/models` 由代理自己回，只列本题这一个模型。"""
    _base, seen = upstream
    with urllib.request.urlopen(f"{proxy.base_url}/models", timeout=10) as resp:
        body = json.loads(resp.read())
    assert [item["id"] for item in body["data"]] == ["under-test"]
    assert seen == []


def test_audit_summary_counts_denials(proxy):
    """成绩单里留一份审计摘要：放行几次、拒了几次、拒的是谁。"""
    _post(f"{proxy.base_url}/chat/completions", {"model": "under-test"})
    _post(f"{proxy.base_url}/chat/completions", {"model": "other/stronger"})
    summary = proxy.summary()
    assert summary["total"] == 2
    assert summary["allowed"] == 1
    assert summary["denied_count"] == 1
    assert summary["denied"][0]["model"] == "other/stronger"
    assert summary["endpoint"].startswith("127.0.0.1:")
