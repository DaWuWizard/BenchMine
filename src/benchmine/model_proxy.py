"""本地模型代理：只放行「本题所测模型」的对话请求，沙盒里拿不到网关密钥。

为什么要这个模块（给不懂代码的人看）：
改代码题要真的调用云端模型，于是笼子里必须能连到某个接口。直接放通本机 Magpie
（127.0.0.1:3425）有两个毛病：
  1. 密钥得写进笼子里的 `models.json`，模型自己就能打开看；
  2. 放通一个端口 = 放通这个端口上的所有接口（账号、用量、资料库…），
     而且模型还能拿它去请一个更强的模型替自己答题。
所以中间加一层只做一件事的小代理：

  笼子 ──(只放通本代理端口)──▶ 本代理 ──(带真密钥)──▶ 真正的网关

代理只放行三件事，其余一律 403 且不转发：
  - `POST /v1/chat/completions`，且请求体里的 `model` 必须就是本题所测的那个模型；
  - `GET /v1/models`（pi 会查一次可用性），返回的清单里只有这一个模型；
  - 别的路径（`/v1/magpie/accounts` 之类）全部拒。
笼子里的 `models.json` 里只有一个占位密钥，真密钥从头到尾没进过沙盒。

转发时**不转发原始请求体**，而是按白名单逐层重新拼一个（见 `benchmine.chat_request`）。
上游是 https 时走 TLS（真密钥不能明文发出去）；云端地址照旧走环境里的 HTTPS 代理。

数据流向：pi（笼子里）-> 本代理 -> 真网关 -> 本代理 -> pi（流式原样转发）。
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from benchmine.chat_request import RejectedRequest, parse_chat_request, rebuild_chat_request
from benchmine.net import is_local_url

logger = logging.getLogger(__name__)

# 写进沙盒 models.json 的占位密钥：真密钥只留在代理进程里
DUMMY_API_KEY = "benchmine-sandbox-placeholder-key"

# 允许转发的对话接口路径（带不带 /v1 都认）
_CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")
_MODELS_PATHS = ("/v1/models", "/models")

class ModelProxy:
    """一个只服务本题模型的本地 HTTP 代理。

    用法：
        with ModelProxy(upstream_base_url=cfg.base_url, api_key=key, model=cfg.pi_model) as proxy:
            ...  # proxy.base_url 给沙盒里的 pi 用
    """

    host = "127.0.0.1"

    def __init__(
        self,
        *,
        upstream_base_url: str,
        api_key: str,
        model: str,
        timeout_sec: int = 900,
    ) -> None:
        self.upstream_base_url = str(upstream_base_url).rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_sec = int(timeout_sec)
        self.requests: list[dict[str, object]] = []  # 审计用：(路径, 模型名, 是否放行)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

        parsed = urlparse(self.upstream_base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"模型接口地址不合法: {upstream_base_url}")
        self._upstream_scheme = parsed.scheme
        self._upstream_host = parsed.hostname
        self._upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._upstream_prefix = parsed.path.rstrip("/")

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self) -> "ModelProxy":
        """在 127.0.0.1 的随机空闲端口上起代理（后台线程）。"""
        handler = _make_handler(self)
        server = ThreadingHTTPServer((self.host, 0), handler)
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        logger.debug("模型代理已启动 %s -> %s", self.base_url, self.upstream_base_url)
        return self

    def stop(self) -> None:
        """停掉代理（幂等）。"""
        server, self._server = self._server, None
        if server is None:
            return
        server.shutdown()
        server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "ModelProxy":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # 对外地址
    # ------------------------------------------------------------------

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("模型代理还没启动")
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        """给沙盒里的 pi 用的接口地址（含 /v1）。"""
        return f"http://{self.host}:{self.port}/v1"

    def endpoint(self) -> tuple[str, int]:
        """沙盒要放通的那一个本机端口。"""
        return (self.host, self.port)

    # ------------------------------------------------------------------
    # 转发
    # ------------------------------------------------------------------

    def _connect_upstream(self) -> http.client.HTTPConnection:
        """建一条到真网关的连接。

        https 上游用 TLS；本机地址直连，云端地址按环境里的 HTTPS 代理打隧道
        （和 benchmine.net 的约定一致。隧道里仍是端到端 TLS，代理看不到密钥）。
        """
        host, port, timeout = self._upstream_host, self._upstream_port, self.timeout_sec
        if self._upstream_scheme == "http":
            return http.client.HTTPConnection(host, port, timeout=timeout)

        env_proxy = urlparse(urllib.request.getproxies().get("https", ""))
        if not env_proxy.hostname or is_local_url(self.upstream_base_url) or urllib.request.proxy_bypass(host):
            return http.client.HTTPSConnection(host, port, timeout=timeout)
        conn = http.client.HTTPSConnection(env_proxy.hostname, env_proxy.port or 80, timeout=timeout)
        conn.set_tunnel(host, port)
        return conn

    def forward_chat(self, body: bytes) -> tuple[int, str, bytes | None, http.client.HTTPResponse | None]:
        """把一次（已重组的）对话请求转给真网关；返回 (状态码, 内容类型, 直接回给调用方的正文, 流式响应)。

        正文非 None 表示代理自己回（拒绝 / 报错）；流式响应非 None 表示要把上游内容原样转发。
        """
        conn = self._connect_upstream()
        path = f"{self._upstream_prefix}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "*/*",
        }
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            logger.warning("模型代理转发失败: %s", exc)
            return 502, "application/json", json.dumps({"error": {"message": f"upstream unreachable: {exc}"}}).encode(), None
        # 把连接和响应一起交出去，由调用方读完再关
        resp._benchmine_conn = conn  # type: ignore[attr-defined]
        return resp.status, resp.getheader("Content-Type") or "application/json", None, resp

    def summary(self) -> dict[str, object]:
        """审计摘要（写进成绩单）：放行几次、拒了几次、被拒的路径与模型是什么。

        只留摘要不留全量：整轮跑下来会有几百条请求，全塞进成绩单没意义。
        """
        denied = [r for r in self.requests if not r.get("allowed")]
        return {
            "total": len(self.requests),
            "allowed": len(self.requests) - len(denied),
            "denied": denied[:5],
            "denied_count": len(denied),
            "endpoint": f"{self.host}:{self.port}" if self._server is not None else "",
            "model": self.model,
        }

    def models_payload(self) -> bytes:
        """`GET /v1/models` 的回复：只列本题这一个模型，不暴露网关上的其它模型。"""
        return json.dumps(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.model,
                        "object": "model",
                        "owned_by": "benchmine-sandbox-proxy",
                    }
                ],
            }
        ).encode()


def _make_handler(proxy: ModelProxy) -> type[BaseHTTPRequestHandler]:
    """生成绑定到某个代理实例的请求处理类（每个代理一份，互不串味）。"""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "BenchMineModelProxy"
        sys_version = ""

        # ---- 工具方法 ----------------------------------------------------

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _record(self, path: str, model: str, allowed: bool) -> None:
            proxy.requests.append({"path": path, "model": model, "allowed": allowed})
            if not allowed:
                logger.warning("模型代理拒绝了一次越界请求 path=%s model=%s", path, model)

        def _path(self) -> str:
            return urlparse(self.path).path.rstrip("/") or "/"

        # ---- 路由 --------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 的命名约定
            path = self._path()
            if path in _MODELS_PATHS:
                self._record(path, "", True)
                body = proxy.models_payload()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._record(path, "", False)
            self._json(403, {"error": {"message": "path not allowed by sandbox proxy"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self._path()
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""

            if path not in _CHAT_PATHS:
                self._record(path, "", False)
                self._json(403, {"error": {"message": "path not allowed by sandbox proxy"}})
                return

            model = ""
            try:
                payload = parse_chat_request(body)
                model = str(payload.get("model") or "")
                clean = rebuild_chat_request(payload, proxy.model)
            except RejectedRequest as exc:
                # 换模型、服务端工具、远程链接、同一字段写两遍……一律拒，且不转发
                self._record(path, model, False)
                self._json(exc.status, {"error": {"message": str(exc)}})
                return

            self._record(path, model, True)
            status, content_type, direct, stream = proxy.forward_chat(clean)
            if direct is not None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(direct)))
                self.end_headers()
                self.wfile.write(direct)
                return

            assert stream is not None
            conn = getattr(stream, "_benchmine_conn", None)
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                # 流式原样转发（SSE 边到边发，不能攒完再发，否则 pi 会以为卡死）
                while True:
                    chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                try:
                    stream.close()
                finally:
                    if conn is not None:
                        conn.close()
            self.close_connection = True

        def log_message(self, *args) -> None:  # noqa: D102 - 访问日志不需要
            return

    return Handler
