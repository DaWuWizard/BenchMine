"""网络访问约定：本机推理服务绝不走代理，云端服务照旧走环境里的代理。

为什么要这个模块（给不懂代码的人看）：
这台机器上设了 http_proxy / https_proxy 指向 Clash（127.0.0.1:7897）。
requests 和 httpx 都会照办，于是「连本机 Magpie（127.0.0.1:3425）」这种明明不需要
出网的请求也被塞进代理绕一圈。代理一慢或不转发本地地址，测评就会卡住不动
（表现：进程 0% CPU、挂着几条到 7897 的连接、成绩单半天不出来）。

所以这里做一件事：把本机地址追加进 no_proxy / NO_PROXY，让本地请求直连；
云端模型（api.deepseek.com 之类）不受影响，仍然按环境里的代理走。

数据流向：
  进程启动 -> ensure_local_bypass() 补 no_proxy -> requests / httpx 自动直连本机
"""

from __future__ import annotations

import logging
import os
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# 本机地址清单：Magpie、oMLX、Ollama、LM Studio、vLLM 默认都在这些地址上
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "0.0.0.0", "*.local")

_NO_PROXY_KEYS = ("no_proxy", "NO_PROXY")


def _current_no_proxy() -> str:
    """读现有 no_proxy（大小写两种都看），拿到第一个非空值。"""
    for key in _NO_PROXY_KEYS:
        value = os.environ.get(key, "").strip()
        if value:
            return value
    return ""


def is_local_url(base_url: str) -> bool:
    """判断一个接口地址是不是指向本机（决定要不要绕过代理）。"""
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"} or host.endswith(".local")


def ensure_local_bypass(extra_hosts: tuple[str, ...] = LOCAL_HOSTS) -> str | None:
    """把本机地址加进 no_proxy，让本地模型请求直连、不绕代理；返回改动后的值。

    只往已有值后面追加，不覆盖用户自己设的 no_proxy；已经是本机地址就不动。
    幂等：重复调用不会把 no_proxy 越拼越长。
    """
    current = _current_no_proxy()
    existing = {item.strip().lower() for item in current.split(",") if item.strip()}
    missing = [host for host in extra_hosts if host.lower() not in existing]
    if not missing:
        return current or None

    merged = ",".join([current] + missing) if current else ",".join(missing)
    # 两个大小写写法都设上：requests / httpx / urllib 读的名字不完全一样
    for key in _NO_PROXY_KEYS:
        os.environ[key] = merged
    logger.debug("已把本机地址加入 no_proxy（本地模型请求不走代理）: %s", merged)
    return merged