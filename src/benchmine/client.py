"""统一模型调用层：封装 OpenAI 兼容 API（含 extra_body 思考参数）与 pi 执行器配置。"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from benchmine.config import ModelConfig
from benchmine.net import ensure_local_bypass, is_local_url
from benchmine.scoring import classify_env_error

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class ModelCallError(RuntimeError):
    """模型调用最终失败时抛出的异常，带 env_error_kind 说明是不是环境问题。

    为什么需要它（给不懂代码的人看）：
    以前调用失败只抛一句文字，上层分不清「模型答错了」还是「网断了 / 被限流了」，
    于是把网络问题当成答错扣分。现在异常里直接带上环境错误类型
    （rate_limit / timeout / connection / server_error），上层据此把这次尝试作废、不记分。
    """

    def __init__(self, message: str, *, kind: str | None = None) -> None:
        super().__init__(message)
        self.env_error_kind = kind


# ==============================================================================
# 统一返回结构：把正文、思考过程、耗时与错误信息收拢到一起，方便成绩单统计
# ==============================================================================


@dataclass(frozen=True)
class CompletionResult:
    """单次文本生成调用的结果记录。"""

    content: str
    reasoning: str
    elapsed_sec: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


def strip_thinking_tags(text: str) -> tuple[str, str]:
    """剥离正文里可能混入的 <think>...</think> 标签，返回 (纯净正文, 思考片段)。

    功能目的：部分本地推理服务把思考过程放进 reasoning_content，另一些直接拼在 content 开头。
    如果不剥离，指令遵循题的字数/JSON 检查和评委打分都会被思考文本干扰。
    """
    matches = _THINK_BLOCK_RE.findall(text)
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    return cleaned, "\n".join(matches).strip()


def call_chat_completion(
    cfg: ModelConfig,
    messages: list[dict[str, str]],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    timeout_sec: int = 240,
    retries: int = 4,
) -> CompletionResult:
    """调用 OpenAI 兼容的 /chat/completions 接口并注入模型配置的 extra_body。

    功能目的：直接通过 HTTP POST 调用任意 OpenAI 兼容接口，避免 SDK 对可选 extra_body 字段做额外拦截。
    为什么这样设计：部分本地或云端模型需要通过 extra_body 透传思考模式等扩展字段，
    手写 requests 调用能原样透传字段，并在超时/瞬断时做有限次重试。
    数据流向：ModelConfig + messages -> POST /chat/completions -> 剥离思考标签 -> CompletionResult。
    """
    api_key = cfg.resolve_api_key()
    # 本机推理服务（Magpie / oMLX / Ollama）绝不能走 http_proxy，否则代理一卡整轮测评就挂住
    if is_local_url(cfg.base_url):
        ensure_local_bypass()
    url = f"{cfg.base_url}/chat/completions"
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": max_tokens if max_tokens is not None else cfg.max_tokens,
    }
    temp = temperature if temperature is not None else cfg.temperature
    if temp is not None:
        payload["temperature"] = temp
    if cfg.extra_body:
        payload.update(cfg.extra_body)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        started = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout_sec)
            resp.raise_for_status()
            body = resp.json()
            choice = body["choices"][0]["message"]
            raw_content = str(choice.get("content") or "")
            cleaned, inline_think = strip_thinking_tags(raw_content)
            reasoning = str(choice.get("reasoning_content") or inline_think or "")
            usage = body.get("usage") or {}
            return CompletionResult(
                content=cleaned,
                reasoning=reasoning,
                elapsed_sec=time.perf_counter() - started,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
            )
        except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
            last_err = exc
            logger.warning(
                "模型调用失败 model=%s attempt=%s/%s err=%s",
                cfg.alias,
                attempt + 1,
                retries + 1,
                exc,
            )
            if attempt < retries:
                # 遇到 429 限流时适当拉长退避时间，避免紧接着再次撞上限流
                is_rate_limit = isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 429
                delay = (4.0 * (2**attempt)) if is_rate_limit else (1.5 * (attempt + 1))
                time.sleep(delay)

    logger.error("模型调用重试耗尽 model=%s url=%s err=%s", cfg.alias, url, last_err, exc_info=True)
    # 给上层标好环境错误类型：限流 / 超时 / 连不上就作废这次尝试，不算模型答错
    raise ModelCallError(
        f"模型 {cfg.alias} 调用失败: {last_err}",
        kind=classify_env_error(last_err),
    ) from last_err


def write_isolated_pi_agent_dir(
    cfg: ModelConfig,
    agent_dir: Path,
    *,
    max_tokens: int | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str]:
    """在临时目录生成专属的 pi models.json，使 pi 完全脱离用户全局配置运行。

    功能目的：让改代码任务能在任何机器上按 configs/models.yaml 复现，不读取 ~/.pi 里的个人配置。
    为什么这样设计：如果依赖本机 ~/.pi/agent/models.json，别人开源拉取仓库后就会找不到 provider。

    base_url / api_key 可以覆盖：改代码题把这份文件写进沙盒，里面只放本地代理地址和一个
    占位密钥——真网关地址与真密钥永远不进沙盒（见 benchmine.model_proxy）。

    数据流向：ModelConfig -> 写入 agent_dir/models.json -> 返回 (provider_name, model_id) 给 pi CLI。
    """
    agent_dir.mkdir(parents=True, exist_ok=True)
    provider_name = "eval_provider"
    model_entry: dict[str, Any] = {
        "id": cfg.pi_model,
        "name": cfg.display_name,
        "reasoning": cfg.pi_reasoning,
        "input": ["text"],
        "contextWindow": cfg.context_window,
        # 个人层（改代码）可以用更宽的输出额度：思考加改动说明很容易吃满默认额度
        "maxTokens": int(max_tokens) if max_tokens else cfg.max_tokens,
    }
    if cfg.pi_thinking:
        model_entry["thinkingLevelMap"] = {cfg.pi_thinking: cfg.pi_thinking}

    models_payload = {
        "providers": {
            provider_name: {
                "api": "openai-completions",
                "apiKey": api_key if api_key is not None else cfg.resolve_api_key(),
                "baseUrl": base_url if base_url is not None else cfg.base_url,
                "models": [model_entry],
            }
        }
    }
    try:
        (agent_dir / "models.json").write_text(
            json.dumps(models_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.error("写入临时 pi models.json 失败 path=%s err=%s", agent_dir, exc, exc_info=True)
        raise RuntimeError(f"无法写入 pi 临时配置: {exc}") from exc
    return provider_name, cfg.pi_model
