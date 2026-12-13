"""配置加载模块：读取模型清单、测评参数与本机可选覆盖项（不写死任何私人路径或密钥）。"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

LIVECODEBENCH_DISABLED_REASON = "LiveCodeBench 已停用，等待代码执行隔离与安全题库格式"


# ==============================================================================
# 数据结构：用明确的对象承载配置，避免字典四处传参导致键名拼写错误
# ==============================================================================


@dataclass(frozen=True)
class ModelConfig:
    """单个被测模型或评委模型的接入描述。

    功能目的：统一封装 OpenAI 兼容接口地址、模型名、思考模式参数以及 pi 执行器参数。
    为什么这样设计：后续新增模型只需往 configs/models.yaml 追加一段，引擎代码零改动。
    """

    alias: str
    display_name: str
    vendor: str
    base_url: str
    model: str
    api_key_env: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)
    context_window: int = 128000
    max_tokens: int = 16384
    temperature: float | None = None
    # 连接与类目并发上限：默认保守（1），.channel 或 models.yaml 的渠道段可覆盖。
    max_connections: int | None = None
    category_parallelism: int = 1
    # 额度池：同池串行、不同池并行。留空时按厂家 + 地址归并，避免同套餐模型误并行。
    quota_pool: str = ""
    # 限流退避参数（秒）：撞 429 时按 initial * multiplier^n 等，直到 max。
    rate_limit_backoff: dict[str, Any] = field(default_factory=dict)
    pi_model: str = ""
    pi_reasoning: bool = False
    pi_thinking: str = ""
    # 渠道标签：同一个模型走 Magpie 不同渠道时分开记（设计稿第 3 节「分渠道测」）
    channel: str = ""
    # 同一个模型的不同渠道写法：{渠道名: 模型 id}，给 quick --channel 用
    channels: dict[str, str] = field(default_factory=dict)
    # 渠道段里除 model id 外的调度设置（max_connections / category_parallelism / quota_pool …）
    channel_limits: dict[str, dict[str, Any]] = field(default_factory=dict)

    def resolve_api_key(self) -> str:
        """按约定读取密钥；本地免鉴权端点（如 Ollama / LM Studio）返回占位字符串。"""
        if not self.api_key_env:
            return "local-dummy-key"
        value = os.environ.get(self.api_key_env, "").strip()
        if not value:
            raise ValueError(
                f"模型 {self.alias} 需要环境变量 {self.api_key_env}，"
                "请在终端 export 或写入未入库的 .env 文件"
            )
        return value

    def _with_channel_limits(self, label: str) -> dict[str, Any]:
        """把 models.yaml 里这个渠道段的调度设置摊到模型配置上。"""
        settings = dict(self.channel_limits.get(label) or {})
        updates: dict[str, Any] = {}
        if settings.get("max_connections") is not None:
            updates["max_connections"] = int(settings["max_connections"])
        if settings.get("category_parallelism") is not None:
            updates["category_parallelism"] = max(1, int(settings["category_parallelism"]))
        if settings.get("quota_pool") is not None:
            updates["quota_pool"] = str(settings["quota_pool"])
        if settings.get("rate_limit_backoff") is not None:
            updates["rate_limit_backoff"] = dict(settings["rate_limit_backoff"] or {})
        return updates

    def on_channel(self, channel: str) -> ModelConfig:
        """拿到同一个模型走指定渠道的版本（换模型 id，并带上该渠道的并发/额度池设置）。

        用于「同一个模型走 Magpie 不同渠道分开记」：渠道名要先在 models.yaml 的
        channels 里登记过；没登记就直接返回原模型（只换个标签）。
        """
        label = (channel or "").strip()
        if not label:
            return self
        if label == self.channel:
            updates = self._with_channel_limits(label)
            return replace(self, **updates) if updates else self
        model_id = self.channels.get(label)
        settings = self.channel_limits.get(label) or {}
        if not model_id:
            model_id = str(settings.get("model") or "")
        if not model_id:
            logger.warning(
                "模型 %s 没有登记渠道 %s（可用：%s），沿用原模型",
                self.alias,
                label,
                "、".join(sorted(self.channels)) or "无",
            )
            return replace(self, channel=label, **self._with_channel_limits(label))
        return replace(self, model=model_id, channel=label, **self._with_channel_limits(label))


# ==============================================================================
# 环境变量加载：先读仓库根目录 .env，再读 private/.env，不覆盖外部显式 export 的值
# ==============================================================================


def load_dotenv_files(project_root: Path) -> None:
    """加载本地 .env 文件到 os.environ，只补空缺项，不覆盖已有环境变量。

    功能目的：新手把 API Key 放进 .env 后无需每次手动 export。
    数据流向：.env / private/.env -> 解析 KEY=VALUE -> 写入 os.environ。
    """
    for candidate in (project_root / ".env", project_root / "private" / ".env"):
        if not candidate.is_file():
            continue
        try:
            lines = candidate.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            logger.warning("读取环境文件失败，已跳过 path=%s err=%s", candidate, exc)
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def _read_yaml(path: Path) -> dict[str, Any]:
    """安全读取 YAML 文件，外层 IO 失败时抛出带路径上下文的异常。"""
    try:
        content = path.read_text(encoding="utf-8")
        data = yaml.safe_load(content) or {}
    except (OSError, yaml.YAMLError) as exc:
        logger.error("读取 YAML 配置失败 path=%s err=%s", path, exc, exc_info=True)
        raise RuntimeError(f"无法解析配置文件 {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"配置文件 {path} 顶层必须是字典")
    return data


def _build_model_config(alias: str, raw: dict[str, Any]) -> ModelConfig:
    """把 YAML 里的单个模型段落转成强类型的 ModelConfig。

    channels 同时兼容两种写法：
      channels:
        magpie/auto: auto/Qwen4                  # 旧写法，只换模型 id
        magpie/omlx:                             # 新写法，带渠道级调度参数
          model: omlx/Qwen4
          max_connections: 2
          category_parallelism: 2
          quota_pool: magpie-omlx
    """
    channels: dict[str, str] = {}
    channel_limits: dict[str, dict[str, Any]] = {}
    for raw_label, value in dict(raw.get("channels") or {}).items():
        label = str(raw_label)
        if isinstance(value, dict):
            settings = {str(k): v for k, v in value.items()}
            channel_limits[label] = settings
            channels[label] = str(settings.get("model") or raw.get("model") or label)
        else:
            channels[label] = str(value)
    return ModelConfig(
        alias=alias,
        display_name=str(raw.get("display_name", alias)),
        vendor=str(raw.get("vendor", "unknown")),
        base_url=str(raw["base_url"]).rstrip("/"),
        model=str(raw["model"]),
        api_key_env=str(raw.get("api_key_env", "")),
        extra_body=dict(raw.get("extra_body") or {}),
        context_window=int(raw.get("context_window", 128000)),
        max_tokens=int(raw.get("max_tokens", 16384)),
        temperature=float(raw["temperature"]) if "temperature" in raw and raw["temperature"] is not None else None,
        max_connections=int(raw["max_connections"]) if raw.get("max_connections") is not None else None,
        category_parallelism=max(1, int(raw.get("category_parallelism", 1))),
        quota_pool=str(raw.get("quota_pool") or ""),
        rate_limit_backoff=dict(raw.get("rate_limit_backoff") or {}),
        pi_model=str(raw.get("pi_model") or raw["model"]),
        pi_reasoning=bool(raw.get("pi_reasoning", False)),
        pi_thinking=str(raw.get("pi_thinking") or ""),
        channel=str(raw.get("channel") or ""),
        channels=channels,
        channel_limits=channel_limits,
    )


def load_models_config(project_root: Path) -> tuple[dict[str, ModelConfig], ModelConfig]:
    """读取 configs/models.yaml，若存在 private/models.yaml 则加载私人/本机模型清单覆盖。

    功能目的：让开源仓库的 configs/models.yaml 只保留通用 OpenAI 兼容示例，
    本机具体模型与特定推理后端参数放在 gitignore 的 private/models.yaml 中管理。
    为什么校验厂家：主观测评要求评委必须与被测模型来自不同厂家，防止自评偏见。
    """
    load_dotenv_files(project_root)
    raw = _read_yaml(project_root / "configs" / "models.yaml")
    private_path = project_root / "private" / "models.yaml"
    if private_path.is_file():
        priv = _read_yaml(private_path)
        if priv.get("models"):
            raw["models"] = priv["models"]
        if priv.get("judge"):
            raw["judge"] = priv["judge"]

    models_raw = raw.get("models") or {}
    if not isinstance(models_raw, dict) or not models_raw:
        raise RuntimeError("configs/models.yaml 缺少 models 配置")
    models = {alias: _build_model_config(alias, cfg) for alias, cfg in models_raw.items()}
    # 顶层写了 channel: 时，把该渠道段的并发/额度池设置也摊上；compare 不会走 on_channel()。
    models = {
        alias: cfg.on_channel(cfg.channel) if cfg.channel in cfg.channel_limits else cfg
        for alias, cfg in models.items()
    }

    judge_raw = raw.get("judge")
    if not isinstance(judge_raw, dict):
        raise RuntimeError("configs/models.yaml 缺少 judge 评委配置")
    judge = _build_model_config("judge", judge_raw)
    if judge.channel in judge.channel_limits:
        judge = judge.on_channel(judge.channel)
    return models, judge


def load_benchmarks_config(project_root: Path) -> dict[str, Any]:
    """读取 configs/benchmarks.yaml 并合入可选的 private/local.yaml 本机路径覆盖。

    功能目的：开源仓库只保存相对路径与通用命令名，私人环境（如本地 vibeband 路径）
    放在 gitignore 的 private/local.yaml 里覆盖，做到引擎代码零硬编码路径。
    """
    cfg = _read_yaml(project_root / "configs" / "benchmarks.yaml")
    local_override = project_root / "private" / "local.yaml"
    if local_override.is_file():
        local_data = _read_yaml(local_override)
        for key, value in local_data.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key] = {**cfg[key], **value}
            else:
                cfg[key] = value
    return cfg
