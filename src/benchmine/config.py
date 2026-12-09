"""配置加载模块：读取模型清单、测评参数与本机可选覆盖项（不写死任何私人路径或密钥）。"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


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
    max_connections: int | None = None
    pi_model: str = ""
    pi_reasoning: bool = False
    pi_thinking: str = ""
    # 渠道标签：同一个模型走 Magpie 不同渠道时分开记（设计稿第 3 节「分渠道测」）
    channel: str = ""
    # 同一个模型的不同渠道写法：{渠道名: 模型 id}，给 quick --channel 用
    channels: dict[str, str] = field(default_factory=dict)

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

    def on_channel(self, channel: str) -> ModelConfig:
        """拿到同一个模型走指定渠道的版本（只换模型 id，其余配置不变）。

        用于「同一个模型走 Magpie 不同渠道分开记」：渠道名要先在 models.yaml 的
        channels 里登记过；没登记就直接返回原模型（只换个标签）。
        """
        label = (channel or "").strip()
        if not label:
            return self
        if label == self.channel:
            return self
        model_id = self.channels.get(label)
        if not model_id:
            logger.warning(
                "模型 %s 没有登记渠道 %s（可用：%s），沿用原模型",
                self.alias,
                label,
                "、".join(sorted(self.channels)) or "无",
            )
            return replace(self, channel=label)
        return replace(self, model=model_id, channel=label)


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
    """把 YAML 里的单个模型段落转成强类型的 ModelConfig。"""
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
        pi_model=str(raw.get("pi_model") or raw["model"]),
        pi_reasoning=bool(raw.get("pi_reasoning", False)),
        pi_thinking=str(raw.get("pi_thinking") or ""),
        channel=str(raw.get("channel") or ""),
        channels={str(k): str(v) for k, v in dict(raw.get("channels") or {}).items()},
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

    judge_raw = raw.get("judge")
    if not isinstance(judge_raw, dict):
        raise RuntimeError("configs/models.yaml 缺少 judge 评委配置")
    judge = _build_model_config("judge", judge_raw)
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
