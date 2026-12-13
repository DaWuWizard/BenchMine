"""Discovery, synthetic smoke test and compare target selection."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping

from benchmine.config import ModelConfig
from benchmine.harnesses import NAMES, SMOKE_ANSWER, SMOKE_PROMPT, Target, inspect_install, resolve_target
from benchmine.harnesses.process import HarnessError, ProcessScope


def _smoke(target: Target, timeout: float) -> int:
    result = target.adapter.complete(target.identity, SMOKE_PROMPT, "", timeout=timeout)
    passed = result.content == SMOKE_ANSWER
    print(f"{target.label} ({target.identity.harness_mode})  {'通过' if passed else '答案不匹配'}")
    if result.prompt_tokens or result.completion_tokens:
        print(f"Token 用量 {result.prompt_tokens} 输入 / {result.completion_tokens} 输出")
    return 0 if passed else 1


def run_command(args: argparse.Namespace, scopes: Mapping[str, ProcessScope]) -> int:
    if args.action == "list":
        for name in NAMES:
            install = inspect_install(name, scope=scopes[name])
            print(f"{name} {install.version or '-'}  {install.unavailable or '支持隔离文本模式'}")
        return 0
    scope = scopes[args.name]
    if args.action == "models":
        for model in inspect_install(args.name, scope=scope).adapter().models():
            print(model)
        return 0
    return _smoke(resolve_target(args.name, args.model, args.thinking, scope=scope), args.timeout)


def setup_smoke(args: argparse.Namespace, scopes: Mapping[str, ProcessScope]) -> int:
    if args.harness is None and not args.yes and sys.stdin.isatty():
        installs = [inspect_install(name, scope=scopes[name]) for name in NAMES]
        installed = [item for item in installs if item.executable]
        if not installed:
            return 0
        for item in installed:
            print(f"  {item.name} {item.version or '-'}  {item.unavailable or '支持隔离文本模式'}")
        args.harness = input("选一个 Harness 试答合成题（回车跳过） ").strip()
        if args.harness and not args.harness_model:
            args.harness_model = input("模型 ID（回车用 CLI 默认模型） ").strip()
    if not args.harness:
        return 0
    target = resolve_target(args.harness, args.harness_model, args.thinking, scope=scopes.get(args.harness))
    return _smoke(target, 60.0)


def compare_targets(
    entries: list[list[str]], scopes: Mapping[str, ProcessScope],
) -> tuple[dict[str, Target], list[ModelConfig]]:
    targets: dict[str, Target] = {}
    configs = []
    for entry in entries:
        if not 1 <= len(entry) <= 3:
            raise HarnessError("用法为 --harness CLI [模型 ID [思考档]]")
        target = resolve_target(*entry, scope=scopes.get(entry[0]))
        if target.alias in targets:
            raise HarnessError("harness-duplicate-target")
        targets[target.alias] = target
        configs.append(ModelConfig(alias=target.alias, display_name=target.label,
                                   model=target.identity.model_id, vendor=target.identity.harness, base_url=""))
    return targets, configs
