"""指令遵循测评模块：用纯程序规则检验 JSON 结构、句数、字数、禁用词与表格格式。"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import yaml

from benchmine.client import call_chat_completion
from benchmine.config import ModelConfig
from benchmine.scoring import build_category_result, classify_env_error

logger = logging.getLogger(__name__)

_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "int": int,
    "float": (int, float),
    "bool": bool,
    "list": list,
    "dict": dict,
}


# ==============================================================================
# 规则检查器：每条规则返回 (是否通过, 失败原因列表)，方便定位模型具体违反了哪一条
# ==============================================================================


def _strip_code_fence(text: str) -> str:
    """剥离可选的 ```lang ... ``` 代码块外壳，仅供允许代码块包裹的题目使用。"""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return stripped


def _check_json_rule(text: str, rule: dict[str, Any]) -> list[str]:
    """校验输出是否为合法 JSON 对象，并检查字段名、类型、枚举值与数组长度。"""
    failures: list[str] = []
    candidate = text.strip() if rule.get("strict_raw", False) else _strip_code_fence(text)
    if rule.get("strict_raw", False) and text.strip().startswith("```"):
        failures.append("要求纯 JSON 输出，但模型加了 Markdown 代码块标记")
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return failures + [f"JSON 解析失败: {exc}"]

    if not isinstance(parsed, dict):
        return failures + [f"顶层必须是 JSON 对象，实际得到 {type(parsed).__name__}"]

    required = list(rule.get("required_keys") or [])
    missing = [k for k in required if k not in parsed]
    if missing:
        failures.append(f"缺少必填字段: {missing}")

    if rule.get("exact_keys", False) and required:
        extra = [k for k in parsed if k not in required]
        if extra:
            failures.append(f"出现未允许的额外字段: {extra}")

    for key, type_name in (rule.get("types") or {}).items():
        if key not in parsed:
            continue
        expected = _TYPE_MAP.get(type_name)
        val = parsed[key]
        # Python 里 bool 是 int 子类，做 int 校验时要显式排除 bool
        if type_name == "int" and isinstance(val, bool):
            failures.append(f"字段 {key} 类型应为 int，实际为 bool")
        elif expected and not isinstance(val, expected):
            failures.append(f"字段 {key} 类型应为 {type_name}，实际为 {type(val).__name__}")

    for key, allowed in (rule.get("enum") or {}).items():
        if key in parsed and parsed[key] not in allowed:
            failures.append(f"字段 {key}={parsed[key]!r} 不在允许枚举 {allowed} 内")

    for key, bounds in (rule.get("list_len") or {}).items():
        if key not in parsed or not isinstance(parsed[key], list):
            continue
        length = len(parsed[key])
        if isinstance(bounds, int) and length != bounds:
            failures.append(f"数组 {key} 长度应为 {bounds}，实际为 {length}")
        elif isinstance(bounds, list) and len(bounds) == 2:
            lo, hi = bounds
            if not (lo <= length <= hi):
                failures.append(f"数组 {key} 长度应在 [{lo}, {hi}]，实际为 {length}")
    return failures


def _count_sentences(text: str) -> int:
    """按中英文句末标点切分非空句子数。"""
    parts = [s.strip() for s in re.split(r"[。！？!?]+|\.(?=\s|$)", text) if s.strip()]
    return len(parts)


def evaluate_if_response(text: str, checks: dict[str, Any]) -> tuple[bool, list[str]]:
    """对单次模型输出执行全部指令遵循检查，返回 (是否全过, 失败详情列表)。

    功能目的：把题目配置里的声明式约束逐项核验，避免人工肉眼核对遗漏细节。
    数据流向：模型回复文本 + 题目 checks 字典 -> 逐项断言 -> (bool, list[str])。
    """
    failures: list[str] = []

    if "json_object" in checks:
        failures.extend(_check_json_rule(text, checks["json_object"]))

    if checks.get("no_markdown_fence", False) and "```" in text:
        failures.append("禁止出现 Markdown 代码块 ```")

    if "exact_lines" in checks:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        expected_lines = int(checks["exact_lines"])
        if len(lines) != expected_lines:
            failures.append(f"非空行数应为 {expected_lines}，实际为 {len(lines)}")

    if "sentence_count" in checks:
        sc = checks["sentence_count"]
        cnt = _count_sentences(text)
        if isinstance(sc, int) and cnt != sc:
            failures.append(f"句子数应为 {sc}，实际为 {cnt}")
        elif isinstance(sc, list) and len(sc) == 2 and not (sc[0] <= cnt <= sc[1]):
            failures.append(f"句子数应在 [{sc[0]}, {sc[1]}]，实际为 {cnt}")

    if "char_count" in checks:
        lo, hi = checks["char_count"]
        compact = re.sub(r"\s+", "", text)
        if not (lo <= len(compact) <= hi):
            failures.append(f"去空白字符数应在 [{lo}, {hi}]，实际为 {len(compact)}")

    if "word_count" in checks:
        lo, hi = checks["word_count"]
        words = re.findall(r"[A-Za-z0-9'-]+", text)
        if not (lo <= len(words) <= hi):
            failures.append(f"英文词数应在 [{lo}, {hi}]，实际为 {len(words)}")

    for needle in checks.get("must_contain") or []:
        if needle not in text:
            failures.append(f"缺少必含文本: {needle!r}")

    for banned in checks.get("must_not_contain") or []:
        if banned.lower() in text.lower():
            failures.append(f"包含禁用词: {banned!r}")

    for pattern in checks.get("regex_match") or []:
        if not re.search(pattern, text, re.MULTILINE):
            failures.append(f"未匹配正则: {pattern}")

    if "markdown_table" in checks:
        tbl = checks["markdown_table"]
        rows = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        # 至少包含表头、分隔行与数据行
        if len(rows) < 2:
            failures.append("未检测到合法 Markdown 表格")
        else:
            data_rows = [r for r in rows[2:] if not re.fullmatch(r"[\|\s:\-]+", r)]
            if "exact_rows" in tbl and len(data_rows) != int(tbl["exact_rows"]):
                failures.append(f"表格数据行数应为 {tbl['exact_rows']}，实际为 {len(data_rows)}")
            if "exact_cols" in tbl:
                for idx, row in enumerate([rows[0], *data_rows]):
                    cols = [c.strip() for c in row.strip("|").split("|")]
                    if len(cols) != int(tbl["exact_cols"]):
                        failures.append(f"表格第 {idx + 1} 行列数应为 {tbl['exact_cols']}，实际为 {len(cols)}")
                        break

    return len(failures) == 0, failures


# ==============================================================================
# 套件执行入口：读取题库 -> 每题重复 N 次 -> 汇总得分、耗时与出错数
# ==============================================================================


def run_instruction_following(
    model_cfg: ModelConfig,
    tasks_file: Path,
    *,
    repeats: int = 2,
    limit: int | None = None,
    only_tasks: list[str] | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """运行个人层「指令遵循」题目，每题默认跑 2 次并按程序规则打分。

    only_tasks 给自适应选题用（benchmine compare --adaptive）：只跑历史上有区分度的那几道。
    """
    if not tasks_file.is_file():
        raise FileNotFoundError(f"找不到指令遵循题库: {tasks_file}")

    raw = yaml.safe_load(tasks_file.read_text(encoding="utf-8")) or {}
    tasks = raw.get("tasks") or []
    if not tasks:
        raise ValueError(f"指令遵循题库为空: {tasks_file}")
    if only_tasks:
        wanted = {str(t) for t in only_tasks}
        tasks = [t for t in tasks if str(t.get("id")) in wanted]
        if not tasks:
            raise ValueError(f"自适应选题没在题库里选中任何题目: {tasks_file}")
    if limit is not None:
        # 取前 N 题：同一份配置每次挑到同样的题，成绩才能前后比
        tasks = tasks[: max(1, int(limit))]

    items: list[dict[str, Any]] = []
    total_elapsed = 0.0
    total_calls = 0

    for task in tasks:
        tid = str(task["id"])
        title = str(task.get("title", tid))
        prompt = str(task["prompt"])
        checks = dict(task.get("checks") or {})
        system_prompt = str(task.get("system_prompt") or "请严格按用户给出的全部格式、字数、结构与禁用词要求作答。")

        attempts: list[dict[str, Any]] = []
        for rep in range(1, repeats + 1):
            t0 = time.perf_counter()
            try:
                res = call_chat_completion(
                    model_cfg,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    # 个人层用更宽的输出额度（max_tokens），避免长答案被截断
                    max_tokens=max_tokens,
                )
                passed, failures = evaluate_if_response(res.content, checks)
                elapsed = res.elapsed_sec
                attempts.append(
                    {
                        "repeat": rep,
                        "passed": passed,
                        "score": 1.0 if passed else 0.0,
                        "elapsed_sec": round(elapsed, 3),
                        # 附带指标：降智常先表现为变短、变快、格式乱，所以顺手记下来
                        "output_chars": len(res.content),
                        "reasoning_chars": len(res.reasoning or ""),
                        "failures": failures,
                        "output_preview": res.content[:400],
                    }
                )
            except Exception as exc:  # noqa: BLE001 - 外部接口异常不能打断整套测评
                elapsed = time.perf_counter() - t0
                kind = classify_env_error(exc)
                logger.error("指令遵循题执行失败 task=%s rep=%s err=%s", tid, rep, exc, exc_info=True)
                attempts.append(
                    {
                        "repeat": rep,
                        "passed": False,
                        "score": 0.0,
                        "elapsed_sec": round(elapsed, 3),
                        "failures": [f"API 调用出错: {exc}"],
                        "error": str(exc),
                        # 限流 / 超时 / 连不上属于环境问题，这次作废、不算模型没遵守指令
                        "env_error": kind is not None,
                        "env_error_kind": kind or "",
                    }
                )
            total_elapsed += elapsed
            total_calls += 1

        items.append(
            {
                "id": tid,
                "title": title,
                "attempts": attempts,
            }
        )

    # 环境错误（429/超时/连不上）的尝试作废，只用有效尝试算分
    return build_category_result(
        category="instruction_following",
        layer="personal",
        display_name="指令遵循（程序判分）",
        items=items,
        repeats=repeats,
        total_elapsed=total_elapsed,
        total_calls=total_calls,
    )
