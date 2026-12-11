"""主观测评与评委校准模块：参考 zenzen-sol/personal-benchmark，先和人工 3 题对表一致后再打分。

评委偶尔会说人话而不输出 JSON，或写到一半就被截断。这种失败不是被测模型答错，
所以本模块会先重问一次评委（JUDGE_PARSE_RETRIES=1）；仍不行就抛 JudgeParseError，
由 scoring 归成环境错误（judge_parse_error），该题作废不记分、单独列出。
"""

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
from benchmine.scoring import JUDGE_PARSE_ERROR, build_category_result, classify_env_error

logger = logging.getLogger(__name__)

_JUDGE_SYSTEM_PROMPT = """你是一位严格、客观的中文/双语业务质量评审专家。
你的任务是根据题目要求、答案要点（key_points）与通过规则（pass_rules），逐条检查候选回答，并给出最终判定。

评分规则（严格执行）：
1. 逐条核对每个 key_point 是否在候选回答中准确、清晰地体现（允许合理的同义改写与通顺润色，但不能编造原题未提供的数字、版本号、耗时或虚假结论）。
2. 检查是否满足全部 pass_rules；只要违反任何一条硬性通过规则，或关键要点缺失/错误导致无法使用，passed 必须为 false。
3. 评分等级（level）：
   - 2：全部要点命中且完全满足所有通过规则（passed = true）
   - 1：部分要点命中但存在遗漏、不准确或违反规则（passed = false）
   - 0：严重偏题、编造事实、拒答或完全不满足要求（passed = false）
4. 请只输出一个 JSON 对象，不要包含额外文字，字段如下：
{
  "passed": true/false,
  "level": 0/1/2,
  "matched_points": ["命中的要点"],
  "missing_points": ["缺失或错误的要点"],
  "reason": "一句简明评语"
}"""


# ==============================================================================
# 厂家隔离与 JSON 提取：保证评委不来自被测模型同一厂家，并稳健解析评委打分 JSON
# ==============================================================================


def ensure_independent_judge(model_cfg: ModelConfig, judge_cfg: ModelConfig) -> None:
    """校验评委与被测模型是否来自不同厂家，杜绝同厂自评偏见。"""
    if model_cfg.vendor.lower() == judge_cfg.vendor.lower():
        raise ValueError(
            f"评委 {judge_cfg.alias} (vendor={judge_cfg.vendor}) 与被测模型 "
            f"{model_cfg.alias} (vendor={model_cfg.vendor}) 属于同一厂家，请更换独立评委"
        )


class JudgeParseError(Exception):
    """评委回复不是能读的 JSON（被截断、格式错、缺字段）。

    自带 env_error_kind，让 scoring.classify_env_error 一眼认出这是环境问题：
    评委这一环坏了不能算被测模型答错，这一题要作废不记分。
    """

    env_error_kind = JUDGE_PARSE_ERROR


# 评委话说不算数时，先重问一次；再不行就当环境错误列出
JUDGE_PARSE_RETRIES = 1


# 评委把 passed 写成字符串时出现过这些写法。bool("false") 在 Python 里是 True，
# 直接 bool() 会把评委说的「不通过」读成「通过」，白送分，所以必须按字面真假值解析。
_PASSED_TRUE_WORDS = frozenset({"true", "yes", "y", "t", "1", "pass", "passed", "ok"})
_PASSED_FALSE_WORDS = frozenset({"false", "no", "n", "f", "0", "fail", "failed", "not_passed"})


def _parse_passed(value: Any, candidate: str) -> bool:
    """把评委的 passed 字段按真假值解析；认不出的写法算「评委回复解析失败」。

    为什么不直接 bool()：评委偶尔回 {"passed": "false"}（带引号的字符串），
    bool("false") 是 True，一道没过的题会被记成通过、分数虚高。
    认不出来的写法（null、列表、"可能吧"）不猜：抛 JudgeParseError，走重问与作废流程，
    宁可这一题不记分，也不给一个说不清的对错。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower().replace("-", "_")
        if word in _PASSED_TRUE_WORDS:
            return True
        if word in _PASSED_FALSE_WORDS:
            return False
    raise JudgeParseError(f"评委的 passed 字段读不懂：{value!r}；原文片段：{candidate[:200]}")


def _extract_judge_json(text: str) -> dict[str, Any]:
    """从评委回复中提取 JSON 对象，兼容代码块或前后多余字符。

    评委偶尔会说人话而不是 JSON，或写到一半就被截断（思考把额度吃光）。
    这不是被测模型答错，而是评委这一环出了状况，所以抛 JudgeParseError（已归为环境错误），
    由上层重试一次；还不行就单独列出来、不计分。

    passed 字段在这里就归一成真正的 True/False，下游拿到的永远是布尔值。
    """
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", stripped, re.DOTALL | re.IGNORECASE)
    candidate = fence.group(1).strip() if fence else stripped
    if not candidate.startswith("{"):
        brace = re.search(r"\{.*\}", candidate, re.DOTALL)
        if brace:
            candidate = brace.group(0)
    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, ValueError) as exc:
        raise JudgeParseError(f"评委返回的不是完整 JSON：{exc}；原文片段：{candidate[:200]}") from exc
    if not isinstance(data, dict) or "passed" not in data:
        raise JudgeParseError(f"评委 JSON 缺少 passed 字段: {candidate[:200]}")
    data["passed"] = _parse_passed(data["passed"], candidate)
    return data


def score_with_judge(
    judge_cfg: ModelConfig,
    *,
    task_prompt: str,
    key_points: list[str],
    pass_rules: list[str],
    candidate_output: str,
    reference_answer: str = "",
) -> dict[str, Any]:
    """调用第三方评委模型对单条候选输出打分，返回标准化评分结果字典。

    数据流向：题面 + 要点 + 通过规则 + 候选输出 -> 评委模型（解析失败重问一次）-> JSON 解析 -> passed/level/reason。
    """
    points_text = "\n".join(f"- {p}" for p in key_points)
    rules_text = "\n".join(f"- {r}" for r in pass_rules)
    ref_block = f"\n【参考答案】\n{reference_answer}\n" if reference_answer else ""
    user_msg = (
        f"【题目要求】\n{task_prompt}\n\n"
        f"【答案要点】\n{points_text}\n\n"
        f"【通过规则】\n{rules_text}\n"
        f"{ref_block}\n"
        f"【候选回答】\n{candidate_output}"
    )
    res, parsed, judge_retries = _call_judge(judge_cfg, user_msg)
    passed = bool(parsed.get("passed"))
    level = int(parsed.get("level", 2 if passed else 0))
    return {
        "passed": passed,
        "level": level,
        "score": 1.0 if passed else 0.0,
        "matched_points": list(parsed.get("matched_points") or []),
        "missing_points": list(parsed.get("missing_points") or []),
        "reason": str(parsed.get("reason") or ""),
        "judge_elapsed_sec": round(res.elapsed_sec, 3),
        "judge_retries": judge_retries,
    }


def _ask_judge(judge_cfg: ModelConfig, user_msg: str) -> Any:
    """调一次评委模型，返回原始回复。"""
    return call_chat_completion(
        judge_cfg,
        [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
    )


def _call_judge(
    judge_cfg: ModelConfig,
    user_msg: str,
    retries: int = JUDGE_PARSE_RETRIES,
) -> tuple[Any, dict[str, Any], int]:
    """调评委并拿到能用的 JSON：解析失败先重试一次，还不行就报 JudgeParseError。

    返回（原始回复, 解析后的评分字典, 重试了几次）。
    为什么只重试解析失败：网络 429 / 超时已经在 client 里重试过了，
    这里只管「评委话说得不算数」这一种情况，不会把真超时掩盖成可重试。
    """
    last_exc: Exception | None = None
    for attempt in range(max(0, retries) + 1):
        res = _ask_judge(judge_cfg, user_msg)
        try:
            parsed = _extract_judge_json(res.content)
        except JudgeParseError as exc:
            last_exc = exc
            logger.warning(
                "评委回复解析失败，准备重试 model=%s attempt=%d/%d err=%s",
                judge_cfg.alias,
                attempt + 1,
                max(0, retries) + 1,
                exc,
            )
            continue
        return res, parsed, attempt
    raise last_exc if last_exc else JudgeParseError("评委没有给出可用的 JSON")


# ==============================================================================
# 评委人工校准（Cohen's kappa 与逐题核对）：确保评委与人工标准一致后才投入测评
# ==============================================================================


def compute_cohens_kappa(human_labels: list[bool], judge_labels: list[bool]) -> float:
    """计算二分类 Cohen's kappa 一致性系数，防止偶然一致虚高。"""
    n = len(human_labels)
    if n == 0 or n != len(judge_labels):
        raise ValueError("人工与评委标签长度必须相等且非空")
    agree = sum(1 for h, j in zip(human_labels, judge_labels) if h == j)
    po = agree / n
    h_pos = sum(1 for h in human_labels if h) / n
    j_pos = sum(1 for j in judge_labels if j) / n
    pe = h_pos * j_pos + (1.0 - h_pos) * (1.0 - j_pos)
    if pe >= 1.0 - 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def calibrate_judge(judge_cfg: ModelConfig, calibration_file: Path) -> dict[str, Any]:
    """用 3 道人工标注样题校准评委模型：要求 3/3 全部与人工 Pass/Fail 判定一致。

    功能目的：落实现 zenzen-sol/personal-benchmark 的核心原则——评委未与人工对齐前不得直接用于打分。
    数据流向：calibration_file (3题人工标定) -> 调评委 -> 对比 human_passed -> 输出校准报告。
    """
    if not calibration_file.is_file():
        raise FileNotFoundError(f"找不到评委校准集: {calibration_file}")

    raw = yaml.safe_load(calibration_file.read_text(encoding="utf-8")) or {}
    samples = raw.get("samples") or []
    if len(samples) < 3:
        raise ValueError(f"校准集至少需要 3 道人工标注样题，当前仅 {len(samples)} 题")

    results: list[dict[str, Any]] = []
    human_labels: list[bool] = []
    judge_labels: list[bool] = []

    for item in samples:
        verdict = score_with_judge(
            judge_cfg,
            task_prompt=str(item["prompt"]),
            key_points=list(item.get("key_points") or []),
            pass_rules=list(item.get("pass_rules") or []),
            candidate_output=str(item["candidate_output"]),
            reference_answer=str(item.get("reference_answer") or ""),
        )
        human_passed = bool(item["human_passed"])
        judge_passed = bool(verdict["passed"])
        human_labels.append(human_passed)
        judge_labels.append(judge_passed)
        results.append(
            {
                "id": str(item["id"]),
                "human_passed": human_passed,
                "judge_passed": judge_passed,
                "agreed": human_passed == judge_passed,
                "human_note": str(item.get("human_note") or ""),
                "judge_reason": verdict["reason"],
            }
        )

    agreed_count = sum(1 for r in results if r["agreed"])
    kappa = compute_cohens_kappa(human_labels, judge_labels)
    calibrated = agreed_count == len(results)
    return {
        "judge_model": judge_cfg.model,
        "judge_vendor": judge_cfg.vendor,
        "sample_count": len(results),
        "agreed_count": agreed_count,
        "agreement_rate": round(agreed_count / len(results), 4),
        "cohens_kappa": round(kappa, 4),
        "calibrated": calibrated,
        "items": results,
    }


# ==============================================================================
# 主观测评执行入口：适用于「中文汇报与总结」和「中英互译」两类主观题
# ==============================================================================


def run_judged_eval(
    model_cfg: ModelConfig,
    judge_cfg: ModelConfig,
    tasks_file: Path,
    *,
    category: str,
    display_name: str,
    calibration_report: dict[str, Any] | None = None,
    repeats: int = 1,
    limit: int | None = None,
    only_tasks: list[str] | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """运行需要独立评委打分的题目套件（中文汇报/总结 或 中英互译）。

    为什么允许 repeats：5 道题若只测 1 次，单题边界波动就是 20 个百分点；
    设为 2 次可将单次评委/采样波动控制在 10 个百分点以内。
    """
    ensure_independent_judge(model_cfg, judge_cfg)
    if calibration_report is not None and not calibration_report.get("calibrated"):
        raise RuntimeError(
            "评委校准未通过（需与人工 3 题全部一致才能使用），"
            f"当前一致数={calibration_report.get('agreed_count')}/{calibration_report.get('sample_count')}"
        )

    if not tasks_file.is_file():
        raise FileNotFoundError(f"找不到主观测评题库: {tasks_file}")

    raw = yaml.safe_load(tasks_file.read_text(encoding="utf-8")) or {}
    tasks = raw.get("tasks") or []
    if not tasks:
        raise ValueError(f"主观测评题库为空: {tasks_file}")
    if only_tasks:
        # 自适应选题：只跑历史上有区分度的那几道（题号对不上就直接报错，不静默跳过）
        wanted = {str(t) for t in only_tasks}
        tasks = [t for t in tasks if str(t.get("id")) in wanted]
        if not tasks:
            raise ValueError(f"自适应选题没在题库里选中任何题目: {tasks_file}")
    if limit is not None:
        # 取前 N 题：同一份配置每次挑到同样的题，成绩才能前后比
        tasks = tasks[: max(1, int(limit))]

    task_results: list[dict[str, Any]] = []
    total_elapsed = 0.0
    total_calls = 0

    for task in tasks:
        tid = str(task["id"])
        title = str(task.get("title", tid))
        prompt = str(task["prompt"])
        system_prompt = str(task.get("system_prompt") or "请根据要求给出清晰、准确、可直接交付的回答。")
        key_points = list(task.get("key_points") or [])
        pass_rules = list(task.get("pass_rules") or [])
        reference_answer = str(task.get("reference_answer") or "")

        attempts: list[dict[str, Any]] = []
        last_preview = ""
        last_level = 0
        last_matched: list[str] = []
        last_missing: list[str] = []
        last_reason = ""

        for rep in range(1, max(1, repeats) + 1):
            t0 = time.perf_counter()
            try:
                gen = call_chat_completion(
                    model_cfg,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    # 个人层的长答案要用更宽的输出额度（max_tokens），不然正文会被截断
                    max_tokens=max_tokens,
                )
                elapsed = gen.elapsed_sec
                verdict = score_with_judge(
                    judge_cfg,
                    task_prompt=prompt,
                    key_points=key_points,
                    pass_rules=pass_rules,
                    candidate_output=gen.content,
                    reference_answer=reference_answer,
                )
                last_preview = gen.content[:400]
                last_level = int(verdict["level"])
                last_matched = list(verdict["matched_points"])
                last_missing = list(verdict["missing_points"])
                last_reason = str(verdict["reason"])
                attempts.append(
                    {
                        "repeat": rep,
                        # 评委给的是 0~1 的分，过不过线统一按 >=0.5 算
                        "passed": float(verdict["score"]) >= 0.5,
                        "score": round(float(verdict["score"]), 4),
                        "elapsed_sec": round(elapsed, 3),
                        # 附带指标：降智常先表现为变短、变快、格式乱，所以顺手记下来
                        "output_chars": len(gen.content),
                        "reasoning_chars": len(gen.reasoning or ""),
                        "judge_reason": str(verdict["reason"]),
                        "matched_points": last_matched,
                        "missing_points": last_missing,
                        "output_preview": last_preview,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - 单次调用或评委失败不能打断整套测评
                elapsed = time.perf_counter() - t0
                kind = classify_env_error(exc)
                logger.error("主观测评失败 category=%s task=%s err=%s", category, tid, exc, exc_info=True)
                attempts.append(
                    {
                        "repeat": rep,
                        "passed": False,
                        "score": 0.0,
                        "elapsed_sec": round(elapsed, 3),
                        "judge_reason": str(exc),
                        "error": str(exc),
                        # 限流 / 超时 / 连不上 / 评委回复解析不了都属于环境问题，这次作废不记分
                        "env_error": kind is not None,
                        "env_error_kind": kind or "",
                    }
                )
            total_elapsed += elapsed
            total_calls += 1

        task_results.append(
            {
                "id": tid,
                "title": title,
                "level": last_level,
                "judge_reason": last_reason,
                "matched_points": last_matched,
                "missing_points": last_missing,
                "output_preview": last_preview,
                "attempts": attempts,
            }
        )

    # 环境错误（429/超时/连不上）的尝试作废，只用有效尝试算分
    return build_category_result(
        category=category,
        layer="personal",
        display_name=display_name,
        items=task_results,
        repeats=max(1, repeats),
        total_elapsed=total_elapsed,
        total_calls=total_calls,
        extra={"judge_model": judge_cfg.model},
    )
