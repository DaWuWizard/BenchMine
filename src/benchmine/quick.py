"""`benchmine quick`：20 道锚点题 + 1 道画图题 + 速度，判断某个模型有没有「降智」。

为什么要这个模块（给不懂代码的人看）：
大巫最常问的是「我这个模型今天还正常吗」。答案不能靠感觉，得有一组**永远不换的题**
（锚点题）和一个**正常波动范围**（基线噪声）。设计稿第 3 节要求：
  1. 锚点题固定：题目、提示词、参数（温度 0、思考档位、最长输出）全部锁死，
     否则今天的分和上次的分不可比；
  2. 先量噪声：新模型头一次连跑 3 次，得出正常波动范围（均值 ± 标准差），
     掉出范围才算可疑，免得把一次手抖当成降智；
  3. 逐题对比：不只看总分，还要看「以前对、现在错」的题有几道；
  4. 顺带记录：延迟、输出长度、思考长度、格式错误、拒答——降智常先表现为变短、变快、格式乱；
  5. 分渠道记：同一模型走 Magpie 不同渠道分开记，能看出哪条渠道缩水；
  6. 速度只作参考，不算进分数。

数据流向：
  private/anchors/tasks.yaml + 锁死的参数 -> run_anchor_set() 逐题调用模型
  -> 程序判分（对答案 / 正则 / 格式检查）+ 记延迟与长度
  -> quick_baselines 表里的基线 -> judge_verdict() 判 正常 / 可疑 / 降质
  -> per_question_diff() 列出「以前对现在错」的题
  -> render_quick_report() 出终端报告，同时写进 SQLite 历史
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import statistics
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from benchmine.client import ModelConfig, call_chat_completion
from benchmine.history import HistoryStore, now_iso
from benchmine.scoring import TIMEOUT, build_category_result, classify_env_error

logger = logging.getLogger(__name__)


# ==============================================================================
# 锚点题文件与「指纹」：题目一旦换了，旧基线就不能再用
# ==============================================================================

DEFAULT_ANCHORS_FILE = "private/anchors/tasks.yaml"

# 锚点题锁死的默认参数：设计稿要求温度 0、最长输出固定，前后才可比
DEFAULT_ANCHOR_PARAMS: dict[str, Any] = {
    "temperature": 0.0,
    "max_tokens": 4096,
    "timeout_sec": 180,
}

# 判「正常 / 可疑 / 降质」的标准差倍数：掉出 2σ 算可疑，掉出 3σ 算降质
SUSPECT_SIGMAS = 2.0
DEGRADED_SIGMAS = 3.0
# 基线标准差的下限：至少按「一题的分数」算，否则三次成绩碰巧相同时（σ=0），
# 掉一道题就会被算成 99σ 直接判降质——那不是降智，只是正常抖动。
MIN_SIGMA_STD_QUESTIONS = 1.0
# 浮点容差：0.9 - 0.8 在浮点里是 0.0999...，正好卡在 2σ 上时会差一点点
SIGMA_EPS = 1e-9

VERDICT_NORMAL = "正常"
VERDICT_SUSPECT = "可疑"
VERDICT_DEGRADED = "降质"
VERDICT_NO_BASELINE = "无基线"

# 拒答的常见说法：命中就单独记一笔（降智有时先表现为不肯好好答）
_REFUSAL_MARKERS = (
    "我不能",
    "我无法",
    "作为 ai",
    "抱歉，我无法",
    "i cannot",
    "i can't",
    "i'm unable",
    "i am unable",
)


def anchors_path(root: Path, bench_cfg: dict[str, Any] | None = None) -> Path:
    """锚点题文件位置（默认 private/anchors/tasks.yaml，可在配置里改）。"""
    rel = str(((bench_cfg or {}).get("personal") or {}).get("anchors_file") or DEFAULT_ANCHORS_FILE)
    return root / rel


def anchors_rel_path(bench_cfg: dict[str, Any] | None = None) -> str:
    """锚点题路径的人话版（给人看报错用）：只看配置，不真去找文件。"""
    return str(((bench_cfg or {}).get("personal") or {}).get("anchors_file") or DEFAULT_ANCHORS_FILE)


def anchors_fingerprint(path: Path) -> str:
    """锚点题文件的内容指纹（前 12 位）。题目一变指纹就变，旧基线自动作废。"""
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""
    return digest[:12]


@dataclass
class AnchorSet:
    """一套锚点题：题目清单 + 锁死的参数 + 内容指纹。"""

    tasks: list[dict[str, Any]]
    params: dict[str, Any]
    fingerprint: str
    source: Path

    @property
    def count(self) -> int:
        return len(self.tasks)


def load_anchor_set(root: Path, bench_cfg: dict[str, Any] | None = None) -> AnchorSet:
    """读取锚点题；文件不存在时抛 FileNotFoundError，由调用方给出人话提示。"""
    path = anchors_path(root, bench_cfg)
    if not path.is_file():
        raise FileNotFoundError(f"找不到锚点题文件: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tasks = list(raw.get("tasks") or [])
    if not tasks:
        raise ValueError(f"锚点题文件里没有题目: {path}")
    params = {**DEFAULT_ANCHOR_PARAMS, **dict(raw.get("params") or {})}
    return AnchorSet(tasks=tasks, params=params, fingerprint=anchors_fingerprint(path), source=path)


# ==============================================================================
# 程序判分：能程序判的就程序判，不麻烦评委
# ==============================================================================


def _extract_number(text: str) -> float | None:
    """从回答里取最后一个数字（支持千分位、百分号、负数）。"""
    candidates = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("，", ","))
    if not candidates:
        return None
    try:
        return float(candidates[-1].replace(",", ""))
    except ValueError:
        return None


def grade_anchor(task: dict[str, Any], response: str) -> tuple[bool, str]:
    """按题目声明的方式判这一题答没答对，返回 (是否通过, 说明)。

    支持四种判法（写在题目的 grade 字段里）：
      number  取回答里最后一个数字和 expected 比（允许相对误差）
      exact   去掉空白和标点后完全一致
      contains 回答里必须同时出现 expected_contains 里的每一段
      regex   回答要匹配 expected_regex
    题目也可以给 checks（复用指令遵循那套格式检查：字数、JSON 字段、禁用词等）。
    """
    kind = str(task.get("grade") or ("checks" if task.get("checks") else "contains")).lower()
    text = (response or "").strip()
    if not text:
        return False, "空回答"

    if kind == "number":
        got = _extract_number(text)
        expected = float(task.get("expected"))
        if got is None:
            return False, f"回答里没有数字（期望 {expected:g}）"
        tolerance = float(task.get("tolerance", 1e-6))
        ok = abs(got - expected) <= tolerance * max(1.0, abs(expected))
        return ok, f"回答 {got:g} / 期望 {expected:g}"

    if kind == "exact":
        expected = str(task.get("expected", "")).strip()
        norm = lambda s: re.sub(r"[\s。，、,.!！?？\"'`*#]+", "", s).lower()
        ok = norm(text) == norm(expected)
        return ok, ("完全一致" if ok else f"期望「{expected[:40]}」")

    if kind == "regex":
        pattern = str(task.get("expected_regex", ""))
        ok = bool(re.search(pattern, text, re.DOTALL | re.IGNORECASE))
        return ok, ("正则命中" if ok else f"没匹配 /{pattern[:40]}/")

    if kind == "checks":
        # 复用指令遵循那套程序校验（字数、行数、JSON 字段、禁用词等）
        from benchmine.if_runner import evaluate_if_response

        _ok, failures = evaluate_if_response(text, dict(task.get("checks") or {}))
        return (not failures), ("全部校验通过" if not failures else "、".join(failures[:3]))

    # contains（默认）：可以要求全部命中（expected_contains），也可以只要求命中任意一个（expected_any_of）
    needles = [str(x) for x in (task.get("expected_contains") or ([task["expected"]] if task.get("expected") else []))]
    any_of = [str(x) for x in (task.get("expected_any_of") or [])]
    if any_of:
        hit = [x for x in any_of if x in text]
        return (bool(hit)), (f"命中「{hit[0]}」" if hit else f"一个候选说法都没命中（期望任意：{any_of[:3]}）")
    if not needles:
        return False, "题目没写判分标准"
    missing = [n for n in needles if n not in text]
    return (not missing), ("关键词都在" if not missing else f"缺 {missing[:3]}")


def detect_refusal(text: str) -> bool:
    """粗略判断模型是不是拒答了（降智有时先表现为不肯好好答）。"""
    lowered = (text or "").lower()
    head = lowered[:200]
    return any(marker in head for marker in _REFUSAL_MARKERS)


def is_format_broken(task: dict[str, Any], text: str) -> bool:
    """这一题的格式是不是乱了：题目声明了 checks 且 checks 里有格式类失败。"""
    checks = dict(task.get("checks") or {})
    if not checks:
        return False
    from benchmine.if_runner import evaluate_if_response

    _ok, failures = evaluate_if_response(text, checks)
    format_keys = ("格式", "字数", "行数", "JSON", "json", "禁用", "表格", "markdown")
    return any(any(key in f for key in format_keys) for f in failures)


# ==============================================================================
# 画图题：一段固定提示词，模型画 SVG，程序看结构、评委看像不像
# ==============================================================================

DRAWING_TASK: dict[str, Any] = {
    "id": "DRAW01",
    "title": "画图题（鹈鹕骑自行车 SVG）",
    "prompt": (
        "请只用 SVG 画一只鹈鹕正在骑自行车：要有鸟的轮廓（喙、身体、翅膀）、"
        "自行车的两个轮子和车架。只输出 SVG 代码，不要任何解释文字。"
    ),
}

_SVG_EXTRACT_RE = re.compile(r"<svg[\s>].*?</svg>", re.DOTALL | re.IGNORECASE)


def check_svg(response: str) -> tuple[bool, str]:
    """程序判画图题：是不是给出了能解析的 SVG，形状够不够多。"""
    match = _SVG_EXTRACT_RE.search(response or "")
    if not match:
        return False, "回答里没有 <svg>...</svg>"
    try:
        root = ET.fromstring(match.group(0))
    except ET.ParseError as exc:
        return False, f"SVG 解析失败: {exc}"
    shapes = [
        el.tag.split("}")[-1]
        for el in root.iter()
        if el.tag.split("}")[-1] in {"path", "circle", "ellipse", "rect", "line", "polygon", "polyline"}
    ]
    if len(shapes) < 5:
        return False, f"图形元素太少（{len(shapes)} 个）"
    return True, f"SVG 可解析，图形元素 {len(shapes)} 个"


def judge_drawing(
    judge_cfg: ModelConfig | None,
    subject_cfg: ModelConfig,
    response: str,
) -> tuple[int | None, str]:
    """请一个**不同厂家**的评委给画图题打分（0~2 分）；没有合适评委就返回 None。

    设计稿要求评委和被测模型不同厂家，防止自评偏见。
    """
    if judge_cfg is None:
        return None, "没有独立评委，只用程序判"
    from benchmine.judge_runner import ensure_independent_judge

    try:
        ensure_independent_judge(subject_cfg, judge_cfg)
    except ValueError as exc:
        return None, f"评委与被测同厂家，跳过评委打分（{exc}）"

    prompt = (
        "下面是模型画的 SVG（主题是「鹈鹕骑自行车」）。请判断它是否真的画出了这两个要素：\n"
        "1. 一只鹈鹕（有喙和身体轮廓）；2. 一辆自行车（两个轮子）。\n"
        "只回一行：打分 0、1 或 2，后面用一句话说明理由。2=两个要素都有且可辨认，"
        "1=只有一个要素或很含糊，0=完全看不出。\n\nSVG：\n" + (response or "")[:6000]
    )
    try:
        result = call_chat_completion(
            judge_cfg,
            [{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            timeout_sec=120,
        )
    except Exception as exc:  # noqa: BLE001 - 评委挂了不该让整轮 quick 失败
        logger.warning("画图题评委打分失败 err=%s", exc)
        return None, f"评委调用失败: {exc}"
    match = re.search(r"\b([012])\b", result.content)
    score = int(match.group(1)) if match else 0
    reason = re.sub(r"^\s*[012]\s*[.、:：]?\s*", "", result.content).strip()[:120]
    return score, reason or result.content[:80]


# ==============================================================================
# 跑一次锚点题
# ==============================================================================


@dataclass
class QuickResult:
    """一次 quick 的完整结果：逐题成绩、附带指标、画图题、耗时。"""

    model_alias: str
    channel: str
    started_at: str
    elapsed_sec: float
    score: float  # 0~1，只算锚点题
    correct: int
    total: int
    latency_sec: float
    output_chars: float
    reasoning_chars: float
    refusals: int
    format_errors: int
    items: list[dict[str, Any]] = field(default_factory=list)
    env_error_records: list[dict[str, Any]] = field(default_factory=list)
    drawing: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""
    anchor_count: int = 0
    bench_version: str = ""  # 这次跑的是哪一版题库（锚点题不参与换题，但一样记上）
    bench_fingerprint: str = ""  # 题库内容指纹（题面算在内），跟版本号一起记进成绩
    task_key: str = ""  # 这次跑的是哪一套题（全量或 --only 子集）的指纹，用来对齐基线

    def to_run_data(self) -> dict[str, Any]:
        """转成和其它命令一致的成绩单结构（好写进同一个历史库）。"""
        return {
            "model_alias": self.model_alias,
            "model_display_name": self.model_alias,
            "model_id": "",
            "vendor": "",
            "channel": self.channel,
            "tier": "quick",
            "purpose": "anchors",
            # 锚点题不参与换题，但版本号还是记上，方便和其他成绩对时间
            "bench_version": self.bench_version,
            "bench_fingerprint": self.bench_fingerprint,
            "started_at": self.started_at,
            "finished_at": now_iso(),
            "total_elapsed_sec": round(self.elapsed_sec, 2),
            "overall_score": round(self.score, 4),
            "anchor_fingerprint": self.fingerprint,
            "categories": [
                build_category_result(
                    category="anchors",
                    layer="personal",
                    display_name=f"锚点题（{self.total} 题）",
                    items=self.items,
                    repeats=1,
                    total_elapsed=self.elapsed_sec,
                    total_calls=max(self.total, 1),
                    extra={
                        "avg_latency_sec": round(self.latency_sec, 3),
                        "avg_output_chars": round(self.output_chars, 1),
                        "avg_reasoning_chars": round(self.reasoning_chars, 1),
                        "refusals": self.refusals,
                        "format_errors": self.format_errors,
                        "drawing": self.drawing,
                    },
                )
            ],
        }


def _messages_for(task: dict[str, Any]) -> list[dict[str, str]]:
    system_prompt = str(task.get("system_prompt") or "请直接给出答案，不要多余解释。")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(task["prompt"])},
    ]


def run_anchor_set(
    model_cfg: ModelConfig,
    anchor_set: AnchorSet,
    *,
    channel: str = "",
    tasks: list[dict[str, Any]] | None = None,
    root: Path | None = None,
) -> QuickResult:
    """用锁死的参数把锚点题跑一遍，逐题判分并记录延迟、输出长度等附带指标。

    tasks 参数给「只对某几道题重跑」用；默认跑全部锚点题。
    """
    chosen = tasks if tasks is not None else anchor_set.tasks
    channel = channel or getattr(model_cfg, "channel", "") or ""
    started_at = now_iso()
    t0 = time.perf_counter()

    items: list[dict[str, Any]] = []
    latencies: list[float] = []
    output_chars: list[int] = []
    reasoning_chars: list[int] = []
    refusals = 0
    format_errors = 0
    correct = 0
    graded = 0

    for task in chosen:
        tid = str(task.get("id", ""))
        title = str(task.get("title", tid))
        attempts: list[dict[str, Any]] = []
        try:
            res = call_chat_completion(
                model_cfg,
                _messages_for(task),
                max_tokens=int(anchor_set.params.get("max_tokens") or DEFAULT_ANCHOR_PARAMS["max_tokens"]),
                temperature=anchor_set.params.get("temperature"),
                timeout_sec=int(anchor_set.params.get("timeout_sec") or 180),
            )
            passed, detail = grade_anchor(task, res.content)
            refused = detect_refusal(res.content)
            broken = is_format_broken(task, res.content)
            attempts.append(
                {
                    "repeat": 1,
                    "passed": passed,
                    "score": 1.0 if passed else 0.0,
                    "elapsed_sec": round(res.elapsed_sec, 3),
                    "output_chars": len(res.content),
                    "reasoning_chars": len(res.reasoning or ""),
                    "refusal": refused,
                    "format_broken": broken,
                    "detail": detail,
                    # 没答对时把原因当 failures 存，历史库里才能看到「错在哪里」
                    "failures": [] if passed else [detail],
                    "output_preview": res.content[:300],
                }
            )
            latencies.append(res.elapsed_sec)
            output_chars.append(len(res.content))
            reasoning_chars.append(len(res.reasoning or ""))
            refusals += 1 if refused else 0
            format_errors += 1 if broken else 0
            graded += 1
            correct += 1 if passed else 0
        except Exception as exc:  # noqa: BLE001 - 一道题挂了不能打断整套锚点题
            kind = classify_env_error(exc)
            logger.error("锚点题执行失败 task=%s err=%s", tid, exc)
            attempts.append(
                {
                    "repeat": 1,
                    "passed": False,
                    "score": 0.0,
                    "elapsed_sec": 0.0,
                    "error": str(exc)[:400],
                    "env_error": kind is not None,
                    "env_error_kind": kind or "",
                }
            )
        items.append({"id": tid, "title": title, "category": "anchors", "attempts": attempts})

    elapsed = time.perf_counter() - t0
    env_records = [
        {
            "category": "anchors",
            "task_id": str(item["id"]),
            "title": str(item.get("title", "")),
            "repeat": attempt.get("repeat", 1),
            "kind": str(attempt.get("env_error_kind") or TIMEOUT),
            "detail": str(attempt.get("error", ""))[:400],
        }
        for item in items
        for attempt in item["attempts"]
        if attempt.get("env_error")
    ]
    # 只按「真测到」的题算分：因为 429/超时没跑成的题不算答错
    denominator = graded or 1
    return QuickResult(
        model_alias=model_cfg.alias,
        channel=channel,
        started_at=started_at,
        elapsed_sec=elapsed,
        score=round(correct / denominator, 4),
        correct=correct,
        total=len(items),
        latency_sec=(sum(latencies) / len(latencies)) if latencies else 0.0,
        output_chars=(sum(output_chars) / len(output_chars)) if output_chars else 0.0,
        reasoning_chars=(sum(reasoning_chars) / len(reasoning_chars)) if reasoning_chars else 0.0,
        refusals=refusals,
        format_errors=format_errors,
        items=items,
        env_error_records=env_records,
        fingerprint=anchor_set.fingerprint,
        anchor_count=len(items),
        bench_version=_bench_version(root),
        bench_fingerprint=_bench_fingerprint(root),
        task_key=subset_key(chosen),
    )


def _bench_fingerprint(root: Path | None) -> str:
    """现场算一次题库指纹（题面算在内）；算不出来就留空，不影响体检。"""
    if root is None:
        return ""
    try:
        from benchmine.bench_version import question_fingerprint
        from benchmine.config import load_benchmarks_config

        return str(question_fingerprint(root, load_benchmarks_config(root)))
    except Exception:  # noqa: BLE001 - 只是记录用
        return ""


def _bench_version(root: Path | None) -> str:
    """拿当前题库版本号（拿不到就空着，不因为版本文件出问题而影响测评）。"""
    if root is None:
        return ""
    try:
        from benchmine.bench_version import load_version

        return str(load_version(root).get("version") or "")
    except Exception:  # noqa: BLE001 - 只是记录用
        return ""


def run_drawing_question(
    model_cfg: ModelConfig,
    judge_cfg: ModelConfig | None,
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """跑那道固定的画图题：先程序判 SVG 结构，再请独立评委打分（不计进锚点分数）。"""
    prompt = str(DRAWING_TASK["prompt"])
    outcome: dict[str, Any] = {"id": DRAWING_TASK["id"], "title": DRAWING_TASK["title"]}
    try:
        res = call_chat_completion(
            model_cfg,
            [{"role": "user", "content": prompt}],
            max_tokens=int((params or {}).get("max_tokens") or 4096),
            temperature=(params or {}).get("temperature", 0.0),
            timeout_sec=int((params or {}).get("timeout_sec") or 240),
        )
    except Exception as exc:  # noqa: BLE001
        kind = classify_env_error(exc)
        outcome.update(
            {
                "program_passed": False,
                "program_detail": f"调用失败: {exc}"[:200],
                "env_error": kind is not None,
                "env_error_kind": kind or "",
                "elapsed_sec": 0.0,
            }
        )
        return outcome

    program_passed, program_detail = check_svg(res.content)
    judge_score, judge_reason = judge_drawing(judge_cfg, model_cfg, res.content)
    outcome.update(
        {
            "program_passed": program_passed,
            "program_detail": program_detail,
            "judge_score": judge_score,
            "judge_max": 2,
            "judge_reason": judge_reason,
            "passed": program_passed and (judge_score is None or judge_score >= 1),
            "elapsed_sec": round(res.elapsed_sec, 3),
            "output_chars": len(res.content),
        }
    )
    return outcome


# ==============================================================================
# 基线噪声：连跑 N 次，得出正常波动范围
# ==============================================================================


def subset_key(tasks: list[dict[str, Any]] | None) -> str:
    """给「跑了哪几道题」算一个短指纹，用来保证基线和这次跑的是同一套题。

    --only A01 A02 只跑两道题，分数天然比全量 20 道高或低，不能拿去跟全量基线比。
    所以基线按题集分开存：指纹一样才允许比较。
    """
    ids = sorted(str(t.get("id", "")) for t in (tasks or []) if isinstance(t, dict))
    if not ids:
        return ""
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]


@dataclass
class Baseline:
    """某个模型在某条渠道上的正常波动范围。"""

    model_alias: str
    channel: str
    runs: int
    mean_score: float
    std_score: float
    mean_latency_sec: float
    mean_output_chars: float
    anchor_count: int
    fingerprint: str
    created_at: str = ""
    task_key: str = ""  # 这条基线量的是哪一套题（全量或 --only 子集）

    def to_row(self) -> dict[str, Any]:
        row = {
            "model_alias": self.model_alias,
            "channel": self.channel,
            "runs": self.runs,
            "mean_score": round(self.mean_score, 4),
            "std_score": round(self.std_score, 4),
            "mean_latency_sec": round(self.mean_latency_sec, 3),
            "mean_output_chars": round(self.mean_output_chars, 1),
            "anchor_count": self.anchor_count,
            "fingerprint": self.fingerprint,
            "created_at": self.created_at or now_iso(),
            "task_key": self.task_key,
        }
        return row


def measure_baseline(
    model_cfg: ModelConfig,
    anchor_set: AnchorSet,
    *,
    runs: int = 3,
    channel: str = "",
    tasks: list[dict[str, Any]] | None = None,
    root: Path | None = None,
) -> Baseline:
    """连跑 N 次锚点题，把分数和延迟的正常波动范围存成基线。"""
    scores: list[float] = []
    latencies: list[float] = []
    outputs: list[float] = []
    for i in range(1, max(1, runs) + 1):
        result = run_anchor_set(model_cfg, anchor_set, channel=channel, tasks=tasks, root=root)
        scores.append(result.score)
        latencies.append(result.latency_sec)
        outputs.append(result.output_chars)
        print(f"  基线第 {i}/{runs} 次：{result.correct}/{result.total} = {result.score * 100:.1f}%", flush=True)

    mean = statistics.fmean(scores)
    std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    return Baseline(
        model_alias=model_cfg.alias,
        channel=channel or getattr(model_cfg, "channel", "") or "",
        runs=len(scores),
        mean_score=mean,
        std_score=std,
        mean_latency_sec=statistics.fmean(latencies),
        mean_output_chars=statistics.fmean(outputs),
        anchor_count=len(result.items),
        fingerprint=anchor_set.fingerprint,
        task_key=result.task_key or subset_key(tasks),
    )


def save_baseline(baseline: Baseline, store: HistoryStore) -> None:
    """把基线写进历史库（同一个模型+渠道只保留最新一条）。"""
    store.save_baseline(baseline.to_row())


def load_baseline(
    store: HistoryStore,
    model_alias: str,
    channel: str = "",
    task_key: str | None = None,
) -> Baseline | None:
    """读出这个模型这条渠道的基线；锚点题换过（指纹不同）就当作没有基线。

    task_key 给了就只认「同一套题」的基线（--only 跑子集时必须这样）；
    找不到同题集的基线时返回 None，宁可不下结论也不要拿全量基线比子集。
    """
    row = store.latest_baseline(model_alias, channel, task_key=task_key)
    if not row:
        return None
    return Baseline(
        model_alias=str(row["model_alias"]),
        channel=str(row.get("channel", "")),
        runs=int(row.get("runs") or 0),
        mean_score=float(row.get("mean_score") or 0.0),
        std_score=float(row.get("std_score") or 0.0),
        mean_latency_sec=float(row.get("mean_latency_sec") or 0.0),
        mean_output_chars=float(row.get("mean_output_chars") or 0.0),
        anchor_count=int(row.get("anchor_count") or 0),
        fingerprint=str(row.get("fingerprint", "")),
        created_at=str(row.get("created_at", "")),
        task_key=str(row.get("task_key", "")),
    )


# ==============================================================================
# 判结论：正常 / 可疑 / 降质
# ==============================================================================


@dataclass
class Verdict:
    """quick 的结论与依据。"""

    verdict: str
    reasons: list[str] = field(default_factory=list)
    sigma: float | None = None


def judge_verdict(
    result: QuickResult,
    baseline: Baseline | None,
    regressions: list[dict[str, Any]] | None = None,
) -> Verdict:
    """按「掉出基线几个标准差」判正常/可疑/降质，并把依据写清楚。

    规则（设计稿第 3 节）：
      基线均值 - 2σ 以内 -> 正常；
      掉出 2σ 但在 3σ 内 -> 可疑；
      掉出 3σ           -> 降质；
      「以前对现在错」的题超过 3 道，至少算可疑（掉分可能集中在少数几类题上）。
    没有基线时不下结论，提示先跑 quick --baseline。
    """
    if baseline is None:
        return Verdict(VERDICT_NO_BASELINE, ["还没有基线；先跑 benchmine quick 模型 --baseline 量一次正常波动范围"])
    if baseline.fingerprint and result.fingerprint and baseline.fingerprint != result.fingerprint:
        return Verdict(
            VERDICT_NO_BASELINE,
            ["锚点题已经换过（题目指纹变了），旧基线不能再用；请重新跑 --baseline"],
        )
    # 题集必须一致：--only 跑三道题的分数不能跟全量 20 道的基线比
    if result.task_key and baseline.task_key and result.task_key != baseline.task_key:
        return Verdict(
            VERDICT_NO_BASELINE,
            [
                f"这条基线量的是 {baseline.anchor_count} 道题，本次只跑了 {result.total} 道，"
                "两套题不一样，不能直接比；",
                f"要比就先量一次同题集的基线：benchmine quick {result.model_alias} --only ... --baseline",
            ],
        )

    reasons: list[str] = []
    # σ 给个下限：至少按「一题的分数」算，避免「基线三次一样 -> σ=0 -> 掉一题就判降质」
    floor = MIN_SIGMA_STD_QUESTIONS / max(1, result.total)
    std = max(baseline.std_score, floor)
    if baseline.std_score < floor:
        reasons.append(
            f"基线三次成绩几乎相同（波动 {baseline.std_score * 100:.1f}%），"
            f"按「一题 = {floor * 100:.1f}%」当最小波动算，免得正常抖动被判成降质"
        )
    drop = baseline.mean_score - result.score
    sigma = drop / std

    if sigma >= DEGRADED_SIGMAS - SIGMA_EPS:
        verdict = VERDICT_DEGRADED
    elif sigma >= SUSPECT_SIGMAS - SIGMA_EPS:
        verdict = VERDICT_SUSPECT
    else:
        verdict = VERDICT_NORMAL
    reasons.append(
        f"锚点 {result.correct}/{result.total}（{result.score * 100:.1f}%），"
        f"基线 {baseline.mean_score * 100:.1f}% ± {std * 100:.1f}%（掉出 {sigma:.1f}σ）"
    )

    regs = regressions or []
    if len(regs) > 3 and verdict == VERDICT_NORMAL:
        verdict = VERDICT_SUSPECT
        reasons.append(f"「以前对现在错」的题有 {len(regs)} 道，超过 3 道")
    elif regs:
        reasons.append(f"「以前对现在错」的题有 {len(regs)} 道")

    return Verdict(verdict, reasons, sigma=round(sigma, 2))


def per_question_diff(
    previous_items: list[dict[str, Any]],
    current_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """逐题对比，挑出「以前对、现在错」的题（设计稿要求不只看总分）。

    两边的题目字典可以是历史库 items 表的行（题号叫 task_id），也可以是刚跑完
    的成绩单里的题目（题号叫 id），这里两种写法都认。

    注意：因 429 / 超时 / 连不上而「没测到」的题两边都要跳过去，不能当成答错：
    不然一次网关抖动会报出一堆假降质。
    """
    def _tid(row: dict[str, Any]) -> str:
        return str(row.get("task_id") or row.get("id") or "")

    def _title(row: dict[str, Any]) -> str:
        return str(row.get("title") or "")

    def _measured(row: dict[str, Any]) -> bool:
        """这道题这次有没有有效成绩；没有（环境错误）就返回 False。"""
        graded = row.get("graded")
        if graded is None:
            # 没有 graded 字段时退而看分数：分数为 None 就是没测到
            return row.get("score") is not None
        return bool(graded)

    prev_by_id = {_tid(row): row for row in previous_items if _tid(row)}
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    skipped = 0
    for row in current_items:
        tid = _tid(row)
        before = prev_by_id.get(tid)
        if before is None:
            continue
        if not _measured(row) or not _measured(before):
            # 哪一边没测成就跳过：这不是「以前对现在错」
            skipped += 1
            continue
        before_ok = bool(_measured(before)) and float(before.get("score") or 0.0) >= 1.0
        after_ok = bool(_measured(row)) and float(row.get("score") or 0.0) >= 1.0
        if before_ok and not after_ok:
            regressions.append(
                {
                    "task_id": tid,
                    "title": _title(row) or _title(before),
                    "detail": str(row.get("detail") or ""),
                }
            )
        elif not before_ok and after_ok:
            improvements.append({"task_id": tid, "title": _title(row)})
    if skipped:
        logger.info("逐题对比跳过了 %d 道没测到的题（环境问题）", skipped)
    return regressions


# ==============================================================================
# 终端报告：照设计稿第 3 节的示意输出
# ==============================================================================


def render_quick_report(
    result: QuickResult,
    baseline: Baseline | None,
    verdict: Verdict,
    regressions: list[dict[str, Any]] | None = None,
    *,
    display_name: str = "",
) -> str:
    """把一次 quick 渲染成大巫能直接看懂的一段文字。"""
    regs = regressions or []
    name = display_name or result.model_alias
    channel = result.channel or "（未标注渠道）"
    lines = [f"quick  {name} · 渠道 {channel} · {result.started_at[:16].replace('T', ' ')}"]

    baseline_text = "-"
    if baseline is not None:
        baseline_text = f"基线 {baseline.mean_score * result.total:.1f} ± {baseline.std_score * result.total:.1f}"
    lines.append(f"锚点 {result.total} 题   {result.correct}/{result.total}   {baseline_text}   {verdict.verdict}")

    if regs:
        first = regs[0]
        more = f"等 {len(regs)} 题" if len(regs) > 1 else ""
        lines.append(f"以前对现在错  {len(regs)} 题（#{first['task_id']} {first['title']}{more}）")
    else:
        lines.append("以前对现在错  0 题")

    drawing = result.drawing or {}
    if drawing:
        if drawing.get("env_error"):
            lines.append(f"画图题       环境问题（{drawing.get('env_error_kind')}），不计分")
        else:
            judge_score = drawing.get("judge_score")
            judge_text = "无独立评委" if judge_score is None else f"评委 {judge_score}/{drawing.get('judge_max', 2)}"
            mark = "通过" if drawing.get("passed") else "未通过"
            lines.append(f"画图题       {mark}（{judge_text}；{drawing.get('program_detail', '')}）")

    latency_line = f"平均延迟     {result.latency_sec:.1f}s"
    if baseline is not None and baseline.mean_latency_sec > 0:
        latency_line += f"   基线 {baseline.mean_latency_sec:.1f}s"
    lines.append(latency_line)

    if baseline is not None and baseline.mean_output_chars > 0:
        delta_pct = (result.output_chars - baseline.mean_output_chars) / baseline.mean_output_chars * 100.0
        lines.append(f"输出长度     {delta_pct:+.0f}%（本次均 {result.output_chars:.0f} 字）")
    else:
        lines.append(f"输出长度     本次均 {result.output_chars:.0f} 字")

    extras = [f"拒答 {result.refusals} 题", f"格式错 {result.format_errors} 题"]
    if result.env_error_records:
        kinds: dict[str, int] = {}
        for rec in result.env_error_records:
            kinds[str(rec["kind"])] = kinds.get(str(rec["kind"]), 0) + 1
        extras.append("环境错误 " + ", ".join(f"{k}×{v}" for k, v in kinds.items()) + "（不计分）")
    lines.append("附带指标     " + "   ".join(extras))

    lines.append(f"结论         {verdict.verdict}")
    for reason in verdict.reasons:
        lines.append(f"           - {reason}")
    return "\n".join(lines)


def quick_summary_json(result: QuickResult, verdict: Verdict) -> str:
    """把 quick 结果转成一小段 JSON（方便脚本或自动化读）。"""
    return json.dumps(
        {
            "model": result.model_alias,
            "channel": result.channel,
            "score": round(result.score, 4),
            "correct": result.correct,
            "total": result.total,
            "latency_sec": round(result.latency_sec, 3),
            "avg_output_chars": round(result.output_chars, 1),
            "avg_reasoning_chars": round(result.reasoning_chars, 1),
            "refusals": result.refusals,
            "format_errors": result.format_errors,
            "env_errors": len(result.env_error_records),
            "drawing": result.drawing,
            "verdict": verdict.verdict,
            "sigma": verdict.sigma,
            "reasons": verdict.reasons,
        },
        ensure_ascii=False,
        indent=2,
    )