"""公开层测评模块：基于 groq/openbench 与 inspect-ai 运行非饱和公共基准，抽样控制在 1 小时内完成。"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import httpx

# openbench._registry 导入时会连带加载 tau_bench，若未设 TAU2_DATA_DIR 会触发 git clone 阻塞。
# 在导入 openbench / inspect_ai 前指向现有临时目录，可彻底避免无关数据集拉取。
os.environ.setdefault("TAU2_DATA_DIR", tempfile.gettempdir())

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig, _model
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import TaskState, generate, system_message

from benchmine.config import ModelConfig
from benchmine.net import ensure_local_bypass, is_local_url
from benchmine.scoring import (
    NO_OUTPUT,
    SAMPLE_LIMIT,
    TIMEOUT,
    TOOL_FAILURE,
    classify_env_error,
    env_error_kinds as _env_error_kinds,
)

logger = logging.getLogger(__name__)

# 公开层的单题时限（秒）：一轮请求最多跑多久。
# 为什么是 900：本地推理服务上思考型模型一道难题就要跑几分钟，以前 150 秒直接把
# 一大批题掐成空输出、再被当成答错（见 runs/inspect_logs 里的首轮对比）。
# 补跑时：单次请求超时比单题时限多留的秒数；类目时限在最坏耗时之外多留的秒数（判分等）
RETRY_REQUEST_MARGIN_SEC = 60
RETRY_DEADLINE_MARGIN_SEC = 600

# 单类时限在 configs/benchmarks.yaml 的 category_timeout_sec，命令行 --category-timeout-min 可临时改。
DEFAULT_REQUEST_TIMEOUT_SEC = 900

# 公开层默认输出额度：思考型模型的思考过程要把额度吃完，4096 时正文只写了个开头就被截断
# （实测有样本的思考就用了 4071/4096 token），所以放宽到这里，与 models.yaml 的模型额度对齐。
DEFAULT_PUBLIC_MAX_TOKENS = 16384

# 有效题太少就不出结论：至少测到几道题、至少占到抽题数的多大比例。
# 例子：LiveCodeBench 抽 10 道、7 道超时，只剩 3 道——这 3 道的高低完全是噪声。
DEFAULT_MIN_GRADED_SAMPLES = 3
DEFAULT_MIN_GRADED_RATIO = 0.5


def _too_few_samples(graded: int, total: int, min_samples: int, min_ratio: float) -> bool:
    """有效题是不是太少，少到不能拿来比模型高低。"""
    if graded <= 0:
        return False  # 一道没测到时走「没测到成绩」分支，不重复报「无结论」
    if graded < max(int(min_samples), 1):
        return True
    return total > 0 and (graded / total) < float(min_ratio)


def _no_conclusion_reason(graded: int, total: int, min_samples: int, min_ratio: float) -> str:
    """给「无结论」写一句人能看懂的原因（够用就是空字符串）。"""
    if not _too_few_samples(graded, total, min_samples, min_ratio):
        return ""
    return (
        f"只测到 {graded}/{total} 道题（低于最少 {min_samples} 道或 {min_ratio:.0%} 的有效题比例），"
        f"样本太少不下结论；其余是超时/空输出等环境错误，重跑可补上"
    )


_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


# ==============================================================================
# LiveCodeBench 自定义 inspect-ai 任务与沙盒判分器：尽量使用最新月份竞赛题
# ==============================================================================


def _extract_python_code(completion: str) -> str:
    """从模型回复中提取最后一个 Python 代码块；若无代码块则原样返回。"""
    blocks = _PYTHON_FENCE_RE.findall(completion)
    if blocks:
        return blocks[-1].strip()
    return completion.strip()


def _decode_lcb_cases(raw_cases: Any) -> list[dict[str, Any]]:
    """兼容 LiveCodeBench 的明文 JSON 与 zlib+base64+pickle 压缩测试用例。"""
    if not raw_cases:
        return []
    if isinstance(raw_cases, list):
        return raw_cases
    if isinstance(raw_cases, str):
        text = raw_cases.strip()
        if text.startswith("["):
            return list(json.loads(text))
        raw_bytes = zlib.decompress(base64.b64decode(text.encode("ascii")))
        try:
            return list(json.loads(raw_bytes.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return list(pickle.loads(raw_bytes))  # noqa: S301 - 官方数据集标准序列化格式
    return []


def _run_lcb_test_case(code: str, case: dict[str, Any], fn_name: str | None, timeout_sec: int) -> bool:
    """在独立 Python 子进程中执行单条 LiveCodeBench 测试用例（stdin 或函数调用）。"""
    case_type = str(case.get("testtype") or ("functional" if fn_name else "stdin"))
    expected = case.get("output")
    if case_type == "functional" and fn_name:
        args_raw = case.get("input", "[]")
        harness = (
            f"{code}\n\n"
            "import json, sys\n"
            f"_args = [json.loads(line) for line in {args_raw!r}.splitlines() if line.strip()]\n"
            f"_expected = json.loads({str(expected)!r})\n"
            "_sol = Solution() if 'Solution' in globals() else None\n"
            f"_fn = getattr(_sol, {fn_name!r}) if _sol is not None else globals()[{fn_name!r}]\n"
            "_got = _fn(*_args)\n"
            "sys.exit(0 if _got == _expected else 1)\n"
        )
        stdin_text = ""
    else:
        harness = code
        stdin_text = str(case.get("input") or "")

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "solution.py"
        script_path.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                input=stdin_text,
                capture_output=True,
                text=True,
                # 模型打印乱码字节时用占位符顶替；解码崩了会被误归为超时、从分母剔除
                errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False

    if proc.returncode != 0:
        return False
    if case_type == "functional" and fn_name:
        return True
    actual_lines = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
    exp_lines = [ln.rstrip() for ln in str(expected or "").strip().splitlines()]
    return actual_lines == exp_lines


@scorer(metrics=[accuracy()])
def livecodebench_scorer(timeout_sec: int = 10) -> Scorer:
    """LiveCodeBench inspect-ai 判分器：全部测试用例通过得 1.0，否则 0.0。"""

    async def score(state: TaskState, target: Target) -> Score:
        code = _extract_python_code(state.output.completion)
        if not code:
            return Score(value=0.0, explanation="空代码输出")
        cases = list(state.metadata.get("test_cases") or [])
        fn_name = state.metadata.get("fn_name")
        if not cases:
            return Score(value=0.0, explanation="题目缺少测试用例")

        for idx, case in enumerate(cases):
            if not _run_lcb_test_case(code, case, fn_name, timeout_sec):
                return Score(value=0.0, explanation=f"第 {idx + 1}/{len(cases)} 条用例未通过")
        return Score(value=1.0, explanation=f"全部 {len(cases)} 条用例通过")

    return score


def _contest_cutoff(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> str:
    """近 N 天窗口的截止日期，以数据集里最新的比赛日为锚。

    公开快照不会每天更新；拿墙钟时间去减 90 天会得到空集，然后悄悄退回老题。
    所以以数据集最新一场比赛为准往前推 N 天，`min_contest_date` 仍是最早可取地板。
    """
    from datetime import date, timedelta

    floor = str(cfg.get("min_contest_date", "2024-11-01"))
    window = cfg.get("window_days")
    if not window:
        return floor
    dates = sorted(
        str(r.get("contest_date", ""))[:10]
        for r in rows
        if len(str(r.get("contest_date", ""))) >= 10
    )
    try:
        anchor = date.fromisoformat(dates[-1]) if dates else date.today()
        rolling = (anchor - timedelta(days=int(window))).isoformat()
    except ValueError:
        return floor
    return max(floor, rolling)


def build_livecodebench_task(cfg: dict[str, Any]) -> Task:
    """从 HuggingFace livecodebench/code_generation_lite 构建最新月份竞赛编程任务。

    为什么直接下载 test6.jsonl：datasets 5.x 移除了加载脚本支持，直接用 hf_hub_download
    读官方 test6.jsonl 既绕过脚本限制，又能按 contest_date 精确抽取最新月份题目。
    """
    filename = str(cfg.get("file", "test6.jsonl"))
    limit = int(cfg.get("limit", 16))
    min_date = str(cfg.get("min_contest_date", "2024-11-01"))
    exec_timeout = int(cfg.get("exec_timeout_sec", 10))
    preferred_ids = {str(x) for x in (cfg.get("preferred_question_ids") or ())}

    cached_file = Path.home() / ".cache" / "benchmine" / "livecodebench" / filename
    if cached_file.is_file() and cached_file.stat().st_size > 1_000_000:
        jsonl_path = cached_file
    else:
        jsonl_path = Path(hf_hub_download("livecodebench/code_generation_lite", filename, repo_type="dataset"))
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    min_date = _contest_cutoff(rows, cfg)
    recent = [r for r in rows if str(r.get("contest_date", ""))[:10] >= min_date]
    pool = recent if len(recent) >= limit else rows
    # 新题仍按比赛日期从新到旧排；有历史区分度的题用稳定排序提到最前面。
    pool = sorted(pool, key=lambda r: str(r.get("contest_date", "")), reverse=True)
    if preferred_ids:
        pool = sorted(pool, key=lambda r: 0 if str(r.get("question_id") or "") in preferred_ids else 1)
    # 按难度（easy / medium / hard）分层抽最新题目，避免全部落入极难竞赛题导致全部超时
    buckets: dict[str, list[dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    other: list[dict[str, Any]] = []
    for row in sorted(pool, key=lambda r: str(r.get("contest_date", "")), reverse=True):
        diff = str(row.get("difficulty") or "").lower()
        if diff in buckets:
            buckets[diff].append(row)
        else:
            other.append(row)

    selected_rows: list[dict[str, Any]] = []
    quotas = {
        "easy": max(1, (limit * 4) // 10),
        "medium": max(1, (limit * 4) // 10),
        "hard": max(1, limit - 2 * max(1, (limit * 4) // 10)),
    }
    for diff in ("easy", "medium", "hard"):
        selected_rows.extend(buckets[diff][: quotas[diff]])
    if len(selected_rows) < limit:
        seen_ids = {r.get("question_id") for r in selected_rows}
        for row in [*buckets["medium"], *buckets["easy"], *buckets["hard"], *other]:
            if row.get("question_id") not in seen_ids:
                selected_rows.append(row)
                seen_ids.add(row.get("question_id"))
            if len(selected_rows) >= limit:
                break

    samples: list[Sample] = []
    for rec in selected_rows[:limit]:
        meta_raw = rec.get("metadata") or {}
        if isinstance(meta_raw, str):
            try:
                meta_raw = json.loads(meta_raw)
            except json.JSONDecodeError:
                meta_raw = {}
        fn_name = meta_raw.get("func_name") if isinstance(meta_raw, dict) else None
        cases = _decode_lcb_cases(rec.get("public_test_cases"))
        if not cases:
            cases = _decode_lcb_cases(rec.get("private_test_cases"))[:8]

        starter = str(rec.get("starter_code") or "").strip()
        starter_block = f"\n\nStarter code:\n```python\n{starter}\n```" if starter else ""
        io_note = (
            f"Implement the requested method inside `class Solution` (`{fn_name}`)."
            if fn_name
            else "Read from standard input and write the answer to standard output."
        )
        prompt = (
            f"Solve the following Python programming problem ({rec.get('contest_date', '')[:10]}).\n"
            f"{io_note}\nOutput only one complete ```python``` code block.\n\n"
            f"{rec.get('question_content', '')}{starter_block}"
        )
        samples.append(
            Sample(
                id=str(rec.get("question_id") or len(samples)),
                input=prompt,
                target="",
                metadata={"test_cases": cases, "fn_name": fn_name},
            )
        )

    return Task(
        dataset=MemoryDataset(samples),
        solver=[generate()],
        scorer=livecodebench_scorer(timeout_sec=exec_timeout),
        name="livecodebench",
        config=GenerateConfig(temperature=0.0, max_tokens=int(cfg.get("max_tokens", DEFAULT_PUBLIC_MAX_TOKENS))),
    )


# ==============================================================================
# C-Eval 与 GraphWalks 任务构造：复用 openbench 的官方解析器与判分器
# ==============================================================================


@scorer(metrics=[accuracy()])
def ceval_mcq_scorer() -> Scorer:
    """C-Eval 选择题判分器：提取 ANSWER: X 或末尾孤立选项字母并与标准答案比对。"""

    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion.strip()
        m = re.search(r"ANSWER\s*[:：]\s*([A-D])\b", text, re.IGNORECASE)
        if not m:
            matches = re.findall(r"\b([A-D])\b", text)
            pred = matches[-1].upper() if matches else ""
        else:
            pred = m.group(1).upper()
        expected = target.text.strip().upper()
        return Score(value=1.0 if pred == expected else 0.0, answer=pred)

    return score


def build_ceval_task(cfg: dict[str, Any]) -> Task:
    """构建抽样后的 C-Eval / C-Eval Hard 中文综合测评任务。

    C-Eval Hard 不是另一套数据：官方做法是从 C-Eval 里挑 8 门数理化难题（见配置文件），
    题目仍从 ceval/ceval-exam 取，不在仓库里转存，授权按官方 LICENSE-DATA（CC BY-NC-SA 4.0）。
    """
    from openbench.utils.text import MULTIPLE_CHOICE_PROMPT_TEMPLATE

    subjects = list(cfg.get("subjects") or ["computer_network", "chinese_language_and_literature"])
    per_sub = int(cfg.get("limit_per_subject", 3))
    preferred_ids = {str(x) for x in (cfg.get("preferred_question_ids") or ())}
    samples: list[Sample] = []

    for sub in subjects:
        # 要按历史题号挑有区分度的题，不能只取 val 的前几道：先把整科取回来，再按题号排序挑选。
        ds = load_dataset("ceval/ceval-exam", sub, split="val")
        candidates: list[Sample] = []
        for idx, rec in enumerate(ds):
            prompt = MULTIPLE_CHOICE_PROMPT_TEMPLATE.format(
                prompt=rec["question"],
                option_a=rec["A"],
                option_b=rec["B"],
                option_c=rec["C"],
                option_d=rec["D"],
            )
            candidates.append(
                Sample(
                    id=f"{sub}_{idx}",
                    input=prompt,
                    target=str(rec["answer"]).strip().upper(),
                )
            )
        ordered = sorted(
            candidates,
            key=lambda s: (0 if str(s.id) in preferred_ids else 1, str(s.id)),
        )
        samples.extend(ordered[:per_sub])

    return Task(
        dataset=MemoryDataset(samples),
        solver=[
            system_message("你是一位严谨的中文考试答题助手，请直接分析并按 `ANSWER: X` 格式给出唯一正确选项字母。"),
            generate(),
        ],
        scorer=ceval_mcq_scorer(),
        name="ceval",
        config=GenerateConfig(temperature=0.0, max_tokens=int(cfg.get("max_tokens", DEFAULT_PUBLIC_MAX_TOKENS))),
    )


def build_graphwalks_task(cfg: dict[str, Any]) -> Task:
    """只拉取 128k 及以下分片运行 openbench GraphWalks 长上下文任务，并按上下文长度区间抽样。"""
    from openbench.datasets.graphwalks import record_to_sample
    from openbench.scorers.graphwalks import graphwalks_scorer

    min_ctx = int(cfg.get("min_context_size", 8000))
    max_ctx = int(cfg.get("max_context_size", 32768))
    limit = int(cfg.get("limit", 8))
    parquet_path = hf_hub_download("openai/graphwalks", "graphwalks_128k_and_shorter.parquet", repo_type="dataset")
    hf_ds = load_dataset("parquet", data_files=parquet_path, split="train")
    mapper = record_to_sample(allowed=None, max_context_size=max_ctx)

    samples: list[Sample] = []
    for idx, rec in enumerate(hf_ds):
        mapped = mapper(rec)
        if isinstance(mapped, Sample):
            tok_cnt = int((mapped.metadata or {}).get("raw_input_tok_cnt") or 0)
            if tok_cnt < min_ctx:
                continue
            mapped.id = mapped.id or f"gw_{idx}"
            samples.append(mapped)
            if len(samples) >= limit:
                break

    return Task(
        dataset=MemoryDataset(samples),
        solver=[generate()],
        scorer=graphwalks_scorer(),
        name="graphwalks",
        config=GenerateConfig(temperature=0.0, top_p=1.0, max_tokens=int(cfg.get("max_tokens", DEFAULT_PUBLIC_MAX_TOKENS))),
    )


# ==============================================================================
# 统一执行入口：构造 Task -> 注入思考参数与 httpx 超时客户端 -> 提取统一指标
# ==============================================================================


def _build_public_task(
    suite_id: str,
    suite_cfg: dict[str, Any],
    judge_cfg: ModelConfig | None = None,
    model_cfg: ModelConfig | None = None,
) -> tuple[Task, int | None]:
    """按套件名构建 inspect-ai Task 及抽样数 limit。

    judge_cfg 只有需要评委的套件（WritingBench）用得上；model_cfg 是给评委独立性校验用的。
    preferred_question_ids 来自本地 runs/*.json 的区分度筛选；对按 limit 截断的套件，
    把有区分度的题排到数据集前面，让 inspect-ai 的 limit 优先抽到它们。
    """

    def _prefer(task: Task) -> Task:
        preferred = {str(x) for x in (suite_cfg.get("preferred_question_ids") or ())}
        if not preferred:
            return task
        try:
            samples = list(task.dataset)
        except Exception:  # noqa: BLE001 - 题号只是优化项，读不到就按原顺序跑
            return task
        ordered = sorted(samples, key=lambda s: (0 if str(getattr(s, "id", "")) in preferred else 1, str(getattr(s, "id", ""))))
        task.dataset = MemoryDataset(ordered)
        return task

    if suite_id == "gpqa_diamond":
        from openbench.evals.gpqa_diamond import gpqa_diamond

        task = gpqa_diamond()
        # epochs 由 run_public_suite 统一按「计划里的重复次数」设置，这里不再各管一段
        return _prefer(task), int(suite_cfg.get("limit", 20))

    if suite_id == "ifeval":
        from openbench.evals.ifeval import ifeval

        from benchmine.public_banks import ensure_nltk_data, guard_task_scorers

        # IFEval 的分句/词性检查要用 nltk 数据（punkt 等）：先把数据备好。
        # 万一还是缺（离线机器下载失败），guard_task_scorers 把判分器崩溃转成
        # harness_error/tool_failure 环境错误、不进分母——不能像以前那样算模型答错。
        ensure_nltk_data()
        from openbench.metrics.ifeval import ifeval_metrics

        task = ifeval()
        guard_task_scorers(task, [ifeval_metrics()], "IFEval")
        return _prefer(task), int(suite_cfg.get("limit", 25))

    if suite_id == "ifbench":
        from benchmine.public_banks import build_ifbench_task

        # 题数在 build_ifbench_task 里按固定种子抽好了，这里不再让 inspect-ai 截断
        return build_ifbench_task(suite_cfg), None

    if suite_id == "ifevalcode":
        from benchmine.public_banks import build_ifevalcode_task

        return build_ifevalcode_task(suite_cfg), None

    if suite_id == "writingbench_zh":
        from benchmine.public_banks import build_writingbench_task

        return build_writingbench_task(suite_cfg, judge_cfg, model_cfg), None

    if suite_id == "graphwalks":
        return _prefer(build_graphwalks_task(suite_cfg)), int(suite_cfg.get("limit", 12))

    if suite_id in ("ceval", "ceval_hard"):
        return build_ceval_task(suite_cfg), None

    if suite_id == "livecodebench":
        return build_livecodebench_task(suite_cfg), None

    raise ValueError(f"未知公开测评套件: {suite_id}")


# inspect-ai 给「被框架掐断」的样本打的标记（EvalSampleLimit.type）：
# 时间/工作时长/上下文超限都是「没跑完」，归超时；消息数、token 预算是另一类框架限制。
_LIMIT_KIND_BY_TYPE = {"time": TIMEOUT, "working": TIMEOUT, "context": TIMEOUT}

# 撞输出上限的停止原因（output.stop_reason / finish_reason，各家叫法不齐）。
# 这类回答没写完：不记答错、不进分母，成绩单里单列「被截断」。答对的截断回答也一起剔，口径对称。
_TRUNCATION_STOP_REASONS = frozenset({"length", "max_tokens", "model_length", "token_limit"})


def _attr(obj: Any, name: str) -> Any:
    """同时兼容 inspect-ai 的对象属性与从日志 JSON 还原出来的字典。"""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _sample_limit_kind(sample: Any) -> str | None:
    """样本被 inspect-ai 的时限/预算掐断时返回环境错误类型，否则 None。

    为什么必须看这个：单题跑满 time_limit 时 inspect-ai 不报错，只把这一题掐掉，
    sample.limit 里留下 {type: 'time', limit: 150.0}，输出是空字符串，Judge 照样给 0 分。
    旧版本只看 sample.error，于是「超时」被当成了「答错」。
    """
    limit = _attr(sample, "limit")
    if limit is None:
        return None
    limit_type = str(_attr(limit, "type") or "")
    return _LIMIT_KIND_BY_TYPE.get(limit_type, SAMPLE_LIMIT)


def _sample_has_output(sample: Any) -> bool:
    """样本有没有真的吐出内容（completion 有字才算有输出）。"""
    completion = _attr(_attr(sample, "output"), "completion")
    if completion is None:
        return False
    return bool(str(completion).strip())


def _err_value(err: Any) -> Any:
    """从 inspect-ai 的 error 对象或日志字典里取出真正报错的那段文字。"""
    return err.get("value") if isinstance(err, dict) else _attr(err, "value")


def _sample_stop_reason(sample: Any) -> str:
    """样本的停止原因（统一成小写、去空格的写法，各家网关叫法不齐）。"""
    raw = _attr(_attr(sample, "output"), "stop_reason")
    if raw is None:
        raw = _attr(sample, "stop_reason")
    return str(raw or "").strip().lower().replace("-", "_")


def _is_truncated(sample: Any) -> bool:
    """这个回答是不是撞了输出上限、没写完。"""
    return _sample_stop_reason(sample) in _TRUNCATION_STOP_REASONS


def _truncated_samples(log: Any, skip_indexes: set[int]) -> list[tuple[int, dict[str, Any]]]:
    """挑出被截断的样本，返回 (样本下标, 记录)。

    skip_indexes 是已经另有归类的样本（环境错误、补跑仍超时记 0），不重复列。
    """
    return [
        (
            idx,
            {
                "task_id": _task_id(sample),
                "repeat": int(_attr(sample, "epoch") or 1),
                "stop_reason": _sample_stop_reason(sample),
            },
        )
        for idx, sample in enumerate(log.samples or [])
        if idx not in skip_indexes and _attr(sample, "error") is None and _is_truncated(sample)
    ]


def _task_id(sample: Any) -> str:
    """样本对应的题号（一道题重复跑几次时，题号相同）。"""
    return str(_attr(sample, "id") or "").strip()


def _score_value_to_float(value: Any) -> float | None:
    """把判分器给的分值换算成浮点；认不出的返回 None（绝不悄悄记 0）。

    换算口径跟 inspect-ai 的 value_to_float 一致：数字原样；字母分 C=1、P=0.5、
    I=0、N=0；yes/true/no/false 与纯数字字符串同口径。
    但 inspect 对认不出的值是「告警后记 0」，这里不能：GPQA 的逐题分是字母
    "C"/"I"，旧代码 float("C") 失败就当 0 分，整个类目被报成 0.000。
    认不出的值（字典、列表、怪字符串）是判分这一环坏了，由 _classify_sample
    记成 tool_failure 环境错误、不进分母。
    """
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        raw = value.strip()
        upper = raw.upper()
        if upper in ("C", "CORRECT"):
            return 1.0
        if upper in ("P", "PARTIAL"):
            return 0.5
        if upper in ("I", "INCORRECT", "N", "NOANSWER"):
            return 0.0
        if raw.lower() in ("yes", "true"):
            return 1.0
        if raw.lower() in ("no", "false"):
            return 0.0
        try:
            return float(raw)
        except ValueError:
            return None
    return None


def _sample_score_value(sample: Any) -> float | None:
    """样本身上挂着的分（没评上分或分值读不懂返回 None）。"""
    scores = _attr(sample, "scores") or {}
    if not scores:
        return None
    value = None
    for score_obj in scores.values():
        value = score_obj.get("value") if isinstance(score_obj, dict) else _attr(score_obj, "value")
        break
    return _score_value_to_float(value)


def _count_questions(samples: list[Any], drop_indexes: set[int]) -> tuple[int, int]:
    """按题号去重地数「抽了几道题、有效几道题」，返回 (总题数, 有效题数)。

    为什么要去重：repeats > 1 时一道题会跑成好几条样本，按样本数算的话
    1 道题跑 3 次就能冒充「测到 3 道题」，越过 min_graded_samples 拿到结论。
    拿不到题号的样本（老日志）只能按样本数算，宁可多算也不能把题数算没。
    """
    total_ids: set[str] = set()
    graded_ids: set[str] = set()
    anonymous_total = 0
    anonymous_graded = 0
    for idx, sample in enumerate(samples):
        task_id = _task_id(sample)
        if task_id:
            total_ids.add(task_id)
            if idx not in drop_indexes:
                graded_ids.add(task_id)
        else:
            anonymous_total += 1
            if idx not in drop_indexes:
                anonymous_graded += 1
    return len(total_ids) + anonymous_total, len(graded_ids) + anonymous_graded


def _classify_sample(sample: Any) -> tuple[str | None, str]:
    """判断一个样本是不是「环境原因没测成」，返回 (类型, 说明)；模型真答错时返回 (None, "")。

    三种「没测成」：报错（限流/超时/连不上/5xx）、被框架掐断（时限等）、回来但一个字都没有。
    已经带非环境错误的样本不在此列：那是真出错，仍计入 errors。
    撞输出上限的回答不归在这里（见 _truncated_samples，单独列）；
    被内容策略拦下的空回复是模型自己的问题，仍算答错。
    """
    err = _attr(sample, "error")
    if err is not None:
        kind = classify_env_error(_err_value(err)) or classify_env_error(err)
        if kind is None:
            return None, ""
        return kind, str(_err_value(err) or err)[:500]

    # 分值读不懂（字典、怪字符串）是判分这一环坏了：记 tool_failure 环境错误，
    # 绝不悄悄记 0 分（GPQA 的 C/I 就是因为 float() 失败被当 0，整类报成 0.000）
    for score_obj in (_attr(sample, "scores") or {}).values():
        raw = score_obj.get("value") if isinstance(score_obj, dict) else _attr(score_obj, "value")
        if raw is not None and _score_value_to_float(raw) is None:
            return TOOL_FAILURE, f"harness_error: 判分器给的分值读不懂：{str(raw)[:200]}"

    limit_kind = _sample_limit_kind(sample)
    if limit_kind is not None:
        limit = _attr(sample, "limit")
        limit_type = str(_attr(limit, "type") or "?")
        limit_value = _attr(limit, "limit")
        return limit_kind, f"单题被框架掐断（限制类型 {limit_type}，额度 {limit_value}），模型没答完"

    if not _sample_has_output(sample):
        if _is_truncated(sample) or _sample_stop_reason(sample) == "content_filter":
            return None, ""
        return NO_OUTPUT, "请求没有返回任何内容（空输出），当成没测成而不是答错"
    return None, ""


def _sample_env_errors(log: Any, *, skip_indexes: set[int] | None = None) -> list[tuple[int, dict[str, Any]]]:
    """从 inspect-ai 日志里挑出「环境原因没跑成」的样本，返回 (样本下标, 记录) 列表。

    给不懂代码的人看：这些样本不是模型答错，是网络、网关或时限把它们掐了，
    要单独列出来（可以之后重跑），也不能算进分数的分母里拉低成绩。
    skip_indexes 里的样本不参与判定（补跑仍超时的题按新规则算没做出来、进分母记 0）。
    """
    found: list[tuple[int, dict[str, Any]]] = []
    for idx, sample in enumerate(log.samples or []):
        if skip_indexes and idx in skip_indexes:
            continue
        kind, detail = _classify_sample(sample)
        if kind is None:
            continue
        found.append(
            (
                idx,
                {
                    "task_id": str(_attr(sample, "id") or ""),
                    "title": "",
                    "repeat": int(_attr(sample, "epoch") or 1),
                    "kind": kind,
                    "detail": detail[:500],
                },
            )
        )
    return found


def _preferred_metric_keys(suite_id: str) -> tuple[str, ...]:
    """各类目想要的主指标名（判分时优先挑同名的分项指标）。"""
    return {
        "ifeval": ("strict_prompt_accuracy", "loose_prompt_accuracy", "strict_instruction_accuracy"),
        "ifbench": ("strict_prompt_accuracy", "loose_prompt_accuracy", "strict_instruction_accuracy"),
        "gpqa_diamond": ("accuracy",),
        "ceval": ("accuracy",),
        "livecodebench": ("accuracy",),
        "ifevalcode": ("accuracy",),
        "writingbench_zh": ("mean", "score", "accuracy"),
        "graphwalks": ("f1", "accuracy", "mean"),
    }.get(suite_id, ("accuracy",))


def _score_key(log: Any, suite_id: str, samples: list[Any]) -> str | None:
    """挑出一个判分器的键名：先试跟主指标同名的，再问日志里的官方判分器名字，最后取出现最多的。"""
    preferred = _preferred_metric_keys(suite_id)
    key_counts: dict[str, int] = {}
    for sample in samples:
        for key in (_attr(sample, "scores") or {}):
            key_counts[str(key)] = key_counts.get(str(key), 0) + 1
    if not key_counts:
        return None
    chosen = next((k for k in preferred if k in key_counts), None)
    if chosen is None:
        for sc in (getattr(log.results, "scores", None) or []):
            scorer_name = str(_attr(sc, "scorer") or _attr(sc, "name") or "")
            if scorer_name in key_counts:
                chosen = scorer_name
                break
    if chosen is None:
        chosen = max(sorted(key_counts), key=lambda k: key_counts[k])
    return chosen


def _sample_value(sample: Any, chosen: str | None) -> float | None:
    """取一个样本在指定判分器下的分（没分或分值读不懂返回 None）。"""
    scores = _attr(sample, "scores") or {}
    if not scores:
        return None
    score_obj = scores.get(chosen) if chosen in scores else next(iter(scores.values()))
    value = score_obj.get("value") if isinstance(score_obj, dict) else _attr(score_obj, "value")
    return _score_value_to_float(value)


def _question_scores(log: Any, suite_id: str, env_indexes: set[int]) -> dict[str, float] | None:
    """按题号归拢每道题的得分（同题重复先题内平均）；拿不到题号或没有效题时返回 None。

    暴露逐题分有两个用处：跨模型比较只算大家都判过分的同一批题，
    以及成绩单里把「做对 X / 判分 Y」写清楚。
    """
    samples = list(log.samples or [])
    if not any(_task_id(s) for s in samples):
        return None
    valid = [(idx, s) for idx, s in enumerate(samples) if idx not in env_indexes]
    if not valid:
        return None
    chosen = _score_key(log, suite_id, [s for _, s in valid])
    if chosen is None:
        return None
    per_question: dict[str, list[float]] = {}
    for idx, sample in valid:
        task_id = _task_id(sample) or f"#anon{idx}"
        value = _sample_value(sample, chosen)
        per_question.setdefault(task_id, []).append(value if value is not None else 0.0)
    return {tid: sum(vals) / len(vals) for tid, vals in per_question.items()}


def _score_by_question(log: Any, suite_id: str, env_indexes: set[int]) -> float | None:
    """一道题一票：先在一道题内部求平均，再跨题平均（和个人层 category_score 同口径）。

    为什么要先按题平均：一道题重复跑 3 次、其中 2 次被超时掐掉时，按样本平均会让这道题
    只剩 1/3 权重，等于「超时的题自动降权」；先按题平均才能保证一道题就是一票，
    跟「题数按题号去重」是同一个口径。拿不到题号或一道有效题都没有时返回 None。
    """
    per_question = _question_scores(log, suite_id, env_indexes)
    if not per_question:
        return None
    values = list(per_question.values())
    return sum(values) / len(values)


def _score_from_valid_samples(log: Any, suite_id: str, env_indexes: set[int]) -> float | None:
    """逐样本重算分数：把环境错误的样本同时从分子和分母里抽走。

    为什么不能只改分母：inspect-ai 把超时样本也算「评上分了」（Judge 对着空输出给 0 分），
    光调分母改不了分子里那几个 0，分数依旧被拉低。这里直接拿逐样本的分重新平均：
      分数 = （有效样本的分之和）/ （有效样本数），没评上分的有效样本当 0 分。
    一个有效样本都没有时返回 None（没测成），不返回 0。
    拿不到题号的老日志只能走这条；有题号时走 _score_by_question。
    """
    samples = list(log.samples or [])
    valid = [s for idx, s in enumerate(samples) if idx not in env_indexes]
    if not valid:
        return None
    chosen = _score_key(log, suite_id, valid)
    if chosen is None:
        return None
    total = 0.0
    for sample in valid:
        value = _sample_value(sample, chosen)
        total += value if value is not None else 0.0
    return total / max(len(valid), 1)


def _extract_primary_score(log: Any, suite_id: str, env_indexes: set[int] | None = None) -> tuple[float, dict[str, float]]:
    """从 inspect_ai EvalLog 提取主分数（0~1）与全部分项指标。

    算分规则（重要）：
      分数只在「真正测到的题」里算：超时、空输出、限流这些环境错误样本同时从分子分母抽走，
      所以模型真答错照样扣分，但因为超时 / 429 / 连不上没跑成的题不会被当成答错。
      一道题重复跑时先题内平均再跨题平均，一道题就是一票（和个人层同口径）。
      日志里没有逐样本分数时（老日志）退回旧做法：原始 accuracy × (评上分样本 / 应计样本)。
    """
    all_metrics: dict[str, float] = {}
    if not log.results or not log.results.scores:
        return 0.0, all_metrics

    samples = list(log.samples or [])
    idxs = env_indexes if env_indexes is not None else {idx for idx, _ in _sample_env_errors(log)}

    for sc in log.results.scores:
        for mname, mobj in (sc.metrics or {}).items():
            if isinstance(mobj.value, (int, float)):
                all_metrics[mname] = float(mobj.value)

    # 首选：一道题一票（同一题号先题内平均再跨题平均），超时/空输出的题既不进分子也不进分母
    by_question = _score_by_question(log, suite_id, idxs)
    if by_question is not None:
        return by_question, all_metrics

    # 拿不到题号的老日志：只能按样本平均
    recomputed = _score_from_valid_samples(log, suite_id, idxs)
    if recomputed is not None:
        return recomputed, all_metrics

    # 退路（老日志拿不到可用的逐样本分）：拿总 accuracy 折算到「真正测到的题」上。
    # 不能只乘一个分母比例：被掐断但已经写出半截答案的环境错误样本也会拿到分
    # （比如按消息数 / token 预算掐断），那部分分会留在分子里——从逐样本记录里减掉。
    total_samples = max(int(getattr(log.results, "total_samples", 0) or 0), len(samples))
    scored_samples = int(log.results.scores[0].scored_samples or 0)
    graded_samples = max(total_samples - len(idxs), 1)
    env_score_sum = 0.0
    for idx in sorted(idxs):
        if idx < len(samples):
            env_value = _sample_score_value(samples[idx])
            env_score_sum += env_value if env_value is not None else 0.0

    preferred_keys = _preferred_metric_keys(suite_id)
    accuracy = next((all_metrics[key] for key in preferred_keys if key in all_metrics), None)
    if accuracy is None:
        accuracy = next(iter(all_metrics.values()), 0.0)
    return max(accuracy * scored_samples - env_score_sum, 0.0) / graded_samples, all_metrics


def _sample_ids(task: Task) -> list[str]:
    """这次真正发出去的题号（各模型抽到的是不是同一批题，看这里）。"""
    try:
        return [str(sample.id) for sample in task.dataset][:200]
    except Exception:  # noqa: BLE001 - 题号只是留个账，取不到不影响判分
        return []


def _metadata_rates(log: Any, env_indexes: set[int]) -> dict[str, float]:
    """从逐样本判分器的 metadata 里汇总子指标（如正确性 / 约束遵循各自的比例）。

    为什么需要：IFEvalCode 一题有两个独立的检查（单测过没过、约束守住没守住），
    只看「两者都对」的比例看不出是代码写错还是没守格式。这里把它们单独平均出来。
    """
    totals: dict[str, list[float]] = {}
    for idx, sample in enumerate(log.samples or []):
        if idx in env_indexes:
            continue
        for score_obj in (_attr(sample, "scores") or {}).values():
            meta = _attr(score_obj, "metadata") or {}
            if not isinstance(meta, dict):
                continue
            for key, value in meta.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    totals.setdefault(str(key), []).append(float(value))
    return {key: round(sum(vals) / len(vals), 4) for key, vals in totals.items() if vals}


def _model_call_diagnostics(sample: Any) -> list[dict[str, Any]]:
    """一次样本里逐个模型请求的耗时、重试次数与原因、已收到的输出量。

    inspect-ai 0.3.125 能给的：每次已完成请求的耗时（output.time / completed 时间戳）、
    重试次数与报错文字（ModelEvent.retries / .error）、输出量（output.usage / completion 长度）。
    **不支持流式**：0.3.125 的 openai/openai-api provider 的 generate() 是一次性非流式请求，
    被拒/挂死那次请求收不到任何半截输出——这里如实留空，不硬造。
    """
    calls: list[dict[str, Any]] = []
    for ev in getattr(sample, "events", None) or []:
        if _attr(ev, "event") != "model":
            continue
        out = _attr(ev, "output")
        usage = _attr(out, "usage") if out is not None else None
        completion = str(_attr(out, "completion") or "") if out is not None else ""
        started = _attr(ev, "timestamp")
        completed = _attr(ev, "completed")
        elapsed = _attr(out, "time") if out is not None else None
        if not elapsed and started and completed:
            try:
                elapsed = (completed - started).total_seconds()
            except TypeError:
                elapsed = None
        calls.append(
            {
                "elapsed_sec": round(float(elapsed or 0.0), 1),
                "retries": int(_attr(ev, "retries") or 0),
                "retry_reason": str(_attr(ev, "error") or "")[:120],
                "output_chars": len(completion),
                "output_tokens": int(_attr(usage, "output_tokens") or 0) if usage is not None else None,
            }
        )
    return calls


def _timeout_diagnostics(sample: Any) -> dict[str, Any]:
    """超时题的取证：每次请求多长、重试几次/为什么、已收到多少输出。

    挑断的那次请求：0.3.125 无流式，收不到半截输出（已收到输出量 = None），
    只能给它的开始时间与被拒时长（从最后一次事件到样本结束）。
    """
    calls = _model_call_diagnostics(sample)
    hung_sec = None
    try:
        total = float(_attr(sample, "total_time") or 0.0)
        last_ts = None
        for ev in getattr(sample, "events", None) or []:
            ts = _attr(ev, "timestamp")
            if ts is not None:
                last_ts = ts
        if last_ts is not None and getattr(last_ts, "timestamp", None) is None:
            # last_ts 是 datetime：用样本总时长减去最后一次事件距样本开始的偏移拿不到，
            # 退一步用 total_time 与已完成请求耗时之和作差，就是挂起时长的下限
            done = sum(c["elapsed_sec"] for c in calls)
            hung_sec = round(max(total - done, 0.0), 1)
    except (TypeError, ValueError):
        hung_sec = None
    return {
        "calls": calls,
        "hung_sec": hung_sec,
        "partial_output": None,
        "partial_output_note": "inspect-ai 0.3.125 不支持流式，挂死那次请求收不到半截输出",
    }


def _is_time_limit_sample(sample: Any) -> bool:
    """这个样本是不是撞了单题时限（sample_time_limit_sec）被拒掉的。"""
    limit = _attr(sample, "limit")
    return limit is not None and str(_attr(limit, "type") or "") == "time"


def _force_zero(sample: Any) -> None:
    """补跑仍超时的题一律记 0，不沿用判分器对空回答给的分。

    有些判分器会给空回答分（GraphWalks 标准答案是空集时得 1.0），所以这里直接改写样本上的分。
    """
    scores = _attr(sample, "scores")
    if not scores:
        sample.scores = {"timeout": Score(value=0.0)}
        return
    for score_obj in scores.values():
        score_obj.value = 0.0
        meta = _attr(score_obj, "metadata") or {}
        for key, value in meta.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                meta[key] = 0.0


def _retry_timed_out_samples(
    task: Task,
    log: Any,
    *,
    run_eval: Any,
    retry_time_limit: int,
    extend_deadline: Callable[[float], None] | None = None,
) -> tuple[list[dict[str, Any]], set[int]]:
    """超时的题放宽时间自动补跑一次（大巫定的新算分规则）。

    补跑完成 -> 用补跑结果计分；补跑仍超时 -> 算没做出来（进分母记 0）、报告单列；
    补跑撞上限流/5xx/连不上 -> 仍是环境错误、不计分。
    返回 (补跑记录列表, 「补跑仍超时」样本在 log.samples 里的下标)。
    """
    samples = list(log.samples or [])
    timed_out = [
        (idx, s)
        for idx, s in enumerate(samples)
        if _is_time_limit_sample(s) and _classify_sample(s)[0] == TIMEOUT
    ]
    if not timed_out:
        return [], set()

    retry_ids = {str(_attr(s, "id") or "") for _, s in timed_out}
    subset = [s for s in task.dataset if str(s.id) in retry_ids]
    # 单次请求超时也要放宽，否则请求在原时限就断了，补跑时限形同虚设。
    # 比单题时限多留一点，保证到点时是「单题时限」先触发。
    base_config = task.config or GenerateConfig()
    request_timeout = max(base_config.timeout or 0, retry_time_limit + RETRY_REQUEST_MARGIN_SEC)
    if extend_deadline is not None:
        # 补跑时间不占类目原有时限：按最坏情况（每题跑满）追加
        slots = max(1, base_config.max_connections or 1)
        rounds = math.ceil(len(subset) * (task.epochs or 1) / slots)
        extend_deadline(rounds * retry_time_limit + RETRY_DEADLINE_MARGIN_SEC)
    retry_task = Task(
        dataset=MemoryDataset(subset),
        solver=task.solver,
        scorer=task.scorer,
        config=base_config.model_copy(update={"timeout": request_timeout}),
        epochs=task.epochs,
        name=task.name,
    )
    try:
        retry_log = run_eval(retry_task, len(subset), retry_time_limit)
    except Exception as exc:  # noqa: BLE001 - 补跑挂了就维持原样（超时题按环境错误不计分）
        logger.error("超时补跑失败：%s", exc, exc_info=True)
        return [], set()

    retry_by_key: dict[tuple[str, int], Any] = {}
    for s in getattr(retry_log, "samples", None) or []:
        retry_by_key[(str(_attr(s, "id") or ""), int(_attr(s, "epoch") or 1))] = s

    records: list[dict[str, Any]] = []
    still_timeout: set[int] = set()
    for idx, original in timed_out:
        key = (str(_attr(original, "id") or ""), int(_attr(original, "epoch") or 1))
        retried = retry_by_key.get(key)
        record = {
            "task_id": key[0],
            "repeat": key[1],
            "first_pass": _timeout_diagnostics(original),
            "retry": None,
            "outcome": "retry_missing",
            "detail": "补跑没拿到这个样本，维持原样（不计分）",
        }
        if retried is not None:
            record["retry"] = _timeout_diagnostics(retried) if _is_time_limit_sample(retried) else {
                "calls": _model_call_diagnostics(retried),
            }
            if _is_time_limit_sample(retried):
                record["outcome"] = "still_timeout"
                record["detail"] = f"放宽到 {retry_time_limit} 秒补跑仍超时，算没做出来（进分母记 0）"
                still_timeout.add(idx)
                _force_zero(retried)
            else:
                kind, detail = _classify_sample(retried)
                if kind is None and _is_truncated(retried):
                    record["outcome"] = "retry_truncated"
                    record["detail"] = "补跑的回答撞输出上限被截断，不计分"
                elif kind is None:
                    record["outcome"] = "recovered"
                    record["detail"] = "补跑完成，按补跑结果计分"
                else:
                    record["outcome"] = "retry_env_error"
                    record["detail"] = f"补跑撞上环境错误（{kind}）：{detail[:120]}"
        records.append(record)
        if retried is not None and record["outcome"] != "retry_missing":
            # 用补跑样本顶替原样本（计分与逐题分都以补跑为准）
            samples[idx] = retried
    log.samples = samples
    return records, still_timeout


def run_public_suite(
    model_cfg: ModelConfig,
    suite_id: str,
    suite_cfg: dict[str, Any],
    *,
    max_connections: int = 1,
    request_timeout_sec: int = DEFAULT_REQUEST_TIMEOUT_SEC,
    repeats: int = 1,
    min_graded_samples: int = DEFAULT_MIN_GRADED_SAMPLES,
    min_graded_ratio: float = DEFAULT_MIN_GRADED_RATIO,
    log_dir: Path,
    judge_cfg: ModelConfig | None = None,
    extend_deadline: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """运行单个公开层套件并返回与个人层对齐的统一成绩结构。

    数据流向：suite_id + ModelConfig -> inspect_ai.eval() -> 提取 score/耗时/errors -> 返回字典。
    repeats 是计划里说的「重复几次」：真的拿它乘 epochs，保证计划与实际跑的一致。
    judge_cfg 是评委模型（只有 WritingBench 这类主观题用得上，其它套件忽略）。
    extend_deadline 用来在超时补跑前给外层的类目时限追加时间。
    """
    display_name = str(suite_cfg.get("display_name", suite_id))
    repeats = max(1, int(repeats))
    # 成绩单里记下真实生效的评委模型（配置里的 judge_model 会盖掉 models.yaml 的 judge）
    judge_model_label = ""
    if suite_id == "writingbench_zh" and judge_cfg is not None:
        judge_model_label = str(suite_cfg.get("judge_model") or judge_cfg.model)
    t0 = time.perf_counter()
    judge_note = ""
    try:
        task, limit = _build_public_task(suite_id, suite_cfg, judge_cfg, model_cfg)
        # 评委与被测模型同厂家/同模型时，build 阶段会挂一句提醒，跟成绩一起记下来
        judge_note = str((getattr(task, "metadata", None) or {}).get("judge_note") or "")
        # 重复次数只有一个真相：这里乘到 epochs 上，跟 plan.py 报的「×N 次」同一个配置来源。
        task.epochs = int(suite_cfg.get("epochs", 1)) * repeats
        # 输出额度用模型配置的 max_tokens；套件自己显式写了才以套件为准
        target_max_tokens = int(suite_cfg.get("max_tokens") or model_cfg.max_tokens)
        base_cfg = task.config or GenerateConfig()
        effective_conn = model_cfg.max_connections if model_cfg.max_connections is not None else max_connections
        # 覆盖 task 自带配置：换上上面定的 max_tokens，并注入 extra_body
        task.config = base_cfg.model_copy(
            update={
                "max_tokens": target_max_tokens,
                "max_connections": effective_conn,
                "max_retries": 3,
                "timeout": int(request_timeout_sec),
                "extra_body": model_cfg.extra_body or None,
            }
        )

        # 用模型别名的环境键喂给 inspect-ai 的 openai-api/<alias>/<model>
        env_key = f"{model_cfg.alias.upper().replace('-', '_')}_API_KEY"
        os.environ[env_key] = model_cfg.resolve_api_key()
        # 本机推理服务（Magpie / oMLX）不能让 httpx 走 http_proxy，否则卡在那儿不动
        if is_local_url(model_cfg.base_url):
            ensure_local_bypass()
        inspect_model = f"openai-api/{model_cfg.alias}/{model_cfg.model}"

        # 清理 inspect_ai 全局模型缓存，确保每次 eval() 使用绑定到当前事件循环的新 httpx 客户端
        _model._models.clear()
        # 显式给四个阶段的超时：连不上、读不回、写不动、连接池排队都有上限，
        # 超时会被 scoring 归为环境错误单列，不会把整轮测评挂死。
        # 注意：这个 AsyncClient 绑在 inspect-ai 自己的事件循环上，同步代码里关不了
        # （close 不存在、aclose 需要那个循环），所以只建不关；真正防卡住靠上面的超时
        # 加 no_proxy 直连本机（见 benchmine/net.py）。
        http_timeout = httpx.Timeout(
            timeout=float(request_timeout_sec),
            connect=min(30.0, float(request_timeout_sec)),
            pool=min(30.0, float(request_timeout_sec)),
        )
        sample_time_limit = int(suite_cfg.get("sample_time_limit_sec", DEFAULT_REQUEST_TIMEOUT_SEC))

        def _run_eval(t: Task, eval_limit: int | None, time_limit: int) -> Any:
            # HTTP 超时跟着任务配置走：补跑任务带的是放宽后的请求超时
            read_timeout = float(getattr(getattr(t, "config", None), "timeout", None) or request_timeout_sec)
            timeout = httpx.Timeout(read_timeout, connect=http_timeout.connect, pool=http_timeout.pool)
            _model._models.clear()
            return inspect_eval(
                t,
                model=inspect_model,
                model_base_url=model_cfg.base_url,
                model_args={"http_client": httpx.AsyncClient(timeout=timeout)},
                limit=eval_limit,
                time_limit=time_limit,
                fail_on_error=False,
                continue_on_fail=True,
                log_dir=str(log_dir),
                display="plain",
            )[0]

        log = _run_eval(task, limit, sample_time_limit)
        # 超时的题放宽时间自动补跑一次（默认两倍，public.timeout_retry_sec 可配）：
        # 补跑完成按补跑结果计分；补跑仍超时算没做出来（进分母记 0）、报告单列；
        # 限流/5xx/连不上/缺依赖仍是环境错误、不计分。
        retry_time_limit = int(
            suite_cfg.get("timeout_retry_sec")
            or sample_time_limit * int(suite_cfg.get("timeout_retry_multiplier", 2))
        )
        try:
            timeout_retries, timeout_failed = _retry_timed_out_samples(
                task,
                log,
                run_eval=_run_eval,
                retry_time_limit=retry_time_limit,
                extend_deadline=extend_deadline,
            )
        except Exception as exc:  # noqa: BLE001 - 补跑这一环坏了就维持原样（超时题按环境错误不计分）
            logger.error("超时补跑异常：%s", exc, exc_info=True)
            timeout_retries, timeout_failed = [], set()
        total_elapsed = time.perf_counter() - t0
        samples = list(log.samples or [])
        sample_times = [float(s.total_time) for s in samples if getattr(s, "total_time", None) is not None]
        # 出错样本分两种：环境原因（限流/超时/连不上/被掐断/空输出）单独列出，模型真答错才计入 errors
        # 补跑仍超时的样本（timeout_failed）不在此列：按新规则进分母记 0
        env_found = _sample_env_errors(log, skip_indexes=timeout_failed)
        env_indexes = {idx for idx, _ in env_found}
        env_records: list[dict[str, Any]] = [
            {"category": suite_id, **rec} for _, rec in env_found
        ]
        # 超时率单独记：首轮超时后补跑成功的不算失败；补跑仍超时的算没做出来，
        # 但只在成绩单的「超时率」里体现，不偷偷并进 env_errors 或总分。
        timeout_count = len(timeout_failed) + sum(
            1 for rec in env_records if rec.get("kind") == TIMEOUT
        )
        timeout_total = max(len(samples), int(getattr(log.results, "total_samples", 0) or 0))
        # 只有「真的报了错、又被归为环境错误」的那部分才能从 errors 里减掉：
        # 被掐断 / 空输出这些样本本来就没有 error，拿全部环境记录去减会减成负数，
        # 把真正出错（比如题目本身坏了）的样本一起吞掉。
        errored_samples = [idx for idx, s in enumerate(samples) if _attr(s, "error") is not None]
        env_errored = sum(1 for idx in errored_samples if idx in env_indexes)
        sample_errors = len(errored_samples) - env_errored
        if log.status != "success" and sample_errors + len(env_records) == 0:
            sample_errors = 1

        # 被截断的回答和环境错误一样不进分子分母，但单独记、单独列
        truncated = _truncated_samples(log, env_indexes | timeout_failed)
        excluded = env_indexes | {idx for idx, _ in truncated}

        score, metrics = _extract_primary_score(log, suite_id, excluded)
        # 逐样本子指标（如 IFEvalCode 的「单测过没」/「约束守住没」）一起报出来，方便看是哪种错
        metrics.update(_metadata_rates(log, excluded))
        # 逐题得分：跨模型比较只算大家都判过分的同一批题时要用
        question_scores = _question_scores(log, suite_id, excluded) or {}
        avg_sec = sum(sample_times) / len(sample_times) if sample_times else total_elapsed / max(len(samples), 1)
        # 题数按题号去重：一道题跑 3 次不能算成 3 道题（否则 1 道题就能凑够「有效题下限」）
        total_questions, graded_count = _count_questions(samples, excluded)
        # 有效题太少就不出结论：3 道题里对 2 道是 67%，拿它比模型高低是在读噪声
        too_few = _too_few_samples(graded_count, total_questions, min_graded_samples, min_graded_ratio)
        measured = graded_count > 0 and not too_few
        return {
            "category": suite_id,
            "layer": "public",
            "display_name": display_name,
            "score": round(score, 4) if score is not None else 0.0,
            "score_measured": measured,
            "task_count": total_questions,
            "graded_task_count": graded_count,
            "sample_ids": _sample_ids(task),
            "question_scores": {k: round(v, 4) for k, v in question_scores.items()},
            "judge_model": judge_model_label,
            "judge_note": judge_note,
            "repeats": repeats,
            # 超时补跑的逐题记录（补跑仍超时的进分母记 0，报告单列）
            "timeout_retries": timeout_retries,
            "truncated_records": [rec for _, rec in truncated],
            "avg_elapsed_sec": round(avg_sec, 3),
            "total_elapsed_sec": round(total_elapsed, 3),
            "errors": max(sample_errors, 0),
            "env_errors": len(env_records),
            "env_error_counts": _env_error_kinds(env_records),
            "env_error_records": env_records,
            "timeout_count": timeout_count,
            "timeout_total": timeout_total,
            "timeout_rate": round(timeout_count / max(timeout_total, 1), 4),
            "insufficient_samples": bool(too_few),
            "no_conclusion_reason": _no_conclusion_reason(
                graded_count, total_questions, min_graded_samples, min_graded_ratio
            ),
            "metrics": {k: round(v, 4) for k, v in metrics.items()},
            "inspect_status": log.status,
        }
    except Exception as exc:  # noqa: BLE001 - 单套件异常不能打断整个模型测评流程
        total_elapsed = time.perf_counter() - t0
        logger.error("公开测评套件失败 suite=%s model=%s err=%s", suite_id, model_cfg.alias, exc, exc_info=True)
        return {
            "category": suite_id,
            "layer": "public",
            "display_name": display_name,
            "score": 0.0,
            "task_count": 0,
            "repeats": repeats,
            "avg_elapsed_sec": round(total_elapsed, 3),
            "total_elapsed_sec": round(total_elapsed, 3),
            "errors": 0 if classify_env_error(exc) else 1,
            "score_measured": False,
            "env_errors": 1 if classify_env_error(exc) else 0,
            "timeout_count": 1 if classify_env_error(exc) == TIMEOUT else 0,
            "timeout_total": 1,
            "timeout_rate": 1.0 if classify_env_error(exc) == TIMEOUT else 0.0,
            "env_error_records": (
                [
                    {
                        "category": suite_id,
                        "task_id": "",
                        "title": "",
                        "repeat": 0,
                        "kind": str(classify_env_error(exc)),
                        "detail": str(exc)[:500],
                    }
                ]
                if classify_env_error(exc)
                else []
            ),
            "error": str(exc),
        }
