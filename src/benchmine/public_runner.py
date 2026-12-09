"""公开层测评模块：基于 groq/openbench 与 inspect-ai 运行非饱和公共基准，抽样控制在 1 小时内完成。"""

from __future__ import annotations

import base64
import json
import logging
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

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
from benchmine.scoring import classify_env_error, env_error_kinds as _env_error_kinds

logger = logging.getLogger(__name__)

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


def build_livecodebench_task(cfg: dict[str, Any]) -> Task:
    """从 HuggingFace livecodebench/code_generation_lite 构建最新月份竞赛编程任务。

    为什么直接下载 test6.jsonl：datasets 5.x 移除了加载脚本支持，直接用 hf_hub_download
    读官方 test6.jsonl 既绕过脚本限制，又能按 contest_date 精确抽取最新月份题目。
    """
    filename = str(cfg.get("file", "test6.jsonl"))
    limit = int(cfg.get("limit", 16))
    min_date = str(cfg.get("min_contest_date", "2024-11-01"))
    exec_timeout = int(cfg.get("exec_timeout_sec", 10))

    cached_file = Path.home() / ".cache" / "benchmine" / "livecodebench" / filename
    if cached_file.is_file() and cached_file.stat().st_size > 1_000_000:
        jsonl_path = cached_file
    else:
        jsonl_path = Path(hf_hub_download("livecodebench/code_generation_lite", filename, repo_type="dataset"))
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recent = [r for r in rows if str(r.get("contest_date", ""))[:10] >= min_date]
    pool = recent if len(recent) >= limit else rows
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
        config=GenerateConfig(temperature=0.0, max_tokens=int(cfg.get("max_tokens", 4096))),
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
    """构建抽样后的 C-Eval 中文综合测评任务。"""
    from openbench.utils.text import MULTIPLE_CHOICE_PROMPT_TEMPLATE

    subjects = list(cfg.get("subjects") or ["computer_network", "chinese_language_and_literature"])
    per_sub = int(cfg.get("limit_per_subject", 3))
    samples: list[Sample] = []

    for sub in subjects:
        ds = load_dataset("ceval/ceval-exam", sub, split=f"val[:{per_sub}]")
        for idx, rec in enumerate(ds):
            prompt = MULTIPLE_CHOICE_PROMPT_TEMPLATE.format(
                prompt=rec["question"],
                option_a=rec["A"],
                option_b=rec["B"],
                option_c=rec["C"],
                option_d=rec["D"],
            )
            samples.append(
                Sample(
                    id=f"{sub}_{idx}",
                    input=prompt,
                    target=str(rec["answer"]).strip().upper(),
                )
            )

    return Task(
        dataset=MemoryDataset(samples),
        solver=[
            system_message("你是一位严谨的中文考试答题助手，请直接分析并按 `ANSWER: X` 格式给出唯一正确选项字母。"),
            generate(),
        ],
        scorer=ceval_mcq_scorer(),
        name="ceval",
        config=GenerateConfig(temperature=0.0, max_tokens=int(cfg.get("max_tokens", 4096))),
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
        config=GenerateConfig(temperature=0.0, top_p=1.0, max_tokens=int(cfg.get("max_tokens", 4096))),
    )


# ==============================================================================
# 统一执行入口：构造 Task -> 注入思考参数与 httpx 超时客户端 -> 提取统一指标
# ==============================================================================


def _build_public_task(suite_id: str, suite_cfg: dict[str, Any]) -> tuple[Task, int | None]:
    """按套件名构建 inspect-ai Task 及抽样数 limit。"""
    if suite_id == "gpqa_diamond":
        from openbench.evals.gpqa_diamond import gpqa_diamond

        task = gpqa_diamond()
        # Task.epochs 属性需要整数；若直接赋 Epochs 对象会在 inspect_ai 内部报 TypeError
        task.epochs = int(suite_cfg.get("epochs", 1))
        return task, int(suite_cfg.get("limit", 20))

    if suite_id == "ifeval":
        from openbench.evals.ifeval import ifeval

        return ifeval(), int(suite_cfg.get("limit", 25))

    if suite_id == "graphwalks":
        return build_graphwalks_task(suite_cfg), int(suite_cfg.get("limit", 12))

    if suite_id == "ceval":
        return build_ceval_task(suite_cfg), None

    if suite_id == "livecodebench":
        return build_livecodebench_task(suite_cfg), None

    raise ValueError(f"未知公开测评套件: {suite_id}")


def _sample_env_errors(log: Any) -> list[dict[str, Any]]:
    """从 inspect-ai 日志里挑出「环境原因没跑成」的样本（限流 / 超时 / 连不上 / 服务端 5xx）。

    给不懂代码的人看：这些样本不是模型答错，是网络或网关出问题，
    要单独列出来（可以之后重跑），不能算进分数里拉低成绩。
    """
    records: list[dict[str, Any]] = []
    for sample in log.samples or []:
        err = getattr(sample, "error", None)
        if err is None:
            continue
        kind = classify_env_error(getattr(err, "value", err))
        if kind is None:
            continue
        task_id = str(getattr(sample, "id", "") or "")
        records.append(
            {
                "task_id": task_id,
                "title": "",
                "repeat": 1,
                "kind": kind,
                "detail": str(getattr(err, "value", err))[:500],
            }
        )
    return records


def _extract_primary_score(log: Any, suite_id: str, env_error_count: int = 0) -> tuple[float, dict[str, float]]:
    """从 inspect_ai EvalLog 提取主分数（0~1）与全部分项指标。

    算分规则（重要）：
      inspect-ai 的 accuracy 只除以「成功评上分的样本数」，所以这里再折算一次：
      分数 = 原始 accuracy × (评上分的样本数 / 真正该计的样本数)
      其中「真正该计的样本数」= 总样本数 − 环境错误样本数。
      这样：模型真答错照样扣分，但因为 429 / 超时 / 连不上没跑成的题不会被当成答错。
    """
    all_metrics: dict[str, float] = {}
    if not log.results or not log.results.scores:
        return 0.0, all_metrics

    total_samples = max(int(getattr(log.results, "total_samples", 0) or 0), len(log.samples or []))
    scored_samples = int(log.results.scores[0].scored_samples or 0)
    graded_samples = max(total_samples - int(env_error_count), 1)
    completion_ratio = (scored_samples / graded_samples) if scored_samples < graded_samples else 1.0

    for sc in log.results.scores:
        for mname, mobj in (sc.metrics or {}).items():
            if isinstance(mobj.value, (int, float)):
                all_metrics[mname] = float(mobj.value)

    preferred_keys = {
        "ifeval": ["strict_prompt_accuracy", "loose_prompt_accuracy", "strict_instruction_accuracy"],
        "gpqa_diamond": ["accuracy"],
        "ceval": ["accuracy"],
        "livecodebench": ["accuracy"],
        "graphwalks": ["f1", "accuracy", "mean"],
    }.get(suite_id, ["accuracy"])

    for key in preferred_keys:
        if key in all_metrics:
            return all_metrics[key] * completion_ratio, all_metrics
    if all_metrics:
        first_val = next(iter(all_metrics.values()))
        return first_val * completion_ratio, all_metrics
    return 0.0, all_metrics


def run_public_suite(
    model_cfg: ModelConfig,
    suite_id: str,
    suite_cfg: dict[str, Any],
    *,
    max_connections: int = 1,
    request_timeout_sec: int = 180,
    log_dir: Path,
) -> dict[str, Any]:
    """运行单个公开层套件并返回与个人层对齐的统一成绩结构。

    数据流向：suite_id + ModelConfig -> inspect_ai.eval() -> 提取 score/耗时/errors -> 返回字典。
    """
    display_name = str(suite_cfg.get("display_name", suite_id))
    t0 = time.perf_counter()
    try:
        task, limit = _build_public_task(suite_id, suite_cfg)
        target_max_tokens = int(suite_cfg.get("max_tokens", model_cfg.max_tokens))
        base_cfg = task.config or GenerateConfig()
        effective_conn = model_cfg.max_connections if model_cfg.max_connections is not None else max_connections
        # 覆盖 task 自带配置：拉大 max_tokens 防止思考过程耗尽额度，并注入 extra_body
        task.config = base_cfg.model_copy(
            update={
                "max_tokens": max(base_cfg.max_tokens or 0, target_max_tokens),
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
        logs = inspect_eval(
            task,
            model=inspect_model,
            model_base_url=model_cfg.base_url,
            model_args={"http_client": httpx.AsyncClient(timeout=http_timeout)},
            limit=limit,
            time_limit=int(suite_cfg.get("sample_time_limit_sec", 150)),
            fail_on_error=False,
            continue_on_fail=True,
            log_dir=str(log_dir),
            display="plain",
        )
        log = logs[0]
        total_elapsed = time.perf_counter() - t0
        samples = list(log.samples or [])
        sample_times = [float(s.total_time) for s in samples if getattr(s, "total_time", None) is not None]
        # 出错样本分两种：环境原因（限流/超时/连不上）单独列出，模型真答错才计入 errors
        env_records: list[dict[str, Any]] = [
            {"category": suite_id, **rec} for rec in _sample_env_errors(log)
        ]
        sample_errors = sum(1 for s in samples if getattr(s, "error", None) is not None) - len(env_records)
        if log.status != "success" and sample_errors + len(env_records) == 0:
            sample_errors = 1

        score, metrics = _extract_primary_score(log, suite_id, env_error_count=len(env_records))
        avg_sec = sum(sample_times) / len(sample_times) if sample_times else total_elapsed / max(len(samples), 1)
        graded_count = max(len(samples) - len(env_records), 0)
        return {
            "category": suite_id,
            "layer": "public",
            "display_name": display_name,
            "score": round(score, 4),
            "score_measured": graded_count > 0,
            "task_count": len(samples),
            "graded_task_count": graded_count,
            "repeats": 1,
            "avg_elapsed_sec": round(avg_sec, 3),
            "total_elapsed_sec": round(total_elapsed, 3),
            "errors": max(sample_errors, 0),
            "env_errors": len(env_records),
            "env_error_counts": _env_error_kinds(env_records),
            "env_error_records": env_records,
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
            "repeats": 1,
            "avg_elapsed_sec": round(total_elapsed, 3),
            "total_elapsed_sec": round(total_elapsed, 3),
            "errors": 0 if classify_env_error(exc) else 1,
            "score_measured": False,
            "env_errors": 1 if classify_env_error(exc) else 0,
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
