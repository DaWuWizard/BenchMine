"""三个新公开题库的接入：IFBench、IFEvalCode、WritingBench 中文子集。

为什么要单独一个模块（给不懂代码的人看）：
公开层原来的题库都是「选择题 / 规则判分」，接一个新套件只要调一下 openbench 的函数。
这三个不一样：
  * IFBench：openbench 自带任务，但题数要固定抽样（每个模型考同一批题号）；
  * IFEvalCode：要**真的把模型写的代码跑起来**，而且必须关进 macOS 沙盒（见 code_sandbox.py）；
  * WritingBench：没有标准答案，要请第三方评委按 5 条评分标准各打 1~10 分。
所以把这三段「怎么出题、怎么判分」的逻辑放在这里，public_runner 只负责调度与统一计分。

为什么不用 inspect_evals 的现成实现：
  1. 依赖冲突：openbench 0.5.3 把 inspect-ai 钉死在 ==0.3.125，而 inspect_evals 0.22+
     要求 inspect_ai>=0.3.261，装上去会把 openbench 的判分环境一起换掉；
  2. 官方 IFEvalCode 的代码执行走 Docker 镜像，Apple Silicon 上要模拟 x86_64，
     本任务明确要求改成 macOS sandbox-exec；
  3. 我们要固定抽题（题号可复现）并把题号记进成绩单，官方实现只按数据集顺序取前 N 题。
所以这里按官方数据源 + 官方判分口径自己实现，数据集仍然来自原作者的正式发布。

数据与授权（2026-12 核实，查不到的写明）：
  * IFBench：代码 Apache-2.0（github.com/allenai/IFBench 的 LICENSE）；
    数据 allenai/IFBench_test 在 HF 卡片上**没有声明 license**，
    官方仓库 README 写明「数据 ODC-BY-1.0」（引自 github.com/allenai/IFBench#license）。
  * IFEvalCode：数据集 Multilingual-Multimodal-NLP/IfEvalCode-testset 的 HF 卡片
    **未声明 license**（cardData 为空），官方代码仓库 github.com/CSJianYang/IFEvalCode
    **没有 LICENSE 文件** —— 数据授权**查不到**，只能按「研究/教学用途」理解，转发前需自己确认。
  * WritingBench：仓库 github.com/X-PLUG/WritingBench 带 Apache-2.0 LICENSE（已核实），
    题目文件 benchmark_query/benchmark_all.jsonl 在同一个仓库里。
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import zipfile
import json
import logging
import os
import re
import secrets
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Scorer, Target, accuracy, mean, scorer
from inspect_ai.solver import TaskState, generate, system_message

from benchmine.config import ModelConfig
from benchmine.judge_runner import JudgeParseError
from benchmine.code_sandbox import SANDBOX_UNAVAILABLE, pick_python_bin, run_python_file
from benchmine.scoring import TOOL_FAILURE

logger = logging.getLogger(__name__)


# ==============================================================================
# 数据来源与授权：成绩单、README 与测试都从这里取，避免三处写三套说法
# ==============================================================================

DATASET_SOURCES: dict[str, dict[str, str]] = {
    "ifbench": {
        "display_name": "IFBench（指令遵循）",
        "paper": "https://arxiv.org/abs/2507.02833",
        "data": "allenai/IFBench_test（HF，300 题；openbench 自带 task）",
        "code_license": "Apache-2.0（github.com/allenai/IFBench 的 LICENSE）",
        "data_license": "ODC-BY-1.0（官方 README 写明；HF 数据集卡片未声明 license）",
    },
    "ifevalcode": {
        "display_name": "IFEvalCode（代码 + 约束）",
        "paper": "https://arxiv.org/abs/2507.22462",
        "data": "Multilingual-Multimodal-NLP/IfEvalCode-testset（HF，810 题，revision 7d29186）",
        "code_license": "查不到（github.com/CSJianYang/IFEvalCode 无 LICENSE 文件）",
        "data_license": "查不到（HF 数据集卡片未声明 license）",
    },
    "writingbench_zh": {
        "display_name": "WritingBench（中文写作）",
        "paper": "https://arxiv.org/abs/2503.05244",
        "data": "X-PLUG/WritingBench 的 benchmark_query/benchmark_all.jsonl（1000 题，其中中文 445 题）",
        "code_license": "Apache-2.0（github.com/X-PLUG/WritingBench 的 LICENSE，已核实）",
        "data_license": "Apache-2.0（题目文件就在同一个 Apache-2.0 仓库里）",
    },
}

# WritingBench 的题目文件不随仓库分发（14.7MB），运行时按固定 commit 下载并缓存，
# 这样每个模型、每次运行拿到的都是同一份题；commit 变了就算换题。
WRITINGBENCH_COMMIT = "ae2d5176449b7b769815482641d35926f26793eb"
WRITINGBENCH_URL = (
    "https://raw.githubusercontent.com/X-PLUG/WritingBench/"
    f"{WRITINGBENCH_COMMIT}/benchmark_query/benchmark_all.jsonl"
)

# IFEvalCode 数据集钉在官方 inspect_evals 用的同一个 revision 上，避免上游改题后分数漂移。
IFEVALCODE_REVISION = "7d2918680c806a235beed1224b2dc726a6771021"
IFEVALCODE_DATASET = "Multilingual-Multimodal-NLP/IfEvalCode-testset"

# IFEvalCode 官方支持 8 种语言；本机沙盒里只保证 python 可用，
# 其它语言要额外的编译器/运行时，先按配置开关（默认只测 python）。
IFEVALCODE_LANGUAGES = ("python",)


# ==============================================================================
# 固定抽题：所有模型、每次运行都抽到同一批题号
# ==============================================================================


def _rank(suite_id: str, seed: Any, sample_id: str) -> str:
    """给一道题算一个稳定的排序键（同样的题号永远排同样位置）。"""
    return hashlib.sha256(f"{suite_id}:{seed}:{sample_id}".encode()).hexdigest()


def fixed_subset(
    samples: list[Sample],
    limit: int | None,
    seed: Any,
    suite_id: str,
    preferred_ids: list[str] | set[str] | None = None,
) -> list[Sample]:
    """按题号 + 固定种子挑出固定的一批题（各模型、各次运行都是同一批题号）。

    为什么不用 random.sample：Python 的 random 实现细节会随版本变，换台机器就可能抽到
    另一批题，成绩就没法比了。这里用 sha256(套件:种子:题号) 排序取前 N 题——
    同样的题号在 3.12 和 3.14 上排位完全一样，且抽样看起来是打散的、不是前 N 道。

    preferred_ids 来自本地历史 runs/*.json 的区分度筛选（有人对有人错的题优先）：
    只在种子排序之前把它们提到前面，不改动题号顺序，也不调用任何模型。
    """
    ordered = sorted(samples, key=lambda s: str(s.id))
    if limit is None or int(limit) >= len(ordered):
        return ordered
    preferred = {str(x) for x in (preferred_ids or ())}

    def _rank_key(sample: Sample) -> tuple[int, str]:
        sid = str(sample.id)
        return (0 if sid in preferred else 1, _rank(suite_id, seed, sid))

    picked = sorted(ordered, key=_rank_key)[: max(int(limit), 0)]
    return sorted(picked, key=lambda s: str(s.id))


# ==============================================================================
# IFBench：openbench 自带任务，只把数据集换成「固定抽出来的那 16 题」
# ==============================================================================

# IFBench 的部分判分器要用 nltk 的词性标注器与分句数据。
# openbench 自己调 nltk.download()，但在带代理的机器上会被 nltk 的 SSRF 防护拒掉，
# 于是判分器直接 LookupError 崩掉——那些题就被当成模型答错（0 分）。
# 这里改成自己用 urllib 下载官方数据包、缓存到 ~/.cache/benchmine/nltk，再塞进 nltk.data.path。
NLTK_DATA_PACKAGES: tuple[tuple[str, str], ...] = (
    ("taggers", "averaged_perceptron_tagger_eng"),
    ("taggers", "averaged_perceptron_tagger"),
    ("tokenizers", "punkt_tab"),
    ("tokenizers", "punkt"),
    ("corpora", "stopwords"),
)
NLTK_DATA_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/{kind}/{name}.zip"


class HarnessError(RuntimeError):
    """判分器/沙盒/评委这一环自己坏了：算环境错误（tool_failure），不算模型答错。

    异常文字里带 harness_error 标记，scoring.classify_env_error 据此归类。
    """

    env_error_kind = TOOL_FAILURE


def nltk_data_dir() -> Path:
    return Path.home() / ".cache" / "benchmine" / "nltk"


def ensure_nltk_data(*, refresh: bool = False) -> Path:
    """把 IFBench 判分要用的 nltk 数据包准备好，并挂到 nltk.data.path 最前面。

    下载失败不抛异常（离线机器也要能跑）：那些题会在判分时崩，
    由 guard_scorer 转成环境错误，不当成模型答错。
    """
    root = nltk_data_dir()
    for kind, name in NLTK_DATA_PACKAGES:
        target = root / kind / name
        if target.is_dir() and not refresh:
            continue
        url = NLTK_DATA_URL.format(kind=kind, name=name)
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 - 固定官方地址
                payload = resp.read()
            target.parent.mkdir(parents=True, exist_ok=True)
            zipfile.ZipFile(io.BytesIO(payload)).extractall(root / kind)
        except (OSError, zipfile.BadZipFile) as exc:
            logger.warning("nltk 数据包 %s 没准备好（%s）：IFBench 相关题会记成环境错误", name, exc)
    try:
        import nltk

        if str(root) not in nltk.data.path:
            nltk.data.path.insert(0, str(root))
    except ImportError:
        pass
    return root


def guard_scorer(inner: Scorer, metrics: list[Any], label: str) -> Scorer:
    """把判分器包一层：它自己崩了就是测评工具坏了，记环境错误而不是判模型 0 分。

    为什么必须包：inspect-ai 把判分器抛的异常记成 sample.error，
    而环境错误分类只看「限流/超时/连不上」这类文字；判分器崩了的文字对不上，
    就会被当成普通错误——分数里直接算 0。加了标记之后归到 tool_failure，
    这一题作废、不进分母，可以重跑。
    """

    @scorer(metrics=metrics)
    def _guarded() -> Scorer:
        async def score(state: TaskState, target: Target) -> Score:
            try:
                return await inner(state, target)
            except Exception as exc:  # noqa: BLE001 - 判分器任何崩溃都不能赖被测模型
                raise HarnessError(
                    f"harness_error: {label} 判分器崩了（{type(exc).__name__}: {exc}）"
                ) from exc

        return score

    return _guarded()


def guard_task_scorers(task: Task, metrics: list[Any], label: str) -> None:
    """给一个已经建好的 Task 的每个判分器都套上 guard_scorer（原地修改）。

    为什么单独写：Task() 构造时会把判分器归一成列表，但事后给 task.scorer
    赋值不会再归一。塞进单个函数的话，inspect 遍历它时整个类目直接崩。
    所以这里固定写回列表。
    """
    task.scorer = [guard_scorer(inner, metrics, label) for inner in task.scorer or []]


def build_ifbench_task(cfg: dict[str, Any]) -> Task:
    """IFBench：58 种域外可验证约束（严格/宽松两级判分），抽样固定。"""
    from openbench.evals.ifbench import ifbench
    from openbench.metrics.ifeval import ifeval_metrics

    limit = int(cfg.get("limit", 16))
    seed = cfg.get("sample_seed", 0)
    ensure_nltk_data()
    task = ifbench()
    samples = list(task.dataset)
    task.dataset = MemoryDataset(fixed_subset(samples, limit, seed, "ifbench", cfg.get("preferred_question_ids")), name="ifbench")
    # openbench 的判分器会因缺依赖（syllapy / nltk 数据）崩，包一层转成环境错误
    guard_task_scorers(task, [ifeval_metrics()], "IFBench")
    return task


# ==============================================================================
# IFEvalCode：模型写代码 -> 沙盒里跑单测 -> 再看它守没守格式约束
# ==============================================================================


_FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_LANG_ALIASES = {
    "python": {"python", "py", "python3"},
    "javascript": {"javascript", "js", "node"},
    "shell": {"shell", "sh", "bash", "zsh"},
}


def extract_code(completion: str, language: str = "python") -> str:
    """从模型回复里抠出代码块：先找标了本语言的，再找没标语言的，最后退回第一块。

    与官方实现（inspect_evals.ifevalcode.utils.find_code）同一口径：模型只给一个
    标错标签的代码块（比如 python 代码标成 `tsx`）时也算它答了。
    """
    blocks = _FENCE_RE.findall(completion)
    if not blocks:
        return ""
    wanted = _LANG_ALIASES.get(language.lower(), {language.lower()})
    for tag, body in blocks:
        if tag.strip().lower() in wanted:
            return body.strip()
    for tag, body in blocks:
        if not tag.strip():
            return body.strip()
    return blocks[0][1].strip()


def _decode_unicode_escapes(text: str) -> str:
    """数据集里的单测代码有 \\u 转义，跑之前先还原（官方实现同样处理）。"""
    try:
        return text.encode("utf-8").decode("unicode_escape")
    except (UnicodeDecodeError, ValueError):
        return text


# 数据集里的 check_instruction 是「分析整段回复」的 Python 代码，常忘了写 import，
# 官方实现给了一串常用模块垫底，这里照抄，保证同一份题判出同样的结果。
_CHECK_INSTRUCTION_PREAMBLE = """import math
import re
import sys
import copy
import datetime
import itertools
import collections
import heapq
import statistics
import functools
import hashlib
import string
import ast
import io
import types
import inspect
from typing import *
from collections import *
"""


class SandboxUnavailable(RuntimeError):
    """沙盒起不来（非 macOS / 缺 sandbox-exec）：算环境错误，不能算模型答错。"""


def _run_python_in_sandbox(
    source: str, *, python_bin: str, timeout_sec: float, filename: str, required_stdout_marker: str = ""
):
    """把源码写进沙盒临时目录跑一遍；沙盒不可用时抛 SandboxUnavailable。"""
    result = run_python_file(
        source,
        python_bin=python_bin,
        timeout_sec=timeout_sec,
        filename=filename,
        required_stdout_marker=required_stdout_marker,
    )
    if result.unavailable:
        raise SandboxUnavailable(result.reason or SANDBOX_UNAVAILABLE)
    return result


def check_code_correctness(
    code: str,
    check_correctness: str,
    *,
    language: str = "python",
    python_bin: str = "",
    timeout_sec: float = 30.0,
) -> tuple[bool, str]:
    """在沙盒里跑官方单测，返回 (是否通过, 说明)。

    超时 / 报错都算这一题没通过（模型写错了），只有沙盒本身起不来才是环境错误。
    """
    if not check_correctness.strip():
        return True, "这道题没有单测，正确性按通过算"
    if language.lower() != "python":
        return False, f"沙盒执行暂不支持 {language}（只支持 python）"
    # 模型代码和官方检查在同一个进程里，光看退出码时 `import os; os._exit(0)` 就能满分。
    # 口令由可信启动器在检查代码**执行完之后**打印，源码里没有口令字面量（模型读
    # `__file__` / `co_consts` 偷不到）。这仍只是提高门槛：同进程里用 sys._getframe()
    # 顺着栈翻仍可能拿到，见 README 的诚实说明。
    marker = secrets.token_hex(16)
    source = f"{code}\n\n{_decode_unicode_escapes(check_correctness)}\n\ncheck_correctness()\n"
    result = _run_python_in_sandbox(
        source,
        python_bin=python_bin,
        timeout_sec=timeout_sec,
        filename="solution.py",
        required_stdout_marker=marker,
    )
    if result.ok:
        return True, "单测全部通过"
    return False, f"单测没过：{result.detail(400)}"


def check_instruction_adherence(
    response: str,
    check_instruction: str,
    *,
    python_bin: str = "",
    timeout_sec: float = 30.0,
) -> tuple[bool, str]:
    """在沙盒里跑官方约束检查（检查的是整段回复），返回 (是否守约束, 说明)。"""
    if not check_instruction.strip():
        return True, "这道题没有格式约束检查，按守住算"
    source = (
        _CHECK_INSTRUCTION_PREAMBLE
        + f"response = {response!r}\n\n"
        + check_instruction
        + "\n\ncheck_instruction(response)\n"
    )
    result = _run_python_in_sandbox(source, python_bin=python_bin, timeout_sec=timeout_sec, filename="check.py")
    if result.ok:
        return True, "格式约束全部守住"
    return False, f"约束没守住：{result.detail(400)}"


@scorer(metrics=[accuracy()])
def ifevalcode_scorer(
    *,
    language: str = "python",
    python_bin: str = "",
    timeout_sec: float = 30.0,
) -> Scorer:
    """IFEvalCode 判分器：单测通过且约束守住才得 1 分（与官方 both_passed 同口径）。"""

    async def score(state: TaskState, target: Target) -> Score:
        meta = state.metadata or {}
        code = extract_code(state.output.completion, language=language)
        if not code:
            return Score(
                value=0.0,
                explanation="回复里没有代码块",
                metadata={"correctness": 0.0, "instruction": 0.0},
            )
        correctness_ok, correctness_msg = await asyncio.to_thread(
            check_code_correctness,
            code,
            str(meta.get("check_correctness") or ""),
            language=str(meta.get("programming_language") or language),
            python_bin=python_bin,
            timeout_sec=timeout_sec,
        )
        instruction_ok, instruction_msg = await asyncio.to_thread(
            check_instruction_adherence,
            state.output.completion,
            str(meta.get("check_instruction") or ""),
            python_bin=python_bin,
            timeout_sec=timeout_sec,
        )
        both = correctness_ok and instruction_ok
        explanation = (
            f"正确性：{'通过' if correctness_ok else '未通过'}（{correctness_msg}）\n"
            f"约束遵循：{'通过' if instruction_ok else '未通过'}（{instruction_msg}）"
        )
        return Score(
            value=1.0 if both else 0.0,
            explanation=explanation,
            metadata={"correctness": 1.0 if correctness_ok else 0.0, "instruction": 1.0 if instruction_ok else 0.0},
        )

    return score


def _pick_question_text(record: dict[str, Any], language: str) -> str:
    """题面语言：默认优先中文版，中文缺失时退回英文版（数据集两版都带）。"""
    chinese = str(record.get("chinese_question") or "").strip()
    english = str(record.get("english_question") or "").strip()
    if language.lower().startswith("zh") and chinese:
        return chinese
    return english or chinese


def load_ifevalcode_records(*, languages: list[str] | None = None) -> list[dict[str, Any]]:
    """读 IFEvalCode 官方数据集（按固定 revision），只留配置里要测的编程语言。"""
    from datasets import load_dataset

    wanted = [str(item).lower() for item in (languages or list(IFEVALCODE_LANGUAGES))]
    ds = load_dataset(IFEVALCODE_DATASET, revision=IFEVALCODE_REVISION, split="train")
    records = [dict(row) for row in ds if str(row.get("programming_language") or "").lower() in wanted]
    if not records:
        raise RuntimeError(f"IFEvalCode 数据集里没有 {wanted} 的题目（可用语言见 IFEVALCODE_LANGUAGES）")
    return records


def build_ifevalcode_task(cfg: dict[str, Any]) -> Task:
    """IFEvalCode：固定抽题 + 中文题面优先 + 沙盒执行单测与约束检查。"""
    limit = int(cfg.get("limit", 10))
    seed = cfg.get("sample_seed", 0)
    language = str(cfg.get("language", "zh"))
    languages = [str(x).lower() for x in (cfg.get("languages") or list(IFEVALCODE_LANGUAGES))]
    unsupported = [lang for lang in languages if lang not in IFEVALCODE_LANGUAGES]
    if unsupported:
        raise RuntimeError(f"沙盒执行只支持 {IFEVALCODE_LANGUAGES}，配置里出现了 {unsupported}")
    python_bin = pick_python_bin(str(cfg.get("python_bin") or ""))
    timeout_sec = float(cfg.get("exec_timeout_sec", 30))
    # 成绩单里看不到解释器路径，但复测时要能对上是哪个 python 跑的单测，先记一条日志
    logger.info("IFEvalCode 沙盒解释器：%s（单题执行时限 %ss）", python_bin, timeout_sec)

    samples: list[Sample] = []
    for record in load_ifevalcode_records(languages=languages):
        samples.append(
            Sample(
                id=str(record.get("id")),
                input=_pick_question_text(record, language),
                target="",
                metadata={
                    "check_correctness": str(record.get("check_correctness") or ""),
                    "check_instruction": str(record.get("check_instruction") or ""),
                    "programming_language": str(record.get("programming_language") or ""),
                    "entry_point": list(record.get("entry_point") or []),
                    "instruction_types": list(record.get("instruction_types") or []),
                    "question_language": "zh" if language.lower().startswith("zh") else "en",
                },
            )
        )

    picked = fixed_subset(samples, limit, seed, "ifevalcode", cfg.get("preferred_question_ids"))
    system_prompt = (
        "You are an expert programmer. Write code that solves the task while following "
        "every stated constraint. Return the solution in one markdown code block."
    )
    return Task(
        dataset=MemoryDataset(picked, name="ifevalcode"),
        solver=[system_message(system_prompt), generate()],
        scorer=ifevalcode_scorer(language="python", python_bin=python_bin, timeout_sec=timeout_sec),
        name="ifevalcode",
        config=GenerateConfig(temperature=0.0),
    )


# ==============================================================================
# WritingBench 中文子集：请第三方评委按 5 条标准各打 1~10 分
# ==============================================================================

# 官方评委提示词（github.com/X-PLUG/WritingBench 的 prompt.py，逐字保留评分规则与输出格式）
_WRITINGBENCH_SYSTEM = (
    "You are an expert evaluator with extensive experience in evaluating response of given query."
)

_WRITINGBENCH_PROMPT = """Evaluate the Response based on the Query and Criteria provided following the Scoring Rules.

** Scoring Rules **

"1-2": "Low score description: Critical deficiencies and major issues that prevent adequate functionality.",
"3-4": "Below average score description: Lacking with noticeable shortcomings that impact overall effectiveness and require improvement.",
"5-6": "Average score description: Adequate but not exemplary, Baseline performance that meets essential requirements. Most models may achieve this score.",
"7-8": "Above average score description: Strong performance characterized by competent execution, though minor refinements are needed to achieve excellence.",
"9-10": "High score description: Exceptional performance with all aspects optimally addressed, demonstrating superior effectiveness and quality without any flaws."

-Provide reasons for each score by indicating specific strengths or deficiencies within the Response. Reference exact text passages to justify the score, ensuring that each reason is concrete and aligns with the criteria requirements while highlighting key gaps from the ideal answer.

-Be very STRICT and do not be misled by format or length; ensure that the Response is thoroughly evaluated beyond superficial appearances.

-Carefully discern whether the content of the Response is an illusion, appearing substantial but actually entirely fabricated.

-Sometimes the model may only provide an introduction or an overview without truly completing the query, which should be considered a failed response. Carefully discern this.

-Scoring Range: Assign an integer score between 1 to 10

** Output format **
(Remove symbols that interfere with JSON parsing, don't use " inside reason)
Return the results in the following JSON format, Only output the following JSON format and nothing else:
```json
{{
    "score": an integer score between 1 to 10,
    "reason": "Specific and detailed justification for the score using text elements."
}}

** Criteria **
```{criteria}```

** Query **
```{query}```

** Response **
```{response}```

Provide your evaluation based on the criteria restated below:

```{criteria}```

** Output format **
(Remove symbols that interfere with JSON parsing, don't use " inside reason)
Return the results in the following JSON format, Only output the following JSON format and nothing else:
```json
{{
    "score": an integer score between 1 to 10,
    "reason": "Specific and detailed justification for the score using text elements."
}}
```
"""

_JUDGE_SCORE_RE = re.compile(r"\"score\"\s*:\s*([^,}\s]+)")


def _criteria_text(item: dict[str, Any]) -> str:
    """把一条评分标准（名称 + 说明 + 1~10 各档描述）拼成评委能读的一段话。"""
    lines = [f"Name: {item.get('name', '')}", f"Criteria: {item.get('criteria_description', '')}"]
    for band in ("1-2", "3-4", "5-6", "7-8", "9-10"):
        if item.get(band):
            lines.append(f"{band}: {item[band]}")
    return "\n".join(lines)


def _score_to_int(raw: Any, candidate: str) -> int:
    """把评委给的分数归一成 1~10 的整数；不合规就报「评委回复不可用」。

    官方只认 1~10 的整数。以前用正则 `"score"\\s*:\\s*(10|[1-9])` 去抠，
    85 会被抠成 8、8.5 也被抠成 8——单题分数能超过 100%，或者把明显超范围的分当有效分收下。
    """
    if isinstance(raw, bool):
        raise JudgeParseError(f"judge_parse_error: 评委给的分不是数字：{raw!r}")
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, float) and float(raw).is_integer():
        value = int(raw)
    elif isinstance(raw, str) and raw.strip().isdigit():
        value = int(raw.strip())
    else:
        raise JudgeParseError(f"judge_parse_error: 评委给的分不是 1~10 的整数：{raw!r}；原文片段：{candidate[:200]}")
    if not 1 <= value <= 10:
        raise JudgeParseError(f"judge_parse_error: 评委给的分超出 1~10：{value}；原文片段：{candidate[:200]}")
    return value


def parse_judge_score(text: str) -> tuple[int, str]:
    """从评委回复里抠出 1~10 的整数分与理由；抠不出来就是「评委回复不可用」。

    与个人层同一个口径：评委话说得不算数（被截断、格式错、分数越界）属于环境问题
    （judge_parse_error），这一题作废重跑，不能拿评委的毛病扣被测模型的分。
    """
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", candidate, re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
    data: Any = None
    brace = re.search(r"\{.*\}", candidate, re.DOTALL)
    if brace:
        try:
            data = json.loads(brace.group(0))
        except (json.JSONDecodeError, ValueError):
            data = None
    if isinstance(data, dict) and "score" in data:
        return _score_to_int(data["score"], candidate), str(data.get("reason") or "")
    # JSON 读不了时再退一步：只认「"score": 整数」这种写法，同样要 1~10
    match = _JUDGE_SCORE_RE.search(candidate)
    if match:
        return _score_to_int(match.group(1).strip('"'), candidate), ""
    raise JudgeParseError(f"judge_parse_error: 评委没给出 1~10 的整数分：{candidate[:200]}")


def _ask_judge_once(judge_cfg: ModelConfig, prompt: str, *, max_tokens: int, timeout_sec: float) -> str:
    """问一次评委（同步 HTTP，由调用方丢到线程里跑）。"""
    from benchmine.client import call_chat_completion

    result = call_chat_completion(
        judge_cfg,
        [
            {"role": "system", "content": _WRITINGBENCH_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
        timeout_sec=int(timeout_sec),
    )
    return result.content


async def score_writingbench_sample(
    state: TaskState,
    judge_cfg: ModelConfig,
    *,
    max_tokens: int = 2048,
    timeout_sec: float = 120.0,
    retries: int = 1,
) -> Score:
    """按 5 条标准各问一次评委，取平均分 / 10 作为这一题的分（官方口径）。"""
    checklist = list((state.metadata or {}).get("checklist") or [])
    if not checklist:
        raise JudgeParseError("judge_parse_error: 这道题没有评分标准（checklist 为空）")
    response = state.output.completion
    scores: list[int] = []
    reasons: list[str] = []
    for item in checklist:
        prompt = _WRITINGBENCH_PROMPT.format(
            criteria=_criteria_text(item),
            query=str(state.input_text or ""),
            response=response,
        )
        last_error: Exception | None = None
        for _attempt in range(max(0, retries) + 1):
            text = await asyncio.to_thread(
                _ask_judge_once, judge_cfg, prompt, max_tokens=max_tokens, timeout_sec=timeout_sec
            )
            try:
                value, reason = parse_judge_score(text)
            except JudgeParseError as exc:
                last_error = exc
                logger.warning("WritingBench 评委回复解析失败，准备重问：%s", exc)
                continue
            scores.append(value)
            reasons.append(reason)
            last_error = None
            break
        if last_error is not None:
            raise last_error
    average = sum(scores) / len(scores)
    return Score(
        value=round(average / 10.0, 4),
        explanation=f"5 条标准平均 {average:.2f}/10；逐条：{scores}",
        metadata={"criteria_scores": scores, "judge_model": judge_cfg.model, "reasons": reasons},
    )


@scorer(metrics=[mean()])
def writingbench_scorer(
    judge_cfg: ModelConfig,
    *,
    max_tokens: int = 2048,
    timeout_sec: float = 120.0,
) -> Scorer:
    """WritingBench 判分器：调用外部评委（默认 auto/claude-sonnet-5-5）。"""

    async def score(state: TaskState, target: Target) -> Score:
        return await score_writingbench_sample(
            state, judge_cfg, max_tokens=max_tokens, timeout_sec=timeout_sec
        )

    return score


def _cache_dir() -> Path:
    return Path.home() / ".cache" / "benchmine" / "writingbench"


def resolve_judge(judge_cfg: ModelConfig, cfg: dict[str, Any]) -> ModelConfig:
    """按套件配置覆盖评委模型（默认用 models.yaml 的 judge，这里可以单独指定）。

    WritingBench 的评委固定为 auto/claude-sonnet-5-5（不在被测名单里）：
    模型名写在 configs/benchmarks.yaml，接口地址/密钥跟着 models.yaml 的 judge 走，
    需要单独指向别的网关时再写 judge_base_url / judge_api_key_env。
    """
    updates: dict[str, Any] = {}
    if cfg.get("judge_model"):
        updates["model"] = str(cfg["judge_model"])
        updates["display_name"] = f"评委 {cfg['judge_model']}"
    if cfg.get("judge_base_url"):
        updates["base_url"] = str(cfg["judge_base_url"]).rstrip("/")
    if cfg.get("judge_api_key_env"):
        updates["api_key_env"] = str(cfg["judge_api_key_env"])
    if not updates:
        return judge_cfg
    return replace(judge_cfg, **updates)


def ensure_independent_judge(model_cfg: ModelConfig | None, judge_cfg: ModelConfig) -> str:
    """检查评委与被测模型的关系，返回一句要写进成绩单的提醒（没问题时返回空串）。

    两条线：
      * 同一个模型自评（judge 就是被测模型）：直接拒绝，自评分数没有意义；
        只有冒烟测试把管道跑通时才设 BENCHMINE_ALLOW_SAME_VENDOR_JUDGE=1 放行。
      * 同厂家不同模型：只记一条提醒、成绩单里标出来（WritingBench 的评委定的是
        auto/claude-sonnet-5-5，同厂家的其他 Claude 模型也在被测名单里时就是这个情况），
        不直接拒——否则那几个模型的 WritingBench 会直接变成「没测到」。
    """
    if model_cfg is None:
        return ""
    same_model = model_cfg.model == judge_cfg.model
    same_vendor = model_cfg.vendor.lower() == judge_cfg.vendor.lower()
    if not (same_model or same_vendor):
        return ""
    allow = os.environ.get("BENCHMINE_ALLOW_SAME_VENDOR_JUDGE") == "1"
    if same_model and not allow:
        raise RuntimeError(
            f"评委 {judge_cfg.model} 就是被测模型自己，自评会失真；"
            "请换一个独立评委（或只在冒烟测试时设 BENCHMINE_ALLOW_SAME_VENDOR_JUDGE=1）"
        )
    if same_model:
        note = f"评委与被测模型是同一个模型（{judge_cfg.model}），仅冒烟测试可用，成绩不能拿来比"
    else:
        note = f"评委与被测模型同厂家（{judge_cfg.vendor}），可能有自评偏好，看分时留意"
    logger.warning("%s", note)
    return note


def load_writingbench_records(*, refresh: bool = False) -> list[dict[str, Any]]:
    """下载并缓存 WritingBench 题目（按固定 commit），返回全部 1000 题。

    先写到 .part 临时文件再改名：下到一半断网时不会留下半个文件，
    下次还会重新下（否则会拿半份题去抽题，抽出来的题号也不对）。
    """
    cache = _cache_dir() / f"benchmark_all-{WRITINGBENCH_COMMIT[:12]}.jsonl"
    if refresh or not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        logger.info("下载 WritingBench 题目：%s", WRITINGBENCH_URL)
        partial = cache.with_suffix(".part")
        try:
            with urllib.request.urlopen(WRITINGBENCH_URL, timeout=120) as resp:  # noqa: S310 - 固定官方地址
                partial.write_bytes(resp.read())
        except OSError as exc:
            raise RuntimeError(
                f"下载 WritingBench 题目失败（{exc}）；网络不通时可手动把 benchmark_all.jsonl 放到 {cache}"
            ) from exc
        os.replace(partial, cache)
    records: list[dict[str, Any]] = []
    for line in cache.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def build_writingbench_task(
    cfg: dict[str, Any], judge_cfg: ModelConfig | None, model_cfg: ModelConfig | None = None
) -> Task:
    """WritingBench 中文子集：固定抽题，生成后请评委按 5 条标准打分。"""
    if judge_cfg is None:
        raise RuntimeError("WritingBench 需要评委模型：请在 configs/models.yaml 配 judge，或设 writingbench_zh.judge_model")
    judge_cfg = resolve_judge(judge_cfg, cfg)
    judge_note = ensure_independent_judge(model_cfg, judge_cfg)
    limit = int(cfg.get("limit", 10))
    seed = cfg.get("sample_seed", 0)
    language = str(cfg.get("language", "zh")).lower()

    samples: list[Sample] = []
    for record in load_writingbench_records():
        if language and str(record.get("lang") or "").lower() != language:
            continue
        samples.append(
            Sample(
                id=str(record.get("index")),
                input=str(record.get("query") or ""),
                target="",
                metadata={
                    "checklist": list(record.get("checklist") or []),
                    "domain1": str(record.get("domain1") or ""),
                    "domain2": str(record.get("domain2") or ""),
                    "lang": str(record.get("lang") or ""),
                },
            )
        )
    if not samples:
        raise RuntimeError(f"WritingBench 里没有 language={language!r} 的题目")

    picked = fixed_subset(samples, limit, seed, "writingbench_zh", cfg.get("preferred_question_ids"))
    return Task(
        dataset=MemoryDataset(picked, name="writingbench_zh"),
        solver=[generate()],
        scorer=writingbench_scorer(
            judge_cfg,
            max_tokens=int(cfg.get("judge_max_tokens", 2048)),
            timeout_sec=float(cfg.get("judge_timeout_sec", 120)),
        ),
        name="writingbench_zh",
        config=GenerateConfig(temperature=0.7, top_p=0.8, max_tokens=int(cfg.get("max_tokens", 16000))),
        # 评委与被测模型的关系（同模型 / 同厂家）要跟成绩一起记下来，看分时才知道要不要打折
        metadata={"judge_note": judge_note},
    )
