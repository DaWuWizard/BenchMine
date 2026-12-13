"""按测评计划跑多个模型，汇总成一张「每类该用谁」的对比表。

为什么要这个模块（给不懂代码的人看）：
第一版的命令行只能跑「一个模型的全套」，比模型要把两份 JSON 拿来对人肉比。
设计稿要的是 `benchmine compare 模型…`：一句话丢几个模型进去，它自动决定测哪些类目、
每类多少题（默认档约 1 小时，--deep 3 小时以上），跑完给一张表：每类该用谁、差多少、
各花多少时间，并把成绩写进本地 SQLite 历史库。

这个模块干三件事：
  1. execute_category()：按类目名把活儿派给对应的 runner（公开层走 inspect-ai，
     个人层走各个私人题库），顺带处理「私人题库还没准备」的情况——直接跳过并说明原因，
     不让整个对比中断；
  2. run_model_plan()：拿着 plan.py 算好的计划，一个模型一个模型跑完，拼成一份成绩单；
  3. render_comparison_table() / render_env_errors()：把多份成绩单渲染成终端里能看懂的表，
     环境错误（429、超时、连不上）单独列出来，不计进分数。

数据流向：
  UserProfile + 档位 -> plan.build_plan() -> TestPlan
  -> run_model_plan() 逐类目执行 -> 每个模型一份 run_data 成绩单
  -> render_comparison_table() 出对比表
  -> history.HistoryStore.record_run() 写进本地历史库
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from benchmine.coding_runner import load_task_metadata, run_coding_eval
from benchmine.config import ModelConfig, load_benchmarks_config
from benchmine.harnesses import TEXT_SUITES, Target as HarnessTarget
from benchmine.harnesses.process import CancelSignal, Cancellation, HarnessError
from benchmine.history import HistoryStore, now_iso, run_model_label
from benchmine.if_runner import run_instruction_following
from benchmine.judge_runner import run_judged_eval
from benchmine.music_runner import run_music_eval
from benchmine.plan import CategoryPlan, TestPlan, describe_plan
from benchmine.profile import UserProfile
from benchmine.public_runner import (
    DEFAULT_MIN_GRADED_RATIO,
    DEFAULT_MIN_GRADED_SAMPLES,
    DEFAULT_REQUEST_TIMEOUT_SEC,
    run_public_suite,
)
from benchmine.scheduler import (
    category_parallelism,
    channel_slot,
    execute_with_backoff,
)
from benchmine.scoring import TIMEOUT

logger = logging.getLogger(__name__)

# 一个类目最多跑多久（秒）：超了就放弃、归为超时环境错误、接着跑下一类。
# 目的是「别让整轮挂死」：单个套件卡住时不能把后面所有模型都拖著。
# 单题时限提到 900 秒后，这里跟着放宽：一个类目十几道题、每题最多 900 秒，
# 1800 秒会让正常跑完的类目被判超时；改成 5400 秒（90 分钟）仍能在卡死时止损。
DEFAULT_CATEGORY_TIMEOUT_SEC = 5400.0


# ==============================================================================
# 私人题库在哪：类目 -> bench_cfg 里的路径键；开工前先确认它真的存在
# ==============================================================================

PERSONAL_PATH_KEYS: dict[str, str] = {
    "coding": "coding_dir",
    "music": "music_dir",
    "instruction_following": "instruction_following_file",
    "zh_report": "zh_report_file",
    "translation": "translation_file",
}

# 需要评委打分的类目（用和被测模型不同厂家的评委）
JUDGED_CATEGORIES: dict[str, str] = {
    "zh_report": "中文汇报与总结",
    "translation": "中英互译",
}


def personal_source_path(root: Path, bench_cfg: dict[str, Any], category: str) -> Path | None:
    """私人题库的路径（相对项目根目录解析）；不是私人类目就返回 None。"""
    key = PERSONAL_PATH_KEYS.get(category)
    if key is None:
        return None
    per_cfg = bench_cfg.get("personal") or {}
    rel = str(per_cfg.get(key) or "")
    return (root / rel) if rel else None


def missing_personal_source(root: Path, bench_cfg: dict[str, Any], category: str) -> str | None:
    """私人题库不存在、或里面的题还是没填完的草稿时，返回一句人话说明；能跑则返回 None。"""
    path = personal_source_path(root, bench_cfg, category)
    if path is None:
        return None
    if path.is_file():
        return None
    if path.is_dir():
        # 改代码题：benchmine add 生成的草稿里 repo_path / base_commit / test_cmd 还是 TODO，
        # 这种题跑不了。直接当「题库不存在」跳过，否则会拿着半成品算出 0 分误导人。
        if category == "coding":
            draft = unfinished_coding_tasks(path)
            if draft:
                return (
                    f"私人题库里的 {len(draft)} 道改代码题还是草稿（task.toml 里标着 TODO），"
                    f"本次跳过「{category}」：{', '.join(draft[:3])}，不算它们 0 分。\n"
                    "这道题还差两项才能跑，请自己填 private/coding/<题目>/task.toml：\n"
                    "  1) repo_path：本机仓库结对路径（同时把 base_commit 填成改动前的提交号）\n"
                    "  2) test_cmd：验收测试命令（例如 pytest tests/test_xxx.py）"
                )
        return None
    return f"私人题库不存在（{path}），本次跳过「{category}」；用 benchmine add 建题或补齐该目录"


def unfinished_coding_tasks(coding_dir: Path) -> list[str]:
    """找出 private/coding 下那些还没填完的改代码题目录名。"""
    import tomllib

    names: list[str] = []
    for subdir in sorted(p for p in coding_dir.iterdir() if p.is_dir()):
        toml_path = subdir / "task.toml"
        if not toml_path.is_file():
            continue
        try:
            meta = load_task_metadata(toml_path)
        except (OSError, tomllib.TOMLDecodeError):
            names.append(subdir.name)
            continue
        required = (str(meta.get(key) or "").strip() for key in ("repo_path", "base_commit", "test_cmd"))
        if any(not value or "TODO" in value for value in required):
            names.append(subdir.name)
    return names


def adaptive_pick(
    root: Path,
    bench_cfg: dict[str, Any],
    category: str,
    already: list[str],
    keep: int,
) -> list[str]:
    """从个人层 YAML 题库里挑「最值得测的几道」（自适应选题）。

    数据来自本地历史库：以前有对有错的题优先，全部人都对或全都错的题往后排。
    读不到历史或题库读不出来时返回空列表，意思就是「按原来的顺序跑」。
    """
    from benchmine.adaptive import select_tasks, task_stats
    from benchmine.history import HistoryStore, default_db_path

    try:
        path_key = PERSONAL_PATH_KEYS.get(category)
        if not path_key:
            return []
        tasks_file = root / str((bench_cfg.get("personal") or {})[path_key])
        if not tasks_file.is_file():
            return []
        import yaml as _yaml

        data = _yaml.safe_load(tasks_file.read_text(encoding="utf-8")) or {}
        all_ids = [str(t.get("id")) for t in (data.get("tasks") or []) if isinstance(t, dict) and t.get("id")]
        if not all_ids:
            return []
        with HistoryStore(default_db_path(root, bench_cfg)) as store:
            stats = task_stats(store, category=category)
        chosen = select_tasks(all_ids, stats, category=category, keep=keep)
        if already:
            # 用户用 --only 手动收窄过，就别再替他把题换掉
            wanted = set(already)
            chosen = [t for t in chosen if t in wanted] or already
        return chosen
    except Exception as exc:  # noqa: BLE001 - 选题只是优化，出问题就按原顺序跑
        logger.warning("自适应选题失败，按题库原顺序跑 category=%s err=%s", category, exc)
        return []


def execute_category(
    model_cfg: ModelConfig,
    cat: CategoryPlan,
    *,
    root: Path,
    bench_cfg: dict[str, Any] | None = None,
    judge_cfg: ModelConfig | None = None,
    overrides: dict[str, Any] | None = None,
    timeout_sec: float | None = None,
    only_tasks: list[str] | None = None,
    adaptive: bool = False,
    harness: HarnessTarget | None = None,
    harness_cancel: CancelSignal | None = None,
) -> dict[str, Any] | None:
    """跑一个类目（带硬时间上限），返回统一格式的成绩单；题库缺失时返回 None。

    overrides 是 plan 算出来的题数开关，会盖到题库自己的配置上：
      公开层用 {"limit": N} 或 {"limit_per_subject": N}，个人层用 limit= 参数。
    timeout_sec 是这一类的硬上限（秒）：超了就当成超时类环境错误单列，
    直接接着跑下一类，不让一个卡住的类目把整轮对比挂死。
    """
    harness_args = {}
    if harness is not None:
        if cat.layer != "public" or cat.category not in TEXT_SUITES:
            raise HarnessError("harness-unsupported-category")
        deadline_cancel = threading.Event()
        harness_args = dict(harness=harness, cancel=Cancellation(deadline_cancel, harness_cancel))
    if timeout_sec is None:
        return _execute_category_guarded(
            model_cfg,
            cat,
            root=root,
            bench_cfg=bench_cfg or {},
            judge_cfg=judge_cfg,
            overrides=overrides,
            only_tasks=only_tasks,
            adaptive=adaptive,
            **harness_args,
        )

    box: dict[str, Any] = {}
    finished = threading.Event()
    extra_sec: list[float] = []  # 超时补跑追加的时间，由 worker 线程写、看门狗读

    def _worker() -> None:
        try:
            box["result"] = _execute_category_guarded(
                model_cfg,
                cat,
                root=root,
                bench_cfg=bench_cfg or {},
                judge_cfg=judge_cfg,
                overrides=overrides,
                only_tasks=only_tasks,
                adaptive=adaptive,
                extend_deadline=extra_sec.append,
                **harness_args,
            )
        except BaseException as exc:  # noqa: BLE001 - 线程里的异常要带回主线程
            box["error"] = exc
        finally:
            finished.set()

    worker = threading.Thread(target=_worker, name=f"benchmine-{cat.category}", daemon=True)
    started = time.perf_counter()
    worker.start()
    # 分段等：等的过程中时限可能被补跑追加
    expired = False
    try:
        while not finished.is_set():
            remaining = started + timeout_sec + sum(extra_sec) - time.perf_counter()
            if harness_cancel is not None and harness_cancel.is_set():
                raise HarnessError("harness-cancelled")
            if remaining <= 0:
                expired = True
                break
            finished.wait(min(remaining, 0.1 if harness_cancel is not None else 1.0))
    finally:
        if harness is not None:
            deadline_cancel.set()
            if expired:
                finished.wait(0.5)
    if harness_cancel is not None and harness_cancel.is_set():
        raise HarnessError("harness-cancelled")
    if expired:
        logger.error(
            "类目超时，已放弃并继续下一类 model=%s category=%s limit_sec=%s",
            model_cfg.alias,
            cat.category,
            timeout_sec,
        )
        return _timeout_result(cat, model_cfg, timeout_sec + sum(extra_sec), time.perf_counter() - started)
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _timeout_result(
    cat: CategoryPlan,
    model_cfg: ModelConfig,
    timeout_sec: float,
    elapsed_sec: float,
) -> dict[str, Any]:
    """构造「这一类超时了」的成绩：不计分、归为超时类环境错误、可以重跑。"""
    return {
        "category": cat.category,
        "layer": cat.layer,
        "display_name": cat.display_name,
        "score": 0.0,
        "score_measured": False,
        "task_count": 0,
        "graded_task_count": 0,
        "repeats": cat.repeats,
        "avg_elapsed_sec": 0.0,
        "total_elapsed_sec": round(elapsed_sec, 3),
        "errors": 0,
        "env_errors": 1,
        "env_error_counts": {TIMEOUT: 1},
        "env_error_records": [
            {
                "category": cat.category,
                "task_id": "",
                "title": "",
                "repeat": 0,
                "kind": TIMEOUT,
                "detail": f"类目整体超过 {int(timeout_sec)} 秒未跑完，已放弃并归为环境错误（可重跑）",
            }
        ],
        "error": f"timeout after {int(timeout_sec)}s",
    }


def _execute_category_guarded(
    model_cfg: ModelConfig,
    cat: CategoryPlan,
    *,
    root: Path,
    bench_cfg: dict[str, Any],
    judge_cfg: ModelConfig | None,
    overrides: dict[str, Any] | None,
    only_tasks: list[str] | None = None,
    adaptive: bool = False,
    extend_deadline: Callable[[float], None] | None = None,
    **backend: Any,
) -> dict[str, Any] | None:
    """execute_category 的真正干活部分（不含超时包装）。"""
    merged_overrides = dict(overrides or {})
    # overrides 里的 limit 是这次要测几道题（小样本试跑的 --max-tasks 也从这进来）；
    # 公开层要把它当 suite 配置的 limit 传下去，个人层当 limit= 参数传下去。
    limit = merged_overrides.pop("limit", None)
    if limit is None and cat.limit is not None:
        limit = cat.limit

    skip_reason = missing_personal_source(root, bench_cfg, cat.category)
    if skip_reason:
        print(f"  ! {skip_reason}")
        return None

    # 自适应选题：个人层 YAML 题库按「历史上有区分度」挑题号，没历史数据的题保持原样
    if adaptive and cat.category in ("instruction_following", "zh_report", "translation") and limit:
        chosen = adaptive_pick(root, bench_cfg, cat.category, list(only_tasks or []), int(limit))
        if chosen:
            only_tasks = chosen
            print(f"  · 自适应选题：「{cat.display_name}」只测历史上有区分度的 {len(chosen)} 道")

    try:
        return _execute_category_inner(
            model_cfg,
            cat,
            root=root,
            bench_cfg=bench_cfg,
            judge_cfg=judge_cfg,
            limit=limit,
            overrides=merged_overrides,
            only_tasks=only_tasks,
            extend_deadline=extend_deadline,
            **backend,
        )
    except Exception as exc:  # noqa: BLE001 - 一个类目跑挂了不能把整个对比拖断
        from benchmine.scoring import classify_env_error

        kind = classify_env_error(exc)
        logger.error("类目执行失败 model=%s category=%s err=%s", model_cfg.alias, cat.category, exc, exc_info=True)
        return {
            "category": cat.category,
            "layer": cat.layer,
            "display_name": cat.display_name,
            "score": 0.0,
            "score_measured": False,
            "task_count": 0,
            "graded_task_count": 0,
            "repeats": cat.repeats,
            "avg_elapsed_sec": 0.0,
            "total_elapsed_sec": 0.0,
            "errors": 0 if kind else 1,
            "env_errors": 1 if kind else 0,
            "env_error_counts": {kind: 1} if kind else {},
            "env_error_records": (
                [{"category": cat.category, "task_id": "", "title": "", "repeat": 0, "kind": kind, "detail": str(exc)[:500]}]
                if kind
                else []
            ),
            "error": str(exc)[:500],
        }


def _execute_category_inner(
    model_cfg: ModelConfig,
    cat: CategoryPlan,
    *,
    root: Path,
    bench_cfg: dict[str, Any],
    judge_cfg: ModelConfig | None,
    limit: int | None,
    overrides: dict[str, Any],
    only_tasks: list[str] | None = None,
    extend_deadline: Callable[[float], None] | None = None,
    **backend: Any,
) -> dict[str, Any] | None:
    """真正把活儿派给对应 runner 的那段逻辑（已确认题库存在）。

    only_tasks 是自适应选题挑出来的题号（只对个人层 YAML 题库生效）。
    """

    if cat.layer == "public":
        pub_section = bench_cfg.get("public") or {}
        pub_cfg = dict((pub_section or {}).get(cat.category) or {})
        pub_cfg.update(overrides)
        # 公开层共用默认值（单题时限、有效题下限）先铺底，再用本套件自己的配置盖上去；
        # 配置里没写的键直接不放，避免拿 None 去覆盖 run_public_suite 里的内置默认值
        for key in ("request_timeout_sec", "sample_time_limit_sec", "timeout_retry_sec", "min_graded_samples", "min_graded_ratio"):
            if pub_section.get(key) is not None:
                pub_cfg.setdefault(key, pub_section[key])
        # 关键：题数上限必须真的传到题库配置里，不然 --max-tasks 等于没生效
        if limit is not None:
            pub_cfg["limit"] = int(limit)
        pub_cfg.setdefault("display_name", cat.display_name)
        log_dir = root / str(bench_cfg.get("runs_dir", "runs")) / "inspect_logs" / model_cfg.alias
        return run_public_suite(
            model_cfg,
            cat.category,
            pub_cfg,
            max_connections=int((bench_cfg.get("public") or {}).get("max_connections", 1)),
            # HTTP 超时先看套件自己的配置（难题首轮 1800 秒），再退到 public 全局值
            request_timeout_sec=int(pub_cfg.get("request_timeout_sec") or pub_section.get("request_timeout_sec") or DEFAULT_REQUEST_TIMEOUT_SEC),
            # 重复次数跟计划里写的同一个来源（cat.repeats），计划与实际不会再对不上
            repeats=int(cat.repeats or 1),
            min_graded_samples=int(pub_cfg.get("min_graded_samples") or DEFAULT_MIN_GRADED_SAMPLES),
            min_graded_ratio=float(pub_cfg.get("min_graded_ratio") or DEFAULT_MIN_GRADED_RATIO),
            log_dir=log_dir,
            # WritingBench 这类主观题要请第三方评委（其它公开套件拿到也忽略）
            judge_cfg=judge_cfg,
            extend_deadline=extend_deadline,
            **backend,
        )

    # 以下是个人层：按类目名派活
    # 个人层的长答案需要更宽的输出额度（configs/benchmarks.yaml 的 personal_max_tokens），
    # 公开层的选择题维持原样（公开层走上面的 run_public_suite，不经这里）
    personal_max = int(bench_cfg.get("personal_max_tokens") or 0) or None
    repeats = cat.repeats
    if cat.category == "coding":
        return run_coding_eval(
            model_cfg,
            root / str((bench_cfg.get("personal") or {})["coding_dir"]),
            repeats=repeats,
            limit=limit,
            max_tokens=personal_max,
        )
    if cat.category == "instruction_following":
        return run_instruction_following(
            model_cfg,
            root / str((bench_cfg.get("personal") or {})["instruction_following_file"]),
            repeats=repeats,
            limit=limit,
            only_tasks=only_tasks,
            max_tokens=personal_max,
        )
    if cat.category == "music":
        return run_music_eval(
            model_cfg,
            root / str((bench_cfg.get("personal") or {})["music_dir"]),
            str((bench_cfg.get("personal") or {}).get("vibeband_bin", "vibeband")),
            repeats=repeats,
            limit=limit,
            max_tokens=personal_max,
        )
    if cat.category in JUDGED_CATEGORIES:
        if judge_cfg is None:
            print(f"  ! 没有评委配置，跳过「{cat.category}」")
            return None
        return run_judged_eval(
            model_cfg,
            judge_cfg,
            root / str((bench_cfg.get("personal") or {})[PERSONAL_PATH_KEYS[cat.category]]),
            category=cat.category,
            display_name=JUDGED_CATEGORIES[cat.category],
            repeats=repeats,
            limit=limit,
            only_tasks=only_tasks,
            max_tokens=personal_max,
        )
    print(f"  ! 不认识的类目 {cat.category}，跳过")
    return None


# ==============================================================================
# 成绩单：一个模型跑完一份计划的结果
# ==============================================================================


def overall_score(categories: list[dict[str, Any]]) -> float | None:
    """总分：只对「真测到东西」的类目求平均；一道都没测成时返回 None（不是 0 分）。"""
    scores = [float(c["score"]) for c in categories if c.get("score_measured") and c.get("score") is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def run_timeout_stats(categories: list[dict[str, Any]]) -> dict[str, Any]:
    """整轮超时统计：按样本数加权算超时率，单独进成绩单，不混进总分。"""
    count = sum(int(c.get("timeout_count") or 0) for c in categories)
    total = sum(int(c.get("timeout_total") or 0) for c in categories)
    return {
        "timeout_count": count,
        "timeout_total": total,
        "timeout_rate": round(count / max(total, 1), 4),
    }


@dataclass
class ModelRun:
    """一个模型在本次 compare 里的完整结果。"""

    alias: str
    run_data: dict[str, Any]
    skipped: list[str] = field(default_factory=list)


def _check_early_stop(categories: list[dict[str, Any]], reference_run_data: dict[str, Any]) -> tuple[bool, str]:
    """拿「本模型目前已跑完的类目」和「上一个模型的同类目成绩」比，看能不能提前停。

    只比两边都真正测到的类目；能比的类目不够时一律不早停（宁可多测几道，不能乱停）。
    """
    from benchmine.adaptive import collect_scores, intervals_separated

    mine = {str(c["category"]): float(c["score"]) for c in categories if c.get("score_measured", True) and c.get("score") is not None}
    theirs = {
        str(c["category"]): float(c["score"])
        for c in (reference_run_data.get("categories") or [])
        if c.get("score_measured", True) and c.get("score") is not None
    }
    shared = sorted(set(mine) & set(theirs))
    if len(shared) < 2:
        return False, "能对比的类目还不够（至少 2 类），继续测"

    mine_scores = collect_scores([{"model_alias": "本模型", "categories": [{"category": k, "score": v, "score_measured": True} for k, v in ((k, mine[k]) for k in shared)]}])[0]
    their_scores = collect_scores([{"model_alias": "上一个模型", "categories": [{"category": k, "score": v, "score_measured": True} for k, v in ((k, theirs[k]) for k in shared)]}])[0]
    separated, reason = intervals_separated([mine_scores, their_scores])
    return separated, f"{reason}（比的是 {'、'.join(shared)}）"


def _shrink_remaining(remaining: list[CategoryPlan]) -> None:
    """把还没跑的类目题数减半、重复次数减半（必测类目只减题不删类）。"""
    from benchmine.adaptive import reduced_plan

    smaller = reduced_plan(TestPlan(tier="", categories=list(remaining)), cut=0.5, drop_optional=True)
    by_id = {c.category: c for c in smaller.categories}
    for cat in remaining:
        new_cat = by_id.get(cat.category)
        if new_cat is None:
            continue
        cat.limit = new_cat.limit
        cat.repeats = new_cat.repeats
        if "limit" in new_cat.suite_overrides:
            cat.suite_overrides["limit"] = new_cat.suite_overrides["limit"]
        if "limit_per_subject" in new_cat.suite_overrides:
            cat.suite_overrides["limit_per_subject"] = new_cat.suite_overrides["limit_per_subject"]


def _category_overrides(
    cat: CategoryPlan,
    max_tasks_per_category: int | None,
) -> dict[str, Any]:
    """把计划里的题数换成真正传给 runner 的 overrides（C-Eval 用 limit_per_subject）。"""
    per_subject = cat.category in ("ceval", "ceval_hard")
    if per_subject:
        effective_limit = int(cat.suite_overrides.get("limit_per_subject") or cat.limit or 1)
        if max_tasks_per_category is not None:
            effective_limit = min(effective_limit, int(max_tasks_per_category))
    else:
        effective_limit = cat.limit
        if max_tasks_per_category is not None:
            effective_limit = (
                min(int(effective_limit), int(max_tasks_per_category))
                if effective_limit is not None
                else int(max_tasks_per_category)
            )
    overrides = dict(cat.suite_overrides)
    if effective_limit is not None:
        if per_subject:
            overrides["limit_per_subject"] = int(effective_limit)
        else:
            overrides["limit"] = int(effective_limit)
    return overrides


def _print_category_result(cat: CategoryPlan, res: dict[str, Any]) -> None:
    """统一打印一类结果（并行时按计划顺序打印，避免日志乱序）。"""
    env_counts = res.get("env_error_counts") or {}
    tail = f"，环境错误 {res.get('env_errors', 0)} 次 {env_counts}" if res.get("env_errors") else ""
    waited = float(res.get("rate_limit_wait_sec") or 0)
    if waited:
        tail += f"，限流等待 {waited:.1f} 秒"
    if not res.get("score_measured"):
        reason = str(res.get("no_conclusion_reason") or res.get("error") or "")[:160]
        print(f"     {cat.display_name}: 无结论（本次没测到够用的成绩：{reason}）{tail}", flush=True)
    else:
        print(
            f"     {cat.display_name}: score={res['score']:.3f} 题目={res.get('graded_task_count', res.get('task_count'))}"
            f"/{res.get('task_count', 0)} 错误={res.get('errors', 0)}{tail}",
            flush=True,
        )


def _finish_model_run(
    model_cfg: ModelConfig,
    plan: TestPlan,
    categories: list[dict[str, Any]],
    skipped: list[str],
    started_at: str,
    t0: float,
    *,
    root: Path,
    profile: UserProfile | None,
    stopped_early: bool = False,
    harness: HarnessTarget | None = None,
    public_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把已跑完的类目拼成成绩单（计分仍走原来的 overall_score）。"""
    early_stop_note = "分数区间已分开，后面的类目已减题/跳过" if stopped_early else ""
    run_data: dict[str, Any] = {
        "model_alias": model_cfg.alias,
        "model_display_name": model_cfg.display_name,
        "model_id": model_cfg.model,
        "vendor": model_cfg.vendor,
        "tier": plan.tier,
        "purpose": ",".join(profile.purposes) if profile else "",
        # 记下这次用的是哪一版题（换题前后不混着比），连题目内容指纹一起记
        "bench_version": _bench_version_label(root),
        "bench_fingerprint": _bench_fingerprint(root, public_cfg=public_cfg),
        "started_at": started_at,
        "finished_at": now_iso(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "overall_score": overall_score(categories),
        **run_timeout_stats(categories),
        "skipped_categories": skipped,
        "categories": categories,
        "early_stop": early_stop_note,
    }
    if public_cfg is not None:
        # Distinguish concurrent public-text compares, including their API peers.
        run_data["run_key"] = f"{model_cfg.alias}|{started_at}|{time.time_ns()}"
    if harness is not None:
        run_data.update(asdict(harness.identity))
        run_data["model_display_name"] = f"{harness.label} [{harness.identity.harness_mode}]"
    print(
        f"=== {model_cfg.alias} 完成：总分 "
        f"{'-' if run_data['overall_score'] is None else format(run_data['overall_score'] * 100, '.1f') + '%'}"
        f"，耗时 {run_data['total_elapsed_sec'] / 60:.1f} 分钟 ===",
        flush=True,
    )
    return run_data


def run_model_plan(
    model_cfg: ModelConfig,
    plan: TestPlan,
    *,
    root: Path,
    bench_cfg: dict[str, Any],
    judge_cfg: ModelConfig | None = None,
    profile: UserProfile | None = None,
    max_tasks_per_category: int | None = None,
    category_timeout_sec: float | None = None,
    adaptive: bool = False,
    early_stop: bool = False,
    reference_run_data: dict[str, Any] | None = None,
    harness: HarnessTarget | None = None,
    harness_cancel: CancelSignal | None = None,
    public_only_fingerprint: bool = False,
) -> ModelRun:
    """按一份计划跑完一个模型，返回成绩单（含逐题结果与环境错误清单）。

    max_tasks_per_category 是给「小样本试跑」用的上限：每个类目最多测几道题。
    category_timeout_sec 是单个类目的硬上限（秒），超了就归为超时环境错误并接着跑。
    adaptive=True 时个人层题目按「历史上有区分度」优先挑（设计稿第 5 节省额度）。
    early_stop=True 且给了 reference_run_data（上一个跑完的模型的成绩单）时，
    每跑完一类就比一次：两边分数区间已经分开，剩下的类目就少测几道，别白烧额度。
    """
    timeout_sec = (
        float(category_timeout_sec)
        if category_timeout_sec is not None
        else float((bench_cfg.get("category_timeout_sec") or DEFAULT_CATEGORY_TIMEOUT_SEC))
    )
    harness_args = {}
    if harness is not None or harness_cancel is not None:
        harness_args = dict(harness=harness, harness_cancel=harness_cancel)
    fingerprint_args = dict(public_cfg=bench_cfg) if public_only_fingerprint or harness is not None else {}
    print(f"\n=== {model_cfg.display_name}（{model_cfg.alias}）开始，档位 {plan.tier} ===", flush=True)
    started_at = now_iso()
    t0 = time.perf_counter()

    # --early-stop 要边跑边跟上一个模型比，必须保持串行；其余情况按渠道上限并行类目。
    parallel = 1 if early_stop or harness is not None else category_parallelism(model_cfg)
    categories: list[dict[str, Any]] = []
    skipped: list[str] = []
    if parallel > 1 and len(plan.categories) > 1:
        print(
            f"  · 类目并行 {parallel} 路"
            + ("（渠道连接上限按配置均摊）" if model_cfg.max_connections is not None else "（未设渠道连接上限）"),
            flush=True,
        )

        def _run_parallel(cat: CategoryPlan, overrides: dict[str, Any]) -> dict[str, Any] | None:
            # 写了 max_connections 才占渠道槽并按并行路数均摊；没写就保持原配置不限流。
            with channel_slot(model_cfg, parallel) as job_cfg:
                return execute_with_backoff(
                    lambda: execute_category(
                        job_cfg,
                        cat,
                        root=root,
                        bench_cfg=bench_cfg,
                        judge_cfg=judge_cfg,
                        overrides=overrides,
                        timeout_sec=timeout_sec,
                        adaptive=adaptive,
                        **harness_args,
                    ),
                    job_cfg,
                    category=cat.category,
                )

        with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="benchmine-cat") as pool:
            futures = []
            for cat in plan.categories:
                overrides = _category_overrides(cat, max_tasks_per_category)
                effective = overrides.get("limit_per_subject") or overrides.get("limit")
                print(f"  -> {cat.display_name}：{effective or '全部'} 题 × {cat.repeats} 次", flush=True)
                futures.append(pool.submit(_run_parallel, cat, overrides))
            for cat, future in zip(plan.categories, futures):
                res = future.result()
                if res is None:
                    skipped.append(cat.category)
                    continue
                categories.append(res)
                _print_category_result(cat, res)
        run_data = _finish_model_run(
            model_cfg, plan, categories, skipped, started_at, t0, root=root, profile=profile, **fingerprint_args,
        )
        return ModelRun(alias=model_cfg.alias, run_data=run_data, skipped=skipped)

    stopped_early = False
    for idx, cat in enumerate(plan.categories):
        if harness_cancel is not None and harness_cancel.is_set():
            raise HarnessError("harness-cancelled")
        # 提前停：跟上一个模型的分数区间已经分开，后面这些类目就缩水
        if early_stop and reference_run_data is not None and idx > 0 and not stopped_early:
            separated, reason = _check_early_stop(categories, reference_run_data)
            if separated:
                stopped_early = True
                _shrink_remaining(plan.categories[idx:])
                print(f"  ! 提前停：{reason}；剩下的类目少测几道", flush=True)
            elif categories:
                print(f"  · 继续测：{reason}", flush=True)
        if stopped_early and not cat.required and idx > 0:
            # 已经分出高下，可选类目干脆不测了
            skipped.append(cat.category)
            print(f"  - {cat.display_name}：提前停后跳过（必测类目仍会跑完）", flush=True)
            continue

        overrides = _category_overrides(cat, max_tasks_per_category)
        effective_limit = overrides.get("limit_per_subject") or overrides.get("limit")
        print(f"  -> {cat.display_name}：{effective_limit or '全部'} 题 × {cat.repeats} 次", flush=True)
        res = execute_with_backoff(
            lambda: execute_category(
                model_cfg,
                cat,
                root=root,
                bench_cfg=bench_cfg,
                judge_cfg=judge_cfg,
                overrides=overrides,
                timeout_sec=timeout_sec,
                adaptive=adaptive,
                **harness_args,
            ),
            model_cfg,
            category=cat.category,
        )
        if res is None:
            skipped.append(cat.category)
            continue
        categories.append(res)
        _print_category_result(cat, res)

    # 提前停的结果要记进成绩单，不然事后看不懂为什么后面的类题量这么少
    run_data = _finish_model_run(
        model_cfg, plan, categories, skipped, started_at, t0,
        root=root, profile=profile, stopped_early=stopped_early, harness=harness, **fingerprint_args,
    )
    return ModelRun(alias=model_cfg.alias, run_data=run_data, skipped=skipped)


def _bench_version_label(root: Path) -> str:
    """读当前题库版本号，读不到时返回空字符串（不因为版本文件出问题而影响测评）。"""
    try:
        from benchmine.bench_version import load_version

        return str(load_version(root).get("version") or "")
    except Exception as exc:  # noqa: BLE001 - 版本号只是记录用，出错不应该挡住测评
        logger.warning("读题库版本号失败，本次不记：%s", exc)
        return ""


def _bench_fingerprint(root: Path, *, public_cfg: dict[str, Any] | None = None) -> str:
    """现场算一次题库指纹（题面算在内），跟版本号一起记进每次成绩。

    版本号是人工打的标签，两次都叫 2026.12.09-r1 不代表题目内容没变；
    指纹变了就说明题面真的动了，跨版本比分数时才有据可查。
    """
    try:
        from benchmine.bench_version import question_fingerprint

        cfg = load_benchmarks_config(root) if public_cfg is None else {
            "public": public_cfg.get("public"), "tiers": public_cfg.get("tiers"),
        }
        return str(question_fingerprint(root, cfg))
    except Exception as exc:  # noqa: BLE001 - 指纹只是记录用，出错不应该挡住测评
        logger.warning("算题库指纹失败，本次不记：%s", exc)
        return ""


def record_run_history(
    run_data: dict[str, Any],
    *,
    root: Path,
    bench_cfg: dict[str, Any],
    store: HistoryStore | None = None,
) -> Path:
    """把一份成绩单写进本地 SQLite 历史库，返回历史库路径。

    run_key 用「模型 + 开始时间」拼出来，同一次运行重复写入时会覆盖旧记录，不会记两遍。
    """
    if store is None:
        with HistoryStore(_history_db_path(root, bench_cfg)) as local_store:
            return record_run_history(run_data, root=root, bench_cfg=bench_cfg, store=local_store)
    run_key = str(run_data.get("run_key") or f"{run_data.get('model_alias')}|{run_data.get('started_at')}|{run_data.get('tier')}")
    store.record_run(
        run_data,
        run_key=run_key,
        tier=str(run_data.get("tier", "")),
        purpose=str(run_data.get("purpose", "")),
    )
    return store.db_path


def _history_db_path(root: Path, bench_cfg: dict[str, Any]) -> Path:
    from benchmine.history import default_db_path

    return default_db_path(root, bench_cfg)


# ==============================================================================
# 渲染：对比表、环境错误清单、每类该用谁
# ==============================================================================


def _pct(score: Any) -> str:
    return "-" if score is None else f"{float(score) * 100:.1f}%"


def _dropped_task_ids(cat: dict[str, Any] | None) -> frozenset[str]:
    """一个类目里「因为环境问题没测成」的题号集合（从环境错误记录里还原）。"""
    ids = {
        str(rec.get("task_id") or "").strip()
        for rec in ((cat or {}).get("env_error_records") or [])
        if str(rec.get("task_id") or "").strip()
    }
    return frozenset(ids)


def build_comparison(runs: list[ModelRun]) -> list[dict[str, Any]]:
    """逐类目比较各模型分数，给出「每类该用谁」和领先幅度（百分点）。

    只有真测到分数的模型参与比较；因为环境错误没测成的类目标 "-"，不会把谁拖低。

    题数或题号不一样的类目不判定冠亚：提前停会给后面的模型减题、跳类目，
    12 道题的 90% 和 6 道题的 100% 没法直接比高低，这种行只把分数和题数列出来。
    """
    rows: list[dict[str, Any]] = []
    all_categories: list[str] = []
    for run in runs:
        for cat in run.run_data.get("categories") or []:
            if cat["category"] not in all_categories:
                all_categories.append(cat["category"])

    for category in all_categories:
        per_model: dict[str, float | None] = {}
        counts: dict[str, int] = {}
        notes: dict[str, str] = {}
        measured_runs: dict[str, dict[str, Any]] = {}
        display_name = category
        for run in runs:
            cat = next((c for c in run.run_data.get("categories") or [] if c["category"] == category), None)
            display_name = str((cat or {}).get("display_name") or display_name)
            per_model[run.alias] = float(cat["score"]) if (cat and cat.get("score_measured")) else None
            if cat and cat.get("score_measured"):
                counts[run.alias] = int(cat.get("graded_task_count") or cat.get("task_count") or 0)
                measured_runs[run.alias] = cat
            elif cat is not None:
                # 没测到成绩时说清原因：有效题太少是「无结论」，其他是这一类根本没跑成
                notes[run.alias] = "无结论" if cat.get("insufficient_samples") or cat.get("no_conclusion_reason") else "未测到"
        measured = {alias: score for alias, score in per_model.items() if score is not None}
        # 题数一致只能证明「同为 8 道」，不能证明是同一套题：
        # A 超时掉了 q1/q2、B 超时掉了 q7/q8 时，两边比的根本不是同一批题，
        # 而「超时多的那边剩下的正好是易题」恰好会把分数和排名抬高。
        # 所以比高低只在「各模型都判过分的同一批题」上算（common_scores）。
        same_questions = len(set(counts.values())) <= 1 and len(_dropped_sets(measured_runs)) <= 1
        common_scores, common_count = _common_question_scores(measured_runs)
        if measured_runs and not all(cat.get("question_scores") for cat in measured_runs.values()):
            # 老成绩单没有逐题分：退回旧口径（题数与剔除题号都一致才当同一批题）
            common_scores = dict(measured) if same_questions else {}
            common_count = next(iter(counts.values()), 0) if same_questions else 0
        winner = max(common_scores, key=lambda a: common_scores[a]) if common_scores else None
        second = sorted(common_scores.values())[-2] if len(common_scores) >= 2 else None
        rows.append(
            {
                "category": category,
                "display_name": display_name,
                "scores": per_model,
                "task_counts": counts,
                "notes": notes,
                "same_questions": same_questions,
                "has_question_scores": bool(measured_runs)
                and all(cat.get("question_scores") for cat in measured_runs.values()),
                # 同批题上的分与题数：比较、排名和总分都用它；scores 里的原始分保留不动
                "common_scores": common_scores,
                "common_count": common_count,
                "winner": winner,
                "gap_pp": round((common_scores[winner] - second) * 100, 2) if winner and second is not None else None,
            }
        )
    return rows


def _dropped_sets(measured_runs: dict[str, dict[str, Any]]) -> set[frozenset[str]]:
    """参与比较的模型各自「没测成的题号集合」有几种（一种 = 剔除的是同一批题）。"""
    return {_dropped_task_ids(cat) for cat in measured_runs.values()}


def _common_question_scores(
    measured_runs: dict[str, dict[str, Any]],
) -> tuple[dict[str, float], int]:
    """在「各模型都判过分的同一批题」上重算各模型分数，返回 ({别名: 分}, 同批题数)。

    为什么不能拿各自的原始分直接比：A 超时掉 q1/q2、B 超时掉 q7/q8 时，
    两边各自「判过分的题」不是同一套，9 题 100% 和 8 题 100% 不可比。
    取大家都判过分的交集、按同一批题重算，比的才是同一套题。
    老成绩单没有逐题分时返回 ({}, 0)，由调用方退回旧口径。
    """
    if not measured_runs:
        return {}, 0
    id_sets = []
    for cat in measured_runs.values():
        question_scores = cat.get("question_scores")
        if not question_scores:
            return {}, 0
        id_sets.append(set(question_scores.keys()))
    common = set.intersection(*id_sets) if id_sets else set()
    if not common:
        return {}, 0
    scores: dict[str, float] = {}
    for alias, cat in measured_runs.items():
        question_scores = cat["question_scores"]
        scores[alias] = round(sum(float(question_scores[t]) for t in common) / len(common), 4)
    return scores, len(common)


def _ranked_aliases(runs: list[ModelRun]) -> list[str]:
    """参与总分排名的模型：本轮至少有一类测到成绩。整轮没测到的不能连累别人的总分。"""
    return [
        r.alias for r in runs if any(c.get("score_measured") for c in r.run_data.get("categories") or [])
    ]


def shared_categories(runs: list[ModelRun]) -> list[str]:
    """哪些类目是「参与排名的模型都在同一批题上判过分」的（可以同题同量相比）。"""
    aliases = _ranked_aliases(runs)
    shared: list[str] = []
    for row in build_comparison(runs):
        if not aliases or len(row.get("common_scores") or {}) != len(aliases):
            continue
        shared.append(row["category"])
    return shared


def common_category_scores(runs: list[ModelRun]) -> dict[str, float]:
    """总分：只拿「每个模型都在同一批题上判过分」的类目，按同批题分数求平均。

    提前停以后，后面的模型类目更少、题量更小；就算题量一样，各自超时掉的题
    也可能不是同一批。直接拿各自的原始总分比就是在比不同的题，所以这里一律按
    「各模型都判过分的同一批题」上的分数算。
    """
    aliases = _ranked_aliases(runs)
    totals: dict[str, float] = {}
    per_alias: dict[str, list[float]] = {alias: [] for alias in aliases}
    for row in build_comparison(runs):
        common = row.get("common_scores") or {}
        if len(common) != len(aliases):
            continue
        for alias, score in common.items():
            per_alias[alias].append(float(score))
    for alias, scores in per_alias.items():
        if scores:
            totals[alias] = round(sum(scores) / len(scores), 4)
    return totals


def _graded_detail(cat: dict[str, Any]) -> str:
    """一个类目的「做对 X / 判分 Y，超时未测 Z（共 N）」。

    客观题（逐题分都是 0/1）写做对几道；写作、GraphWalks 这类逐题带小数分的写得分。
    判分 Y = 进分母的题数（含补跑仍超时记 0 的）；超时未测 Z = 补跑仍超时的题数；
    因环境错误没测成的（不计分）另写在后面。
    """
    question_scores = {str(k): float(v) for k, v in (cat.get("question_scores") or {}).items()}
    total = int(cat.get("task_count") or 0)
    graded = int(cat.get("graded_task_count") or len(question_scores) or 0)
    still_timeout = sum(
        1 for rec in (cat.get("timeout_retries") or []) if rec.get("outcome") == "still_timeout"
    )
    scored_ids = set(question_scores)
    truncated = len({r.get("task_id") for r in cat.get("truncated_records") or []} - scored_ids)
    untested = max(total - graded - truncated, 0)
    if question_scores:
        got = sum(question_scores.values())
        objective = all(abs(v - round(v)) < 1e-6 and 0 <= round(v) <= 1 for v in question_scores.values())
        lead = f"做对 {int(round(got))}" if objective else f"得分 {got:.1f}"
    else:
        # 老成绩单没有逐题分：拿平均分估个得分，至少把分母写清楚
        lead = f"得分 {(float(cat.get('score') or 0.0)) * graded:.1f}"
    line = f"{lead} / 判分 {graded}，超时未测 {still_timeout}（共 {total}）"
    if untested:
        line += f"；另 {untested} 题环境错误未测（不计分）"
    if truncated:
        line += f"；另 {truncated} 题回答被截断（不计分）"
    return line


def render_category_details(runs: list[ModelRun]) -> str:
    """逐类目逐模型写清「做对 X / 判分 Y，超时未测 Z（共 N）」与原始分。

    表里的分是同批题上的可比口径，这里把各自的原始分和分母保留下来，
    「9 题 100% 和 8 题 100%」不会再被看成同一个 100%。
    """
    aliases = [r.alias for r in runs]
    rows = build_comparison(runs)
    lines = ["各类目明细（做对/判分/超时未测；原始分 = 各自判分题上的分）："]
    for row in rows:
        lines.append(f"  {row['display_name']}")
        for alias in aliases:
            cat = None
            for run in runs:
                if run.alias != alias:
                    continue
                cat = next((c for c in run.run_data.get("categories") or [] if c["category"] == row["category"]), None)
            if cat is None:
                lines.append(f"    {alias}：没跑")
                continue
            raw = row["scores"].get(alias)
            raw_text = f"原始分 {_pct(raw)}" if raw is not None else (row.get("notes", {}).get(alias) or "没测到")
            lines.append(f"    {alias}：{_graded_detail(cat)}；{raw_text}")
        common = row.get("common_scores") or {}
        if common:
            parts = "、".join(f"{a} {_pct(common[a])}" for a in aliases if a in common)
            lines.append(f"    同批题 {row['common_count']} 题（各模型都判过分）：{parts}")
        elif any(row["scores"].get(a) is not None for a in aliases):
            lines.append("    同批题 0 题：没有各模型都判过分的题，不判高低")
    return "\n".join(lines)


def render_comparison_table(runs: list[ModelRun]) -> str:
    """把多份成绩单渲染成终端表格：每行一个类目，列出各模型分数与「该用谁」。

    表里的分数是「各模型都判过分的同一批题」上的可比口径，括号是同批题数；
    各自的原始分与「做对 X / 判分 Y，超时未测 Z（共 N）」在下方明细里保留。
    """
    aliases = [r.alias for r in runs]
    rows = build_comparison(runs)
    name_width = max(12, max((len(r["display_name"]) for r in rows), default=12))
    header = f"{'类目':<{name_width}} " + " ".join(f"{a:>12}" for a in aliases) + f"   {'该用谁':<12} {'领先':>7}"
    lines = [header, "-" * len(header)]
    for row in rows:
        # 表里列同批题上的分（可比口径）；括号是同批题数，各自分母见明细
        cells = []
        for alias in aliases:
            common = (row.get("common_scores") or {}).get(alias)
            score = row["scores"].get(alias)
            count = (row.get("task_counts") or {}).get(alias)
            if common is not None:
                cells.append(f"{common * 100:>7.1f}%({row['common_count']}题)")
            elif score is None:
                # 没分数时把原因写在表里（有效题太少 = 无结论），不能只留一个 "-" 让人猜
                note = (row.get("notes") or {}).get(alias)
                cells.append(f"{note:>12}" if note else f"{'-':>12}")
            else:
                cells.append(f"{score * 100:>7.1f}%({count}题)" if count else f"{score * 100:>7.1f}%")
        gap = "-" if row["gap_pp"] is None else f"{row['gap_pp']:.1f}pp"
        winner = row["winner"] or "-"
        if row["winner"] is None and any(row["scores"].get(a) is not None for a in aliases):
            winner = "无共同题" if row.get("has_question_scores") else "题数不同"
        lines.append(f"{row['display_name']:<{name_width}} {' '.join(cells)}   {winner:<12} {gap:>7}")

    # 总分：只按「每个模型都在同一批题上判过分」的类目算，保证比的是同一套题
    shared = shared_categories(runs)
    shared_totals = common_category_scores(runs)
    total_cells = []
    for run in runs:
        score = shared_totals.get(run.alias)
        total_cells.append(f"{_pct(score):>12}" if score is not None else f"{'-':>12}")
    overall_winner = max(shared_totals, key=lambda a: shared_totals[a]) if shared_totals else "-"
    if len(shared) < len(rows):
        label = f"总分（只算同批题的 {len(shared)} 类）"
    else:
        label = "总分（同批题平均）"
    lines.append(f"{label:<{name_width}} " + " ".join(total_cells) + f"   {overall_winner:<12} {'':>7}")

    unranked = [a for a in aliases if a not in _ranked_aliases(runs)]
    if unranked:
        lines.append(f"注：{'、'.join(unranked)} 本轮一类都没测到，不参与总分排名。")

    # 明细：把「做对 X / 判分 Y，超时未测 Z（共 N）」和原始分写清楚
    lines.append("")
    lines.append(render_category_details(runs))

    if any(row.get("winner") is None and any(row["scores"].get(a) is not None for a in aliases) for row in rows):
        lines.append("")
        lines.append("注：表里是同批题（各模型都判过分的题）上的分；没有共同判分题的类目不判「该用谁」。超时等没测成的题不记答错。")
    if len(shared) < len(rows):
        lines.append("注：总分只按各模型都在同一批题上判过的类目算，同批题数见明细。")

    lines.append("")
    lines.append(f"{'耗时(分钟)':<{name_width}} " + " ".join(f"{r.run_data['total_elapsed_sec'] / 60:>10.1f}" for r in runs))
    return "\n".join(lines)


def render_env_errors(runs: list[ModelRun]) -> str:
    """把所有「因为环境问题没测到」的题单独列出来（429 / 超时 / 连不上 / 被掐断 / 空输出）。

    这部分不计进分数（也不进分母），只提示哪些题需要重跑——设计稿里 DeepSeek 被限流拉低过分就是这个问题。
    """
    lines: list[str] = []
    total = 0
    for run in runs:
        for cat in run.run_data.get("categories") or []:
            records = cat.get("env_error_records") or []
            if not records:
                continue
            counts = cat.get("env_error_counts") or {}
            count_text = ", ".join(f"{k}×{v}" for k, v in counts.items()) or "未知类型"
            lines.append(
                f"[{run.alias}] {cat.get('display_name', cat['category'])}：{len(records)} 次环境问题（{count_text}）"
                f"，有效题 {cat.get('graded_task_count', 0)}/{cat.get('task_count', 0)}"
            )
            for rec in records[:5]:
                lines.append(f"    - 第 {rec.get('repeat', 0)} 次 {rec.get('kind')}：{str(rec.get('detail', ''))[:120]}")
            if len(records) > 5:
                lines.append(f"    - …另有 {len(records) - 5} 条")
            total += len(records)
    if not lines:
        return "本次没有出现环境错误（429 / 超时 / 连不上 / 被掐断 / 空输出 / 评委回复解析失败）。"
    lines.append(f"合计 {total} 次环境错误，已单独记录、不计入分数也不进分母；重跑同样的命令即可补上。")
    return "\n".join(lines)


def render_truncated(runs: list[ModelRun]) -> str:
    """单列撞输出上限、没写完的回答（不记答错、不进分母）。"""
    lines: list[str] = []
    for run in runs:
        for cat in run.run_data.get("categories") or []:
            records = cat.get("truncated_records") or []
            if not records:
                continue
            ids = "、".join(str(r.get("task_id")) for r in records)
            lines.append(f"[{run.alias}] {cat.get('display_name', cat['category'])}：{len(records)} 次（题 {ids}）")
    if not lines:
        return ""
    return "回答被输出上限截断（不记答错、不进分母）：\n" + "\n".join(lines)


def render_skipped(runs: list[ModelRun]) -> str:
    """列出因为缺题库等原因没跑的类目。"""
    skipped = [(r.alias, cat) for r in runs for cat in r.skipped]
    if not skipped:
        return ""
    return "未跑的类目：" + "、".join(f"{alias}/{cat}" for alias, cat in skipped)


def render_judge_notes(runs: list[ModelRun]) -> str:
    """把「评委与被测模型同厂家/同模型」这类提醒也打到对比输出里。

    只藏在 JSON 里等于没说：看表的人不知道这一列的分要打折。
    """
    lines: list[str] = []
    for run in runs:
        for cat in run.run_data.get("categories") or []:
            note = str(cat.get("judge_note") or "").strip()
            if note:
                lines.append(f"[{run.alias}] {cat.get('display_name', cat.get('category', ''))}：{note}")
    if not lines:
        return ""
    return "评委提醒：\n" + "\n".join(lines)


def render_timeout_retries(runs: list[ModelRun]) -> str:
    """把超时补跑的题单列出来：每题为什么超时、补跑结果（含每次请求耗时/重试/输出量）。"""
    lines: list[str] = []
    for run in runs:
        for cat in run.run_data.get("categories") or []:
            for rec in cat.get("timeout_retries") or []:
                outcome = {
                    "recovered": "补跑完成，按补跑结果计分",
                    "still_timeout": "补跑仍超时，算没做出来（进分母记 0）",
                    "retry_env_error": "补跑撞上环境错误，不计分",
                    "retry_missing": "补跑没拿到样本，不计分",
                    "retry_truncated": "补跑回答被截断，不计分",
                }.get(str(rec.get("outcome")), str(rec.get("outcome")))
                first = rec.get("first_pass") or {}
                calls = first.get("calls") or []
                call_bits = "、".join(
                    f"请求 {c.get('elapsed_sec', 0):g}s/输出 {c.get('output_chars', 0)} 字"
                    + (f"/重试 {c['retries']} 次（{c.get('retry_reason', '')[:40]}）" if c.get("retries") else "")
                    for c in calls
                )
                hung = first.get("hung_sec")
                hung_text = f"，最后一次请求挂 {hung:g}s 没回来" if hung else ""
                lines.append(
                    f"[{run.alias}] {cat.get('display_name', cat.get('category', ''))} "
                    f"题 {rec.get('task_id')}：{outcome}；{call_bits or '没有已完成的请求'}{hung_text}"
                )
    if not lines:
        return ""
    return "超时补跑（放宽时限再跑一次，仍超时才记 0）：\n" + "\n".join(lines)


def summarize(runs: list[ModelRun], *, plan: TestPlan | None = None) -> str:
    """一次 compare 的完整终端输出：计划、对比表、评委提醒、环境错误、没跑的类目。"""
    blocks: list[str] = []
    if plan is not None:
        blocks.append(describe_plan(plan))
    if plan is not None and plan.tier == "quick":
        blocks.append("快筛只用于淘汰明显掉队的模型，不能拿这次分数做最终排名。")
    harness_labels = [f"  {run.alias}  {run_model_label(run.run_data)}" for run in runs if run.run_data.get("harness")]
    if harness_labels:
        blocks.append("Harness 运行身份\n" + "\n".join(harness_labels))
    blocks.append(render_comparison_table(runs))
    timeout_lines = [
        f"  - {r.alias}：超时率 {float(r.run_data.get('timeout_rate') or 0) * 100:.1f}%"
        f"（{r.run_data.get('timeout_count', 0)}/{r.run_data.get('timeout_total', 0)} 样本）"
        for r in runs
    ]
    if timeout_lines:
        blocks.append("超时率（单列，不进总分）：\n" + "\n".join(timeout_lines))
    judge_notes = render_judge_notes(runs)
    if judge_notes:
        blocks.append(judge_notes)
    timeout_notes = render_timeout_retries(runs)
    if timeout_notes:
        blocks.append(timeout_notes)
    truncated_notes = render_truncated(runs)
    if truncated_notes:
        blocks.append(truncated_notes)
    blocks.append("环境错误（不计分）：\n" + render_env_errors(runs))
    skipped_text = render_skipped(runs)
    if skipped_text:
        blocks.append(skipped_text)
    blocks.append(f"成绩已写入本地历史库；用 benchmine history 回看。生成时间 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return "\n\n".join(blocks)
