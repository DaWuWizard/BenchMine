"""命令行入口：把「用途设置、对比测评、历史回看」串成大巫日常用的几个命令。

日常只用三个命令（设计稿第 1 节）：
  benchmine setup            第一次跑时回答一次「拿模型干什么、能花多少时间和额度」
  benchmine compare 模型…    按用途自动挑类目和题数，跑完给一张「每类该用谁」的表
  benchmine history 模型     在终端看这个模型历次成绩

维护用命令（不常用）：
  benchmine run 模型         全量档：所有类目全部题目都跑一遍
  benchmine diff A.json B.json  比同一模型两次重跑的分数差，看稳不稳
  benchmine merge / calibrate-judge  合并分批结果、校准评委

环境错误（429 / 超时 / 连不上）在 compare 和 run 的输出里单独列出，不计入分数。
每次运行都会写进本地 SQLite 历史库（runs/history.sqlite）。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Lock, current_thread, main_thread
from typing import Any

from benchmine.compare_runner import (
    ModelRun,
    record_run_history,
    run_model_plan,
    summarize,
)
from benchmine.config import LIVECODEBENCH_DISABLED_REASON, ModelConfig, load_benchmarks_config, load_models_config
from benchmine.harnesses import NAMES as HARNESS_NAMES, TEXT_SUITES, capture_scopes
from benchmine.harnesses.commands import compare_targets, run_command as run_harness_command, setup_smoke
from benchmine.harnesses.process import CancelSignal, HarnessError, ProcessScope
from benchmine.history import HistoryStore, default_db_path, render_history_table
from benchmine.launcher import launch_detached
from benchmine.net import ensure_local_bypass, is_local_url
from benchmine.plan import build_plan, describe_plan
from benchmine.quick import (
    VERDICT_DEGRADED,
    anchors_rel_path,
    judge_verdict,
    load_anchor_set,
    load_baseline,
    measure_baseline,
    per_question_diff,
    render_quick_report,
    run_anchor_set,
    run_drawing_question,
    save_baseline,
    subset_key,
)
from benchmine.profile import (
    PURPOSE_CHOICES,
    ask_profile,
    ensure_profile,
    load_profile,
    save_profile,
)
from benchmine.scheduler import quota_gate, quota_pool_key
from benchmine.report import compare_two_runs, save_run_outputs

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    """配置统一日志格式（错误级别包含完整上下文与堆栈）。"""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _resolve_root(root_arg: str | None) -> Path:
    """定位项目根目录，默认取当前工作目录或包所在上级目录。"""
    if root_arg:
        return Path(root_arg).expanduser().resolve()
    cwd = Path.cwd()
    if (cwd / "configs" / "models.yaml").is_file():
        return cwd
    return Path(__file__).resolve().parents[2]


# ==============================================================================
# launch：统一后台启动入口（包装层负责写 EXIT 行）
# ==============================================================================


def _cmd_launch(args: argparse.Namespace, root: Path) -> int:
    """脱离当前会话跑一条 benchmine 命令；退出码和耗时写在日志末尾。"""
    argv = list(args.argv or [])
    if not argv or argv[0].startswith("-"):
        print("用法：benchmine launch [--log 日志路径] compare|run|quick …", file=sys.stderr)
        return 2
    if args.log:
        log_path = Path(args.log).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = root / "runs" / "launch" / f"{stamp}-{argv[0]}.log"
    command = [sys.executable, "-m", "benchmine.cli", "--root", str(root), *argv]
    pid = launch_detached(command, log_path, root=root)
    print(f"评测已在后台启动：PID={pid}")
    print(f"日志：{log_path}（结束后末尾会出现 EXIT=… 和耗时）")
    return 0


# ==============================================================================
# setup：第一次跑时问一次用途和预算
# ==============================================================================


def _cmd_setup(args: argparse.Namespace, root: Path, scopes: Mapping[str, ProcessScope] | None = None) -> int:
    """回答一次「主要拿模型干什么、能花多少时间和额度」，存进 configs/profile.yaml。"""
    profile = ensure_profile(
        root,
        interactive=not args.yes,
        purposes=args.purpose,
        time_budget_min=args.time_budget_min,
        quota_budget_usd=args.quota_budget_usd,
    )
    path = save_profile(profile, root)
    print(f"用途设置已保存到 {path}")
    print(f"  主要用途：{'、'.join(PURPOSE_CHOICES[p] for p in profile.purposes)}")
    print(f"  时间预算：{profile.time_budget_min} 分钟")
    print(f"  额度预算：{profile.quota_budget_usd:.2f} 美元")
    print("之后每次 compare 都会按这份设置自动挑类目和题数；改主意随时再跑一次 benchmine setup。")
    return setup_smoke(args, scopes) if scopes is not None else 0


# ==============================================================================
# compare：按用途和预算跑多个模型，给出对比表
# ==============================================================================


def _filter_models(models: dict[str, Any], wanted: list[str]) -> tuple[list[Any], list[str]]:
    """把命令行给的模型别名对上配置；对不上的单独报出来。"""
    found = [models[a] for a in wanted if a in models]
    unknown = [a for a in wanted if a not in models]
    return found, unknown


def db_path_if_exists(root: Path, bench_cfg: dict[str, Any]) -> Path:
    """历史库路径（不存在时 HistoryStore 会自己建，这里只是个约定）。"""
    return default_db_path(root, bench_cfg)


def _cmd_compare(
    args: argparse.Namespace, root: Path, *, scopes: Mapping[str, ProcessScope] | None = None,
    cancel: CancelSignal | None = None,
) -> int:
    """跑一次多模型对比：默认是「对比」档，--deep 是「决胜」档。"""
    harness_entries = args.harness or []
    only = args.only
    bench_cfg = load_benchmarks_config(root)
    if harness_entries:
        unsupported = set(only or ()) - TEXT_SUITES
        if unsupported:
            print(f"Harness 不支持这些类目：{', '.join(sorted(unsupported))}", file=sys.stderr)
            return 2
        for suite in only or ():
            if ((bench_cfg.get("public") or {}).get(suite) or {}).get("enabled") is False:
                print(f"公开类目已停用：{suite}", file=sys.stderr)
                return 2
        only = only or sorted(TEXT_SUITES)
        # The shared public plan must never use personal sources even when an
        # API model participates and private/local.yaml provides an override.
        bench_cfg.pop("personal", None)
    models, judge_cfg = load_models_config(root) if args.models else ({}, None)
    wanted, unknown = _filter_models(models, args.models)
    if unknown:
        print(f"未知模型 {', '.join(unknown)}，可选: {', '.join(models.keys())}", file=sys.stderr)
        return 2

    # 决胜档只跑对比档前三：按同版本对比成绩挑，不改并发调度代码。
    if not harness_entries and (args.deep or args.tier == "deep"):
        from benchmine.plan import pick_deep_models

        runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
        kept, note = pick_deep_models([m.alias for m in wanted], runs_dir, bench_cfg, limit=3)
        if kept and len(kept) < len(wanted):
            print(note)
            wanted = [models[alias] for alias in kept]
    profile_args = dict(
        purposes=args.purpose,
        time_budget_min=args.time_budget_min,
        quota_budget_usd=args.quota_budget_usd,
    )
    if harness_entries:
        profile = ask_profile(interactive=False, **profile_args)
    else:
        profile = ensure_profile(root, interactive=not args.yes and not args.non_interactive, **profile_args)
    tier = "deep" if args.deep else (args.tier or None)
    plan = build_plan(
        profile,
        tier=tier or "default",
        bench_cfg=bench_cfg,
        only=only,
        # 档位题量默认不按 profile 里的时间预算砍；本次命令明确给了预算才裁剪
        fit_budget=args.time_budget_min is not None,
    )
    if not plan.categories:
        print(describe_plan(plan))
        return 0

    if harness_entries:
        assert scopes is not None
        targets, harness_models = compare_targets(harness_entries, scopes)
        if set(targets) & {model.alias for model in wanted}:
            raise HarnessError("harness-alias-conflict")
        wanted.extend(harness_models)
    if plan.tier in ("default", "quick"):
        from benchmine.discrimination import apply_to_plan

        apply_to_plan(plan, root, bench_cfg)
    # 预算模式：给了时间或花费上限就在这个上限内挑最有用的类目和题量
    budget_result = None
    if args.budget_min or args.budget_usd:
        from benchmine.adaptive import fit_to_budget, task_stats
        from benchmine.history import HistoryStore as _Store

        with _Store(db_path_if_exists(root, bench_cfg)) as _s:
            stats = task_stats(_s)
        budget_result = fit_to_budget(
            plan,
            # 只给了花费上限时，不能顺手拿 profile 的时间预算把题砍掉
            time_budget_min=args.budget_min,
            cost_budget_usd=args.budget_usd,
            stats=stats,
        )
        plan = budget_result.plan

    print(describe_plan(plan))
    print(f"用途：{'、'.join(profile.purposes)}")
    if budget_result is not None:
        limits = [f"{args.budget_min:g} 分钟"] if args.budget_min else []
        limits += [f"${args.budget_usd:.2f}"] if args.budget_usd else []
        print(f"预算模式：上限 {' / '.join(limits)}")
        from benchmine.adaptive import describe_adaptive

        note = describe_adaptive(plan, budget_result)
        if note:
            print(note)

    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = default_db_path(root, bench_cfg)

    def _model_kwargs(model_cfg: ModelConfig) -> dict[str, Any]:
        kwargs = dict(
            root=root,
            bench_cfg=bench_cfg,
            judge_cfg=judge_cfg,
            profile=profile,
            max_tasks_per_category=args.max_tasks,
            category_timeout_sec=(args.category_timeout_min * 60) if args.category_timeout_min else None,
            adaptive=bool(args.adaptive),
            early_stop=bool(args.early_stop),
        )
        if harness_entries:
            kwargs.update(harness=targets.get(model_cfg.alias), harness_cancel=cancel, public_only_fingerprint=True)
        return kwargs

    def _plan_for_model(model_cfg: ModelConfig, done: list[ModelRun]) -> Any:
        # 提前停：前面几个模型的分数区间已经分开，后面的模型少测一点
        if not args.early_stop or not done:
            return plan
        from benchmine.adaptive import collect_scores, intervals_separated, reduced_plan

        separated, reason = intervals_separated(collect_scores([r.run_data for r in done]))
        if separated:
            reduced = reduced_plan(plan)
            print(f"\n提前停：{reason}；后面的模型改用缩水计划（约 {reduced.estimated_min} 分钟）")
            return reduced
        print(f"\n不早停：{reason}")
        return plan

    def _persist(model_run: ModelRun, store: HistoryStore) -> None:
        # 若首轮借了旧题库的逐题结果筛题，把这句话写进成绩单；旧成绩不进任何分数/排名
        screening_notes = [n for n in plan.notes if "筛题参考了旧版本" in n]
        if screening_notes:
            model_run.run_data["screening_notes"] = list(dict.fromkeys(screening_notes))
        json_path, md_path = save_run_outputs(model_run.run_data, runs_dir, tag=args.tag or "")
        record_run_history(model_run.run_data, root=root, bench_cfg=bench_cfg, store=store)
        print(f"  成绩单: {json_path.name} / {md_path.name}")

    # 默认完全保守：没在 models.yaml 里显式配额度池/并发数就保持一个接一个跑。
    # 显式配置后，不同额度池的模型并行、同池排队；提前停要按上一个模型的结果裁剪计划，仍然串行。
    opt_in = any(
        cfg.quota_pool or cfg.category_parallelism > 1 or (cfg.max_connections or 1) > 1
        for cfg in wanted
    )
    runs: list[ModelRun] = []
    persist_lock = Lock()
    with HistoryStore(db_path) as store:
        if args.early_stop or not opt_in or harness_entries:
            for model_cfg in wanted:
                if cancel is not None and cancel.is_set():
                    raise HarnessError("harness-cancelled")
                kwargs = _model_kwargs(model_cfg)
                kwargs["reference_run_data"] = runs[-1].run_data if runs else None
                model_run = run_model_plan(model_cfg, _plan_for_model(model_cfg, runs), **kwargs)
                _persist(model_run, store)
                runs.append(model_run)
        else:
            def _run_one(model_cfg: ModelConfig) -> ModelRun:
                # 同额度池串行、不同池并行；通道连接上限由类目调度层继续细分。
                with quota_gate.hold(quota_pool_key(model_cfg)):
                    model_run = run_model_plan(model_cfg, plan, **_model_kwargs(model_cfg))
                # 跟串行分支一样，每个模型一跑完就落盘；任何一个模型失败都不会
                # 让已经跑完的成绩单/历史记录跟着丢。历史库与输出文件写入加锁串行化。
                with persist_lock:
                    _persist(model_run, store)
                return model_run

            with ThreadPoolExecutor(max_workers=min(len(wanted), 8), thread_name_prefix="benchmine-model") as pool:
                futures = [pool.submit(_run_one, model_cfg) for model_cfg in wanted]
                runs = [future.result() for future in futures]

    print("\n" + summarize(runs, plan=plan))
    return 0


# ==============================================================================
# run：全量档（老命令，所有类目全部题目）
# ==============================================================================


def _cmd_run(args: argparse.Namespace, root: Path) -> int:
    """全量档跑一个模型：所有类目、全部题目，结果同样进对比表和 SQLite 历史。"""
    models, judge_cfg = load_models_config(root)
    if args.model not in models:
        print(f"未知模型 {args.model!r}，可选: {', '.join(models.keys())}", file=sys.stderr)
        return 2

    bench_cfg = load_benchmarks_config(root)
    profile = load_profile(root)
    only = list(args.only) if args.only else None
    if args.public_only or args.personal_only:
        # --public-only / --personal-only：按层收窄类目
        from benchmine.plan import CATEGORY_BY_ID

        keep = "public" if args.public_only else "personal"
        only = [c for c in (only or [s.category for s in CATEGORY_BY_ID.values()]) if CATEGORY_BY_ID[c].layer == keep]

    plan = build_plan(profile, tier="full", bench_cfg=bench_cfg, only=only, fit_budget=False)
    print(describe_plan(plan))
    if not plan.categories:
        return 0

    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = models[args.model]
    with HistoryStore(default_db_path(root, bench_cfg)) as store:
        model_run = run_model_plan(
            model_cfg,
            plan,
            root=root,
            bench_cfg=bench_cfg,
            judge_cfg=judge_cfg,
            profile=profile,
            max_tasks_per_category=args.max_tasks,
            category_timeout_sec=(args.category_timeout_min * 60) if getattr(args, "category_timeout_min", None) else None,
        )
        json_path, md_path = save_run_outputs(model_run.run_data, runs_dir, tag=args.tag or "")
        record_run_history(model_run.run_data, root=root, bench_cfg=bench_cfg, store=store)
    print(f"测评完成！JSON: {json_path}\n成绩单: {md_path}")
    print("\n" + summarize([model_run], plan=plan))
    return 0


# ==============================================================================
# report：生成带趋势线的网页报告
# ==============================================================================


def _cmd_report(args: argparse.Namespace, root: Path) -> int:
    """把本地历史库里的成绩画成一个 HTML 报告（自包含、不联网）。"""
    from benchmine.web_report import write_report

    bench_cfg = load_benchmarks_config(root)
    db_path = default_db_path(root, bench_cfg)
    if not db_path.is_file():
        print(f"还没有历史库（{db_path}）；先跑一次 benchmine compare 或 benchmine run。")
        return 1

    try:
        out_path = write_report(root, bench_cfg, aliases=args.models or None, tag=args.tag or "")
    except Exception as exc:  # noqa: BLE001 - 报告只是展示层，出错就说清楚
        print(f"生成报告失败：{exc}", file=sys.stderr)
        return 1

    print(f"网页报告已生成：{out_path}")
    print("用浏览器打开就能看（文件自带样式，不需要联网）。")
    if args.open:
        try:
            import webbrowser

            webbrowser.open(out_path.as_uri())
        except Exception as exc:  # noqa: BLE001 - 打不开就算了，文件已经写了
            print(f"（没能在浏览器里自动打开：{exc}）")
    return 0


# ==============================================================================
# history：回看本地历史库
# ==============================================================================


def _cmd_history(args: argparse.Namespace, root: Path) -> int:
    """在终端看某个模型（或所有模型）的历次成绩与环境错误。"""
    bench_cfg = load_benchmarks_config(root)
    db_path = default_db_path(root, bench_cfg)
    if not db_path.is_file():
        print(f"还没有历史库（{db_path}）；先跑一次 benchmine compare 或 benchmine run。")
        return 1

    with HistoryStore(db_path) as store:
        if args.env_errors:
            records = store.env_errors()
            if not records:
                print("历史库里没有环境错误记录。")
                return 0
            print(f"{'时间':<20} {'模型':<10} {'类目':<20} {'题目':<12} {'类型':<14} 说明")
            print("-" * 100)
            for rec in records[-50:]:
                print(
                    f"{str(rec.get('finished_at', ''))[:19]:<20} {str(rec.get('model_alias', '')):<10} "
                    f"{str(rec.get('category', '')):<20} {str(rec.get('task_id', ''))[:11]:<12} "
                    f"{str(rec.get('kind', '')):<14} {str(rec.get('detail', ''))[:40]}"
                )
            print(f"\n共 {len(records)} 条环境错误（429 / 超时 / 连接失败 / 被掐断 / 空输出），都不计分数也不进分母，可重跑补上。")
            return 0

        if args.model:
            runs = store.query_runs(args.model, limit=args.limit)
            if not runs:
                print(f"模型 {args.model!r} 还没有历史记录。")
                return 1
            print(render_history_table(runs, store))
            latest = runs[0]
            print(f"\n最近一次（{latest['finished_at']}）各类目：")
            for cat in store.run_categories(int(latest["id"])):
                score = cat.get("score")
                score_text = (
                    "无结论"
                    if not cat.get("score_measured")
                    else ("-" if score is None else f"{score * 100:.1f}%")
                )
                print(
                    f"  - {cat['display_name'] or cat['category']}：{score_text}"
                    f"（{cat.get('graded_task_count')}/{cat.get('task_count')} 题测到，"
                    f"答错 {cat.get('errors', 0)} 次，环境错误 {cat.get('env_errors', 0)} 次）"
                )
            if args.trend:
                print(f"\n分数变化（旧 -> 新）：")
                for point in store.score_trend(args.model, limit=args.limit):
                    print(f"  {str(point['finished_at'])[:19]}  {point['score'] * 100:.1f}%")
            return 0

        runs = store.query_runs(limit=args.limit)
        print(render_history_table(runs, store))
        print(f"\n用 benchmine history 模型别名 看单个模型的历次成绩。")
    return 0


# ==============================================================================
# quick：锚点题快速体检（设计稿第 3 节）
# ==============================================================================


def _cmd_quick(args: argparse.Namespace, root: Path) -> int:
    """跑一次 20 题锚点体检：和基线比、看「以前对现在错」、跑画图题、报延迟与输出长度。"""
    models, judge_cfg = load_models_config(root)
    bench_cfg = load_benchmarks_config(root)
    quick_cfg = dict(bench_cfg.get("quick") or {})

    if args.model not in models:
        print(f"未知模型 {args.model!r}，可选: {', '.join(models.keys())}", file=sys.stderr)
        return 2
    base_cfg = models[args.model]

    try:
        anchor_set = load_anchor_set(root, bench_cfg)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        print(
            f"锚点题是 private/ 下的私人题（不入库），自己准备一份：\n"
            f"  {anchors_rel_path(bench_cfg)}：写 params（锁死的参数）和 tasks（约 20 道，每题给 id / prompt / 判分标准）"
        )
        return 1

    channel = str(args.channel or "").strip()
    if channel:
        model_cfg = base_cfg.on_channel(channel)
    else:
        model_cfg = base_cfg
        channel = base_cfg.channel

    # --only A01 A02：只跑指定的几道题（小样本试跑用）
    chosen_tasks: list[dict[str, Any]] | None = None
    if args.only:
        wanted = {str(x).upper() for x in args.only}
        chosen_tasks = [t for t in anchor_set.tasks if str(t.get("id", "")).upper() in wanted]
        missing = wanted - {str(t.get("id", "")).upper() for t in chosen_tasks}
        if missing:
            print(f"锚点题里没有这些题号：{', '.join(sorted(missing))}", file=sys.stderr)
            return 2
        if not chosen_tasks:
            print("--only 没选中任何锚点题", file=sys.stderr)
            return 2
        print(f"只跑选中的 {len(chosen_tasks)} 道题：{', '.join(str(t['id']) for t in chosen_tasks)}")

    print(f"锚点题：{anchor_set.count} 道（{anchor_set.source.name}，指纹 {anchor_set.fingerprint or '-'}）")
    print(f"锁死参数：温度 {anchor_set.params.get('temperature')}、最长输出 {anchor_set.params.get('max_tokens')}、超时 {anchor_set.params.get('timeout_sec')}s")

    store_path = default_db_path(root, bench_cfg)
    baseline_runs = int(args.baseline_runs or quick_cfg.get("baseline_runs") or 3)

    with HistoryStore(store_path) as store:
        # --baseline：连跑几次，量出这个模型正常波动范围（设计稿要求头一次先量噪声）
        if args.baseline:
            print(f"\n连跑 {baseline_runs} 次量基线噪声（同一个模型同一条渠道分开记）……")
            baseline = measure_baseline(
                model_cfg, anchor_set, runs=baseline_runs, channel=channel, tasks=chosen_tasks, root=root
            )
            save_baseline(baseline, store)
            print(
                f"基线已存：{baseline.mean_score * 100:.1f}% ± {baseline.std_score * 100:.1f}%"
                f"（{baseline.runs} 次，平均延迟 {baseline.mean_latency_sec:.1f}s）"
            )
            if not args.skip_run:
                print("（接着跑一次正式 quick）")
            else:
                return 0

        # 基线只认「同一套题」：--only 跑子集时找的是这个子集的基线，找不到就按没有基线处理
        run_task_key = subset_key(chosen_tasks if chosen_tasks else anchor_set.tasks)
        baseline = load_baseline(store, base_cfg.alias, channel, task_key=run_task_key)
        if baseline is None and chosen_tasks:
            print(
                f"这个题子集（{len(chosen_tasks)} 道）还没有基线，本次不做降智结论；"
                f"要判降质请用 --baseline 量一次同题集的基线（或去掉 --only 跑全量）。"
            )
        # 上一次 quick 的逐题成绩，用来算「以前对现在错」
        previous = store.latest_run(base_cfg.alias, category="anchors", tier="quick", channel=channel)
        previous_items = store.item_results(int(previous["id"]), category="anchors") if previous else []
        # 上一次只跑了部分题时，逐题对比也只能在两边都有的题上做
        if chosen_tasks:
            wanted = {str(t.get("id", "")).upper() for t in chosen_tasks}
            previous_items = [row for row in previous_items if str(row.get("task_id", "")).upper() in wanted]

        print("\n=== quick 开始 ===")
        result = run_anchor_set(model_cfg, anchor_set, channel=channel, tasks=chosen_tasks, root=root)
        if not args.no_drawing:
            result.drawing = run_drawing_question(model_cfg, judge_cfg, params=anchor_set.params)
        # 逐题对比要用「合成后的」逐题成绩（带 score / graded），刚跑完的原始题目里还没这两个字段
        finalized_items = (result.to_run_data().get("categories") or [{}])[0].get("items") or []
        regressions = per_question_diff(previous_items, finalized_items)
        verdict = judge_verdict(result, baseline, regressions)

        run_data = result.to_run_data()
        json_path, md_path = save_run_outputs(run_data, root / str(bench_cfg.get("runs_dir", "runs")), tag=args.tag or "quick")
        record_run_history(run_data, root=root, bench_cfg=bench_cfg, store=store)
        print(f"  成绩单: {json_path.name} / {md_path.name}")

        print("\n" + render_quick_report(result, baseline, verdict, regressions, display_name=model_cfg.display_name))

        # 对照组：设计稿要求本地千问 4 每次一起跑，避免「全世界都变慢了」被当成降智
        control_alias = str(args.control or quick_cfg.get("control_model") or "").strip()
        if control_alias and not args.no_control:
            control_cfg = models.get(control_alias)
            if control_cfg is None:
                print(f"\n对照组 {control_alias!r} 没在 models.yaml 里登记，跳过。", file=sys.stderr)
            elif control_cfg.alias != base_cfg.alias:
                control_baseline = load_baseline(store, control_cfg.alias, control_cfg.channel, task_key=run_task_key)
                control = run_anchor_set(
                    control_cfg, anchor_set, channel=control_cfg.channel, tasks=chosen_tasks, root=root
                )
                control_verdict = judge_verdict(control, control_baseline)
                print("\n--- 对照组 ---")
                print(render_quick_report(control, control_baseline, control_verdict, display_name=control_cfg.display_name))
                if control.latency_sec > 0 and result.latency_sec > 0:
                    print(f"相对延迟     {result.latency_sec / control.latency_sec:.2f} 倍（本模型 / 对照组）")
                record_run_history(
                    control.to_run_data(),
                    root=root,
                    bench_cfg=bench_cfg,
                    store=store,
                )

    return 0 if verdict.verdict != VERDICT_DEGRADED else 1


# ==============================================================================
# 维护命令：diff（老 compare）、merge、calibrate-judge
# ==============================================================================


def _cmd_diff(args: argparse.Namespace, root: Path) -> int:
    """对比同一模型两次重跑的各类分数差（默认阈值 <= 10 个百分点）。"""
    res = compare_two_runs(Path(args.run_a), Path(args.run_b), max_diff_pp=args.max_diff_pp)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["passed"] else 1


def _cmd_merge(args: argparse.Namespace, root: Path) -> int:
    """合并同一模型分批跑出的多份 JSON（如 --public-only / --personal-only / --only）为完整成绩单。"""
    bench_cfg = load_benchmarks_config(root)
    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    datasets = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.runs]
    first = datasets[0]
    alias = first.get("model_alias")
    if any(d.get("model_alias") != alias for d in datasets):
        raise ValueError("只能合并同一个模型的多次分批运行记录")
    if any(d.get("harness") for d in datasets):
        print("Harness 成绩使用独立的运行身份，请在 history 或 report 回看。", file=sys.stderr)
        return 2

    by_cat: dict[str, dict[str, Any]] = {}
    for d in datasets:
        for cat in d.get("categories") or []:
            by_cat[str(cat["category"])] = cat

    order = [spec.category for spec in _category_order()]
    merged_cats = [by_cat[k] for k in order if k in by_cat]
    for k, v in by_cat.items():
        if k not in order:
            merged_cats.append(v)

    total_sec = sum(float(c.get("total_elapsed_sec", 0.0)) for c in merged_cats)
    from benchmine.compare_runner import overall_score

    merged = {
        "model_alias": alias,
        "model_display_name": first.get("model_display_name", alias),
        "model_id": first.get("model_id", ""),
        "vendor": first.get("vendor", ""),
        "tier": first.get("tier", ""),
        "started_at": min(str(d.get("started_at", "")) for d in datasets),
        "finished_at": max(str(d.get("finished_at", "")) for d in datasets),
        "total_elapsed_sec": round(total_sec, 2),
        "overall_score": overall_score(merged_cats),
        "categories": merged_cats,
    }
    json_path, md_path = save_run_outputs(merged, runs_dir, tag=args.tag or "")
    print(f"合并完成！JSON: {json_path}\n成绩单: {md_path}")
    return 0


def _category_order() -> list[Any]:
    from benchmine.plan import CATEGORY_SPECS

    return CATEGORY_SPECS


def _cmd_calibrate(root: Path) -> int:
    """执行评委 3 题人工对表校准，并把结果缓存到 runs/judge_calibration.json。"""
    from benchmine.judge_runner import calibrate_judge

    _models, judge_cfg = load_models_config(root)
    bench_cfg = load_benchmarks_config(root)
    cal_file = root / str(bench_cfg["personal"]["judge_calibration_file"])
    report = calibrate_judge(judge_cfg, cal_file)

    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_file = runs_dir / "judge_calibration.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"评委校准 ({report['judge_model']}): 一致 {report['agreed_count']}/{report['sample_count']} "
        f"(kappa={report['cohens_kappa']}), passed={report['calibrated']}"
    )
    for item in report["items"]:
        print(
            f"  - {item['id']}: human={item['human_passed']} judge={item['judge_passed']} "
            f"agreed={item['agreed']} | {item['judge_reason']}"
        )
    return 0 if report["calibrated"] else 1


# ==============================================================================
# sessions：自动发现本机 Harness 会话（只列元数据）
# ==============================================================================


def _session_cfg(root: Path) -> dict[str, Any]:
    """读题库配置里的 session_import 段；没写就用代码默认值。"""
    return dict(load_benchmarks_config(root).get("session_import") or {})


def _parse_sources_arg(value: Any) -> Any:
    """命令行允许 `--source claude pi` 和 `--source claude,pi` 两种写法。"""
    if not value:
        return None
    parts: list[str] = []
    for item in value:
        parts.extend(part.strip() for part in str(item).split(",") if part.strip())
    return parts or None


def _cmd_list_sessions(args: argparse.Namespace, root: Path) -> int:
    """列出可挖会话：只读元数据和结构 key，绝不读正文。"""
    from benchmine.session_import import SessionListOptions, list_sessions

    sources = _parse_sources_arg(getattr(args, "source", None))
    try:
        refs = list_sessions(
            sources,
            env=os.environ,
            options=SessionListOptions(
                limit=getattr(args, "limit", 30),
                max_files=getattr(args, "max_files", None),
            ),
            config=_session_cfg(root),
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    since = str(getattr(args, "since", "") or "")
    project = str(getattr(args, "project", "") or "")
    if since:
        refs = [ref for ref in refs if ref.started_at >= since]
    if project:
        refs = [ref for ref in refs if project in ref.project_key]

    if getattr(args, "json", False):
        print(json.dumps([ref.to_public_dict() for ref in refs], ensure_ascii=False, indent=2))
    elif not refs:
        print("没有找到可挖会话。没装对应工具、或根目录环境变量指错时属正常情况。")
    else:
        print("可挖会话（仅元数据；未读取任何对话正文）：")
        print(f"{'来源':<9} {'会话 ID':<38} {'项目':<24} {'轮':>3} {'工具':>4} {'改文件':>6} {'提交':>4} {'时长':>8} 状态")
        for ref in refs:
            status = "ok" if not ref.degradation_reasons else ",".join(ref.degradation_reasons)
            duration = f"{ref.metrics.duration_sec // 60}m"
            sid = ref.session_id[:36]
            project_key = ref.project_key[:24]
            print(
                f"{ref.source:<9} {sid:<38} {project_key:<24} "
                f"{ref.metrics.turn_count:>3} {ref.metrics.tool_calls:>4} "
                f"{ref.metrics.file_changes:>6} {ref.metrics.commits:>4} {duration:>8} {status}"
            )
    return 0


def _cmd_doctor_sessions(args: argparse.Namespace, root: Path) -> int:
    """体检每个会话源：只报目录、计数和原因码。"""
    from benchmine.session_import import doctor_sessions

    sources = _parse_sources_arg(getattr(args, "source", None))
    try:
        reports = doctor_sessions(sources, env=os.environ, config=_session_cfg(root))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps([report.to_public_dict() for report in reports], ensure_ascii=False, indent=2))
        return 0
    for report in reports:
        roots = ", ".join(report.to_public_dict()["roots"]) or "（无）"
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(report.reasons.items())) or "无"
        print(
            f"{report.source}: 目录={roots} 文件={report.files_seen} "
            f"识别={report.files_matched} 会话={report.sessions} 原因={reasons}"
        )
    print("体检报告只含计数与原因码，不含对话正文。")
    return 0


def _cmd_add_from_session(args: argparse.Namespace, root: Path, task_model: Any) -> int:
    """用户选中会话后才读正文，走完三层漏斗并写人工复核草稿。"""
    from benchmine.add_task import DraftSource, assert_source_allowed
    from benchmine.session_import import (
        BLOCKED_REASONS,
        coarse_filter,
        locate_session,
        parse_turns,
    )
    from benchmine.session_import.errors import SessionImportError
    from benchmine.session_import.funnel import (
        CoarseConfig,
        mine_candidates,
        rank_segments,
        render_candidate_list,
        segment_turns,
        write_candidate_drafts,
    )

    cfg = _session_cfg(root)
    sources = _parse_sources_arg(getattr(args, "source", None))
    try:
        # 按 ID 直接定位：不先列全量会话，也不把其他会话的元数据读进来。
        ref = locate_session(args.from_session, source=sources, env=os.environ, config=cfg)
    except LookupError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    # 粗筛只针对用户选中的这一条，不回头全量扫描所有会话。
    kept, dropped = coarse_filter([ref], CoarseConfig.from_config(cfg))
    if ref.session_id in dropped:
        print(f"提示：元数据粗筛未选中这条会话（{dropped[ref.session_id]}）；因为你明确指定了 ID，仍继续。")
    blocked = sorted(set(ref.degradation_reasons) & set(BLOCKED_REASONS))
    if blocked:
        print(
            f"会话 {ref.session_id} 处于降级状态（{', '.join(blocked)}），已停手。\n"
            "版本不明、文件超限或内容损坏时不要猜字段硬解析；先用 `sessions doctor` 看原因码。",
            file=sys.stderr,
        )
        return 2

    # 关键顺序：本地模型校验在读正文之前。云端模型连第一条消息都不会读到。
    sensitive = DraftSource(kind="from_chat", text="", label=f"会话 {ref.session_id}", sensitive=True)
    try:
        assert_source_allowed(sensitive, task_model)
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        turns = parse_turns(ref, start=0, max_turns=args.turn_limit or None)
    except SessionImportError as exc:
        print(
            f"读取会话正文时被安全闸门拦下（{exc.reason}）：{type(exc).__name__}，已跳过，没有堆栈。",
            file=sys.stderr,
        )
        return 2
    if not turns:
        print("这条会话没有可用的用户/助手轮次，没法挖题。", file=sys.stderr)
        return 2
    segments = segment_turns(turns)
    funnel_cfg = dict(cfg.get("funnel") or {})
    candidate_limit = args.candidate_limit or int(funnel_cfg.get("candidate_limit", 12))
    ranked = rank_segments(segments, limit=max(10, min(20, candidate_limit)))
    if not ranked:
        print("本地规则没有切出可用任务段，换个会话试试。", file=sys.stderr)
        return 2
    print(
        f"已从 {len(turns)} 轮里切出 {len(segments)} 段；"
        f"本地信号挑出 {len(ranked)} 段，交给本机模型 {task_model.alias} 改写。"
    )
    try:
        candidates, report = mine_candidates(ranked, task_model, ref, config=cfg)
    except PermissionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except SessionImportError as exc:
        print(
            f"改写候选题时被安全闸门拦下（{exc.reason}）：{type(exc).__name__}，已跳过，没有堆栈。",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:  # noqa: BLE001 - 本机服务挂了要给一句人话，不要堆栈
        from benchmine.scoring import classify_env_error

        kind = classify_env_error(exc) or "未知"
        # 只记异常类型和分类，绝不把 str(exc) 打出去：里面可能带着对话片段。
        print(
            f"本机出题模型 {task_model.alias} 没跑成（{kind}，{type(exc).__name__}），属于环境问题。",
            file=sys.stderr,
        )
        return 1

    print(render_candidate_list(candidates))
    if getattr(args, "list_only", False):
        print("--list-only：没有写草稿。")
        return 0
    if not candidates:
        print("没有合格草稿，什么都没写。", file=sys.stderr)
        return 1
    try:
        dest = write_candidate_drafts(root, ref, candidates, report)
    except OSError as exc:
        print(f"写草稿失败：{exc}", file=sys.stderr)
        return 1
    print(f"\n草稿已写到 {dest}（权限 0600，未入库）。")
    print("人工复核后再决定是否挑进正式私人题库；报告里不带任何对话正文。")
    return 0


# ==============================================================================
# add：把一件真实工作变成一道题
# ==============================================================================


def _cmd_add(args: argparse.Namespace, root: Path) -> int:
    """口述或从本机 PR / 对话记录挖一道题，写出草稿、让参考模型试做，点头后入库。"""
    from benchmine.add_task import (
        DEFAULT_TASK_TYPE,
        TASK_TYPES,
        assert_source_allowed,
        draft_task,
        render_draft,
        source_from_chat,
        source_from_description,
        source_from_repo,
        trial_run,
        write_draft,
    )

    type_key = str(args.type or DEFAULT_TASK_TYPE)
    if type_key not in TASK_TYPES:
        print(f"不认识的题型 {type_key!r}，可选: {', '.join(TASK_TYPES)}", file=sys.stderr)
        return 2
    task_type = TASK_TYPES[type_key]

    # add 只往 private/ 写：私人题一旦进仓库就会被 git 记下来，想开源必须人工挑过去。
    # 这道门放在最前面，先把不安全的写法拦下，不白烧一轮模型额度
    dest = str(getattr(args, "dest", "") or "").strip()
    if dest and not dest.startswith("private"):
        print(
            f"add 只写 private/（不入库的私人题库）。{dest!r} 在仓库里，写进去就会被 commit 推上去。\n"
            "想开源的话：先让 add 写进 private/，自己看过内容后再手动把目录挑到 examples/ 下"
            "（写法照 examples/ 里的示范）。",
            file=sys.stderr,
        )
        return 2

    # 只列会话不需要模型配置；先走这条只读路径，确保「未选定不读正文」。
    if getattr(args, "list_sessions", False):
        return _cmd_list_sessions(args, root)

    bench_cfg = load_benchmarks_config(root)
    models, _judge_cfg = load_models_config(root)
    add_cfg = dict(bench_cfg.get("add") or {})
    task_alias = str(args.task_model or add_cfg.get("task_model") or "")
    if task_alias not in models:
        available = ", ".join(models.keys()) or "（private/models.yaml 里还没配模型）"
        print(f"出题模型 {task_alias!r} 没配置；可选: {available}", file=sys.stderr)
        return 2
    task_model = models[task_alias]

    # 四种素材来源：口述 / 本机 PR / 单个对话文件 / 自动发现的会话
    if args.from_session:
        return _cmd_add_from_session(args, root, task_model)
    try:
        if args.from_repo:
            if not args.pr:
                print("--from-repo 要配 --pr（PR 号或提交号）", file=sys.stderr)
                return 2
            source = source_from_repo(args.from_repo, args.pr)
        elif args.from_chat:
            source = source_from_chat(args.from_chat)
        elif args.describe:
            source = source_from_description(args.describe)
        elif sys.stdin.isatty():
            print(f"请口述这道题要测什么（{task_type.display_name}），输入完按回车两次：")
            lines: list[str] = []
            while True:
                line = input()
                if not line.strip() and lines:
                    break
                lines.append(line)
            text = "\n".join(lines).strip()
            if not text:
                print("没有听到内容，已退出", file=sys.stderr)
                return 2
            source = source_from_description(text)
        else:
            print(
                "请说明题目素材：--describe \"一句话\"，或 --from-repo 路径 --pr 编号，或 --from-chat 文件",
                file=sys.stderr,
            )
            return 2
        assert_source_allowed(source, task_model)
    except (FileNotFoundError, RuntimeError, PermissionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(f"用 {task_model.alias} 把素材改写成题目草稿……")
    try:
        draft = draft_task(task_type, source, task_model)
    except (ValueError, PermissionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - 网关 429/超时这类环境问题要给一句人话
        from benchmine.scoring import classify_env_error

        kind = classify_env_error(exc) or "未知"
        # 异常文本可能包含素材片段，只报类型；完整信息留给 v 日志里的堆栈。
        print(f"出题模型 {task_model.alias} 没跑成（{kind}，{type(exc).__name__}）", file=sys.stderr)
        print("这属于环境问题，不是题目写错了；稍后重跑一次 benchmine add 即可。", file=sys.stderr)
        return 1

    trial: dict[str, Any] | None = None
    if not args.no_trial:
        trial_alias = str(args.trial_model or add_cfg.get("trial_model") or task_alias)
        trial_model = models.get(trial_alias)
        if trial_model is None:
            print(f"试做模型 {trial_alias!r} 没配置，跳过试做", file=sys.stderr)
        elif source.sensitive and not is_local_url(trial_model.base_url):
            # 试做会把题目原文发给模型：敏感素材只能走本机，否则等于把真实项目内容传到云上
            print(
                f"不能拿云端模型 {trial_model.alias} 试做这道题：素材来自真实项目（敏感），"
                f"试做会把题目发给远端。请用本机模型（127.0.0.1），或加 --no-trial 跳过试做。",
                file=sys.stderr,
            )
            return 2
        else:
            print(f"让 {trial_model.alias} 试做一遍……")
            try:
                trial = trial_run(draft, trial_model)
            except Exception as exc:  # noqa: BLE001 - 试做失败不该挡住草稿生成
                print(f"试做失败（不影响草稿）：{exc}", file=sys.stderr)

    print("\n" + render_draft(draft, trial))

    if not (args.yes or args.non_interactive):
        answer = input(f"把这道题写进 {dest or task_type.private_path}/ 吗？确认写 yes：").strip().lower()
        if answer not in {"yes", "y", "是"}:
            print("已取消，什么都没写。想重来就再跑一次 add。", file=sys.stderr)
            return 1

    paths = write_draft(draft, root, dest=dest)
    print("\n已写入：")
    for path in paths:
        print(f"  - {path}")
    if task_type.format == "harbor_dir":
        print(
            "改代码题还差两项才能跑，请填 task.toml：\n"
            "  1) repo_path：本机仓库结对路径（同时把 base_commit 填成改动前的提交号）\n"
            "  2) test_cmd：验收测试命令\n"
            "没填完的题测评时会直接跳过并提醒，不会拿半成品算 0 分。"
        )
    print("想让这道题开源：自己把目录挑到 examples/ 下（仓库里已放好写法示范）。")
    return 0


# ==============================================================================
# refresh：每季度换题并打题库版本号
# ==============================================================================


def _cmd_refresh(args: argparse.Namespace, root: Path) -> int:
    """拉新题 -> 两个模型试做筛区分度 -> 去重 -> （--apply）写入草稿并升版本号。"""
    from benchmine.bench_version import current_version_label, stamp_version
    from benchmine.refresh import render_refresh_plan, run_refresh

    bench_cfg = load_benchmarks_config(root)
    models, _judge_cfg = load_models_config(root)

    if args.stamp:
        info = stamp_version(root, bench_cfg, note=args.note or "手动打版本")
        print(f"题库版本号：{info.get('version')}（指纹 {info.get('fingerprint')}）")
        if not info.get("changed"):
            print("题目没变化，版本号没动")
        return 0

    print(f"当前题库版本：{current_version_label(root)}")
    plan = run_refresh(
        root,
        bench_cfg,
        models,
        apply=bool(args.apply),
        max_candidates=args.max_candidates,
        note=args.note,
    )
    print(render_refresh_plan(plan, apply=bool(args.apply)))

    if args.json:
        from benchmine.refresh import refresh_summary_json

        print(refresh_summary_json(plan))

    # 环境问题（限流、超时）很多时提醒大巫重跑，而不是当作「没有好题」
    if plan.dropped_env_error and not plan.kept:
        print("这次候选题全部碰上环境错误（限流 / 超时），不算换题结果，稍后重跑一次。", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(
        prog="benchmine",
        description="BenchMine：用你自己的真实工作出题，在本机测哪个模型最适合你",
    )
    parser.add_argument("--root", default=None, help="项目根目录（默认自动定位）")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- 日常四个命令 ---
    p_launch = sub.add_parser("launch", help="后台启动一条评测命令，日志末尾自动记退出码和耗时")
    p_launch.add_argument("--log", default=None, help="日志路径（默认 runs/launch/时间戳-命令.log）")
    p_launch.add_argument("argv", nargs=argparse.REMAINDER, help="要跑的 benchmine 子命令及其参数")

    p_setup = sub.add_parser("setup", help="设置用途和时间/额度预算（第一次跑会问一次）")
    p_setup.add_argument("--purpose", nargs="+", default=None, help=f"主要用途：{', '.join(PURPOSE_CHOICES)}")
    p_setup.add_argument("--time-budget-min", type=int, default=None, help="一次 compare 最多花多少分钟")
    p_setup.add_argument("--quota-budget-usd", type=float, default=None, help="一次 compare 最多花多少美元")
    p_setup.add_argument("--yes", action="store_true", help="不提问，直接用默认值或命令行给的参数")
    p_setup.add_argument("--harness", choices=HARNESS_NAMES, help="用已登录的 CLI 试答一道合成题")
    p_setup.add_argument("--harness-model", default="", help="显式模型 ID，默认使用 CLI 当前模型")
    p_setup.add_argument("--thinking", default="", help="Harness 思考档")

    p_harness = sub.add_parser("harness", help="发现、选择和试跑已登录的 Harness")
    harness_sub = p_harness.add_subparsers(dest="action", required=True)
    harness_sub.add_parser("list", help="列出 CLI 版本及隔离模式支持状态")
    harness_sub.add_parser("models", help="列出 CLI 可用模型").add_argument("name", choices=HARNESS_NAMES)
    p_smoke = harness_sub.add_parser("smoke", help="试答一道合成题")
    p_smoke.add_argument("name", choices=HARNESS_NAMES)
    p_smoke.add_argument("--model", default="", help="显式模型 ID，默认使用 CLI 当前模型")
    p_smoke.add_argument("--thinking", default="", help="思考档，默认使用 CLI 当前设置")
    p_smoke.add_argument("--timeout", type=float, default=60.0, help="试答时限（秒）")

    # compare 的公共参数
    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--tier",
            default=None,
            choices=("quick", "default", "deep"),
            help="档位：quick 约 20 分钟只淘汰掉队、default 对比、deep 决胜（只跑前三）",
        )
        p.add_argument("--deep", action="store_true", help="等价于 --tier deep")
        p.add_argument("--only", nargs="+", default=None, help="只跑指定的类目名")
        p.add_argument("--purpose", nargs="+", default=None, help="临时改用途（不改配置文件）")
        p.add_argument("--time-budget-min", type=int, default=None, help="临时改时间预算（分钟）")
        p.add_argument("--quota-budget-usd", type=float, default=None, help="临时改额度预算（美元）")
        p.add_argument("--max-tasks", type=int, default=None, help="每个类目最多测几道题（小样本试跑用）")
        p.add_argument(
            "--category-timeout-min",
            type=float,
            default=None,
            help="单个类目最多跑多少分钟，超了就归为超时环境错误并接着跑（默认看配置）",
        )
        p.add_argument("--tag", default="", help="成绩单文件名后缀")
        p.add_argument("--adaptive", action="store_true", help="自适应选题：个人题优先挑历史上有区分度的那几道")
        p.add_argument("--early-stop", action="store_true", help="提前停：前两名分数区间分开后，后面的模型少测几道")
        p.add_argument("--budget-min", type=float, default=None, help="预算模式：本次最多花多少分钟（超了会自动减题）")
        p.add_argument("--budget-usd", type=float, default=None, help="预算模式：本次最多花多少美元（按类目单价估）")
        p.add_argument("-y", "--yes", action="store_true", help="不提问（缺用途配置时用默认值）")
        p.add_argument("--non-interactive", action="store_true", help="脚本里跑：绝不提问")

    p_cmp = sub.add_parser("compare", help="比几个模型：按用途自动挑类目和题数，给出「每类该用谁」")
    p_cmp.add_argument("models", nargs="*", help="configs/models.yaml 或 private/models.yaml 里的模型别名")
    p_cmp.add_argument("--harness", action="append", nargs="+", metavar="TARGET",
                       help="CLI [模型 ID [思考档]]，可重复。仅公开纯文本类目")
    add_common(p_cmp)

    p_hist = sub.add_parser("history", help="在终端看历次成绩（本地 SQLite 历史库）")
    p_hist.add_argument("model", nargs="?", default=None, help="模型别名；不给就列所有模型")
    p_hist.add_argument("--limit", type=int, default=20, help="最多列几条")
    p_hist.add_argument("--trend", action="store_true", help="额外打印分数变化")
    p_hist.add_argument("--env-errors", action="store_true", help="列出因 429/超时/连接失败没测到的题")

    p_rep = sub.add_parser("report", help="生成网页报告（每个模型、每条渠道一条趋势线）")
    p_rep.add_argument("models", nargs="*", default=None, help="只画这几个模型的趋势；不给就画历史库里所有模型")
    p_rep.add_argument("--tag", default="", help="文件名后缀")
    p_rep.add_argument("--open", action="store_true", help="写完直接用浏览器打开")

    p_quick = sub.add_parser("quick", help="锚点题快速体检：和基线比，看有没有降智")
    p_quick.add_argument("model", help="模型别名")
    p_quick.add_argument("--channel", default="", help="跑哪条渠道（要在模型的 channels 里登记过）")
    p_quick.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="只跑指定的锚点题号（例：--only A01 A02），小样本试跑用",
    )
    p_quick.add_argument("--baseline", action="store_true", help="连跑几次量正常波动范围，存成基线")
    p_quick.add_argument("--baseline-runs", type=int, default=None, help="量基线时连跑几次（默认看配置，一般 3）")
    p_quick.add_argument("--skip-run", action="store_true", help="只量基线，不接着跑正式 quick")
    p_quick.add_argument("--no-drawing", action="store_true", help="不跑那道画图题")
    p_quick.add_argument("--control", default="", help="对照组模型别名（默认看配置）")
    p_quick.add_argument("--no-control", action="store_true", help="不跑对照组")
    p_quick.add_argument("--tag", default="", help="成绩单文件名后缀")

    # --- 自动发现本机会话（只读元数据） ---
    def add_session_source_args(parser_obj: argparse.ArgumentParser) -> None:
        """sessions / add 共用的来源过滤参数，避免两处写法漂移。"""
        parser_obj.add_argument(
            "--source",
            nargs="+",
            default=None,
            help="只看这些来源：claude codex pi openclaw（可空格或逗号分隔）",
        )
        parser_obj.add_argument("--json", action="store_true", help="输出 JSON（同样不含正文）")

    p_sessions = sub.add_parser("sessions", help="列出/体检本机可挖会话：默认只列元数据")
    p_sessions.add_argument("action", nargs="?", choices=("list", "doctor"), default="list")
    add_session_source_args(p_sessions)
    p_sessions.add_argument("--limit", type=int, default=30, help="最多列几条会话")
    p_sessions.add_argument("--max-files", type=int, default=None, help="每个源最多看几个文件（性能兜底）")
    p_sessions.add_argument("--since", default="", help="只看这个时间之后的会话（ISO 日期）")
    p_sessions.add_argument("--project", default="", help="项目标签包含该文字的会话")

    p_list_sessions = sub.add_parser(
        "list-sessions",
        aliases=["mineable-sessions"],
        help="等价于 `sessions list`：列出可挖会话，不读正文",
    )
    add_session_source_args(p_list_sessions)
    p_list_sessions.add_argument("--limit", type=int, default=30, help="最多列几条会话")
    p_list_sessions.add_argument("--max-files", type=int, default=None, help="每个源最多看几个文件")
    p_list_sessions.add_argument("--since", default="", help="只看这个时间之后的会话")
    p_list_sessions.add_argument("--project", default="", help="项目标签包含该文字的会话")

    # --- 出题与换题 ---
    p_add = sub.add_parser("add", help="把一件真实工作变成一道题（默认写进 private/）")
    p_add.add_argument(
        "--type",
        default="",
        help="题型：coding / instruction_following / zh_report / translation / music（默认指令遵循）",
    )
    p_add.add_argument("--describe", default="", help="口述这道题要测什么")
    p_add.add_argument("--from-repo", default="", help="从本机 git 仓库挖题（要配 --pr）")
    p_add.add_argument("--pr", default="", help="PR 号或提交号")
    p_add.add_argument("--from-chat", default="", help="从本机对话记录文件挖题")
    p_add.add_argument("--list-sessions", action="store_true", help="只列可挖会话元数据，不读正文、不出题")
    p_add.add_argument("--from-session", default="", help="从自动发现的会话 ID 挖题（选定后才读正文）")
    p_add.add_argument(
        "--source",
        nargs="+",
        default=None,
        help="按来源过滤自动发现：claude codex pi openclaw",
    )
    p_add.add_argument("--candidate-limit", type=int, default=None, help="本机模型改写前几段（建议 10-20）")
    p_add.add_argument("--turn-limit", type=int, default=None, help="选中的会话最多读几轮正文")
    p_add.add_argument("--list-only", action="store_true", help="只列候选题，不写草稿文件")
    p_add.add_argument("--task-model", default="", help="改写题目的模型（挖题时必须是本机模型）")
    p_add.add_argument("--trial-model", default="", help="试做这道题的参考模型（默认同上）")
    p_add.add_argument("--no-trial", action="store_true", help="不让参考模型试做")
    p_add.add_argument(
        "--dest",
        default="",
        help="写到哪（只能写 private/ 下的目录；想开源到 examples/ 请自己手动把目录挑过去）",
    )
    p_add.add_argument("-y", "--yes", action="store_true", help="不问就直接写")
    p_add.add_argument("--non-interactive", action="store_true", help="脚本里跑：绝不提问（等同 -y）")

    p_refresh = sub.add_parser("refresh", help="每季度换题：拉新题、筛区分度、去重、打题库版本号")
    p_refresh.add_argument("--apply", action="store_true", help="真的写入并升版本号（不加只演练）")
    p_refresh.add_argument("--max-candidates", type=int, default=None, help="本次最多筛几道新题（省额度）")
    p_refresh.add_argument("--note", default="", help="这次换题的备注（记进版本历史）")
    p_refresh.add_argument("--stamp", action="store_true", help="只打一个题库版本号，不换题")
    p_refresh.add_argument("--json", action="store_true", help="额外输出一份 JSON 摘要")

    # --- 维护命令 ---
    p_run = sub.add_parser("run", help="全量档：一个模型的所有类目全部题目都跑一遍")
    p_run.add_argument("model", help="模型别名")
    p_run.add_argument("--public-only", action="store_true", help="只跑公开层类目")
    p_run.add_argument("--personal-only", action="store_true", help="只跑私人层类目")
    p_run.add_argument("--only", nargs="+", default=None, help="只跑指定的类目名")
    p_run.add_argument("--max-tasks", type=int, default=None, help="每个类目最多测几道题（小样本试跑用）")
    p_run.add_argument("--category-timeout-min", type=float, default=None, help="单个类目最多跑多少分钟")
    p_run.add_argument("--tag", default="", help="成绩单文件名后缀")

    p_diff = sub.add_parser("diff", help="比同一模型两次重跑的分数差，看稳不稳")
    p_diff.add_argument("run_a", help="第一次运行生成的 JSON 路径")
    p_diff.add_argument("run_b", help="第二次运行生成的 JSON 路径")
    p_diff.add_argument("--max-diff-pp", type=float, default=10.0, help="允许最大分差（百分点）")

    p_mrg = sub.add_parser("merge", help="合并同一模型分批跑出的多份 JSON")
    p_mrg.add_argument("runs", nargs="+", help="按先后顺序要合并的 JSON 路径（后份覆盖同名类别）")
    p_mrg.add_argument("--tag", default="", help="输出文件名可选后缀")

    sub.add_parser("calibrate-judge", help="用 3 道人工样题校准第三方评委模型")

    args = parser.parse_args(argv)
    if args.command == "compare" and not (args.models or args.harness):
        p_cmp.error("请至少给一个模型别名或 --harness")
    if args.command in {"compare", "run"} and "livecodebench" in (args.only or ()):
        parser.error(LIVECODEBENCH_DISABLED_REASON)
    _configure_logging(args.verbose)
    root = _resolve_root(args.root)
    if (
        args.command == "harness"
        or (args.command == "setup" and (args.harness or not args.yes))
        or (args.command == "compare" and args.harness)
    ):
        return _run_harness_entry(args, root)
    # 本机推理服务不走代理：环境里如果有 http_proxy 指向 Clash，本地请求会被绕进去卡住
    ensure_local_bypass()

    if args.command == "launch":
        return _cmd_launch(args, root)
    if args.command == "setup":
        return _cmd_setup(args, root)
    if args.command == "compare":
        return _cmd_compare(args, root)
    if args.command == "run":
        return _cmd_run(args, root)
    if args.command == "history":
        return _cmd_history(args, root)
    if args.command == "report":
        return _cmd_report(args, root)
    if args.command == "quick":
        return _cmd_quick(args, root)
    if args.command == "sessions":
        if args.action == "doctor":
            return _cmd_doctor_sessions(args, root)
        return _cmd_list_sessions(args, root)
    if args.command in {"list-sessions", "mineable-sessions"}:
        return _cmd_list_sessions(args, root)
    if args.command == "add":
        return _cmd_add(args, root)
    if args.command == "refresh":
        return _cmd_refresh(args, root)
    if args.command == "diff":
        return _cmd_diff(args, root)
    if args.command == "merge":
        return _cmd_merge(args, root)
    if args.command == "calibrate-judge":
        return _cmd_calibrate(root)
    return 1


class _Interrupt:
    number: int | None = None

    def __call__(self, signum: int, _frame: Any) -> None:
        # Python runs signal handlers on the main thread. A single assignment
        # lets subprocess workers observe the signal without interrupting joins.
        if self.number is None:
            self.number = signum

    def is_set(self) -> bool:
        return self.number is not None


def _run_harness_entry(args: argparse.Namespace, root: Path) -> int:
    interrupt = _Interrupt()
    # Freeze caller settings before mixed compare loads the API dotenv files.
    scopes = capture_scopes(interrupt)
    previous = {}
    if current_thread() is main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupt)
    try:
        if args.command == "setup":
            code = _cmd_setup(args, root, scopes)
        elif args.command == "compare":
            ensure_local_bypass()
            code = _cmd_compare(args, root, scopes=scopes, cancel=interrupt)
        else:
            code = run_harness_command(args, scopes)
    except HarnessError as exc:
        if not interrupt.is_set():
            print(str(exc), file=sys.stderr)
        code = 2
    except KeyboardInterrupt:
        code = 130
    finally:
        if interrupt.is_set():
            for scope in scopes.values():
                scope.wait_for_cleanup()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return 128 + interrupt.number if interrupt.number is not None else code


if __name__ == "__main__":
    raise SystemExit(main())
