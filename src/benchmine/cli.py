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
import sys
from pathlib import Path
from typing import Any

from benchmine.compare_runner import (
    ModelRun,
    record_run_history,
    run_model_plan,
    summarize,
)
from benchmine.config import load_benchmarks_config, load_models_config
from benchmine.history import HistoryStore, default_db_path, render_history_table
from benchmine.net import ensure_local_bypass
from benchmine.plan import build_plan, describe_plan
from benchmine.profile import (
    PURPOSE_CHOICES,
    ensure_profile,
    load_profile,
    save_profile,
)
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
# setup：第一次跑时问一次用途和预算
# ==============================================================================


def _cmd_setup(args: argparse.Namespace, root: Path) -> int:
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
    return 0


# ==============================================================================
# compare：按用途和预算跑多个模型，给出对比表
# ==============================================================================


def _filter_models(models: dict[str, Any], wanted: list[str]) -> tuple[list[Any], list[str]]:
    """把命令行给的模型别名对上配置；对不上的单独报出来。"""
    found = [models[a] for a in wanted if a in models]
    unknown = [a for a in wanted if a not in models]
    return found, unknown


def _cmd_compare(args: argparse.Namespace, root: Path) -> int:
    """跑一次多模型对比：默认档约 1 小时，--deep 3 小时以上。"""
    models, judge_cfg = load_models_config(root)
    bench_cfg = load_benchmarks_config(root)
    wanted, unknown = _filter_models(models, args.models)
    if unknown:
        print(f"未知模型 {', '.join(unknown)}，可选: {', '.join(models.keys())}", file=sys.stderr)
        return 2
    if not wanted:
        print("请至少给一个模型别名", file=sys.stderr)
        return 2

    profile = ensure_profile(
        root,
        interactive=not args.yes and not args.non_interactive,
        purposes=args.purpose,
        time_budget_min=args.time_budget_min,
        quota_budget_usd=args.quota_budget_usd,
    )
    tier = "deep" if args.deep else (args.tier or None)
    plan = build_plan(
        profile,
        tier=tier or "default",
        bench_cfg=bench_cfg,
        only=args.only,
    )
    print(describe_plan(plan))
    print(f"用途：{'、'.join(profile.purposes)}    时间预算 {profile.time_budget_min} 分钟")

    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = default_db_path(root, bench_cfg)

    runs: list[ModelRun] = []
    with HistoryStore(db_path) as store:
        for model_cfg in wanted:
            model_run = run_model_plan(
                model_cfg,
                plan,
                root=root,
                bench_cfg=bench_cfg,
                judge_cfg=judge_cfg,
                profile=profile,
                max_tasks_per_category=args.max_tasks,
                category_timeout_sec=(args.category_timeout_min * 60) if args.category_timeout_min else None,
            )
            json_path, md_path = save_run_outputs(model_run.run_data, runs_dir, tag=args.tag or "")
            record_run_history(model_run.run_data, root=root, bench_cfg=bench_cfg, store=store)
            print(f"  成绩单: {json_path.name} / {md_path.name}")
            runs.append(model_run)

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
            print(f"\n共 {len(records)} 条环境错误（429 / 超时 / 连接失败），都不计分数，可重跑补上。")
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
                score_text = "-" if score is None or not cat.get("score_measured") else f"{score * 100:.1f}%"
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


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(
        prog="benchmine",
        description="BenchMine：用你自己的真实工作出题，在本机测哪个模型最适合你",
    )
    parser.add_argument("--root", default=None, help="项目根目录（默认自动定位）")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- 日常三个命令 ---
    p_setup = sub.add_parser("setup", help="设置用途和时间/额度预算（第一次跑会问一次）")
    p_setup.add_argument("--purpose", nargs="+", default=None, help=f"主要用途：{', '.join(PURPOSE_CHOICES)}")
    p_setup.add_argument("--time-budget-min", type=int, default=None, help="一次 compare 最多花多少分钟")
    p_setup.add_argument("--quota-budget-usd", type=float, default=None, help="一次 compare 最多花多少美元")
    p_setup.add_argument("--yes", action="store_true", help="不提问，直接用默认值或命令行给的参数")

    # compare 的公共参数
    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--tier", default=None, choices=("default", "deep"), help="档位：默认约 1 小时，深度 3 小时以上")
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
        p.add_argument("-y", "--yes", action="store_true", help="不提问（缺用途配置时用默认值）")
        p.add_argument("--non-interactive", action="store_true", help="脚本里跑：绝不提问")

    p_cmp = sub.add_parser("compare", help="比几个模型：按用途自动挑类目和题数，给出「每类该用谁」")
    p_cmp.add_argument("models", nargs="+", help="configs/models.yaml 或 private/models.yaml 里的模型别名")
    add_common(p_cmp)

    p_hist = sub.add_parser("history", help="在终端看历次成绩（本地 SQLite 历史库）")
    p_hist.add_argument("model", nargs="?", default=None, help="模型别名；不给就列所有模型")
    p_hist.add_argument("--limit", type=int, default=20, help="最多列几条")
    p_hist.add_argument("--trend", action="store_true", help="额外打印分数变化")
    p_hist.add_argument("--env-errors", action="store_true", help="列出因 429/超时/连接失败没测到的题")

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
    _configure_logging(args.verbose)
    root = _resolve_root(args.root)
    # 本机推理服务不走代理：环境里如果有 http_proxy 指向 Clash，本地请求会被绕进去卡住
    ensure_local_bypass()

    if args.command == "setup":
        return _cmd_setup(args, root)
    if args.command == "compare":
        return _cmd_compare(args, root)
    if args.command == "run":
        return _cmd_run(args, root)
    if args.command == "history":
        return _cmd_history(args, root)
    if args.command == "diff":
        return _cmd_diff(args, root)
    if args.command == "merge":
        return _cmd_merge(args, root)
    if args.command == "calibrate-judge":
        return _cmd_calibrate(root)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())