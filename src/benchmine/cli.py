"""命令行入口：串联配置校验、评委校准、一键全套测评与成绩单对比。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmine.coding_runner import run_coding_eval
from benchmine.config import load_benchmarks_config, load_models_config
from benchmine.if_runner import run_instruction_following
from benchmine.judge_runner import calibrate_judge, run_judged_eval
from benchmine.music_runner import run_music_eval
from benchmine.public_runner import run_public_suite
from benchmine.report import compare_two_runs, save_run_outputs

PUBLIC_SUITES = ("gpqa_diamond", "livecodebench", "ifeval", "graphwalks", "ceval")
PERSONAL_SUITES = ("coding", "music", "instruction_following", "zh_report", "translation")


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


def _cmd_calibrate(root: Path) -> int:
    """执行评委 3 题人工对表校准，并把结果缓存到 runs/judge_calibration.json。"""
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


def _load_or_run_calibration(root: Path, bench_cfg: dict[str, Any], judge_cfg: Any) -> dict[str, Any]:
    """优先复用已通过的评委校准记录，否则当场跑一次 3 题校准。"""
    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    cache_file = runs_dir / "judge_calibration.json"
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("calibrated") and cached.get("judge_model") == judge_cfg.model:
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    cal_file = root / str(bench_cfg["personal"]["judge_calibration_file"])
    report = calibrate_judge(judge_cfg, cal_file)
    runs_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["calibrated"]:
        raise RuntimeError(f"评委 {judge_cfg.model} 与人工 3 题校准未全部一致，请先修正评委或提示词")
    return report


def _cmd_run(args: argparse.Namespace, root: Path) -> int:
    """运行指定模型的公开层 + 个人层测评，保存 JSON 与 Markdown 成绩单。"""
    models, judge_cfg = load_models_config(root)
    if args.model not in models:
        print(f"未知模型 {args.model!r}，可选: {', '.join(models.keys())}", file=sys.stderr)
        return 2

    model_cfg = models[args.model]
    bench_cfg = load_benchmarks_config(root)
    pub_cfg = dict(bench_cfg.get("public") or {})
    per_cfg = dict(bench_cfg.get("personal") or {})
    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    inspect_log_dir = runs_dir / "inspect_logs" / model_cfg.alias

    selected = set(args.only) if args.only else None
    categories: list[dict[str, Any]] = []
    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    # 1. 公开层
    if not args.personal_only:
        max_conn = int(pub_cfg.get("max_connections", 1))
        req_timeout = int(pub_cfg.get("request_timeout_sec", 180))
        for suite_id in PUBLIC_SUITES:
            if selected and suite_id not in selected:
                continue
            print(f"[{model_cfg.alias}] 开始公开层: {suite_id} ...", flush=True)
            res = run_public_suite(
                model_cfg,
                suite_id,
                dict(pub_cfg.get(suite_id) or {}),
                max_connections=max_conn,
                request_timeout_sec=req_timeout,
                log_dir=inspect_log_dir,
            )
            categories.append(res)
            print(f"[{model_cfg.alias}] 完成 {suite_id}: score={res['score']:.3f} err={res['errors']}", flush=True)

    # 2. 个人层
    if not args.public_only:
        repeats = int(per_cfg.get("objective_repeats", 2))
        if not selected or "coding" in selected:
            print(f"[{model_cfg.alias}] 开始个人层: coding (x{repeats}) ...", flush=True)
            categories.append(run_coding_eval(model_cfg, root / str(per_cfg["coding_dir"]), repeats=repeats))

        if not selected or "music" in selected:
            print(f"[{model_cfg.alias}] 开始个人层: music (x{repeats}) ...", flush=True)
            categories.append(
                run_music_eval(
                    model_cfg,
                    root / str(per_cfg["music_dir"]),
                    str(per_cfg.get("vibeband_bin", "vibeband")),
                    repeats=repeats,
                )
            )

        if not selected or "instruction_following" in selected:
            print(f"[{model_cfg.alias}] 开始个人层: instruction_following (x{repeats}) ...", flush=True)
            categories.append(
                run_instruction_following(
                    model_cfg,
                    root / str(per_cfg["instruction_following_file"]),
                    repeats=repeats,
                )
            )

        needs_judge = (not selected) or ("zh_report" in selected) or ("translation" in selected)
        if needs_judge:
            subj_repeats = int(per_cfg.get("subjective_repeats", 1))
            cal_report = _load_or_run_calibration(root, bench_cfg, judge_cfg)
            if not selected or "zh_report" in selected:
                print(f"[{model_cfg.alias}] 开始个人层: zh_report (x{subj_repeats}) ...", flush=True)
                categories.append(
                    run_judged_eval(
                        model_cfg,
                        judge_cfg,
                        root / str(per_cfg["zh_report_file"]),
                        category="zh_report",
                        display_name="中文汇报与总结",
                        calibration_report=cal_report,
                        repeats=subj_repeats,
                    )
                )
            if not selected or "translation" in selected:
                print(f"[{model_cfg.alias}] 开始个人层: translation (x{subj_repeats}) ...", flush=True)
                categories.append(
                    run_judged_eval(
                        model_cfg,
                        judge_cfg,
                        root / str(per_cfg["translation_file"]),
                        category="translation",
                        display_name="中英互译",
                        calibration_report=cal_report,
                        repeats=subj_repeats,
                    )
                )

    total_elapsed = time.perf_counter() - t0
    overall = sum(c["score"] for c in categories) / len(categories) if categories else 0.0
    run_data = {
        "model_alias": model_cfg.alias,
        "model_display_name": model_cfg.display_name,
        "model_id": model_cfg.model,
        "vendor": model_cfg.vendor,
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "total_elapsed_sec": round(total_elapsed, 2),
        "overall_score": round(overall, 4),
        "categories": categories,
    }
    json_path, md_path = save_run_outputs(run_data, runs_dir, tag=args.tag or "")
    print(f"测评完成！JSON: {json_path}\n成绩单: {md_path}")
    return 0


def _cmd_compare(args: argparse.Namespace, root: Path) -> int:
    """对比两次运行的各类分数差距（默认阈值 <= 10 个百分点）。"""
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

    order = list(PUBLIC_SUITES) + list(PERSONAL_SUITES)
    merged_cats = [by_cat[k] for k in order if k in by_cat]
    for k, v in by_cat.items():
        if k not in order:
            merged_cats.append(v)

    total_sec = sum(float(c.get("total_elapsed_sec", 0.0)) for c in merged_cats)
    overall = sum(float(c.get("score", 0.0)) for c in merged_cats) / len(merged_cats) if merged_cats else 0.0
    merged = {
        "model_alias": alias,
        "model_display_name": first.get("model_display_name", alias),
        "model_id": first.get("model_id", ""),
        "vendor": first.get("vendor", ""),
        "started_at": min(str(d.get("started_at", "")) for d in datasets),
        "finished_at": max(str(d.get("finished_at", "")) for d in datasets),
        "total_elapsed_sec": round(total_sec, 2),
        "overall_score": round(overall, 4),
        "categories": merged_cats,
    }
    json_path, md_path = save_run_outputs(merged, runs_dir, tag=args.tag or "")
    print(f"合并完成！JSON: {json_path}\n成绩单: {md_path}")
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

    p_run = sub.add_parser("run", help="运行指定模型的全部或部分测评")
    p_run.add_argument("model", help="configs/models.yaml 里配置的模型别名，如 qwen4 / ds / hy4")
    p_run.add_argument("--public-only", action="store_true", help="只跑公开层测评")
    p_run.add_argument("--personal-only", action="store_true", help="只跑个人层测评")
    p_run.add_argument("--only", nargs="+", default=None, help="只跑指定的类别名")
    p_run.add_argument("--tag", default="", help="附加文件名后缀（如 r2，避免覆盖同日文件）")

    sub.add_parser("calibrate-judge", help="用 3 道人工样题校准第三方评委模型")

    p_cmp = sub.add_parser("compare", help="对比同一模型两次重跑的各类别分数差")
    p_cmp.add_argument("run_a", help="第一次运行生成的 JSON 路径")
    p_cmp.add_argument("run_b", help="第二次运行生成的 JSON 路径")
    p_cmp.add_argument("--max-diff-pp", type=float, default=10.0, help="允许最大分差（百分点）")

    p_mrg = sub.add_parser("merge", help="合并同一模型分批跑出的多份 JSON")
    p_mrg.add_argument("runs", nargs="+", help="按先后顺序要合并的 JSON 路径（后份覆盖同名类别）")
    p_mrg.add_argument("--tag", default="", help="输出文件名可选后缀")

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    root = _resolve_root(args.root)

    if args.command == "calibrate-judge":
        return _cmd_calibrate(root)
    if args.command == "run":
        return _cmd_run(args, root)
    if args.command == "compare":
        return _cmd_compare(args, root)
    if args.command == "merge":
        return _cmd_merge(args, root)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
