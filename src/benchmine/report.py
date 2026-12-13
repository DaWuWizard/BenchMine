"""成绩单生成与对比模块：输出 JSON 结果、Markdown 成绩单与重跑一致性核验。"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmine.history import HARNESS_FIELDS, run_model_label

logger = logging.getLogger(__name__)


# ==============================================================================
# 跨模型读取与并排汇总：从 runs/*.json 中读取每个模型最新一次测评结果
# ==============================================================================


def _load_run_json(path: Path) -> dict[str, Any] | None:
    """安全读取单份测评 JSON，若不是标准 BenchMine 结果文件则返回 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("跳过无法解析的成绩单文件 path=%s err=%s", path, exc)
        return None
    if not isinstance(data, dict) or "model_alias" not in data or "categories" not in data:
        return None
    return data


def collect_latest_runs(runs_dir: Path) -> dict[str, dict[str, Any]]:
    """扫描 runs/ 目录下所有 JSON 成绩单，按模型别名优先保留最完整且最新的一条记录。

    为什么先比类别数再比时间：平时用 `--only` 抽测某几类题时会生成局部 JSON，
    不能让局部运行把已有完整 10 类成绩单的并排对比表覆盖成 `-`。
    """
    if not runs_dir.is_dir():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    for path in sorted(runs_dir.glob("*.json")):
        data = _load_run_json(path)
        if data is None:
            continue
        alias = str(data["model_alias"])
        prev = latest.get(alias)
        if prev is None:
            latest[alias] = data
            continue
        cur_key = (len(data.get("categories") or []), str(data.get("finished_at", "")))
        prev_key = (len(prev.get("categories") or []), str(prev.get("finished_at", "")))
        if cur_key >= prev_key:
            latest[alias] = data
    return latest


def _fmt_pct(score: float | None, *, measured: bool = True) -> str:
    """把 0~1 分数格式化为百分比；没测到成绩时写「无结论」，缺失时显示 '-'。"""
    if not measured:
        return "无结论"
    if score is None:
        return "-"
    return f"{score * 100:.1f}%"


# ==============================================================================
# Markdown 成绩单生成：单模型明细（分数/平均耗时/出错数）+ 多模型并排对比表
# ==============================================================================

_SECTION_NUMS = ("一", "二", "三", "四", "五")


def render_markdown_report(run_data: dict[str, Any], all_runs: dict[str, dict[str, Any]]) -> str:
    """把本次测评结果与已有模型历史成绩单合成为一份清晰易读的 Markdown 报告。

    功能目的：满足每次 `benchmine run <模型>` 跑完即得到「本模型明细 + 跨模型并排表」。
    数据流向：本次 run_data + runs/ 汇总字典 -> 生成两张表与差异说明 -> 写入 .md 文件。
    """
    alias = str(run_data["model_alias"])
    display = str(run_data.get("model_display_name", alias))
    finished_at = str(run_data.get("finished_at", ""))
    total_sec = float(run_data.get("total_elapsed_sec", 0.0))
    screening_notes = [str(n) for n in (run_data.get("screening_notes") or [])]
    screening_line = f"- 筛题说明：{'；'.join(screening_notes)}" if screening_notes else ""
    harness_lines = []
    if run_data.get("harness"):
        harness_lines.append(
            f"- Harness `{run_data['harness']} {run_data['harness_version']}` · "
            f"思考档 `{run_data['thinking']}` · 模式 `{run_data['harness_mode']}`"
        )

    lines: list[str] = [
        f"# BenchMine 测评成绩单：{display} (`{alias}`)",
        "",
        f"- 测评时间：{finished_at}",
        f"- 模型标识：`{run_data.get('model_id', '')}`",
        *harness_lines,
        f"- 题库版本：{run_data.get('bench_version') or '未打版本'}"
        f"（指纹 `{run_data.get('bench_fingerprint') or '-'}`）",
        f"- 总耗时：{total_sec / 60:.1f} 分钟（{total_sec:.1f} 秒）",
        f"- 综合总均分：{_fmt_pct(run_data.get('overall_score'))}",
        f"- 超时率：{float(run_data.get('timeout_rate') or 0) * 100:.1f}%"
        f"（{int(run_data.get('timeout_count', 0))}/{int(run_data.get('timeout_total', 0))} 样本，单列、不进总分）",
        *([screening_line] if screening_line else []),
        "",
        "## 一、本次分类成绩明细",
        "",
        "| 层级 | 类别 | 题数 | 有效题 | 重复 | 分数 | 超时率 | 平均单次耗时(秒) | 答错数 | 环境错误 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    ordered_cats: list[tuple[str, str]] = []
    for cat in run_data.get("categories") or []:
        cid = str(cat["category"])
        cname = str(cat.get("display_name", cid))
        layer_label = "公开层" if cat.get("layer") == "public" else "个人层"
        ordered_cats.append((cid, cname))
        lines.append(
            f"| {layer_label} | {cname} | {cat.get('task_count', 0)} | "
            f"{cat.get('graded_task_count', cat.get('task_count', 0))} | "
            f"{cat.get('repeats', 1)} | {_fmt_pct(cat.get('score'), measured=bool(cat.get('score_measured', True)))} | "
            f"{float(cat.get('timeout_rate') or 0) * 100:.1f}% | "
            f"{float(cat.get('avg_elapsed_sec', 0.0)):.2f} | {int(cat.get('errors', 0))} | {int(cat.get('env_errors', 0))} |"
        )

    # 超时 / 限流 / 空输出这些环境错误单独列一张表：它们不计分也不进分母，但要看得见
    env_rows = [
        (cat, rec)
        for cat in run_data.get("categories") or []
        for rec in (cat.get("env_error_records") or [])
    ]
    section_no = 1  # 章节序号跟着实际出现的章节跑，没有环境错误时不会出现「二」却直接跳「三」
    if env_rows:
        section_no += 1
        lines.extend(
            [
                "",
                f"## {_SECTION_NUMS[section_no - 1]}、环境错误（不计分、也不进分母）",
                "",
                "这些题不是模型答错，是超时、限流、连不上或被掐断，重跑同样的命令就能补上。",
                "",
                "| 类别 | 题号 | 类型 | 说明 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for cat, rec in env_rows:
            lines.append(
                f"| {cat.get('display_name', cat['category'])} | {rec.get('task_id', '')} | "
                f"{rec.get('kind', '')} | {str(rec.get('detail', ''))[:120]} |"
            )
        lines.append("")

    truncated_rows = [
        (cat, rec)
        for cat in run_data.get("categories") or []
        for rec in (cat.get("truncated_records") or [])
    ]
    if truncated_rows:
        section_no += 1
        lines.extend(
            [
                "",
                f"## {_SECTION_NUMS[section_no - 1]}、回答被截断（不记答错、不进分母）",
                "",
                "这些回答撞了输出上限没写完。想测到它们，把模型配置里的 max_tokens 调大后重跑。",
                "",
                "| 类别 | 题号 | 停止原因 |",
                "| --- | --- | --- |",
            ]
        )
        for cat, rec in truncated_rows:
            lines.append(
                f"| {cat.get('display_name', cat['category'])} | {rec.get('task_id', '')} | {rec.get('stop_reason', '')} |"
            )
        lines.append("")

    section_no += 1
    lines.extend(["", f"## {_SECTION_NUMS[section_no - 1]}、与已有模型并排对比", ""])
    # 新旧题库不混比：只把跟本次同一版本、同一指纹的成绩放进并排表。
    my_version = str(run_data.get("bench_version") or "")
    my_fingerprint = str(run_data.get("bench_fingerprint") or "")
    comparable: dict[str, dict[str, Any]] = {}
    mismatched: list[str] = []
    for other_alias, other in all_runs.items():
        if other_alias == alias:
            continue
        same = (
            str(other.get("bench_version") or "") == my_version
            and str(other.get("bench_fingerprint") or "") == my_fingerprint
        )
        if same:
            comparable[other_alias] = other
        else:
            mismatched.append(f"{other_alias}（{other.get('bench_version') or '未打版本'}）")
    if mismatched:
        lines.append(
            "不同题库版本的历史成绩未并排比较：" + "、".join(sorted(mismatched)) + "。换题前后分数不可混比。"
        )
        lines.append("")
    merged = {**comparable, alias: run_data}
    aliases = sorted(merged.keys())

    # 收集所有出现过的类别（保留公开层在前、个人层在后的顺序）
    cat_order: list[tuple[str, str]] = []
    seen_cats: set[str] = set()
    for _m in [run_data, *merged.values()]:
        for cat in _m.get("categories") or []:
            cid = str(cat["category"])
            if cid not in seen_cats:
                seen_cats.add(cid)
                cat_order.append((cid, str(cat.get("display_name", cid))))

    header = "| 类别 | " + " | ".join(run_model_label(merged[key]) for key in aliases) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in aliases) + " |"
    lines.extend([header, sep])

    for cid, cname in cat_order:
        row_cells = [cname]
        for m_alias in aliases:
            cats_map = {c["category"]: c for c in (merged[m_alias].get("categories") or [])}
            c_obj = cats_map.get(cid)
            if c_obj is None:
                row_cells.append("-")
            elif not c_obj.get("score_measured", True):
                row_cells.append("无结论")
            else:
                row_cells.append(
                    f"{_fmt_pct(c_obj.get('score'))} "
                    f"({float(c_obj.get('avg_elapsed_sec', 0.0)):.1f}s, err={int(c_obj.get('errors', 0))})"
                )
        lines.append("| " + " | ".join(row_cells) + " |")

    # 汇总总均分行
    overall_cells = ["**综合总均分**"]
    for m_alias in aliases:
        overall_cells.append(f"**{_fmt_pct(merged[m_alias].get('overall_score'))}**")
    lines.append("| " + " | ".join(overall_cells) + " |")
    lines.append("")
    return "\n".join(lines)


def save_run_outputs(
    run_data: dict[str, Any],
    runs_dir: Path,
    *,
    tag: str = "",
) -> tuple[Path, Path]:
    """把测评结果保存为 runs/<日期>-<模型>.json 和对应 .md，并同步更新汇总对比表。"""
    runs_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    alias = str(run_data["model_alias"])
    suffix = f"-{tag}" if tag else ""
    stem = f"{date_str}-{alias}{suffix}"
    if run_data.get("run_key") or run_data.get("harness"):
        run_id = str(run_data.get("run_key") or "").rsplit("|", 1)[-1]
        if run_id.isdecimal() or run_data.get("harness"):
            stem += f"-{run_id if run_id.isdecimal() else time.time_ns()}"

    json_path = runs_dir / f"{stem}.json"
    md_path = runs_dir / f"{stem}.md"

    existing = collect_latest_runs(runs_dir)
    md_text = render_markdown_report(run_data, existing)

    json_path.write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path


def compare_two_runs(run_a_path: Path, run_b_path: Path, *, max_diff_pp: float = 10.0) -> dict[str, Any]:
    """对比同一模型两次重跑的各类别分差（单位：百分点），核验稳定性是否在阈值内。"""
    run_a = _load_run_json(run_a_path)
    run_b = _load_run_json(run_b_path)
    if run_a is None or run_b is None:
        raise ValueError("无法读取用于对比的两次运行 JSON 文件")
    if any(run_a.get(key, "") != run_b.get(key, "") for key in HARNESS_FIELDS):
        raise ValueError("diff 需要同一 Harness、版本、有效思考档和模式")
    if run_a.get("harness") and run_a.get("model_id") != run_b.get("model_id"):
        raise ValueError("diff 需要同一 Harness 模型")

    cats_a = {c["category"]: c for c in run_a["categories"]}
    cats_b = {c["category"]: c for c in run_b["categories"]}
    diffs: list[dict[str, Any]] = []
    unmeasured: list[str] = []
    all_within_limit = True

    for cid in sorted(set(cats_a) & set(cats_b)):
        if any(not cat.get("score_measured", True) or cat.get("score") is None for cat in (cats_a[cid], cats_b[cid])):
            unmeasured.append(cid)
            continue
        sa = float(cats_a[cid]["score"])
        sb = float(cats_b[cid]["score"])
        diff_pp = abs(sa - sb) * 100.0
        within = diff_pp <= max_diff_pp + 1e-9
        if not within:
            all_within_limit = False
        diffs.append(
            {
                "category": cid,
                "score_a": round(sa, 4),
                "score_b": round(sb, 4),
                "diff_pp": round(diff_pp, 2),
                "within_limit": within,
            }
        )
    version_a = str(run_a.get("bench_version") or "")
    version_b = str(run_b.get("bench_version") or "")
    fp_a = str(run_a.get("bench_fingerprint") or "")
    fp_b = str(run_b.get("bench_fingerprint") or "")
    same_version = version_a == version_b and fp_a == fp_b
    return {
        "run_a": str(run_a_path),
        "run_b": str(run_b_path),
        "max_diff_pp": max_diff_pp,
        "passed": bool(diffs) and all_within_limit and same_version,
        "same_bench_version": same_version,
        "version_a": version_a,
        "version_b": version_b,
        "categories": diffs,
        "unmeasured_categories": unmeasured,
    }
