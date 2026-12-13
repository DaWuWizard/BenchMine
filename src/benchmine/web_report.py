"""`benchmine report`：生成一个网页报告，每个模型、每条渠道一条趋势线。

为什么要这个模块（给不懂代码的人看）：
终端里的表格适合扫一眼，但「这个模型这三个月是变好还是变差」「哪条渠道缩水了」
这种事要看曲线。本模块从本地 SQLite 历史库里读数据，产出一个**独立的 HTML 文件**：
  - 不联网、不引外部 JS/CSS（趋势线是用最原始的 SVG 画的），发出去也能看；
  - 每个模型一条总分趋势线，多渠道的模型每个渠道一条（虚线区分）；
  - 附一张类目对比表、环境错误统计、以及「每类该用谁」的结论。

数据流向：
  runs/history.sqlite（runs / categories / items / env_errors）
  -> 按模型和渠道分组、按时间排序
  -> 算出坐标点 -> 画成 SVG 折线 -> 拼成 HTML -> 写到 runs/report-<时间>.html
"""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmine.history import HistoryStore, default_db_path, now_iso, run_model_label

logger = logging.getLogger(__name__)


# 一条趋势线的颜色（循环使用；都是深色，白底上看得清）
LINE_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#e377c2")


@dataclass
class Series:
    """一条趋势线：某个模型（可能限定某条渠道）的历次总分。"""

    label: str
    channel: str = ""
    points: list[tuple[str, float]] = field(default_factory=list)  # (时间, 分数 0~1)
    color: str = "#1f77b4"
    dashed: bool = False

    @property
    def latest(self) -> float | None:
        return self.points[-1][1] if self.points else None


def collect_series(store: HistoryStore, *, aliases: list[str] | None = None, limit: int = 30) -> list[Series]:
    """从历史库里取出每个模型（分渠道）的总分趋势。

    同一模型的多个渠道会画成多条线（虚线），这样能一眼看出哪条渠道缩水了。
    """
    runs = store.query_runs(limit=200)
    if aliases:
        runs = [r for r in runs if str(r.get("model_alias")) in set(aliases)]

    # 按 (模型, 渠道) 分组
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in reversed(runs):  # query_runs 是新的在前，反过来得到时间正序
        score = run.get("overall_score")
        if score is None:
            continue
        key = (str(run.get("model_alias")), str(run.get("channel") or ""))
        grouped.setdefault(key, []).append(run)

    series: list[Series] = []
    color_index = 0
    for (alias, channel), rows in grouped.items():
        rows = rows[-limit:]
        model_label = run_model_label(rows[-1])
        label = model_label if not channel else f"{model_label} · {channel}"
        series.append(
            Series(
                label=label,
                channel=channel,
                points=[(str(r.get("finished_at", ""))[:16].replace("T", " "), float(r["overall_score"])) for r in rows],
                color=LINE_COLORS[color_index % len(LINE_COLORS)],
                dashed=bool(channel),
            )
        )
        color_index += 1
    return series


def _svg_trend(series: list[Series], width: int = 900, height: int = 320) -> str:
    """把趋势数据画成一张 SVG 折线图（纯手写，不依赖任何图表库）。"""
    if not series or not any(s.points for s in series):
        return "<p class='muted'>历史库里还没有可画的数据。</p>"

    pad_left, pad_right, pad_top, pad_bottom = 56, 24, 16, 46
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    # X 轴用「所有点里最早和最晚的时间」；Y 轴固定 0~100%
    all_points = [p for s in series for p in s.points]
    times = [p[0] for p in all_points]
    n = len(times)

    def x_at(index: int) -> float:
        if n <= 1:
            return pad_left + plot_w / 2
        return pad_left + plot_w * index / (n - 1)

    def y_at(score: float) -> float:
        return pad_top + plot_h * (1 - min(max(score, 0.0), 1.0))

    parts: list[str] = [
        f"<svg viewBox='0 0 {width} {height}' class='trend' role='img' aria-label='分数趋势'>"
    ]
    # 网格线与 Y 轴刻度
    for pct in (0, 25, 50, 75, 100):
        y = y_at(pct / 100)
        parts.append(f"<line x1='{pad_left}' y1='{y:.1f}' x2='{width - pad_right}' y2='{y:.1f}' class='grid'/>")
        parts.append(f"<text x='{pad_left - 8}' y='{y + 4:.1f}' class='tick' text-anchor='end'>{pct}%</text>")

    # X 轴标签：最多标 6 个时间点，避免挤在一起
    if n > 1:
        step = max(1, n // 6)
        for i in range(0, n, step):
            x = x_at(i)
            parts.append(f"<text x='{x:.1f}' y='{height - pad_bottom + 18}' class='tick' text-anchor='middle'>{html.escape(times[i])}</text>")

    for s in series:
        if len(s.points) < 2:
            # 只有一个点：画个圆点，画不出线
            for idx, (_t, score) in enumerate(s.points):
                parts.append(f"<circle cx='{x_at(idx):.1f}' cy='{y_at(score):.1f}' r='4' fill='{s.color}'/>")
            continue
        path = " ".join(
            f"{'M' if i == 0 else 'L'}{x_at(i):.1f},{y_at(score):.1f}" for i, (_t, score) in enumerate(s.points)
        )
        dash = " stroke-dasharray='6 4'" if s.dashed else ""
        parts.append(f"<path d='{path}' fill='none' stroke='{s.color}' stroke-width='2'{dash}/>")
        for i, (_t, score) in enumerate(s.points):
            parts.append(f"<circle cx='{x_at(i):.1f}' cy='{y_at(score):.1f}' r='3' fill='{s.color}'>")
            parts.append(f"<title>{html.escape(s.label)} {html.escape(s.points[i][0])}：{score * 100:.1f}%</title></circle>")
    parts.append("</svg>")
    return "".join(parts)


def _legend(series: list[Series]) -> str:
    """图例：每条线一个色块 + 名字 + 最新分数。"""
    items = []
    for s in series:
        latest = "-" if s.latest is None else f"{s.latest * 100:.1f}%"
        dash = " dashed" if s.dashed else ""
        items.append(
            f"<li><span class='swatch{dash}' style='background:{s.color}'></span>"
            f"{html.escape(s.label)} <b>{latest}</b></li>"
        )
    return "<ul class='legend'>" + "".join(items) + "</ul>"


def collect_category_table(store: HistoryStore, aliases: list[str] | None = None, recent_runs: int = 5) -> list[dict[str, Any]]:
    """把每个模型的类目成绩摄平成一张表（含「每类该用谁」、分数波动、速度和估算花费）。

    同一个模型只看最近 recent_runs 次运行：多次跑同一类就算平均分差，
    分差就是设计稿说的「误差范围」；速度用每题平均耗时；花费按类目单价估（本地模型算 0）。
    """
    from benchmine.adaptive import DEFAULT_COST_PER_TASK_USD

    # 先把每个模型最近几次运行的类目成绩收到一起
    history: dict[str, dict[str, list[float]]] = {}
    speed: dict[str, dict[str, list[float]]] = {}
    latest_runs: dict[str, dict[str, Any]] = {}
    for run in store.query_runs(limit=100):
        alias = str(run.get("model_alias"))
        if aliases and alias not in set(aliases):
            continue
        latest_runs.setdefault(alias, run)

    for alias, run in latest_runs.items():
        recent_ids = [int(r["id"]) for r in store.query_runs(alias, limit=recent_runs)]
        for run_id in recent_ids:
            label = run_model_label(run)
            for cat in store.run_categories(run_id):
                score = cat.get("score")
                measured = cat.get("score_measured")
                if score is None or (measured is not None and not int(measured)):
                    continue  # 没测到的类目不参与「该用谁」，也不算误差
                history.setdefault(label, {}).setdefault(str(cat.get("category")), []).append(float(score))
                elapsed = float(cat.get("avg_elapsed_sec") or 0.0)
                if elapsed > 0:
                    speed.setdefault(label, {}).setdefault(str(cat.get("category")), []).append(elapsed)

    table = []
    categories = sorted({cat for per in history.values() for cat in per})
    for category in categories:
        per_model: dict[str, float] = {}
        spread: dict[str, float] = {}
        per_task_sec: dict[str, float] = {}
        cost: dict[str, float] = {}
        for alias, cats in history.items():
            scores = cats.get(category)
            if not scores:
                continue
            per_model[alias] = sum(scores) / len(scores)
            spread[alias] = _pstdev(scores)
            secs = speed.get(alias, {}).get(category) or []
            per_task_sec[alias] = sum(secs) / len(secs) if secs else 0.0
            cost[alias] = DEFAULT_COST_PER_TASK_USD.get(category, 0.005)

        if not per_model:
            continue
        best_alias = max(per_model, key=lambda a: per_model[a])
        table.append(
            {
                "category": category,
                "scores": per_model,
                "spread": spread,
                "per_task_sec": per_task_sec,
                "cost_per_task": cost[best_alias],
                "best": best_alias,
                "best_score": per_model[best_alias],
            }
        )
    table.sort(key=lambda row: -row["best_score"])
    return table


def _pstdev(values: list[float]) -> float:
    """总体标准差（手实现，不引入 numpy）。只跑过一次时返回 0。"""
    import statistics

    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)


def render_html_report(
    *,
    series: list[Series],
    category_table: list[dict[str, Any]],
    env_error_counts: dict[str, int],
    bench_version: str = "",
    generated_at: str = "",
) -> str:
    """拼出完整的 HTML 报告页面（自带样式，单文件可直接分享）。"""
    generated_at = generated_at or now_iso()
    # 表头里的模型名从趋势数据取，并与类目表里出现过的模型合并，保证两边顺序一致
    models = sorted({s.label.split(" · ")[0] for s in series} | {a for row in category_table for a in row["scores"]})

    cat_rows = []
    for row in category_table:
        # 关键：单元格要按表头的顺序排，否则分数会跑到别的模型名下
        cells = ""
        for alias in models:
            score = row["scores"].get(alias)
            if score is None:
                cells += "<td class='muted'>本次没测到</td>"
                continue
            plus_minus = row.get("spread", {}).get(alias, 0.0)
            secs = row.get("per_task_sec", {}).get(alias, 0.0)
            tail = f"<span class='muted'>±{plus_minus * 100:.1f}pp</span>" if plus_minus else ""
            speed = f"<span class='muted'>{secs:.0f}s/题</span>" if secs else ""
            star = " ★" if alias == row["best"] else ""
            cells += f"<td>{score * 100:.1f}%{star}<br/>{tail} {speed}</td>"
        cat_rows.append(
            f"<tr><th>{html.escape(row['category'])}</th>{cells}"
            f"<td class='best'>{html.escape(row['best'])}</td>"
            f"<td class='muted'>≈${row.get('cost_per_task', 0):.3f}/题</td></tr>"
        )
    head_cells = "".join(f"<th>{html.escape(a)}</th>" for a in models)

    env_rows = "".join(
        f"<tr><th>{html.escape(kind)}</th><td>{count}</td></tr>" for kind, count in sorted(env_error_counts.items())
    ) or "<tr><th>没有环境错误</th><td>0</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>BenchMine 报告 · {html.escape(generated_at)}</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", "Helvetica Neue", sans-serif; margin: 32px; color: #222; background: #fff; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  h2 {{ font-size: 17px; margin-top: 32px; border-bottom: 1px solid #eee; padding-bottom: 6px; }}
  .muted {{ color: #777; font-size: 13px; }}
  .trend {{ width: 100%; max-width: 900px; height: auto; }}
  .grid {{ stroke: #eee; stroke-width: 1; }}
  .tick {{ font-size: 11px; fill: #888; }}
  .legend {{ list-style: none; padding: 0; display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; }}
  .legend li {{ display: flex; align-items: center; gap: 6px; }}
  .swatch {{ width: 18px; height: 3px; display: inline-block; }}
  .swatch.dashed {{ background-image: linear-gradient(90deg, currentColor 60%, transparent 60%); }}
  table {{ border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #e5e5e5; padding: 6px 10px; text-align: left; }}
  th {{ background: #fafafa; }}
  td.best {{ font-weight: 600; }}
</style>
</head>
<body>
<h1>BenchMine 测评报告</h1>
<p class="muted">生成时间 {html.escape(generated_at)} · 题库版本 {html.escape(bench_version or '未打版本')} · 数据来源：本地历史库</p>

<h2>分数趋势（每个模型一条线，虚线是不同渠道）</h2>
{_svg_trend(series)}
{_legend(series)}

<h2>每类该用谁（最近几次运行的平均分，带误差范围、速度和估算花费）</h2>
<table>
  <tr><th>类目</th>{head_cells}<th>结论</th><th>估算花费</th></tr>
  {''.join(cat_rows) or "<tr><td colspan='3' class='muted'>还没有可比的数据</td></tr>"}
</table>
<p class="muted">★ 表示该类目最高分；± 是同一个模型多次跑的波动（只跑过一次就没有 ±）；
花费按类目单价估，本地模型实际为 0，仅用于预算参考。环境错误（限流、超时）不计入分数，
所以某类缺席可能只是这次没跑到。</p>

<h2>环境错误统计（不计分，只说明这次有多少题没测到）</h2>
<table>
  <tr><th>类型</th><th>次数</th></tr>
  {env_rows}
</table>
</body>
</html>
"""


def write_report(root: Path, bench_cfg: dict[str, Any], *, aliases: list[str] | None = None, tag: str = "") -> Path:
    """从历史库生成 HTML 报告并写到 runs/ 下，返回文件路径。"""
    bench_cfg = bench_cfg or {}
    db_path = default_db_path(root, bench_cfg)
    with HistoryStore(db_path) as store:
        series = collect_series(store, aliases=aliases)
        category_table = collect_category_table(store, aliases=aliases)
        env_counts: dict[str, int] = {}
        for run in store.query_runs(limit=20):
            for row in store.env_errors(int(run["id"])):
                kind = str(row.get("kind") or "unknown")
                env_counts[kind] = env_counts.get(kind, 0) + 1
        from benchmine.bench_version import load_version

        version = str(load_version(root).get("version") or "")

    page = render_html_report(
        series=series,
        category_table=category_table,
        env_error_counts=env_counts,
        bench_version=version,
    )

    runs_dir = root / str(bench_cfg.get("runs_dir", "runs"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{tag}" if tag else ""
    out_path = runs_dir / f"report-{now_iso()[:10]}{suffix}.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
