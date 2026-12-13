"""本地历史库：每次测评的成绩写进一个 SQLite 文件，随时用 `benchmine history` 回看。

为什么要这个模块（给不懂代码的人看）：
设计稿说「每次成绩都存进本地历史，能看同一个模型、同一条渠道随时间的变化」。
runs/ 目录里是一堆 JSON，翻起来麻烦，也没法画趋势。这里用一个 SQLite 文件（默认
runs/history.sqlite）把每次运行的总分、每类分数、每道题对错、环境错误都存成表格，
history 命令和后面的 report 趋势线都从这里读。

数据流向：
  成绩单字典 run_data -> HistoryStore.record_run() 写三张表
    runs（一次运行一行：模型、渠道、档位、总分、耗时）
    categories（这次运行里每个类目一行分数）
    items（每道题一行：对错、耗时、重复次数、环境错误次数）
    env_errors（每条环境错误一行，方便之后重跑）
  -> query_runs() / item_results() / score_trend() 读出来给人看或画图
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_NAME = "history.sqlite"
HARNESS_FIELDS = ("harness", "harness_version", "thinking", "harness_mode")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_key TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    model_display_name TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL DEFAULT '',
    vendor TEXT NOT NULL DEFAULT '',
    harness TEXT NOT NULL DEFAULT '',
    harness_version TEXT NOT NULL DEFAULT '',
    thinking TEXT NOT NULL DEFAULT '',
    harness_mode TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL DEFAULT '',
    quantization TEXT NOT NULL DEFAULT '',
    bench_version TEXT NOT NULL DEFAULT '',
    bench_fingerprint TEXT NOT NULL DEFAULT '',
    tier TEXT NOT NULL DEFAULT '',
    purpose TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL DEFAULT '',
    finished_at TEXT NOT NULL DEFAULT '',
    total_elapsed_sec REAL NOT NULL DEFAULT 0,
    overall_score REAL
);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model_alias, finished_at);

CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    layer TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    score REAL,
    score_measured INTEGER NOT NULL DEFAULT 1,
    task_count INTEGER NOT NULL DEFAULT 0,
    graded_task_count INTEGER NOT NULL DEFAULT 0,
    repeats INTEGER NOT NULL DEFAULT 1,
    avg_elapsed_sec REAL NOT NULL DEFAULT 0,
    errors INTEGER NOT NULL DEFAULT 0,
    env_errors INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_categories_run ON categories(run_id);
CREATE INDEX IF NOT EXISTS idx_categories_name ON categories(category);

CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    task_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    score REAL,
    graded INTEGER NOT NULL DEFAULT 1,
    graded_runs INTEGER NOT NULL DEFAULT 0,
    env_runs INTEGER NOT NULL DEFAULT 0,
    repeats INTEGER NOT NULL DEFAULT 0,
    avg_elapsed_sec REAL NOT NULL DEFAULT 0,
    detail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_items_run ON items(run_id);
CREATE INDEX IF NOT EXISTS idx_items_task ON items(category, task_id);

CREATE TABLE IF NOT EXISTS env_errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    task_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    repeat INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_env_errors_run ON env_errors(run_id);

-- quick 命令的基线：同一个模型 + 同一条渠道只留最新一条
CREATE TABLE IF NOT EXISTS baselines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_alias TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT '',
    runs INTEGER NOT NULL DEFAULT 0,
    mean_score REAL NOT NULL DEFAULT 0,
    std_score REAL NOT NULL DEFAULT 0,
    mean_latency_sec REAL NOT NULL DEFAULT 0,
    mean_output_chars REAL NOT NULL DEFAULT 0,
    anchor_count INTEGER NOT NULL DEFAULT 0,
    fingerprint TEXT NOT NULL DEFAULT '',
    task_key TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_baselines_model ON baselines(model_alias, channel, created_at);
"""


def default_db_path(root: Path, bench_cfg: dict[str, Any] | None = None) -> Path:
    """历史库默认位置：runs/history.sqlite（runs/ 已被 gitignore，不会进仓库）。"""
    runs_dir = root / str((bench_cfg or {}).get("runs_dir", "runs"))
    return runs_dir / DEFAULT_DB_NAME


def run_model_label(run: dict[str, Any]) -> str:
    if not run.get("harness"):
        return str(run.get("model_alias", ""))
    return str(run.get("model_display_name") or run.get("model_alias") or "")


class HistoryStore:
    """本地 SQLite 历史库的读写封装。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 并行 compare 会在工作线程里写历史库；调用方用锁串行化写入，因此这里
        # 允许同一连接跨线程使用，否则工作线程会撞 sqlite3.ProgrammingError。
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Serialize schema upgrades when multiple compare processes open an old DB."""
        self.conn.execute("BEGIN IMMEDIATE")
        with self.conn:
            for table, columns in (("baselines", ("task_key",)), ("runs", ("bench_fingerprint", *HARNESS_FIELDS))):
                have = {str(row[1]) for row in self.conn.execute(f"PRAGMA table_info({table})")}
                for column in columns:
                    if column not in have:
                        self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "HistoryStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def record_run(
        self,
        run_data: dict[str, Any],
        *,
        run_key: str = "",
        tier: str = "",
        purpose: str = "",
        channel: str = "",
        quantization: str = "",
        bench_version: str = "",
    ) -> int:
        """把一次运行的成绩单写进历史库，返回这次运行的自增 id。

        重复写同一份 run_key 时会先删掉旧记录，避免同一次运行被记两遍。
        """
        run_key = run_key or str(run_data.get("run_key") or "")
        if run_key:
            old = self.conn.execute("SELECT id FROM runs WHERE run_key = ?", (run_key,)).fetchall()
            for row in old:
                self._delete_run(int(row["id"]))

        score = run_data.get("overall_score")
        cur = self.conn.execute(
            """
            INSERT INTO runs (run_key, model_alias, model_display_name, model_id, vendor, channel,
                              quantization, bench_version, bench_fingerprint, tier, purpose, started_at,
                              finished_at, total_elapsed_sec, overall_score, harness, harness_version,
                              thinking, harness_mode)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                run_key,
                str(run_data.get("model_alias", "")),
                str(run_data.get("model_display_name", "")),
                str(run_data.get("model_id", "")),
                str(run_data.get("vendor", "")),
                channel or str(run_data.get("channel", "")),
                quantization or str(run_data.get("quantization", "")),
                bench_version or str(run_data.get("bench_version", "")),
                str(run_data.get("bench_fingerprint", "")),
                tier or str(run_data.get("tier", "")),
                purpose or str(run_data.get("purpose", "")),
                str(run_data.get("started_at", "")),
                str(run_data.get("finished_at", "")),
                float(run_data.get("total_elapsed_sec") or 0.0),
                float(score) if score is not None else None,
                *(str(run_data.get(key) or "") for key in HARNESS_FIELDS),
            ),
        )
        run_id = int(cur.lastrowid)

        for cat in run_data.get("categories") or []:
            self.conn.execute(
                """
                INSERT INTO categories (run_id, category, layer, display_name, score, score_measured,
                                        task_count, graded_task_count, repeats, avg_elapsed_sec,
                                        errors, env_errors)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id,
                    str(cat.get("category", "")),
                    str(cat.get("layer", "")),
                    str(cat.get("display_name", "")),
                    float(cat["score"]) if cat.get("score_measured", True) and cat.get("score") is not None else None,
                    1 if cat.get("score_measured", True) else 0,
                    int(cat.get("task_count") or 0),
                    int(cat.get("graded_task_count", cat.get("task_count")) or 0),
                    int(cat.get("repeats") or 1),
                    float(cat.get("avg_elapsed_sec") or 0.0),
                    int(cat.get("errors") or 0),
                    int(cat.get("env_errors") or 0),
                ),
            )
            for item in cat.get("items") or []:
                attempts = item.get("attempts") or []
                elapsed_vals = [float(a.get("elapsed_sec") or 0.0) for a in attempts]
                self.conn.execute(
                    """
                    INSERT INTO items (run_id, category, task_id, title, score, graded, graded_runs,
                                       env_runs, repeats, avg_elapsed_sec, detail)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        run_id,
                        str(cat.get("category", "")),
                        str(item.get("id", "")),
                        str(item.get("title", "")),
                        float(item["score"]) if item.get("score") is not None else None,
                        1 if item.get("graded", True) else 0,
                        int(item.get("graded_runs") or 0),
                        int(item.get("env_runs") or 0),
                        len(attempts),
                        round(sum(elapsed_vals) / len(elapsed_vals), 3) if elapsed_vals else 0.0,
                        json.dumps(
                            {
                                "failures": item.get("failures") or [],
                                "error": item.get("error") or "",
                            },
                            ensure_ascii=False,
                        )[:2000],
                    ),
                )
            for rec in cat.get("env_error_records") or []:
                self.conn.execute(
                    """
                    INSERT INTO env_errors (run_id, category, task_id, title, repeat, kind, detail)
                    VALUES (?,?,?,?,?,?,?)
                    """,
                    (
                        run_id,
                        str(rec.get("category", cat.get("category", ""))),
                        str(rec.get("task_id", "")),
                        str(rec.get("title", "")),
                        int(rec.get("repeat") or 0),
                        str(rec.get("kind", "")),
                        str(rec.get("detail", ""))[:500],
                    ),
                )

        self.conn.commit()
        return run_id

    def _delete_run(self, run_id: int) -> None:
        for table in ("items", "categories", "env_errors"):
            self.conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
        self.conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    # ------------------------------------------------------------------
    # 读取
    # ------------------------------------------------------------------

    def query_runs(self, alias: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """列出运行记录（新到旧）；给了 alias 就只看这个模型。"""
        sql = "SELECT * FROM runs"
        params: list[Any] = []
        if alias:
            sql += " WHERE model_alias = ?"
            params.append(alias)
        sql += " ORDER BY finished_at DESC, id DESC LIMIT ?"
        params.append(int(limit))
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def latest_run(self, alias: str, *, category: str | None = None, tier: str = "", channel: str | None = None) -> dict[str, Any] | None:
        """取某个模型最近一次运行（可选只看含某类目、某个档位、某条渠道的运行）。"""
        sql = "SELECT * FROM runs"
        params: list[Any] = [alias]
        sql += " WHERE model_alias = ?"
        if category:
            sql += " AND id IN (SELECT run_id FROM categories WHERE category = ?)"
            params.append(category)
        if tier:
            sql += " AND tier = ?"
            params.append(tier)
        if channel is not None:
            sql += " AND channel = ?"
            params.append(channel)
        sql += " ORDER BY finished_at DESC, id DESC LIMIT 1"
        row = self.conn.execute(sql, params).fetchall()
        return dict(row[0]) if row else None

    def run_categories(self, run_id: int) -> list[dict[str, Any]]:
        """某次运行里每个类目的分数。"""
        rows = self.conn.execute(
            "SELECT * FROM categories WHERE run_id = ? ORDER BY category", (run_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def item_results(self, run_id: int, *, category: str | None = None) -> list[dict[str, Any]]:
        """某次运行的逐题结果；第二期的「以前对现在错」对比就靠它。"""
        sql = "SELECT * FROM items WHERE run_id = ?"
        params: list[Any] = [run_id]
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY category, task_id"
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]

    def env_errors(self, run_id: int | None = None) -> list[dict[str, Any]]:
        """列出环境错误（不给 run_id 就列全库），供「哪些题因为环境问题没测到」重跑用。"""
        if run_id is None:
            rows = self.conn.execute(
                "SELECT e.*, r.model_alias, r.finished_at FROM env_errors e "
                "JOIN runs r ON r.id = e.run_id ORDER BY r.id DESC, e.id"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM env_errors WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def save_baseline(self, row: dict[str, Any]) -> int:
        """存一条 quick 基线（同一个模型 + 渠道 + 同一套题只留最新的一条）。

        task_key 是「这次基线量的是哪几道题」的指纹：只跑几道锚点题量的基线不能拿去
        跟全量成绩比，所以分开存。
        """
        task_key = str(row.get("task_key") or "")
        self.conn.execute(
            "DELETE FROM baselines WHERE model_alias = ? AND channel = ? AND task_key = ?",
            (str(row.get("model_alias", "")), str(row.get("channel", "")), task_key),
        )
        cur = self.conn.execute(
            """
            INSERT INTO baselines (model_alias, channel, runs, mean_score, std_score,
                                   mean_latency_sec, mean_output_chars, anchor_count, fingerprint,
                                   task_key, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                str(row.get("model_alias", "")),
                str(row.get("channel", "")),
                int(row.get("runs") or 0),
                float(row.get("mean_score") or 0.0),
                float(row.get("std_score") or 0.0),
                float(row.get("mean_latency_sec") or 0.0),
                float(row.get("mean_output_chars") or 0.0),
                int(row.get("anchor_count") or 0),
                str(row.get("fingerprint", "")),
                task_key,
                str(row.get("created_at") or now_iso()),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def latest_baseline(self, alias: str, channel: str = "", task_key: str | None = None) -> dict[str, Any] | None:
        """读这个模型这条渠道的最新基线。

        task_key 给了就只要「同一套题」的基线（--only 跑子集时必须这样），
        没给就退回“任何基线”（兼容旧数据）。
        """
        sql = "SELECT * FROM baselines WHERE model_alias = ? AND channel = ?"
        params: list[Any] = [alias, channel or ""]
        if task_key is not None:
            sql += " AND task_key = ?"
            params.append(task_key)
        sql += " ORDER BY created_at DESC, id DESC LIMIT 1"
        row = self.conn.execute(sql, params).fetchall()
        return dict(row[0]) if row else None

    def score_trend(self, alias: str, *, category: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        """某个模型（或某个类目）的分数随时间变化，第四期网页报告的趋势线从这里取数。

        取的是「最新的那几条」（按时间正序返回）：跑了几十次以后，大巫要看的是最近的变化，
        不是最早的历史。
        """
        inner = (
            "SELECT r.id, r.finished_at, r.total_elapsed_sec, "
            + ("c.score AS score" if category else "r.overall_score AS score")
            + " FROM runs r "
            + ("JOIN categories c ON c.run_id = r.id AND c.category = ? AND c.score_measured = 1 " if category else "")
            + "WHERE r.model_alias = ? AND score IS NOT NULL "
            "ORDER BY r.finished_at DESC, r.id DESC LIMIT ?"
        )
        params: list[Any] = []
        if category:
            params.append(category)
        params.extend([alias, int(limit)])
        # 先取最新的 N 条，再按时间正序排好给趋势线用
        sql = f"SELECT * FROM ({inner}) ORDER BY finished_at ASC, id ASC"
        return [dict(row) for row in self.conn.execute(sql, params).fetchall()]


def render_history_table(runs: list[dict[str, Any]], store: HistoryStore | None = None) -> str:
    """把历史运行记录渲染成终端里能直接看的一段文字表格。

    渠道列只在有值时出现（quick 分渠道测时最需要看哪条渠道缩水了）。
    """
    if not runs:
        return "本地历史库里还没有记录。"
    show_channel = any(str(run.get("channel") or "").strip() for run in runs)
    header = f"{'时间':<20} {'模型':<10} {'档位':<8} " + (f"{'渠道':<14} " if show_channel else "") + f"{'总分':>8} {'耗时(分)':>9}  类目"
    lines = [header, "-" * (92 if show_channel else 78)]
    for run in runs:
        score = run.get("overall_score")
        score_text = f"{score * 100:.1f}%" if score is not None else "-"
        cats: list[str] = []
        if store is not None:
            cats = [c["category"] for c in store.run_categories(int(run["id"]))]
        elapsed_min = float(run.get("total_elapsed_sec") or 0.0) / 60.0
        channel_part = f"{str(run.get('channel') or '-'):<14} " if show_channel else ""
        line = (
            f"{str(run.get('finished_at', ''))[:19]:<20} {run_model_label(run):<10} "
            f"{str(run.get('tier', '')):<8} " + channel_part + f"{score_text:>8} {elapsed_min:>9.1f}  {', '.join(cats)}"
        )
        lines.append(line)
    return "\n".join(lines)


def now_iso() -> str:
    """统一的时间字符串格式（本地历史库所有时间字段都用它）。"""
    return datetime.now().isoformat(timespec="seconds")
