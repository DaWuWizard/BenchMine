"""按历史区分度筛题：复用 refresh 的筛法，但只读本地 runs/*.json，不花模型额度。

refresh 的规矩是「全对、全错的题都扔掉，只留有人对有人错的题」。这里把同一个规矩
用到已有的六个模型逐题成绩（question_scores）上：同一道题若所有模型都拿满分/都拿 0 分，
它对模型排名没有信息量；有人对有人错的题优先抽进对比档。

和 adaptive.py 的区别：
  adaptive 从 SQLite 历史库按通过率给题排序，用于个人层的 --adaptive；
  discrimination 直接从成绩单 JSON 的 question_scores 读公开层逐题结果，
  用来在出计划时给公开题库排一个 preferred_question_ids，所有模型仍考同一批题。

新旧题库不混比：优先只统计当前 bench_version + bench_fingerprint 的成绩单。
首轮题库还没有本轮成绩时，允许回退到最近一个旧版本，但只用它做「抽题顺序」的参考：
题号 + 题库指纹都一致的题才算同一道，旧成绩绝不进分数、排名或「每类用谁」。
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmine.bench_version import load_version
from benchmine.report import collect_latest_runs

logger = logging.getLogger(__name__)

RIGHT_THRESHOLD = 0.5  # 跟 refresh / adaptive 一致：半分以上算「做对」


@dataclass
class QuestionStats:
    """一道历史题在若干个模型上的表现。"""

    category: str
    task_id: str
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def model_count(self) -> int:
        return len(self.scores)

    @property
    def right_count(self) -> int:
        return sum(1 for score in self.scores.values() if score >= RIGHT_THRESHOLD)

    @property
    def pass_rate(self) -> float:
        return self.right_count / max(self.model_count, 1)

    @property
    def discriminates(self) -> bool:
        """跟 refresh.trial_screen 同一个判定：有人对、有人错才留。"""
        return self.model_count > 1 and 0 < self.right_count < self.model_count

    @property
    def priority(self) -> float:
        """越接近 50% 通过率越能拉开差距（同分再按题号稳定排序）。"""
        return 1.0 - abs(self.pass_rate - 0.5)


@dataclass
class DiscriminationResult:
    """某一类目的筛选结果。"""

    category: str
    stats: dict[str, QuestionStats] = field(default_factory=dict)
    version: str = ""
    fingerprint: str = ""
    model_count: int = 0
    fallback_note: str = ""

    @property
    def mixed_ids(self) -> list[str]:
        """有人对有人错的题（优先抽这些）。"""
        return sorted(
            (q.task_id for q in self.stats.values() if q.discriminates),
            key=lambda tid: (-self.stats[tid].priority, tid),
        )

    @property
    def all_right_ids(self) -> list[str]:
        return sorted(q.task_id for q in self.stats.values() if q.model_count > 1 and q.right_count == q.model_count)

    @property
    def all_wrong_ids(self) -> list[str]:
        return sorted(q.task_id for q in self.stats.values() if q.model_count > 1 and q.right_count == 0)

    def summary(self) -> str:
        return (
            f"历史 {len(self.stats)} 题 / {self.model_count} 个模型："
            f"有区分度 {len(self.mixed_ids)}、全对 {len(self.all_right_ids)}、全错 {len(self.all_wrong_ids)}"
        )


def _runs_dir(root: Path, bench_cfg: dict[str, Any]) -> Path:
    raw = str((bench_cfg or {}).get("runs_dir") or "runs")
    path = Path(raw)
    return path if path.is_absolute() else root / path


def _run_key(data: dict[str, Any]) -> tuple[str, str]:
    """一道题属于哪一版题库：版本号 + 题目指纹，两个都得对上才算同一道。"""
    return (str(data.get("bench_version") or ""), str(data.get("bench_fingerprint") or ""))


def _history_fingerprints(current: dict[str, Any]) -> dict[str, str]:
    """版本记录里「版本号 -> 当时的指纹」，用来剔除版本标签和指纹对不上的成绩单。"""
    out: dict[str, str] = {}
    for item in current.get("history") or []:
        if not isinstance(item, dict):
            continue
        version = str(item.get("version") or "")
        if version:
            out[version] = str(item.get("fingerprint") or "")
    return out


def _fallback_key(candidates: list[dict[str, Any]], current: dict[str, Any]) -> tuple[str, str]:
    """没有本轮成绩时选最近的旧版本（版本记录优先，其次版本号倒序）。"""
    history_fp = _history_fingerprints(current)
    order = {version: idx for idx, version in enumerate(history_fp)}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for data in candidates:
        version, fingerprint = _run_key(data)
        if not version:
            continue
        # 版本记录明说了当时用的是哪套题，指纹对不上的题不用
        if version in history_fp and history_fp[version] and fingerprint != history_fp[version]:
            continue
        groups[(version, fingerprint)].append(data)
    if not groups:
        return ("", "")

    def rank(key: tuple[str, str]) -> tuple[int, str, int, str]:
        version, fingerprint = key
        if version in order:
            return (1, f"{order[version]:012d}", len(groups[key]), fingerprint)
        return (0, version, len(groups[key]), fingerprint)

    return max(groups, key=rank)


def _same_version_runs(
    root: Path,
    bench_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], str, str]:
    """优先取当前题库版本的成绩单；本轮还没有成绩时，才回退到最近的旧版本。

    回退只为了给首轮抽题排个优先级，返回的成绩单不会参与任何分数或排名。
    """
    runs = collect_latest_runs(_runs_dir(root, bench_cfg))
    models = [str(x) for x in (cfg.get("models") or ())]
    tier = str(cfg.get("tier") or "")
    candidates: list[dict[str, Any]] = []
    for alias, data in runs.items():
        if models and alias not in models:
            continue
        if tier and str(data.get("tier") or "") != tier:
            continue
        candidates.append(data)
    if not candidates:
        return [], "", ""

    current = load_version(root)
    current_key = (str(current.get("version") or ""), str(current.get("fingerprint") or ""))
    if current_key[0] and current_key[1] and any(_run_key(d) == current_key for d in candidates):
        key = current_key  # 有本轮成绩就只用本轮，不按模型数多少投票
    else:
        key = _fallback_key(candidates, current)
        if key[0]:
            logger.warning(
                "筛题参考了旧版本 %s（指纹 %s）；本轮题库还没有成绩，旧成绩只用于抽题顺序，不进分数/排名",
                key[0], key[1],
            )
    if not key[0]:
        return [], "", ""
    kept = [d for d in candidates if _run_key(d) == key]
    return kept, key[0], key[1]


def screen_questions(
    root: Path,
    bench_cfg: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, DiscriminationResult]:
    """从本地成绩单按区分度筛题；不调用任何模型、不产生任何额度消耗。"""
    cfg = cfg if cfg is not None else dict((bench_cfg or {}).get("discrimination") or {})
    runs, version, fingerprint = _same_version_runs(root, bench_cfg, cfg)
    current = load_version(root)
    current_key = (str(current.get("version") or ""), str(current.get("fingerprint") or ""))
    fallback_note = ""
    if version and current_key != (version, fingerprint):
        fallback_note = (
            f"筛题参考了旧版本 {version}（指纹 {fingerprint}）："
            "本轮题库还没有成绩；旧成绩只用于抽题顺序，不进分数/排名"
        )
    per_category: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for data in runs:
        alias = str(data.get("model_alias") or "")
        for cat in data.get("categories") or []:
            category = str(cat.get("category") or "")
            for task_id, score in (cat.get("question_scores") or {}).items():
                try:
                    value = float(score)
                except (TypeError, ValueError):
                    continue
                # 同一个模型重复跑同一题时先取平均，一模型一票
                old = per_category[category][str(task_id)].get(alias)
                per_category[category][str(task_id)][alias] = (
                    (old + value) / 2 if old is not None else value
                )

    results: dict[str, DiscriminationResult] = {}
    for category, questions in per_category.items():
        result = DiscriminationResult(
            category=category,
            stats={
                tid: QuestionStats(category=category, task_id=tid, scores=dict(scores))
                for tid, scores in questions.items()
            },
            version=version,
            fingerprint=fingerprint,
            model_count=len(runs),
            fallback_note=fallback_note,
        )
        results[category] = result
    return results


def discriminative_ids(
    root: Path,
    bench_cfg: dict[str, Any],
    category: str,
    *,
    cfg: dict[str, Any] | None = None,
) -> list[str]:
    """按 refresh 的筛法返回「有人对有人错」的题号（最能区分的排前面）。"""
    return screen_questions(root, bench_cfg, cfg=cfg).get(category, DiscriminationResult(category)).mixed_ids


def apply_to_plan(plan: Any, root: Path, bench_cfg: dict[str, Any]) -> Any:
    """把筛出来的题号写进对比/快筛计划的 suite_overrides；决胜档不筛（题量翻倍全跑）。

    只影响抽题顺序，所有模型仍拿到同一批题；不会调用模型，也不会改题目本身。
    """
    if getattr(plan, "tier", "") not in ("default", "quick"):
        return plan
    cfg = dict((bench_cfg or {}).get("discrimination") or {})
    if cfg.get("enabled") is False:
        return plan
    results = screen_questions(root, bench_cfg, cfg=cfg)
    for cat in getattr(plan, "categories", []):
        result = results.get(str(cat.category))
        if result is None or not result.mixed_ids:
            continue
        cat.suite_overrides = dict(cat.suite_overrides)
        cat.suite_overrides["preferred_question_ids"] = result.mixed_ids
        plan.notes.append(f"{cat.display_name}：{result.summary()}；优先抽有区分度的题")
    if results:
        sample = next(iter(results.values()))
        note = f"区分度筛题只读本地成绩单（题库版本 {sample.version or '未打版本'}），不调用任何模型"
        if sample.fallback_note:
            note += f"；{sample.fallback_note}"
        plan.notes.append(note)
    return plan
