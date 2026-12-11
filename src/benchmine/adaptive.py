"""自适应选题、提前停、预算模式（设计稿第 5 节「省额度」）。

为什么要这个模块（给不懂代码的人看）：
同样的额度，花在「能分出模型高低的题」上才值。本模块干三件事：

  1. **自适应选题**：翻本地历史库，看每道题以前有没有把人拉开差距——
     有的题所有模型都对（太简单）、有的题所有模型都错（太难或题面有问题），
     这两种题花了额度也换不来信息，优先级调低；曾经「有对有错」的题优先保留。
     个人层题目我们能精确挑，所以会真的按这个优先级挑题号；
     公开层题由题库自己抽样，这里只决定「这一类测几道题」。

  2. **提前停**：两个模型的分数区间（分数 ± 波动）已经明显分开时，
     后面的模型不必再测同样多的题——继续加题只是烧额度，不会改变结论。

  3. **预算模式**：给一个时间或花费上限，在这个上限内挑最有用的类目和题量，
     挑不动的部分明确写出来砍了什么，而不是悄悄跑超。

数据流向：
  本地 SQLite 历史库（runs / categories / items）
  -> 统计每道题、每个类目的区分度
  -> 结合档位计划算出「这次每类测几道、要不要提前停」
  -> compare_runner 按结果执行，成绩单里记下省了多少
"""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from benchmine.history import HistoryStore
from benchmine.plan import CATEGORY_BY_ID, CategoryPlan, TestPlan

logger = logging.getLogger(__name__)


# ==============================================================================
# 区分度：这道题以前有没有把人拉开差距
# ==============================================================================


@dataclass
class TaskStats:
    """一道历史题目在各模型身上的表现。"""

    category: str
    task_id: str
    title: str = ""
    # 出现过这道题的运行次数（按模型算）
    model_count: int = 0
    # 这些运行里做对的次数
    right_count: int = 0
    avg_elapsed_sec: float = 0.0

    @property
    def pass_rate(self) -> float:
        """这道题的历史通过率（0~1）。没数据时返回 0.5，表示「先按中等对待」。"""
        if self.model_count <= 0:
            return 0.5
        return self.right_count / self.model_count

    @property
    def discriminates(self) -> bool:
        """有没有区分度：既有人对过、也有人错过，说明这道题能分出高下。"""
        return 0 < self.pass_rate < 1

    @property
    def priority(self) -> float:
        """优先级分数（越大越该先测）。

        有区分度的题最高（1.0）；全对的题降权（0.35）——再测也只是确认大家都对；
        全错的题最低（0.2）——多半是题面坏了或者太难，花额度不划算。
        """
        if self.model_count <= 0:
            return 0.8  # 没测过的题给个偏高的初始值，不然新题永远轮不上
        if self.discriminates:
            # 越接近 50% 通过率越能区分人
            return 1.0 - abs(self.pass_rate - 0.5)
        if self.pass_rate >= 1.0:
            return 0.35
        return 0.2


def task_stats(store: HistoryStore, *, category: str | None = None) -> dict[str, TaskStats]:
    """从历史库里统计每道题的表现，返回 {题号: TaskStats}。

    同一道题在多个模型上出现过就分别记，这样「A 对 B 错」和「A 错 B 对」都能算出区分度。
    """
    stats: dict[str, TaskStats] = {}
    for run in store.query_runs(limit=50):
        run_id = int(run["id"])
        rows = store.item_results(run_id, category=category)
        for row in rows:
            if not int(row.get("graded") or 0):
                continue  # 环境错误的运行不算模型的错，也不参与区分度
            key = f"{row.get('category')}::{row.get('task_id')}"
            item = stats.get(key)
            if item is None:
                item = TaskStats(
                    category=str(row.get("category") or ""),
                    task_id=str(row.get("task_id") or ""),
                    title=str(row.get("title") or ""),
                )
                stats[key] = item
            item.model_count += 1
            if float(row.get("score") or 0.0) >= 0.5:
                item.right_count += 1
            item.avg_elapsed_sec = float(row.get("avg_elapsed_sec") or 0.0) or item.avg_elapsed_sec
    return stats


def category_priority(stats: dict[str, TaskStats], category: str) -> float:
    """一个类目的整体优先级（取该类题目优先级的平均值）。

    没历史数据的类目返回 0.6（中等），避免「没测过的类永远排不上」。
    """
    values = [item.priority for key, item in stats.items() if key.split("::")[0] == category]
    if not values:
        return 0.6
    return sum(values) / len(values)


def select_tasks(
    task_ids: list[str],
    stats: dict[str, TaskStats],
    *,
    category: str,
    keep: int,
) -> list[str]:
    """在一道类的题目里挑「最值得测的几道」：先按区分度排序，取前 keep 道。

    keep >= 题目总数时原样返回（不做无谓的挑选）。
    """
    if keep is None or keep >= len(task_ids):
        return list(task_ids)

    def _score(task_id: str) -> tuple[float, str]:
        item = stats.get(f"{category}::{task_id}")
        if item is None:
            return (0.8, task_id)  # 没历史数据：给中等优先级，按题号稳定排序
        return (item.priority, task_id)

    # 优先级高的排前面；同分时按题号排，保证每次挑到的题一样
    ordered = sorted(task_ids, key=lambda t: (-_score(t)[0], t))
    chosen = ordered[: max(1, keep)]
    # 恢复原来的顺序，保证成绩单读起来跟题库一致
    id_set = set(chosen)
    return [t for t in task_ids if t in id_set]


# ==============================================================================
# 提前停：分数区间分开了就别再加题
# ==============================================================================


@dataclass
class ModelScore:
    """一个模型在这次对比里的分数与波动范围。"""

    alias: str
    mean: float  # 0~1
    spread: float = 0.0  # 各类目分数的标准差（样本不足时为 0）
    categories: int = 0


def collect_scores(run_datas: list[dict[str, Any]]) -> list[ModelScore]:
    """从多份成绩单里算出每个模型的分数均值和波动（只算真正测到的类目）。"""
    scores: list[ModelScore] = []
    for run_data in run_datas:
        values = [
            float(cat["score"])
            for cat in (run_data.get("categories") or [])
            if cat.get("score_measured", True) and cat.get("score") is not None
        ]
        if not values:
            continue
        spread = statistics.pstdev(values) if len(values) > 1 else 0.0
        scores.append(
            ModelScore(
                alias=str(run_data.get("model_alias") or "?"),
                mean=sum(values) / len(values),
                spread=spread,
                categories=len(values),
            )
        )
    return scores


def intervals_separated(scores: list[ModelScore], *, margin: float = 0.05) -> tuple[bool, str]:
    """判断前两名的分数区间是否已经分开（分开就可以少测后面的模型）。

    区间 = 分数 ± 波动。两个区间不重叠、且中间还差着 margin 才算真的分开；
    类目太少（<2）时波动算不出来，一律返回没分开，避免过早停。
    """
    if len(scores) < 2:
        return False, "只有一个模型，谈不上分开"
    ranked = sorted(scores, key=lambda s: -s.mean)
    top, second = ranked[0], ranked[1]
    if top.categories < 2 or second.categories < 2:
        return False, "类目太少，波动算不准，不早停"

    top_low = top.mean - top.spread
    second_high = second.mean + second.spread
    gap = top_low - second_high
    if gap >= margin:
        return True, f"{top.alias} 的分数区间下沿 {top_low:.1%} 已经高于 {second.alias} 的上沿 {second_high:.1%}"
    return False, f"前两名区间还重叠（差 {gap:+.1%}，需要 ≥ {margin:.0%}）"


def reduced_plan(plan: TestPlan, *, cut: float = 0.5, drop_optional: bool = True) -> TestPlan:
    """做一份「缩水版」计划：题数减半、可选类目去掉，用在已经分出高下之后。"""
    smaller = TestPlan(tier=plan.tier, tier_label=plan.tier_label + "（提前停后缩水）")
    for cat in plan.categories:
        if drop_optional and not cat.required:
            smaller.notes.append(f"分数区间已分开，本次少测「{cat.display_name}」")
            continue
        new_cat = CategoryPlan(
            category=cat.category,
            display_name=cat.display_name,
            layer=cat.layer,
            limit=(max(2, int(round(cat.limit * cut))) if cat.limit else None),
            repeats=max(1, cat.repeats // 2 if cat.repeats > 1 else 1),
            required=cat.required,
            est_sec=cat.est_sec,
            suite_overrides=dict(cat.suite_overrides),
        )
        if new_cat.limit != cat.limit:
            smaller.notes.append(f"「{cat.display_name}」题数从 {cat.limit} 降到 {new_cat.limit}")
        # 题库的题数开关也要跟着减，不然真正跑的时候会被旧数字覆盖回去
        for key in ("limit", "limit_per_subject"):
            if key in new_cat.suite_overrides:
                new_cat.suite_overrides[key] = max(1, int(new_cat.suite_overrides[key] * cut))
        smaller.categories.append(new_cat)
    smaller.estimated_min = round(sum(c.est_total_sec for c in smaller.categories) / 60.0, 1)
    return smaller


# ==============================================================================
# 预算模式：在上限内挑最有用的题
# ==============================================================================


@dataclass
class BudgetResult:
    """预算模式的结果：挑了哪些类目、各测几道、砍了什么、预计花多少。"""

    plan: TestPlan
    estimated_min: float = 0.0
    estimated_cost_usd: float = 0.0
    dropped: list[str] = field(default_factory=list)
    trimmed: list[str] = field(default_factory=list)


# 各类目一道题大概多少美元（云端模型按网关标价估；本地模型算 0）。
# 只做预算参考，真正花费以网关账单为准。
DEFAULT_COST_PER_TASK_USD: dict[str, float] = {
    "gpqa_diamond": 0.004,
    "livecodebench": 0.006,
    "ifeval": 0.002,
    "ifbench": 0.004,
    "ifevalcode": 0.008,
    "writingbench_zh": 0.02,
    "ceval": 0.002,
    "graphwalks": 0.01,
    "coding": 0.02,
    "instruction_following": 0.002,
    "zh_report": 0.01,
    "translation": 0.008,
    "music": 0.01,
}


def estimate_cost(plan: TestPlan, cost_table: dict[str, float] | None = None) -> float:
    """按类目单价估这次要花多少钱（美元）。"""
    table = dict(DEFAULT_COST_PER_TASK_USD)
    table.update(cost_table or {})
    total = 0.0
    for cat in plan.categories:
        count = cat.limit or 0
        total += table.get(cat.category, 0.005) * count * max(1, cat.repeats)
    return round(total, 4)


def fit_to_budget(
    plan: TestPlan,
    *,
    time_budget_min: float | None = None,
    cost_budget_usd: float | None = None,
    cost_table: dict[str, float] | None = None,
    stats: dict[str, TaskStats] | None = None,
) -> BudgetResult:
    """在时间/花费上限内挑类目和题量：先砍区分度低、单价高的，砍到装得下为止。

    砍的顺序（从最不划算的开始）：
      1. 可选类目整类去掉（从最贵、区分度最低的开始）；
      2. 各类目题数按区分度降序削减（区分度低的先减）；
      3. 还不够就停手并如实报告超了多少——必测类目不再砍，否则等于没测。
    """
    result = BudgetResult(plan=plan)
    stats = stats or {}

    def _fits() -> bool:
        ok_time = time_budget_min is None or sum(c.est_total_sec for c in plan.categories) / 60.0 <= time_budget_min
        ok_cost = cost_budget_usd is None or estimate_cost(plan, cost_table) <= cost_budget_usd
        return ok_time and ok_cost

    if _fits():
        result.estimated_min = round(sum(c.est_total_sec for c in plan.categories) / 60.0, 1)
        result.estimated_cost_usd = estimate_cost(plan, cost_table)
        return result

    table = dict(DEFAULT_COST_PER_TASK_USD)
    table.update(cost_table or {})

    # 第一步：整类砍掉非必测类目（先砍「贵且没区分度」的）
    optional = [c for c in plan.categories if not c.required]

    def _worth_dropping(cat: CategoryPlan) -> tuple[float, float]:
        cost = table.get(cat.category, 0.005) * (cat.limit or 0) * max(1, cat.repeats)
        return (cost, -category_priority(stats, cat.category))

    for cat in sorted(optional, key=_worth_dropping, reverse=True):
        if _fits():
            break
        plan.categories.remove(cat)
        result.dropped.append(f"{cat.display_name}（约 {cat.est_total_sec / 60:.1f} 分钟）")

    # 第二步：题数按区分度从低到高反复削减，直到装进预算或砍到每类只剩 2 题
    if not _fits():
        order = sorted(plan.categories, key=lambda c: category_priority(stats, c.category))
        while not _fits():
            moved = False
            for cat in order:
                if _fits():
                    break
                if not cat.limit or cat.limit <= 2:
                    continue
                before = cat.limit
                cat.limit = max(2, int(cat.limit * 0.6))
                if cat.limit != before:
                    moved = True
                    result.trimmed.append(f"{cat.display_name} {before} 题 -> {cat.limit} 题")
            if not moved:
                break  # 每类都只剩 2 题了还装不下，别再砍，如实报告超预算

    result.estimated_min = round(sum(c.est_total_sec for c in plan.categories) / 60.0, 1)
    result.estimated_cost_usd = estimate_cost(plan, cost_table)
    if not _fits():
        result.dropped.append("预算还是不够，必测类目保持不动（再砍就等于没测），本次会超出预算")
    return result


# ==============================================================================
# 给大巫看的一段话
# ==============================================================================


def describe_adaptive(plan: TestPlan, result: BudgetResult | None, separated: str = "") -> str:
    """把「这次省了什么」写清楚：砍了哪些类、减了哪些题、为什么提前停。"""
    lines: list[str] = []
    if result is not None:
        for note in result.dropped:
            lines.append(f"  ! 预算内砍掉：{note}")
        for note in result.trimmed:
            lines.append(f"  ! 预算内减题：{note}")
        lines.append(f"  预算内预计 {result.estimated_min} 分钟、约 ${result.estimated_cost_usd:.2f}")
    if separated:
        lines.append(f"  ! 提前停：{separated}")
    return "\n".join(lines)