"""测评计划模块：按「用途 + 时间预算」自动挑出要测哪些类目、每类测多少题。

为什么要这个模块（给不懂代码的人看）：
设计稿说 compare 要「按用途自动挑类目和题数」，默认档约 1 小时、`--deep` 3 小时以上。
以前题数写死在 configs/benchmarks.yaml 里，改一次要手改文件。现在：
  1. plan.py 看你的用途（写代码 / 中文写作 / …）决定测哪几类；
  2. 看档位（对比 / 决胜）决定每类多少题、重复几次；
  3. 用「每题大概多少秒」估算总时长，超预算就先砍掉可选类目、再压缩题数；
  4. compare 拿着这份计划去跑各类测评。

数据流向：
  UserProfile + 档位 + configs/benchmarks.yaml -> TestPlan（一串 CategoryPlan）
  -> compare_runner 逐类执行 -> 成绩单

私人改代码题的抽题（select_task_indices）：目录名排序后在首尾之间**等距**取题，
而不是永远取前 N 题。这样新加的题（排在最末）一定会进 quick/default 档，且不用加题数。
规则名写进题库指纹，规则一改旧成绩自动不混比。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from benchmine.config import LIVECODEBENCH_DISABLED_REASON
from benchmine.profile import UserProfile

logger = logging.getLogger(__name__)


# ==============================================================================
# 类目注册表：类目 id -> 属于哪一层、靠哪个用途触发、一道题大概多少秒
# ==============================================================================


@dataclass(frozen=True)
class CategorySpec:
    """一个可测类目的静态描述。

    layer       public / personal
    required    设计稿第 2 节里标「必测」的类目，预算再紧也不砍
    purposes    哪些用途会带上这一类（空表示所有人都测）
    est_sec     一道题大概多少秒，用来估算总时长
    """

    category: str
    display_name: str
    layer: str
    required: bool = False
    purposes: tuple[str, ...] = ()
    est_sec: float = 20.0


# 设计稿第 2 节的类目表，落地成本机能跑的具体类目。
CATEGORY_SPECS: tuple[CategorySpec, ...] = (
    CategorySpec("gpqa_diamond", "GPQA Diamond（知识推理）", "public", required=True, est_sec=25.0),
    CategorySpec("livecodebench", "LiveCodeBench（近 90 天改代码题）", "public", required=True, est_sec=60.0),
    # 新题库方案 v1：IFEval 并入 IFBench（58 种域外约束的升级版），对比档不再单列。
    CategorySpec("ifbench", "IFBench（指令遵循升级版）", "public", required=True, est_sec=15.0),
    # IFEvalCode 的耗时估算包含生成代码和在沙盒里跑单测
    CategorySpec("ifevalcode", "IFEvalCode（写代码+守约束）", "public", required=True, est_sec=45.0),
    # WritingBench 要生成长文再请评委打 5 次分，比一般中文题贵
    CategorySpec(
        "writingbench_zh", "WritingBench（中文写作，评委打分）", "public", purposes=("zh_writing",), est_sec=120.0
    ),
    CategorySpec(
        "ceval_hard", "C-Eval Hard（中文数理化难题）", "public", purposes=("zh_writing", "long_context"), est_sec=12.0
    ),
    CategorySpec("graphwalks", "GraphWalks（长上下文）", "public", purposes=("long_context",), est_sec=90.0),
    CategorySpec("coding", "改代码（私人 PR 题）", "personal", required=True, purposes=("coding",), est_sec=120.0),
    CategorySpec(
        "instruction_following", "指令遵循（私人题）", "personal", required=True, est_sec=15.0
    ),
    CategorySpec("zh_report", "中文汇报与总结（评委打分）", "personal", purposes=("zh_writing",), est_sec=30.0),
    CategorySpec("translation", "中英互译（评委打分）", "personal", purposes=("translation",), est_sec=25.0),
    CategorySpec("music", "作曲编曲（私人曲谱题）", "personal", purposes=("music",), est_sec=90.0),
)

CATEGORY_BY_ID: dict[str, CategorySpec] = {spec.category: spec for spec in CATEGORY_SPECS}


# 改代码题抽题规则的名字：进题库指纹。以后换规则要改这个名字，旧成绩自动不混比。
CODING_SELECTION_RULE = "new_tail_plus_even_v2"

# 最近加入的题（按目录名排在最后）在默认档里全部保留。现在题库里是 PC06–PC09 这 4 道；
# 以后再加新题，默认档也会把最新的 4 道全带上，剩下的名额从老题里等距抽。
CODING_NEW_TAIL = 4


def _even_indices(total: int, limit: int) -> list[int]:
    """在 0..total-1 之间等距取 limit 个点（整数运算，最后一个点正好是 total-1）。"""
    if limit >= total:
        return list(range(total))
    if limit <= 0:
        return []
    if limit == 1:
        return [0]
    step = limit - 1
    return [(i * (total - 1) + step // 2) // step for i in range(limit)]


def select_task_indices(total: int, limit: int | None) -> list[int]:
    """按目录名排序后的题里确定性地抽 limit 道，返回下标（0 基于）。

    为什么要这样（给不懂代码的人看）：
      - 以前取排序后的前 N 题，新加的题（目录名排在最后）在 quick/default 档根本跑不到；
      - 上一版改成等距抽，只保证最新一道题进默认档，PC06–PC08 仍然只在 deep/full 才跑；
      - 现在大巫拍板：默认档**加题不换题**——老题仍按等距抽保留原来的几道，再额外把最新
        4 道题全加进来。题数由 5 改 7，原来抽中的 PC01/PC03/PC05 不变。

    规则（全程整数运算，没有随机数，同一题库同一档位每次抽到的题完全相同）：
      - limit 为空或 >= 题数 -> 全取；
      - limit <= 新题数（比如 quick 的 2 道）-> 保持原来的等距抽题，快筛口径不变；
      - 否则：前 (题数 - 新题数) 道里等距抽 (limit - 新题数) 道，再加上最后「新题数」道。

    例子（9 道题、新题 4 道）：
      default limit=7 -> 前 5 道等距抽 3 道（下标 0/2/4）+ 下标 5/6/7/8
                        = PC01/PC03/PC05/PC06/PC07/PC08/PC09；
      quick   limit=2 -> 下标 0/8 = PC01/PC09（与上一版完全一致）。
    """
    if total <= 0:
        return []
    if limit is None or limit >= total:
        return list(range(total))
    if limit <= 0:
        return []
    limit = int(limit)
    if limit <= CODING_NEW_TAIL or total - CODING_NEW_TAIL <= 0:
        return _even_indices(total, limit)
    head_total = total - CODING_NEW_TAIL
    head_count = limit - CODING_NEW_TAIL
    return _even_indices(head_total, head_count) + list(range(head_total, total))


@dataclass
class CategoryPlan:
    """一个类目的执行计划：测多少题、重复几次、是不是必测。

    suite_overrides 是要盖到题库配置上的题数开关，比如公开层 {"limit": 12}、
    C-Eval 这种「每科目几题」的写成 {"limit_per_subject": 3}。
    """

    category: str
    display_name: str
    layer: str
    limit: int | None
    repeats: int
    required: bool
    est_sec: float
    suite_overrides: dict[str, Any] = field(default_factory=dict)

    @property
    def est_total_sec(self) -> float:
        """这一类预计要跑多少秒（公开层按题数算，个人层按题数 × 重复次数算）。"""
        base = self.limit or 0
        return self.est_sec * base * max(1, self.repeats)


@dataclass
class TestPlan:
    """一次 compare 的完整计划。"""

    tier: str
    tier_label: str = ""
    categories: list[CategoryPlan] = field(default_factory=list)
    estimated_min: float = 0.0
    notes: list[str] = field(default_factory=list)

    def category_ids(self) -> list[str]:
        return [c.category for c in self.categories]

    def get(self, category: str) -> CategoryPlan | None:
        for item in self.categories:
            if item.category == category:
                return item
        return None


# 档位默认值：default 是「对比」档，deep 是「决胜」档（--deep）
DEFAULT_TIERS: dict[str, dict[str, Any]] = {
    "quick": {
        "label": "快筛（约 20 分钟，只淘汰掉队的）",
        "purpose": "只剩淘汰判定，不做最终排名",
        "limits": {
            "gpqa_diamond": 6,
            "ifbench": 6,
            "writingbench_zh": 3,
            "ceval_hard_limit_per_subject": 1,
            "graphwalks": 2,
            "coding": 2,
            "instruction_following": 3,
            "zh_report": 1,
            "translation": 1,
            "music": 1,
        },
        "public_repeats": 1,
        "objective_repeats": 1,
        "subjective_repeats": 1,
    },
    "default": {
        "label": "对比（约 1 小时以上）",
        "limits": {
            "gpqa_diamond": 80,
            "ifbench": 80,
            "writingbench_zh": 30,
            "ceval_hard_limit_per_subject": 4,
            "graphwalks": 8,
            "coding": 7,
            "instruction_following": 8,
            "zh_report": 5,
            "translation": 5,
            "music": 3,
        },
        "public_repeats": 1,
        "objective_repeats": 2,
        "subjective_repeats": 1,
    },
    "deep": {
        "label": "决胜（只跑对比前三，题量翻倍、重复 3 次）",
        "limits": {
            "gpqa_diamond": 160,
            "ifbench": 160,
            "writingbench_zh": 60,
            "ceval_hard_limit_per_subject": 8,
            "graphwalks": 16,
            "coding": 10,
            "instruction_following": 16,
            "zh_report": 10,
            "translation": 10,
            "music": 6,
        },
        "public_repeats": 3,
        "objective_repeats": 3,
        "subjective_repeats": 3,
    },
    # full 档：老 benchmine run 的行为——全部题目、不限题数，给维护用。
    "full": {
        "label": "全量档（所有题）",
        "limits": {},
        "objective_repeats": 2,
        "subjective_repeats": 2,
    },
}


def resolve_tier(tier: str | None, profile: UserProfile | None = None) -> str:
    """决定用哪个档位：显式指定就用指定的；否则按时间预算判断（>=180 分钟走深度档）。"""
    if tier in DEFAULT_TIERS:
        return tier
    if tier:
        logger.warning("不认识的档位 %r，按默认档处理", tier)
        return "default"
    if profile is not None:
        # 只给 20 分钟左右就走快筛（淘汰掉队者，不做排名）；给足时间才上决胜档
        if profile.time_budget_min <= 25:
            return "quick"
        if profile.time_budget_min >= 180:
            return "deep"
    return "default"


def load_tiers(bench_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """读取档位配置：configs/benchmarks.yaml 的 tiers 段覆盖内置默认值。"""
    configured = bench_cfg.get("tiers") or {}
    tiers: dict[str, dict[str, Any]] = {name: dict(cfg) for name, cfg in DEFAULT_TIERS.items()}
    for name, cfg in configured.items():
        if not isinstance(cfg, dict):
            continue
        base = tiers.get(str(name), {})
        merged = dict(base)
        for key, value in cfg.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                merged[key] = {**base[key], **value}
            else:
                merged[key] = value
        tiers[str(name)] = merged
    return tiers


def _select_categories(
    profile: UserProfile,
    only: list[str] | None,
    *,
    all_categories: bool = False,
) -> list[CategorySpec]:
    """按用途挑类目：必测类目一律带上，其余看用途是否命中；only 参数可再手动收窄。

    all_categories=True 时不看用途，所有类目都测（老 benchmine run 的行为）。
    """
    selected: list[CategorySpec] = []
    for spec in CATEGORY_SPECS:
        if only and spec.category not in only:
            continue
        if all_categories:
            selected.append(spec)
            continue
        if spec.required or not spec.purposes or any(p in spec.purposes for p in profile.purposes):
            selected.append(spec)
    return selected


def build_plan(
    profile: UserProfile,
    *,
    tier: str = "default",
    bench_cfg: dict[str, Any] | None = None,
    only: list[str] | None = None,
    fit_budget: bool = True,
) -> TestPlan:
    """生成一次测评的完整计划：挑类目 -> 定题数和重复次数 -> 按时预算裁剪。

    裁剪顺序（先砍影响小的）：可选类目整类去掉 -> 可选类目题数对折 -> 必测类目题数对折。
    必测类目再紧也保留，这样「知识推理 / 改代码 / 指令遵循」永远有分。
    """
    bench_cfg = bench_cfg or {}
    tiers = load_tiers(bench_cfg)
    tier_name = tier if tier in tiers else resolve_tier(tier, profile)
    tier_cfg = tiers[tier_name]
    limits: dict[str, Any] = dict(tier_cfg.get("limits") or {})
    objective_repeats = int(tier_cfg.get("objective_repeats", 2))
    subjective_repeats = int(tier_cfg.get("subjective_repeats", 1))
    # 公开层重复几次只看 configs/benchmarks.yaml 的 public.repeats（默认 1），不看档位的 objective_repeats。
    # 为什么要分开：以前这里给公开层也乘上 objective_repeats=2，计划表上写「×2 次」，
    # 但 run_public_suite 写死 epochs=1 只跑一次，两边对不上。现在同一个配置时两边都读它，
    # 再也不可能不一致；想真重复就在配置里把 public.repeats 调大，runner 会乘到 epochs 上。
    configured = (bench_cfg.get("tiers") or {}).get(tier_name) or {}
    explicit_repeats = configured.get("public_repeats")
    if explicit_repeats is None and tier_name == "deep":
        # 没写 tiers 的调用方也按方案给决胜档跑 3 次
        explicit_repeats = tier_cfg.get("public_repeats")
    public_repeats = max(
        1,
        int(explicit_repeats if explicit_repeats is not None else ((bench_cfg.get("public") or {}).get("repeats") or 1)),
    )

    plan = TestPlan(tier=tier_name, tier_label=str(tier_cfg.get("label") or tier_name))
    if tier_cfg.get("purpose"):
        plan.notes.append(str(tier_cfg["purpose"]))
    for spec in _select_categories(profile, only, all_categories=(tier_name == "full")):
        if spec.category == "livecodebench":
            if only and spec.category in only:
                plan.notes.append(LIVECODEBENCH_DISABLED_REASON)
            continue
        # 配置里 enabled: false 的公开题库任何档位都不跑，手动点名也只给一句说明
        suite_cfg = (bench_cfg.get("public") or {}).get(spec.category) or {}
        if spec.layer == "public" and suite_cfg.get("enabled") is False:
            reason = suite_cfg.get("disabled_reason") or "配置里已停用"
            plan.notes.append(f"跳过「{spec.display_name}」：{reason}")
            continue
        limit = limits.get(spec.category)
        overrides: dict[str, Any] = {}
        if limit is None and spec.category == "ceval_hard":
            # C-Eval Hard 的题数是「科目数 × 每科几题」，档位里的键叫 ceval_hard_limit_per_subject
            per_subject = int(limits.get("ceval_hard_limit_per_subject") or suite_cfg.get("limit_per_subject") or 2)
            subjects = suite_cfg.get("subjects") or []
            limit = per_subject * max(len(subjects), 1)
            overrides["limit_per_subject"] = per_subject
        elif limit is not None and spec.layer == "public":
            overrides["limit"] = int(limit)
        if spec.layer == "public":
            repeats = public_repeats
        else:
            repeats = subjective_repeats if spec.category in ("zh_report", "translation") else objective_repeats
        plan.categories.append(
            CategoryPlan(
                category=spec.category,
                display_name=spec.display_name,
                layer=spec.layer,
                limit=int(limit) if limit is not None else None,
                repeats=max(1, repeats),
                required=spec.required,
                est_sec=spec.est_sec,
                suite_overrides=overrides,
            )
        )

    if fit_budget:
        _fit_budget(plan, profile.time_budget_min)
    plan.estimated_min = round(sum(c.est_total_sec for c in plan.categories) / 60.0, 1)
    return plan


def _fit_budget(plan: TestPlan, time_budget_min: int) -> None:
    """按时预算裁剪计划，必要时往 plan.notes 里写清楚砍了什么。"""
    budget_sec = max(60, time_budget_min) * 60
    if sum(c.est_total_sec for c in plan.categories) <= budget_sec:
        return

    # 第一步：整类砍掉非必测类目（从最不重要的开始）
    optional = [c for c in plan.categories if not c.required]
    for cat in sorted(optional, key=lambda c: -c.est_total_sec):
        if sum(c.est_total_sec for c in plan.categories) <= budget_sec:
            break
        plan.categories.remove(cat)
        plan.notes.append(f"时间预算 {time_budget_min} 分钟不够，本次跳过「{cat.display_name}」")

    # 第二步：还超预算就把各类题数减半（必测的留一半，保证还有分）
    def _shrink(cat: CategoryPlan, factor: float) -> None:
        if cat.limit:
            cat.limit = max(2, int(round(cat.limit * factor)))

    if sum(c.est_total_sec for c in plan.categories) > budget_sec:
        for cat in plan.categories:
            _shrink(cat, 0.5)
        plan.notes.append(f"时间预算 {time_budget_min} 分钟偏紧，本次题数已压缩")


def pick_deep_models(
    aliases: list[str],
    runs_dir: Path,
    bench_cfg: dict[str, Any] | None = None,
    *,
    limit: int = 3,
) -> tuple[list[str], str]:
    """决胜档只跑对比档前三；只用当前版本（含指纹）的成绩，没有就返回空。

    旧版本成绩绝不参与这里的排名，也不回退替本轮挑模型。
    """
    from pathlib import Path as _Path

    from benchmine.bench_version import load_version
    from benchmine.report import collect_latest_runs

    path = _Path(runs_dir)
    raw = str(((bench_cfg or {}).get("runs_dir") or "runs"))
    if not any(path.glob("*.json")) and (path / raw).is_dir():
        # 调用方给的可能是项目根目录，而不是 runs 目录本身
        path = path / raw
    # 版本号写在项目根目录的 configs/bench_version.yaml；传入 runs 目录时向上找一层
    root = path if (path / "configs" / "bench_version.yaml").is_file() else path.parent
    current = load_version(root)
    version = str(current.get("version") or "")
    fingerprint = str(current.get("fingerprint") or "")
    empty_note = "没有当前版本的对比档成绩，决胜档不按旧版本挑前三"
    if not (version and fingerprint):
        return [], empty_note

    latest = collect_latest_runs(path)
    comparable = [
        data
        for alias, data in latest.items()
        if alias in aliases
        and str(data.get("tier") or "") == "default"
        and data.get("overall_score") is not None
        and str(data.get("bench_version") or "") == version
        and str(data.get("bench_fingerprint") or "") == fingerprint
    ]
    if not comparable:
        return [], empty_note

    comparable.sort(key=lambda d: (-float(d["overall_score"]), str(d.get("model_alias") or "")))
    kept = [str(d.get("model_alias")) for d in comparable[: max(1, limit)] if d.get("model_alias") in aliases]
    if not kept:
        return [], empty_note
    note = f"决胜档只跑对比档前三（当前题库版本 {version}）：{'、'.join(kept)}"
    # 没跑过当前版本对比档的模型也不靠旧成绩补位——决胜只在前三里面决胜负。
    return kept, note


def describe_plan(plan: TestPlan) -> str:
    """把计划渲染成给大巫看的一段话（终端输出用）。"""
    tier_label = plan.tier_label or DEFAULT_TIERS.get(plan.tier, {}).get("label", plan.tier)
    lines = [f"档位：{tier_label}    预计耗时：约 {plan.estimated_min} 分钟"]
    for cat in plan.categories:
        count = f"{cat.limit} 题" if cat.limit else "全部题"
        lines.append(f"  - {cat.display_name}：{count} × {cat.repeats} 次（约 {cat.est_total_sec / 60:.1f} 分钟）")
    for note in plan.notes:
        lines.append(f"  ! {note}")
    return "\n".join(lines)
