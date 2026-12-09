"""用途与预算设置：第一次跑测评时问一次「你主要拿模型干什么、能花多少时间和额度」，存进配置文件。

为什么要这个模块（给不懂代码的人看）：
设计稿说「选项尽量藏起来」——第一次跑时问一次用途和预算，之后每次 compare 自动按这个
挑类目和题数，不用每次手敲一堆参数。答案存在 configs/profile.yaml（私人调整可写在
private/profile.yaml 覆盖），改主意了随时跑 `benchmine setup` 重新回答。

数据流向：
  交互式提问（或命令行参数）-> UserProfile -> 写 configs/profile.yaml
  -> compare / run 读出来 -> plan.py 按用途和预算挑类目、定题数
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


from benchmine.config import _read_yaml  # 复用同一套 YAML 读取与报错逻辑

logger = logging.getLogger(__name__)


# ==============================================================================
# 用途清单：每个用途对应设计稿第 2 节表里的「最常用的那类」
# ==============================================================================

# 用途 -> 中文说明。只列本机题库/加载器真能跑的用途；
# 设计稿里的「数学/理科(AIME)」「工具 agent(τ-bench)」还需要新写题库加载器，暂未纳入。
PURPOSE_CHOICES: dict[str, str] = {
    "coding": "写代码 / 改代码（私人改代码题 + LiveCodeBench）",
    "zh_writing": "中文写作与汇报（私人写作题 + C-Eval 中文）",
    "translation": "中英互译（私人翻译题）",
    "music": "作曲编曲（私人曲谱题）",
    "long_context": "长文档 / 长上下文（GraphWalks）",
}

DEFAULT_PURPOSES = ["coding", "zh_writing"]
DEFAULT_TIME_BUDGET_MIN = 60
DEFAULT_QUOTA_BUDGET_USD = 2.0


@dataclass
class UserProfile:
    """大巫的使用偏好：主要用途、一次测评能花的时间（分钟）和额度（美元）。"""

    purposes: list[str] = field(default_factory=lambda: list(DEFAULT_PURPOSES))
    time_budget_min: int = DEFAULT_TIME_BUDGET_MIN
    quota_budget_usd: float = DEFAULT_QUOTA_BUDGET_USD

    def to_dict(self) -> dict[str, Any]:
        return {
            "purpose": list(self.purposes),
            "time_budget_min": int(self.time_budget_min),
            "quota_budget_usd": round(float(self.quota_budget_usd), 2),
        }


def _normalize_purposes(raw: Any) -> list[str]:
    """把配置里的用途整理成合法列表：去重、丢掉不认识的、保留填写顺序。"""
    if isinstance(raw, str):
        raw = [raw]
    cleaned: list[str] = []
    for item in raw or []:
        key = str(item).strip()
        if key in PURPOSE_CHOICES and key not in cleaned:
            cleaned.append(key)
    return cleaned


def profile_path(root: Path) -> Path:
    """公开仓库里的用途配置文件位置（configs/profile.yaml）。"""
    return root / "configs" / "profile.yaml"


def load_profile(root: Path) -> UserProfile:
    """读取用途与预算配置：先读 configs/profile.yaml，再用 private/profile.yaml 覆盖。

    文件不存在时返回默认值（不报错），由调用方决定要不要当场提问。
    """
    data: dict[str, Any] = {}
    for path in (profile_path(root), root / "private" / "profile.yaml"):
        if not path.is_file():
            continue
        try:
            loaded = _read_yaml(path)
        except RuntimeError as exc:
            logger.warning("用途配置读取失败，已跳过 path=%s err=%s", path, exc)
            continue
        data.update(loaded)

    purposes = _normalize_purposes(data.get("purpose")) or list(DEFAULT_PURPOSES)
    return UserProfile(
        purposes=purposes,
        time_budget_min=int(data.get("time_budget_min") or DEFAULT_TIME_BUDGET_MIN),
        quota_budget_usd=float(data.get("quota_budget_usd") or DEFAULT_QUOTA_BUDGET_USD),
    )


def save_profile(profile: UserProfile, root: Path) -> Path:
    """把用途与预算写进 configs/profile.yaml（覆盖式写入，附中文注释方便看懂）。"""
    path = profile_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 大巫的使用偏好：benchmine 按这份配置自动挑类目和题数。",
        "# 用途可多选，取值见 benchmine setup 里列出的选项；改主意随时跑 benchmine setup。",
        "purpose:",
    ]
    for purpose in profile.purposes:
        lines.append(f"  - {purpose}  # {PURPOSE_CHOICES[purpose]}")
    lines.append(f"time_budget_min: {int(profile.time_budget_min)}  # 一次 compare 最多花多少分钟")
    lines.append(f"quota_budget_usd: {profile.quota_budget_usd:.2f}  # 一次 compare 最多花多少美元额度")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def profile_missing(root: Path) -> bool:
    """判断是不是「第一次跑」：公开配置和私人覆盖都还没有，就需要问一次。"""
    return not profile_path(root).is_file() and not (root / "private" / "profile.yaml").is_file()


def ask_profile(
    *,
    input_fn=input,
    print_fn=print,
    interactive: bool = True,
    purposes: list[str] | None = None,
    time_budget_min: int | None = None,
    quota_budget_usd: float | None = None,
) -> UserProfile:
    """交互式问一次用途和时间/额度预算；命令行已经给出的项不再重复问。

    interactive=False（脚本里跑、带 -y 的场合）时一句话不问，缺的项直接用默认值。

    数据流向：终端提问 -> 解析用户输入 -> UserProfile。
    输入非法时不抛异常，退回默认值并说明原因，保证首次运行不会因为打错字就中断。
    """
    chosen_purposes = _normalize_purposes(purposes)
    if not chosen_purposes and interactive:
        print_fn("主要拿模型干什么？（可多选，用逗号分隔，直接回车用默认）")
        for idx, (key, desc) in enumerate(PURPOSE_CHOICES.items(), start=1):
            print_fn(f"  {idx}. {key} — {desc}")
        default_label = ",".join(DEFAULT_PURPOSES)
        raw = input_fn(f"请选择 [{default_label}]: ").strip()
        if raw:
            picked: list[str] = []
            for token in raw.replace("，", ",").split(","):
                token = token.strip()
                if not token:
                    continue
                if token.isdigit() and 1 <= int(token) <= len(PURPOSE_CHOICES):
                    token = list(PURPOSE_CHOICES)[int(token) - 1]
                if token in PURPOSE_CHOICES and token not in picked:
                    picked.append(token)
            chosen_purposes = picked

    # 不管是不是交互式，最后都得留下一份合法的用途清单
    chosen_purposes = chosen_purposes or list(DEFAULT_PURPOSES)

    final_time = time_budget_min
    if final_time is None:
        if interactive:
            raw_time = input_fn(f"一次 compare 最多能花多少分钟？[{DEFAULT_TIME_BUDGET_MIN}]: ").strip()
            final_time = int(raw_time) if raw_time.isdigit() else DEFAULT_TIME_BUDGET_MIN
        else:
            # 不提问的场合（脚本、-y）直接用默认值，不能卡在等输入上
            final_time = DEFAULT_TIME_BUDGET_MIN

    final_quota = quota_budget_usd
    if final_quota is None:
        if interactive:
            raw_quota = input_fn(f"一次 compare 最多能花多少美元额度？[{DEFAULT_QUOTA_BUDGET_USD}]: ").strip()
            try:
                final_quota = float(raw_quota) if raw_quota else DEFAULT_QUOTA_BUDGET_USD
            except ValueError:
                print_fn("额度没听清，按默认值算。")
                final_quota = DEFAULT_QUOTA_BUDGET_USD
        else:
            final_quota = DEFAULT_QUOTA_BUDGET_USD

    return UserProfile(
        purposes=chosen_purposes,
        time_budget_min=max(5, int(final_time)),
        quota_budget_usd=max(0.0, float(final_quota)),
    )


def ensure_profile(
    root: Path,
    *,
    interactive: bool,
    purposes: list[str] | None = None,
    time_budget_min: int | None = None,
    quota_budget_usd: float | None = None,
) -> UserProfile:
    """保证拿到一份用途配置：缺文件且是终端交互时当场问，否则用已有配置或默认值。"""
    overrides = any(v is not None for v in (purposes, time_budget_min, quota_budget_usd))
    if profile_missing(root) or overrides:
        if interactive or overrides:
            profile = ask_profile(
                interactive=interactive,
                purposes=purposes,
                time_budget_min=time_budget_min,
                quota_budget_usd=quota_budget_usd,
            )
            save_profile(profile, root)
            return profile
        logger.info("没有找到用途配置，先用默认值（跑 benchmine setup 可以重新设置）")
    return load_profile(root)