"""题库版本号：每次运行都记下「用的是哪一版题」，换题前后不混着比。

为什么要这个模块（给不懂代码的人看）：
设计稿第 4 节要求 refresh 换题之后给题库打版本号，成绩也记着用的哪一版。
不然会出现这种情况：上个月 GPQA 用了 12 道题、这个月换了 40 道，
两次分数被放到一条趋势线上，看着像模型变差了，其实是题换了。

版本号怎么来：
  每个类目的题目内容算一个指纹（题数 + 题目 id + 题面本身），合成一个总指纹；
  算进去的不只是题面：评分要点（key_points）、通过规则（pass_rules）、验收测试
  （改代码题的 tests/ 与 test_cmd）这些「怎么判分」的东西一改，分数口径就变了，
  同样算换题——不然旧基线会继续跟一套已经改宽的评分标准比，看着像模型变好了。
  refresh 换题后指纹一变，版本号自动进位（例如 2026.12.09-r1 -> -r2）。
  版本号存在 configs/bench_version.yaml，运行成绩单和历史库里都带上版本号与指纹。

数据流向：
  configs/benchmarks.yaml 的类目配置 + private/ 下的题目文件
  -> question_fingerprint() 算指纹 -> load_version() 读当前版本
  -> stamp_version() 在指纹变了时进位 -> 成绩单与历史库记下 version
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

VERSION_FILE = "configs/bench_version.yaml"


def _today() -> str:
    return datetime.now().strftime("%Y.%m.%d")


def load_version(root: Path) -> dict[str, Any]:
    """读当前题库版本号；文件不存在就按「还没打过版本」处理。"""
    path = root / VERSION_FILE
    if not path.is_file():
        return {"version": "", "fingerprint": "", "updated_at": "", "note": "", "history": []}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("读题库版本号失败，按未打版本处理 err=%s", exc)
        return {"version": "", "fingerprint": "", "updated_at": "", "note": "", "history": []}
    data.setdefault("history", [])
    return data


# 题目里只影响出处与可读性的字段：改它们不算换题。剩下的字段（题面、评分要点、
# 通过规则、期望答案、验收测试……）全部算进指纹——漏算一个字段就等于分数悄悄换了一套题。
_NON_GRADING_KEYS = frozenset(
    {"source", "source_meta", "url", "license", "author", "note", "notes", "comment", "tags", "added_at"}
)

# 题目录里跟「这道题怎么判分」无关的东西：版本库、虚拟环境、缓存。这些一变不算换题。
_SKIP_DIR_NAMES = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
)
_SKIP_FILE_NAMES = frozenset({".DS_Store"})

# 单个文件超过这个大小就不算内容、只算名字和大小（题面与验收测试不会这么大，
# 真塞进来一个大文件也不该让每次算指纹都去啃一遍）
_MAX_HASHED_FILE_BYTES = 4 * 1024 * 1024


def _task_face(task: Any) -> str:
    """把一道题的「判分口径」拼成可哈希的文本：除出处备注外的所有字段都算进去。"""
    if not isinstance(task, dict):
        # 题库里混进了不是字典的东西（写错格式）：也要让它影响指纹，不能当成不存在
        return repr(task)
    graded = {key: value for key, value in task.items() if key not in _NON_GRADING_KEYS}
    return yaml.safe_dump(graded, sort_keys=True, allow_unicode=True)


def _dir_face(path: Path) -> str:
    """一个改代码题目录的指纹材料：题面 + 验收测试，逐文件算进去。

    验收测试放在 <题目录>/tests/ 下、跑完才注入，光算 task.toml 的话：
    把测试改松（删掉断言）而 task.toml 一个字没动，指纹不变，分数就悄悄变高了。
    """
    parts: list[str] = []
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        if any(part in _SKIP_DIR_NAMES for part in file.relative_to(path).parts[:-1]):
            continue
        if file.name in _SKIP_FILE_NAMES:
            continue
        rel = file.relative_to(path).as_posix()
        try:
            size = file.stat().st_size
        except OSError:
            parts.append(f"{rel}:<读不出来>")
            continue
        if size > _MAX_HASHED_FILE_BYTES:
            parts.append(f"{rel}:{size}:<过大不入库>")
            continue
        try:
            body = file.read_bytes()
        except OSError:
            parts.append(f"{rel}:<读不出来>")
            continue
        parts.append(f"{rel}:{hashlib.sha256(body).hexdigest()[:16]}")
    return "\n".join(parts)


def _category_fingerprint(root: Path, bench_cfg: dict[str, Any]) -> dict[str, str]:
    """给每个类目的题目算指纹。

    公开类目看的是配置里的抽样题数（题数一变就是换题）；
    私人类目看的是「这道题怎么算分」：题目 id + 题面 + 评分要点 + 通过规则 + 验收测试，
    光算题号的话，改了题干或把评分改宽而题号没变，两次成绩会被当成同一版题。
    """
    fingerprints: dict[str, str] = {}

    public_cfg = bench_cfg.get("public") or {}

    # 档位题数和重复次数也决定「这一分是怎么考出来的」：决胜档题量翻倍、公开题重复 3 次，
    # 跟对比档不是同一套口径，指纹必须跟着变，旧成绩不能拿来混比。
    tiers_all = bench_cfg.get("tiers") or {}
    fingerprints["tiers"] = hashlib.sha256(
        yaml.safe_dump(tiers_all, sort_keys=True, allow_unicode=True).encode()
    ).hexdigest()[:12]

    # 私人改代码题「抽哪几道」也是判分口径的一部分：题数没变但抽题规则变了，
    # 两次分数照样不能混比（比如以前只抽前 5 题，现在等距抽含最新题的 5 题）。
    # 规则名写在 plan.py 的常量里，规则一改这里跟着变，版本号自动进位。
    from benchmine.plan import CODING_NEW_TAIL, CODING_SELECTION_RULE

    # 规则名和「最新几道全留」的个数都要算进去：只改这个个数同样会换掉默认档抽的题，
    # 不进指纹的话新旧成绩会悄悄混比。
    selection_blob = f"{CODING_SELECTION_RULE}:{CODING_NEW_TAIL}"
    fingerprints["coding_selection"] = hashlib.sha256(selection_blob.encode()).hexdigest()[:12]

    # 验收规则（干净目录、结构化 junit、skip/xfail/subtests 的预期数口径）也是判分口径：
    # 改了就要换版本，不能拿旧成绩跟新规则下的分数混比。
    from benchmine.coding_runner import ACCEPTANCE_RULE

    fingerprints["acceptance"] = hashlib.sha256(ACCEPTANCE_RULE.encode()).hexdigest()[:12]

    tiers = tiers_all.get("default") or {}
    limits = tiers.get("limits") or {}
    for name in sorted(public_cfg):
        if not isinstance(public_cfg.get(name), dict):
            continue  # 跳过 max_connections / request_timeout_sec 这类全局键
        spec = dict(public_cfg[name])
        if name in limits:
            spec["limit"] = limits[name]
        blob = yaml.safe_dump(spec, sort_keys=True, allow_unicode=True)
        fingerprints[f"public:{name}"] = hashlib.sha256(blob.encode()).hexdigest()[:12]

    personal = bench_cfg.get("personal") or {}
    for key, rel in sorted(personal.items()):
        if not key.endswith("_file") and not key.endswith("_dir"):
            continue
        path = root / str(rel)
        if path.is_dir():
            # 一题一个目录：目录名 + 目录里每个文件（题面 task.toml / instruction.md
            # 以及判分前才注入的验收测试 tests/）都算进去
            parts: list[str] = []
            for sub in sorted(p for p in path.iterdir() if p.is_dir()):
                parts.append(f"{sub.name}:{hashlib.sha256(_dir_face(sub).encode()).hexdigest()[:12]}")
            blob = "\n".join(parts)
        elif path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                blob = "<读不出来>"
            # 整道题都算进指纹：只改了评分要点 / 通过规则 / 期望答案也算换题
            parts = [hashlib.sha256(_task_face(task).encode()).hexdigest()[:12] for task in data.get("tasks") or []]
            blob = ",".join(parts)
        else:
            blob = "<不存在>"
        fingerprints[f"personal:{key}"] = hashlib.sha256(blob.encode()).hexdigest()[:12]

    return fingerprints


def question_fingerprint(root: Path, bench_cfg: dict[str, Any]) -> str:
    """所有类目指纹拼起来再算一次，得到一个总指纹。"""
    parts = _category_fingerprint(root, bench_cfg)
    blob = yaml.safe_dump(parts, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def next_version(current: str, fingerprint_changed: bool) -> str:
    """版本号进位规则：指纹变了就换日期并加 -rN，没变就沿用原号。"""
    if not fingerprint_changed:
        return current
    base = _today()
    if current.startswith(base):
        # 同一天内换了题：-r1 -> -r2
        match = current.rsplit("-r", 1)
        try:
            num = int(match[1]) + 1 if len(match) == 2 else 1
        except ValueError:
            num = 1
        return f"{base}-r{num}"
    return f"{base}-r1"


def stamp_version(root: Path, bench_cfg: dict[str, Any], *, note: str = "") -> dict[str, Any]:
    """检查题库有没有变；变了就升版本号并写回文件，返回最新的版本信息。"""
    fingerprint = question_fingerprint(root, bench_cfg)
    current = load_version(root)
    changed = bool(current.get("fingerprint")) and current["fingerprint"] != fingerprint
    if not current.get("version"):
        # 第一次打版本：直接用今天的日期
        version = next_version("", True)
        changed = True
    else:
        version = next_version(str(current["version"]), changed)

    if version == current.get("version") and not changed:
        return {**current, "fingerprint": fingerprint, "changed": False}

    history = list(current.get("history") or [])
    history.append(
        {
            "version": version,
            "fingerprint": fingerprint,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "note": note,
        }
    )
    data = {
        "version": version,
        "fingerprint": fingerprint,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "history": history[-20:],
    }
    path = root / VERSION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    logger.info("题库版本号更新为 %s（指纹 %s）", version, fingerprint)
    return {**data, "changed": True}


def current_version_label(root: Path) -> str:
    """给人看的版本号标签（没打过版本时返回一个明确的提示）。"""
    data = load_version(root)
    version = str(data.get("version") or "")
    return version or "未打版本（跑 benchmine refresh --stamp 打一个）"