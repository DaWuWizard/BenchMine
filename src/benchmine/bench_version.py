"""题库版本号：每次运行都记下「用的是哪一版题」，换题前后不混着比。

为什么要这个模块（给不懂代码的人看）：
设计稿第 4 节要求 refresh 换题之后给题库打版本号，成绩也记着用的哪一版。
不然会出现这种情况：上个月 GPQA 用了 12 道题、这个月换了 40 道，
两次分数被放到一条趋势线上，看着像模型变差了，其实是题换了。

版本号怎么来：
  每个类目的题目内容算一个指纹（题数 + 题目 id + 题面本身），合成一个总指纹；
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


def _category_fingerprint(root: Path, bench_cfg: dict[str, Any]) -> dict[str, str]:
    """给每个类目的题目算指纹。

    公开类目看的是配置里的抽样题数（题数一变就是换题）；
    私人类目看的是「题面本身」：题目 id + 题干 + 判分要点 + 题文件内容，
    光算题号的话，改了题干或换了题目内容而题号没变，两次成绩会被当成同一版题。
    """
    fingerprints: dict[str, str] = {}

    public_cfg = bench_cfg.get("public") or {}
    tiers = (bench_cfg.get("tiers") or {}).get("default") or {}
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
            # 一题一个目录：把目录名和里面的题面文件内容都算进去
            parts: list[str] = []
            for sub in sorted(p for p in path.iterdir() if p.is_dir()):
                body = "".join(
                    (sub / name).read_text(encoding="utf-8", errors="replace")
                    for name in ("task.toml", "task.yaml", "instruction.md")
                    if (sub / name).is_file()
                )
                parts.append(f"{sub.name}:{hashlib.sha256(body.encode()).hexdigest()[:12]}")
            blob = "\n".join(parts)
        elif path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                blob = "<读不出来>"
            # 题面也算进指纹：id + 题干 + 判分要点，只改了题干也算换题
            parts = []
            for task in data.get("tasks") or []:
                if not isinstance(task, dict):
                    continue
                face = "|".join(
                    str(task.get(k) or "")
                    for k in ("id", "title", "prompt", "instruction", "checks", "answer", "expected_any_of")
                )
                parts.append(hashlib.sha256(face.encode()).hexdigest()[:12])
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