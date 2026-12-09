"""`benchmine refresh`：每季度换题，并给题库打版本号。

为什么要这个模块（给不懂代码的人看）：
设计稿第 4 节说，公开题一旦被模型训练时见过就不准了，所以要定期换题。换题不是随手抓几道新的，
有四个步骤，本模块就干这四件事：

  1. 拉新题：从配置里登记的两个方向找——
     - 本机已有的公开数据集（例如 LiveCodeBench 每月都有新竞赛题）：直接按「比赛日期更新」挑出来；
     - 授权不让转发的题（LiveBench、AIME 这类）：**只写一个下载脚本**放进 private/refresh/，
       绝不把题目本身抄进仓库或题库目录。
  2. 试做筛题：让本机千问 4 和一个云端模型各做一遍新题，**只留能拉开差距的题**
     （一个对一个错）；两道全对或全错的都扔掉——那种题分不出模型好坏。
  3. 去重与授权检查：新题和已有题目重复的丢掉；授权受限的只留下载脚本。
  4. 打题库版本号：换题后升版本，之后成绩都记着用的哪一版，换题前后不混着比。

安全与省额度的约定：
  - 筛题用的模型从配置里读（本机模型 + 一个云端模型），每次最多筛 `max_candidates` 道题，
    避免一次 refresh 就把额度烧光；
  - 新题先进 `private/refresh/incoming/`，不直接混进正式题库，人过目后再挪过去；
  - 默认只演练（`--dry-run` 的效果），加 `--apply` 才真的写文件。

数据流向：
  configs/benchmarks.yaml 的 refresh 段
  -> collect_candidates() 收集新题（含授权受限的下载脚本）
  -> trial_screen() 两个模型试做、留能区分高低的题
  -> dedupe() 和已有题目去重
  -> 写 incoming/ + stamp_version() 打版本号
"""

from __future__ import annotations

import json
import logging
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from benchmine.bench_version import stamp_version
from benchmine.client import ModelConfig, call_chat_completion
from benchmine.scoring import classify_env_error

logger = logging.getLogger(__name__)


# ==============================================================================
# 配置：换题从哪来、用什么模型筛
# ==============================================================================


DEFAULT_REFRESH_CFG: dict[str, Any] = {
    # 筛题用的模型：本机一个、云端一个；只有「一个对一个错」的题才留
    "local_model": "qwen4",
    "cloud_model": "",
    # 一次最多筛几道题（省额度）
    "max_candidates": 20,
    # 每道筛选题最多花多少秒
    "trial_timeout_sec": 180,
    # 新题草稿放哪（人过目后再挪进正式题库）
    "incoming_dir": "private/refresh/incoming",
    # 下载脚本放哪（授权受限的题只留脚本，不留题目）
    "scripts_dir": "private/refresh/scripts",
}


def refresh_config(bench_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """合并配置里的 refresh 段和内置默认值。"""
    cfg = dict(DEFAULT_REFRESH_CFG)
    cfg.update(dict(((bench_cfg or {}).get("refresh") or {})))
    cfg["sources"] = list(((bench_cfg or {}).get("refresh") or {}).get("sources") or [])
    return cfg


# ==============================================================================
# 候选新题
# ==============================================================================


@dataclass
class Candidate:
    """一道候选新题。"""

    category: str
    prompt: str
    answer: str = ""
    source: str = ""
    # 授权受限：只能存下载脚本，不能把题目抄进题库
    license_restricted: bool = False
    # 已经能程序判分就带上判分方式
    grade: str = ""
    expected: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        import hashlib

        normalized = " ".join(self.prompt.split()).lower()
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]


@dataclass
class RefreshPlan:
    """一次 refresh 的计划与结果。"""

    candidates: list[Candidate] = field(default_factory=list)
    kept: list[Candidate] = field(default_factory=list)
    dropped_all_right: list[Candidate] = field(default_factory=list)
    dropped_all_wrong: list[Candidate] = field(default_factory=list)
    dropped_duplicate: list[Candidate] = field(default_factory=list)
    dropped_env_error: list[Candidate] = field(default_factory=list)
    scripts: list[Path] = field(default_factory=list)
    written: list[Path] = field(default_factory=list)
    version: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _load_livecodebench(window_days: int) -> tuple[list[Candidate], str]:
    """从本机已下载的 LiveCodeBench 数据里挑「最近的新题」。

    LiveCodeBench 每月都会加新竞赛题，所以「换题」就是取比赛日期更新的那一批。
    返回 (候选题目, 失败原因)；成功时失败原因是空字符串。
    """
    try:
        from datasets import load_dataset
    except ImportError:  # pragma: no cover - 依赖缺失时不该让整条命令崩
        return [], "没装 datasets 库，拉不到 LiveCodeBench"
    try:
        split = load_dataset("livecodebench/codegeneration_lite", split="test")
    except Exception as exc:  # noqa: BLE001 - 网络或权限问题都算这次拉不到
        logger.warning("LiveCodeBench 数据没拉到: %s", exc)
        return [], f"LiveCodeBench 数据拉不到（{str(exc)[:120]}）"

    candidates: list[Candidate] = []
    for row in split:
        try:
            question_id = str(row.get("question_id"))
            prompt = str(row.get("question_content"))
            date_str = str(row.get("date") or "")
        except Exception:  # noqa: BLE001
            continue
        candidates.append(
            Candidate(
                category="livecodebench",
                prompt=prompt,
                answer=str(row.get("public_test_cases") or ""),
                source=f"LiveCodeBench {date_str}",
                meta={"question_id": question_id, "date": date_str, "test_cases": row.get("public_test_cases")},
            )
        )
    # 按日期倒序，最新的在前
    candidates.sort(key=lambda c: str(c.meta.get("date", "")), reverse=True)
    return candidates, ""


def collect_candidates(root: Path, bench_cfg: dict[str, Any] | None = None) -> RefreshPlan:
    """按配置里的来源收集候选新题；授权受限的来源只写下载脚本。"""
    cfg = refresh_config(bench_cfg)
    plan = RefreshPlan()

    for source in cfg["sources"]:
        kind = str(source.get("kind") or "")
        name = str(source.get("name") or kind)
        if kind == "local_dataset":
            found, reason = _load_livecodebench(int(source.get("window_days") or 90))
            found = found[: int(cfg["max_candidates"])]
            plan.candidates.extend(found)
            if reason:
                plan.notes.append(f"{name}：{reason}，本次拉不到新题")
            else:
                plan.notes.append(f"{name}：取到 {len(found)} 道新题")
        elif kind == "download_only":
            # 授权受限（例如 LiveBench、AIME）：只写下载脚本，不抄题目
            script = write_download_script(root, cfg, source)
            plan.scripts.append(script)
            plan.notes.append(f"{name}：授权不允许转发题目，只生成了下载脚本 {script.name}")
        else:
            plan.notes.append(f"{name}：不认识的来源类型 {kind!r}，已跳过")

    return plan


def write_download_script(root: Path, cfg: dict[str, Any], source: dict[str, Any]) -> Path:
    """给授权受限的题源写一个下载脚本（放在 private/refresh/scripts/ 下）。

    脚本只负责「你自己去官方源下载」，仓库和本题库里都不存题目本身。
    """
    scripts_dir = root / str(cfg.get("scripts_dir") or DEFAULT_REFRESH_CFG["scripts_dir"])
    scripts_dir.mkdir(parents=True, exist_ok=True)
    name = str(source.get("name") or "source").replace(" ", "_").lower()
    path = scripts_dir / f"download_{name}.sh"
    url = str(source.get("url") or "")
    license_note = str(source.get("license") or "见官方说明")
    path.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                f"# 下载 {name} 题目（授权：{license_note}）。",
                "# 这个脚本只负责把题目下到本机 private/refresh/downloads/，",
                "# 题目本身不会被抄进题库或仓库——授权不允许就不转发。",
                "set -eu",
                'DEST="$(cd "$(dirname "$0")/.." && pwd)/downloads"',
                'mkdir -p "$DEST"',
                f'[ -n "{url}" ] && curl -L "{url}" -o "$DEST/{name}.zip" || echo "请在配置里填 refresh.sources[].url"',
                'echo "下载完成：$DEST"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    return path


# ==============================================================================
# 试做筛题：只留能拉开差距的题
# ==============================================================================


def _messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def _try_candidate(model_cfg: ModelConfig, candidate: Candidate, timeout_sec: int) -> tuple[bool | None, str]:
    """让一个模型做一道题，返回 (是否做对, 说明)。做不了判分就返回 None。"""
    if candidate.license_restricted:
        return None, "授权受限，不试做"
    try:
        result = call_chat_completion(
            model_cfg,
            _messages(candidate.prompt),
            max_tokens=4096,
            temperature=0.0,
            timeout_sec=timeout_sec,
        )
    except Exception as exc:  # noqa: BLE001 - 环境问题不该让整轮 refresh 失败
        kind = classify_env_error(exc)
        return None, f"环境问题（{kind or 'unknown'}）: {exc}"[:200]

    if candidate.grade == "number":
        from benchmine.quick import _extract_number

        got = _extract_number(result.content)
        try:
            expected = float(candidate.expected)
        except ValueError:
            return None, "答案格式不对，没法程序判分"
        return (got is not None and abs(got - expected) < 1e-6), f"回答 {got} / 期望 {expected:g}"
    if candidate.expected:
        return candidate.expected.strip().lower() in result.content.lower(), "关键词检查"
    return None, "没有可程序判分的答案，跳过筛题"


def trial_screen(
    plan: RefreshPlan,
    local_model: ModelConfig,
    cloud_model: ModelConfig | None,
    cfg: dict[str, Any],
) -> RefreshPlan:
    """让本机模型和云端模型各做一遍候选新题，只留「一个对一个错」的题。

    全对或全错的题一律扔掉：全对说明太简单、全错说明太难或题面有问题，都分不出模型好坏。
    """
    timeout_sec = int(cfg.get("trial_timeout_sec") or 180)
    if cloud_model is None:
        plan.notes.append("没有配置云端模型（refresh.cloud_model），只跑了本机模型，筛不出区分度")

    for candidate in plan.candidates:
        local_ok, local_detail = _try_candidate(local_model, candidate, timeout_sec)
        if local_ok is None:
            plan.dropped_env_error.append(candidate)
            plan.notes.append(f"{candidate.source or candidate.category} {candidate.fingerprint()[:6]}：{local_detail}")
            continue
        if cloud_model is None:
            # 只有一个模型时没法算区分度，只留能判分的题，并说明原因
            if local_ok:
                plan.kept.append(candidate)
            else:
                plan.dropped_all_wrong.append(candidate)
            continue

        cloud_ok, cloud_detail = _try_candidate(cloud_model, candidate, timeout_sec)
        if cloud_ok is None:
            plan.dropped_env_error.append(candidate)
            continue
        if local_ok and cloud_ok:
            plan.dropped_all_right.append(candidate)
        elif not local_ok and not cloud_ok:
            plan.dropped_all_wrong.append(candidate)
        else:
            plan.notes.append(
                f"保留 {candidate.category} {candidate.fingerprint()[:6]}："
                f"本机 {'对' if local_ok else '错'}、云端 {'对' if cloud_ok else '错'}（能拉开差距）"
            )
            plan.kept.append(candidate)
    return plan


# ==============================================================================
# 去重：和已有题目重复的丢掉
# ==============================================================================


def _existing_fingerprints(root: Path, bench_cfg: dict[str, Any] | None) -> set[str]:
    """把已有题目（公开配置 + private 题库文件）的题面指纹收集起来。"""
    import hashlib

    fingerprints: set[str] = set()

    def _add(text: str) -> None:
        normalized = " ".join(str(text).split()).lower()
        if normalized:
            fingerprints.add(hashlib.sha256(normalized.encode()).hexdigest()[:16])

    personal = (bench_cfg or {}).get("personal") or {}
    for key, rel in personal.items():
        if not key.endswith("_file"):
            continue
        path = root / str(rel)
        if not path.is_file():
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        for task in data.get("tasks") or []:
            if isinstance(task, dict):
                _add(task.get("prompt"))

    # 锚点题也算已有题目（虽然不参与换题，但重复了没意义）
    anchors = root / str(personal.get("anchors_file") or "private/anchors/tasks.yaml")
    if anchors.is_file():
        try:
            data = yaml.safe_load(anchors.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            data = {}
        for task in data.get("tasks") or []:
            if isinstance(task, dict):
                _add(task.get("prompt"))

    # incoming/ 里已经收进来的也别再收一遍
    incoming = root / str(((bench_cfg or {}).get("refresh") or {}).get("incoming_dir") or DEFAULT_REFRESH_CFG["incoming_dir"])
    if incoming.is_dir():
        for file_path in sorted(incoming.glob("*.yaml")):
            try:
                data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            for task in data.get("tasks") or []:
                if isinstance(task, dict):
                    _add(task.get("prompt"))
    return fingerprints


def dedupe(plan: RefreshPlan, root: Path, bench_cfg: dict[str, Any] | None = None) -> RefreshPlan:
    """按题面指纹去重：和已有题目重复的新题丢掉，新题之间重复的也丢掉。"""
    seen = _existing_fingerprints(root, bench_cfg)
    kept: list[Candidate] = []
    for candidate in plan.kept:
        fp = candidate.fingerprint()
        if fp in seen:
            plan.dropped_duplicate.append(candidate)
            continue
        seen.add(fp)
        kept.append(candidate)
    plan.kept = kept
    return plan


# ==============================================================================
# 落盘：写进 incoming/，并打题库版本号
# ==============================================================================


def write_incoming(plan: RefreshPlan, root: Path, bench_cfg: dict[str, Any] | None = None) -> list[Path]:
    """把筛下来的新题写成 incoming/<类目>.yaml（等人过目后再挪进正式题库）。"""
    cfg = refresh_config(bench_cfg)
    incoming = root / str(cfg.get("incoming_dir") or DEFAULT_REFRESH_CFG["incoming_dir"])
    incoming.mkdir(parents=True, exist_ok=True)

    by_category: dict[str, list[dict[str, Any]]] = {}
    for candidate in plan.kept:
        entry: dict[str, Any] = {
            "id": f"{candidate.category[:3].upper()}-{candidate.fingerprint()[:6]}",
            "title": f"{candidate.category} 新题（{candidate.source}）",
            "prompt": candidate.prompt,
        }
        if candidate.grade:
            entry["grade"] = candidate.grade
            entry["expected"] = candidate.expected
        if candidate.meta:
            entry["source_meta"] = {k: v for k, v in candidate.meta.items() if k != "test_cases"}
        by_category.setdefault(candidate.category, []).append(entry)

    written: list[Path] = []
    for category, entries in by_category.items():
        path = incoming / f"{category}.yaml"
        existing: list[Any] = []
        if path.is_file():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            existing = list(loaded.get("tasks") or [])
        existing_ids = {str((t or {}).get("id")) for t in existing}
        existing.extend(e for e in entries if e["id"] not in existing_ids)
        path.write_text(
            yaml.safe_dump({"tasks": existing}, allow_unicode=True, sort_keys=False, width=100),
            encoding="utf-8",
        )
        written.append(path)
    plan.written = written
    return written


def run_refresh(
    root: Path,
    bench_cfg: dict[str, Any] | None,
    models: dict[str, ModelConfig],
    *,
    apply: bool = False,
    max_candidates: int | None = None,
    note: str = "",
) -> RefreshPlan:
    """完整跑一遍 refresh：收集 -> 试做筛题 -> 去重 -> （--apply 时）落盘并打版本号。"""
    cfg = refresh_config(bench_cfg)
    if max_candidates is not None:
        cfg["max_candidates"] = int(max_candidates)

    plan = collect_candidates(root, bench_cfg)
    plan.candidates = plan.candidates[: int(cfg["max_candidates"])]

    local_alias = str(cfg.get("local_model") or "")
    local_model = models.get(local_alias)
    if local_model is None:
        plan.notes.append(f"没找到本机出题模型 {local_alias!r}（refresh.local_model），筛题跳过")
        return plan
    cloud_model = models.get(str(cfg.get("cloud_model") or "")) if cfg.get("cloud_model") else None

    trial_screen(plan, local_model, cloud_model, cfg)
    dedupe(plan, root, bench_cfg)

    if apply:
        write_incoming(plan, root, bench_cfg)
        plan.version = stamp_version(root, bench_cfg or {}, note=note or "refresh 换题")
    return plan


def render_refresh_plan(plan: RefreshPlan, apply: bool) -> str:
    """把 refresh 的结果渲染成大巫能看懂的一段文字。"""
    lines = ["=== benchmine refresh ==="]
    for note in plan.notes:
        lines.append(f"  - {note}")
    lines.append(
        f"候选新题 {len(plan.candidates)} 道；留下有区分度的 {len(plan.kept)} 道；"
        f"扔掉：全对 {len(plan.dropped_all_right)}、全错 {len(plan.dropped_all_wrong)}、"
        f"重复 {len(plan.dropped_duplicate)}、环境问题 {len(plan.dropped_env_error)}"
    )
    if plan.scripts:
        lines.append("只生成下载脚本（授权受限，题目不入库）：")
        for path in plan.scripts:
            lines.append(f"  - {path}")
    if plan.kept:
        lines.append("留下的题：")
        for candidate in plan.kept[:20]:
            lines.append(f"  - [{candidate.category}] {candidate.source} {candidate.prompt[:60].replace(chr(10), ' ')}")
    if apply:
        for path in plan.written:
            lines.append(f"已写入: {path}")
        version = plan.version.get("version", "")
        lines.append(f"题库版本号: {version or '（没变化）'}")
    else:
        lines.append("这次是演练（没有写文件）。确认没问题后加 --apply 才会写入并升版本号。")
    return "\n".join(lines)


def refresh_summary_json(plan: RefreshPlan) -> str:
    """refresh 结果的 JSON 摘要（给脚本或自动化读）。"""
    return json.dumps(
        {
            "candidates": len(plan.candidates),
            "kept": len(plan.kept),
            "dropped_all_right": len(plan.dropped_all_right),
            "dropped_all_wrong": len(plan.dropped_all_wrong),
            "dropped_duplicate": len(plan.dropped_duplicate),
            "dropped_env_error": len(plan.dropped_env_error),
            "scripts": [str(p) for p in plan.scripts],
            "written": [str(p) for p in plan.written],
            "version": plan.version.get("version", ""),
            "notes": plan.notes,
        },
        ensure_ascii=False,
        indent=2,
    )