"""写曲谱测评模块：让模型生成或修改 VibeBand *.song.yaml，再用 vibeband check 与乐理规则判分。"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from benchmine.client import call_chat_completion
from benchmine.scoring import ToolFailureError, build_category_result, classify_env_error
from benchmine.config import ModelConfig

logger = logging.getLogger(__name__)

_NOTE_PC_RE = re.compile(r"^([A-Ga-g](?:#|b)?)(-?\d+):")

# 半音阶音名到 0..11 的映射，用于乐理调内音检查（同时兼容升号与降号写法）
_PITCH_CLASS: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}


# ==============================================================================
# YAML 提取与命令行检查：先过 vibeband check 语法/拍子校验，再查乐理与任务要求
# ==============================================================================


def extract_yaml_body(text: str) -> str:
    """从模型回复中提取纯 YAML 文本（优先取 ```yaml 代码块，否则剥除多余解释）。"""
    stripped = text.strip()
    fence = re.search(r"```(?:ya?ml)?\s*\n(.*?)```", stripped, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def run_vibeband_check(vibeband_bin: str, song_path: Path, timeout_sec: int = 30) -> tuple[bool, dict[str, Any], str]:
    """调用外部 `vibeband check <file> --json` 检验曲谱合法性与基础乐理。

    功能目的：复用 VibeBand 官方校验器检查拍号小节总时值、音域、和弦、段落引用等错误。
    为什么不自己重写解析器：VibeBand 自己的 check 规则非常细（包括鼓点格子与声部时值），
    直接调它的 CLI 能 100% 与真实工具链对齐。
    """
    import json

    cmd = [vibeband_bin, "check", str(song_path), "--json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except OSError as exc:
        # vibeband 起不来（没装 / 不在 PATH / 没执行权限）是测评工具坏了：
        # 抛 tool_failure 环境错误、这次尝试作废，不能把每道题都记成模型没通过 check
        logger.error("执行 vibeband check 失败 bin=%s err=%s", vibeband_bin, exc, exc_info=True)
        raise ToolFailureError(f"tool_failure: vibeband 起不来（{vibeband_bin}）：{exc}") from exc
    except subprocess.TimeoutExpired:
        # check 跑爆时限：多半是模型给的曲谱太病态，算这一题没通过（同沙盒超时口径）
        return False, {}, f"vibeband check 超过 {timeout_sec} 秒被拖断（算没通过）"

    raw_out = proc.stdout.strip() or proc.stderr.strip()
    try:
        payload = json.loads(proc.stdout)
    except ValueError:
        return False, {}, f"vibeband check 未返回合法 JSON (exit={proc.returncode}): {raw_out[:300]}"

    ok = bool(payload.get("ok")) and proc.returncode == 0
    return ok, payload, raw_out


def _parse_part_notes(part_text: str) -> list[tuple[str, int, str]]:
    """从 VibeBand 乐谱文本中提取 (音名, 八度, 时值后缀) 列表，兼容单音与 [C4 E4 G4]:w 和弦写法。"""
    notes: list[tuple[str, int, str]] = []
    # 先处理方括号和弦 [C4 E4 G4]:w -> 拆成每个音符并共享后面的时值
    chord_re = re.compile(r"\[([^\]]+)\]:([A-Za-z0-9.]+)")
    def _expand_chord(match: re.Match[str]) -> str:
        inner, dur = match.group(1), match.group(2)
        pitches = [p.strip() for p in re.split(r"[\s,]+", inner.strip()) if p.strip()]
        return " ".join(f"{p}:{dur}" for p in pitches)

    expanded = chord_re.sub(_expand_chord, part_text)
    for token in re.split(r"[\s|]+", expanded.strip()):
        if not token or token.startswith("r:") or ":" not in token:
            continue
        m = _NOTE_PC_RE.match(token)
        if not m:
            continue
        pitch = m.group(1)[0].upper() + m.group(1)[1:]
        octave = int(m.group(2))
        dur = token.split(":", 1)[1]
        notes.append((pitch, octave, dur))
    return notes


def evaluate_music_theory_rules(song_data: dict[str, Any], check_payload: dict[str, Any], rules: dict[str, Any]) -> list[str]:
    """根据每道写曲谱题的乐理和结构约束，检查模型产出的曲谱是否真正完成任务。

    功能目的：防止模型只删掉报错段落就混过 vibeband check，确保加轨、改贝斯节奏、
    调内音阶、段落小节数等真实音乐要求都落地。
    """
    failures: list[str] = []
    song_info = (check_payload.get("data") or {}).get("song_info") or {}

    if "expected_tempo" in rules:
        if float(song_info.get("tempo") or 0) != float(rules["expected_tempo"]):
            failures.append(f"速度应为 {rules['expected_tempo']}，实际为 {song_info.get('tempo')}")

    if "expected_meter" in rules:
        if str(song_info.get("meter") or "") != str(rules["expected_meter"]):
            failures.append(f"拍号应为 {rules['expected_meter']}，实际为 {song_info.get('meter')}")

    if "min_total_bars" in rules:
        if int(song_info.get("total_bars") or 0) < int(rules["min_total_bars"]):
            failures.append(f"总小节数至少 {rules['min_total_bars']}，实际为 {song_info.get('total_bars')}")

    if "max_warnings" in rules:
        warns = check_payload.get("warnings") or []
        if len(warns) > int(rules["max_warnings"]):
            failures.append(f"warning 数量 {len(warns)} 超过上限 {rules['max_warnings']}")

    tracks_by_id = {
        str(t.get("id")): t
        for t in (song_data.get("tracks") or [])
        if isinstance(t, dict) and t.get("id")
    }
    for req_track in rules.get("required_tracks") or []:
        tid = str(req_track["id"])
        if tid not in tracks_by_id:
            failures.append(f"缺少轨道 {tid}")
            continue
        allowed_inst = req_track.get("instruments") or []
        actual_inst = str(tracks_by_id[tid].get("instrument") or "")
        if allowed_inst and actual_inst not in allowed_inst:
            failures.append(f"轨道 {tid} 乐器应为 {allowed_inst} 之一，实际为 {actual_inst!r}")

    sections_by_name = {
        str(s.get("name")): s
        for s in (song_data.get("sections") or [])
        if isinstance(s, dict) and s.get("name")
    }
    for req_sec in rules.get("required_sections") or []:
        sname = str(req_sec["name"])
        if sname not in sections_by_name:
            failures.append(f"缺少段落 {sname}")
            continue
        sec = sections_by_name[sname]
        if "bars" in req_sec and int(sec.get("bars") or 0) != int(req_sec["bars"]):
            failures.append(f"段落 {sname} 小节数应为 {req_sec['bars']}，实际为 {sec.get('bars')}")
        parts = sec.get("parts") or {}
        for part_check in req_sec.get("part_checks") or []:
            pid = str(part_check["track"])
            part_raw = parts.get(pid)
            if not isinstance(part_raw, str) or not part_raw.strip():
                failures.append(f"段落 {sname} 缺少轨道 {pid} 的声部音符")
                continue
            notes = _parse_part_notes(part_raw)
            if "min_notes" in part_check and len(notes) < int(part_check["min_notes"]):
                failures.append(f"段落 {sname}.{pid} 音符数 {len(notes)} 少于 {part_check['min_notes']}")
            if "min_eighth_ratio" in part_check and notes:
                eighth_cnt = sum(1 for _p, _o, d in notes if d.startswith("e"))
                ratio = eighth_cnt / len(notes)
                if ratio < float(part_check["min_eighth_ratio"]):
                    failures.append(
                        f"段落 {sname}.{pid} 八分音符占比 {ratio:.2f} 低于 {part_check['min_eighth_ratio']}"
                    )
            if "allowed_pitch_classes" in part_check and notes:
                allowed_pcs = {_PITCH_CLASS[p] for p in part_check["allowed_pitch_classes"] if p in _PITCH_CLASS}
                bad = [f"{p}{o}" for p, o, _d in notes if _PITCH_CLASS.get(p) not in allowed_pcs]
                if bad:
                    failures.append(f"段落 {sname}.{pid} 出现调外音: {bad[:5]}")
            if "midi_range" in part_check and notes:
                lo_m, hi_m = part_check["midi_range"]
                out_range = []
                for p, o, _d in notes:
                    midi = (o + 1) * 12 + _PITCH_CLASS[p]
                    if not (lo_m <= midi <= hi_m):
                        out_range.append(f"{p}{o}({midi})")
                if out_range:
                    failures.append(f"段落 {sname}.{pid} 音域超出 [{lo_m},{hi_m}]: {out_range[:5]}")

    if "required_form" in rules:
        if list(song_data.get("form") or []) != list(rules["required_form"]):
            failures.append(f"form 应为 {rules['required_form']}，实际为 {song_data.get('form')}")

    return failures


# ==============================================================================
# 套件执行入口：加载 private/music 下的任务目录并逐题评分
# ==============================================================================


def _load_music_tasks(music_dir: Path) -> list[dict[str, Any]]:
    """扫描 private/music 下每个子目录的 task.yaml 与 instruction.md。"""
    tasks: list[dict[str, Any]] = []
    for subdir in sorted(p for p in music_dir.iterdir() if p.is_dir()):
        task_file = subdir / "task.yaml"
        instr_file = subdir / "instruction.md"
        if not task_file.is_file() or not instr_file.is_file():
            continue
        meta = yaml.safe_load(task_file.read_text(encoding="utf-8")) or {}
        meta["dir"] = subdir
        meta["instruction"] = instr_file.read_text(encoding="utf-8")
        tasks.append(meta)
    return tasks


def run_music_eval(
    model_cfg: ModelConfig,
    music_dir: Path,
    vibeband_bin: str,
    *,
    repeats: int = 2,
    limit: int | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """运行个人层「写曲谱」全部题目，每题重复 2 次，用 vibeband check + 乐理检查判分。"""
    if not music_dir.is_dir():
        raise FileNotFoundError(f"找不到写曲谱题库目录: {music_dir}")
    # 先确认 vibeband 真的起得来：缺了就整类记工具故障（环境错误），
    # 别让模型答完题才在每道题的 check 上挨个记 0 分
    if not (shutil.which(vibeband_bin) or (os.sep in vibeband_bin and Path(vibeband_bin).is_file())):
        raise ToolFailureError(f"tool_failure: 找不到 vibeband（{vibeband_bin}），音乐题没法判分")

    tasks = _load_music_tasks(music_dir)
    if not tasks:
        raise ValueError(f"写曲谱目录里没有任务: {music_dir}")
    if limit is not None:
        # 取前 N 题：同一份配置每次挑到同样的题，成绩才能前后比
        tasks = tasks[: max(1, int(limit))]

    items: list[dict[str, Any]] = []
    total_elapsed = 0.0
    total_calls = 0

    for task in tasks:
        tid = str(task["id"])
        title = str(task.get("title", tid))
        rules = dict(task.get("rules") or {})
        input_song_name = task.get("input_song")
        user_prompt = str(task["instruction"]).strip()
        if input_song_name:
            input_path = Path(task["dir"]) / str(input_song_name)
            song_text = input_path.read_text(encoding="utf-8")
            user_prompt = f"{user_prompt}\n\n原始曲谱如下：\n```yaml\n{song_text}\n```"

        system_prompt = (
            "你是 VibeBand 编曲助手。请严格输出完整的合法 *.song.yaml 内容。"
            "所有声部小节数必须和 bars 一致，每小节总时值必须严格匹配拍号（例如 4/4 为 4 拍："
            "w=4 拍，h=2 拍，q=1 拍，e=0.5 拍，s=0.25 拍，附点加一半），"
            "鼓轨若存在需用 16 步格子（4/4 每小节 16 个字符，如 X...x...）。"
            "只输出完整 YAML（可用 ```yaml 代码块包裹），不要额外长篇解释。"
        )

        attempts: list[dict[str, Any]] = []
        for rep in range(1, repeats + 1):
            t0 = time.perf_counter()
            try:
                res = call_chat_completion(
                    model_cfg,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    # 曲谱 YAML 也很长，个人层给更宽的输出额度（max_tokens）
                    max_tokens=max_tokens,
                )
                elapsed = res.elapsed_sec
                yaml_text = extract_yaml_body(res.content)
                failures: list[str] = []
                try:
                    song_data = yaml.safe_load(yaml_text)
                except yaml.YAMLError as exc:
                    song_data = None
                    failures.append(f"YAML 解析失败: {exc}")

                if not isinstance(song_data, dict):
                    if not failures:
                        failures.append("输出解析后不是有效的 YAML 字典")
                else:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        song_file = Path(tmpdir) / f"{tid}.song.yaml"
                        song_file.write_text(yaml_text, encoding="utf-8")
                        ok, check_payload, _raw = run_vibeband_check(vibeband_bin, song_file)
                        if not ok:
                            err_msgs = check_payload.get("errors") or [_raw[:240]]
                            failures.append(f"vibeband check 未通过: {err_msgs}")
                        else:
                            failures.extend(evaluate_music_theory_rules(song_data, check_payload, rules))

                passed = len(failures) == 0
                attempts.append(
                    {
                        "repeat": rep,
                        "passed": passed,
                        "score": 1.0 if passed else 0.0,
                        "elapsed_sec": round(elapsed, 3),
                        "failures": failures,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - 外部接口异常不能打断整套测评
                elapsed = time.perf_counter() - t0
                kind = classify_env_error(exc)
                logger.error("写曲谱任务失败 task=%s rep=%s err=%s", tid, rep, exc, exc_info=True)
                attempts.append(
                    {
                        "repeat": rep,
                        "passed": False,
                        "score": 0.0,
                        "elapsed_sec": round(elapsed, 3),
                        "failures": [f"执行异常: {exc}"],
                        "error": str(exc),
                        # 限流 / 超时 / 连不上属于环境问题，这次作废不记分
                        "env_error": kind is not None,
                        "env_error_kind": kind or "",
                    }
                )
            total_elapsed += elapsed
            total_calls += 1

        items.append({"id": tid, "title": title, "attempts": attempts})

    # 环境错误（429/超时/连不上）的尝试作废，只用有效尝试算分
    return build_category_result(
        category="music",
        layer="personal",
        display_name="写曲谱（VibeBand check + 乐理）",
        items=items,
        repeats=repeats,
        total_elapsed=total_elapsed,
        total_calls=total_calls,
    )
