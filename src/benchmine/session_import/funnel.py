"""三层漏斗：元数据粗筛 → 本机规则切段 → 本机模型打分改写。

给新手的说明：
前面两层完全在本机、用普通 Python 规则跑，不花模型额度；只有被挑中的前 10–20 段
才会交给本机模型改写成 8000–12000 字的候选题。所有写出来的草稿都在 `private/` 下，
并且文件权限是 0600，必须人工看过才能挪进正式题库。

隐私顺序很重要：`assert_source_allowed()` 在模型调用之前跑，云端模型会直接被拒绝；
走到模型手里的文本一定先经过 `redact_text()`。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from benchmine.add_task import DraftSource, assert_source_allowed
from benchmine.client import call_chat_completion
from benchmine.config import ModelConfig
from benchmine.session_import.redaction import redact_text
from benchmine.session_import.types import NormalizedTurn, SessionRef

# 第一层：宁可漏掉，也别把只有两三句话的会话拿去烧模型额度。
@dataclass(frozen=True)
class CoarseConfig:
    """粗筛门槛；都有默认值，命令行不需要暴露一堆旋钮。"""

    min_turns: int = 4
    max_turns: int = 1000
    min_duration_sec: int = 30
    min_tool_calls: int = 0
    min_file_changes: int = 0
    min_commits: int = 0
    require_work_evidence: bool = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "CoarseConfig":
        """从 benchmarks.yaml 的 session_import.coarse 读门槛；缺项用默认值。"""
        raw = dict((cfg or {}).get("coarse") or {})
        fields = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**fields)

    def check(self, ref: SessionRef) -> str:
        """返回拒绝原因；空字符串表示通过。"""
        m = ref.metrics
        if m.turn_count < self.min_turns:
            return "too-few-turns"
        if m.turn_count > self.max_turns:
            return "too-many-turns"
        if m.duration_sec < self.min_duration_sec:
            return "too-short"
        if m.tool_calls < self.min_tool_calls:
            return "few-tool-calls"
        if m.file_changes < self.min_file_changes:
            return "few-file-changes"
        if m.commits < self.min_commits:
            return "few-commits"
        if self.require_work_evidence and m.tool_calls + m.file_changes + m.commits == 0:
            return "no-work-evidence"
        return ""


def coarse_filter(
    refs: list[SessionRef],
    config: CoarseConfig | None = None,
) -> tuple[list[SessionRef], dict[str, str]]:
    """按元数据筛掉不值得挖的会话，返回 (保留列表, {会话ID: 原因码})。"""
    cfg = config or CoarseConfig()
    kept: list[SessionRef] = []
    dropped: dict[str, str] = {}
    for ref in refs:
        if "schema-unknown" in ref.degradation_reasons:
            dropped[ref.session_id] = "schema-unknown"
            continue
        reason = cfg.check(ref)
        if reason:
            dropped[ref.session_id] = reason
        else:
            kept.append(ref)
    return kept, dropped


# 第二层：只靠本地规则识别「像一道能验证的任务」。
_VERIFIABLE = re.compile(
    r"(?i)(pytest|npm\s+test|go\s+test|cargo\s+test|make\s+test|assert\b|expect\b|"
    r"exit\s+code|expected|验收|测试|通过条件|输出格式|返回值|退出码|报错信息)"
)
_TASK_HINT = re.compile(
    r"(?i)(实现|修复|重构|添加|改成|写成|写一个|排查|定位|设计|修复|implement|fix|refactor|"
    r"add|write|create|debug|investigate|design)"
)
_CONTEXT_HINT = re.compile(r"(?i)(repo|file|path|command|test|config|仓库|文件|目录|命令|配置|接口)")


@dataclass(frozen=True)
class Segment:
    """按用户指令切成的一段任务；text 已经脱敏。"""

    index: int
    start_turn: int
    end_turn: int
    text: str
    rule_score: float
    signals: dict[str, bool] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        """日志/列表用：不回显正文。"""
        return {
            "index": self.index,
            "turns": [self.start_turn, self.end_turn],
            "chars": len(self.text),
            "rule_score": round(self.rule_score, 2),
            "signals": dict(self.signals),
        }


def segment_turns(
    turns: list[NormalizedTurn],
    *,
    min_chars: int = 300,
    max_chars: int = 12000,
) -> list[Segment]:
    """每遇到一条新的用户指令就开一段，后面助手的回答并进这一段。

    这里用的是「像是新任务」的本地规则，不是模型判断。短到只有「继续」「好的」
    的追问会并入上一段，免得把一件事切碎。
    """
    segments: list[Segment] = []
    current_user: NormalizedTurn | None = None
    current_parts: list[str] = []
    current_start = 0
    current_end = 0
    followup = re.compile(r"^(继续|好的|嗯|ok|yes|go on|continue)[。！!．.\s]*$", re.IGNORECASE)

    for turn in turns:
        starts_new = turn.role == "user" and not followup.match(turn.text.strip())
        if starts_new and current_user is not None:
            segments.append(_build_segment(len(segments), current_start, current_end, current_parts))
            current_parts = []
        if turn.role == "user" and starts_new:
            current_user = turn
            current_start = turn.index
        if current_user is None:
            # 会话以助手开头（很少见），也不要丢掉这段。
            current_user = turn
            current_start = turn.index
        current_end = turn.index + 1
        label = "用户" if turn.role == "user" else "助手"
        tool_note = f"[工具调用: {', '.join(turn.tool_calls)}]" if turn.tool_calls else ""
        current_parts.append(f"{label}:\n{turn.text}\n{tool_note}".strip())
    if current_user is not None and current_parts:
        segments.append(_build_segment(len(segments), current_start, current_end, current_parts))

    scored: list[Segment] = []
    for seg in segments:
        text = seg.text[:max_chars]
        verifiable = bool(_VERIFIABLE.search(text))
        self_contained = bool(_TASK_HINT.search(text) and _CONTEXT_HINT.search(text))
        size_ok = min_chars <= len(text) <= max_chars
        signals = {
            "verifiable": verifiable,
            "self_contained": self_contained,
            "size_ok": size_ok,
        }
        score = 2.0 * verifiable + 1.5 * self_contained + 1.0 * size_ok
        scored.append(
            Segment(
                index=seg.index,
                start_turn=seg.start_turn,
                end_turn=seg.end_turn,
                text=text,
                rule_score=score,
                signals=signals,
            )
        )
    return scored


def _build_segment(index: int, start: int, end: int, parts: list[str]) -> Segment:
    """把攒下来的几轮拼成一段（这里还没有打分）。"""
    return Segment(index=index, start_turn=start, end_turn=end, text="\n\n".join(parts).strip(), rule_score=0.0)


def rank_segments(segments: list[Segment], limit: int = 12) -> list[Segment]:
    """按本地信号分排序，取前 N 段；N 建议落在 10–20。"""
    ranked = sorted(
        segments,
        key=lambda s: (s.rule_score, min(len(s.text), 12000) / 12000, -s.index),
        reverse=True,
    )
    return ranked[: max(1, limit)]


# 第三层：只让本机模型给前 10–20 段打分、改写。
_MIN_QUESTION_CHARS = 8000
_MAX_QUESTION_CHARS = 12000
_TARGET_CHARS = 10000


@dataclass(frozen=True)
class MinedCandidate:
    """一道候选题；instruction 只有通过长度检查才会出现在这里。"""

    segment_index: int
    start_turn: int
    end_turn: int
    title: str
    instruction: str
    model_score: float
    rule_score: float
    reason: str
    provenance: dict[str, str]
    redactions: dict[str, int] = field(default_factory=dict)

    @property
    def score(self) -> float:
        """最终排序分：模型分为主，本地信号做小幅修正。"""
        return round(self.model_score + min(1.0, self.rule_score / 8), 2)

    def public_dict(self) -> dict[str, Any]:
        """给人看的列表字段，故意不含 instruction。"""
        return {
            "segment": self.segment_index,
            "turns": [self.start_turn, self.end_turn],
            "title": self.title,
            "score": self.score,
            "model_score": self.model_score,
            "rule_score": self.rule_score,
            "chars": len(self.instruction),
            "reason": self.reason,
            "redactions": dict(self.redactions),
        }

    def draft_dict(self) -> dict[str, Any]:
        """写入 private/ 草稿文件的完整版本（含脱敏后的题面）。"""
        return {
            **self.public_dict(),
            "instruction": self.instruction,
            "provenance": dict(self.provenance),
        }


@dataclass
class MiningReport:
    """本轮挖题的统计；不含任何正文。"""

    segments_seen: int = 0
    model_alias: str = ""
    redactions: dict[str, int] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mine_prompt(segment: Segment, *, retry_chars: int | None = None) -> str:
    """把脱敏后的任务段交给本机模型，要求输出 JSON 和指定长度。"""
    retry = ""
    if retry_chars is not None:
        retry = (
            f"\n上一次只写了 {retry_chars} 字，长度不合格。这次必须写到 "
            f"{_MIN_QUESTION_CHARS}-{_MAX_QUESTION_CHARS} 字之间。"
        )
    return f"""你是 BenchMine 的出题助手。下面是一段本机 Agent 对话（已脱敏），
请把它改写成一道能人工复核的中文测评题。{retry}

要求：
1. `instruction` 必须是 {_MIN_QUESTION_CHARS}-{_MAX_QUESTION_CHARS} 个字（中文字符计数），
   内容自包含：说清背景、目标、约束、验收方式，但不泄露项目名、人名、密钥和本机路径。
2. 只能用通用说法替换真实细节；不要照抄对话，不要写「见上文」。
3. 给这段素材打分：0-10 分，衡量它是否适合作为测评题。
4. 只输出一个 JSON 对象，不要代码块，字段：
   {{"score": 数字, "title": "20字以内标题", "reason": "100字以内理由", "instruction": "长题面"}}

任务段（第 {segment.index} 段，第 {segment.start_turn}-{segment.end_turn} 轮）：
\"\"\"
{segment.text[:12000]}
\"\"\"
"""


def _extract_json_object(text: str) -> dict[str, Any]:
    """容忍模型套 ```json 或前后废话，只要能找到一个对象。"""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError("模型没有输出 JSON 对象")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("模型输出的不是 JSON 对象")
    return data


ModelCaller = Callable[..., Any]


def mine_candidates(
    segments: list[Segment],
    task_model: ModelConfig,
    ref: SessionRef,
    *,
    call_fn: ModelCaller | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[list[MinedCandidate], MiningReport]:
    """让本机模型逐段打分改写；任何云端地址都会被 assert_source_allowed 拒绝。"""
    cfg = dict((config or {}).get("session_import") or {})
    # 素材来自真实对话，明确标成敏感；这一句会挡住云端模型。
    source = DraftSource(kind="from_chat", text="", label=f"会话 {ref.source}:{ref.session_id}", sensitive=True)
    assert_source_allowed(source, task_model)
    caller = call_fn or call_chat_completion
    report = MiningReport(segments_seen=len(segments), model_alias=task_model.alias)
    candidates: list[MinedCandidate] = []
    max_tokens = min(24000, max(4096, int(task_model.max_tokens)))
    if max_tokens < 8000:
        # 不直接拒绝：小模型也可能写得出来，只是失败率更高，记在报告里给人看。
        report.dropped["model-token-budget-low"] = report.dropped.get("model-token-budget-low", 0) + 1

    for segment in segments:
        safe_text, redactions = redact_text(segment.text)
        safe_segment = Segment(
            index=segment.index,
            start_turn=segment.start_turn,
            end_turn=segment.end_turn,
            text=safe_text,
            rule_score=segment.rule_score,
            signals=dict(segment.signals),
        )
        for key, value in redactions.counts.items():
            report.redactions[key] = report.redactions.get(key, 0) + value

        payload: dict[str, Any] | None = None
        for attempt in range(2):
            prompt = _mine_prompt(
                safe_segment,
                retry_chars=len(payload.get("instruction", "")) if payload else None,
            )
            result = caller(
                task_model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                timeout_sec=300,
            )
            try:
                payload = _extract_json_object(getattr(result, "content", str(result)))
            except (ValueError, json.JSONDecodeError) as exc:
                report.dropped["model-invalid-json"] = report.dropped.get("model-invalid-json", 0) + 1
                break
            raw_instruction = str(payload.get("instruction") or "")
            chars = len(raw_instruction)
            if _MIN_QUESTION_CHARS <= chars <= _MAX_QUESTION_CHARS:
                break
        if payload is None:
            continue
        # 模型也可能把对话里的密钥照抄出来：落盘和给人看之前再脱敏一次。
        instruction, output_redactions = redact_text(str(payload.get("instruction") or ""))
        for key, value in output_redactions.counts.items():
            report.redactions[key] = report.redactions.get(key, 0) + value
        chars = len(instruction)
        if not (_MIN_QUESTION_CHARS <= chars <= _MAX_QUESTION_CHARS):
            report.dropped["length-out-of-range"] = report.dropped.get("length-out-of-range", 0) + 1
            continue
        candidate_redactions = dict(redactions.counts)
        for key, value in output_redactions.counts.items():
            candidate_redactions[key] = candidate_redactions.get(key, 0) + value
        try:
            model_score = float(payload.get("score", 0))
        except (TypeError, ValueError):
            model_score = 0.0
        model_score = max(0.0, min(10.0, model_score))
        title, _ = redact_text(str(payload.get("title") or f"候选 {segment.index}")[:60])
        reason, _ = redact_text(str(payload.get("reason") or "")[:200])
        candidates.append(
            MinedCandidate(
                segment_index=segment.index,
                start_turn=segment.start_turn,
                end_turn=segment.end_turn,
                title=title or f"候选 {segment.index}",
                instruction=instruction,
                model_score=model_score,
                rule_score=segment.rule_score,
                reason=reason,
                provenance={
                    "source": ref.source,
                    "session_id": ref.session_id,
                    "turns": f"{segment.start_turn}-{segment.end_turn}",
                },
                redactions=candidate_redactions,
            )
        )
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates, report


def render_candidate_list(candidates: list[MinedCandidate]) -> str:
    """只列元信息；真正的题面在 private 草稿文件里人工看。"""
    if not candidates:
        return "没有通过长度检查的候选题；可以提高本地信号门槛或换个会话再试。"
    lines = ["候选题列表（只显示元信息，题面请在草稿文件里人工复核）："]
    for position, item in enumerate(candidates, start=1):
        info = item.public_dict()
        lines.append(
            f"  {position:2d}. 得分={info['score']:.2f} 模型={info['model_score']:.1f} "
            f"规则={info['rule_score']:.1f} 字数={info['chars']} "
            f"段={info['segment']} 轮次={info['turns'][0]}-{info['turns'][1]} {info['title']}"
        )
    return "\n".join(lines)


def write_candidate_drafts(
    root: Path,
    ref: SessionRef,
    candidates: list[MinedCandidate],
    report: MiningReport,
    *,
    run_id: str | None = None,
) -> Path:
    """把候选题写到 private/session-import/，文件权限 0600。"""
    stamp = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_session = re.sub(r"[^A-Za-z0-9_-]+", "-", ref.session_id)[:24]
    private_root = root / "private"
    import_root = private_root / "session-import"
    dest = import_root / f"{stamp}-{ref.source}-{safe_session}"
    for directory in (private_root, import_root, dest):
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(directory, 0o700)
        except OSError:
            pass

    summary = {
        "source": ref.source,
        "session_id": ref.session_id,
        "model": report.model_alias,
        "candidates": [item.public_dict() for item in candidates],
        "report": report.to_public_dict(),
        "note": "草稿需人工复核；未确认前不要挪进正式题库。",
    }
    _write_private_json(dest / "summary.json", summary)
    _write_private_json(
        dest / "candidates.json",
        {"candidates": [item.draft_dict() for item in candidates]},
    )
    for position, item in enumerate(candidates, start=1):
        path = dest / f"candidate-{position:02d}.md"
        body = (
            f"# {item.title}\n\n"
            f"- 得分：{item.score:.2f}（模型 {item.model_score:.1f} / 规则 {item.rule_score:.1f}）\n"
            f"- 字数：{len(item.instruction)}\n"
            f"- 溯源：{item.provenance['source']}:{item.provenance['session_id']} "
            f"轮次 {item.provenance['turns']}\n"
            f"- 脱敏计数：{item.redactions or '无'}\n\n"
            "## 题面（草稿，需人工复核）\n\n"
            f"{item.instruction}\n"
        )
        _write_private_text(path, body)
    return dest


def _write_private_json(path: Path, data: Any) -> None:
    """写 JSON 草稿，写完立刻收窄权限。"""
    _write_private_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _write_private_text(path: Path, text: str) -> None:
    """用 0600 直接创建草稿文件，不留一段「先 0644 再改权限」的窗口。"""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        handle = os.fdopen(fd, "w", encoding="utf-8")
        fd = -1  # fdopen 已经接管，后面不要再 close 一次
        with handle:
            handle.write(text)
    finally:
        if fd >= 0:
            os.close(fd)
