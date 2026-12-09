"""`benchmine add`：把一件真实工作变成一道能自动判分的题。

为什么要这个模块（给不懂代码的人看）：
公开基准（GPQA、IFEval……）测的是别人的题，测不出「这个模型干我的活行不行」。
设计稿第 7 节第三期要求有个 `add` 命令：你口述一件事，或者从过去的 PR、对话记录里挑一件事，
引擎自动帮你写出题面、评分规则和检查程序，先让参考模型试做一遍，你点头之后才入库。

三条硬规矩：
  1. 新题默认写进 `private/`（已被 .gitignore 排除，不会进开源仓库）；
     想开源某道题时自己手动挪到 `examples/`。
  2. **从 PR 和对话记录挖题时只用本机模型**：这类素材里有真实项目名、人名和内部细节，
     绝不能发给云端。本模块会检查模型地址是不是本机（127.0.0.1 / localhost），
     不是本机就直接拒绝处理这类素材。
  3. 生成的是草稿，必须大巫点头才落盘（`--yes` 可以跳过提问，但草稿仍然写在 private/ 里）。

数据流向：
  口述描述 / PR 差异 / 对话记录
  -> 本机模型改写成题目草稿（题面 + 判分标准 + 检查规则）
  -> 写成对应题型的文件（YAML / task.toml + instruction.md + tests/）
  -> 参考模型试做一遍，把结果和判分打印给人看
  -> 人点头 -> 文件留在 private/ 下，之后 compare / quick 就能用到
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from benchmine.client import ModelConfig, call_chat_completion
from benchmine.net import is_local_url

logger = logging.getLogger(__name__)


# ==============================================================================
# 题型：每种题写到哪、长什么样
# ==============================================================================


@dataclass(frozen=True)
class TaskType:
    """一种自建题的落盘位置和格式说明。"""

    key: str
    display_name: str
    # 默认写到 private/ 下的哪个位置
    private_path: str
    # 题目文件格式：yaml_tasks（一个 tasks.yaml 列表）/ harbor_dir（改代码那种目录）/ music_dir
    format: str
    hint: str


TASK_TYPES: dict[str, TaskType] = {
    "coding": TaskType(
        key="coding",
        display_name="改代码题",
        private_path="private/coding",
        format="harbor_dir",
        hint="需要一个真实仓库和它自带的验收测试；题面只写需求，测试判分时才注入",
    ),
    "instruction_following": TaskType(
        key="instruction_following",
        display_name="指令遵循题",
        private_path="private/instruction_following",
        format="yaml_tasks",
        hint="程序判分：行数、字数、JSON 字段、禁用词、表格等，全部能自动校验",
    ),
    "zh_report": TaskType(
        key="zh_report",
        display_name="中文汇报题",
        private_path="private/zh_report",
        format="yaml_tasks",
        hint="评委判分：写清楚答案要点（key_points）和硬性通过规则（pass_rules）",
    ),
    "translation": TaskType(
        key="translation",
        display_name="中英互译题",
        private_path="private/translation",
        format="yaml_tasks",
        hint="评委判分：术语、数字、代号都不能丢，写成要点和通过规则",
    ),
    "music": TaskType(
        key="music",
        display_name="写曲谱题",
        private_path="private/music",
        format="music_dir",
        hint="程序判分：速度、拍号、必须有哪些声部、段落小节数、音符密度、音域",
    ),
}

DEFAULT_TASK_TYPE = "instruction_following"

# 挖题素材只能给本机模型处理的门槛（设计稿：从对话和 PR 挖题一律只走本地千问 4）
LOCAL_ONLY_SOURCES = ("from_repo", "from_chat")


# ==============================================================================
# 素材来源：口述、PR、对话记录
# ==============================================================================


@dataclass
class DraftSource:
    """一道题的原始素材。"""

    kind: str  # describe / from_repo / from_chat
    text: str
    label: str = ""
    # 是否属于「只能本机处理」的敏感素材
    sensitive: bool = False


def source_from_description(description: str) -> DraftSource:
    """口述素材：大巫直接用一句话说清这件事。"""
    return DraftSource(kind="describe", text=description.strip(), label="口述", sensitive=False)


def source_from_repo(repo_path: str, pr_ref: str) -> DraftSource:
    """从本机 git 仓库的某个 PR / 提交里取素材（只在本机读，不联网）。

    取的是提交说明 + 改动过的文件名 + 差异摘要，绝不把整个仓库内容发出去。
    """
    repo = Path(repo_path).expanduser()
    if not (repo / ".git").exists():
        raise FileNotFoundError(f"{repo} 看起来不是一个 git 仓库（找不到 .git）")

    # 先按 PR 号找（refs/pull/N/head 需要先 fetch），找不到就当普通提交处理
    cmd_candidates = [
        ["git", "-C", str(repo), "show", "--stat", "--format=%H%n%s%n%b", pr_ref],
        ["git", "-C", str(repo), "show", "--stat", "--format=%H%n%s%n%b", f"origin/{pr_ref}"],
    ]
    last_err = ""
    for cmd in cmd_candidates:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and proc.stdout.strip():
            return DraftSource(
                kind="from_repo",
                text=proc.stdout.strip()[:12000],
                label=f"PR/提交 {pr_ref}",
                sensitive=True,
            )
        last_err = proc.stderr.strip()[:300]
    raise RuntimeError(f"在 {repo} 里找不到 {pr_ref}（{last_err or 'git 没有返回内容'}）")


def source_from_chat(path: str) -> DraftSource:
    """从本机的对话记录文件（jsonl / md / txt）里取素材。"""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到对话记录文件: {file_path}")
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return DraftSource(
        kind="from_chat",
        text=text[:12000],
        label=f"对话记录 {file_path.name}",
        sensitive=True,
    )


def assert_source_allowed(source: DraftSource, task_model: ModelConfig) -> None:
    """挖题素材必须只交给本机模型处理；云端模型一律拒绝。"""
    if not source.sensitive:
        return
    if not is_local_url(task_model.base_url):
        raise PermissionError(
            f"{source.label} 属于敏感素材（真实项目内容），只能用本机模型改写；"
            f"但当前出题模型 {task_model.alias} 的地址是 {task_model.base_url}（云端）。\n"
            "请在 private/models.yaml 里把 add.task_model 指到本机模型（127.0.0.1）。"
        )


# ==============================================================================
# 让本机模型把素材改写成题目草稿
# ==============================================================================

_DRAFT_INSTRUCTION = """你要把一件真实工作改写成一道能自动判分的测评题。

题型：{type_name}
判分方式提示：{hint}

素材来源：{source_label}
素材内容：
\"\"\"
{source_text}
\"\"\"

请只输出一个 JSON 对象（不要代码块、不要解释），字段如下：
{{
  "id": "题号，大写英文加数字，例如 A21",
  "title": "短标题（10 字以内）",
  "instruction": "给模型看的题面，要说清楚要求和约束，不要泄露实现与测试",
  "system_prompt": "可选，给模型的系统提示；不需要就写空字符串",
  "grade": "程序判分方式，从 number/exact/contains/regex/checks 里选一个；不确定就选 checks",
  "expected": "grade 为 number/exact 时填答案，否则填空字符串",
  "expected_contains": ["grade 为 contains 时必须出现的词"],
  "checks": {{"checks 判法需要的字段；不需要就填 {{}}"}},
  "key_points": ["评委判分时要覆盖的要点；程序判分就填空列表"],
  "pass_rules": ["评委判分的硬性规则；程序判分就填空列表"],
  "rules": {{"写曲谱题才用的乐理约束；其他题型填空字典"}}
}}

要求：
- 题面必须能被程序或评委明确判对错，别写「写得越好越高分」这种没法判的要求。
- 素材里的项目名、人名、密钥、内部地址一律换成通用占位说法，不要照抄。
- 只输出 JSON。"""


@dataclass
class TaskDraft:
    """一道题的草稿：素材 + 模型改写出来的题目 + 试做结果。"""

    task_type: TaskType
    source: DraftSource
    spec: dict[str, Any]
    trial: dict[str, Any] = field(default_factory=dict)
    approved: bool = False
    written_paths: list[Path] = field(default_factory=list)


def _clean_json_text(text: str) -> str:
    """去掉模型可能加的 ```json 包裹，只留下 JSON 本体。"""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text.strip()


def draft_task(
    task_type: TaskType,
    source: DraftSource,
    task_model: ModelConfig,
) -> TaskDraft:
    """让出题模型把素材改写成题目草稿（返回还没落盘的 TaskDraft）。"""
    assert_source_allowed(source, task_model)
    prompt = _DRAFT_INSTRUCTION.format(
        type_name=task_type.display_name,
        hint=task_type.hint,
        source_label=source.label,
        source_text=source.text,
    )
    result = call_chat_completion(
        task_model,
        [{"role": "user", "content": prompt}],
        max_tokens=4096,
        temperature=0.0,
        timeout_sec=300,
    )
    try:
        spec = json_loads_object(result.content)
    except ValueError as exc:
        raise ValueError(f"出题模型没给出合法 JSON：{exc}\n原始输出前 300 字：{result.content[:300]}") from exc
    return TaskDraft(task_type=task_type, source=source, spec=spec)


def json_loads_object(text: str) -> dict[str, Any]:
    """把模型输出解析成字典（容忍 ```json 包裹和前后多余文字）。"""
    import json

    data = json.loads(_clean_json_text(text))
    if not isinstance(data, dict):
        raise ValueError("模型输出的不是 JSON 对象")
    return data


# ==============================================================================
# 落盘：按题型写成对应格式
# ==============================================================================


def slugify(text: str, fallback: str = "task") -> str:
    """把标题变成安全的目录名/文件名（中文保留，空白换成连字符）。"""
    cleaned = re.sub(r"[\\/:*?\"<>|\s]+", "-", str(text).strip()).strip("-")
    return cleaned or fallback


def write_draft(draft: TaskDraft, root: Path, *, dest: str = "") -> list[Path]:
    """把草稿写成文件，返回写出来的路径列表。

    dest 为空时写到 private/ 下的题型目录；给了 dest（例如 examples）就写到那里。
    """
    spec = draft.spec
    task_id = str(spec.get("id") or "NEW01").strip()
    title = str(spec.get("title") or task_id).strip()

    if draft.task_type.format == "yaml_tasks":
        target_dir = root / (dest or draft.task_type.private_path)
        target_dir.mkdir(parents=True, exist_ok=True)
        tasks_file = target_dir / "tasks.yaml"
        entry: dict[str, Any] = {
            "id": task_id,
            "title": title,
            "prompt": str(spec.get("instruction") or "").strip(),
        }
        if str(spec.get("system_prompt") or "").strip():
            entry["system_prompt"] = str(spec["system_prompt"]).strip()
        if spec.get("grade"):
            entry["grade"] = str(spec["grade"])
        if spec.get("expected"):
            entry["expected"] = spec["expected"]
        if spec.get("expected_contains"):
            entry["expected_contains"] = list(spec["expected_contains"])
        if spec.get("expected_any_of"):
            entry["expected_any_of"] = list(spec["expected_any_of"])
        if spec.get("checks"):
            entry["checks"] = dict(spec["checks"])
        if spec.get("key_points"):
            entry["key_points"] = list(spec["key_points"])
        if spec.get("pass_rules"):
            entry["pass_rules"] = list(spec["pass_rules"])
        # 写了要点/通过规则就是评委判分：把模型可能乱填的 grade: checks 去掉，免得分两头都说
        if entry.get("key_points") and str(entry.get("grade") or "") in {"", "checks"}:
            entry.pop("grade", None)

        existing: list[Any] = []
        if tasks_file.is_file():
            loaded = yaml.safe_load(tasks_file.read_text(encoding="utf-8")) or {}
            existing = list(loaded.get("tasks") or [])
        # 同题号覆盖，避免同一道题被写两遍
        existing = [t for t in existing if str((t or {}).get("id")) != task_id]
        existing.append(entry)
        tasks_file.write_text(
            yaml.safe_dump({"tasks": existing}, allow_unicode=True, sort_keys=False, width=100),
            encoding="utf-8",
        )
        return [tasks_file]

    if draft.task_type.format == "harbor_dir":
        target_dir = root / (dest or draft.task_type.private_path) / slugify(title, task_id)
        (target_dir / "tests").mkdir(parents=True, exist_ok=True)
        (target_dir / "instruction.md").write_text(str(spec.get("instruction") or "").strip() + "\n", encoding="utf-8")
        # task.toml 里 repo_path / base_commit / test_cmd 必须人工补（引擎猜不出来）
        (target_dir / "task.toml").write_text(
            "\n".join(
                [
                    "# 这份 task.toml 是 benchmine add 生成的草稿，标了 TODO 的三项必须自己填对，",
                    "# 填错就跑不了这道题。填完再跑 benchmine compare 才会用到它。",
                    f'id = "{task_id}"',
                    f'title = "{title}"',
                    'repo_path = "TODO-本机仓库绝对路径"',
                    'base_commit = "TODO-改动前的提交号"',
                    'test_cmd = "TODO-验收测试命令"',
                    "timeout_sec = 240",
                    "",
                    "[[test_files]]",
                    'src = "tests/TODO.py"',
                    'dst = "tests/TODO.py"',
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return [target_dir / "task.toml", target_dir / "instruction.md"]

    if draft.task_type.format == "music_dir":
        target_dir = root / (dest or draft.task_type.private_path) / slugify(title, task_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        rules = dict(spec.get("rules") or {})
        (target_dir / "task.yaml").write_text(
            yaml.safe_dump(
                {"id": task_id, "title": title, "rules": rules},
                allow_unicode=True,
                sort_keys=False,
                width=100,
            ),
            encoding="utf-8",
        )
        (target_dir / "instruction.md").write_text(str(spec.get("instruction") or "").strip() + "\n", encoding="utf-8")
        return [target_dir / "task.yaml", target_dir / "instruction.md"]

    raise ValueError(f"不认识的题型格式: {draft.task_type.format}")


# ==============================================================================
# 参考模型试做：让草稿题先被做一遍，人看着结果再决定收不收
# ==============================================================================


def trial_run(draft: TaskDraft, trial_model: ModelConfig) -> dict[str, Any]:
    """让参考模型把这道题做一遍，返回它的回答与程序判分结果。

    只做「程序能判」的部分（对答案 / 关键词 / 正则 / 格式检查）；
    要靠评委的题（中文汇报、翻译）这里只打印回答，判分交给正式跑的时候。
    """
    from benchmine.if_runner import evaluate_if_response

    spec = draft.spec
    messages: list[dict[str, str]] = []
    system_prompt = str(spec.get("system_prompt") or "").strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": str(spec.get("instruction") or "")})

    result = call_chat_completion(trial_model, messages, max_tokens=4096, temperature=0.0, timeout_sec=300)
    checks = dict(spec.get("checks") or {})
    outcome: dict[str, Any] = {
        "model": trial_model.alias,
        "answer_preview": result.content[:600],
        "elapsed_sec": round(result.elapsed_sec, 3),
        "graded": False,
        "passed": None,
        "detail": "",
    }

    grade = str(spec.get("grade") or "").strip()
    if checks:
        ok, failures = evaluate_if_response(result.content, checks)
        outcome.update(graded=True, passed=ok, detail="；".join(failures) or "格式校验全过")
    elif grade in {"", "checks"}:
        outcome["detail"] = "这道题要靠评委判分，试做只给你看回答"
    else:
        from benchmine.quick import grade_anchor

        ok, detail = grade_anchor(dict(spec), result.content)
        outcome.update(graded=True, passed=ok, detail=detail)
    return outcome


def render_draft(draft: TaskDraft, trial: dict[str, Any] | None = None) -> str:
    """把草稿渲染成大巫能直接过目的一段文字。"""
    spec = draft.spec
    lines = [
        f"题型     {draft.task_type.display_name}",
        f"素材     {draft.source.label}",
        f"题号     {spec.get('id', '-')}",
        f"标题     {spec.get('title', '-')}",
        "题面     " + str(spec.get("instruction", "")).strip().replace("\n", "\n         "),
    ]
    if spec.get("key_points"):
        lines.append(
            f"判分     评委（要点 {len(list(spec['key_points']))} 条，硬性规则 {len(list(spec['pass_rules'] or []))} 条）"
        )
    elif spec.get("grade"):
        lines.append(f"判分     程序（{spec['grade']}）")
    elif spec.get("checks"):
        lines.append(f"判分     程序（格式检查：{list(dict(spec.get('checks') or {}).keys())}）")
    else:
        lines.append("判分     还没写清楚，需要人工补")
    if trial is not None:
        mark = {True: "通过", False: "未通过", None: "未判"}[bool(trial["passed"]) if trial["passed"] is not None else None]
        lines.append(f"试做     {trial['model']}：{mark}（{trial['elapsed_sec']}s）{trial['detail']}")
        lines.append("回答摘要 " + str(trial["answer_preview"])[:200].replace("\n", " "))
    return "\n".join(lines)