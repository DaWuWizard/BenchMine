"""第三期（add 出题 / refresh 换题 / 题库版本号）的回归测试。

这些测试不需要联网、不需要真模型：模型调用都用假的替掉，只验证
「素材来源 → 草稿 → 落盘 → 试做」和「收集新题 → 筛区分度 → 去重 → 打版本号」这两条链路的逻辑。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmine import add_task, refresh
from benchmine.bench_version import current_version_label, load_version, next_version, question_fingerprint, stamp_version
from benchmine.config import ModelConfig
from benchmine.plan import CategoryPlan


# ==============================================================================
# 测试用的小工具
# ==============================================================================


class _FakeResponse:
    def __init__(self, content: str, elapsed_sec: float = 1.0):
        self.content = content
        self.elapsed_sec = elapsed_sec


def _model(alias: str = "qwen4", base_url: str = "http://127.0.0.1:3425/v1", **kw: Any) -> ModelConfig:
    defaults = dict(
        alias=alias,
        model="local-model",
        base_url=base_url,
        api_key_env="MAGPIE_API_KEY",
        vendor="local",
        display_name=alias,
    )
    defaults.update(kw)
    return ModelConfig(**defaults)


def _local_model() -> ModelConfig:
    return _model("qwen4", "http://127.0.0.1:3425/v1")


def _cloud_model() -> ModelConfig:
    return _model("hy4", "http://127.0.0.1:3425/v1")


def _write_project(tmp_path: Path) -> Path:
    root = tmp_path
    (root / "configs").mkdir(parents=True, exist_ok=True)
    return root


# ==============================================================================
# 素材来源：口述 / PR / 对话记录，以及「敏感素材只能给本机模型」
# ==============================================================================


def test_sensitive_sources_require_local_model():
    from_repo = add_task.source_from_description("随便说说")
    assert from_repo.sensitive is False

    chat = add_task.DraftSource(kind="from_chat", text="内部内容", label="对话记录 x.jsonl", sensitive=True)
    add_task.assert_source_allowed(chat, _local_model())  # 本机模型放行

    with pytest.raises(PermissionError) as exc:
        add_task.assert_source_allowed(chat, _model(base_url="https://api.example.com/v1"))
    assert "本机模型" in str(exc.value)


def test_source_from_chat_reads_local_file(tmp_path: Path):
    log = tmp_path / "chat.jsonl"
    log.write_text("第一行\n第二行\n", encoding="utf-8")
    source = add_task.source_from_chat(str(log))
    assert source.sensitive is True
    assert "第一行" in source.text

    with pytest.raises(FileNotFoundError):
        add_task.source_from_chat(str(tmp_path / "nope.jsonl"))


def test_source_from_repo_rejects_non_git_dir(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        add_task.source_from_repo(str(tmp_path / "not-a-repo"), "1")


def test_source_from_repo_reads_commit_message(tmp_path: Path):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", "-C", str(repo)] + args, check=True, capture_output=True)
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "修复截断函数的边界问题"], check=True, capture_output=True)

    source = add_task.source_from_repo(str(repo), "HEAD")
    assert source.sensitive is True
    assert "截断" in source.text


# ==============================================================================
# 草稿生成与落盘
# ==============================================================================


def _fake_drafter(spec: dict[str, Any]):
    def _call(cfg: ModelConfig, messages: Any, **kw: Any) -> _FakeResponse:
        return _FakeResponse("```json\n" + json.dumps(spec, ensure_ascii=False) + "\n```")

    return _call


IF_SPEC = {
    "id": "A21",
    "title": "整理客户邮件",
    "instruction": "把来信整理成 JSON，字段 customer、order_id。",
    "system_prompt": "只输出 JSON。",
    "grade": "checks",
    "checks": {"json_object": {"required_keys": ["customer", "order_id"], "types": {"customer": "string"}}},
}


def test_draft_task_parses_model_json_and_writes_yaml(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(IF_SPEC))
    task_type = add_task.TASK_TYPES["instruction_following"]
    draft = add_task.draft_task(task_type, add_task.source_from_description("整理邮件"), _local_model())

    assert draft.spec["id"] == "A21"
    paths = add_task.write_draft(draft, tmp_path)
    assert paths[0].name == "tasks.yaml"
    data = yaml.safe_load(paths[0].read_text(encoding="utf-8"))
    entry = data["tasks"][0]
    assert entry["id"] == "A21"
    assert entry["system_prompt"] == "只输出 JSON。"
    assert entry["checks"]["json_object"]["required_keys"] == ["customer", "order_id"]
    # 默认写到 private/ 下，不会进开源仓库
    assert "private/instruction_following" in str(paths[0])


def test_write_draft_appends_without_duplicating_same_id(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(IF_SPEC))
    task_type = add_task.TASK_TYPES["instruction_following"]
    source = add_task.source_from_description("整理邮件")
    first = add_task.draft_task(task_type, source, _local_model())
    path = add_task.write_draft(first, tmp_path)[0]

    second_spec = dict(IF_SPEC, instruction="换个说法的题面")
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(second_spec))
    second = add_task.draft_task(task_type, source, _local_model())
    add_task.write_draft(second, tmp_path)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert len(data["tasks"]) == 1
    assert data["tasks"][0]["prompt"] == "换个说法的题面"


def test_write_draft_dest_can_target_examples(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(IF_SPEC))
    draft = add_task.draft_task(add_task.TASK_TYPES["instruction_following"], add_task.source_from_description("x"), _local_model())
    path = add_task.write_draft(draft, tmp_path, dest="examples/instruction_following")[0]
    assert "examples/instruction_following" in str(path)


def test_write_draft_harbor_dir_marks_todo_fields(tmp_path: Path, monkeypatch):
    spec = {
        "id": "C01",
        "title": "修 bug",
        "instruction": "实现 truncate 函数",
        "grade": "",
        "checks": {},
    }
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(spec))
    draft = add_task.draft_task(add_task.TASK_TYPES["coding"], add_task.source_from_description("x"), _local_model())
    paths = add_task.write_draft(draft, tmp_path)
    toml_text = paths[0].read_text(encoding="utf-8")
    assert "repo_path" in toml_text and "TODO" in toml_text
    assert "def truncate" not in paths[1].read_text(encoding="utf-8")
    assert "实现 truncate 函数" in paths[1].read_text(encoding="utf-8")


def test_write_draft_music_dir_writes_rules(tmp_path: Path, monkeypatch):
    spec = {"id": "M01", "title": "加贝斯", "instruction": "写曲谱", "rules": {"expected_tempo": 96}}
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(spec))
    draft = add_task.draft_task(add_task.TASK_TYPES["music"], add_task.source_from_description("x"), _local_model())
    paths = add_task.write_draft(draft, tmp_path)
    data = yaml.safe_load(paths[0].read_text(encoding="utf-8"))
    assert data["rules"]["expected_tempo"] == 96
    assert data["title"] == "加贝斯"


def test_draft_task_rejects_bad_json(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", lambda *a, **k: _FakeResponse("我不知道"))
    with pytest.raises(ValueError):
        add_task.draft_task(add_task.TASK_TYPES["instruction_following"], add_task.source_from_description("x"), _local_model())


def test_draft_task_refuses_cloud_model_for_mining(tmp_path: Path, monkeypatch):
    called = {"n": 0}

    def _boom(*a: Any, **k: Any):
        called["n"] += 1
        return _FakeResponse("{}")

    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _boom)
    chat = add_task.DraftSource(kind="from_chat", text="内部", label="对话", sensitive=True)
    with pytest.raises(PermissionError):
        add_task.draft_task(
            add_task.TASK_TYPES["instruction_following"],
            chat,
            _model(base_url="https://api.example.com/v1"),
        )
    assert called["n"] == 0  # 一次请求都没发出去


# ==============================================================================
# 试做：程序判分的题要给出通过/未通过，评委题只给回答
# ==============================================================================


def test_trial_run_grades_programmatic_task(monkeypatch):
    monkeypatch.setattr(
        "benchmine.add_task.call_chat_completion",
        lambda *a, **k: _FakeResponse('{"customer": "张三", "order_id": "A-1"}'),
    )
    draft = add_task.TaskDraft(
        task_type=add_task.TASK_TYPES["instruction_following"],
        source=add_task.source_from_description("x"),
        spec=IF_SPEC,
    )
    outcome = add_task.trial_run(draft, _local_model())
    assert outcome["graded"] is True
    assert outcome["passed"] is True


def test_trial_run_reports_failure_detail(monkeypatch):
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", lambda *a, **k: _FakeResponse("你好"))
    draft = add_task.TaskDraft(
        task_type=add_task.TASK_TYPES["instruction_following"],
        source=add_task.source_from_description("x"),
        spec=IF_SPEC,
    )
    outcome = add_task.trial_run(draft, _local_model())
    assert outcome["passed"] is False
    assert "JSON" in outcome["detail"]


def test_trial_run_says_judge_needed_for_subjective_task(monkeypatch):
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", lambda *a, **k: _FakeResponse("一段汇报"))
    draft = add_task.TaskDraft(
        task_type=add_task.TASK_TYPES["zh_report"],
        source=add_task.source_from_description("x"),
        spec={"id": "R01", "title": "汇报", "instruction": "写汇报", "key_points": ["要点"], "pass_rules": []},
    )
    outcome = add_task.trial_run(draft, _local_model())
    assert outcome["passed"] is None
    assert "评委" in outcome["detail"]


def test_render_draft_mentions_trial_and_grading():
    draft = add_task.TaskDraft(
        task_type=add_task.TASK_TYPES["instruction_following"],
        source=add_task.source_from_description("整理邮件"),
        spec=IF_SPEC,
    )
    text = add_task.render_draft(draft, {"model": "qwen4", "passed": True, "detail": "格式校验全过", "elapsed_sec": 1.2, "answer_preview": "ok"})
    assert "指令遵循题" in text
    assert "程序" in text
    assert "通过" in text


# ==============================================================================
# 题库版本号
# ==============================================================================


def _bench_cfg() -> dict[str, Any]:
    return {
        "public": {"gpqa_diamond": {"dataset": "x"}, "ifeval": {"dataset": "y"}},
        "tiers": {"default": {"limits": {"gpqa_diamond": 12}}},
        "personal": {"instruction_following_file": "private/instruction_following/tasks.yaml"},
    }


def test_version_stamped_first_time_then_unchanged(tmp_path: Path):
    cfg = _bench_cfg()
    first = stamp_version(tmp_path, cfg, note="初始")
    assert first["version"].endswith("-r1")
    assert load_version(tmp_path)["version"] == first["version"]

    again = stamp_version(tmp_path, cfg)
    assert again["version"] == first["version"]  # 题目没变就不动
    assert again["changed"] is False


def test_version_bumps_when_questions_change(tmp_path: Path):
    cfg = _bench_cfg()
    first = stamp_version(tmp_path, cfg)

    personal = tmp_path / "private/instruction_following"
    personal.mkdir(parents=True)
    (personal / "tasks.yaml").write_text(yaml.safe_dump({"tasks": [{"id": "A01", "prompt": "x"}]}), encoding="utf-8")

    bumped = stamp_version(tmp_path, cfg, note="加了题")
    assert bumped["changed"] is True
    assert bumped["version"] != first["version"]
    assert question_fingerprint(tmp_path, cfg) == bumped["fingerprint"]
    assert len(load_version(tmp_path)["history"]) >= 2


def test_next_version_rules():
    from datetime import datetime

    today = datetime.now().strftime("%Y.%m.%d")
    assert next_version("", True).startswith(today)          # 第一次打版本用今天
    assert next_version("2026.01.01-r1", False) == "2026.01.01-r1"  # 指纹没变就沿用
    assert next_version(f"{today}-r1", True) == f"{today}-r2"      # 同一天换题进位
    assert next_version("2026.01.01-r3", True) == f"{today}-r1"    # 过了新一天重新从 r1 开始


def test_current_version_label_when_missing(tmp_path: Path):
    assert "未打版本" in current_version_label(tmp_path)


def test_missing_version_file_is_tolerated(tmp_path: Path):
    path = tmp_path / "configs/bench_version.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(": : :", encoding="utf-8")  # 坏文件
    assert load_version(tmp_path)["version"] == ""


# ==============================================================================
# refresh：收集、筛区分度、去重
# ==============================================================================


def _candidate(prompt: str, expected: str = "42", source: str = "测试源") -> refresh.Candidate:
    return refresh.Candidate(
        category="livecodebench",
        prompt=prompt,
        answer=expected,
        grade="number",
        expected=expected,
        source=source,
    )


def test_refresh_config_defaults_and_overrides():
    cfg = refresh.refresh_config({"refresh": {"cloud_model": "hy4", "sources": [{"name": "x"}]}})
    assert cfg["local_model"] == "qwen4"
    assert cfg["cloud_model"] == "hy4"
    assert cfg["sources"] == [{"name": "x"}]


def test_download_only_source_writes_script_only(tmp_path: Path):
    plan = refresh.RefreshPlan()
    script = refresh.write_download_script(
        tmp_path,
        refresh.refresh_config(None),
        {"name": "LiveBench", "url": "https://example.com/lb.zip", "license": "见官方"},
    )
    assert script.name == "download_livebench.sh"
    assert script.exists()
    assert "curl" in script.read_text(encoding="utf-8")
    # 题目本身不入库：候选列表里不该出现任何题目
    assert plan.candidates == []
    assert not (tmp_path / "private/refresh/incoming").exists()


def test_trial_screen_keeps_only_discriminating_questions(tmp_path: Path, monkeypatch):
    """本机对、云端错（或反过来）才留；全对全错都扔掉。"""
    plan = refresh.RefreshPlan(
        candidates=[
            _candidate("题一", expected="2"),   # 本机答对、云端答错 -> 留
            _candidate("题二", expected="4"),   # 两个都对 -> 扔
            _candidate("题三", expected="6"),   # 两个都错 -> 扔
        ]
    )

    # 每个模型对哪几道题有答对，写在表里
    answers = {
        "qwen4": {"题一": "2", "题二": "4", "题三": "1"},
        "hy4": {"题一": "9", "题二": "4", "题三": "2"},
    }

    def _fake(cfg: ModelConfig, messages: Any, **kw: Any) -> _FakeResponse:
        prompt = messages[0]["content"]
        for key, value in answers[cfg.alias].items():
            if prompt.startswith(key):
                return _FakeResponse(f"答案 {value}")
        return _FakeResponse("不知道")

    monkeypatch.setattr("benchmine.refresh.call_chat_completion", _fake)
    out = refresh.trial_screen(plan, _local_model(), _cloud_model(), refresh.refresh_config(None))
    assert [c.prompt for c in out.kept] == ["题一"]
    assert len(out.dropped_all_right) == 1
    assert len(out.dropped_all_wrong) == 1
    assert out.dropped_env_error == []


def test_trial_screen_marks_env_errors_separately(tmp_path: Path, monkeypatch):
    plan = refresh.RefreshPlan(candidates=[_candidate("题一")])

    def _boom(cfg: ModelConfig, messages: Any, **kw: Any):
        raise TimeoutError("请求超时")

    monkeypatch.setattr("benchmine.refresh.call_chat_completion", _boom)
    out = refresh.trial_screen(plan, _local_model(), _cloud_model(), refresh.refresh_config(None))
    assert len(out.dropped_env_error) == 1
    assert out.kept == []


def test_trial_screen_without_cloud_model_notes_the_limit(tmp_path: Path, monkeypatch):
    plan = refresh.RefreshPlan(candidates=[_candidate("题一", expected="4"), _candidate("题二", expected="9")])
    monkeypatch.setattr("benchmine.refresh.call_chat_completion", lambda *a, **k: _FakeResponse("答案 4"))
    out = refresh.trial_screen(plan, _local_model(), None, refresh.refresh_config(None))
    assert any("云端模型" in n for n in out.notes)
    assert len(out.kept) == 1  # 只有一个模型时只留本机做对的那道
    assert len(out.dropped_all_wrong) == 1


def test_dedupe_drops_existing_and_repeated_questions(tmp_path: Path):
    personal = tmp_path / "private/instruction_following"
    personal.mkdir(parents=True)
    (personal / "tasks.yaml").write_text(
        yaml.safe_dump({"tasks": [{"id": "A01", "prompt": "把来信整理成 JSON"}]}),
        encoding="utf-8",
    )
    plan = refresh.RefreshPlan(
        kept=[
            _candidate("把来信整理成 JSON"),  # 和已有题目重复 -> 扔
            _candidate("把来信整理成  JSON"),  # 只是空白不同 -> 也算重复
            _candidate("全新的题面"),
        ]
    )
    out = refresh.dedupe(plan, tmp_path, {"personal": {"instruction_following_file": "private/instruction_following/tasks.yaml"}})
    assert [c.prompt for c in out.kept] == ["全新的题面"]
    assert len(out.dropped_duplicate) == 2


def test_write_incoming_groups_by_category(tmp_path: Path):
    plan = refresh.RefreshPlan(kept=[_candidate("题一"), _candidate("题二")])
    written = refresh.write_incoming(plan, tmp_path)
    assert written[0].name == "livecodebench.yaml"
    data = yaml.safe_load(written[0].read_text(encoding="utf-8"))
    assert len(data["tasks"]) == 2
    # 再写一次不会重复追加
    refresh.write_incoming(plan, tmp_path)
    data2 = yaml.safe_load(written[0].read_text(encoding="utf-8"))
    assert len(data2["tasks"]) == 2


def test_run_refresh_end_to_end_without_apply_leaves_files(tmp_path: Path, monkeypatch):
    answers = {"qwen4": {"新题一": "2", "新题二": "1"}, "hy4": {"新题一": "9", "新题二": "7"}}

    def _fake(cfg: ModelConfig, messages: Any, **kw: Any) -> _FakeResponse:
        prompt = messages[0]["content"]
        for key, value in answers[cfg.alias].items():
            if prompt.startswith(key):
                return _FakeResponse(f"答案 {value}")
        return _FakeResponse("不知道")

    monkeypatch.setattr("benchmine.refresh.call_chat_completion", _fake)
    monkeypatch.setattr(
        refresh,
        "_load_livecodebench",
        lambda window: ([_candidate("新题一", expected="2"), _candidate("新题二", expected="2")], ""),
    )

    models = {"qwen4": _local_model(), "hy4": _cloud_model()}
    bench_cfg = {
        "refresh": {
            "local_model": "qwen4",
            "cloud_model": "hy4",
            "max_candidates": 10,
            "sources": [{"name": "LCB", "kind": "local_dataset", "window_days": 90}],
        }
    }

    dry = refresh.run_refresh(tmp_path, bench_cfg, models, apply=False)
    assert len(dry.kept) == 1
    assert dry.written == []
    assert not (tmp_path / "private/refresh/incoming").exists()
    assert not (tmp_path / "configs/bench_version.yaml").exists()

    applied = refresh.run_refresh(tmp_path, bench_cfg, models, apply=True)
    assert applied.written and (tmp_path / "configs/bench_version.yaml").exists()
    assert applied.version["version"]


def test_run_refresh_reports_missing_local_model(tmp_path: Path):
    plan = refresh.run_refresh(tmp_path, {"refresh": {"local_model": "nope", "sources": []}}, {"qwen4": _local_model()}, apply=False)
    assert plan.candidates == []
    assert any("没找到本机出题模型" in n for n in plan.notes)


def test_render_refresh_plan_mentions_dry_run(tmp_path: Path):
    plan = refresh.RefreshPlan(candidates=[_candidate("题一")], kept=[_candidate("题一")], notes=["测试说明"])
    text = refresh.render_refresh_plan(plan, apply=False)
    assert "演练" in text
    assert "测试说明" in text
    assert json.loads(refresh.refresh_summary_json(plan))["kept"] == 1


# ==============================================================================
# CLI：add 与 refresh 的关键路径
# ==============================================================================


def _write_cli_project(tmp_path: Path) -> Path:
    root = _write_project(tmp_path)
    (root / "configs" / "benchmarks.yaml").write_text(
        yaml.safe_dump(
            {
                "runs_dir": "runs",
                "add": {"task_model": "qwen4"},
                "refresh": {"local_model": "qwen4", "cloud_model": "hy4", "max_candidates": 5, "sources": [{"name": "LCB", "kind": "local_dataset"}]},
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    (root / "configs" / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "judge": {"alias": "judge", "model": "hy4", "base_url": "http://127.0.0.1:3425/v1", "vendor": "tencent"},
                "models": {
                    "qwen4": {"alias": "qwen4", "model": "qwen", "base_url": "http://127.0.0.1:3425/v1", "vendor": "local"},
                    "hy4": {"alias": "hy4", "model": "hy", "base_url": "http://127.0.0.1:3425/v1", "vendor": "tencent"},
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    (root / "private").mkdir(parents=True, exist_ok=True)
    return root


def test_cli_add_writes_draft_with_yes(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_cli_project(tmp_path)
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(IF_SPEC))

    code = cli.main(
        [
            "--root",
            str(root),
            "add",
            "--type",
            "instruction_following",
            "--describe",
            "把客户邮件整理成 JSON",
            "-y",
            "--no-trial",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "已写入" in out
    assert (root / "private/instruction_following/tasks.yaml").is_file()


def test_cli_add_aborts_when_user_says_no(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_cli_project(tmp_path)
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(IF_SPEC))
    monkeypatch.setattr("builtins.input", lambda *a: "no")

    code = cli.main(["--root", str(root), "add", "--describe", "整理邮件", "--no-trial"])
    assert code == 1
    assert not (root / "private/instruction_following/tasks.yaml").exists()
    assert "已取消" in capsys.readouterr().err


def test_cli_add_runs_trial_and_shows_result(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_cli_project(tmp_path)
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(IF_SPEC))

    code = cli.main(["--root", str(root), "add", "--describe", "整理邮件", "-y"])
    assert code == 0
    out = capsys.readouterr().out
    assert "试做" in out


def test_cli_add_rejects_unknown_type(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_cli_project(tmp_path)
    code = cli.main(["--root", str(root), "add", "--type", "nonsense", "--describe", "x", "-y"])
    assert code == 2
    assert "不认识的题型" in capsys.readouterr().err


def test_cli_refresh_dry_run_then_apply(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_cli_project(tmp_path)
    answers = {"qwen4": {"新题一": "2", "新题二": "1"}, "hy4": {"新题一": "9", "新题二": "7"}}

    def _fake(cfg: ModelConfig, messages: Any, **kw: Any) -> _FakeResponse:
        prompt = messages[0]["content"]
        for key, value in answers[cfg.alias].items():
            if prompt.startswith(key):
                return _FakeResponse(f"答案 {value}")
        return _FakeResponse("不知道")

    monkeypatch.setattr("benchmine.refresh.call_chat_completion", _fake)
    monkeypatch.setattr(
        refresh,
        "_load_livecodebench",
        lambda window: ([_candidate("新题一", expected="2"), _candidate("新题二", expected="2")], ""),
    )

    assert cli.main(["--root", str(root), "refresh"]) == 0
    out = capsys.readouterr().out
    assert "演练" in out
    assert not (root / "configs/bench_version.yaml").exists()

    assert cli.main(["--root", str(root), "refresh", "--apply"]) == 0
    out = capsys.readouterr().out
    assert "题库版本号" in out
    assert (root / "configs/bench_version.yaml").exists()


def test_cli_refresh_stamp_only(tmp_path: Path, monkeypatch, capsys):
    from benchmine import cli

    root = _write_cli_project(tmp_path)
    assert cli.main(["--root", str(root), "refresh", "--stamp", "--note", "第一次"]) == 0
    out = capsys.readouterr().out
    assert "题库版本号" in out
    assert load_version(root)["version"]


def test_cli_history_shows_bench_version(tmp_path: Path, monkeypatch, capsys):
    """成绩单里要带题库版本号，历史库也能看到这次用的是哪一版题。"""
    from benchmine import cli

    root = _write_cli_project(tmp_path)
    stamp_version(root, {"public": {}, "personal": {}}, note="测试")
    version = load_version(root)["version"]

    run_data = {
        "model_alias": "qwen4",
        "model_display_name": "qwen4",
        "model_id": "m",
        "vendor": "local",
        "tier": "default",
        "purpose": "coding",
        "bench_version": version,
        "started_at": "2026-12-09T10:00:00",
        "finished_at": "2026-12-09T10:30:00",
        "total_elapsed_sec": 60.0,
        "overall_score": 0.5,
        "skipped_categories": [],
        "categories": [],
    }
    from benchmine.compare_runner import record_run_history
    from benchmine.history import HistoryStore, default_db_path

    bench_cfg = {"runs_dir": "runs"}
    with HistoryStore(default_db_path(root, bench_cfg)) as store:
        record_run_history(run_data, root=root, bench_cfg=bench_cfg, store=store)
        stored = store.latest_run("qwen4")
    assert stored is not None
    assert stored.get("bench_version") == version

# ==============================================================================
# add 生成的草稿题不能被当成 0 分算进成绩
# ==============================================================================


def test_unfinished_coding_draft_is_skipped_not_scored_zero(tmp_path: Path):
    """add 刚生成的改代码题还是草稿（task.toml 里有 TODO），这时不能算 0 分误导人。"""
    from benchmine.compare_runner import missing_personal_source, unfinished_coding_tasks
    from benchmine.plan import build_plan
    from benchmine.profile import UserProfile

    coding = tmp_path / "private/coding/draft-task"
    coding.mkdir(parents=True)
    (coding / "task.toml").write_text(
        'id = "C01"\nrepo_path = "TODO-本机仓库绝对路径"\nbase_commit = "TODO"\ntest_cmd = "TODO"\n',
        encoding="utf-8",
    )
    (coding / "instruction.md").write_text("实现某函数\n", encoding="utf-8")

    bench_cfg = {"personal": {"coding_dir": "private/coding"}, "public": {}}
    assert unfinished_coding_tasks(tmp_path / "private/coding") == ["draft-task"]
    reason = missing_personal_source(tmp_path, bench_cfg, "coding")
    assert reason is not None and "草稿" in reason

    # 填完之后就该能跑
    (coding / "task.toml").write_text(
        'id = "C01"\nrepo_path = "/tmp/repo"\nbase_commit = "abc"\ntest_cmd = "pytest"\n',
        encoding="utf-8",
    )
    assert missing_personal_source(tmp_path, bench_cfg, "coding") is None


def test_refresh_reports_why_there_are_no_new_questions(tmp_path: Path, monkeypatch):
    """拉不到数据集时要说清原因，不能只说「取到 0 道」。"""
    monkeypatch.setattr(refresh, "_load_livecodebench", lambda window: ([], "LiveCodeBench 数据拉不到（401）"))
    plan = refresh.collect_candidates(
        tmp_path,
        {"refresh": {"sources": [{"name": "LiveCodeBench", "kind": "local_dataset", "window_days": 90}]}},
    )
    assert plan.candidates == []
    assert any("拉不到" in n for n in plan.notes)


def test_write_draft_drops_stray_grade_when_judge_rules_exist(tmp_path: Path, monkeypatch):
    """评委题被模型顺手写了 grade: checks 时，落盘要以要点/通过规则为准。"""
    spec = dict(IF_SPEC, grade="checks", checks={}, key_points=["要点一"], pass_rules=["规则一"])
    monkeypatch.setattr("benchmine.add_task.call_chat_completion", _fake_drafter(spec))
    draft = add_task.draft_task(
        add_task.TASK_TYPES["zh_report"],
        add_task.source_from_description("写汇报"),
        _local_model(),
    )
    path = add_task.write_draft(draft, tmp_path)[0]
    entry = yaml.safe_load(path.read_text(encoding="utf-8"))["tasks"][0]
    assert "grade" not in entry
    assert entry["key_points"] == ["要点一"]
    assert "评委" in add_task.render_draft(draft)


def test_personal_layer_uses_the_wider_output_budget(tmp_path: Path):
    """个人层长答案要用 personal_max_tokens（默认 32768），公开层维持原样。"""
    import benchmine.compare_runner as cr
    from benchmine.client import ModelConfig

    seen: dict[str, object] = {}

    def fake_judged(model_cfg, judge_cfg, tasks_file, **kw):
        seen.update(kw)
        return {"category": "zh_report", "score": 1.0, "score_measured": True, "items": [], "attempts": []}

    original = cr.run_judged_eval
    cr.run_judged_eval = fake_judged
    try:
        cfg = ModelConfig(
            alias="qwen4",
            display_name="千问 4",
            vendor="alibaba",
            base_url="http://127.0.0.1:3425/v1",
            model="omlx/Qwen4",
        )
        bench_cfg = {
            "personal": {"zh_report_file": "private/zh_report/tasks.yaml"},
            "personal_max_tokens": 32768,
        }
        cat = CategoryPlan(
            category="zh_report",
            display_name="中文汇报",
            layer="personal",
            limit=1,
            repeats=1,
            required=True,
            est_sec=60.0,
        )
        cr._execute_category_inner(
            cfg,
            cat,
            root=tmp_path,
            bench_cfg=bench_cfg,
            judge_cfg=ModelConfig(
                alias="judge", display_name="评委", vendor="tencent", base_url="http://127.0.0.1:3425/v1", model="j"
            ),
            limit=None,
            overrides={},
        )
    finally:
        cr.run_judged_eval = original

    assert seen.get("max_tokens") == 32768


def test_public_layer_keeps_its_own_output_budget():
    """公开层用自己的输出额度（不蹭个人层的 32768），但也不能小到截断思考型模型。

    旧行为是公开层写死 4096，实测思考型模型光思考就用掉 4071/4096 token，
    正文只写出开头就被截断（详见 tests/test_timeout_env_error.py 的证据说明）。
    """
    bench_cfg = yaml.safe_load(Path("configs/benchmarks.yaml").read_text(encoding="utf-8"))
    assert int(bench_cfg["personal_max_tokens"]) == 32768

    from benchmine.config import load_benchmarks_config

    assert int(load_benchmarks_config(Path("."))["personal_max_tokens"]) == 32768
    # 公开层统一一个额度，比个人层小，但远大于会截断思考的 4096
    public_budget = int(bench_cfg["public"]["max_tokens"])
    assert 4096 < public_budget < int(bench_cfg["personal_max_tokens"])
    source = Path("src/benchmine/public_runner.py").read_text(encoding="utf-8")
    assert "DEFAULT_PUBLIC_MAX_TOKENS = 16384" in source
    assert 'cfg.get("max_tokens", 4096)' not in source
    assert "personal_max_tokens" not in source


def test_call_chat_completion_defaults_to_the_model_budget():
    """不传 max_tokens 时仍用模型自己的额度（评委、公开层不受影响）。"""
    from benchmine import client
    from benchmine.client import ModelConfig

    captured: dict = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured.update(json or {})
        raise RuntimeError("测试到此为止，不发真请求")

    original = client.requests.post
    client.requests.post = fake_post
    try:
        cfg = ModelConfig(
            alias="qwen4",
            display_name="千问 4",
            vendor="alibaba",
            base_url="http://127.0.0.1:3425/v1",
            model="m",
            max_tokens=8192,
        )
        with pytest.raises(Exception):
            client.call_chat_completion(cfg, [{"role": "user", "content": "hi"}], retries=0)
        assert captured["max_tokens"] == 8192

        with pytest.raises(Exception):
            client.call_chat_completion(
                cfg, [{"role": "user", "content": "hi"}], max_tokens=32768, retries=0
            )
        assert captured["max_tokens"] == 32768
    finally:
        client.requests.post = original
