"""自动发现本机会话的三层漏斗测试。

所有数据都是这里现造的假数据；测试不会打开真实 Claude/Codex/pi/OpenClaw 目录。
重点盯三件事：列表阶段不漏正文、未知版本停手、正文只走本机模型。
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmine.config import ModelConfig
from benchmine.session_import import (
    SessionListOptions,
    find_session,
    list_sessions,
    parse_turns,
)
from benchmine.session_import.errors import SchemaUnknownError
from benchmine.session_import.funnel import (
    coarse_filter,
    mine_candidates,
    rank_segments,
    redact_text,
    segment_turns,
    write_candidate_drafts,
)
from benchmine.session_import.types import NormalizedTurn, SessionRef

SECRET = "sk-" + "A1b2C3d4E5f6G7h8I9j0"


def _write_jsonl(path: Path, events: list[dict]) -> None:
    """把假事件写成一行一个 JSON，和真实工具的文件形态一致。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")


def _claude_fixture(root: Path) -> tuple[Path, str]:
    """造一个 Claude Code 会话，正文里故意放一个不应泄漏的标记。"""
    root = root / "claude"
    path = root / "projects" / "demo-project" / "sess-claude.jsonl"
    _write_jsonl(
        path,
        [
            {
                "type": "custom-title",
                "sessionId": "sess-claude",
                "customTitle": "fake title",
            },
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": "sess-claude",
                "timestamp": "2026-01-01T10:00:00Z",
                "cwd": "/Users/fake-user/demo-project",
                "version": "2.1.322",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": f"请实现登录接口，密钥 {SECRET}"}],
                },
            },
            {
                "type": "assistant",
                "uuid": "a1",
                "sessionId": "sess-claude",
                "timestamp": "2026-01-01T10:05:00Z",
                "version": "2.1.322",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "已改好代码并跑过测试"},
                        {"type": "tool_use", "name": "apply_patch"},
                    ],
                },
                "toolUseResult": {"changed_files": ["a.py"]},
            },
        ],
    )
    return root, "sess-claude"


def _pi_fixture(root: Path) -> tuple[Path, str]:
    """造一个 pi 会话；会话目录可由环境变量覆盖。"""
    root = root / "pi-sessions"
    path = root / "demo" / "2026-01-02T10-00-00-000Z_sess-pi.jsonl"
    _write_jsonl(
        path,
        [
            {
                "type": "session",
                "id": "sess-pi",
                "version": 3,
                "timestamp": "2026-01-02T10:00:00Z",
                "cwd": "/Users/fake-user/work/demo",
            },
            {
                "type": "message",
                "id": "turn-1",
                "timestamp": "2026-01-02T10:01:00Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": f"修复分页 bug，token={SECRET}"}],
                },
            },
            {
                "type": "message",
                "id": "turn-2",
                "timestamp": "2026-01-02T10:03:00Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "修复完成，pytest 通过"}],
                },
            },
        ],
    )
    return root, "sess-pi"


def _openclaw_fixture(root: Path) -> tuple[Path, str]:
    """造一个 OpenClaw 会话，并顺便造一个必须被跳过的 checkpoint。"""
    root = root / "openclaw" / "agents"
    path = root / "main" / "sessions" / "sess-openclaw.jsonl"
    _write_jsonl(
        path,
        [
            {
                "type": "session",
                "id": "sess-openclaw",
                "version": 3,
                "timestamp": "2026-01-03T10:00:00Z",
                "cwd": "/Users/fake-user/openclaw-demo",
            },
            {
                "type": "message",
                "id": "turn-1",
                "timestamp": "2026-01-03T10:01:00Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "写个 JSON 输出工具"}]},
            },
        ],
    )
    _write_jsonl(
        root / "main" / "sessions" / "sess-openclaw.checkpoint.deadbeef.jsonl",
        [
            {
                "type": "session",
                "id": "checkpoint-should-be-skipped",
                "version": 3,
                "timestamp": "2026-01-03T10:00:00Z",
            }
        ],
    )
    return root, "sess-openclaw"


def _codex_events() -> list[dict]:
    """造 Codex rollout 事件；字段签名照调研报告 1.2。"""
    return [
        {
            "ordinal": 0,
            "type": "session_meta",
            "timestamp": "2026-01-04T10:00:00Z",
            "payload": {
                "id": "sess-codex",
                "session_id": "sess-codex",
                "cli_version": "0.99.0",
                "cwd": "/Users/fake-user/codex-demo",
            },
        },
        {
            "ordinal": 1,
            "type": "response_item",
            "timestamp": "2026-01-04T10:01:00Z",
            "payload": {
                "type": "message",
                "role": "user",
                "id": "turn-1",
                "content": [{"type": "input_text", "text": "请修复测试失败"}],
            },
        },
        {
            "ordinal": 2,
            "type": "response_item",
            "timestamp": "2026-01-04T10:02:00Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "id": "turn-2",
                "content": [{"type": "output_text", "text": "测试已通过"}],
            },
        },
    ]


def _write_zst(path: Path, text: str) -> bool:
    """用本机可用的 zstd 能力造压缩 fixture；都没有就跳过测试。"""
    try:
        import zstandard  # type: ignore[import-not-found]

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zstandard.ZstdCompressor().compress(text.encode("utf-8")))
        return True
    except ImportError:
        pass
    if not shutil.which("zstd"):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    subprocess.run(["zstd", "-q", "-f", "-o", str(path), str(tmp)], check=True)
    tmp.unlink()
    return True


def _env_for(tmp_path: Path, claude: Path, pi: Path, openclaw: Path, codex: Path) -> dict[str, str]:
    """把四个根都指向假目录，彻底避开本机真实对话。"""
    return {
        "CLAUDE_CONFIG_DIR": str(claude),
        "PI_CODING_AGENT_SESSION_DIR": str(pi),
        "OPENCLAW_STATE_DIR": str(openclaw.parent),
        "CODEX_HOME": str(codex),
    }


def test_list_sessions_uses_metadata_only_for_all_sources(tmp_path: Path) -> None:
    """四个源都能列出，而且列表对象里没有正文标记。"""
    claude, _ = _claude_fixture(tmp_path)
    pi, _ = _pi_fixture(tmp_path)
    openclaw, _ = _openclaw_fixture(tmp_path)
    codex = tmp_path / "codex"
    zst_path = codex / "sessions" / "2026" / "01" / "04" / "rollout-sess-codex.jsonl.zst"
    text = "\n".join(json.dumps(e, ensure_ascii=False) for e in _codex_events())
    if not _write_zst(zst_path, text):
        pytest.skip("本机没有 zstandard 包也没有 zstd 命令")

    env = _env_for(tmp_path, claude, pi, openclaw, codex)
    refs = list_sessions(env=env, home=tmp_path)
    by_source = {ref.source: ref for ref in refs}

    assert set(by_source) == {"claude", "codex", "pi", "openclaw"}
    assert by_source["claude"].metrics.user_turns == 1
    assert by_source["claude"].metrics.tool_calls >= 1
    assert by_source["codex"].session_id == "sess-codex"
    assert by_source["pi"].metrics.turn_count == 2
    assert "checkpoint-should-be-skipped" not in {r.session_id for r in refs}
    dumped = json.dumps([asdict(r) for r in refs], ensure_ascii=False)
    assert SECRET not in dumped
    assert "修复分页 bug" not in dumped


def test_parse_turns_redacts_only_after_selection(tmp_path: Path) -> None:
    """选中之后才读正文，而且读出来已经脱敏。"""
    claude, sid = _claude_fixture(tmp_path)
    env = _env_for(tmp_path, claude, claude, claude, claude)
    ref = find_session(sid, source="claude", env=env, home=tmp_path)
    turns = parse_turns(ref)

    assert [turn.role for turn in turns] == ["user", "assistant"]
    assert SECRET not in turns[0].text
    assert "[REDACTED_SECRET]" in turns[0].text
    assert turns[1].tool_calls == ("apply_patch",)


def test_unknown_schema_fails_closed(tmp_path: Path) -> None:
    """pi 的版本号变成 99 后只能列出并标原因，不能解析正文。"""
    pi, sid = _pi_fixture(tmp_path)
    path = next(pi.rglob("*.jsonl"))
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    lines[0]["version"] = 99
    _write_jsonl(path, lines)
    env = _env_for(tmp_path, tmp_path, pi, tmp_path, tmp_path)

    refs = list_sessions("pi", env=env, home=tmp_path)
    assert len(refs) == 1
    assert "schema-unknown" in refs[0].degradation_reasons
    with pytest.raises(SchemaUnknownError):
        parse_turns(refs[0])


def test_missing_root_is_skipped_not_error(tmp_path: Path) -> None:
    """没装的工具/不存在的目录直接跳过，不抛异常。"""
    env = _env_for(tmp_path, tmp_path / "nope", tmp_path / "nope", tmp_path / "nope", tmp_path / "nope")
    assert list_sessions(env=env, home=tmp_path) == []


def test_redaction_covers_key_email_and_path() -> None:
    """密钥、邮箱、绝对路径都要换成占位符，且保留计数。"""
    text = (
        "api_key=abcdef1234567890 sk-ABCDEFGHIJKLMNOPQRST "
        "mail someone@example.com at /Users/fake-user/private/notes.txt"
    )
    cleaned, report = redact_text(text)
    assert "abcdef1234567890" not in cleaned
    assert "sk-ABCDEFGHIJKLMNOPQRST" not in cleaned
    assert "someone@example.com" not in cleaned
    assert "/Users/fake-user/private/notes.txt" not in cleaned
    assert report.counts["secret"] >= 2
    assert report.counts["email"] == 1
    assert report.counts["path"] == 1


def _fake_turns() -> list[NormalizedTurn]:
    """造一段足够长、带可验证信号的对话，给漏斗后半段用。"""
    body = "请实现一个分页接口，要求返回 JSON，验收：pytest 通过，输出包含 next_cursor 字段。" * 8
    return [
        NormalizedTurn(turn_id="u1", index=0, role="user", timestamp="", text=body),
        NormalizedTurn(turn_id="a1", index=1, role="assistant", timestamp="", text="已实现并跑过 pytest。"),
        NormalizedTurn(turn_id="u2", index=2, role="user", timestamp="", text="再加一个总数统计字段，输出 JSON。"),
        NormalizedTurn(turn_id="a2", index=3, role="assistant", timestamp="", text="已加，测试通过。"),
    ]


def _coarse_ref() -> SessionRef:
    """给粗筛/草稿测试造一条假会话，不碰真实文件。"""
    from benchmine.session_import.types import SessionMetrics

    return SessionRef(
        source="pi",
        source_version="3",
        session_id="fake-session",
        project_key="demo",
        cwd="/Users/fake-user/demo",
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:10:00+00:00",
        metrics=SessionMetrics(
            user_turns=2,
            assistant_turns=2,
            tool_calls=3,
            file_changes=1,
            commits=0,
            duration_sec=600,
        ),
        byte_size=1024,
        path_ref="/not/real/fake.jsonl",
    )


def test_coarse_filter_and_segment_signals() -> None:
    """粗筛拒绝短会话；本地规则能看出任务段是可验证的。"""
    ref = _coarse_ref()
    kept, dropped = coarse_filter([ref])
    assert kept == [ref] and not dropped
    too_short = replace(
        ref,
        session_id="short",
        metrics=replace(ref.metrics, user_turns=1, assistant_turns=1),
    )
    kept, dropped = coarse_filter([too_short])
    assert not kept and dropped["short"] == "too-few-turns"

    segments = segment_turns(_fake_turns())
    assert len(segments) == 2
    assert all(seg.signals["verifiable"] for seg in segments)
    assert rank_segments(segments, limit=1)[0].index in {0, 1}


def test_mine_candidates_calls_local_model_and_writes_private_drafts(tmp_path: Path) -> None:
    """本机模型改写每题 8000-12000 字；草稿写进 private/ 且权限 0600。"""
    model = ModelConfig("local", "本机", "local", "http://127.0.0.1:8000/v1", "fake-model")
    segments = rank_segments(segment_turns(_fake_turns()), limit=10)
    calls: list[str] = []

    def fake_caller(_model, messages, **_kwargs):
        calls.append(messages[0]["content"])
        payload = {
            "score": 8,
            "title": "分页接口题",
            "reason": "结果可验证",
            "instruction": ("写一个分页接口并返回 JSON。" * 1000)[:9000],
        }
        return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))

    candidates, report = mine_candidates(segments, model, _coarse_ref(), call_fn=fake_caller)
    assert len(calls) == len(segments)
    assert len(candidates) == len(segments)
    assert all(8000 <= len(c.instruction) <= 12000 for c in candidates)
    assert report.dropped == {}
    assert "instruction" not in json.dumps([c.public_dict() for c in candidates])

    dest = write_candidate_drafts(
        tmp_path,
        _coarse_ref(),
        candidates,
        report,
        run_id="test-run",
    )
    assert dest.relative_to(tmp_path).parts[0] == "private"
    assert (dest / "candidates.json").is_file()
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in dest.iterdir())


def test_mine_candidates_rejects_cloud_model_before_calling_it() -> None:
    """云端模型直接在 assert_source_allowed 被拦，连 prompt 都不会生成。"""
    model = ModelConfig("cloud", "云端", "openai", "https://api.example.com/v1", "remote-model")

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("云端模型不该被调用")

    with pytest.raises(PermissionError) as exc:
        mine_candidates(
            rank_segments(segment_turns(_fake_turns()), limit=10),
            model,
            _coarse_ref(),
            call_fn=should_not_run,
        )
    assert "127.0.0.1" in str(exc.value)


def test_short_model_output_is_dropped(tmp_path: Path) -> None:
    """模型写不够 8000 字时不算候选题，避免半截题混进草稿。"""
    model = ModelConfig("local", "本机", "local", "http://127.0.0.1:8000/v1", "fake-model")
    calls: list[int] = []

    def fake_caller(_model, _messages, **_kwargs):
        calls.append(1)
        return SimpleNamespace(content=json.dumps({"score": 9, "title": "太短", "instruction": "一句话"}))

    candidates, report = mine_candidates(
        rank_segments(segment_turns(_fake_turns()), limit=10),
        model,
        _coarse_ref(),
        call_fn=fake_caller,
    )
    assert candidates == []
    assert len(calls) == 4  # 两段各重试一次，仍然不合格
    assert report.dropped["length-out-of-range"] == 2  # 两段各记一次，不管重试了几次


def _tiny_project_root(root: Path) -> Path:
    """造一个最小可跑 CLI 的项目根，不复制真实配置或私人文件。"""
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "benchmarks.yaml").write_text(
        "add:\n"
        "  task_model: local\n"
        "session_import:\n"
        "  sources:\n"
        "    claude: true\n"
        "    codex: true\n"
        "    pi: true\n"
        "    openclaw: true\n"
        "  coarse:\n"
        "    min_turns: 2\n"
        "    min_duration_sec: 0\n"
        "    require_work_evidence: false\n"
        "  funnel:\n"
        "    candidate_limit: 10\n",
        encoding="utf-8",
    )
    (root / "configs" / "models.yaml").write_text(
        "models:\n"
        "  local:\n"
        "    display_name: Local Fake\n"
        "    vendor: local\n"
        "    base_url: http://127.0.0.1:8000/v1\n"
        "    model: fake-local\n"
        "    max_tokens: 16384\n"
        "judge:\n"
        "  display_name: Judge\n"
        "  vendor: other\n"
        "  base_url: http://127.0.0.1:8001/v1\n"
        "  model: fake-judge\n",
        encoding="utf-8",
    )
    return root


def test_cli_add_from_session_lists_then_writes_private_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI 串联：列表只看元数据；选定后才读正文并写 0600 草稿。"""
    from benchmine import cli
    from benchmine.session_import import funnel

    project = _tiny_project_root(tmp_path / "project")
    pi_root, sid = _pi_fixture(tmp_path / "sessions")
    monkeypatch.setenv("PI_CODING_AGENT_SESSION_DIR", str(pi_root))
    for key in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "OPENCLAW_STATE_DIR"):
        monkeypatch.setenv(key, str(tmp_path / "missing"))

    def fake_caller(_model, messages, **_kwargs):
        prompt = messages[0]["content"]
        # 选中的会话正文确实被读进 prompt，但敏感标记必须先被脱敏掉。
        if SECRET in prompt:
            raise AssertionError("正文未脱敏就交给了模型")
        payload = {"score": 9, "title": "分页题", "reason": "可验证", "instruction": "设计分页接口。" * 1500}
        return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))

    monkeypatch.setattr(funnel, "call_chat_completion", fake_caller)
    base = ["--root", str(project), "add", "--from-session", sid, "--source", "pi", "--task-model", "local"]
    assert cli.main(base + ["--list-only"]) == 0
    listed = capsys.readouterr().out
    assert "候选题列表" in listed
    assert "修复分页" not in listed  # 列表不回显正文

    assert cli.main(base) == 0
    written = capsys.readouterr().out
    assert "草稿已写到" in written
    drafts = list((project / "private" / "session-import").glob("*/candidates.json"))
    assert len(drafts) == 1
    body = drafts[0].read_text(encoding="utf-8")
    assert "修复分页" not in body
    assert "instruction" in body
    assert stat.S_IMODE(drafts[0].stat().st_mode) == 0o600


def test_redaction_expanded_positive_and_negative_cases() -> None:
    """第三轮复核点：秘密形态要挡住，代码/路由/提交号不能误伤。"""
    secret = "sk-" + "A1b2C3d4E5f6G7h8I9j0"
    jwt = "eyJ" + "abc123456789" + "." + "def987654321" + "." + "sigABC123xyz"
    pat = "github_pat_" + "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9"
    pem = "-----BEGIN RSA PRIVATE KEY-----\n" + "private-line\n"
    slack = "https://hooks.slack.com/services/T00000000/B00000000/" + "X" * 24
    positives = [
        "C:\\Users\\bob\\work\\secret.txt",
        "\\\\server\\share\\folder\\file.txt",
        '{"password": "hunter2"}',
        '{"Authorization": "Bearer ' + secret + '"}',
        "MY_SECRET_TOKEN=" + secret,
        "DB_PASSWORD=hunter2",
        "aws_secret_access_key=abcdefgh1234567890",
        "password=hunter2",
        "Bearer " + secret,
        pat,
        slack,
        "Cookie: sessionid=abcdef123456; theme=dark",
        "Set-Cookie: auth=abcdef123456; Path=/",
        pem + "unterminated but still secret",
        "https://api.example.com/v1?token=" + secret,
        "random=" + "a" * 48,
        "Authorization: Bearer " + secret,
        "jwt=" + jwt,
        "google_api=AIza" + "a" * 35,
        "fetch https://alice:pw123456@example.com/secret",
        "edit /etc/hosts and /root/.ssh/id_rsa and /mnt/data/input.txt",
    ]
    for text in positives:
        cleaned, report = redact_text(text)
        assert "REDACTED" in cleaned, text
        assert report.counts, text

    sha40 = "0123456789abcdef0123456789abcdef01234567"
    sha64 = "a" * 64
    negatives = [
        "password policy should be long and clear",
        "token=abc and mode=123",
        "token: validation",
        "password = getpass.getpass()",
        "./src/utils/io.py and ../tests/x.py",
        "/api/users /v1/chat/completions",
        "src/benchmine/cli.py 是相对路径",
        "fix=deadbeef",
        f"commit {sha40}",
        f"sha256 {sha64}",
        "https://example.com/docs/intro",
    ]
    for text in negatives:
        cleaned, _ = redact_text(text)
        assert "REDACTED_SECRET" not in cleaned, text
        assert "[REDACTED_PATH]" not in cleaned, text
        assert "[REDACTED_HEX]" not in cleaned, text


def test_bad_json_line_is_parse_partial(tmp_path: Path) -> None:
    """坏 JSON 行只标原因码，不把坏行内容带出来。"""
    from benchmine.session_import.errors import ParsePartialError
    from benchmine.session_import.jsonl import iter_events

    path = tmp_path / "bad.jsonl"
    path.write_text('{"type": "session", "id": "x", "version": 3}\nnot json\n', encoding="utf-8")
    with pytest.raises(ParsePartialError) as exc:
        list(iter_events(path))
    assert exc.value.reason == "parse-partial"
    assert "not json" not in str(exc.value)


def test_file_and_line_limits_mark_too_large(tmp_path: Path) -> None:
    """普通 jsonl 的文件大小和单行上限都要生效。"""
    from benchmine.session_import import ReadLimits, SessionListOptions

    pi, sid = _pi_fixture(tmp_path)
    env = _env_for(tmp_path, tmp_path, pi, tmp_path, tmp_path)

    tiny_file = list_sessions(
        "pi",
        env=env,
        home=tmp_path,
        options=SessionListOptions(limits=ReadLimits(max_file_bytes=10)),
    )
    assert tiny_file and "too-large" in tiny_file[0].degradation_reasons

    tiny_line = list_sessions(
        "pi",
        env=env,
        home=tmp_path,
        options=SessionListOptions(limits=ReadLimits(max_line_bytes=32)),
    )
    assert tiny_line and "too-large" in tiny_line[0].degradation_reasons


def test_zstd_limits_and_corruption(tmp_path: Path) -> None:
    """zstd 走 Python 包或 CLI 回退都要受同样上限；坏包标 parse-partial。"""
    from benchmine.session_import import ReadLimits, SessionListOptions

    codex = tmp_path / "codex-zst"
    path = codex / "sessions" / "2026" / "01" / "04" / "rollout-sess-codex.jsonl.zst"
    text = "\n".join(json.dumps(e, ensure_ascii=False) for e in _codex_events())
    if not _write_zst(path, text):
        pytest.skip("本机没有 zstandard 包也没有 zstd 命令")

    env = _env_for(tmp_path, tmp_path, tmp_path, tmp_path, codex)
    limited = list_sessions(
        "codex",
        env=env,
        home=tmp_path,
        options=SessionListOptions(limits=ReadLimits(max_decompressed_bytes=128)),
    )
    assert limited and "too-large" in limited[0].degradation_reasons

    path.write_bytes(b"not a valid zstd frame")
    broken = list_sessions("codex", env=env, home=tmp_path)
    assert broken and "parse-partial" in broken[0].degradation_reasons


def test_zstd_cli_fallback_shares_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """即使没有 zstandard Python 包，CLI 回退也受同一上限。"""
    import sys

    from benchmine.session_import import ReadLimits, SessionListOptions

    if not shutil.which("zstd"):
        pytest.skip("本机没有 zstd 命令")
    codex = tmp_path / "codex-cli"
    path = codex / "sessions" / "2026" / "01" / "04" / "rollout-sess-codex.jsonl.zst"
    text = "\n".join(json.dumps(e, ensure_ascii=False) for e in _codex_events())
    assert _write_zst(path, text)
    monkeypatch.setitem(sys.modules, "zstandard", None)
    env = _env_for(tmp_path, tmp_path, tmp_path, tmp_path, codex)
    refs = list_sessions(
        "codex",
        env=env,
        home=tmp_path,
        options=SessionListOptions(limits=ReadLimits(max_decompressed_bytes=128)),
    )
    assert refs and "too-large" in refs[0].degradation_reasons


def test_symlinks_outside_root_are_skipped_for_all_sources(tmp_path: Path) -> None:
    """四适配器都必须拒绝指向根目录外的符号链接。"""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "outside-session.jsonl"
    _write_jsonl(
        outside_file,
        [
            {
                "type": "session",
                "id": "outside-session",
                "version": 3,
                "timestamp": "2026-01-05T10:00:00Z",
                "cwd": "/tmp/outside",
            },
            {
                "type": "message",
                "id": "outside-turn",
                "timestamp": "2026-01-05T10:01:00Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "outside"}]},
            },
        ],
    )

    claude, _ = _claude_fixture(tmp_path)
    pi, _ = _pi_fixture(tmp_path)
    openclaw, _ = _openclaw_fixture(tmp_path)
    codex = tmp_path / "codex"
    (codex / "sessions" / "2026" / "01" / "05").mkdir(parents=True, exist_ok=True)

    links = [
        claude / "projects" / "demo-project" / "outside-session.jsonl",
        pi / "demo" / "outside-session.jsonl",
        openclaw / "main" / "sessions" / "outside-session.jsonl",
        codex / "sessions" / "2026" / "01" / "05" / "rollout-outside-session.jsonl",
    ]
    for link in links:
        try:
            link.symlink_to(outside_file)
        except OSError:
            pytest.skip("本机不允许创建符号链接")

    env = _env_for(tmp_path, claude, pi, openclaw, codex)
    ids = {ref.session_id for ref in list_sessions(env=env, home=tmp_path)}
    assert "outside-session" not in ids


def test_parse_turns_start_is_event_offset(tmp_path: Path) -> None:
    """start=2 不能因为前面有 header 就返回空。"""
    claude, sid = _claude_fixture(tmp_path)
    env = _env_for(tmp_path, claude, claude, claude, claude)
    ref = find_session(sid, source="claude", env=env, home=tmp_path)
    turns = parse_turns(ref, start=2)
    assert len(turns) == 1
    assert turns[0].role == "assistant"
    assert turns[0].index == 0


def test_missing_version_is_degraded_and_stops(tmp_path: Path) -> None:
    """没有 version 字段也降级，口径和未知主版本一样：停手不猜。"""
    pi, sid = _pi_fixture(tmp_path)
    path = next(pi.rglob("*.jsonl"))
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    lines[0].pop("version", None)
    _write_jsonl(path, lines)
    env = _env_for(tmp_path, tmp_path, pi, tmp_path, tmp_path)

    refs = list_sessions("pi", env=env, home=tmp_path)
    assert "version-missing" in refs[0].degradation_reasons
    with pytest.raises(SchemaUnknownError):
        parse_turns(refs[0])


def test_locate_session_does_not_build_full_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--from-session 按 ID 直接定位，不再先 list 全量会话。"""
    from benchmine.session_import import locate_session, registry

    pi, sid = _pi_fixture(tmp_path)
    env = _env_for(tmp_path, tmp_path, pi, tmp_path, tmp_path)

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("按 ID 定位不该先跑全量列表")

    monkeypatch.setattr(registry, "list_sessions", should_not_run)
    ref = locate_session(sid, source="pi", env=env, home=tmp_path)
    assert ref.session_id == sid


def test_list_limit_uses_latest_mtime(tmp_path: Path) -> None:
    """--limit N 按修改时间取最新 N 条，不是文件名顺序。"""
    import os

    pi = tmp_path / "pi-sessions"
    old = pi / "old" / "2026-01-01T00-00-00-000Z_sess-old.jsonl"
    new = pi / "new" / "2026-01-02T00-00-00-000Z_sess-new.jsonl"
    for path, sid in ((old, "sess-old"), (new, "sess-new")):
        _write_jsonl(
            path,
            [
                {
                    "type": "session",
                    "id": sid,
                    "version": 3,
                    "timestamp": "2026-01-01T00:00:00Z",
                    "cwd": "/tmp/demo",
                }
            ],
        )
    os.utime(old, (1_600_000_000, 1_600_000_000))
    os.utime(new, (1_700_000_000, 1_700_000_000))
    env = _env_for(tmp_path, tmp_path, pi, tmp_path, tmp_path)
    from benchmine.session_import import SessionListOptions

    refs = list_sessions("pi", env=env, home=tmp_path, options=SessionListOptions(limit=1))
    assert [ref.session_id for ref in refs] == ["sess-new"]


def test_model_instruction_is_redacted_before_draft(tmp_path: Path) -> None:
    """模型照抄出来的密钥也不能落进草稿。"""
    model = ModelConfig("local", "本机", "local", "http://127.0.0.1:8000/v1", "fake-model")
    segments = rank_segments(segment_turns(_fake_turns()), limit=10)

    def fake_caller(_model, _messages, **_kwargs):
        payload = {
            "score": 8,
            "title": "含密钥的题",
            "reason": "可验证",
            "instruction": ("设计分页接口并返回 JSON。" * 700) + f"\ntoken={SECRET}",
        }
        return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))

    candidates, report = mine_candidates(segments, model, _coarse_ref(), call_fn=fake_caller)
    assert candidates
    assert all(SECRET not in c.instruction for c in candidates)
    assert report.redactions.get("secret", 0) >= len(candidates)
    dest = write_candidate_drafts(tmp_path, _coarse_ref(), candidates, report, run_id="redact-run")
    assert SECRET not in (dest / "candidates.json").read_text(encoding="utf-8")
    assert stat.S_IMODE((dest / "summary.json").stat().st_mode) == 0o600
    for directory in (tmp_path / "private", tmp_path / "private" / "session-import", dest):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_no_newline_stream_hits_line_limit_immediately(tmp_path: Path) -> None:
    """400MB 无换行流的缩小版：缓冲区无换行且超长就立刻 too-large。"""
    from benchmine.session_import.errors import TooLargeError
    from benchmine.session_import.jsonl import ReadLimits, iter_events

    path = tmp_path / "huge-line.jsonl"
    path.write_text("x" * 4096, encoding="utf-8")  # 用小文件模拟长流
    with pytest.raises(TooLargeError) as exc:
        list(iter_events(path, ReadLimits(max_line_bytes=1024, max_decompressed_bytes=10_000_000)))
    assert exc.value.reason == "too-large"


def test_zstd_bad_json_is_not_reported_as_decompression_error(tmp_path: Path) -> None:
    """zstd 正常解压但内容坏行时，错误应该来自 JSON 解析而不是解压层。"""
    from benchmine.session_import.errors import ParsePartialError
    from benchmine.session_import.jsonl import iter_events

    codex = tmp_path / "codex-badline"
    path = codex / "sessions" / "rollout-bad.jsonl.zst"
    raw = json.dumps({"ordinal": 0, "type": "session_meta", "payload": {"id": "x"}}) + "\nnot json\n"
    if not _write_zst(path, raw):
        pytest.skip("本机没有 zstandard 包也没有 zstd 命令")
    with pytest.raises(ParsePartialError) as exc:
        list(iter_events(path))
    assert "不是合法 JSON" in str(exc.value)
    assert "解压失败" not in str(exc.value)


def test_iter_events_checks_root_before_opening(tmp_path: Path) -> None:
    """入口再做一次 resolve 边界校验，符号链接不能直接交给 iter_events。"""
    from benchmine.session_import.errors import ParsePartialError
    from benchmine.session_import.jsonl import iter_events

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.jsonl"
    _write_jsonl(outside, [{"type": "session", "id": "x", "version": 3}])
    link = root / "linked.jsonl"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("本机不允许创建符号链接")
    with pytest.raises(ParsePartialError) as exc:
        list(iter_events(link, root=root))
    assert "不在扫描根目录内" in str(exc.value)


def test_parse_turns_max_turns_counts_dialog_turns(tmp_path: Path) -> None:
    """--turn-limit 按对话轮数截断，前面有几个非对话事件都无所谓。"""
    claude, sid = _claude_fixture(tmp_path)
    env = _env_for(tmp_path, claude, claude, claude, claude)
    ref = find_session(sid, source="claude", env=env, home=tmp_path)
    assert len(parse_turns(ref, max_turns=1)) == 1


def test_cli_coarse_filter_reads_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """add --from-session 的粗筛门槛来自 session_import.coarse。"""
    from benchmine import cli
    from benchmine.session_import import funnel

    project = _tiny_project_root(tmp_path / "project")
    cfg_path = project / "configs" / "benchmarks.yaml"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8") + "  coarse:\n    min_turns: 99\n",
        encoding="utf-8",
    )
    pi_root, sid = _pi_fixture(tmp_path / "sessions")
    monkeypatch.setenv("PI_CODING_AGENT_SESSION_DIR", str(pi_root))
    for key in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "OPENCLAW_STATE_DIR"):
        monkeypatch.setenv(key, str(tmp_path / "missing"))
    monkeypatch.setattr(
        funnel,
        "call_chat_completion",
        lambda *_a, **_k: SimpleNamespace(content=json.dumps(
            {"score": 8, "title": "题", "reason": "可验证", "instruction": "设计分页接口。" * 1500}
        )),
    )
    assert cli.main([
        "--root", str(project), "add", "--from-session", sid, "--source", "pi",
        "--task-model", "local", "--list-only",
    ]) == 0
    assert "元数据粗筛未选中这条会话（too-few-turns）" in capsys.readouterr().out


def test_final_round_redaction_positives_and_negatives() -> None:
    """第四轮条件：每条漏脱规则有正例，每条误抹规则有反例。"""
    stripe = "sk_live_" + "abcdef1234567890"
    basic = "Authorization: Basic " + ("dXNlcjpwYXNzMTIzNDU2" + "==")
    pgp = (
        "-----BEGIN PGP PRIVATE KEY BLOCK-----"
        "\n" + "c2VjcmV0" * 6 + "\n"
        "-----END PGP PRIVATE KEY BLOCK-----"
    )
    cases = [
        ("stripe", stripe, "sku_live_preview", "[REDACTED_SECRET]", "sku_live_preview"),
        ("basic-auth", basic, "Basic auth is enabled", "[REDACTED_BASIC]", "Basic auth is enabled"),
        (
            "curl-user",
            "curl -u alice:s3cr3t https://example.com",
            "curl --help | grep usage",
            "curl -u [REDACTED_CREDENTIAL]",
            "curl --help",
        ),
        (
            "empty-username-url",
            "redis://:pw123456@cache:6379/0",
            "redis://cache:6379/0",
            "[REDACTED_CREDENTIAL]@",
            "redis://cache:6379/0",
        ),
        (
            "mysql-password",
            "mysql -h localhost -pS3cretPass",
            'mysql -h localhost -e "SHOW DATABASES"',
            "-p[REDACTED_SECRET]",
            "-e",
        ),
        ("pgp-key", pgp, "PGP PUBLIC KEY BLOCK is public", "[REDACTED_PRIVATE_KEY]", "PUBLIC KEY"),
        (
            "netrc",
            "machine example login bob password hunter2",
            "login page for bob",
            "[REDACTED_SECRET]",
            "login page for bob",
        ),
        ("short-password", "password=hunter2", "password: required field", "[REDACTED_SECRET]", "password: required field"),
        ("token-sentence", "token=abc123XYZ", "token: validation failed", "[REDACTED_SECRET]", "token: validation failed"),
        ("type-name", "secret=abc123XYZ", "def check_password(password: str):", "[REDACTED_SECRET]", "password: str"),
        (
            "dotted-call",
            "token=abc123XYZ",
            "secret = secrets.token_hex(16)",
            "[REDACTED_SECRET]",
            "secrets.token_hex",
        ),
        (
            "index-access",
            "token=abc123XYZ",
            "password = request.form['password']",
            "[REDACTED_SECRET]",
            "request.form",
        ),
        ("md5-context", "random=" + "c" * 48, "md5 " + "a" * 40, "[REDACTED_HEX]", "md5 "),
        (
            "url-param-value",
            "https://example.com/search?q=hello&token=" + stripe,
            "https://example.com/search?q=hello&page=2",
            "q=hello&token=[REDACTED_PARAM]",
            "q=hello&page=2",
        ),
    ]
    for name, positive, negative, marker, preserved in cases:
        cleaned_positive, report = redact_text(positive)
        assert marker in cleaned_positive or report.counts, (name, cleaned_positive)
        cleaned_negative, _ = redact_text(negative)
        assert preserved in cleaned_negative, (name, cleaned_negative)
        assert "REDACTED" not in cleaned_negative, (name, cleaned_negative)


def test_max_line_limit_does_not_fail_on_many_short_lines(tmp_path: Path) -> None:
    """max_line_bytes 小于块大小时，一块里的多行短行不能误判超限。"""
    from benchmine.session_import.jsonl import ReadLimits, iter_events

    path = tmp_path / "many-short-lines.jsonl"
    path.write_text("".join(f'{{"n":{i}}}\n' for i in range(100)), encoding="utf-8")
    events = list(iter_events(path, ReadLimits(max_line_bytes=20, max_decompressed_bytes=10_000)))
    assert len(events) == 100


def test_connection_string_credentials_with_any_scheme_and_host() -> None:
    """无点主机名、带端口、空用户名的连接串密码都要脱敏；普通 URL 不动。"""
    positives = [
        "postgres://alice:pw123456@db:5432/app",
        "mysql://bob:{{PASSWORD_g4a2c9xk}}@mysql:3306/shop",
        "amqp://guest:guest123@rabbit:5672/%2f",
        "redis://:pw123456@cache:6379/0",
        "mongodb+srv://report:{{PASSWORD_z4n7h2qm}}@cluster0.mongodb.net/data",
    ]
    for text in positives:
        cleaned, report = redact_text(text)
        assert "[REDACTED_CREDENTIAL]@" in cleaned, (text, cleaned)
        assert report.counts.get("credential", 0) >= 1, (text, report.counts)

    negatives = [
        "https://example.com/a",
        "postgres://db:5432/app",
        "redis://cache:6379/0",
    ]
    for text in negatives:
        cleaned, _ = redact_text(text)
        assert cleaned == text, (text, cleaned)
