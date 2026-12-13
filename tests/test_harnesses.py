from __future__ import annotations

import json
import os
import sqlite3
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate

from benchmine import cli, public_runner
from benchmine.config import ModelConfig
from benchmine.harnesses import inspect_install, resolve_target
from benchmine.harnesses.pi import _ISOLATION
from benchmine.harnesses.process import HarnessError
from benchmine.history import HistoryStore
from benchmine.web_report import collect_series


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / "calls.jsonl"

    def install(name: str = "pi", *, behavior: str = "ok", version: str = "1.10.0") -> Path:
        versions = {"pi": version, "codex": "codex-cli 0.177.3", "claude": "2.1.346 (Claude Code)"}
        source = textwrap.dedent(
            f"""
            import json, os, pathlib, sys, time
            def emit(item):
                print(json.dumps(item), flush=True)
            args = sys.argv[1:]
            if args == ['--version']:
                print({versions[name]!r})
                raise SystemExit(0)
            if args == ['--help']:
                print({(' '.join((*_ISOLATION, '--mode rpc --model --thinking --system-prompt --append-system-prompt')))!r})
                raise SystemExit(0)
            if {name!r} != 'pi':
                pathlib.Path({str(log)!r}).write_text('unsupported executed')
                raise SystemExit(3)
            assert not list(pathlib.Path.cwd().iterdir())
            assert set({_ISOLATION!r}) <= set(args)
            assert os.getenv('BENCHMINE_FAKE_SECRET') is None
            assert args[args.index('--mode') + 1] == 'rpc'
            model = args[args.index('--model') + 1].split('/')[-1] if '--model' in args else 'text-model'
            thinking = args[args.index('--thinking') + 1] if '--thinking' in args else 'medium'
            for line in sys.stdin:
                req = json.loads(line)
                response = dict(type='response', id=req['id'], success=True)
                if req['type'] == 'get_state':
                    emit(dict(**response, data=dict(model=dict(provider='fake', id=model),
                         thinkingLevel=thinking, messageCount=0)))
                elif req['type'] == 'get_available_models':
                    emit(dict(**response, data=dict(models=[dict(provider='fake', id=model, apiKey='FAKE_SECRET')])))
                elif req['type'] == 'prompt':
                    with open({str(log)!r}, 'a') as f:
                        f.write(json.dumps(dict(cwd=os.getcwd(), prompt=req['message'], pid=os.getpid())) + '\\n')
                    print('FAKE_SECRET on stderr', file=sys.stderr, flush=True)
                    if {behavior!r} == 'timeout':
                        time.sleep(60)
                    if {behavior!r} == 'invalid':
                        print('not-json FAKE_SECRET', flush=True)
                        raise SystemExit(0)
                    if {behavior!r} == 'tool':
                        emit(dict(type='tool_execution_start'))
                    if {behavior!r} == 'output-limit':
                        print('X' * (17 * 1024 * 1024), flush=True)
                    if {behavior!r} == 'auth':
                        emit(dict(type='response', id=req['id'], success=False, error='FAKE_SECRET'))
                        raise SystemExit(0)
                    emit(dict(**response, data=dict(disposition='started')))
                    text = 'LANTERN' if {behavior!r} != 'secret' else 'Authorization: Bearer sk-examplecredential1234'
                    blocks = [dict(type='thinking', thinking='hidden FAKE_SECRET'),
                              dict(type='text', text='<think>hidden</think>' + text)]
                    stop = 'length' if {behavior!r} == 'truncated' else 'stop'
                    emit(dict(type='agent_end', messages=[dict(role='assistant', stopReason=stop,
                              content=blocks, provider='fake', model=model, usage=dict(input=3, cacheRead=2, output=1))]))
                    emit(dict(type='agent_settled', aborted=False))
                    if {behavior!r} == 'exit':
                        raise SystemExit(1)
            """
        )
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n" + source, encoding="utf-8")
        path.chmod(0o755)
        return log

    monkeypatch.setenv("BENCHMINE_FAKE_SECRET", "FAKE_SECRET")
    return install


def test_setup_discovery_and_smoke(tmp_path, fake_cli, capsys):
    log = fake_cli()
    assert cli.main(["harness", "models", "pi"]) == 0
    assert capsys.readouterr().out == "fake/text-model\n"
    assert cli.main(["--root", str(tmp_path), "setup", "--yes", "--harness", "pi"]) == 0
    assert cli.main(["harness", "smoke", "pi", "--model", "fake/explicit", "--thinking", "xhigh"]) == 0
    output = capsys.readouterr()
    assert "通过" in output.out and "xhigh" in output.out and "5 输入 / 1 输出" in output.out
    assert "FAKE_SECRET" not in output.out + output.err
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 2 and len({call["cwd"] for call in calls}) == 2
    assert all(not Path(call["cwd"]).exists() for call in calls)


@pytest.mark.parametrize("name,reason", [
    ("codex", "harness-no-supported-tool-free-mode"), ("claude", "harness-oauth-mode-can-run-managed-hooks"),
])
def test_unsupported_cli_refuses_before_prompt(name, reason, fake_cli, capsys):
    log = fake_cli(name)
    assert cli.main(["harness", "smoke", name]) == 2
    assert reason in capsys.readouterr().err
    assert not log.exists()


def test_unknown_version(fake_cli):
    log = fake_cli(version="1.11.0")
    assert inspect_install("pi").unavailable == "harness-unsupported-version"
    assert not log.exists()


@pytest.mark.parametrize("behavior,reason", [
    ("invalid", "invalid-json"), ("exit", "process-failed"), ("tool", "isolation-violation"),
    ("auth", "no-usable-auth"), ("secret", "sensitive-output"), ("output-limit", "output-too-large"),
])
def test_process_failures_are_sanitized(fake_cli, capsys, behavior, reason):
    fake_cli(behavior=behavior)
    assert cli.main(["harness", "smoke", "pi"]) == 2
    out = capsys.readouterr()
    assert reason in out.err
    assert "FAKE_SECRET" not in out.err + out.out


def test_cancel_and_timeout_reap_process(fake_cli):
    log = fake_cli(behavior="timeout")
    target = resolve_target("pi")
    cancel = Event()
    with ThreadPoolExecutor() as pool:
        future = pool.submit(target.adapter.complete, target.identity, "text", "", timeout=10, cancel=cancel)
        deadline = time.monotonic() + 3
        while not log.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert log.exists()
        cancel.set()
        with pytest.raises(HarnessError, match="harness-cancelled"):
            future.result(timeout=2)
    with pytest.raises(HarnessError, match="harness-timeout"):
        target.adapter.complete(target.identity, "text again", "", timeout=0.4)
    for call in map(json.loads, log.read_text().splitlines()):
        assert not Path(call["cwd"]).exists()
        with pytest.raises(ProcessLookupError):
            os.kill(call["pid"], 0)


def test_large_input_is_rejected_before_sending_question(fake_cli):
    log = fake_cli()
    target = resolve_target("pi")
    with pytest.raises(HarnessError, match="harness-input-too-large"):
        target.adapter.complete(target.identity, "大" * 100_000, "", timeout=3)
    assert not log.exists()


def test_concurrent_calls_get_separate_working_directories(fake_cli):
    log = fake_cli()
    target = resolve_target("pi")
    with ThreadPoolExecutor() as pool:
        futures = [pool.submit(target.adapter.complete, target.identity, prompt, "", timeout=5)
                   for prompt in ("first", "second")]
        assert [future.result().content for future in futures] == ["LANTERN", "LANTERN"]
    calls = list(map(json.loads, log.read_text().splitlines()))
    assert {call["prompt"] for call in calls} == {"first", "second"}
    assert len({call["cwd"] for call in calls}) == 2


def test_text_compare_uses_existing_scorer_and_saves_identity(tmp_path, fake_cli, monkeypatch):
    log = fake_cli()
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "benchmarks.yaml").write_text("public: {min_graded_samples: 1}\n", encoding="utf-8")
    monkeypatch.setattr(public_runner, "_build_public_task", lambda *_: (
        Task(dataset=[Sample(id="synthetic", input="Synthetic text", target="LANTERN")],
             solver=generate(), scorer=match()), 1,
    ))

    def no_api_key(*_):
        pytest.fail("Harness compare must skip API credential resolution")

    monkeypatch.setattr(ModelConfig, "resolve_api_key", no_api_key)
    assert cli.main(["--root", str(tmp_path), "compare", "--harness", "pi", "--only", "gpqa_diamond", "--yes"]) == 0
    data = json.loads(next((tmp_path / "runs").glob("*.json")).read_text())
    assert data["overall_score"] == 1.0
    assert data["categories"][0]["question_scores"] == {"synthetic": 1.0}
    usage = next(iter(data["categories"][0]["model_usage"].values()))
    assert (usage["input_tokens"], usage["output_tokens"]) == (5, 1)
    assert "FAKE_SECRET" not in json.dumps(data)
    db = tmp_path / "runs" / "history.sqlite"
    with HistoryStore(db) as store:
        run, = store.query_runs()
        assert [run[k] for k in ("harness", "harness_version", "model_id", "thinking", "harness_mode")] == [
            "pi", "1.10.0", "fake/text-model", "medium", "text-no-tools",
        ]
        store.record_run({**data, "run_key": "codex-run", "model_alias": "codex-other", "harness": "codex",
                          "model_display_name": "Codex"})
        assert len(collect_series(store)) == 2
    assert len(log.read_text().splitlines()) == 1
    assert cli.main(["--root", str(tmp_path), "compare", "--harness", "pi", "--only", "coding"]) == 2
    assert len(log.read_text().splitlines()) == 1


def test_old_history_db_migration_preserves_api_rows(tmp_path):
    db = tmp_path / "history.sqlite"
    with HistoryStore(db) as store:
        store.record_run({"model_alias": "legacy", "overall_score": 0.75})
    with sqlite3.connect(db) as connection:
        for column in ("harness", "harness_version", "thinking", "harness_mode"):
            connection.execute(f"ALTER TABLE runs DROP COLUMN {column}")

    def fill(_):
        with HistoryStore(db) as store:
            assert store.query_runs()[0]["harness"] == ""

    with ThreadPoolExecutor() as pool:
        list(pool.map(fill, range(4)))
    with HistoryStore(db) as store:
        assert store.query_runs()[0]["overall_score"] == 0.75


def test_truncated_answer_stays_environment_error_after_inspect_serializes_it(tmp_path, fake_cli, monkeypatch):
    fake_cli(behavior="truncated")
    target = resolve_target("pi")
    monkeypatch.setattr(public_runner, "_build_public_task", lambda *_: (
        Task(dataset=[Sample(id="example", input="Synthetic", target="LANTERN")], solver=generate(), scorer=match()), 1,
    ))
    result = public_runner.run_public_suite(
        ModelConfig(target.alias, target.label, "pi", "", target.identity.model_id), "gpqa_diamond", {},
        log_dir=tmp_path / "inspect", harness=target, request_timeout_sec=5,
    )
    assert result["env_error_counts"] == {"sample_limit": 1}
    assert result["graded_task_count"] == result["errors"] == 0
    assert not result["score_measured"]
