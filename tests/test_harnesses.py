from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import certifi
import pytest
import yaml
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate

from benchmine import cli, public_runner
from benchmine.config import ModelConfig
from benchmine.harnesses import inspect_install, resolve_target
from benchmine.harnesses.pi import _ISOLATION
from benchmine.harnesses.process import HarnessError, ProcessScope
from benchmine.history import HistoryStore
from benchmine.web_report import collect_series

_API_TEST_AUTH = "-".join(("synthetic", "api", "auth"))


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / "calls.jsonl"

    def install(name: str = "pi", *, behavior: str = "ok", version: str = "1.10.0",
                agent: Path | None = None) -> Path:
        versions = {"codex": "codex-cli 0.177.3", "claude": "2.1.346 (Claude Code)"}
        source = textwrap.dedent(
            f"""
            import json, os, pathlib, subprocess, sys, time
            def emit(item):
                print(json.dumps(item), flush=True)
            args = sys.argv[1:]
            expected_agent = {str(agent) if agent is not None else None!r}
            if expected_agent is not None:
                assert 'PI_CODING_AGENT_DIR' not in os.environ
                assert 'SSL_CERT_FILE' not in os.environ
                assert os.getenv('PATH') == {str(bin_dir)!r}
                native_agent = pathlib.Path.home() / '.pi' / 'agent'
                assert native_agent == pathlib.Path(expected_agent)
                assert (native_agent / 'auth.json').read_text() == 'synthetic-native-auth'
            if args == ['--version']:
                print({versions.get(name, version)!r})
                raise SystemExit(0)
            if {name!r} != 'pi':
                pathlib.Path({str(log)!r}).write_text('unsupported arguments used')
                raise SystemExit(3)
            if args == ['--help']:
                print({(' '.join((*_ISOLATION, '--mode rpc --model --thinking --system-prompt --append-system-prompt')))!r})
                raise SystemExit(0)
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
                    child = None
                    if {behavior!r} == 'process-group':
                        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
                        emit(dict(**response, data=dict(disposition='started')))
                    call = dict(cwd=os.getcwd(), prompt=req['message'], pid=os.getpid(),
                                descendant=child.pid if child else None)
                    with open({str(log)!r}, 'a') as f:
                        f.write(json.dumps(call) + '\\n')
                    print('FAKE_SECRET on stderr', file=sys.stderr, flush=True)
                    if {behavior!r} in ('timeout', 'process-group'):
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


@pytest.mark.parametrize("name,version,reason", [
    ("qwen", "0.29.10", "harness-qwen-no-verified-isolated-text-mode"),
    ("kimi", "0.29.1", "harness-kimi-session-persistence-required"),
    ("kimi", "2.10.0", "harness-kimi-session-persistence-required"),
    ("qwen", "0.29.11", "harness-unsupported-version"),
    ("kimi", "2.11.0", "harness-unsupported-version"),
])
def test_qwen_and_kimi_only_probe_version(name, version, reason, fake_cli, tmp_path, monkeypatch, capsys):
    log = fake_cli(name, version=version)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    config = tmp_path / "configs"
    config.mkdir()
    (config / "benchmarks.yaml").write_text("public: {}\n", encoding="utf-8")
    assert cli.main(["harness", "list"]) == 0
    assert f"{name} {version}  {reason}" in capsys.readouterr().out
    for command in (
        ["harness", "models", name],
        ["harness", "smoke", name, "--model", "synthetic-model", "--thinking", "xhigh"],
        ["setup", "--yes", "--harness", name],
        ["compare", "--harness", name, "synthetic-model", "xhigh", "--only", "gpqa_diamond", "--yes"],
    ):
        assert cli.main(["--root", str(tmp_path), *command]) == 2
        captured = capsys.readouterr()
        assert reason in captured.err
        assert "FAKE_SECRET" not in captured.out + captured.err
    assert not log.exists()
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("name", ["qwen", "kimi"])
def test_qwen_and_kimi_missing_cli(name, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert inspect_install(name).unavailable == "harness-not-installed"


def test_launch_compare_records_refusal_without_starting_generation(tmp_path, fake_cli):
    log = fake_cli("kimi", version="0.29.1")
    config = tmp_path / "configs"
    config.mkdir()
    (config / "benchmarks.yaml").write_text("public: {}\n", encoding="utf-8")
    launch_log = tmp_path / "launch.log"
    assert cli.main([
        "--root", str(tmp_path), "launch", "--log", str(launch_log),
        "compare", "--harness", "kimi", "--only", "gpqa_diamond", "--yes",
    ]) == 0
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        output = launch_log.read_text(encoding="utf-8") if launch_log.is_file() else ""
        if "FINISHED_AT=" in output:
            break
        time.sleep(0.05)
    assert "harness-kimi-session-persistence-required" in output
    assert output.splitlines()[-1].startswith("EXIT=2 ELAPSED_SEC=")
    assert not log.exists()
    assert not (tmp_path / "runs").exists()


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


def _benchmarks(root: Path, config: str = "public: {min_graded_samples: 1}\n") -> None:
    (root / "configs").mkdir(exist_ok=True)
    (root / "configs" / "benchmarks.yaml").write_text(config, encoding="utf-8")


def _synthetic_task(*_args):
    return Task(dataset=[Sample(id="synthetic", input="Synthetic text", target="LANTERN")],
                solver=generate(), scorer=match()), 1


@pytest.fixture
def synthetic_api():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((body, self.headers.get("Authorization") == f"Bearer {_API_TEST_AUTH}"))
            payload = json.dumps({
                "id": "synthetic", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "LANTERN"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", received
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_mixed_compare_uses_effective_public_config_and_frozen_harness_scope(
    tmp_path, fake_cli, monkeypatch, capsys, synthetic_api,
):
    url, api_calls = synthetic_api
    monkeypatch.chdir(tmp_path)
    _benchmarks(tmp_path, "public: {min_graded_samples: 1, ifbench: {enabled: false}, ceval_hard: {enabled: false}}\n")
    api_cfg = {"base_url": url, "model": "synthetic-api", "api_key_env": "BENCHMINE_TEST_API_KEY"}
    (tmp_path / "configs" / "models.yaml").write_text(yaml.safe_dump({"models": {"local-api": api_cfg}, "judge": api_cfg}))
    personal = tmp_path / "private"
    personal.mkdir()
    override = personal / "local.yaml"
    override.write_text("runs_dir: alternate-runs\npublic: {gpqa_diamond: {enabled: false}}\n")
    (personal / "private.yaml").write_text("tasks: [{prompt: SYNTHETIC_PRIVATE_MARKER}]\n")

    home = tmp_path / "home"
    agent = home / ".pi" / "agent"
    agent.mkdir(parents=True)
    (agent / "auth.json").write_text("synthetic-native-auth")
    log = fake_cli(agent=agent)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("HOME", str(home))
    for key in ("PI_CODING_AGENT_DIR", "SSL_CERT_FILE", "BENCHMINE_TEST_API_KEY", "LOCAL_API_API_KEY"):
        # Register restoration even though load_dotenv_files updates os.environ directly.
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    dotenv_agent = tmp_path / "dotenv-agent"
    cfg_reads = []

    def build_task(suite, *_args):
        cfg_reads.append(suite)
        return _synthetic_task()

    monkeypatch.setattr(public_runner, "_build_public_task", build_task)
    command = ["--root", str(tmp_path)]
    compare = command + ["compare", "local-api", "--harness", "pi", "--yes"]
    assert cli.main(compare + ["--only", "gpqa_diamond"]) == 2
    assert "公开类目已停用" in capsys.readouterr().err
    assert not api_calls and not log.exists() and not cfg_reads
    assert cli.main(compare) == 0
    assert not api_calls and not log.exists() and not cfg_reads

    override.write_text("runs_dir: alternate-runs\npersonal: {instruction_following_file: private/private.yaml}\n")
    (personal / ".env").write_text(
        f"PI_CODING_AGENT_DIR={dotenv_agent}\nSSL_CERT_FILE={certifi.where()}\n"
        f"BENCHMINE_TEST_API_KEY={_API_TEST_AUTH}\n"
    )
    assert cli.main(compare + ["--only", "gpqa_diamond"]) == 0
    assert os.environ["PI_CODING_AGENT_DIR"] == str(dotenv_agent)
    assert len(api_calls) == 1 and api_calls[0][1]
    assert cfg_reads == ["gpqa_diamond", "gpqa_diamond"]
    call, = log.read_text().splitlines()
    assert json.loads(call)["prompt"] == "Synthetic text"
    assert not (tmp_path / "runs").exists()
    runs = tmp_path / "alternate-runs"
    results = [json.loads(path.read_text()) for path in runs.glob("*.json")]
    assert len(results) == 2 and all(data["overall_score"] == 1.0 for data in results)
    assert len({data["bench_fingerprint"] for data in results}) == 1
    pi = next(data for data in results if data.get("harness") == "pi")
    assert cli.main(command + ["history", pi["model_alias"]]) == 0
    assert cli.main(command + ["report", pi["model_alias"]]) == 0
    assert (runs / "history.sqlite").is_file()
    assert any(path.name.startswith("report-") for path in runs.glob("*.html"))
    captured = capsys.readouterr()
    for marker in ("synthetic-native-auth", _API_TEST_AUTH, "SYNTHETIC_PRIVATE_MARKER"):
        assert marker not in captured.out + captured.err + json.dumps(results)


def test_process_scope_keeps_caller_search_path_when_dotenv_supplies_path(tmp_path, monkeypatch):
    caller = tmp_path / "caller"
    caller.mkdir()
    exe = caller / "pi"
    exe.touch(mode=0o755)
    # An unset PATH must freeze the default search, not consult later dotenv entries.
    monkeypatch.delenv("PATH", raising=False)
    scope = ProcessScope.capture(("PI_CODING_AGENT_DIR",))
    monkeypatch.setenv("PATH", str(caller))
    assert scope.which("pi") != str(exe)
    assert scope.environment["PATH"] == os.defpath


def _eventually(read, *, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := read():
            return value
        time.sleep(0.025)
    pytest.fail("subprocess did not reach the expected state")


def _process_running(pid: int) -> bool:
    status = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], check=False,
                            capture_output=True, text=True, timeout=2).stdout.strip()
    # The OS may retain adopted zombies briefly after the whole group is killed.
    return bool(status) and not status.startswith("Z")


@pytest.mark.parametrize("entry,interrupt", [
    ("compare", signal.SIGINT), ("compare", signal.SIGTERM), ("launch", signal.SIGTERM),
])
def test_command_signals_reap_active_rpc_group(tmp_path, fake_cli, entry, interrupt):
    calls = fake_cli(behavior="process-group")
    _benchmarks(tmp_path)
    # Patch only dataset construction in the new BenchMine interpreter. The
    # launcher, scoring, subprocess communication and cancellation are real.
    (tmp_path / "sitecustomize.py").write_text(textwrap.dedent("""\
        import sys
        if 'compare' in sys.orig_argv and 'benchmine.cli' in sys.orig_argv and 'launch' not in sys.orig_argv:
            from benchmine import public_runner
            from inspect_ai import Task
            from inspect_ai.dataset import Sample
            from inspect_ai.scorer import match
            from inspect_ai.solver import generate

            def synthetic(*args):
                return Task(dataset=[Sample(id='synthetic', input='Synthetic text', target='LANTERN')],
                            solver=generate(), scorer=match()), 1

            public_runner._build_public_task = synthetic
        """))
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    command = [sys.executable, "-m", "benchmine.cli", "--root", str(tmp_path)]
    compare = ["compare", "--harness", "pi", "--only", "gpqa_diamond", "--yes"]
    child = wrapper = info = None
    try:
        if entry == "launch":
            log = tmp_path / "launch.log"
            started = subprocess.run(command + ["launch", "--log", str(log)] + compare, env=env, cwd=tmp_path,
                                     capture_output=True, text=True, check=True, timeout=12)
            match_pid = re.search(r"PID=(\d+)", started.stdout)
            assert match_pid is not None
            wrapper = int(match_pid[1])
            pid = wrapper
        else:
            child = subprocess.Popen(command + compare, env=env, cwd=tmp_path,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            pid = child.pid

        def read_call():
            if calls.is_file() and (line := calls.read_text()).endswith("\n"):
                return json.loads(line)
            return None

        info = _eventually(read_call, timeout=15)
        assert _process_running(info["pid"]) and _process_running(info["descendant"])
        os.kill(pid, interrupt)
        if child is not None:
            child.communicate(timeout=6)
            assert child.returncode == 128 + interrupt
        else:
            _eventually(lambda: re.search(r"^EXIT=143 .* FINISHED_AT=", log.read_text(), re.MULTILINE), timeout=6)
        _eventually(lambda: not _process_running(info["pid"]) and not _process_running(info["descendant"]))
        assert not Path(info["cwd"]).exists()
    finally:
        if info and (_process_running(info["pid"]) or _process_running(info["descendant"])):
            with suppress(ProcessLookupError):
                os.killpg(info["pid"], signal.SIGKILL)
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=3)
        if wrapper and _process_running(wrapper):
            with suppress(ProcessLookupError):
                os.killpg(wrapper, signal.SIGKILL)


def test_text_compare_uses_existing_scorer_and_saves_identity(tmp_path, fake_cli, monkeypatch):
    log = fake_cli()
    _benchmarks(tmp_path)
    monkeypatch.setattr(public_runner, "_build_public_task", _synthetic_task)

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
