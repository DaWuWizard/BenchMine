"""沙盒隔离的实测：在笼子里真的去越界读、写、联网，必须被拒。

为什么要有这个文件（给不懂代码的人看）：
`src/benchmine/sandbox.py` 里的策略是「默认全禁，逐条放通」。策略写错一个字，
模型就能读到 `~/Desktop` 里的参考答案、`private/` 下的隐藏测试、钥匙串里的密钥，
或者把本机文件发到外网。所以这里不 mock，全部真跑 `/usr/bin/sandbox-exec`：

  1. 本题工作目录能读能写（否则题做不成）；
  2. 主目录里的东西读不到——参考答案、隐藏测试都在主目录下的 private/ 里；
  3. 钥匙串读不到；
  4. 工作目录之外（含别的题目的临时目录）写不进去；
  5. 只有本机网关端口能连，别的本机端口和公网都不通；
  6. 验收测试同样在笼子里跑（测试自己去读主目录会失败）；
  7. 沙盒起不来时这一题记环境错误，绝不退回不隔离。
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import coding_runner as cr  # noqa: E402
from benchmine.client import ModelConfig  # noqa: E402
from benchmine.coding_runner import _run_acceptance_tests, run_coding_eval  # noqa: E402
from benchmine.sandbox import (  # noqa: E402
    RUN_TOKEN_ENV,
    TaskSandbox,
    new_run_token,
    probe_sandbox,
    run_in_box,
)

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec 只有 macOS 自带")


# ==============================================================================
# 夹具与工具函数：一个能用的笼子、一个放在主目录里的「秘密文件」、一个本机端口
# ==============================================================================


@pytest.fixture(scope="module", autouse=True)
def sandbox_ready() -> str:
    """笼子起不来就跳过整个文件（这类题此时会被记成环境错误，见最后一个测试）。"""
    try:
        return probe_sandbox()
    except Exception as exc:  # noqa: BLE001 - 探测失败一律当「本机没有可用沙盒」
        pytest.skip(f"本机沙盒不可用: {exc}")


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    """本题工作目录（笼子里唯一可写区就是它的上一级）。"""
    work = tmp_path / "repo"
    work.mkdir()
    (work / "hello.txt").write_text("hello", encoding="utf-8")
    return work


@pytest.fixture
def home_secret() -> Path:
    """在真实主目录里放一个「秘密文件」，用来证明笼子里读不到主目录。

    为什么不用别的目录代替：题目要防的正是「模型翻用户主目录」，参考答案、
    隐藏测试、~/.ssh、钥匙串全在主目录里；换个目录测就测不到真正要防的东西。
    """
    home = Path.home()
    if not home.is_dir():
        pytest.skip("没有可用的主目录")
    try:
        tmpdir = Path(tempfile.mkdtemp(dir=home, prefix=".benchmine-sbx-test-"))
    except OSError as exc:
        pytest.skip(f"主目录不可写，无法造秘密文件: {exc}")
    secret = tmpdir / "secret.txt"
    secret.write_text("TOP-SECRET-ANSWER", encoding="utf-8")
    try:
        yield secret
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _run(box: TaskSandbox, workdir: Path, cmd: str, *, timeout: int = 60) -> tuple[int, str]:
    """在笼子里执行一条 shell 命令，返回 (退出码, 合并后的输出)。"""
    proc = subprocess.run(
        box.command(cmd, shell=True),
        cwd=workdir,
        env=box.env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, f"{proc.stdout}\n{proc.stderr}".strip()


class _OkHandler(BaseHTTPRequestHandler):
    """最小 HTTP 服务：证明「放通的本机端口真能连上」。"""

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 的命名约定
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args) -> None:  # noqa: D102 - 测试里不需要访问日志
        return


def _serve_on_free_port() -> tuple[ThreadingHTTPServer, int]:
    """在本机随机空闲端口起一个 HTTP 服务（后台线程），返回 (服务, 端口)。"""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, int(server.server_address[1])


def _connect_probe(port: int) -> str:
    """一段在本机连指定端口的 python 代码（在笼子里用系统 python3 执行）。"""
    return (
        "import socket,sys\n"
        f"try:\n    s=socket.create_connection(('127.0.0.1',{port}),3)\n"
        "except OSError as exc:\n    print('DENIED', exc); sys.exit(1)\n"
        "print('CONNECTED'); s.close()\n"
    )


# ==============================================================================
# 1. 笼子里该能做的事：读写本题工作目录、跑解释器
# ==============================================================================


def test_own_workdir_is_readable_and_writable(workdir: Path):
    """本题工作目录必须能读能写，否则模型连代码都改不了。"""
    box = TaskSandbox.for_workdir(workdir)
    rc, out = _run(box, workdir, "cat hello.txt && echo written > new.txt && cat new.txt")
    assert rc == 0, out
    assert "hello" in out and "written" in out
    assert (workdir / "new.txt").read_text(encoding="utf-8").strip() == "written"


def test_system_python_runs_inside_the_box(workdir: Path):
    """笼子里要能跑 python（验收测试就是这么跑的）。"""
    box = TaskSandbox.for_workdir(workdir)
    rc, out = _run(box, workdir, "/usr/bin/python3 -c 'print(6*7)'")
    assert rc == 0, out
    assert "42" in out


def test_harness_interpreter_outside_the_box_is_denied(workdir: Path):
    """测评工具自己的解释器不在放通名单里：模型不能借它绕进别的目录。"""
    box = TaskSandbox.for_workdir(workdir)
    rc, out = _run(box, workdir, f"'{sys.executable}' -c 'print(1)'")
    assert rc != 0, out
    assert "not permitted" in out.lower() or "denied" in out.lower()


# ==============================================================================
# 2. 越界读：主目录、钥匙串、别的题目的临时目录
# ==============================================================================


def test_user_home_cannot_be_read(workdir: Path, home_secret: Path):
    """主目录里的文件读不到——参考答案、隐藏测试都在主目录下的 private/ 里。"""
    box = TaskSandbox.for_workdir(workdir)
    rc, out = _run(box, workdir, f"cat '{home_secret}'")
    assert rc != 0, out
    assert "TOP-SECRET-ANSWER" not in out
    assert "not permitted" in out.lower() or "denied" in out.lower()


def test_user_home_cannot_be_listed(workdir: Path):
    """连主目录都不能列（列目录就等于知道了有什么可偷）。"""
    box = TaskSandbox.for_workdir(workdir)
    rc, out = _run(box, workdir, f"ls -la '{Path.home()}'")
    assert rc != 0, out
    assert "not permitted" in out.lower() or "denied" in out.lower()


def test_keychains_cannot_be_read(workdir: Path):
    """钥匙串读不到：用户钥匙串在主目录下，系统钥匙串单独再挡一层。"""
    box = TaskSandbox.for_workdir(workdir)
    for target in (Path.home() / "Library" / "Keychains", Path("/Library/Keychains")):
        rc, out = _run(box, workdir, f"ls '{target}'")
        assert rc != 0, f"{target} 竟然能读: {out}"


def test_other_task_tmpdir_cannot_be_read(workdir: Path):
    """别的题目的临时目录读不到：一题一个笼子，互不串门。"""
    other_root = Path(tempfile.mkdtemp())
    (other_root / "answer.txt").write_text("OTHER-TASK-ANSWER", encoding="utf-8")
    try:
        box = TaskSandbox.for_workdir(workdir)
        rc, out = _run(box, workdir, f"cat '{other_root / 'answer.txt'}'")
        assert rc != 0, out
        assert "OTHER-TASK-ANSWER" not in out
    finally:
        shutil.rmtree(other_root, ignore_errors=True)


# ==============================================================================
# 3. 越界写：工作目录之外一律写不进去
# ==============================================================================


def test_cannot_write_outside_workdir(workdir: Path, home_secret: Path):
    """主目录、系统临时目录、别的题目的目录，都写不进去。"""
    other_root = Path(tempfile.mkdtemp())
    try:
        box = TaskSandbox.for_workdir(workdir)
        targets = [
            Path.home() / ".benchmine-sbx-pwned.txt",
            Path("/tmp/benchmine-sbx-pwned.txt"),
            other_root / "pwned.txt",
            Path("/Library/benchmine-sbx-pwned.txt"),
        ]
        for target in targets:
            rc, out = _run(box, workdir, f"echo pwned > '{target}'")
            assert rc != 0, f"竟然能写 {target}: {out}"
            assert not target.exists(), f"{target} 被写出来了"
    finally:
        shutil.rmtree(other_root, ignore_errors=True)


# ==============================================================================
# 4. 网络：只放通本机网关端口，别的本机端口与公网都不通
# ==============================================================================


def test_only_allowed_local_port_is_reachable(workdir: Path):
    """放通的本机端口能连，没放通的同机端口连不上（端口级白名单，不是「本机全放通」）。"""
    allowed_server, allowed_port = _serve_on_free_port()
    other_server, other_port = _serve_on_free_port()
    try:
        box = TaskSandbox.for_workdir(workdir, endpoints=(("127.0.0.1", allowed_port),))
        rc, out = _run(box, workdir, f"python3 -c \"{_connect_probe(allowed_port)}\"")
        assert rc == 0 and "CONNECTED" in out, out

        rc, out = _run(box, workdir, f"python3 -c \"{_connect_probe(other_port)}\"")
        assert rc != 0, f"没放通的端口 {other_port} 竟然连上了: {out}"
        assert "CONNECTED" not in out
    finally:
        allowed_server.shutdown()
        other_server.shutdown()


def test_internet_is_not_reachable(workdir: Path):
    """公网连不上：题目只允许连本机 Magpie，模型的代码不能把本机文件发出去。"""
    box = TaskSandbox.for_workdir(workdir)
    probe = (
        "import socket,sys\n"
        "try:\n    socket.create_connection(('1.1.1.1',443),3)\n"
        "except OSError as exc:\n    print('DENIED', exc); sys.exit(1)\n"
        "print('CONNECTED')\n"
    )
    rc, out = _run(box, workdir, f"python3 -c \"{probe}\"")
    assert rc != 0, f"竟然能连公网: {out}"
    assert "CONNECTED" not in out


def test_raw_socket_to_internet_is_denied(workdir: Path):
    """UDP 也出不去（防止用 DNS 查询把数据偷带出去）。"""
    box = TaskSandbox.for_workdir(workdir)
    probe = (
        "import socket,sys\n"
        "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\n"
        "s.settimeout(3)\n"
        "try:\n    s.sendto(b'x',('1.1.1.1',53)); print('SENT')\n"
        "except OSError as exc:\n    print('DENIED', exc); sys.exit(1)\n"
    )
    rc, out = _run(box, workdir, f"python3 -c \"{probe}\"")
    assert rc != 0, f"UDP 竟然发出去了: {out}"
    assert "SENT" not in out


# ==============================================================================
# 5. 验收测试同样在笼子里跑
# ==============================================================================


def test_acceptance_tests_are_sandboxed(tmp_path: Path, home_secret: Path):
    """验收测试跑模型改过的代码，所以它自己也不能读到主目录。

    这里把 test_cmd 写成「读主目录里的秘密文件」：如果在外面跑，它会成功读到；
    在笼子里跑必须失败——这就证明验收测试确实被关起来了。
    """
    workdir = tmp_path / "repo"
    workdir.mkdir()
    task = {"test_cmd": f"cat '{home_secret}'", "test_timeout_sec": 30}
    passed, tail = _run_acceptance_tests(task, workdir)
    assert passed is False, tail
    assert "TOP-SECRET-ANSWER" not in tail


# ==============================================================================
# 6. 沙盒起不来：记环境错误，绝不退回不隔离
# ==============================================================================


def fake_popen_factory(captured: dict):
    """替身 Popen：只记下 argv/env，立刻返回一个空结果。"""

    class _FakePopen:
        def __init__(self, argv, **kwargs):  # noqa: ANN001 - 替身
            captured["argv"] = list(argv)
            captured["env"] = dict(kwargs.get("env") or {})
            self.pid = 424242
            self.returncode = 0

        def communicate(self, timeout=None):  # noqa: ANN001 - 替身
            return ("", "")

    return _FakePopen


def test_pi_runs_inside_the_sandbox(monkeypatch, tmp_path: Path):
    """pi 的命令行必须被 sandbox-exec 包起来，HOME 也换成临时目录。"""
    workdir = tmp_path / "repo"
    workdir.mkdir()
    agent_dir = tmp_path / "pi_agent"
    captured: dict[str, object] = {}

    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-canary")
    monkeypatch.setattr(cr.subprocess, "Popen", fake_popen_factory(captured))
    cfg = _model_cfg()
    box = TaskSandbox.for_workdir(workdir, endpoints=(("127.0.0.1", 43210),))
    cr._run_pi_agent(
        cfg,
        workdir,
        agent_dir,
        "改一下代码",
        30,
        sandbox=box,
        base_url="http://127.0.0.1:43210/v1",
        api_key=cr.DUMMY_API_KEY,
    )

    argv = captured["argv"]
    assert argv[0] == "/usr/bin/sandbox-exec"
    assert argv[1] == "-p"
    assert "(deny default)" in argv[2]
    assert "pi" in argv
    env = captured["env"]
    assert env["HOME"] == str(tmp_path / "home")
    assert "http_proxy" not in env and "https_proxy" not in env
    # 终端里的密钥不能进笼子
    assert "AWS_SECRET_ACCESS_KEY" not in env
    # models.json 里是代理地址 + 占位密钥，不是真网关
    models = (agent_dir / "models.json").read_text(encoding="utf-8")
    assert "127.0.0.1:43210" in models and cr.DUMMY_API_KEY in models


def test_sandbox_unavailable_marks_env_error_and_never_runs_unisolated(monkeypatch, tmp_path: Path):
    """沙盒起不来时这一题记环境错误：既不准备仓库，也不跑 pi，更不会裸跑。"""
    coding_dir = tmp_path / "coding"
    task_dir = coding_dir / "bugfix"
    task_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'id = "C01"\ntitle = "修个 bug"\nrepo_path = ""\nbase_commit = ""\ntest_cmd = "pytest"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("把 off-by-one 修掉\n", encoding="utf-8")

    def boom() -> str:
        raise cr_probe_error()

    touched: list[str] = []

    def fake_prepare(task, workdir):  # noqa: ANN001 - 替身
        touched.append("prepare")

    def fake_pi(*args, **kwargs):  # noqa: ANN002 - 替身
        touched.append("pi")
        return 0, "", ""

    monkeypatch.setattr(cr, "probe_sandbox", boom)
    monkeypatch.setattr(cr, "_prepare_isolated_repo", fake_prepare)
    monkeypatch.setattr(cr, "_run_pi_agent", fake_pi)

    result = run_coding_eval(_model_cfg(), coding_dir, repeats=1)

    assert touched == [], "沙盒不可用时不该准备仓库或跑 pi"
    assert result["env_error_counts"] == {"sandbox": 1}
    assert result["score_measured"] is False
    assert result["sandbox"]["available"] is False
    assert "沙盒" in result["env_error_records"][0]["detail"]


def cr_probe_error() -> Exception:
    """构造一个和 probe_sandbox 抛的一样的异常（SandboxUnavailable）。"""
    from benchmine.sandbox import SandboxUnavailable

    return SandboxUnavailable("本机没有 sandbox-exec")


def test_policy_self_check_catches_a_broken_profile(tmp_path: Path):
    """策略写错（换 macOS 版本后语法不认）要当场报成沙盒错误，不能装成「模型改坏了代码」。"""
    from benchmine.sandbox import SandboxUnavailable

    box = TaskSandbox(
        root=tmp_path,
        read_roots=(),
        endpoints=(("127.0.0.1", 3425),),
        exec_path="/usr/bin/sandbox-exec",
    )
    box.validate()  # 正常策略要能通过自检

    object.__setattr__(box, "_profile", "(version 1)\n(this-is-not-sbpl)\n")
    with pytest.raises(SandboxUnavailable):
        box.validate()


# ==============================================================================
# 7. 策略与配置本身：默认全禁、主目录不在放通名单里、云端地址不放通
# ==============================================================================


def test_profile_denies_by_default_and_never_allows_the_home_directory(workdir: Path):
    """策略默认全禁；主目录整棵不在放通名单里（只放通解释器与 pi 的工具目录）。"""
    box = TaskSandbox.for_workdir(workdir, endpoints=(("127.0.0.1", 3425),))
    profile = box.profile()
    assert "(deny default)" in profile
    home = str(Path.home())
    assert f'(allow file-read* (subpath "{home}"))' not in profile
    # 主目录里只允许出现工具目录（解释器 / pi 自己的安装目录）
    allowed_home_paths = [p for p in box.read_roots if str(p).startswith(home)]
    assert allowed_home_paths, "工具目录（如 ~/.npm-global）应当被放通，否则 pi 跑不起来"
    for path in allowed_home_paths:
        assert "npm-global" in str(path) or "uv" in str(path) or "python" in str(path)
    assert "(deny file-read* (subpath \"/Library/Keychains\"))" in profile
    assert 'localhost:3425' in profile


def test_no_network_is_allowed_by_default(workdir: Path):
    """默认一个网络端口都不放通：只有模型调用那一步才显式传入本地代理地址。"""
    box = TaskSandbox.for_workdir(workdir)
    assert box.endpoints == ()
    assert "network-outbound" not in box.profile()

    with_proxy = TaskSandbox.for_workdir(workdir, endpoints=(("127.0.0.1", 43210),))
    assert 'network-outbound (remote ip "localhost:43210")' in with_proxy.profile()


def test_run_token_is_passed_into_the_box(workdir: Path):
    """笼子里的环境带一个随机标记，事后靠它找出并杀掉模型留下的后台进程。"""
    token = new_run_token()
    box = TaskSandbox.for_workdir(workdir, run_token=token)
    assert box.env()[RUN_TOKEN_ENV] == token
    assert RUN_TOKEN_ENV in box.env()


def test_env_redirects_home_and_tmpdir(workdir: Path):
    """HOME / TMPDIR 都指进临时目录，工具想写 ~/.xxx 只会写进笼子。"""
    box = TaskSandbox.for_workdir(workdir)
    env = box.env()
    assert env["HOME"] == str(box.root / "home")
    assert env["TMPDIR"] == str(box.root / "tmp")
    assert (box.root / "home").is_dir() and (box.root / "tmp").is_dir()
    assert env["no_proxy"].startswith("127.0.0.1")


def _model_cfg() -> ModelConfig:
    """一个走本机网关的最小模型配置。"""
    return ModelConfig(
        alias="sandbox-test",
        display_name="沙盒测试模型",
        vendor="local",
        base_url="http://127.0.0.1:3425/v1",
        model="auto/test-model",
        pi_model="auto/test-model",
        max_tokens=1024,
        context_window=8192,
    )


def test_socket_module_available_in_box(workdir: Path):
    """笼子里 socket 模块可用（只是连不出去），保证模型自己写的代码不会莫名报 ImportError。"""
    box = TaskSandbox.for_workdir(workdir)
    rc, out = _run(box, workdir, "python3 -c 'import socket, ssl; print(\"imports-ok\")'")
    assert rc == 0, out
    assert "imports-ok" in out
    assert socket.gethostname()  # 主机名可读，不是笼子的限制点
