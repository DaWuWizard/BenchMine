"""macOS sandbox-exec 沙盒执行器：跑模型自己写出来的代码，断网、读不到用户主目录。

为什么要这个模块（给不懂代码的人看）：
IFEvalCode 这类题会「让模型写一段代码，然后我们真的把它跑起来」。
模型写的代码是外人写的代码——它可能删文件、读你的密钥、把题目内容发到网上。
所以这里用 macOS 自带的 `sandbox-exec` 把执行关进笼子：
  * 不许联网（网络全禁，连不上任何地址）；
  * 读不到用户主目录（~/.ssh、~/.aws、私人题库 private/ 全部读不到）；
  * 只能写一个临时工作目录，跑完就删。

为什么不用 Docker：官方 inspect_evals 的 IFEvalCode 用 Docker 镜像跑，Apple Silicon 上
要模拟 x86_64、慢且要常驻 Docker Desktop；本机已经有一层更轻的沙盒可用。
但**绝不**在没有沙盒的机器上直接跑（见 run_in_sandbox：找不到 sandbox-exec 就拒绝执行，
由上层记成环境错误，不算模型答错）。

数据流向：
  待跑代码 + 工作目录 -> 生成 SBPL 策略 -> sandbox-exec 执行 -> (是否通过, 输出, 原因)
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# 沙盒不可用 / 起不来时用的错误标记：上层靠它在 scoring 里归成 tool_failure 环境错误，
# 而不是把「沙盒没跑起来」算成模型答错。
SANDBOX_UNAVAILABLE = "sandbox 不可用"

# 完成口令的可信启动器：口令从环境变量读，**在模型代码 exec 之前 pop 掉**，并且模型代码
# 在独立的 globals 里执行，源码里既没有口令字面量也读不到那个环境变量。
# 模型若用 sys._getframe() 顺着调用栈翻仍能拿到（同进程攻击），文档里如实写明。
_MARKER_DRIVER = '''\
"""可信启动器：口令只在函数局部变量里，模型代码在独立的 __main__ 模块里跑。"""
import os
import sys
import types

_token = os.environ.pop("BENCHMINE_COMPLETION_MARKER", "")
_source = sys.argv[1]


def _run(_marker):
    with open(_source, encoding="utf-8") as _f:
        _code = compile(_f.read(), _source, "exec")
    # pickle 自定义类要在 sys.modules['__main__'] 里找到类，所以给它一个真正的模块。
    # 口令只留在 _run 的局部变量（同进程翻栈仍可能偷到，README 如实写明）。
    _main = types.ModuleType("__main__")
    _main.__file__ = _source
    sys.modules["__main__"] = _main
    exec(_code, _main.__dict__)
    print(_marker, flush=True)


_run(_token)
'''


@dataclass(frozen=True)
class SandboxResult:
    """一次沙盒执行的结果。"""

    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    unavailable: bool = False
    reason: str = ""

    def detail(self, limit: int = 600) -> str:
        """给人看的一句话说明（失败时带上输出尾巴）。"""
        if self.reason:
            return self.reason
        text = (self.stderr or self.stdout or "").strip()
        return text[-limit:]


def sandbox_available() -> bool:
    """本机能不能用 sandbox-exec 关笼子（只有 macOS 有）。"""
    if sys.platform != "darwin":
        return False
    return shutil.which("sandbox-exec") is not None


def _decode(raw: bytes | None) -> str:
    """把子进程输出解成字符串：不是 UTF-8 就替换成占位符，绝不抛异常。

    模型代码打印乱码时（比如直接写 \xff 到 stdout），以前解码会抛
    UnicodeDecodeError，堆栈里又恰好带 timeout 字样，结果被当成「超时」从分母剔除、
    分数虚高。这里换成替换解码：乱码原样变成 \ufffd，该判没过就判没过。
    """
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def _python_version_key(path: str) -> tuple[int, ...]:
    """从解释器路径里抠出版本号，用来挑最新那个（3.12 > 3.9）。"""
    parts: list[int] = []
    for chunk in Path(path).parts:
        for piece in chunk.replace("-", ".").split("."):
            if piece.isdigit():
                parts.append(int(piece))
    return tuple(parts)


def _candidate_pythons() -> list[str]:
    """本机可能可用的 python3 解释器（优先系统/框架里的，不用 home 里的 venv）。"""
    found: list[str] = []
    framework = Path("/Library/Frameworks/Python.framework/Versions")
    if framework.is_dir():
        for version_dir in framework.iterdir():
            for name in ("python3", f"python{version_dir.name}"):
                candidate = version_dir / "bin" / name
                if candidate.is_file():
                    found.append(str(candidate))
    for path in ("/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"):
        if Path(path).is_file():
            found.append(path)
    return found


def pick_python_bin(explicit: str = "") -> str:
    """挑一个跑沙盒代码的解释器：显式配置优先，否则挑本机版本最高的系统 python3。

    为什么不用当前进程的 sys.executable：venv 里的解释器通常装在用户主目录
    （如 ~/.local/share/uv/python/...），沙盒默认禁读 home，用它就得给 home 开口子。
    用系统 python 既不用开口子，也让「同一台机器上所有模型跑同一套代码」更稳定。
    """
    if explicit:
        return explicit
    candidates = _candidate_pythons()
    if not candidates:
        return sys.executable
    return max(candidates, key=_python_version_key)


def _under_home(path: str, home: str) -> bool:
    """这个路径在用户主目录里吗（主目录整体禁读，要单独放行的才需要问）。"""
    try:
        return os.path.commonpath([os.path.realpath(path), home]) == home
    except ValueError:
        return False


# 系统目录：解释器、标准库、动态库、时区/语言数据都在这些地方，必须能读。
# 除了这些和本次工作目录，其它一概读不到（别的进程的临时文件、/Users/Shared、外接盘）。
_SYSTEM_READ_SUBPATHS = (
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library",
    "/opt",
    "/private/var/db/dyld",
)

# 读这几个字符设备不会泄露用户数据，但解释器/随机数/标准流要用。
_SYSTEM_READ_LITERALS = (
    "/dev/null",
    "/dev/urandom",
    "/dev/random",
    "/dev/zero",
)


# 只放行这几个 sysctl 名字：解释器启动与 os.uname()/platform 要用。
# 为什么不能直接 (allow sysctl-read)：sysctl 一放开，模型代码就能用
# sysctl(KERN_PROCARGS2) 读到**别的进程**的启动参数与环境变量（API 密钥就在里面），
# 而且这条路径不受 process-info 规则约束。按名字只放行这几个无害项就挡住了。
_SYSTEM_SYSCTL_NAMES = (
    "kern.ostype",
    "kern.osrelease",
    "kern.osversion",
    "kern.version",
    "kern.hostname",
    "hw.machine",
    "hw.model",
    "hw.ncpu",
    "hw.cputype",
    "hw.cpusubtype",
    "hw.cpufamily",
    "hw.logicalcpu",
    "hw.logicalcpu_max",
    "hw.physicalcpu",
    "hw.physicalcpu_max",
    "hw.memsize",
    "hw.pagesize",
    "hw.tbfrequency",
    "vm.loadavg",
)


def _interpreter_read_allow(python_bin: str, home: str) -> list[str]:
    """解释器若装在 home 里，把它自己和它的标准库目录单独放行（否则连解释器都起不来）。"""
    paths: set[str] = {python_bin, os.path.realpath(python_bin)}
    try:
        probe = subprocess.run(
            [python_bin, "-c", "import sys;print(sys.prefix);print(sys.base_prefix)"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in probe.stdout.split():
            paths.add(line)
            paths.add(os.path.realpath(line))
    except (OSError, subprocess.SubprocessError):
        pass
    return sorted({os.path.realpath(p) for p in paths if p and _under_home(p, home)})


def _quote(path: str) -> str:
    """SBPL 里的路径字符串转义（含引号/反斜杠的路径直接拒绝，宁可不跑）。"""
    if '"' in path or "\\" in path:
        raise ValueError(f"沙盒策略不支持这种路径：{path}")
    return f'"{path}"'


def build_profile(workdir: Path, *, python_bin: str = "") -> str:
    """生成一份 sandbox-exec 策略：默认全禁，再按需开口子。

    开口子的顺序有讲究（SBPL 里后写的规则覆盖先写的）：
      1. 默认拒绝一切（包括读文件）；
      2. 只放行系统目录与工作目录的读（不是「先全放再禁 home」——
         那样 /Users/Shared、外接盘、别的进程的临时文件全都读得到）；
      3. 不许分叉：模型代码偷偷 fork 出去的后台进程会活过父进程；
      4. 不许读别的进程的信息（环境变量里往往就放着 API 密钥），
         只允许读沙盒里自己的进程；
      5. 只允许写工作目录和 /dev/null；
      6. 最后再显式禁一次网络（deny default 已经禁了，写明是为了让人一眼看到）。
    """
    home = os.path.realpath(os.path.expanduser("~"))
    real_workdir = os.path.realpath(str(workdir))
    lines = [
        "(version 1)",
        "(deny default)",
        # 解释器要能被 sandbox-exec exec 起来，但跑起来之后不许再分叉
        "(allow process-exec)",
        "(deny process-fork)",
    ]
    lines.append("(allow sysctl-read " + " ".join(f'(sysctl-name "{name}")' for name in _SYSTEM_SYSCTL_NAMES) + ")")
    for path in _SYSTEM_READ_SUBPATHS:
        lines.append(f"(allow file-read* (subpath {_quote(path)}))")
    # 根目录本身要放行（只这一层）：进程启动时要 stat 一下 "/"，不给就 dyld 直接 abort。
    # 这只能看到根下有哪些名字（/Users、/tmp …），读不到里面任何内容。
    lines.append('(allow file-read* (literal "/"))')
    for literal in _SYSTEM_READ_LITERALS:
        lines.append(f"(allow file-read* (literal {_quote(literal)}))")
    allow_read = [real_workdir]
    if python_bin:
        allow_read.extend(_interpreter_read_allow(python_bin, home))
    for path in allow_read:
        lines.append(f"(allow file-read* (subpath {_quote(path)}))")
    lines.append(
        "(allow file-write* "
        f"(subpath {_quote(real_workdir)}) "
        '(literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))'
    )
    lines.append("(deny network*)")
    # 别的进程的环境变量/启动参数就藏在 process-info 里，先全禁，再只放行沙盒内的自己
    lines.append("(deny process-info*)")
    lines.append("(allow process-info* (target same-sandbox))")
    return "\n".join(lines) + "\n"


def _interpreter_problem(argv: list[str]) -> str:
    """要跑的程序本身就不在 / 不可执行时返回一句说明（这是工具坏了，不是模型答错）。"""
    if not argv:
        return "没有要执行的命令"
    target = argv[0]
    if os.sep not in target:
        found = shutil.which(target)
        if not found:
            return f"找不到要执行的程序 {target}"
        target = found
    path = Path(target)
    if not path.is_file():
        return f"解释器/程序不存在：{target}"
    if not os.access(str(path), os.X_OK):
        return f"解释器/程序不可执行：{target}"
    return ""


def _kill_process_group(pid: int) -> None:
    """把沙盒里那棵进程树整组杀掉（防模型代码留后台进程）。

    subprocess 只等直接子进程，fork 出去的后台进程会活过父进程；
    跑在独立 session 里就可以用 killpg 一把收掉。
    """
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_in_sandbox(
    argv: list[str],
    *,
    workdir: Path,
    python_bin: str = "",
    timeout_sec: float = 30.0,
    env_extra: dict[str, str] | None = None,
    required_stdout_marker: str = "",
) -> SandboxResult:
    """在 sandbox-exec 里执行一条命令（断网、读不到 home、只能写 workdir）。

    没有沙盒可用时**拒绝执行**并返回 unavailable=True：上层据此记成环境错误，
    绝不退化成「在本机随便跑一段模型写的代码」。

    required_stdout_marker 是调用方随后追加到脚本末尾打印的随机口令：模型写的代码和
    官方检查在同一进程里，光看退出码时一句 `os._exit(0)` 就能满分；要求 stdout 里
    必须有这个模型事先不知道的口令，才能证明检查代码真的跑到了最后一行。
    """
    if not sandbox_available():
        return SandboxResult(
            ok=False,
            returncode=-1,
            stdout="",
            stderr="",
            unavailable=True,
            reason=f"{SANDBOX_UNAVAILABLE}：本机没有 sandbox-exec（只有 macOS 支持），拒绝执行模型写的代码",
        )
    problem = _interpreter_problem(argv)
    if problem:
        # 解释器坏了 = 测评工具坏了：归环境错误，不能让每道题都判 0 分
        return SandboxResult(
            ok=False,
            returncode=-1,
            stdout="",
            stderr=problem,
            unavailable=True,
            reason=f"{SANDBOX_UNAVAILABLE}：{problem}",
        )
    workdir.mkdir(parents=True, exist_ok=True)
    profile = build_profile(workdir, python_bin=python_bin)
    profile_path = workdir / ".sandbox.sb"
    profile_path.write_text(profile, encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
    }
    env.update(env_extra or {})
    cmd = ["sandbox-exec", "-f", str(profile_path), *argv]
    # errors="replace"：模型代码打印了非 UTF-8 字节时，不能把整个进程弄崩。
    # 崩了会在堆栈里带 timeout 字样，被上层当成「超时」从分母剔除，分数就虚高了。
    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    try:
        try:
            out, err = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc.pid)
            out, err = proc.communicate()
            return SandboxResult(
                ok=False,
                returncode=-1,
                stdout=_decode(out),
                stderr=_decode(err),
                timed_out=True,
                reason=f"沙盒里跑超过 {timeout_sec:g} 秒被掐断（算这一题没通过，不算环境错误）",
            )
    finally:
        # 不论正常结束、超时还是异常，都把这一组进程收干净
        _kill_process_group(proc.pid)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    stdout = _decode(out)
    marker_ok = not required_stdout_marker or required_stdout_marker in stdout
    # 只给「退出码是 0 但口令没打印」这一种情况写原因；普通失败保留原来的输出尾巴，
    # 免得把模型写错时的报错信息吞掉。
    reason = "检查代码提前退出（完成口令没打印出来）" if proc.returncode == 0 and not marker_ok else ""
    return SandboxResult(
        ok=proc.returncode == 0 and marker_ok,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=_decode(err),
        reason=reason,
    )


def run_python_file(
    source: str,
    *,
    python_bin: str = "",
    timeout_sec: float = 30.0,
    filename: str = "solution.py",
    env_extra: dict[str, str] | None = None,
    required_stdout_marker: str = "",
) -> SandboxResult:
    """把一段 Python 源码写进临时目录，在沙盒里跑一遍（跑完删目录）。

    需要完成口令时不把口令写进源码（否则模型读 `__file__` 或 `co_consts` 就能偷走），
    而是交给可信启动器：它先 pop 掉环境变量，再在独立 globals 里执行模型代码。
    """
    with tempfile.TemporaryDirectory(prefix="benchmine-sbx-") as tmp:
        workdir = Path(tmp)
        (workdir / filename).write_text(source, encoding="utf-8")
        env = dict(env_extra or {})
        argv = [python_bin or pick_python_bin(), filename]
        if required_stdout_marker:
            driver = workdir / "_benchmine_driver.py"
            driver.write_text(_MARKER_DRIVER, encoding="utf-8")
            env["BENCHMINE_COMPLETION_MARKER"] = required_stdout_marker
            argv = [python_bin or pick_python_bin(), driver.name, filename]
        return run_in_sandbox(
            argv,
            workdir=workdir,
            python_bin=python_bin,
            timeout_sec=timeout_sec,
            env_extra=env,
            required_stdout_marker=required_stdout_marker,
        )
