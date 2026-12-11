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
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# 沙盒不可用 / 起不来时用的错误标记：上层靠它在 scoring 里归成 tool_failure 环境错误，
# 而不是把「沙盒没跑起来」算成模型答错。
SANDBOX_UNAVAILABLE = "sandbox 不可用"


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
      1. 默认拒绝一切；
      2. 放行进程与系统目录的读（解释器、标准库、动态库要能读）；
      3. 禁读用户主目录——这条要压在「允许读」后面才生效；
      4. 单独放行解释器自身（万一它装在 home 里）与本次工作目录；
      5. 只允许写工作目录和 /dev/null；
      6. 最后再显式禁一次网络（deny default 已经禁了，这里写明是为了让人一眼看到）。
    """
    home = os.path.realpath(os.path.expanduser("~"))
    real_workdir = os.path.realpath(str(workdir))
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process*)",
        "(allow sysctl-read)",
        "(allow file-read*)",
        f"(deny file-read* (subpath {_quote(home)}))",
    ]
    allow_read: list[str] = [real_workdir]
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
    return "\n".join(lines) + "\n"


def run_in_sandbox(
    argv: list[str],
    *,
    workdir: Path,
    python_bin: str = "",
    timeout_sec: float = 30.0,
    env_extra: dict[str, str] | None = None,
) -> SandboxResult:
    """在 sandbox-exec 里执行一条命令（断网、读不到 home、只能写 workdir）。

    没有沙盒可用时**拒绝执行**并返回 unavailable=True：上层据此记成环境错误，
    绝不退化成「在本机随便跑一段模型写的代码」。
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
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        return SandboxResult(
            ok=False,
            returncode=-1,
            stdout=str(exc.stdout or ""),
            stderr=str(exc.stderr or ""),
            timed_out=True,
            reason=f"沙盒里跑超过 {timeout_sec:g} 秒被掐断（算这一题没通过，不算环境错误）",
        )
    except OSError as exc:
        return SandboxResult(
            ok=False,
            returncode=-1,
            stdout="",
            stderr=str(exc),
            unavailable=True,
            reason=f"{SANDBOX_UNAVAILABLE}：起不来（{exc}）",
        )
    return SandboxResult(
        ok=proc.returncode == 0,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def run_python_file(
    source: str,
    *,
    python_bin: str = "",
    timeout_sec: float = 30.0,
    filename: str = "solution.py",
    env_extra: dict[str, str] | None = None,
) -> SandboxResult:
    """把一段 Python 源码写进临时目录，在沙盒里跑一遍（跑完删目录）。"""
    with tempfile.TemporaryDirectory(prefix="benchmine-sbx-") as tmp:
        workdir = Path(tmp)
        (workdir / filename).write_text(source, encoding="utf-8")
        return run_in_sandbox(
            [python_bin or pick_python_bin(), filename],
            workdir=workdir,
            python_bin=python_bin,
            timeout_sec=timeout_sec,
            env_extra=env_extra,
        )
