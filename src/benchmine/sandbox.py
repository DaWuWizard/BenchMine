"""把被测模型的进程关进 macOS 自带沙盒（sandbox-exec），不引入 Docker。

为什么要这个模块（给不懂代码的人看）：
改代码题会把云端模型的回复交给本机的 pi 去执行——模型能让我们在这台机器上敲任何命令。
它当然会老老实实改代码，但也可以顺手翻一翻 `~/Desktop`、读 `private/` 里的参考答案和
隐藏测试、读终端里 export 的密钥、把 `~/.ssh` 和钥匙串里的东西发到外网。
题目发出去之前必须先把笼子焊好。

笼子用系统自带的 `sandbox-exec`（Seatbelt / SBPL）搭，默认全禁后逐条放通：
  - 写：只有本题的临时目录（外加 /dev/null 这类字符设备）；
  - 读：系统目录、解释器与 pi 的安装目录、本题临时目录；主目录其余内容一律读不到；
  - 设备：只放通 /dev/null、/dev/urandom 这类无状态设备，别的终端（/dev/ttys*）读不到；
  - 信号：只能给「同一个笼子里的进程」发（杀不到外面的 Magpie、编辑器）；
  - 进程信息：只能查自己（`process-info*` 不放通，读不到别人的进程表）；
  - 系统信息（sysctl）：按名字前缀白名单放通，**不**放通 `kern.proc*`；
  - 环境变量：从空白开始，只带 PATH/HOME/TMPDIR/语言这几个必需项（不继承任何密钥）；
  - 网络：默认一个都不放通，谁需要谁显式传 `endpoints`（模型调用只放通本地代理端口）。

几条硬规矩（改代码前先读一遍）：
  1. 笼子起不来就是「环境错误」，这一题作废重跑，**绝不退回不隔离**（`SandboxUnavailable`）。
  2. 验收测试跑模型改过的代码，同样在笼子里跑，而且**默认完全断网**。
  3. HOME/TMPDIR 重定向到临时目录，工具想往 `~/.xxx` 写东西只会写进沙盒里。
  4. 沙盒外永远不执行模型能改的东西：改动量统计、测试注入都由这里的安全工具函数完成，
     不跑 git、不跟随模型留下的软链接。

已知边界（sandbox-exec 管不到，实测确认）：
  `sysctl(KERN_PROCARGS2)` 读**别的进程**启动参数/环境变量这件事，macOS 的沙盒根本不检查
  （哪怕 profile 只有 `(deny default)`、一个 sysctl 都不放通，这个读取照样成功）。
  所以「笼子里读不到其它进程的环境变量」这条只能靠「环境变量白名单 + 不把密钥交给笼子」
  从源头解决，无法靠沙盒堵住。详见 README 的「拦不住的」。

数据流向：
  run_coding_eval -> TaskSandbox.for_workdir() 生成笼子 -> run_in_box() 真正执行
  -> `sandbox-exec -p <profile> <原命令>`，进程组单开，跑完整组杀掉
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SANDBOX_EXEC = "/usr/bin/sandbox-exec"

# 系统与工具目录：只读放通。里面没有用户数据（钥匙串单独在 _DENY_READ_SUBPATHS 再挡一层）。
_SYSTEM_READ_SUBPATHS = (
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library",
    "/opt",
    "/pkg",
    "/cores",
    "/private/etc",
    "/private/var/db",
    "/private/var/select",
    "/private/var/run",
    # 同一批路径的 /var 写法：沙盒按进程给的路径文本匹配，两种写法都要放通
    "/var/select",
    "/var/db",
    "/etc",
)

# 即使在放通的目录里也必须读不到的东西：系统钥匙串
_DENY_READ_SUBPATHS = (
    "/Library/Keychains",
    "/System/Library/Keychains",
)

# 设备文件：只放通无状态的几个。/dev 整个放通就等于放通别的终端窗口（含正在敲的密码）。
_READABLE_DEVICES = (
    "/dev/null",
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/stdin",
    "/dev/stdout",
    "/dev/stderr",
    "/dev/dtracehelper",
)
_WRITABLE_DEVICES = ("/dev/null", "/dev/zero", "/dev/stdout", "/dev/stderr", "/dev/dtracehelper")

# sysctl 按名字前缀白名单放通：都是「这台机器是什么样」的只读信息。
# 刻意**不**包含 kern.proc*（进程表）与 kern.procargs2（别人的启动参数/环境变量）。
_SYSCTL_NAME_PREFIXES = (
    "hw.",
    "machdep.",
    "net.",
    "vm.",
    "user.",
    "kern.os",
    "kern.max",
    "kern.ipc",
    "kern.argmax",
    "kern.boottime",
    "kern.bootargs",
    "kern.hostname",
    "kern.version",
    "kern.uuid",
    "kern.secure",
    "kern.hv",
    "kern.clockrate",
    "kern.tcsm",
    "kern.sched",
    "kern.dtrace",
    "kern.iossupportversion",
    "kern.osvariant_status",
    "security.mac.lockdown_mode_state",
)

# 环境变量白名单：笼子里的环境从空白开始拼，只带这几项。
# PATH 要带（不然找不到 pi/node/sh），语言项要带（不然 pytest 的中文输出会乱码）。
_ENV_PASSTHROUGH = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")

# 每道题一个随机标记，写进笼子的环境变量；事后靠它找出模型留下的后台进程并杀掉。
RUN_TOKEN_ENV = "BENCHMINE_SANDBOX_RUN"


class SandboxUnavailable(RuntimeError):
    """笼子起不来（不是 macOS、没有 sandbox-exec、或探测失败）。

    抛这个异常的地方一律把这一题记成环境错误；调用方**不许**改成不隔离地跑。
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        # scoring.classify_env_error 认这个属性，把这次尝试标成 env_error_kind="sandbox"
        self.env_error_kind = "sandbox"


def _sbpl_quote(value: str) -> str:
    """SBPL 字符串字面量：路径里出现引号或反斜杠时转义，避免拼坏整段策略。"""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _dedupe(paths) -> list[Path]:
    """去重并保持顺序。按路径文本去重，不能按真实路径：/var 与 /private/var 要各留一条。"""
    seen: set[str] = set()
    out: list[Path] = []
    for raw in paths:
        if raw is None:
            continue
        path = Path(str(raw))
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _package_root_of(binary: Path) -> Path | None:
    """从可执行文件真实路径往上找 node 包根（最近的 node_modules 的上一层）。

    pi 是通过 npm 装的，依赖在 `.../node_modules/@scope/pkg/node_modules` 或上一层
    被提升（hoisted）到 `.../node_modules`。两种都覆盖：找到最近的 node_modules 就停。
    """
    for parent in binary.parents:
        if parent.name == "node_modules":
            return parent
    return None


def _tool_read_roots(workdir: Path | None) -> list[Path]:
    """算出「跑这道题需要的工具目录」，只读放通。

    三种来源：
      1. 题目仓库里的 .venv 解释器（真实路径常常是 ~/.local/share/uv/python/...）；
      2. pi 自身（npm 全局目录）与 node 解释器；
      3. PATH 上 pi / node 的安装目录。
    """
    roots: list[Path] = []

    if workdir is not None:
        for name in ("python3", "python"):
            candidate = workdir / ".venv" / "bin" / name
            if not candidate.exists():
                continue
            try:
                real = candidate.resolve()
            except OSError:
                continue
            # real 形如 <python 安装根>/bin/python3.12，放通整个安装根（含标准库）
            roots.append(real.parent.parent)

    for exe in ("pi", "node"):
        found = shutil.which(exe)
        if not found:
            continue
        try:
            real = Path(found).resolve()
        except OSError:
            real = Path(found)
        roots.append(Path(found).parent)  # PATH 上的 bin 目录（里面有 pi 的软链接，execvp 要找它）
        roots.append(real.parent)
        package_root = _package_root_of(real)
        if package_root is not None:
            roots.append(package_root)

    return _dedupe(roots)


def sandbox_exec_path() -> str | None:
    """返回可用的 sandbox-exec 路径；不是 macOS 或没装则返回 None。"""
    if sys.platform != "darwin":
        return None
    if Path(SANDBOX_EXEC).is_file() and os.access(SANDBOX_EXEC, os.X_OK):
        return SANDBOX_EXEC
    return shutil.which("sandbox-exec")


def probe_sandbox() -> str:
    """真跑一次空笼子确认能用；不能用就抛 SandboxUnavailable（绝不静默降级）。

    只验证「sandbox-exec 能把命令关起来执行」，不验证策略细节——策略细节由
    tests/test_sandbox_isolation.py 与 tests/test_review_pr2_escape.py 里真正尝试越界的用例证明。
    """
    exe = sandbox_exec_path()
    if exe is None:
        raise SandboxUnavailable("找不到 /usr/bin/sandbox-exec（本机不是 macOS 或系统缺组件）")
    profile = "(version 1)\n(deny default)\n(allow process-fork process-exec*)\n(allow file-read* (literal \"/\"))\n"
    try:
        proc = subprocess.run(
            [exe, "-p", profile, "/usr/bin/true"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxUnavailable(f"sandbox-exec 起不来: {exc}") from exc
    if proc.returncode != 0:
        raise SandboxUnavailable(
            f"sandbox-exec 探测失败（退出码 {proc.returncode}）: {(proc.stderr or proc.stdout).strip()[:300]}"
        )
    return exe


# ==============================================================================
# 事后清理：模型留下的后台进程
# ==============================================================================


def new_run_token() -> str:
    """给一次笼子运行生成随机标记（写进环境变量，用来事后认出它的后台进程）。"""
    return f"bm-{uuid.uuid4().hex}"


def _read_process_args(pid: int) -> bytes:
    """读某个进程的启动参数/环境变量块（KERN_PROCARGS2），读不到返回空。"""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        mib = (ctypes.c_int * 3)(1, 49, int(pid))  # CTL_KERN, KERN_PROCARGS2
        size = ctypes.c_size_t(256 * 1024)
        buf = ctypes.create_string_buffer(size.value)
        if libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0) != 0:
            return b""
        return buf.raw[: max(0, int(size.value))]
    except Exception:  # noqa: BLE001 - 读不到就当没有，清理过程不能因此中断
        return b""


def kill_run_processes(token: str, pgid: int | None = None) -> int:
    """杀掉这次运行留下的所有后台进程：先整组，再按标记扫一遍（对付 setsid 逃出进程组的）。

    为什么需要：模型可以让 pi 留一个后台进程，等隐藏测试拷进来就改成必过。验收前必须清干净。
    """
    killed = 0
    if pgid:
        try:
            os.killpg(pgid, signal.SIGKILL)
            killed += 1
        except OSError:
            pass

    marker = token.encode()
    if not marker:
        return killed
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid="], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return killed
    for raw in out.split():
        try:
            pid = int(raw)
        except ValueError:
            continue
        if pid == os.getpid() or pid <= 1:
            continue
        if marker in _read_process_args(pid):
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except OSError:
                pass
    return killed


@dataclass(frozen=True)
class BoxResult:
    """一条命令在笼子里跑完的结果（和 subprocess.CompletedProcess 对齐的三件套）。"""

    returncode: int
    stdout: str
    stderr: str


def run_in_box(
    box: "TaskSandbox",
    argv: list[str] | str,
    *,
    cwd: Path,
    timeout: int,
    shell: bool = False,
    extra_env: dict[str, str] | None = None,
) -> BoxResult:
    """在笼子里跑一条命令，跑完把它整组后台进程清干净。

    为什么单独一个函数：模型可以让 pi 留后台进程去改隐藏测试，所以「执行」和「清理」
    必须绑在一起，任何一个调用点都不会漏掉清理。
    """
    env = box.env()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        box.command(argv, shell=shell),
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # 单独一个进程组，方便整组清理
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_run_processes(box.run_token, proc.pid)
        stdout, stderr = proc.communicate()
        raise
    finally:
        # 命令退出后它的后台子进程还活着：整组杀掉，再按标记补扫一次
        kill_run_processes(box.run_token, proc.pid)
    return BoxResult(proc.returncode or 0, stdout or "", stderr or "")


@dataclass(frozen=True)
class TaskSandbox:
    """一道题的笼子：唯一可写区 + 只读系统/工具目录 + 放通的网络地址。

    功能目的：把「能读什么、能写什么、能连哪、能杀谁」写死成一个对象，pi 与验收测试共用。
    """

    root: Path  # 本题临时根目录：唯一可写区（repo/ 与 pi_agent/ 都在里面）
    read_roots: tuple[Path, ...] = ()  # 额外的只读路径（工具目录）
    endpoints: tuple[tuple[str, int], ...] = ()  # 放通的本机网络地址；默认一个都不放
    exec_path: str = SANDBOX_EXEC
    run_token: str = ""  # 这次运行的随机标记（用来事后认出它留下的后台进程）
    _profile: str = field(default="", init=False, repr=False)

    @classmethod
    def for_workdir(
        cls,
        workdir: Path,
        *,
        tmp_root: Path | None = None,
        endpoints: tuple[tuple[str, int], ...] = (),
        extra_read_roots: tuple[Path, ...] = (),
        run_token: str = "",
    ) -> "TaskSandbox":
        """按工作目录造一个笼子：默认以 workdir 的上一级（本题临时目录）为唯一可写区。

        endpoints 默认是空：**默认断网**。只有模型调用那一步显式传入本地代理地址。
        """
        root = Path(tmp_root) if tmp_root is not None else Path(workdir).parent
        reads = _dedupe([*_tool_read_roots(Path(workdir)), *extra_read_roots])
        return cls(
            root=root,
            read_roots=tuple(reads),
            endpoints=tuple(endpoints),
            exec_path=SANDBOX_EXEC,
            run_token=run_token,
        )

    # ------------------------------------------------------------------
    # 策略生成
    # ------------------------------------------------------------------

    def build_profile(self) -> str:
        """生成 SBPL 策略文本（纯字符串，用 -p 直接传给 sandbox-exec，不落盘被篡改）。"""
        lines: list[str] = [
            "(version 1)",
            # 默认全禁，下面逐条放通
            "(deny default)",
            # 进程：允许 fork/exec；信号只给同一个笼子里的进程（杀不到外面的 Magpie、编辑器）
            "(allow process-fork process-exec*)",
            "(allow signal (target same-sandbox))",
            # 系统信息：按名字前缀白名单放通（kern.proc* / kern.procargs2 不在名单里）
            "(allow sysctl-read " + " ".join(f'(sysctl-name-prefix "{_sbpl_quote(p)}")' for p in _SYSCTL_NAME_PREFIXES) + ")",
            # 根目录本身要能 stat，否则所有路径解析都会失败
            '(allow file-read* (literal "/"))',
        ]

        for path in _SYSTEM_READ_SUBPATHS:
            lines.append(f'(allow file-read* (subpath "{_sbpl_quote(path)}"))')
        for path in self.read_roots:
            for variant in self._path_variants(path):
                lines.append(f'(allow file-read* (subpath "{_sbpl_quote(str(variant))}"))')

        # 本题临时目录的各级祖先：只放通 stat（file-read-metadata），不放通列目录/读内容。
        # 没有这一条，进程连自己的当前目录都 getcwd 不出来。
        # 工具目录（如 ~/.npm-global）的祖先同理：node 解析模块时会 lstat 路径每一级。
        for parent in self._ancestor_dirs():
            lines.append(f'(allow file-read-metadata (literal "{_sbpl_quote(str(parent))}"))')

        # 本题临时目录：读写都放通（模型改的代码、pi 的配置、测试产物都在这里）。
        # 同一个目录要按「原样路径」和「真实路径」各写一条：/var 是 /private/var 的软链接，
        # 沙盒按进程给的路径文本匹配，只写一种会在另一种写法上被拒。
        for variant in self._path_variants(self.root):
            lines.append(f'(allow file-read* file-write* (subpath "{_sbpl_quote(str(variant))}"))')

        # 设备文件：只放通无状态的几个（/dev 整个放通等于放通别的终端）
        for dev in _READABLE_DEVICES:
            lines.append(f'(allow file-read* (literal "{_sbpl_quote(dev)}"))')
        for dev in _WRITABLE_DEVICES:
            lines.append(f'(allow file-write* (literal "{_sbpl_quote(dev)}"))')
        lines.append('(allow file-read* file-write* (subpath "/dev/fd"))')

        # 网络：默认断网，只放通显式指定的本机端口（沙盒只支持 localhost / * 作主机名）
        for host, port in self.endpoints:
            if host in {"127.0.0.1", "::1", "localhost"}:
                lines.append(f'(allow network-outbound (remote ip "localhost:{int(port)}"))')
            else:
                logger.warning("沙盒只放通本机地址，忽略 %s:%s", host, port)

        # 最后再挡一层：系统钥匙串即使在 /Library 下面也不许读（后写的规则优先）
        for path in _DENY_READ_SUBPATHS:
            lines.append(f'(deny file-read* (subpath "{_sbpl_quote(path)}"))')

        return "\n".join(lines) + "\n"

    @staticmethod
    def _path_variants(path: Path) -> list[Path]:
        """同一个路径的「原样写法」与「真实路径」两种形态（软链接路径两种都要放通）。"""
        variants = [Path(path)]
        try:
            resolved = Path(path).resolve()
        except OSError:
            resolved = None
        if resolved is not None and resolved != Path(path):
            variants.append(resolved)
        return variants

    def _ancestor_dirs(self) -> list[Path]:
        """本题临时目录与各工具目录的各级祖先（到根为止），用于放通 getcwd / 路径解析需要的 stat。"""
        bases: list[Path] = [Path(self.root), *self.read_roots]
        ancestors: list[Path] = []
        for base in bases:
            for variant in self._path_variants(base):
                ancestors.extend(variant.parents)
        return _dedupe(ancestors)

    def profile(self) -> str:
        """缓存策略文本，避免每题每次重复拼字符串。"""
        if not self._profile:
            object.__setattr__(self, "_profile", self.build_profile())
        return self._profile

    # ------------------------------------------------------------------
    # 执行包装
    # ------------------------------------------------------------------

    def command(self, argv: list[str] | str, *, shell: bool = False) -> list[str]:
        """把一条命令包成「在笼子里执行」。

        shell=True 时（验收测试的 test_cmd 常是字符串）走 `/bin/sh -c`，与不隔离时行为一致。
        """
        exe = self.exec_path or SANDBOX_EXEC
        profile = self.profile()
        if shell:
            assert isinstance(argv, str)
            return [exe, "-p", profile, "/bin/sh", "-c", argv]
        return [exe, "-p", profile, *argv]

    def env(self, base_env: dict[str, str] | None = None) -> dict[str, str]:
        """笼子里的环境变量：从空白开始，只带白名单里的几项。

        为什么不能继承 os.environ：终端里 export 的云厂商密钥、GitHub token、Orca 配对码
        会原样带进去，模型一句 `env` 就能全看到。这里只带「跑得起来」必需的那几项，
        再把 HOME/TMPDIR 指进临时目录、代理变量清掉（笼子只放通本地代理，留着代理只会卡住）。
        """
        source = os.environ if base_env is None else base_env
        env: dict[str, str] = {}
        for key in _ENV_PASSTHROUGH:
            value = (source or {}).get(key)
            if value:
                env[key] = value

        home = self.root / "home"
        tmp = self.root / "tmp"
        try:
            home.mkdir(parents=True, exist_ok=True)
            tmp.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover - 磁盘异常时给出可读的报错
            raise SandboxUnavailable(f"无法准备沙盒临时目录 {self.root}: {exc}") from exc

        env["HOME"] = str(home)
        env["TMPDIR"] = str(tmp)
        env["TMP"] = str(tmp)
        env["TEMP"] = str(tmp)
        env["PATH"] = env.get("PATH") or "/usr/bin:/bin:/usr/sbin:/sbin"
        # 本机地址直连（笼子里根本没有代理可走）
        env["no_proxy"] = "127.0.0.1,localhost,::1"
        env["NO_PROXY"] = env["no_proxy"]
        # 关掉 Python 往用户缓存目录写字节码/历史的行为（HOME 已重定向，这里只是更明确）
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if self.run_token:
            env[RUN_TOKEN_ENV] = self.run_token
        return env

    def validate(self) -> None:
        """策略自检：拿生成好的策略真跑一次 `/usr/bin/true`。

        为什么需要：不同 macOS 版本的 SBPL 语法/操作名会有出入。策略写错时每个命令都会
        直接失败（退出码 71），看上去就像「模型改坏了代码」。先自检一次，就能把这种情况
        明确记成环境错误（kind=sandbox），而不是赖被测模型。
        """
        try:
            proc = subprocess.run(
                self.command(["/usr/bin/true"]),
                cwd=str(self.root),
                env=self.env(),
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise SandboxUnavailable(f"沙盒策略执行失败: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:300]
            raise SandboxUnavailable(f"沙盒策略自检失败（退出码 {proc.returncode}）: {detail}")

    def describe(self) -> dict[str, object]:
        """给成绩单/日志用的说明：这一题到底被关在什么样的笼子里。"""
        return {
            "root": str(self.root),
            "read_roots": [str(p) for p in self.read_roots],
            "endpoints": [f"{h}:{p}" for h, p in self.endpoints],
            "exec": self.exec_path,
        }
