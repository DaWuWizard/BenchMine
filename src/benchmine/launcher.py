"""统一评测进程启动器：脱离当前会话，并把退出码/耗时写到日志末尾。

为什么需要外层包一层：
  * 长时间 compare 不能跟着 SSH / Orca 会话一起被 SIGHUP 掐掉；
  * 进程无论正常结束、抛异常还是被信号打断，日志末尾都要有一行
    ``EXIT=<code> ELAPSED_SEC=<seconds> FINISHED_AT=<iso>``，方便事后机读。
  * 调度器将来如果要把类目拆成独立进程，也统一从这里启动，不再各写各的子进程代码。

用法（命令本身必须是 argv 列表，不用 shell 拼字符串）：
    launch_detached([sys.executable, "-m", "benchmine.cli", ...], log_path, root)
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

WRAPPER_FLAG = "--benchmine-wrapped"


def exit_line(code: int, elapsed_sec: float, *, finished_at: datetime | None = None) -> str:
    """日志末尾那一行机读摘要。"""
    stamp = (finished_at or datetime.now()).isoformat(timespec="seconds")
    return f"EXIT={int(code)} ELAPSED_SEC={elapsed_sec:.3f} FINISHED_AT={stamp}"


def append_exit(log_path: Path, code: int, elapsed_sec: float) -> None:
    """把退出摘要追加到日志末尾（前面留一个换行，避免粘在子进程最后一行）。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n" + exit_line(code, elapsed_sec) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _wrap(argv: Sequence[str], log_path: Path, *, cwd: Path | None = None) -> int:
    """在包装进程里跑真正的命令，并保证 finally 写 EXIT 行。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    code = 1
    child: subprocess.Popen[bytes] | None = None
    signal_code: int | None = None

    def _on_signal(signum: int, _frame: object) -> None:
        nonlocal signal_code
        signal_code = 128 + signum
        if child is not None and child.poll() is None:
            child.terminate()

    old_term = signal.signal(signal.SIGTERM, _on_signal)
    old_int = signal.signal(signal.SIGINT, _on_signal)
    try:
        with log_path.open("ab", buffering=0) as log:
            log.write(f"[launcher] start {' '.join(argv)}\n".encode("utf-8"))
            child = subprocess.Popen(
                list(argv),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=str(cwd) if cwd else None,
                start_new_session=False,  # 包装进程自己已经是新会话，子进程跟着它走
                close_fds=True,
            )
            if signal_code is not None and child.poll() is None:
                # A signal can arrive during Popen, before the handler sees child.
                child.terminate()
            try:
                code = child.wait()
            except KeyboardInterrupt:
                code = 130
                if child.poll() is None:
                    child.kill()
                child.wait()
        if signal_code is not None:
            code = signal_code
        return int(code)
    except BaseException as exc:  # noqa: BLE001 - 包装层绝不能吞掉退出记录
        logger.exception("评测包装进程自身失败 log=%s", log_path)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[launcher] error: {type(exc).__name__}: {exc}\n")
        return signal_code or 1
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        append_exit(log_path, code, time.monotonic() - started)


def launch_detached(argv: Sequence[str], log_path: Path, *, root: Path | None = None) -> int:
    """新会话启动包装进程，立刻返回其 PID；日志由包装进程负责收尾。"""
    if not argv:
        raise ValueError("没有可启动的命令")
    log_path = Path(log_path).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if root is not None:
        src = str(Path(root).resolve() / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    wrapper = [
        sys.executable,
        "-m",
        "benchmine.launcher",
        WRAPPER_FLAG,
        "--log",
        str(log_path),
        "--",
        *argv,
    ]
    process = subprocess.Popen(
        wrapper,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(root) if root else None,
        env=env,
        start_new_session=True,  # 脱离当前会话，终端关掉也继续跑
        close_fds=True,
    )
    return process.pid


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m benchmine.launcher`` 的内部入口，普通用户请用 ``benchmine launch``。"""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] != WRAPPER_FLAG:
        print("内部入口：请通过 benchmine launch 启动评测", file=sys.stderr)
        return 2
    rest = args[1:]
    if "--log" not in rest or "--" not in rest:
        print("内部入口缺少 --log 或 --", file=sys.stderr)
        return 2
    log_at = rest.index("--log")
    sep_at = rest.index("--")
    log_path = Path(rest[log_at + 1])
    command = rest[sep_at + 1 :]
    return _wrap(command, log_path)


if __name__ == "__main__":
    raise SystemExit(main())
