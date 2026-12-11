"""认出并杀掉「某一次笼子运行」留下的所有进程。

为什么要这个模块（给不懂代码的人看）：
模型可以留后台进程，而且能让它脱离进程组、改掉环境变量，靠这些线索找都会漏。
也不能「凡是带沙盒的新进程就杀」：macOS 上大半进程本来就带系统自己的沙盒，会误杀用户的应用。

办法是给每次运行发一个独一无二的「指纹」：临时造两个文件 yes / no，笼子策略只允许读 yes。
子进程一定继承笼子、且笼子里无法再套一层新笼子，所以脱不掉这个指纹。
「能读 yes 且读不了 no」的进程就是这次运行生出来的，别的进程要么两个都能读、要么都不能。

数据流向：run_in_box 造 BoxMarker -> 指纹规则拼进策略 -> 命令跑完 marker.kill_all()
"""

from __future__ import annotations

import ctypes
import logging
import os
import signal
import tempfile
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_LIBSYSTEM = "/usr/lib/libSystem.B.dylib"
_FILTER_PATH = 1
_NO_REPORT = 0x40000000  # 查询时不往系统日志里记「违规」
_KILL_ROUNDS = 50


def _libsystem() -> ctypes.CDLL:
    """加载系统库，并声明要用到的两个函数的参数类型。"""
    lib = ctypes.CDLL(_LIBSYSTEM, use_errno=True)
    # sandbox_check 是可变参数函数：这里只能声明固定的前三个，路径作为第四个直接传
    lib.sandbox_check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.sandbox_check.restype = ctypes.c_int
    lib.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.proc_listallpids.restype = ctypes.c_int
    return lib


def _all_pids(lib: ctypes.CDLL) -> list[int]:
    """本机当前所有进程号（直接问系统，不起子进程）。"""
    count = lib.proc_listallpids(None, 0)
    buffer = (ctypes.c_int * (count + 256))()
    got = lib.proc_listallpids(buffer, ctypes.sizeof(buffer))
    if got <= 0:
        raise OSError("proc_listallpids 没有返回任何进程")
    return list(buffer[:got])


class CleanupFailed(RuntimeError):
    """后台进程杀不干净。按环境错误记（不算模型答错）。"""

    env_error_kind = "sandbox"


class BoxMarker:
    """一次笼子运行的指纹。用 `with` 包住运行过程，退出时删掉两个标记文件。"""

    def __enter__(self) -> "BoxMarker":
        self._dir = tempfile.TemporaryDirectory(prefix="bm-marker-")
        base = Path(self._dir.name).resolve()
        self.allowed = base / "yes"
        self.denied = base / "no"
        self.allowed.touch()
        self.denied.touch()
        self._lib = _libsystem()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._dir.cleanup()

    def rule(self) -> str:
        """拼进笼子策略的指纹规则。"""
        return f'(allow file-read* (literal "{self.allowed}"))\n'

    def _can_read(self, pid: int, path: Path) -> int:
        """问系统：这个进程能不能读这个文件？0 = 能，1 = 不能。"""
        return self._lib.sandbox_check(
            pid, b"file-read-data", _FILTER_PATH | _NO_REPORT, ctypes.c_char_p(os.fsencode(path))
        )

    def find(self) -> list[int]:
        """带着这次运行指纹的活进程。"""
        me = os.getpid()
        return [
            pid
            for pid in _all_pids(self._lib)
            if pid > 1 and pid != me and self._can_read(pid, self.allowed) == 0 and self._can_read(pid, self.denied) == 1
        ]

    def kill_all(self) -> None:
        """反复扫描并杀掉，直到一个不剩（进程可能边扫边生新的）。

        先全部暂停再杀：暂停的进程没法继续繁殖。杀不干净时抛错，这次尝试作废。
        """
        for _ in range(_KILL_ROUNDS):
            pids = self.find()
            if not pids:
                return
            for sig in (signal.SIGSTOP, signal.SIGKILL):
                for pid in pids:
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        pass  # 刚好自己退出了
            time.sleep(0.02)
        logger.error("笼子里的进程杀不干净: %s", self.find())
        raise CleanupFailed("笼子里的后台进程杀不干净")
