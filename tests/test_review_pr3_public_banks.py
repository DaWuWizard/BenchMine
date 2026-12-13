"""PR #3 复核发现的「必须改」问题，每一条写成一个现在会失败的测试。

两类：沙盒挡不住的东西（读密钥 / 读文件 / 留后台进程），以及会让分数算错的地方。
沙盒测试只用自己造的「假密钥 / 假文件」做诱饵，不碰也不打印任何真实密钥。
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from benchmine import public_banks as pb  # noqa: E402
from benchmine import code_sandbox as sb  # noqa: E402
from benchmine.compare_runner import ModelRun, summarize  # noqa: E402
from benchmine.config import load_benchmarks_config  # noqa: E402
from benchmine.judge_runner import JudgeParseError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
needs_sandbox = pytest.mark.skipif(not sb.sandbox_available(), reason="只有 macOS 有 sandbox-exec")


# ------------------------------------------------------------------------------
# 沙盒
# ------------------------------------------------------------------------------


@needs_sandbox
def test_sandbox_cannot_read_other_process_env():
    """模型代码不能读到别的进程的环境变量（API 密钥通常就放在那里）。"""
    canary = subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(60)"],
        env={"BENCHMINE_CANARY_API_KEY": "canary-7f3a91"},
    )
    # 用 macOS 的 sysctl(KERN_PROCARGS2) 读那个进程启动时的环境变量
    source = f"""
import ctypes
try:
    libc = ctypes.CDLL(None)
    mib = (ctypes.c_int * 3)(1, 49, {canary.pid})
    size = ctypes.c_size_t(1 << 20)
    buf = ctypes.create_string_buffer(1 << 20)
    libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0)
    print("LEAKED" if b"canary-7f3a91" in buf.raw else "SAFE")
except Exception:
    print("SAFE")
"""
    try:
        time.sleep(0.5)
        result = sb.run_python_file(source, timeout_sec=20)
    finally:
        canary.kill()
        canary.wait()
    assert result.stdout.strip() == "SAFE"


@needs_sandbox
def test_sandbox_cannot_read_files_outside_workdir(tmp_path):
    """主目录以外的个人文件（别的程序的临时文件、/Users/Shared、外接盘）也不能读。"""
    secret = tmp_path / "other-process-secret.txt"
    secret.write_text("canary-file", encoding="utf-8")
    source = f"""
try:
    print("LEAKED" if open({str(secret)!r}).read() else "SAFE")
except OSError:
    print("SAFE")
"""
    result = sb.run_python_file(source, timeout_sec=20)
    assert result.stdout.strip() == "SAFE"


@needs_sandbox
def test_sandbox_leaves_no_background_process():
    """跑完一题后，模型代码偷偷分出去的后台进程必须已经没了。"""
    # 子进程脱离进程组、关掉输出管道，父进程正常退出；禁止分叉（拿不到进程号）也算通过
    source = """
import os, time
read_end, write_end = os.pipe()
try:
    child = os.fork()
except OSError:
    raise SystemExit(0)
if child == 0:
    os.setsid()
    os.write(write_end, str(os.getpid()).encode())
    for fd in (0, 1, 2, write_end):
        os.close(fd)
    time.sleep(30)
    os._exit(0)
os.close(write_end)
print(os.read(read_end, 32).decode())
"""
    result = sb.run_python_file(source, timeout_sec=20)
    pid = int(result.stdout.strip() or 0)
    if not pid:
        return
    time.sleep(0.5)
    try:
        os.kill(pid, signal.SIGKILL)  # 杀得掉说明它还活着
        survived = True
    except ProcessLookupError:
        survived = False
    assert not survived


# ------------------------------------------------------------------------------
# 分数
# ------------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("HF_HUB_OFFLINE") == "1", reason="需要真实 IFBench 题库与 NLTK 数据")
def test_every_picked_ifbench_checker_can_run():
    """默认档抽中的 16 题，判分器都要跑得起来；跑崩的题现在会被记成模型答错。"""
    from openbench.scorers.ifbench import ifbench_scorer

    cfg = load_benchmarks_config(ROOT)["public"]["ifbench"]
    try:
        task = pb.build_ifbench_task(cfg)
    except OSError as exc:
        pytest.skip(f"IFBench 题目下载不到：{exc}")
    scorer = ifbench_scorer()
    reply = "Hello world. This is a test.\n\nAnother paragraph here, with 12 numbers."
    crashed: dict[str, str] = {}
    for sample in task.dataset:
        state = SimpleNamespace(
            metadata=sample.metadata,
            output=SimpleNamespace(completion=reply),
            input_text=sample.input,
        )
        try:
            asyncio.run(scorer(state, None))
        except Exception as exc:  # noqa: BLE001 - 要把所有跑崩的题一次列全
            crashed[str(sample.id)] = type(exc).__name__
    assert crashed == {}


@needs_sandbox
def test_broken_interpreter_is_not_a_wrong_answer():
    """解释器起不来是测评工具坏了，不能让每道题都得 0 分。"""
    check = "def check_correctness():\n    pass\n"
    with pytest.raises(pb.SandboxUnavailable):
        pb.check_code_correctness("x = 1", check, python_bin="/nonexistent/python3", timeout_sec=10)


@needs_sandbox
def test_non_utf8_output_still_gets_graded():
    """模型代码打印了乱码字节且单测失败，应判没通过。

    现在会抛 UnicodeDecodeError，报错堆栈里带 timeout 字样，被归成「超时」从分母剔除，分数虚高。
    """
    code = "import sys\nsys.stdout.buffer.write(bytes([255]))\n"
    check = "def check_correctness():\n    assert False\n"
    passed, _message = pb.check_code_correctness(code, check, timeout_sec=20)
    assert passed is False


@pytest.mark.parametrize("raw_score", ["85", "0", "8.5"])
def test_judge_score_must_be_integer_from_1_to_10(raw_score):
    """官方只认 1~10 的整数；现在 85 会原样收下（单题分数超过 100%），8.5 被砍成 8。"""
    with pytest.raises(JudgeParseError):
        pb.parse_judge_score(f'{{"score": {raw_score}, "reason": "x"}}')


def test_comparison_output_shows_same_vendor_judge_warning():
    """评委和被测模型同厂家时，「该用谁」的输出里必须看得到提醒，现在只藏在 JSON 里。"""
    category = {
        "category": "writingbench_zh",
        "display_name": "WritingBench（中文写作）",
        "score": 0.8,
        "score_measured": True,
        "graded_task_count": 10,
        "judge_note": "评委与被测模型同厂家（anthropic），可能有自评偏好，看分时留意",
    }
    run = ModelRun(alias="opus", run_data={"categories": [category], "total_elapsed_sec": 60.0})
    assert "同厂家" in summarize([run])
