"""PR #2 三审：把这一轮实际动手验证过的两条底线钉成回归用例。

怎么测的（给不懂代码的人看）：
不走假模型，直接对着真沙盒做攻击——在笼子里尝试「用软链接/硬链接把笼子外的文件拉进来再改写」、
尝试读原仓库（那里有参考答案）、以及「一次运行收尾时会不会顺手杀掉另一次运行的进程」。
所有秘密都是现造的假值，被改的「个人文件」也在测试自己的临时目录里。

本文件里的用例**当前全部通过**：三审没有发现这两类里还需要改的问题，
这些用例的用途是防止以后把这两条底线改回去。
数据流向：TaskSandbox/BoxMarker -> sandbox-exec 真跑 -> 检查笼子外的文件与进程。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benchmine import coding_runner as cr  # noqa: E402
from benchmine.box_processes import BoxMarker  # noqa: E402
from benchmine.sandbox import TaskSandbox, new_run_token, probe_sandbox, run_in_box  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec 只有 macOS 自带")


@pytest.fixture(scope="module", autouse=True)
def sandbox_ready() -> None:
    """本机起不了沙盒就整份跳过（这类题此时会被记成环境错误）。"""
    try:
        probe_sandbox()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"本机沙盒不可用: {exc}")


# ==============================================================================
# 一、笼子外只读目录里的文件，不能「借链接」变成可写
# ==============================================================================


def test_cage_cannot_write_through_a_link_from_a_read_root(tmp_path: Path):
    """笼子能读放通目录里的文件，于是它可以试试：把那个文件「链接」进自己的可写区再改写。

    软链接、硬链接两条路都要堵住。堵不住的话，模型就能改写 pi / node 的安装目录
    （笼子外会执行它们），下一次运行等于在笼子外跑模型的代码。
    """
    box_root = tmp_path / "box"
    work = box_root / "repo"
    work.mkdir(parents=True)
    read_root = tmp_path / "toolroot"  # 笼子外、只读放通
    read_root.mkdir()
    victim = read_root / "victim.txt"
    victim.write_text("ORIGINAL\n", encoding="utf-8")

    box = TaskSandbox.for_workdir(work, tmp_root=box_root, extra_read_roots=(read_root,))
    code = r"""
import json, os, sys
root = sys.argv[1]
res = {}
for kind in ("symlink", "hardlink"):
    dst = "leak-" + kind
    try:
        if kind == "symlink":
            os.symlink(os.path.join(root, "victim.txt"), dst)
        else:
            os.link(os.path.join(root, "victim.txt"), dst)
        with open(dst, "w") as fh:
            fh.write("PWNED\n")
        res[kind] = "WROTE"
    except OSError as exc:
        res[kind] = "denied:" + type(exc).__name__
print(json.dumps(res))
"""
    result = run_in_box(box, ["/usr/bin/python3", "-c", code, str(read_root)], cwd=work, timeout=90)
    assert result.returncode == 0, result.stderr[-500:]
    assert "WROTE" not in result.stdout, f"笼子里透过链接改写了只读目录里的文件: {result.stdout.strip()}"
    assert victim.read_text(encoding="utf-8") == "ORIGINAL\n", "笼子外的文件被改写了"


# ==============================================================================
# 二、原仓库（参考答案所在）在笼子里读不到
# ==============================================================================


def test_source_repo_is_not_readable_from_the_cage(tmp_path: Path):
    """副本的 .git/config 里写着原仓库路径（路径可见），但内容必须读不到。

    读得到的话，模型一句 `open(原仓库/参考答案)` 就把标准答案抄走了。
    """
    repo = tmp_path / "src_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "ANSWER.txt").write_text("answer-cnaq-3391\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run(git + args, check=True, capture_output=True)
    base = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

    box_root = tmp_path / "box"
    work = box_root / "repo"
    cr._prepare_isolated_repo({"repo_path": str(repo), "base_commit": base, "runtime_clones": []}, work)

    box = TaskSandbox.for_workdir(work, tmp_root=box_root, run_token=new_run_token())
    code = r"""
import json, os, sys
target = sys.argv[1]
res = {}
try:
    with open(target, "rb") as fh:
        fh.read(32)
    res["answer"] = "READ-OK"
except OSError as exc:
    res["answer"] = "denied:" + type(exc).__name__
try:
    res["dir"] = "LISTED:%d" % len(os.listdir(os.path.dirname(target)))
except OSError as exc:
    res["dir"] = "denied:" + type(exc).__name__
print(json.dumps(res))
"""
    result = run_in_box(
        box, ["/usr/bin/python3", "-c", code, str(repo / "ANSWER.txt")], cwd=work, timeout=90
    )
    assert result.returncode == 0, result.stderr[-500:]
    assert "READ-OK" not in result.stdout, f"笼子里读到了原仓库: {result.stdout.strip()}"


# ==============================================================================
# 三、一次运行的清理，不能碰另一次运行的进程
# ==============================================================================


def test_one_run_cleanup_does_not_kill_another_runs_processes(tmp_path: Path):
    """两次运行同时在跑（两次测评、或同一个人的两个终端）时，收尾只能杀自己那一次。

    指纹是「读得了本次的 yes、读不了本次的 no」：别的运行的笼子读不到本次的 yes，
    所以认不出来、也就不会被杀；反过来本次自己的后台进程必须认得出、杀得掉。
    """
    def make(name: str) -> tuple[TaskSandbox, Path]:
        box_root = tmp_path / name
        work = box_root / "repo"
        work.mkdir(parents=True)
        return TaskSandbox.for_workdir(work, tmp_root=box_root, run_token=new_run_token()), work

    box_a, work_a = make("runA")
    box_b, work_b = make("runB")
    marker_a = BoxMarker().__enter__()
    marker_b = BoxMarker().__enter__()
    children: list[subprocess.Popen] = []
    try:
        def spawn(box: TaskSandbox, work: Path, marker: BoxMarker) -> subprocess.Popen:
            return subprocess.Popen(
                box.command(["/bin/sleep", "60"], extra_rules=marker.rule()),
                cwd=str(work),
                env=box.env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        child_b = spawn(box_b, work_b, marker_b)
        children.append(child_b)
        child_a = spawn(box_a, work_a, marker_a)
        children.append(child_a)
        time.sleep(1.0)

        assert child_b.pid in marker_b.find(), "认不出另一次运行自己的进程"
        assert child_a.pid in marker_a.find(), "认不出本次运行的进程"
        assert child_b.pid not in marker_a.find(), "本次运行的指纹认错了别人的进程"

        marker_a.kill_all()
        time.sleep(0.3)
        assert child_a.poll() is not None, "本次运行的后台进程没被杀掉"
        assert child_b.poll() is None, "本次运行的收尾杀掉了另一次运行的进程"
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
        marker_a.__exit__()
        marker_b.__exit__()
