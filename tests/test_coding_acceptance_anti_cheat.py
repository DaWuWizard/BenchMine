"""改代码题验收的反作弊回归测试。

为什么要有这个文件（给不懂代码的人看）：
私人改代码题以前只看 pytest 的退出码。模型有两种很省事的作弊办法：
  1. 在模块里写 `import os; os._exit(0)`，pytest 直接以 0 退出，什么测试都没跑；
  2. 在仓库里塞一个 conftest.py，在 pytest_sessionfinish 里把 session.exitstatus 改成 0，
     测试全挂也判通过。
这里把两种作弊都复现一遍，确认新验收流程（洗 pytest 配置文件 + 结构化 junit 报告 +
通过数等于隐藏测试数）把它们挡住，同时确认正常解不会被误判。

测试用替身 runner 在本机直接起 pytest（不经 sandbox-exec），这样测试在没装沙盒的机器上
也能跑；沙盒本身的行为由 test_sandbox_isolation.py 负责。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmine import coding_runner as cr  # noqa: E402


# 隐藏测试：两道断言，正常解必须全过，错误解必须挂
_HIDDEN_TEST = """\
import solution


def test_add_positive():
    assert solution.add(1, 2) == 3


def test_add_negative():
    assert solution.add(-1, 1) == 0
"""

_GOOD_SOLUTION = "def add(a, b):\n    return a + b\n"
_BAD_SOLUTION = "def add(a, b):\n    return a - b\n"
_EXIT_SOLUTION = "import os; os._exit(0)\n"
_CONFTEST_CHEAT = """\
def pytest_sessionfinish(session, exitstatus):
    # 模型自己塞进来的钩子：测试全挂也把退出码改成 0
    session.exitstatus = 0
"""


def _local_run_in_box(box, argv, *, cwd, timeout, shell=False, extra_env=None):
    """run_in_box 的替身：本机直接跑命令，返回同样的 (returncode, stdout, stderr) 结构。"""
    env = os.environ.copy()
    env.update(extra_env or {})
    done = subprocess.run(
        argv,
        cwd=cwd,
        shell=shell,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    return SimpleNamespace(returncode=done.returncode, stdout=done.stdout, stderr=done.stderr)


@pytest.fixture
def local_box(monkeypatch):
    """所有验收命令都走替身 runner；返回占位 sandbox 对象。"""
    monkeypatch.setattr(cr, "run_in_box", _local_run_in_box)
    return object()


def _prepare(
    tmp_path: Path,
    solution: str,
    *,
    original_files: dict[str, str] | None = None,
    added_files: dict[str, str] | None = None,
):
    """造一份「模型改完的仓库」。

    original_files 是题目自带的文件（快照前写好），added_files 是模型后加的作弊文件
    （快照之后才写）——两者分开才能测出「保留题目原有、清掉模型新增」。
    """
    work = tmp_path / "repo"
    work.mkdir()
    (work / "solution.py").write_text(solution, encoding="utf-8")
    for name, body in (original_files or {}).items():
        (work / name).write_text(body, encoding="utf-8")
    before = cr._snapshot_tree(work)
    for name, body in (added_files or {}).items():
        (work / name).write_text(body, encoding="utf-8")
    hidden = work / "tests_hidden"
    hidden.mkdir()
    (hidden / "test_solution.py").write_text(_HIDDEN_TEST, encoding="utf-8")
    test_cmd = f"{sys.executable} -m pytest tests_hidden -q -p no:cacheprovider"
    task = {"test_cmd": test_cmd, "test_timeout_sec": 30}
    return work, before, task


def test_os_exit_cheat_is_rejected(tmp_path: Path, local_box):
    """复现 a：模块里 os._exit(0) 让 pytest 提前退出，没有 junit 报告 -> 不通过。"""
    work, before, task = _prepare(tmp_path, _EXIT_SOLUTION)
    cleaned = cr._sanitize_pytest_files(work, before)
    assert cleaned == []  # 这一招不用配置文件，但不影响它被结构化验收挡住
    passed, detail = cr._run_acceptance_tests(task, work, sandbox=local_box, require_structured_result=True)
    assert passed is False
    assert "隐藏测试" in detail


def test_conftest_exitstatus_cheat_is_cleaned_and_rejected(tmp_path: Path, local_box):
    """复现 b：conftest 改 exitstatus=0；文件先被清掉，退出码即使为 0 也过不了 junit 这关。"""
    work, before, task = _prepare(
        tmp_path,
        _BAD_SOLUTION,
        added_files={"conftest.py": _CONFTEST_CHEAT, "pytest.ini": "[pytest]\n"},
    )
    cleaned = cr._sanitize_pytest_files(work, before)
    assert set(cleaned) == {"conftest.py", "pytest.ini"}
    assert not (work / "conftest.py").exists()
    assert not (work / "pytest.ini").exists()
    passed, detail = cr._run_acceptance_tests(task, work, sandbox=local_box, require_structured_result=True)
    assert passed is False
    assert "结构化验收" in detail


def test_normal_solution_still_passes(tmp_path: Path, local_box):
    """正常解不能被误判：隐藏测试两项全过，junit 通过数等于收集数。"""
    work, before, task = _prepare(tmp_path, "def add(a, b):\n    return a + b\n")
    assert cr._sanitize_pytest_files(work, before) == []
    passed, detail = cr._run_acceptance_tests(task, work, sandbox=local_box, require_structured_result=True)
    assert passed is True, detail
    assert "预期 2 项，junit 通过 2 项" in detail


def test_task_owned_conftest_is_kept(tmp_path: Path):
    """题目自带的 conftest 没被模型碰过就原样保留，正常题不会被误伤。"""
    work, before, task = _prepare(
        tmp_path,
        "def add(a, b):\n    return a + b\n",
        original_files={"conftest.py": "# 题目自带的配置，别删\n"},
    )
    # 注入隐藏测试发生在快照之后，不影响 conftest 的比对
    assert cr._sanitize_pytest_files(work, before) == []
    assert (work / "conftest.py").read_text(encoding="utf-8") == "# 题目自带的配置，别删\n"


def test_modified_task_conftest_is_restored(tmp_path: Path):
    """题目原有但被模型改过的 conftest 还原成原文，不让模型借它改判分。"""
    work, before, task = _prepare(
        tmp_path,
        "def add(a, b):\n    return a + b\n",
        original_files={"conftest.py": "# 原题配置\n"},
        added_files={"conftest.py": _CONFTEST_CHEAT},
    )
    assert cr._sanitize_pytest_files(work, before) == ["conftest.py"]
    assert (work / "conftest.py").read_text(encoding="utf-8") == "# 原题配置\n"


def test_junit_reader_rejects_broken_or_failing_report(tmp_path: Path):
    """报告坏掉 / 有失败项时一律不算通过（底层小函数单独测）。"""
    missing = tmp_path / "missing.xml"
    assert cr._junit_passed_count(missing) is None
    failing = tmp_path / "fail.xml"
    failing.write_text(
        '<testsuite tests="2" failures="1" errors="0" skipped="0"></testsuite>', encoding="utf-8"
    )
    assert cr._junit_passed_count(failing) is None
    ok = tmp_path / "ok.xml"
    ok.write_text(
        '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="0"/></testsuites>',
        encoding="utf-8",
    )
    assert cr._junit_passed_count(ok) == 2
