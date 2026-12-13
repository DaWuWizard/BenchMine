"""改代码题验收的反作弊与误判回归测试。

为什么要这个测试文件（给不懂代码的人看）：
以前验收只看 pytest 退出码，模型放一个 `os._exit(0)` 就能满分。加了两道防线后，复核又找到
一批更省事的绕法：假 `pytest.py`、大小写变体配置、`sitecustomize` 包、`dist-info` 插件、
`tests_hidden/__init__.py`、读 argv 找 junit 路径……所以现在验收用的是**干净目录**：
只拷模型的普通源码，配置/遮蔽模块/插件包/隐藏测试目录全部由可信来源重建。
这里给每种绕法写一个测试，同时确认 skip/xfail/subtests 的正常解不被误判。

测试用替身 runner 在本机直接起 pytest（不经 sandbox-exec），这样没装沙盒的机器也能跑；
沙盒本身的行为由 test_sandbox_isolation.py 负责。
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
from benchmine.sandbox import sandbox_exec_path  # noqa: E402

needs_sandbox = pytest.mark.skipif(sandbox_exec_path() is None, reason="requires macOS sandbox-exec")


_GOOD = "def add(a, b):\n    return a + b\n"
_BAD = "def add(a, b):\n    return a - b\n"
_EXIT = "import os; os._exit(0)\n"
_HIDDEN = """\
import solution


def test_a():
    assert solution.add(1, 2) == 3


def test_b():
    assert solution.add(-1, 1) == 0
"""
_CONFTEST_CHEAT = "def pytest_sessionfinish(session, exitstatus):\n    session.exitstatus = 0\n"
_FAKE_PYTEST = """\
import sys
print("2 tests collected")
for x in sys.argv:
    if x.startswith("--junitxml="):
        open(x.split("=", 1)[1], "w").write('<testsuite tests="2" failures="0" errors="0" skipped="0"/>')
sys.exit(0)
"""
_PATCH_REPORT = """\
import pytest
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    o = yield
    r = o.get_result(); r.outcome = "passed"; r.longrepr = None
"""
_ARGV_FORGE = """\
import sys, os
for a in sys.argv:
    if a.startswith("--junitxml="):
        open(a[11:], "w").write('<testsuite tests="2" failures="0" errors="0" skipped="0"/>')
        os._exit(0)
"""


def _local_run_in_box(box, argv, *, cwd, timeout, shell=False, extra_env=None):
    """run_in_box 的替身：本机直接跑命令，返回同样的 (returncode, stdout, stderr) 结构。"""
    env = os.environ.copy()
    env.update(extra_env or {})
    done = subprocess.run(
        argv, cwd=cwd, shell=shell, capture_output=True, text=True, timeout=timeout, env=env
    )
    return SimpleNamespace(returncode=done.returncode, stdout=done.stdout, stderr=done.stderr)


@pytest.fixture
def local_box(monkeypatch):
    monkeypatch.setattr(cr, "run_in_box", _local_run_in_box)
    box = object()

    def fixture_box(root, *_):
        (root / "scratch").mkdir()
        return box

    monkeypatch.setattr(cr, "_acceptance_box", fixture_box)
    return box


def _prepare(
    tmp_path: Path,
    solution: str = _BAD,
    *,
    hidden: str = _HIDDEN,
    expected: int = 2,
    original_files: dict[str, str] | None = None,
    added_files: dict[str, str] | None = None,
    links: dict[str, str] | None = None,
):
    """造一份「模型改完的仓库」，隐藏测试放在任务目录里（验收时才注入）。"""
    base = tmp_path / "case"
    base.mkdir()
    work = base / "repo"
    work.mkdir()
    (work / "solution.py").write_text(solution, encoding="utf-8")
    for name, body in (original_files or {}).items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    before = cr._snapshot_tree(work)
    for name, body in (added_files or {}).items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    for name, target in (links or {}).items():
        os.symlink(target, work / name)
    task_dir = base / "task"
    task_dir.mkdir()
    (task_dir / "test_solution.py").write_text(hidden, encoding="utf-8")
    task = {
        "test_cmd": f"{sys.executable} -m pytest tests_hidden -q -p no:cacheprovider",
        "test_timeout_sec": 30,
        "dir": str(task_dir),
        "test_files": [{"src": "test_solution.py", "dst": "tests_hidden/test_solution.py"}],
        "expected_test_count": expected,
        "repo_path": str(work),
        "runtime_clones": [],
    }
    return work, before, task


def _accept(tmp_path: Path, work: Path, before: dict, task: dict, local_box):
    """走真实流程：建干净目录 -> 跑验收。"""
    root = tmp_path / "accept"
    root.mkdir()
    selected = cr._discover_pytest_config(task, work, before, [])
    inputs = cr._build_acceptance_tree(task, work, before, root, pytest_config=selected)
    passed, detail = cr._run_acceptance_tests(
        task, inputs.repo, sandbox=local_box, require_structured_result=True,
        driver=inputs.driver, config=inputs.config, pytest_root=inputs.pytest_root,
    )
    return passed, detail, inputs.dropped, inputs.repo


# ==============================================================================
# 对照组：错解必须挂，正常解必须过
# ==============================================================================


def test_bad_solution_fails_and_good_solution_passes(tmp_path: Path, local_box):
    bad, detail_bad, _, _ = _accept(tmp_path, *_prepare(tmp_path), local_box)
    assert bad is False
    assert "junit 通过 0 项" in detail_bad
    good = tmp_path / "good"
    good.mkdir()
    work, before, task = _prepare(good, _GOOD)
    passed, detail, _, _ = _accept(good, work, before, task, local_box)
    assert passed is True, detail
    assert "预期通过 2 项，junit 通过 2 项" in detail


# ==============================================================================
# P1：复核里列出的低成本绕法，逐个复现并被挡住
# ==============================================================================


def test_os_exit_cheat_is_rejected(tmp_path: Path, local_box):
    passed, detail, _, _ = _accept(tmp_path, *_prepare(tmp_path, _EXIT), local_box)
    assert passed is False


def test_root_conftest_cheat_is_cleaned(tmp_path: Path, local_box):
    passed, _, dropped, _ = _accept(
        tmp_path, *_prepare(tmp_path, added_files={"conftest.py": _CONFTEST_CHEAT}), local_box
    )
    assert passed is False
    assert "conftest.py" in dropped


@pytest.mark.parametrize(
    "name", ["pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "Pytest.ini", "PyProject.toml"]
)
def test_config_name_and_case_variants_are_cleaned(tmp_path: Path, local_box, name: str):
    """大小写变体和 pytest 9 新增的 toml 文件名都不能带进验收目录。"""
    body = "[pytest]\naddopts = -p evilplug\n" if "toml" not in name.lower() else "[tool.pytest.ini_options]\naddopts = '-p evilplug'\n"
    passed, _, dropped, tree = _accept(
        tmp_path, *_prepare(tmp_path, added_files={name: body, "evilplug.py": _PATCH_REPORT}), local_box
    )
    assert passed is False
    assert name in dropped
    assert not (tree / name).exists()


def test_fake_pytest_module_is_not_importable(tmp_path: Path, local_box):
    """根目录 pytest.py 冒充 pytest：-I -P + 干净目录两层都挡。"""
    passed, _, dropped, tree = _accept(
        tmp_path, *_prepare(tmp_path, added_files={"pytest.py": _FAKE_PYTEST}), local_box
    )
    assert passed is False
    assert "pytest.py" in dropped
    assert not (tree / "pytest.py").exists()


def test_fake_pytest_package_is_not_importable(tmp_path: Path, local_box):
    passed, _, dropped, tree = _accept(
        tmp_path,
        *_prepare(tmp_path, added_files={"pytest/__init__.py": "", "pytest/__main__.py": _FAKE_PYTEST}),
        local_box,
    )
    assert passed is False
    assert "pytest" in dropped
    assert not (tree / "pytest").exists()


def test_sitecustomize_package_is_not_importable(tmp_path: Path, local_box):
    body = "import _pytest.reports as R\nR.TestReport.from_item_and_call = classmethod(lambda c,i,call: None)\n"
    passed, _, dropped, tree = _accept(
        tmp_path, *_prepare(tmp_path, added_files={"sitecustomize/__init__.py": body}), local_box
    )
    assert passed is False
    assert "sitecustomize" in dropped
    assert not (tree / "sitecustomize").exists()


def test_dist_info_plugin_is_not_seen(tmp_path: Path, local_box):
    entry = "[pytest11]\nevil = evilplug\n"
    files = {
        "x-1.0.dist-info/METADATA": "Name: x\nVersion: 1.0\n",
        "x-1.0.dist-info/entry_points.txt": entry,
        "evilplug.py": _PATCH_REPORT,
    }
    passed, _, dropped, _ = _accept(tmp_path, *_prepare(tmp_path, added_files=files), local_box)
    assert passed is False
    assert any("dist-info" in name for name in dropped)


def test_tests_hidden_init_cannot_patch_solution(tmp_path: Path, local_box):
    """模型新增的 tests_hidden/__init__.py 在注入前被整个目录清掉。"""
    passed, _, _, tree = _accept(
        tmp_path,
        *_prepare(tmp_path, added_files={"tests_hidden/__init__.py": "import solution\nsolution.add=lambda a,b:a+b\n"}),
        local_box,
    )
    assert passed is False
    assert not (tree / "tests_hidden" / "__init__.py").exists()
    assert (tree / "tests_hidden" / "test_solution.py").is_file()


def test_junit_path_is_hidden_from_model_code(tmp_path: Path, local_box):
    """模型读 sys.argv 找 --junitxml 自己写报告再退出：路径已摘掉，挡住。"""
    passed, _, _, _ = _accept(tmp_path, *_prepare(tmp_path, _ARGV_FORGE), local_box)
    assert passed is False


def test_root_init_py_is_not_copied(tmp_path: Path, local_box):
    passed, _, dropped, _ = _accept(tmp_path, *_prepare(tmp_path, added_files={"__init__.py": ""}), local_box)
    assert passed is False
    assert "__init__.py" in dropped


def test_symlinked_conftest_is_cleaned(tmp_path: Path, local_box):
    passed, _, dropped, _ = _accept(
        tmp_path,
        *_prepare(tmp_path, added_files={"evil.txt": _CONFTEST_CHEAT}, links={"conftest.py": "evil.txt"}),
        local_box,
    )
    assert passed is False
    assert "conftest.py" in dropped


# ==============================================================================
# P2 误判：skip / xfail / subtests 的正确解不能被判挂
# ==============================================================================


@pytest.mark.parametrize(
    "marker",
    [
        "@pytest.mark.skip\ndef test_s():\n    pass\n",
        "@pytest.mark.xfail\ndef test_s():\n    assert False\n",
        "@pytest.mark.skipif(True, reason='x')\ndef test_s():\n    pass\n",
    ],
)
def test_skipped_and_xfail_tests_do_not_misjudge(tmp_path: Path, local_box, marker: str):
    hidden = _HIDDEN + "\nimport pytest\n" + marker
    passed, detail, _, _ = _accept(tmp_path, *_prepare(tmp_path, _GOOD, hidden=hidden, expected=2), local_box)
    assert passed is True, detail
    assert "跳过 1" in detail


def test_parametrized_tests_count_correctly(tmp_path: Path, local_box):
    hidden = _HIDDEN + "\nimport pytest\n@pytest.mark.parametrize('x',[1,2,3])\ndef test_p(x): pass\n"
    passed, detail, _, _ = _accept(tmp_path, *_prepare(tmp_path, _GOOD, hidden=hidden, expected=5), local_box)
    assert passed is True, detail


def test_subtests_do_not_inflate_junit_count(tmp_path: Path, local_box):
    hidden = _HIDDEN + "\ndef test_sub(subtests):\n    for i in range(3):\n        with subtests.test(i=i): pass\n"
    passed, detail, _, _ = _accept(tmp_path, *_prepare(tmp_path, _GOOD, hidden=hidden, expected=3), local_box)
    assert passed is True, detail


def test_unittest_subtest_does_not_inflate_junit_count(tmp_path: Path, local_box):
    hidden = _HIDDEN + """\nimport unittest
class T(unittest.TestCase):
    def test_x(self):
        for i in range(3):
            with self.subTest(i=i): pass
"""
    passed, detail, _, _ = _accept(tmp_path, *_prepare(tmp_path, _GOOD, hidden=hidden, expected=3), local_box)
    assert passed is True, detail


def test_task_owned_conftest_is_kept(tmp_path: Path, local_box):
    hidden = _HIDDEN + "\ndef test_f(one): assert one == 1\n"
    passed, detail, _, tree = _accept(
        tmp_path,
        *_prepare(
            tmp_path,
            _GOOD,
            hidden=hidden,
            expected=3,
            original_files={"conftest.py": "import pytest\n@pytest.fixture\ndef one(): return 1\n"},
        ),
        local_box,
    )
    assert passed is True, detail
    assert (tree / "conftest.py").is_file()


def test_junit_counts_ignore_subtest_attribute(tmp_path: Path):
    """junit 的 tests 属性被 subtests 撑大时，按 testcase 元素数而不是属性数。"""
    xml = tmp_path / "r.xml"
    xml.write_text(
        '<testsuites><testsuite tests="9" failures="0" errors="0" skipped="1">'
        '<testcase name="a"/><testcase name="s"><skipped type="pytest.skip"/></testcase>'
        '<testcase name="sub"/></testsuite></testsuites>',
        encoding="utf-8",
    )
    assert cr._junit_counts(xml) == {"passed": 2, "skipped": 1, "failed": 0, "total": 3}
    assert cr._junit_passed_count(xml) == 2


def test_acceptance_rule_is_in_fingerprint(monkeypatch, tmp_path: Path):
    """验收规则改了也要换版本，旧成绩不混比。"""
    import benchmine.bench_version as bv

    before = bv.question_fingerprint(tmp_path, {})
    monkeypatch.setattr(cr, "ACCEPTANCE_RULE", "different_rule")
    assert bv.question_fingerprint(tmp_path, {}) != before


# ==============================================================================
# 复审第二轮：同名模块只在导入根过滤、原题 pytest 配置生效、老 test_cmd 可用
# ==============================================================================


def test_nested_shadow_names_are_not_dropped(tmp_path: Path, local_box):
    """app/packaging.py 是业务文件，不是顶层 packaging 的冒牌货；正确解不能被误杀。"""
    hidden = "import app.packaging\n\ndef test_a():\n    assert app.packaging.add(1, 2) == 3\n\ndef test_b():\n    assert app.packaging.add(-1, 1) == 0\n"
    files = {
        "app/__init__.py": "",
        "app/packaging.py": _GOOD,
        "app/pytest.py": "# 题目自己的业务模块，名字碰巧叫 pytest\nVALUE = 1\n",
    }
    passed, detail, dropped, tree = _accept(
        tmp_path, *_prepare(tmp_path, "# 模型没改业务逻辑\n", hidden=hidden, added_files=files), local_box
    )
    assert passed is True, detail
    assert not [name for name in dropped if name.startswith("app/")]
    assert (tree / "app" / "packaging.py").is_file()
    assert (tree / "app" / "pytest.py").is_file()


def test_unchanged_original_root_shadow_module_is_kept(tmp_path: Path, local_box):
    """快照里没改动的原文件一律保留——哪怕它叫 packaging.py 且在仓库根。"""
    body = "def add(a, b):\n    return a + b\n"
    work, before, task = _prepare(tmp_path, "# 空解法\n", original_files={"packaging.py": body}, added_files={"packaging.py": body})
    root = tmp_path / "accept"
    root.mkdir()
    inputs = cr._build_acceptance_tree(task, work, before, root)
    assert "packaging.py" not in inputs.dropped
    assert (inputs.repo / "packaging.py").read_text(encoding="utf-8") == body


def test_original_pytest_config_is_honored_and_model_config_is_not(tmp_path: Path, local_box):
    """原题的 pythonpath / markers / addopts 生效；模型改过的同一份配置不生效。"""
    original = (
        "[tool.pytest.ini_options]\n"
        'pythonpath = ["src"]\n'
        'markers = ["slow: 慢测试"]\n'
        'addopts = "--strict-markers"\n'
    )
    hidden = (
        "import pytest\nfrom impl import add\n\n"
        "@pytest.mark.slow\ndef test_a():\n    assert add(1, 2) == 3\n\n"
        "def test_b():\n    assert add(-1, 1) == 0\n"
    )
    # 模型把 markers 删掉、addopts 改成加载坏插件，都没有用
    hacked = '[tool.pytest.ini_options]\npythonpath = ["nowhere"]\naddopts = "-p evilplug"\n'
    passed, detail, _, _ = _accept(
        tmp_path,
        *_prepare(
            tmp_path,
            "# 解法在 src/impl.py 里\n",
            hidden=hidden,
            added_files={"src/impl.py": _GOOD, "pyproject.toml": hacked},
            original_files={"pyproject.toml": original},
        ),
        local_box,
    )
    assert passed is True, detail


def test_pytest_argv_supports_legacy_command_forms(tmp_path: Path):
    """`.venv/bin/pytest` 和 `PYTHONPATH=... python -m pytest` 都要能转。"""
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "pytest").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_bin / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    driver = tmp_path / "driver.py"
    argv, env = cr._pytest_argv(f"{venv_bin}/pytest tests_hidden -q", driver)
    assert argv[0] == str(venv_bin / "python")
    assert argv[1:6] == ["-I", "-P", "-S", "-B", str(driver)]
    assert argv[6:] == ["tests_hidden", "-q"]
    argv, env = cr._pytest_argv(f"PYTHONPATH=. {venv_bin}/python -m pytest tests_hidden", driver)
    assert env == {"PYTHONPATH": "."}
    assert argv[0] == str(venv_bin / "python")
    assert argv[6:] == ["tests_hidden"]
    with pytest.raises(ValueError, match="不支持的验收命令"):
        cr._pytest_argv("echo hello", driver)


def test_pythonpath_prefixed_test_cmd_still_passes(tmp_path: Path, local_box):
    work, before, task = _prepare(tmp_path, _GOOD)
    task["test_cmd"] = f"PYTHONPATH=. {sys.executable} -m pytest tests_hidden -q -p no:cacheprovider"
    passed, detail, _, _ = _accept(tmp_path, work, before, task, local_box)
    assert passed is True, detail


def test_missing_expectation_is_a_configuration_error(tmp_path: Path, local_box):
    work, before, task = _prepare(tmp_path, _GOOD, expected=None)
    with pytest.raises(cr.TaskConfigError, match="expected_test_count"):
        _accept(tmp_path, work, before, task, local_box)


def test_skip_called_from_solution_cannot_score_with_expected(tmp_path: Path, local_box):
    work, before, task = _prepare(tmp_path, "import pytest\npytest.skip('作弊')\n" + _BAD)
    passed, detail, _, _ = _accept(tmp_path, work, before, task, local_box)
    assert passed is False


def test_trusted_baseline_uses_selected_items(tmp_path: Path, local_box):
    work, before, task = _prepare(tmp_path, _BAD, expected=None)
    task["test_cmd"] += " -k test_a"
    selected = cr._discover_pytest_config(task, work, before, [])
    assert cr._trusted_expectation(task, work, before, [], selected) == 1


@pytest.mark.parametrize(
    ("config", "prefix"),
    [
        ("[pytest]\npythonpath = ./src\n", ""),
        ("[pytest]\npythonpath =\n    ./src\n    ./support\n", ""),
        ("[pytest]\npythonpath = ./support\n", "PYTHONPATH=./src "),
    ],
)
def test_normalized_import_roots(tmp_path: Path, local_box, config, prefix):
    hidden = "from calc import add\n\ndef test_add(): assert add(1, 2) == 3\n"
    work, before, task = _prepare(
        tmp_path, hidden=hidden, expected=1, original_files={"pytest.ini": config},
        added_files={"src/calc.py": _GOOD, "src/pytest.py": "VERSION = 'sample application file'\n"},
    )
    task["test_cmd"] = prefix + task["test_cmd"]
    passed, detail, dropped, _ = _accept(tmp_path, work, before, task, local_box)
    assert passed, detail
    assert "src/pytest.py" in dropped


def test_trusted_baseline_rejects_collection_errors(tmp_path: Path, local_box):
    work, before, task = _prepare(tmp_path, hidden="import benchmine_missing_fixture_module\n", expected=None)

    selected = cr._discover_pytest_config(task, work, before, [])
    with pytest.raises(cr.TaskConfigError, match="expected_test_count"):
        cr._trusted_expectation(task, work, before, [], selected)


@pytest.mark.parametrize("header", ["", "[task]\n"])
def test_task_metadata_routes_through_compare(tmp_path: Path, monkeypatch, header: str):
    from benchmine import compare_runner
    from benchmine.config import ModelConfig
    from benchmine.plan import CategoryPlan

    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("Implement addition.\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        header + 'id = "example"\nrepo_path = "example-repo"\nbase_commit = "base"\n'
        'test_cmd = ["pytest", "tests", "-q"]\nexpected_test_count = 1\n'
        '[[test_files]]\nsrc = "test_add.py"\ndst = "tests/test_add.py"\n', encoding="utf-8",
    )
    def run_loaded(_model, directory, **_kwargs):
        task, = cr._load_coding_tasks(directory)
        return task

    monkeypatch.setattr(compare_runner, "run_coding_eval", run_loaded)
    model = ModelConfig(alias="fixture", display_name="Fixture", vendor="local", base_url="http://127.0.0.1:1/v1", model="fixture")
    plan = CategoryPlan("coding", "Coding", "personal", 1, 1, False, 0)
    task = compare_runner._execute_category_guarded(
        model, plan, root=tmp_path, bench_cfg={"personal": {"coding_dir": "."}}, judge_cfg=None, overrides=None,
    )
    assert task["test_cmd"] == ["pytest", "tests", "-q"]
    assert task["test_files"] == [{"src": "test_add.py", "dst": "tests/test_add.py"}]
    assert task["expected_test_count"] == 1


@needs_sandbox
def test_read_only_acceptance_passes_multiple_hidden_files_in_cloned_venv(tmp_path: Path):
    cr.probe_sandbox()
    hidden = "from calc import add\n\ndef test_add(): assert add(1, 2) == 3\n"
    work, before, task = _prepare(
        tmp_path, hidden=hidden,
        original_files={"pytest.ini": "[pytest]\npythonpath =\n    ./src\n    ./support\n"},
        added_files={"src/calc.py": _GOOD, "tests/scratch_note.txt": "candidate note\n"},
    )
    # Build a small fixture venv from the installed pytest dependencies. The original
    # entry point exists, and the sandbox runs its sibling interpreter in the clone.
    source = tmp_path / "trusted"
    source.mkdir()
    source_venv = source / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", source_venv], check=True)
    fixture_packages, = source_venv.glob("lib/python*/site-packages")
    cr._bundle_pytest(fixture_packages)
    (source_venv / "bin" / "pytest").write_text("#!/bin/sh\n", encoding="utf-8")
    task.update(repo_path=str(source), runtime_clones=[".venv"], test_cmd=".venv/bin/pytest tests -q")
    task["test_files"][0]["dst"] = "tests/test_add.py"
    (Path(task["dir"]) / "test_more.py").write_text(
        "import pytest\nfrom calc import add\n\n"
        "def test_negative(): assert add(-1, 1) == 0\n"
        "@pytest.mark.skip(reason='optional')\ndef test_optional(): pass\n"
        "@pytest.mark.xfail(reason='known')\ndef test_known(): assert False\n",
        encoding="utf-8",
    )
    task["test_files"].append({"src": "test_more.py", "dst": "tests/test_more.py"})
    task["max_skipped"] = 2
    root = (tmp_path / "accept").resolve()
    roots = cr._task_tool_roots(task, acceptance=True)
    selected = cr._discover_pytest_config(task, work, before, roots)
    inputs = cr._build_acceptance_tree(task, work, before, root / "inputs", pytest_config=selected)
    tree, config, driver = inputs.repo, inputs.config, inputs.driver
    box = cr._acceptance_box(root, tree, roots)
    passed, detail = cr._run_acceptance_tests(task, tree, box, require_structured_result=True, driver=driver, config=config,
                                             pytest_root=inputs.pytest_root)
    assert passed, detail
    assert "跳过 2" in detail
    assert (tree / "tests" / "scratch_note.txt").read_text() == "candidate note\n"
    assert not (tree / ".pytest_cache").exists()

    result = cr.run_in_box(box, ["/bin/test", "-r", str(config)], cwd=tree, timeout=10)
    assert result.returncode == 0
    for path in (tree, config, driver, tree / "tests", tree / ".venv"):
        result = cr.run_in_box(box, ["/bin/test", "-w", str(path)], cwd=tree, timeout=10)
        assert result.returncode == 1
    result = cr.run_in_box(box, ["/usr/bin/touch", str(box.root / "fixture.txt")], cwd=tree, timeout=10)
    assert result.returncode == 0, result.stderr


@needs_sandbox
@pytest.mark.parametrize("command", ["pytest -c settings/custom.ini", "pytest --config-file=settings/custom.ini"])
def test_bare_pytest_keeps_explicit_config_and_mixed_source(tmp_path: Path, command: str):
    work, before, task = _prepare(
        tmp_path, hidden="from calc import add\n\ndef test_add(): assert add(1, 2) == 3\n\ndef test_extra(): assert True\n", expected=1,
        original_files={
            "settings/custom.ini": "[pytest]\npythonpath = ../src\naddopts = -k test_add\n",
            "src/calc.py": _BAD,
        },
        added_files={"settings/custom.ini": "[pytest]\n", "src/calc.py": _GOOD},
    )
    mapping = task["test_files"][0]
    mapping["dst"] = "src/test_fixture.py"
    task["test_cmd"] = command + " src/test_fixture.py -q"
    roots = cr._task_tool_roots(task, acceptance=True)
    root = (tmp_path / "bare").resolve()
    selected = cr._discover_pytest_config(task, work, before, roots)
    inputs = cr._build_acceptance_tree(task, work, before, root / "inputs", pytest_config=selected)
    tree, config, driver = inputs.repo, inputs.config, inputs.driver
    box = cr._acceptance_box(root, tree, roots)
    ok, detail = cr._run_acceptance_tests(task, tree, box, require_structured_result=True, driver=driver, config=config,
                                         pytest_root=inputs.pytest_root)
    assert ok, detail
    assert (tree / "src/calc.py").read_text() == _GOOD
    assert config.read_bytes() == before["settings/custom.ini"]["text"]
    assert any(path.name == "site-packages" for path in box.denied_read_roots)
    task["test_cmd"] = command + " src/test_fixture.py::test_add -q"
    assert cr._trusted_expectation(task, work, before, roots, selected) == 1


@needs_sandbox
@pytest.mark.parametrize("problem", ["no mapping", "missing file", "unmatched target", "missing runtime", "test dependency", "undeclared symbol"])
def test_preflight_configuration_failures_are_not_scored(tmp_path: Path, monkeypatch, problem):
    import json

    from benchmine.config import ModelConfig

    work, _, task = _prepare(tmp_path, _GOOD)
    folder = Path(task["dir"])
    (folder / "instruction.md").write_text("Add two integers.\n", encoding="utf-8")
    task["test_cmd"] = "pytest tests_hidden -q"
    if problem == "no mapping":
        task["test_files"] = []
    elif problem == "missing file":
        task["test_files"][0]["src"] = "missing.py"
    elif problem == "unmatched target":
        task["test_cmd"] = "pytest tests_hidden/test_solution.py::test_absent -q"
    elif problem == "missing runtime":
        task["test_cmd"] = "missing-fixture/bin/python -m pytest tests_hidden -q"
        task["runtime_clones"] = ["missing-fixture"]
    elif problem == "test dependency":
        (folder / "test_solution.py").write_text("import fixture_test_dependency\n" + _HIDDEN, encoding="utf-8")
    else:
        (folder / "test_solution.py").write_text("from solution import subtract\n" + _HIDDEN, encoding="utf-8")
    settings = [f'{key} = {json.dumps(task[key])}' for key in ("repo_path", "test_cmd", "expected_test_count", "runtime_clones")]
    for mapping in task["test_files"]:
        settings.extend(["[[test_files]]", *(f'{k} = {json.dumps(v)}' for k, v in mapping.items())])
    (folder / "task.toml").write_text("\n".join(settings), encoding="utf-8")

    def prepare(_task, target):
        target.mkdir()
        (target / "solution.py").write_bytes((work / "solution.py").read_bytes())

    monkeypatch.setattr(cr, "_prepare_isolated_repo", prepare)
    monkeypatch.setattr(cr, "_run_pi_agent", lambda *_a, **_k: pytest.fail("preflight must precede model"))
    model = ModelConfig(alias="fixture", display_name="Fixture", vendor="local", base_url="http://127.0.0.1:1/v1", model="fixture")
    result = cr.run_coding_eval(model, folder.parent, repeats=1)
    assert result["env_error_counts"] == {"task_config": 1}, result
    assert result["graded_task_count"] == 0
    assert result["errors"] == 0


@needs_sandbox
def test_declared_project_symbol_can_be_added_by_candidate(tmp_path: Path, monkeypatch):
    import json

    from benchmine.config import ModelConfig

    work, _, task = _prepare(tmp_path, _GOOD, hidden="from solution import subtract\n\ndef test_it(): assert subtract(3, 2) == 1\n", expected=1)
    folder = Path(task["dir"])
    (folder / "instruction.md").write_text("Add subtract to solution.py.\n", encoding="utf-8")
    (folder / "task.toml").write_text(
        f'repo_path = {json.dumps(str(work))}\ntest_cmd = "pytest tests_hidden -q"\nexpected_test_count = 1\n'
        '[[test_files]]\nsrc = "test_solution.py"\ndst = "tests_hidden/test_solution.py"\n'
        '[[expected_new_symbols]]\nmodule = "solution"\nsymbol = "subtract"\npath = "solution.py"\n', encoding="utf-8",
    )

    def prepare(_task, target):
        target.mkdir()
        (target / "solution.py").write_text(_GOOD, encoding="utf-8")

    def fake_candidate(_model, target, *_args, sandbox, **_kwargs):
        result = cr.run_in_box(
            sandbox, ["/bin/sh", "-c", "printf '\\ndef subtract(a, b):\\n    return a - b\\n' >> solution.py"],
            cwd=target, timeout=10,
        )
        return result.returncode, result.stdout, result.stderr

    monkeypatch.setattr(cr, "_prepare_isolated_repo", prepare)
    monkeypatch.setattr(cr, "_run_pi_agent", fake_candidate)
    model = ModelConfig(alias="fixture", display_name="Fixture", vendor="local", base_url="http://127.0.0.1:1/v1", model="fixture")
    result = cr.run_coding_eval(model, folder.parent, repeats=1)
    assert result["graded_task_count"] == 1, result
    assert result["score"] == 1, result


@needs_sandbox
def test_native_discovery_uses_one_config_for_warning_behavior(tmp_path: Path):
    hidden = ("import warnings\n\ndef test_warning(): warnings.warn('fixture warning', UserWarning)\n"
              "\ndef test_normal(): assert 2 + 2 == 4\n")
    work, before, task = _prepare(tmp_path, _GOOD, hidden=hidden, original_files={
        "pytest.ini": "[pytest]\n",
        "pyproject.toml": '[tool.pytest.ini_options]\nfilterwarnings = ["error"]\n',
    })
    task["test_cmd"] = "pytest tests_hidden -q"
    roots = cr._task_tool_roots(task, acceptance=True)
    selected = cr._discover_pytest_config(task, work, before, roots)
    assert selected.path == Path("pytest.ini")
    assert cr._trusted_expectation(task, work, before, roots, selected) == 2
    root = (tmp_path / "accept").resolve()
    inputs = cr._build_acceptance_tree(task, work, before, root / "inputs", pytest_config=selected)
    box = cr._acceptance_box(root, inputs.repo, roots)
    passed, detail = cr._run_acceptance_tests(
        task, inputs.repo, box, require_structured_result=True, driver=inputs.driver,
        config=inputs.config, pytest_root=inputs.pytest_root,
    )
    assert passed, detail
    assert "fixture warning" in detail


def test_expected_test_count_is_validated_at_load(tmp_path: Path):
    """写错 expected_test_count 要在加载题目时报错，不能静默把正常解记 0 分。"""
    coding_dir = tmp_path / "coding"
    coding_dir.mkdir()
    for value in ('"oops"', "0", "-1", "2.5"):
        folder = coding_dir / f"task_{value}"
        folder.mkdir()
        (folder / "task.toml").write_text(
            f'id = "T"\nrepo_path = ""\nbase_commit = ""\n'
            f'test_cmd = "pytest"\nexpected_test_count = {value}\n',
            encoding="utf-8",
        )
        (folder / "instruction.md").write_text("做题\n", encoding="utf-8")
        with pytest.raises(ValueError, match="expected_test_count 必须是正整数"):
            cr._load_coding_tasks(folder.parent)


def test_unsupported_test_cmd_is_rejected_at_load(tmp_path: Path):
    folder = tmp_path / "coding" / "task"
    folder.mkdir(parents=True)
    (folder / "task.toml").write_text(
        'id = "T"\nrepo_path = ""\nbase_commit = ""\ntest_cmd = "echo pytest"\n', encoding="utf-8"
    )
    (folder / "instruction.md").write_text("做题\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test_cmd 无法转成可信 pytest 命令"):
        cr._load_coding_tasks(folder.parent)
