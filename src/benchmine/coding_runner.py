"""改代码测评模块：采用 Harbor 任务格式，在隔离临时副本中通过 pi 执行修改并用原 PR 测试判分。

隔离有两层，缺一不可：
  1. 文件层：每题一份临时 git 副本，模型改完立刻销毁（`_prepare_isolated_repo`）；
  2. 进程层：模型和验收测试都在 macOS 沙盒里跑（`benchmine.sandbox`），
     做题阶段读不到主目录、参考答案、隐藏测试与钥匙串，只能连本地模型代理。
沙盒起不来时这一题记环境错误（kind=sandbox），**绝不退回不隔离**。

沙盒之外还有几条铁律（都是 PR #2 复核发现的越狱路径，别再改回去）：
  - **沙盒外不执行模型能改的东西**：不跑 `git diff`（模型的 `.git/config` 里写个
    `core.fsmonitor` 就等于让评测程序替它执行命令），改动量由 `_diff_stat` 在 Python 里
    对着运行前快照算，一行模型代码都不执行。
  - **不跟随模型留下的软链接**：隐藏测试由 `_safe_write_into` 写入，路径每一级都先
    lstat，遇到软链接就删掉重建成真目录，绝不写到笼子外去。
  - **验收在独立的临时目录里做**：模型改完的代码拷一份到新的临时根目录再注入隐藏测试，
    做题阶段的后台进程在这之前已按指纹全部杀掉（见 `benchmine.box_processes`）。
  - **模型接口走本地代理**：沙盒只放通代理端口，里面只有占位密钥；真网关地址与密钥
    不进沙盒，代理也只放行本题所测模型的对话请求（见 `benchmine.model_proxy`）。
  - **验收阶段完全断网**：验收笼子的 `endpoints` 是空的，跑模型代码时连不上任何接口。
  - **pytest 配置文件先洗一遍**：模型新增/改动的 conftest.py、pytest.ini、pyproject.toml 等
    能在 pytest 启动时改判分的文件，验收前一律清掉（题目自带的原样保留）。
  - **验收输入只读**：代码副本、配置、启动器、隐藏测试和依赖都是只读的。题目未给出
    预期通过数时，在模型运行前从可信起始提交独立建立基线；两个阶段不共用工作目录或产物。

  诚实说明：模型代码和隐藏测试在**同一个进程**里跑，运行时能 import pytest 并改它的内部状态；
  本报告只能提高作弊门槛，挡不住同进程里蓄意伪造 junit 内容的攻击。这点不夸大。
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import site
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, NamedTuple

from benchmine.client import write_isolated_pi_agent_dir
from benchmine.config import ModelConfig
from benchmine.model_proxy import DUMMY_API_KEY, ModelProxy
from benchmine.plan import select_task_indices
from benchmine.sandbox import (
    BoxResult,
    SandboxUnavailable,
    TaskSandbox,
    new_run_token,
    probe_sandbox,
    run_in_box,
    venv_read_roots,
)
from benchmine.scoring import TASK_CONFIG, TOOL_FAILURE, build_category_result, classify_env_error

logger = logging.getLogger(__name__)

# 验收规则名：进题库指纹。改验收口径（干净目录 / 结构化结果 / 预期数算法）就换名字。
ACCEPTANCE_RULE = "readonly_inputs_native_config_declared_imports_v5"


class TaskConfigError(ValueError):
    """可信验收输入缺失或无效。"""

    env_error_kind = TASK_CONFIG


class PytestConfig(NamedTuple):
    path: Path | None
    root: Path
    pythonpath: list[str]


class AcceptanceInputs(NamedTuple):
    repo: Path
    config: Path
    driver: Path
    dropped: list[str]
    pytest_root: Path


_PYTEST_DISCOVERY_NAMES = frozenset({
    "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "pyproject.toml", "tox.ini", "setup.cfg",
})


# 改动量快照时跳过的目录：这些是依赖缓存，不是模型改的答案
_SNAPSHOT_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache"}
# 只给「小文本文件」留内容（算增删行数用），大文件只记指纹
_SNAPSHOT_TEXT_LIMIT = 200_000

# pytest / Python 启动时会主动读的配置名。比较一律 casefold：macOS 文件系统默认不分
# 大小写，模型写一个 `Pytest.ini` 在你这台机器上就是 `pytest.ini`。
_PYTEST_CONFIG_NAMES = frozenset(
    {
        *_PYTEST_DISCOVERY_NAMES,
        "conftest.py",
        "sitecustomize.py",  # Python 启动时自动 import
        "usercustomize.py",
    }
)

# 会遮蔽真依赖的模块/包名：模型放一个 `pytest.py` 就能让 `python -m pytest` 跑它自己的
# 假测试，再自己写一份 junit。验收目录是「白名单干净目录」，这些名字一律不拷进去。
_SHADOW_NAMES = frozenset(
    {
        "pytest", "_pytest", "pluggy", "iniconfig", "packaging", "pygments",
        "sitecustomize", "usercustomize", "tests_hidden",
    }
)
_UNTRUSTED_DIR_SUFFIXES = (".dist-info", ".egg-info")

# 验收启动参数由可信启动器在导入被测代码前读入。报告仍属于同进程评分边界。
# Python 用 -I -P -S 启动，从可信解释器的依赖目录加载 pytest，不执行 .pth 启动代码。
_ACCEPTANCE_DRIVER = '''\
"""BenchMine 验收启动器（可信文件，不在模型能改的仓库里）。"""
import inspect
import json
import os
from pathlib import Path
import re
import site
import sys

junit = os.environ.pop("BENCHMINE_ACCEPT_JUNIT", "")
config = os.environ.pop("BENCHMINE_ACCEPT_CONFIG", "")
root = os.environ.pop("BENCHMINE_ACCEPT_ROOT", "")
pythonpath = os.environ.pop("PYTHONPATH", "")
hidden = {Path(root) / p for p in json.loads(os.environ.pop("BENCHMINE_ACCEPT_FILES", "[]"))}
baseline = os.environ.pop("BENCHMINE_BASELINE_RESULT", "")
mode = os.environ.pop("BENCHMINE_ACCEPT_MODE", "")
discovery = os.environ.pop("BENCHMINE_ACCEPT_DISCOVERY", "")
pytest_root = os.environ.pop("BENCHMINE_ACCEPT_PYTEST_ROOT", "")
os.environ.pop("PYTEST_ADDOPTS", None)
args = list(sys.argv[1:])

prefix = Path(sys.executable).parent.parent
venv_config = prefix / "pyvenv.cfg"
prefixes = [sys.prefix, sys.exec_prefix]
if venv_config.is_file():
    settings = dict(line.partition("=")[::2] for line in venv_config.read_text().splitlines() if "=" in line)
    system_site = any(k.strip().lower() == "include-system-site-packages" and v.strip().lower() == "true"
                      for k, v in settings.items())
    prefixes = [str(prefix), *prefixes] if system_site else [str(prefix)]
    sys.prefix = sys.exec_prefix = str(prefix)
bundled = Path(__file__).with_name("pytest-runtime")
if bundled.is_dir():
    sys.path.insert(0, str(bundled))
else:
    sys.path.extend(site.getsitepackages(prefixes))
import pytest

if mode == "discover":
    from _pytest.config import get_config
    from _pytest.config.findpaths import determine_setup

    native = get_config(args)
    known, unknown = native._parser.parse_known_and_unknown_args(args)
    has_overrides = "override_ini" in inspect.signature(determine_setup).parameters
    file_args = known.file_or_dir if has_overrides else [*known.file_or_dir, *unknown]
    kwargs = dict(inifile=config or None, args=file_args, rootdir_cmd_arg=known.rootdir or None,
                  invocation_dir=Path(root))
    if has_overrides:
        kwargs["override_ini"] = known.override_ini
    selected_root, selected_config, entries, *_ = determine_setup(**kwargs)
    value = entries.get("pythonpath", "")
    if not has_overrides:
        for option in known.override_ini or ():
            name, _, override = option.partition("=")
            if name.strip() == "pythonpath":
                value = override
    Path(discovery).write_text(json.dumps([str(selected_root), str(selected_config or ""),
                                         getattr(value, "value", value)]), encoding="utf-8")
    sys.exit(0)

class HiddenTests:
    def __init__(self):
        self.collection_errors = []
        self.missing_symbols = []

    def pytest_sessionstart(self, session):
        for argument in session.config.args:
            target = (Path(root) / argument.split("::", 1)[0]).resolve()
            if not any(target == path or target in path.parents for path in hidden):
                raise pytest.UsageError("BenchMine test selection must match configured hidden test files")

    def pytest_ignore_collect(self, collection_path):
        if collection_path not in hidden and not any(collection_path in path.parents for path in hidden):
            return True

    def pytest_collection_modifyitems(self, items):
        if any(item.path not in hidden for item in items):
            raise pytest.UsageError("BenchMine only scores configured hidden test files")

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors.append(report.nodeid)

    def pytest_exception_interact(self, node, call, report):
        if not baseline or call.when != "collect" or node.path not in hidden:
            return
        error = call.excinfo.value
        if isinstance(error, pytest.Collector.CollectError):
            error = error.__cause__
        if type(error) is not ImportError or not error.name or not error.path:
            return
        match = re.match(r"^cannot import name '([A-Za-z_][A-Za-z_0-9]*)' from ", str(error))
        if match is None:
            return
        last_frame = error.__traceback__
        while last_frame.tb_next is not None:
            last_frame = last_frame.tb_next
        if Path(last_frame.tb_frame.f_code.co_filename).resolve() == node.path:
            self.missing_symbols.append([report.nodeid, error.name, match[1], str(Path(error.path).resolve())])

    def pytest_collection_finish(self, session):
        if baseline:
            Path(baseline).write_text(json.dumps([len(session.items), self.collection_errors, self.missing_symbols]),
                                      encoding="utf-8")

# Preserve PYTHONPATH for application imports without using it to bootstrap pytest.
if pythonpath:
    sys.path[:0] = pythonpath.split(os.pathsep)
sys.path.insert(0, root)
scratch = Path(junit).parent
options = ["-c", config, "--junitxml=" + junit,
           "-o", "cache_dir=" + str(scratch / "pytest-cache")]
if pytest_root:
    options.append("--rootdir=" + pytest_root)
if mode == "collect":
    options.append("--collect-only")
end = args.index("--") if "--" in args else len(args)
sys.exit(pytest.main([*args[:end], *options, *args[end:]], plugins=[HiddenTests()]))
'''


# ==============================================================================
# 任务加载与隔离环境准备：从 git 仓库检出改动前提交，并浅克隆依赖目录
# ==============================================================================


def load_task_metadata(toml_path: Path) -> dict[str, Any]:
    meta = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    if isinstance(meta.get("task"), dict):
        return {**meta.pop("task"), **meta}
    return meta


def _load_coding_tasks(coding_dir: Path) -> list[dict[str, Any]]:
    """扫描 private/coding 下每个 Harbor 风格任务目录的 task.toml 与 instruction.md。"""
    tasks: list[dict[str, Any]] = []
    for subdir in sorted(p for p in coding_dir.iterdir() if p.is_dir()):
        toml_path = subdir / "task.toml"
        instr_path = subdir / "instruction.md"
        if not toml_path.is_file() or not instr_path.is_file():
            continue
        meta = load_task_metadata(toml_path)
        meta["dir"] = subdir
        meta["instruction"] = instr_path.read_text(encoding="utf-8")
        task_id = str(meta.get("id") or subdir.name)
        meta["id"] = task_id
        # 配置写错要在加载时报错，不能到验收时静默记成「模型答错」的 0 分。
        expected = meta.get("expected_test_count")
        if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0):
            raise ValueError(f"题目 {task_id} 的 expected_test_count 必须是正整数，实际是 {expected!r}")
        max_skipped = meta.get("max_skipped")
        if max_skipped is not None and (
            isinstance(max_skipped, bool) or not isinstance(max_skipped, int) or max_skipped < 0
        ):
            raise ValueError(f"题目 {task_id} 的 max_skipped 必须是非负整数，实际是 {max_skipped!r}")
        test_cmd = meta.get("test_cmd")
        if test_cmd and _is_pytest_command(test_cmd):
            try:
                _pytest_argv(test_cmd, Path("<trusted-driver>"))
            except ValueError as exc:
                raise ValueError(f"题目 {task_id} 的 test_cmd 无法转成可信 pytest 命令：{exc}") from exc
        tasks.append(meta)
    return tasks


def _prepare_isolated_repo(task: dict[str, Any], workdir: Path) -> None:
    """在临时目录中检出 base_commit 并克隆依赖环境（不污染原仓库）。

    只拉 base_commit 这一个提交（--depth=1），不整库克隆：原仓库的后续提交里就是标准答案，
    整库克隆的话，模型一句 `git log --all` 就能抄到。
    """
    repo_path = _source_repo(task)
    if not repo_path.is_dir():
        raise TaskConfigError(f"题目配置找不到源码仓库: {repo_path}")

    def git(cwd: Path, *args: str) -> str:
        done = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True, timeout=60)
        return done.stdout.strip()

    try:
        commit = git(repo_path, "rev-parse", "--verify", f"{task['base_commit']}^{{commit}}")
    except (KeyError, subprocess.CalledProcessError) as exc:
        raise TaskConfigError("题目配置的 base_commit 无法检出") from exc
    workdir.mkdir(parents=True, exist_ok=True)
    git(workdir, "init", "--quiet")
    git(workdir, "remote", "add", "origin", str(repo_path))
    git(workdir, "fetch", "--quiet", "--depth=1", "--no-tags", "origin", commit)
    git(workdir, "checkout", "--quiet", "--detach", commit)
    _restore_runtime_clones(task, workdir)


def _source_repo(task: dict[str, Any]) -> Path:
    """题目的原仓库路径（模型碰不到，只读它是安全的）。"""
    if "repo_path" not in task:
        raise TaskConfigError("题目配置缺少 repo_path")
    return Path(str(task["repo_path"])).expanduser().resolve()


def _task_tool_roots(task: dict[str, Any], *, acceptance: bool = False) -> list[Path]:
    """这道题的解释器需要放通哪些目录：只根据原仓库推算。"""
    roots = venv_read_roots(_source_repo(task), [str(rel) for rel in _runtime_paths(task)]) if task.get("repo_path") else []
    if acceptance and _uses_bundled_pytest(task):
        python = Path(sys._base_executable).resolve()
        base = Path(sys.base_prefix).resolve()
        if python.is_relative_to(base):
            lib = base / "lib"
            stdlib = lib / f"python{sys.version_info.major}.{sys.version_info.minor}"
            roots.extend([python, stdlib])
            roots.extend(path for path in lib.glob("libpython*.dylib") if path.is_file())
    return roots


# ==============================================================================
# 不执行模型代码的两件事：改动量统计、隐藏测试注入
# ==============================================================================


def _snapshot_tree(
    root: Path, *, capture_config: bool = False, trusted_paths: tuple[Path, ...] = ()
) -> dict[str, dict[str, Any]]:
    """给工作目录拍一张快照：只读文件、不跟随软链接、不执行任何东西。

    快照用来事后算「模型改了多少」——以前是跑 `git diff --stat`，但 `.git/config` 是模型
    能改的（`core.fsmonitor` 就是一条会被执行的命令），评测程序不能在笼子外替它跑。
    """
    snapshot: dict[str, dict[str, Any]] = {}
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _SNAPSHOT_SKIP_DIRS]
        for name in filenames:
            full = Path(dirpath) / name
            rel = str(full.relative_to(root))
            try:
                info = os.lstat(full)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                try:
                    target = os.readlink(full)
                except OSError:
                    target = ""
                snapshot[rel] = {"kind": "link", "size": 0, "digest": target, "text": None}
                continue
            if not stat.S_ISREG(info.st_mode):
                # 管道 / 设备文件一律不读（读了会卡住，也不该碰）
                snapshot[rel] = {"kind": "other", "size": int(info.st_size), "digest": "", "text": None}
                continue
            text: bytes | None = None
            digest = ""
            try:
                with open(full, "rb") as handle:
                    trusted = capture_config and name.casefold() in _PYTEST_CONFIG_NAMES
                    if info.st_size <= _SNAPSHOT_TEXT_LIMIT or trusted or any(
                        Path(rel).is_relative_to(path) for path in trusted_paths
                    ):
                        data = handle.read()
                        digest = hashlib.sha256(data).hexdigest()
                        text = data
                    else:
                        digest = hashlib.sha256(handle.read(1_000_000)).hexdigest()
            except OSError:
                continue
            snapshot[rel] = {"kind": "file", "size": int(info.st_size), "digest": digest, "text": text}
    return snapshot


def _count_line_changes(old_text: bytes | None, new_text: bytes | None) -> tuple[int, int] | None:
    """数一下增删行数；任一侧不是小文本就返回 None（只报「改动」）。"""
    if old_text is None or new_text is None:
        return None
    try:
        old_lines = old_text.decode("utf-8", "replace").splitlines()
        new_lines = new_text.decode("utf-8", "replace").splitlines()
    except Exception:  # noqa: BLE001 - 解不出来就只报「改动」
        return None
    added = removed = 0
    for line in difflib.unified_diff(old_lines, new_lines, lineterm="", n=0):
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _diff_stat(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> str:
    """对着运行前快照算改动量，输出形如 git diff --stat 的摘要（不执行任何模型代码）。"""
    rows: list[str] = []
    total_added = total_removed = 0
    changed = 0
    for rel in sorted(set(before) | set(after)):
        old = before.get(rel)
        new = after.get(rel)
        if old is not None and new is not None and old["kind"] == new["kind"] and old["digest"] == new["digest"]:
            continue
        changed += 1
        if new is None:
            rows.append(f"{rel} | 删除")
            continue
        if old is None:
            counts = _count_line_changes(b"", new.get("text"))
            label = "新增" if counts is None else f"新增 +{counts[0]}"
        else:
            counts = _count_line_changes(old.get("text"), new.get("text"))
            label = "修改" if counts is None else f"+{counts[0]} -{counts[1]}"
        if counts is not None:
            total_added += counts[0]
            total_removed += counts[1]
        rows.append(f"{rel} | {label}")
    if not rows:
        return "无改动"
    summary = f"{changed} 个文件改动，+{total_added} -{total_removed}"
    return "；".join([*rows, summary])


def _clear_inside(root: Path, rel: Path) -> Path:
    """腾空 root 下的 rel 位置，**绝不跟随软链接**，返回可以放心写入的路径。

    模型可以把任何一级换成指向个人文件的软链接。这里逐级检查：哪一级是软链接或不是目录，
    就删掉重建成真目录；最后把目标本身删掉（软链接只删链接，不碰它指向的东西）。
    """
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:  # 任务配置写错时直接报错
        raise ValueError(f"注入路径越界: {rel}")

    current = Path(root)
    for part in rel.parts[:-1]:
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            current.mkdir()
            continue
        if not stat.S_ISDIR(info.st_mode):  # lstat 下软链接不算目录
            os.unlink(current)
            current.mkdir()

    target = current / rel.parts[-1]
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return target
    if stat.S_ISDIR(info.st_mode):
        shutil.rmtree(target)
    else:
        os.unlink(target)
    return target


def _safe_write_into(root: Path, rel: Path, data: bytes) -> Path:
    """把内容写进 root 下的 rel 位置（用 O_NOFOLLOW 打开，确保写的是 root 里的新文件）。"""
    target = _clear_inside(root, rel)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target, flags, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return target


def _local_relative(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise TaskConfigError(f"题目配置的路径必须在仓库内: {raw!r}")
    return path


def _test_paths(task: dict[str, Any]) -> tuple[Path, ...]:
    paths: list[Path] = []
    for mapping in task.get("test_files") or []:
        if not isinstance(mapping, dict) or any(not isinstance(mapping.get(key), str) for key in ("src", "dst")):
            raise TaskConfigError("test_files 每项须提供 src 和 dst 相对路径")
        _local_relative(mapping["src"])
        dst = _local_relative(mapping["dst"])
        if dst == Path("."):
            raise TaskConfigError("test_files 的 dst 须指向文件")
        paths.append(dst)
    return tuple(paths)


def _runtime_paths(task: dict[str, Any]) -> tuple[Path, ...]:
    paths = tuple(map(_local_relative, task.get("runtime_clones") or []))
    if Path(".") in paths:
        raise TaskConfigError("runtime_clones 必须使用仓库内的依赖子路径")
    return paths


def _declared_symbols(task: dict[str, Any]) -> set[tuple[str, str, str]]:
    declarations = task.get("expected_new_symbols", [])
    if not isinstance(declarations, list):
        raise TaskConfigError("expected_new_symbols 必须是表数组")
    allowed = set()
    for record in declarations:
        if not isinstance(record, dict) or set(record) != {"module", "symbol", "path"}:
            raise TaskConfigError("expected_new_symbols 每项须声明 module、symbol 和 path")
        module, symbol, path = (record[key] for key in ("module", "symbol", "path"))
        if (not all(isinstance(value, str) for value in (module, symbol, path))
                or not all(part.isidentifier() for part in module.split(".")) or not symbol.isidentifier()):
            raise TaskConfigError("expected_new_symbols 的模块名、符号或路径无效")
        source = _local_relative(path)
        parts = Path(*module.split("."))
        if not (source.match(str(parts.with_suffix(".py"))) or source.match(str(parts / "__init__.py"))):
            raise TaskConfigError("expected_new_symbols 的 path 必须与项目模块名对应")
        allowed.add((module, symbol, str(source)))
    if allowed and not task.get("expected_test_count"):
        raise TaskConfigError("expected_new_symbols 需要明确的 expected_test_count")
    return allowed


def _pytest_options(args: list[str]) -> tuple[list[str], Path | None]:
    options: list[str] = []
    config = None
    tokens = iter(args)
    for arg in tokens:
        if arg == "--":
            options.extend([arg, *tokens])
            break
        if arg in {"-c", "--config-file"}:
            name = next(tokens, "")
            if not name:
                raise TaskConfigError("pytest -c 缺少配置文件")
        elif arg.startswith("--config-file="):
            name = arg.partition("=")[2]
        elif arg.startswith("-c"):
            name = arg[2:]
        else:
            options.append(arg)
            continue
        config = _local_relative(name)
        if config == Path("."):
            raise TaskConfigError("pytest -c 必须指向可信的配置文件")
    return options, config


def _explicit_pytest_config(task: dict[str, Any]) -> Path | None:
    argv, _ = _pytest_argv(task["test_cmd"], Path("driver"))
    return _pytest_options(argv[6:])[1]


def _uses_bundled_pytest(task: dict[str, Any]) -> bool:
    if not task.get("test_cmd") or not _is_pytest_command(task["test_cmd"]):
        return False
    tokens, _ = _parse_test_cmd(task["test_cmd"])
    return tokens[0] == "pytest" and not _runtime_paths(task)


def _bundle_pytest(destination: Path) -> None:
    """Copy pytest and its required dependencies from the evaluator's installation."""
    from packaging.requirements import Requirement

    pending = ["pytest"]
    copied: set[str] = set()
    try:
        while pending:
            name = pending.pop()
            if name in copied:
                continue
            dist = importlib.metadata.distribution(name)
            if not dist.files:
                raise TaskConfigError(f"题目配置无法复制 pytest 依赖: {name}")
            for entry in dist.files:
                rel = Path(entry)
                if rel.is_absolute() or ".." in rel.parts or "__pycache__" in rel.parts:
                    continue
                src = Path(dist.locate_file(entry))
                if src.is_file():
                    target = destination / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, target)
            copied.add(name)
            for raw in dist.requires or ():
                requirement = Requirement(raw)
                if requirement.marker is None or requirement.marker.evaluate():
                    pending.append(requirement.name)
    except (importlib.metadata.PackageNotFoundError, OSError) as exc:
        raise TaskConfigError("题目配置缺少可用的 pytest，安装开发依赖或声明包含 pytest 的 runtime_clones") from exc


def _import_paths(
    task: dict[str, Any], paths: list[str], config: Path | None
) -> tuple[list[Path], list[Path]]:
    base = config.parent if config else Path(".")
    config_roots = [Path("."), *(_config_import_root(base, item) for item in paths)]
    _, env = _parse_test_cmd(task["test_cmd"])
    env_roots = [_local_relative(item) for item in env["PYTHONPATH"].split(os.pathsep)] if env.get("PYTHONPATH") else []
    return config_roots, env_roots


def _config_import_root(base: Path, item: str) -> Path:
    path = Path(item)
    if path.is_absolute():
        raise TaskConfigError("题目 pytest 配置的 pythonpath 必须指向仓库内")
    return _local_relative(os.path.normpath(base / path))


def _is_untrusted_rel(rel: Path, roots: list[Path]) -> bool:
    """干净目录里要不要丢掉这个文件/目录（大小写不敏感）。

    只在**导入根**（仓库根、题目原配置里的 pythonpath 根）这一层过滤同名模块：
    `app/packaging.py` 是题目自己的业务文件，不是顶层 `packaging` 的冒牌货，必须保留。
    conftest / pytest 配置名这类无论在哪一级都要清（pytest 会沿途加载 conftest）。
    """
    name = rel.name.casefold()
    if name in _PYTEST_CONFIG_NAMES:
        return True
    parent = rel.parent
    at_import_root = any(str(parent).casefold() == str(root).casefold() for root in roots)
    if at_import_root:
        if name in _SHADOW_NAMES:
            return True
        if name.endswith(".py") and name[:-3] in _SHADOW_NAMES:
            return True
        if name.endswith(_UNTRUSTED_DIR_SUFFIXES):
            return True
        if parent == Path(".") and name == "__init__.py":
            return True
    return False


def _unchanged_original(rel: Path, src: Path, before: dict[str, dict[str, Any]]) -> bool:
    """快照里就是这个文件内容/类型（模型没碰过）？原文件一律保留。"""
    original = before.get(str(rel))
    if original is None:
        return False
    try:
        info = os.lstat(src)
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        try:
            return original.get("kind") == "link" and original.get("digest") == os.readlink(src)
        except OSError:
            return False
    if not stat.S_ISREG(info.st_mode):
        return False
    try:
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
    except OSError:
        return False
    return original.get("kind") == "file" and original.get("digest") == digest


def _build_acceptance_tree(
    task: dict[str, Any], model_workdir: Path, before: dict[str, dict[str, Any]], test_root: Path,
    *, pytest_config: PytestConfig | None = None, discovery_only: bool = False,
) -> AcceptanceInputs:
    """复制候选源码，从原题恢复验收配置、测试目录与运行时依赖。"""
    # tempfile 给的是 /var/folders/...（macOS 上是指向 /private/var 的软链）。pytest 自己会
    # realpath，路径写法不一致时它会往上找共同祖先、误把 /private 当成收集目录。统一用真路径。
    test_root = Path(os.path.realpath(test_root))
    test_workdir = test_root / "repo"
    test_workdir.mkdir(parents=True, exist_ok=True)
    structured = _is_pytest_command(task["test_cmd"])
    explicit = _explicit_pytest_config(task) if structured else None
    selected = pytest_config.path if pytest_config is not None else explicit
    paths = pytest_config.pythonpath if pytest_config is not None else []
    config_roots, env_roots = _import_paths(task, paths, selected) if structured else ([Path(".")], [])
    clones = _runtime_paths(task)
    executable = _pytest_argv(task["test_cmd"], Path("driver"))[0][0] if structured else ""
    if "/" in executable and not Path(executable).is_absolute():
        if not any(_local_relative(executable).is_relative_to(path) for path in clones):
            raise TaskConfigError("题目配置的仓库内 Python 必须来自 runtime_clones")
    roots = [*config_roots, *env_roots]
    clone_names = {str(path).casefold() for path in clones}
    protected = {Path("tests_hidden"), *clones, *_test_paths(task)}
    if selected is not None:
        if selected.suffix not in {".ini", ".cfg", ".toml"}:
            raise TaskConfigError("pytest -c 配置需要使用 ini、cfg 或 toml")
        if not isinstance(before.get(str(selected), {}).get("text"), bytes):
            raise TaskConfigError("pytest -c 配置不存在于可信起始提交")
        if str(selected).casefold() in {str(path).casefold() for path in protected} or clone_names.intersection(
            str(path).casefold() for path in selected.parents
        ):
            raise TaskConfigError("pytest -c 配置与验收文件或依赖路径重叠")
    for mapping in task.get("test_files") or []:
        dst = _local_relative(mapping["dst"])
        if clone_names.intersection(str(p).casefold() for p in (dst, *dst.parents)):
            raise TaskConfigError("隐藏测试与 runtime_clones 的目标重叠")
    protected = {str(path).casefold() for path in protected}
    dropped: list[str] = []
    candidate_tree = () if discovery_only else os.walk(model_workdir, followlinks=False)
    for dirpath, dirnames, filenames in candidate_tree:
        rel_dir = Path(dirpath).relative_to(model_workdir)
        kept_dirs = []
        for d in dirnames:
            if d in _SNAPSHOT_SKIP_DIRS:
                continue
            child = rel_dir / d
            if str(child).casefold() in protected or _is_untrusted_rel(child, roots):
                dropped.append(str(child))
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for name in filenames:
            rel = rel_dir / name
            src = Path(dirpath) / name
            try:
                info = os.lstat(src)
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode) or (
                (str(rel).casefold() in protected or _is_untrusted_rel(rel, roots))
                and not _unchanged_original(rel, src, before)
            ):
                dropped.append(str(rel))
                continue
            dst = test_workdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 题目原本自带的配置/模块照原样放回去（模型改过的不要），题目原有的 conftest fixture 也保住。
    _clear_inside(test_workdir, Path("tests_hidden"))
    for rel, info in before.items():
        name = Path(rel).name.casefold()
        if discovery_only:
            if info.get("kind") == "file":
                contents = info["text"] if name in _PYTEST_DISCOVERY_NAMES else b""
                if contents is not None:
                    _safe_write_into(test_workdir, Path(rel), contents)
            continue
        if (
            (name in _PYTEST_CONFIG_NAMES
             or any(str(path).casefold() in protected for path in (Path(rel), *Path(rel).parents)))
            and info.get("kind") == "file"
            and info.get("text") is not None
        ):
            _safe_write_into(test_workdir, Path(rel), info["text"])

    _restore_runtime_clones(task, test_workdir, required=True)
    if _uses_bundled_pytest(task):
        _bundle_pytest(test_root / "pytest-runtime")
    if executable and "/" in executable and _parse_test_cmd(task["test_cmd"])[0][0] != "pytest":
        interpreter = Path(executable)
        if not interpreter.is_absolute():
            interpreter = test_workdir / interpreter
        if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
            raise TaskConfigError("题目配置的 pytest 解释器不存在或不可执行")
    _inject_ground_truth_tests(task, test_workdir)

    config = test_workdir / selected if selected else test_root / "benchmine-pytest.ini"
    if selected is not None:
        _safe_write_into(test_workdir, selected, before[str(selected)]["text"])
    else:
        config.write_text("[pytest]\n", encoding="utf-8")
    driver = test_root / "benchmine_runner.py"
    driver.write_text(_ACCEPTANCE_DRIVER, encoding="utf-8")
    relative_root = pytest_config.root if pytest_config else (selected.parent if selected else Path("."))
    return AcceptanceInputs(test_workdir, config, driver, dropped, test_workdir / relative_root)


def _inject_ground_truth_tests(task: dict[str, Any], workdir: Path) -> None:
    """在模型动手完成后，把 PR 的真实测试文件覆盖写回隔离副本。

    功能目的：对标 Harbor 的「评测与执行分离」设计，防止模型提前偷看或篡改验收测试。
    写入走 `_safe_write_into`：模型把目标位置换成软链接也写不到笼子外去。
    """
    if not task.get("test_files"):
        return
    task_dir = Path(task["dir"])
    seen: set[str] = set()
    for mapping in task.get("test_files") or []:
        src = task_dir / _local_relative(mapping["src"])
        dst = _local_relative(mapping["dst"])
        try:
            key = str(dst).casefold()
            if key in seen or not src.is_file() or not src.resolve().is_relative_to(task_dir.resolve()):
                raise TaskConfigError("隐藏测试映射须使用题目目录内的常规文件和唯一的目标路径")
            seen.add(key)
            _safe_write_into(workdir, dst, src.read_bytes())
        except (OSError, ValueError) as exc:
            raise TaskConfigError(f"题目配置无法注入隐藏测试: {exc}") from exc


def _is_real_dir(path: Path) -> bool:
    """这个路径是不是一个真的目录（不是软链接，也不悬空）。"""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode)


def _restore_runtime_clones(task: dict[str, Any], workdir: Path, *, required: bool = False) -> None:
    """把依赖目录（.venv / node_modules）从**原仓库**拷进来，已有的先删掉。

    准备题目时用一次；验收前再用一次，盖掉模型改过的版本：题目用 `.venv/bin/python -m pytest`
    验收，模型把解释器换成「永远成功」的脚本就能满分。
    """
    repo_path = _source_repo(task)
    for path in _runtime_paths(task):
        src = repo_path / path
        if not src.exists():
            if required:
                raise TaskConfigError(f"runtime_clones 中的依赖不存在: {path}")
            continue
        dst = _clear_inside(workdir, path)
        # 优先用 macOS APFS 写时克隆 (-Rc)，跨文件系统或不支持时回退普通拷贝
        res = subprocess.run(["cp", "-Rc", str(src), str(dst)], capture_output=True, text=True)
        if res.returncode == 0:
            continue
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)


# ==============================================================================
# 笼子里执行：pi 改代码、验收测试判分
# ==============================================================================


def _run_pi_agent(
    model_cfg: ModelConfig,
    workdir: Path,
    agent_dir: Path,
    prompt: str,
    timeout_sec: int,
    max_tokens: int | None = None,
    *,
    sandbox: TaskSandbox | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[int, str, str]:
    """以非交互、无历史会话模式运行 pi 修改隔离工作区里的代码（必须在沙盒里跑）。

    base_url / api_key 用来把 pi 指向本地模型代理：写进 models.json 的是代理地址和占位密钥，
    真网关地址与真密钥不进沙盒。
    """
    if sandbox is None:
        raise ValueError("_run_pi_agent 必须在沙盒里跑：请传入 sandbox（不允许在笼子外执行）")
    provider_name, model_id = write_isolated_pi_agent_dir(
        model_cfg,
        agent_dir,
        max_tokens=max_tokens,
        base_url=base_url,
        api_key=api_key,
    )
    cmd = [
        "pi",
        "-p",
        "--no-session",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--agent-dir",
        str(agent_dir),
        "--provider",
        provider_name,
        "--model",
        model_id,
    ]
    if model_cfg.pi_thinking:
        cmd.extend(["--thinking", model_cfg.pi_thinking])
    cmd.append(prompt)

    # 注入 PYTHONPATH=workdir，确保 python/.venv 优先导入当前副本代码而非原仓库可编辑包
    result = run_in_box(
        sandbox,
        cmd,
        cwd=workdir,
        timeout=timeout_sec,
        extra_env={"PYTHONPATH": str(workdir)},
    )
    return result.returncode, result.stdout, result.stderr


def _is_pytest_command(test_cmd: Any) -> bool:
    """验收命令是不是 pytest（只有 pytest 才产出 junit 报告）。

    私人题的 test_cmd 都是 `.venv/bin/python -m pytest ...`；少数单测用假命令（比如
    `sh tests/hidden.sh`）验证沙盒本身，那些没有 junit 可查，就保持老的「只看退出码」。
    test_cmd 来自任务配置（在模型碰不到的地方），模型改不动这个开关。
    """
    text = test_cmd if isinstance(test_cmd, str) else " ".join(str(part) for part in test_cmd)
    return bool(re.search(r"\bpytest\b", text))


def _parse_test_cmd(test_cmd: Any) -> tuple[list[str], dict[str, str]]:
    """拆开 `PYTHONPATH=. .venv/bin/python -m pytest ...` 这类命令。

    前面的 `VAR=value` 是环境变量赋值，不是程序名；拆出来交给沙盒环境。
    """
    tokens = shlex.split(test_cmd) if isinstance(test_cmd, str) else [str(part) for part in test_cmd]
    env: dict[str, str] = {}
    while tokens and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0]):
        key, value = tokens.pop(0).split("=", 1)
        env[key] = value
    if not tokens:
        raise ValueError("空的验收命令")
    return tokens, env


def _bare_pytest_python(task: dict[str, Any], workdir: Path) -> str:
    clones = _runtime_paths(task)
    if not clones:
        return sys._base_executable
    for clone in clones:
        python = workdir / clone / "bin" / "python"
        if python.is_file() and os.access(python, os.X_OK):
            return str(python)
    raise TaskConfigError("题目配置的 runtime_clones 中没有可用的 Python 解释器")


def _pytest_argv(test_cmd: Any, driver: Path, workdir: Path | None = None) -> tuple[list[str], dict[str, str]]:
    """把题里的 pytest 命令改成 `python -I -P -S -B <可信启动器> ...`。

    支持三种老写法：
      - `.venv/bin/python -m pytest ...`
      - `.venv/bin/python pytest ...`
      - `.venv/bin/pytest ...`（同目录下的 `python` 当解释器）
    不支持的写法在加载题目时就报错，不会到验收时才悄悄记 0 分。
    """
    tokens, env = _parse_test_cmd(test_cmd)
    first = tokens[0]
    name = Path(first).name
    if name == "pytest":
        python = str(Path(first).with_name("python")) if "/" in first else sys.executable
        args = tokens[1:]
    elif len(tokens) >= 3 and tokens[1:3] == ["-m", "pytest"] and name.startswith("python"):
        python, args = first, tokens[3:]
    elif len(tokens) >= 2 and Path(tokens[1]).name == "pytest" and Path(tokens[0]).name.startswith("python"):
        python, args = first, tokens[2:]
    else:
        raise ValueError(f"不支持的验收命令，无法转成可信 pytest 启动器: {test_cmd!r}")
    if workdir is not None and "/" in python and not Path(python).is_absolute():
        python = str(workdir / _local_relative(python))
    return [python, "-I", "-P", "-S", "-B", str(driver), *args], env


def _run_driver(
    box: TaskSandbox,
    driver: Path,
    task: dict[str, Any],
    workdir: Path,
    timeout: int,
    env_extra: dict[str, str],
) -> BoxResult:
    """在笼子里跑可信启动器；所有参数用 argv 列表传，不经 shell。"""
    test_cmd = task["test_cmd"]
    argv, cmd_env = _pytest_argv(test_cmd, driver, workdir)
    if _parse_test_cmd(test_cmd)[0][0] == "pytest":
        argv[0] = _bare_pytest_python(task, workdir)
    argv[6:], _ = _pytest_options(argv[6:])
    # Resolve bare interpreters using the evaluator's PATH, before running model code.
    if not Path(argv[0]).is_absolute():
        search = os.pathsep.join(p for p in os.get_exec_path() if Path(p).is_absolute())
        interpreter = shutil.which(argv[0], path=search)
        if interpreter is None:
            raise TaskConfigError("题目配置找不到 pytest 所需的 Python 解释器")
        argv[0] = interpreter
    if cmd_env.get("PYTHONPATH"):
        cmd_env["PYTHONPATH"] = os.pathsep.join(
            str(workdir / _local_relative(path)) for path in cmd_env["PYTHONPATH"].split(os.pathsep)
        )
    cmd_env.pop("PATH", None)
    try:
        return run_in_box(
            box, argv, cwd=workdir, timeout=timeout, shell=False, extra_env={**cmd_env, **env_extra},
        )
    except FileNotFoundError as exc:
        if isinstance(box, TaskSandbox) and not Path(box.exec_path).is_file():
            raise SandboxUnavailable("验收沙盒执行器不可用") from exc
        raise TaskConfigError("题目配置的 pytest 解释器不存在") from exc
    except OSError as exc:
        raise TaskConfigError("题目配置的 pytest 解释器无法启动") from exc


def _junit_counts(junit_path: Path, *, include_errors: bool = False) -> dict[str, int] | None:
    """从 junit xml 数通过/跳过/失败项。

    数的是 `<testcase>` 元素本身，不是 `<testsuite tests=...>` 属性：pytest 的 subtests
    会把属性撑大（「3 个测试、6 个 subtest」写成 tests=9），但 testcase 元素仍是 3 个。
    skip / skipif / xfail 在 junit 里是带 `<skipped>` 子元素的 testcase，不算通过也不算失败。
    """
    try:
        fd = os.open(junit_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as report:
            if not stat.S_ISREG(os.fstat(report.fileno()).st_mode):
                return None
            limit = 8 * 1024 * 1024
            contents = report.read(limit + 1)
            if len(contents) > limit or b"<!DOCTYPE" in contents or b"\0" in contents:
                return None
            root = ET.fromstring(contents)
    except (OSError, ET.ParseError, ValueError):
        return None
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite") if root.tag == "testsuites" else []
    if not suites:
        return None
    passed = skipped = failed = errors = 0
    for case in (case for suite in suites for case in suite.findall("testcase")):
        if case.find("error") is not None:
            failed += 1
            errors += 1
        elif case.find("failure") is not None:
            failed += 1
        elif case.find("skipped") is not None:
            skipped += 1
        else:
            passed += 1
    if passed + skipped + failed == 0:
        return None
    return {
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "total": passed + skipped + failed,
        **({"errors": errors} if include_errors else {}),
    }


def _junit_passed_count(junit_path: Path) -> int | None:
    """通过数；报告不存在、坏掉或有失败项都返回 None（给单测/旧调用方用的简版）。"""
    counts = _junit_counts(junit_path)
    if counts is None or counts["failed"] or counts["passed"] == 0:
        return None
    return counts["passed"]


def _execute_pytest(
    task: dict[str, Any], workdir: Path, box: TaskSandbox, driver: Path, config: Path,
    *, baseline_result: Path | None = None, mode: str = "", pytest_root: Path | None = None,
) -> tuple[BoxResult, dict[str, int] | None]:
    output_dir = Path(box.root) if isinstance(box, TaskSandbox) else workdir.parent
    junit_path = output_dir / f".benchmine-accept-{secrets.token_hex(12)}.xml"
    result = _run_driver(
        box, driver, task, workdir, int(task.get("test_timeout_sec", 90)),
        {
            "BENCHMINE_ACCEPT_JUNIT": str(junit_path),
            "BENCHMINE_ACCEPT_CONFIG": str(config),
            "BENCHMINE_ACCEPT_ROOT": str(workdir),
            "BENCHMINE_ACCEPT_FILES": json.dumps(
                [str(_local_relative(mapping["dst"])) for mapping in task.get("test_files") or []]
            ),
            "BENCHMINE_BASELINE_RESULT": str(baseline_result) if baseline_result is not None else "",
            "BENCHMINE_ACCEPT_MODE": mode,
            "BENCHMINE_ACCEPT_PYTEST_ROOT": str(pytest_root or workdir),
        },
    )
    return result, _junit_counts(junit_path, include_errors=True)


def _run_acceptance_tests(
    task: dict[str, Any],
    workdir: Path,
    sandbox: TaskSandbox | None = None,
    *,
    require_structured_result: bool = False,
    driver: Path | None = None,
    config: Path | None = None,
    pytest_root: Path | None = None,
) -> tuple[bool, str]:
    """Score against an expectation derived exclusively from trusted task inputs."""
    box = sandbox
    if box is None:
        box = TaskSandbox.for_workdir(workdir, run_token=new_run_token(), tool_roots=_task_tool_roots(task))
    test_cmd = task["test_cmd"]
    if not require_structured_result:
        result = run_in_box(
            box, test_cmd, cwd=workdir, timeout=int(task.get("test_timeout_sec", 90)),
            shell=isinstance(test_cmd, str), extra_env={"PYTHONPATH": str(workdir)},
        )
        return result.returncode == 0, (result.stdout + "\n" + result.stderr).strip()[-1000:]

    expected = task.get("expected_test_count")
    if expected is None or driver is None or config is None:
        raise TaskConfigError("题目配置缺少可信验收输入或 expected_test_count")
    result, counts = _execute_pytest(task, workdir, box, driver, config, pytest_root=pytest_root)
    cap = task.get("max_skipped", max(1, expected // 2))
    passed = bool(
        result.returncode == 0 and counts and counts["failed"] == 0
        and counts["passed"] == expected and counts["skipped"] <= cap
    )
    output = (result.stdout + "\n" + result.stderr).strip()
    got = counts["passed"] if counts else None
    note = (
        f"\n[结构化验收] 预期通过 {expected} 项，junit 通过 {got} 项"
        f"（跳过 {counts['skipped'] if counts else '?'}，失败 {counts['failed'] if counts else '?'}）"
    )
    return passed, (output + note)[-1000:]


def _acceptance_box(root: Path, workdir: Path, tool_roots: list[Path]) -> TaskSandbox:
    scratch = root / "scratch"
    scratch.mkdir()
    box = TaskSandbox.for_workdir(
        workdir, tmp_root=scratch, read_only_roots=(root / "inputs",),
        denied_read_roots=tuple(
            Path(path) for path in site.getsitepackages([sys.base_prefix, sys.prefix])
        ) if (root / "inputs" / "pytest-runtime").is_dir() else (),
        tool_roots=tool_roots, run_token=new_run_token(),
    )
    box.validate()
    return box


def _discover_pytest_config(
    task: dict[str, Any], workdir: Path, before: dict[str, dict[str, Any]], tool_roots: list[Path],
) -> PytestConfig:
    """Use the test interpreter's pytest to discover configuration without loading project code."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        inputs = _build_acceptance_tree(task, workdir, before, root / "inputs", discovery_only=True)
        box = _acceptance_box(root, inputs.repo, tool_roots)
        result_path = root / "scratch" / "pytest-config.json"
        try:
            result = _run_driver(
                box, inputs.driver, task, inputs.repo, int(task.get("test_timeout_sec", 90)),
                {
                    "BENCHMINE_ACCEPT_ROOT": str(inputs.repo),
                    "BENCHMINE_ACCEPT_MODE": "discover",
                    "BENCHMINE_ACCEPT_DISCOVERY": str(result_path),
                    "BENCHMINE_ACCEPT_CONFIG": str(inputs.config) if _explicit_pytest_config(task) else "",
                },
            )
        except subprocess.TimeoutExpired as exc:
            raise TaskConfigError("可信 pytest 配置发现超时") from exc
        if result.returncode != 0 or not result_path.is_file():
            detail = (result.stderr or result.stdout).strip()[-400:]
            raise TaskConfigError(f"可信 pytest 解释器或配置无法启动: {detail}")
        try:
            pytest_root, config, paths = json.loads(result_path.read_text(encoding="utf-8"))
            relative_config = Path(config).relative_to(inputs.repo) if config else None
            relative_root = Path(pytest_root).relative_to(inputs.repo)
            roots = shlex.split(paths) if isinstance(paths, str) else paths
            if not isinstance(roots, list) or not all(isinstance(path, str) for path in roots):
                raise ValueError("pythonpath 必须是路径列表")
            return PytestConfig(relative_config, relative_root, roots)
        except (TypeError, ValueError) as exc:
            raise TaskConfigError("可信 pytest 配置和根目录必须在题目仓库内") from exc


def _trusted_expectation(
    task: dict[str, Any], workdir: Path, before: dict[str, dict[str, Any]], tool_roots: list[Path],
    pytest_config: PytestConfig,
) -> int:
    """从原始题目完整且明确的一次运行得到预期通过数。"""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        inputs = _build_acceptance_tree(task, workdir, before, root / "inputs", pytest_config=pytest_config)
        box = _acceptance_box(root, inputs.repo, tool_roots)
        summary = root / "scratch" / "selected-tests"
        configured = task.get("expected_test_count")
        declared = _declared_symbols(task)
        try:
            mode = "collect" if configured is not None else ""
            result, counts = _execute_pytest(
                task, inputs.repo, box, inputs.driver, inputs.config,
                baseline_result=summary, mode=mode, pytest_root=inputs.pytest_root,
            )
        except subprocess.TimeoutExpired as exc:
            raise TaskConfigError("可信基线验收超时，请检查题目配置") from exc
        detail = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else (0, [], [])
        selected, collection_errors, missing = detail
        if configured is not None:
            if result.returncode == 0 and selected >= configured:
                return configured
            approved: set[str] = set()
            clones = _runtime_paths(task)
            test_paths = _test_paths(task)
            for nodeid, module, symbol, raw in missing:
                path = Path(raw)
                if not path.is_relative_to(inputs.repo):
                    continue
                rel = path.relative_to(inputs.repo)
                if ((module, symbol, str(rel)) in declared and rel.suffix == ".py"
                        and before.get(str(rel), {}).get("kind") == "file"
                        and not any(rel.is_relative_to(clone) for clone in clones)
                        and rel not in test_paths):
                    approved.add(nodeid)
            if result.returncode == 2 and collection_errors and set(collection_errors) <= approved:
                return configured
            if collection_errors:
                raise TaskConfigError("可信测试收集失败，请检查测试依赖或题目声明的 expected_new_symbols")
            raise TaskConfigError("可信预检未选中足够的测试，或 pytest 解释器或配置无法启动")
    # A buggy base typically fails assertions. Collection/setup errors and dynamic skips cannot
    # establish the expected success count. For ongoing skips the task owner supplies the count.
    if (result.returncode not in {0, 1} or not counts or counts["total"] != selected
            or counts["skipped"] or counts["errors"]):
        raise TaskConfigError("题目配置无法从可信起始提交确认预期通过数，请填写 expected_test_count")
    return counts["total"]


# ==============================================================================
# 套件执行入口：逐题、逐次在临时副本运行 pi 与验收测试，统计通过率与平均耗时
# ==============================================================================


def run_coding_eval(
    model_cfg: ModelConfig,
    coding_dir: Path,
    *,
    repeats: int = 2,
    limit: int | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """运行个人层「改代码」Harbor 任务，每题默认跑 2 次并按测试通过率判分。

    limit 是这次要测几道题（由测评计划按档位和预算算出来），None 表示全测。
    """
    if not coding_dir.is_dir():
        raise FileNotFoundError(f"找不到改代码题库目录: {coding_dir}")

    tasks = _load_coding_tasks(coding_dir)
    if not tasks:
        raise ValueError(f"改代码目录里没有有效任务: {coding_dir}")

    # 笼子先探一次：起不来就把整类记成环境错误，绝不退回不隔离地跑
    sandbox_problem = ""
    try:
        probe_sandbox()
    except Exception as exc:  # noqa: BLE001 - SandboxUnavailable 及其它探测异常都算环境问题
        sandbox_problem = str(exc)
        logger.error("沙盒不可用，改代码题全部记环境错误（不会不隔离地跑）: %s", exc)

    # 模型接口走本地代理：沙盒只放通代理端口，真密钥与真网关地址都不进沙盒
    proxy: ModelProxy | None = None
    if not sandbox_problem:
        try:
            proxy = ModelProxy(
                upstream_base_url=model_cfg.base_url,
                api_key=model_cfg.resolve_api_key(),
                model=model_cfg.pi_model or model_cfg.model,
            ).start()
        except Exception as exc:  # noqa: BLE001 - 代理起不来同样算环境问题，不能裸跑
            sandbox_problem = f"本地模型代理起不来: {exc}"
            logger.error("模型代理不可用，改代码题全部记环境错误: %s", exc)

    if limit is not None:
        indices = select_task_indices(len(tasks), max(1, int(limit)))
        tasks = [tasks[i] for i in indices]

    items: list[dict[str, Any]] = []
    total_elapsed = 0.0
    total_calls = 0

    try:
        for task in tasks:
            tid = str(task["id"])
            title = str(task.get("title", tid))
            timeout_sec = int(task.get("timeout_sec", 240))
            prompt = (
                str(task["instruction"]).strip()
                + "\n\n要求：只在当前工作目录内查看和修改代码；"
                "完成后可自行运行相关测试验证，最后用简短一句话回复完成了哪些修改。"
            )

            attempts: list[dict[str, Any]] = []
            for rep in range(1, repeats + 1):
                t0 = time.perf_counter()
                if sandbox_problem or proxy is None:
                    # 笼子没起来：这一题直接作废（环境错误），不跑、更不裸跑
                    attempts.append(
                        {
                            "repeat": rep,
                            "passed": False,
                            "score": 0.0,
                            "elapsed_sec": 0.0,
                            "error": f"沙盒不可用，未执行: {sandbox_problem[:300]}",
                            "env_error": True,
                            "env_error_kind": "sandbox",
                        }
                    )
                    total_calls += 1
                    continue
                try:
                    attempt = _run_one_attempt(
                        model_cfg,
                        task,
                        proxy=proxy,
                        prompt=prompt,
                        timeout_sec=timeout_sec,
                        max_tokens=max_tokens,
                        repeat=rep,
                    )
                    attempts.append(attempt)
                    elapsed = float(attempt.get("elapsed_sec") or 0.0)
                except Exception as exc:  # noqa: BLE001 - 单题异常不能打断整套测评
                    elapsed = time.perf_counter() - t0
                    # 沙盒中途起不来（SandboxUnavailable）也是环境错误，按它自己的 kind 记
                    kind = getattr(exc, "env_error_kind", None) or classify_env_error(exc)
                    logger.error("改代码任务异常 task=%s rep=%s err=%s", tid, rep, exc, exc_info=True)
                    attempts.append(
                        {
                            "repeat": rep,
                            "passed": False,
                            "score": 0.0,
                            "elapsed_sec": round(elapsed, 3),
                            "error": str(exc),
                            # 限流 / 超时 / 连不上属于环境问题，这次作废不记分
                            "env_error": kind is not None,
                            "env_error_kind": kind or "",
                        }
                    )
                total_elapsed += elapsed
                total_calls += 1

            items.append({"id": tid, "title": title, "attempts": attempts})
    finally:
        if proxy is not None:
            proxy.stop()

    proxy_summary = proxy.summary() if proxy is not None else {}
    # 环境错误（429/超时/连不上/沙盒起不来）的尝试作废，只用有效尝试算分
    return build_category_result(
        category="coding",
        layer="personal",
        display_name="改代码（隔离副本 + 沙盒 + 本地代理 + PR测试）",
        items=items,
        repeats=repeats,
        total_elapsed=total_elapsed,
        total_calls=total_calls,
        extra={
            "sandbox": {
                "available": not sandbox_problem,
                "problem": sandbox_problem,
            },
            "model_proxy": proxy_summary,
        },
    )


def _run_one_attempt(
    model_cfg: ModelConfig,
    task: dict[str, Any],
    *,
    proxy: ModelProxy,
    prompt: str,
    timeout_sec: int,
    max_tokens: int | None,
    repeat: int,
) -> dict[str, Any]:
    """跑一次尝试：笼子里让 pi 改代码 -> 杀干净后台进程 -> 拷一份 -> 注入隐藏测试 -> 断网验收。"""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        workdir = tmp_path / "repo"
        agent_dir = tmp_path / "pi_agent"
        _prepare_isolated_repo(task, workdir)
        structured = _is_pytest_command(task["test_cmd"])
        explicit_config = _explicit_pytest_config(task) if structured else None
        paths = (*_test_paths(task), Path("tests_hidden"))
        if explicit_config is not None:
            paths += (explicit_config,)
        before = _snapshot_tree(workdir, capture_config=True, trusted_paths=paths)

        # 只读名单只根据原仓库推算，做题与验收两个笼子共用同一份
        tool_roots = _task_tool_roots(task)
        acceptance_roots = _task_tool_roots(task, acceptance=True)

        # 模型改代码：唯一可写区是本题临时目录，只放通本地模型代理那一个端口
        pi_box = TaskSandbox.for_workdir(
            workdir,
            tmp_root=tmp_path,
            endpoints=(proxy.endpoint(),),
            run_token=new_run_token(),
            tool_roots=tool_roots,
        )
        # 策略先自检一次：这台机器上跑不通就记环境错误，不把锅甩给模型
        pi_box.validate()
        if not _test_paths(task):
            raise TaskConfigError("题目配置缺少可信 test_files 映射")
        pytest_config = None
        if structured:
            pytest_config = _discover_pytest_config(task, workdir, before, acceptance_roots)
            expected = _trusted_expectation(task, workdir, before, acceptance_roots, pytest_config)
            task = {**task, "expected_test_count": expected}
        pi_rc, pi_out, pi_err = _run_pi_agent(
            model_cfg,
            workdir,
            agent_dir,
            prompt,
            timeout_sec,
            max_tokens,
            sandbox=pi_box,
            base_url=proxy.base_url,
            api_key=DUMMY_API_KEY,
        )

        # pi 没跑起来（非零退出）时这一题等于没做成：429 / 超时 / 连不上是环境问题，
        # 其他崩溃归为工具故障，两者都不能当成「模型答错」拉低分数
        if pi_rc != 0:
            env_kind = classify_env_error(f"{pi_err}\n{pi_out}") or TOOL_FAILURE
            return {
                "repeat": repeat,
                "passed": False,
                "score": 0.0,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "error": f"pi 退出码 {pi_rc}: {pi_err.strip()[:300] or pi_out.strip()[:300]}",
                "env_error": True,
                "env_error_kind": env_kind,
                "pi_returncode": pi_rc,
                "sandbox": pi_box.describe(),
            }

        # 工作目录必须还是真目录：模型可以把它整个换成指向原仓库的软链接（那边有标准答案），
        # 或者直接删掉。这种情况判「没做成」，不拷、不验收。
        if not _is_real_dir(workdir):
            return {
                "repeat": repeat,
                "passed": False,
                "score": 0.0,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "error": "模型把工作目录删掉或换成了软链接，本次尝试作废",
                "env_error": False,
                "env_error_kind": "",
                "pi_returncode": pi_rc,
                "sandbox": pi_box.describe(),
            }

        diff_stat = _diff_stat(before, _snapshot_tree(workdir))

        # 验收在**另一个**临时目录里做：模型留下的后台进程只被允许写它自己的那份副本，
        # 写不到被验收的这一份（进程没杀干净也改不了隐藏测试）。
        with tempfile.TemporaryDirectory() as test_tmpdir:
            test_root = Path(test_tmpdir).resolve()
            # 干净目录：只拷模型的普通源码；配置/遮蔽模块/dist-info/tests_hidden 全部重建。
            inputs = _build_acceptance_tree(task, workdir, before, test_root / "inputs", pytest_config=pytest_config)
            test_box = _acceptance_box(test_root, inputs.repo, acceptance_roots)
            passed, test_tail = _run_acceptance_tests(
                task,
                inputs.repo,
                sandbox=test_box,
                require_structured_result=structured,
                driver=inputs.driver,
                config=inputs.config,
                pytest_root=inputs.pytest_root,
            )
            cleaned = inputs.dropped

    return {
        "repeat": repeat,
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "pi_returncode": pi_rc,
        "diff_stat": diff_stat[:300],
        "pytest_files_cleaned": ",".join(cleaned)[:300],
        "test_output": test_tail,
        "pi_err": "",
        "sandbox": pi_box.describe(),
    }
