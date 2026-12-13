"""改代码测评模块：采用 Harbor 任务格式，在隔离临时副本中通过 pi 执行修改并用原 PR 测试判分。

隔离有两层，缺一不可：
  1. 文件层：每题一份临时 git 副本，模型改完立刻销毁（`_prepare_isolated_repo`）；
  2. 进程层：模型和验收测试都在 macOS 沙盒里跑（`benchmine.sandbox`），
     读不到主目录、参考答案、隐藏测试与钥匙串，只能连本地模型代理。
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
  - **验收不只看退出码**：还要有一份写到模型猜不到路径的 junit 报告，且通过数等于
    `--collect-only` 数出来的隐藏测试数。`os._exit(0)` 不产报告，一票否决。

  诚实说明：模型代码和隐藏测试在**同一个进程**里跑，运行时能 import pytest 并改它的内部状态；
  本报告只能提高作弊门槛，挡不住同进程里蓄意伪造 junit 内容的攻击。这点不夸大。
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from benchmine.client import write_isolated_pi_agent_dir
from benchmine.config import ModelConfig
from benchmine.model_proxy import DUMMY_API_KEY, ModelProxy
from benchmine.plan import select_task_indices
from benchmine.sandbox import (
    TaskSandbox,
    new_run_token,
    probe_sandbox,
    run_in_box,
    venv_read_roots,
)
from benchmine.scoring import TOOL_FAILURE, build_category_result, classify_env_error

logger = logging.getLogger(__name__)

# 验收规则名：进题库指纹。改验收口径（干净目录 / 结构化结果 / 预期数算法）就换名字。
ACCEPTANCE_RULE = "clean_room_v1"

# 改动量快照时跳过的目录：这些是依赖缓存，不是模型改的答案
_SNAPSHOT_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache"}
# 只给「小文本文件」留内容（算增删行数用），大文件只记指纹
_SNAPSHOT_TEXT_LIMIT = 200_000

# pytest / Python 启动时会主动读的配置名。比较一律 casefold：macOS 文件系统默认不分
# 大小写，模型写一个 `Pytest.ini` 在你这台机器上就是 `pytest.ini`。
_PYTEST_CONFIG_NAMES = frozenset(
    {
        "conftest.py",  # pytest_sessionfinish 改 exitstatus 就靠它
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "tox.ini",  # [pytest] 段
        "setup.cfg",  # [tool:pytest] 段
        "pyproject.toml",  # [tool.pytest.ini_options] 段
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

# 验收用的可信启动器：放在工作目录**外面**，pytest 参数与 junit 路径通过环境变量传入，
# 在被测代码 import 之前就 pop 掉，并从 sys.argv 里摘掉——模型读 argv 也找不到报告路径。
# Python 用 -I -P 启动，不从仓库根加载同名模块，也不看 PYTHONPATH。
_ACCEPTANCE_DRIVER = '''\
"""BenchMine 验收启动器（可信文件，不在模型能改的仓库里）。"""
import os
import sys

junit = os.environ.pop("BENCHMINE_ACCEPT_JUNIT", "")
config = os.environ.pop("BENCHMINE_ACCEPT_CONFIG", "")
root = os.environ.pop("BENCHMINE_ACCEPT_ROOT", "")
collect = os.environ.pop("BENCHMINE_ACCEPT_COLLECT", "") == "1"
os.environ.pop("PYTEST_ADDOPTS", None)
args = list(sys.argv[1:])
# 被测代码读 sys.argv 时只看到普通 pytest 参数，看不到 junit / 配置路径。
sys.argv = [sys.argv[0], *args]
import pytest

full = [*args, "-c", config, "--rootdir=" + root]
if collect:
    full.append("--collect-only")
elif junit:
    full.append("--junitxml=" + junit)
sys.exit(pytest.main(full))
'''


# ==============================================================================
# 任务加载与隔离环境准备：从 git 仓库检出改动前提交，并浅克隆依赖目录
# ==============================================================================


def _load_coding_tasks(coding_dir: Path) -> list[dict[str, Any]]:
    """扫描 private/coding 下每个 Harbor 风格任务目录的 task.toml 与 instruction.md。"""
    tasks: list[dict[str, Any]] = []
    for subdir in sorted(p for p in coding_dir.iterdir() if p.is_dir()):
        toml_path = subdir / "task.toml"
        instr_path = subdir / "instruction.md"
        if not toml_path.is_file() or not instr_path.is_file():
            continue
        meta = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        meta["dir"] = subdir
        meta["instruction"] = instr_path.read_text(encoding="utf-8")
        tasks.append(meta)
    return tasks


def _prepare_isolated_repo(task: dict[str, Any], workdir: Path) -> None:
    """在临时目录中检出 base_commit 并克隆依赖环境（不污染原仓库）。

    只拉 base_commit 这一个提交（--depth=1），不整库克隆：原仓库的后续提交里就是标准答案，
    整库克隆的话，模型一句 `git log --all` 就能抄到。
    """
    repo_path = _source_repo(task)
    if not repo_path.is_dir():
        raise FileNotFoundError(f"找不到源码仓库: {repo_path}")

    def git(cwd: Path, *args: str) -> str:
        done = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True, timeout=60)
        return done.stdout.strip()

    commit = git(repo_path, "rev-parse", "--verify", f"{task['base_commit']}^{{commit}}")
    workdir.mkdir(parents=True, exist_ok=True)
    git(workdir, "init", "--quiet")
    git(workdir, "remote", "add", "origin", str(repo_path))
    git(workdir, "fetch", "--quiet", "--depth=1", "--no-tags", "origin", commit)
    git(workdir, "checkout", "--quiet", "--detach", commit)
    _restore_runtime_clones(task, workdir)


def _source_repo(task: dict[str, Any]) -> Path:
    """题目的原仓库路径（模型碰不到，只读它是安全的）。"""
    return Path(str(task["repo_path"])).expanduser().resolve()


def _task_tool_roots(task: dict[str, Any]) -> list[Path]:
    """这道题的解释器需要放通哪些目录：只根据原仓库推算。"""
    if not task.get("repo_path"):
        return []
    return venv_read_roots(_source_repo(task), [str(rel) for rel in task.get("runtime_clones") or []])


# ==============================================================================
# 不执行模型代码的两件事：改动量统计、隐藏测试注入
# ==============================================================================


def _snapshot_tree(root: Path) -> dict[str, dict[str, Any]]:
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
                    if info.st_size <= _SNAPSHOT_TEXT_LIMIT:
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


def _sanitize_pytest_files(workdir: Path, before: dict[str, dict[str, Any]]) -> list[str]:
    """清掉模型新增或改动的 pytest 配置文件，题目自带的原样保留。

    为什么必须做（给不懂代码的人看）：pytest 启动时会加载 conftest.py、pytest.ini、
    pyproject.toml 里的 pytest 段、sitecustomize.py 等文件。模型只要在仓库根放一个
    conftest.py，在 pytest_sessionfinish 钩子里写 `session.exitstatus = 0`，测试全挂
    也能拿到退出码 0。所以验收前要按模型动手前的快照比一遍：
      - 文件是题目原本就有的、内容没变 -> 留着（正常题的 conftest 不能被误伤）；
      - 文件是模型新增的 -> 删掉；
      - 文件是题目原有但被模型改过的 -> 有原文就还原，没原文也删掉。

    删除/还原都走 `_clear_inside`，绝不跟随模型留下的软链接。
    返回被处理过的相对路径，方便在成绩单里留痕。
    """
    cleaned: list[str] = []
    for dirpath, dirnames, filenames in os.walk(workdir, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _SNAPSHOT_SKIP_DIRS]
        for name in filenames:
            # casefold：macOS 不分大小写，`Pytest.ini` 也得当配置文件清掉
            if name.casefold() not in _PYTEST_CONFIG_NAMES:
                continue
            full = Path(dirpath) / name
            rel = str(full.relative_to(workdir))
            original = before.get(rel)
            try:
                info = os.lstat(full)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                try:
                    kind, digest = "link", os.readlink(full)
                except OSError:
                    continue
            elif stat.S_ISREG(info.st_mode):
                kind = "file"
                try:
                    digest = hashlib.sha256(full.read_bytes()).hexdigest()
                except OSError:
                    continue
            else:
                kind, digest = "other", ""
            if original is not None and original.get("kind") == kind and original.get("digest") == digest:
                continue  # 题目自带的原文件，没被碰过
            _clear_inside(workdir, Path(rel))
            if original is not None and original.get("kind") == "file" and original.get("text") is not None:
                _safe_write_into(workdir, Path(rel), original["text"])
            cleaned.append(rel)
    return cleaned


def _is_untrusted_rel(rel: Path) -> bool:
    """干净目录里要不要丢掉这个文件/目录（大小写不敏感，按名字而不是逐个补黑名单）。"""
    for part in rel.parts[:-1]:
        folded = part.casefold()
        if folded in _SHADOW_NAMES or folded.endswith(_UNTRUSTED_DIR_SUFFIXES):
            return True
    name = rel.parts[-1].casefold()
    if name in _SHADOW_NAMES or name in _PYTEST_CONFIG_NAMES:
        return True
    # pytest.py、pluggy.py 这类同名模块也要丢（不管藏在哪一级目录）
    if name.endswith(".py") and name[:-3] in _SHADOW_NAMES:
        return True
    # 根目录的 __init__.py 会把整个仓库变成一个包，改变 pytest 的 import 模式；
    # 子目录里的 __init__.py 是正常源码（比如 lib/pkg/__init__.py），要保留。
    return len(rel.parts) == 1 and name == "__init__.py"


def _build_acceptance_tree(
    task: dict[str, Any], model_workdir: Path, before: dict[str, dict[str, Any]], test_root: Path
) -> tuple[Path, Path, Path, list[str]]:
    """造一份「干净验收目录」：只拷允许的模型源码，其余从可信来源重建。

    为什么要这样（给不懂代码的人看）：逐个补黑名单永远补不完——模型放个 `pytest.py`
    就能冒充 pytest，写个 `sitecustomize/__init__.py` 就能在 Python 启动时改行为。
    所以反过来做：从模型副本里**只拷普通源码文件**，配置文件、会遮蔽依赖的同名模块、
    `*.dist-info` 插件包、隐藏测试目录统统不要；这些位置改由可信内容填充：
      - 依赖 `.venv`：从题目原仓库重拷；
      - pytest 配置：用工作目录外的一份最小 `-c` 配置，禁止 autoload 插件；
      - 隐藏测试：先把 `tests_hidden` 整个删掉，再从题目目录注入。

    返回 (验收根目录, 可信配置, 可信启动器, 丢掉的文件列表)。
    """
    # tempfile 给的是 /var/folders/...（macOS 上是指向 /private/var 的软链）。pytest 自己会
    # realpath，路径写法不一致时它会往上找共同祖先、误把 /private 当成收集目录。统一用真路径。
    test_root = Path(os.path.realpath(test_root))
    test_workdir = test_root / "repo"
    test_workdir.mkdir(parents=True, exist_ok=True)
    dropped: list[str] = []
    for dirpath, dirnames, filenames in os.walk(model_workdir, followlinks=False):
        rel_dir = Path(dirpath).relative_to(model_workdir)
        kept_dirs = []
        for d in dirnames:
            if d in _SNAPSHOT_SKIP_DIRS:
                continue
            if _is_untrusted_rel(rel_dir / d):
                dropped.append(str(rel_dir / d))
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
            if not stat.S_ISREG(info.st_mode) or _is_untrusted_rel(rel):
                dropped.append(str(rel))
                continue
            dst = test_workdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 题目原本自带的配置文件照原样放回去（比如原题的 conftest fixture），模型改过的不要。
    for rel, info in before.items():
        if (
            Path(rel).name.casefold() in _PYTEST_CONFIG_NAMES
            and info.get("kind") == "file"
            and info.get("text") is not None
        ):
            _safe_write_into(test_workdir, Path(rel), info["text"])

    _restore_runtime_clones(task, test_workdir)
    # 模型新增的 tests_hidden/__init__.py 会给 solution 打补丁，整个目录先清空再注入。
    _clear_inside(test_workdir, Path("tests_hidden"))
    _inject_ground_truth_tests(task, test_workdir)

    config = test_root / "benchmine-pytest.ini"
    config.write_text(f"[pytest]\npythonpath = {test_workdir}\n", encoding="utf-8")
    driver = test_root / "benchmine_runner.py"
    driver.write_text(_ACCEPTANCE_DRIVER, encoding="utf-8")
    return test_workdir, config, driver, dropped


def _inject_ground_truth_tests(task: dict[str, Any], workdir: Path) -> None:
    """在模型动手完成后，把 PR 的真实测试文件覆盖写回隔离副本。

    功能目的：对标 Harbor 的「评测与执行分离」设计，防止模型提前偷看或篡改验收测试。
    写入走 `_safe_write_into`：模型把目标位置换成软链接也写不到笼子外去。
    """
    task_dir = Path(task["dir"])
    for mapping in task.get("test_files") or []:
        src = task_dir / str(mapping["src"])
        _safe_write_into(Path(workdir), Path(str(mapping["dst"])), src.read_bytes())


def _copy_tree(src: Path, dst: Path) -> None:
    """把工作目录拷一份（软链接原样复制，不跟随），优先用 APFS 零拷贝。

    调用前必须先用 `_is_real_dir` 确认 src 是真目录：模型可以把工作目录整个换成
    指向原仓库的软链接，`cp -R src/.` 会顺着它把带标准答案的原仓库拷进验收目录。
    """
    dst.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["cp", "-Rc", f"{src}/.", str(dst)], capture_output=True, text=True)
    if res.returncode != 0:
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)


def _is_real_dir(path: Path) -> bool:
    """这个路径是不是一个真的目录（不是软链接，也不悬空）。"""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode)


def _restore_runtime_clones(task: dict[str, Any], workdir: Path) -> None:
    """把依赖目录（.venv / node_modules）从**原仓库**拷进来，已有的先删掉。

    准备题目时用一次；验收前再用一次，盖掉模型改过的版本：题目用 `.venv/bin/python -m pytest`
    验收，模型把解释器换成「永远成功」的脚本就能满分。
    """
    repo_path = _source_repo(task)
    for rel in task.get("runtime_clones") or []:
        src = repo_path / str(rel)
        if not src.exists():
            continue
        dst = _clear_inside(workdir, Path(str(rel)))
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


def _pytest_argv(test_cmd: Any, driver: Path) -> list[str]:
    """把题里的 `python -m pytest ...` 改成 `python -I -P <可信启动器> ...`。

    -I 隔离模式：不看 PYTHONPATH，也不把仓库根加进 sys.path；-P 不自动加脚本目录。
    这样仓库里的 `pytest.py` / `pytest/__main__.py` 再也遮蔽不了真的 pytest。
    """
    tokens = shlex.split(test_cmd) if isinstance(test_cmd, str) else [str(part) for part in test_cmd]
    if not tokens:
        raise ValueError("空的验收命令")
    out = [tokens[0], "-I", "-P", str(driver)]
    index = 1
    if index < len(tokens) and tokens[index] == "-m":
        index += 2  # 丢掉 -m pytest，改由启动器调用 pytest.main
    elif index < len(tokens) and Path(tokens[index]).name == "pytest":
        index += 1
    out.extend(tokens[index:])
    return out


def _run_driver(
    box: TaskSandbox,
    driver: Path,
    test_cmd: Any,
    workdir: Path,
    timeout: int,
    env_extra: dict[str, str],
):
    """在笼子里跑可信启动器；所有参数用 argv 列表传，不经 shell。"""
    return run_in_box(
        box,
        _pytest_argv(test_cmd, driver),
        cwd=workdir,
        timeout=timeout,
        shell=False,
        extra_env=env_extra,
    )


def _collect_hidden_test_count(
    box: TaskSandbox, test_cmd: Any, workdir: Path, timeout: int, driver: Path, config: Path
) -> int | None:
    """用可信启动器 `--collect-only` 数一遍隐藏测试，得到「本该跑几项」。

    数不出来（模型代码让 pytest 提前退出、语法错、收集失败）就返回 None，按没过处理。
    """
    result = _run_driver(
        box, driver, test_cmd, workdir, timeout,
        {
            "BENCHMINE_ACCEPT_CONFIG": str(config),
            "BENCHMINE_ACCEPT_ROOT": str(workdir),
            "BENCHMINE_ACCEPT_COLLECT": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
    )
    text = result.stdout + "\n" + result.stderr
    # pytest 9：「17 tests collected in 0.01s」；带 -k/-m 时是「2/5 tests collected」，
    # 取斜杠前面的「选中了几项」，别把后面的总数当成预期。老版本是「collected 17 items」。
    match = re.search(r"(\d+)(?:/(\d+))?\s+tests?\s+collected", text)
    if not match:
        match = re.search(r"collected\s+(\d+)\s+items?", text)
    return int(match.group(1)) if match else None


def _junit_counts(junit_path: Path) -> dict[str, int] | None:
    """从 junit xml 数通过/跳过/失败项。

    数的是 `<testcase>` 元素本身，不是 `<testsuite tests=...>` 属性：pytest 的 subtests
    会把属性撑大（「3 个测试、6 个 subtest」写成 tests=9），但 testcase 元素仍是 3 个。
    skip / skipif / xfail 在 junit 里是带 `<skipped>` 子元素的 testcase，不算通过也不算失败。
    """
    try:
        root = ET.parse(junit_path).getroot()
    except (OSError, ET.ParseError, ValueError):
        return None
    if root.tag != "testsuite" and not list(root.iter("testsuite")):
        return None
    passed = skipped = failed = 0
    for case in root.iter("testcase"):
        if case.find("skipped") is not None:
            skipped += 1
        elif case.find("failure") is not None or case.find("error") is not None:
            failed += 1
        else:
            passed += 1
    if passed + skipped + failed == 0:
        return None
    return {
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "total": passed + skipped + failed,
    }


def _junit_passed_count(junit_path: Path) -> int | None:
    """通过数；报告不存在、坏掉或有失败项都返回 None（给单测/旧调用方用的简版）。"""
    counts = _junit_counts(junit_path)
    if counts is None or counts["failed"] or counts["passed"] == 0:
        return None
    return counts["passed"]


def _run_acceptance_tests(
    task: dict[str, Any],
    workdir: Path,
    sandbox: TaskSandbox | None = None,
    *,
    require_structured_result: bool = False,
    driver: Path | None = None,
    config: Path | None = None,
) -> tuple[bool, str]:
    """执行 PR 自带的测试命令并返回 (是否全部通过, 测试输出摘要)。

    验收测试跑的是模型改过的代码，同样必须在沙盒里跑：不隔离的话，模型只要在代码里
    留一段 `open(参考路径)`，判分时就等于让它在外面替自己读答案。默认笼子是**完全断网**的。

    require_structured_result=True 时（pytest 验收的私人题都走这条）：
      1. 用可信启动器（-I -P、-c 固定配置、禁插件 autoload）跑 `--collect-only` 数出 N；
      2. 再让 pytest 把 junit xml 写到工作目录外的随机路径，junit 路径不进 argv/环境变量
         （启动器在被测代码 import 前就摘掉），退出码为 0 且通过数对得上才算过。
    题里可以写 `expected_test_count`（可信值：正确解该通过几项）；没写时用第 1 步的 N，
    允许 skip/xfail 占掉几项。subtests 按 `<testcase>` 元素数，不被 junit 属性虚高误伤。
    """
    test_cmd = task["test_cmd"]
    box = sandbox
    if box is None:
        box = TaskSandbox.for_workdir(workdir, run_token=new_run_token(), tool_roots=_task_tool_roots(task))
    timeout = int(task.get("test_timeout_sec", 90))
    extra_note = ""
    expected: int | None = None
    configured = task.get("expected_test_count")
    junit_path: Path | None = None
    runner = driver
    trusted_config = config
    workdir = Path(os.path.realpath(workdir))
    if require_structured_result:
        # 单测直接调本函数时也给一份工作目录外的可信启动器/配置
        runner = runner or workdir.parent / "benchmine_runner.py"
        trusted_config = trusted_config or workdir.parent / "benchmine-pytest.ini"
        runner.write_text(_ACCEPTANCE_DRIVER, encoding="utf-8")
        trusted_config.write_text(f"[pytest]\npythonpath = {workdir}\n", encoding="utf-8")
        if configured is not None:
            expected = int(configured)
        else:
            expected = _collect_hidden_test_count(box, test_cmd, workdir, timeout, runner, trusted_config)
            if not expected:
                return False, "验收前收集隐藏测试失败（pytest 提前退出或收集异常），按未通过处理"
        junit_path = workdir.parent / f".benchmine-accept-{secrets.token_hex(12)}.xml"
        result = _run_driver(
            box, runner, test_cmd, workdir, timeout,
            {
                "BENCHMINE_ACCEPT_JUNIT": str(junit_path),
                "BENCHMINE_ACCEPT_CONFIG": str(trusted_config),
                "BENCHMINE_ACCEPT_ROOT": str(workdir),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            },
        )
    else:
        result = run_in_box(
            box, test_cmd, cwd=workdir, timeout=timeout,
            shell=isinstance(test_cmd, str),
            extra_env={"PYTHONPATH": str(workdir)},
        )

    output = (result.stdout + "\n" + result.stderr).strip()
    passed = result.returncode == 0
    if require_structured_result and expected is not None and junit_path is not None:
        counts = _junit_counts(junit_path)
        if counts is None or counts["failed"]:
            passed = False
        elif configured is not None:
            # 可信预期值：只数真正通过的 testcase，skip/xfail 不算通过也不算失败
            passed = passed and counts["passed"] == expected
        else:
            # 没配可信值时用收集数：通过 + 跳过 == 收集数，subtests 的虚拟项不算
            passed = passed and counts["passed"] + counts["skipped"] == expected
        got = counts["passed"] if counts else None
        extra_note = (
            f"\n[结构化验收] 预期通过 {expected} 项，junit 通过 {got} 项"
            f"（跳过 {counts['skipped'] if counts else '?'}，失败 {counts['failed'] if counts else '?'}）"
        )
    return passed, (output + extra_note)[-1000:]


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

    tasks = _load_coding_tasks(coding_dir)
    if not tasks:
        raise ValueError(f"改代码目录里没有有效任务: {coding_dir}")
    if limit is not None:
        # 等距抽题：同一题库同一档位每次抽到的都是同一批题（确定性），且最新一道题必进，
        # 新加的题不再只在 deep/full 才跑得到。规则见 plan.select_task_indices。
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
        before = _snapshot_tree(workdir)

        # 只读名单只根据原仓库推算，做题与验收两个笼子共用同一份
        tool_roots = _task_tool_roots(task)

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
            test_root = Path(test_tmpdir)
            # 干净目录：只拷模型的普通源码；配置/遮蔽模块/dist-info/tests_hidden 全部重建。
            test_workdir, config, driver, cleaned = _build_acceptance_tree(task, workdir, before, test_root)
            test_box = TaskSandbox.for_workdir(
                test_workdir,
                tmp_root=test_root,
                run_token=new_run_token(),
                tool_roots=tool_roots,
            )
            passed, test_tail = _run_acceptance_tests(
                task,
                test_workdir,
                sandbox=test_box,
                require_structured_result=_is_pytest_command(task["test_cmd"]),
                driver=driver,
                config=config,
            )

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
