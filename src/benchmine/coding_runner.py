"""改代码测评模块：采用 Harbor 任务格式，在隔离临时副本中通过 pi 执行修改并用原 PR 测试判分。

隔离有两层，缺一不可：
  1. 文件层：每题一份临时 git 副本，模型改完立刻销毁（`_prepare_isolated_repo`）；
  2. 进程层：模型和验收测试都在 macOS 沙盒里跑（`benchmine.sandbox`），
     读不到主目录、参考答案、隐藏测试与钥匙串，只能连本机网关。
沙盒起不来时这一题记环境错误（kind=sandbox），**绝不退回不隔离**。
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

from benchmine.client import write_isolated_pi_agent_dir
from benchmine.config import ModelConfig
from benchmine.sandbox import (
    TaskSandbox,
    gateway_endpoints_for_base_url,
    probe_sandbox,
)
from benchmine.scoring import TOOL_FAILURE, build_category_result, classify_env_error

logger = logging.getLogger(__name__)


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
    """在临时目录中检出 base_commit 并挂载/克隆只读依赖环境（不污染原仓库）。

    功能目的：保证每次测评都在干净的「改动前代码」里运行，模型改完后立刻销毁，不留脏状态。
    为什么用 git clone --shared + cp -Rc：macOS APFS 上 cp -Rc 是零拷贝写时克隆，
    几百兆的 node_modules / .venv 能毫秒级就绪，同时隔离测试写入。
    """
    repo_path = Path(str(task["repo_path"])).expanduser().resolve()
    if not repo_path.is_dir():
        raise FileNotFoundError(f"找不到源码仓库: {repo_path}")

    base_commit = str(task["base_commit"])
    # 用 --no-local 完整克隆（不用 --shared）：--shared 会让副本的 .git 依赖原仓库路径，
    # 而原仓库在 private/ 下、沙盒里读不到，git 在笼子里就彻底不能用了。
    # 这些题目仓库只有几百 KB，完整克隆的代价可以忽略。
    clone_cmd = ["git", "clone", "--no-local", "--no-checkout", str(repo_path), str(workdir)]
    subprocess.run(clone_cmd, check=True, capture_output=True, text=True, timeout=60)
    subprocess.run(
        ["git", "-C", str(workdir), "checkout", "--detach", base_commit],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    for rel in task.get("runtime_clones") or []:
        src = repo_path / str(rel)
        dst = workdir / str(rel)
        if not src.exists():
            continue
        # 优先用 macOS APFS 写时克隆 (-Rc)，跨文件系统或不支持时回退普通拷贝
        res = subprocess.run(["cp", "-Rc", str(src), str(dst)], capture_output=True, text=True)
        if res.returncode != 0:
            if src.is_dir():
                shutil.copytree(src, dst, symlinks=True)
            else:
                shutil.copy2(src, dst)


def _inject_ground_truth_tests(task: dict[str, Any], workdir: Path) -> None:
    """在模型动手完成后，把 PR 的真实测试文件覆盖写回隔离副本。

    功能目的：对标 Harbor 的「评测与执行分离」设计，防止模型提前偷看或篡改验收测试。
    """
    task_dir = Path(task["dir"])
    for mapping in task.get("test_files") or []:
        src = task_dir / str(mapping["src"])
        dst = workdir / str(mapping["dst"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _run_pi_agent(
    model_cfg: ModelConfig,
    workdir: Path,
    agent_dir: Path,
    prompt: str,
    timeout_sec: int,
    max_tokens: int | None = None,
    sandbox: TaskSandbox | None = None,
) -> tuple[int, str, str]:
    """以非交互、无历史会话模式运行 pi 修改隔离工作区里的代码（默认在沙盒里跑）。"""
    provider_name, model_id = write_isolated_pi_agent_dir(model_cfg, agent_dir, max_tokens=max_tokens)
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

    # 沙盒：pi 及其所有子进程只能在本题临时目录里读写，只放通本机网关
    box = sandbox if sandbox is not None else TaskSandbox.for_workdir(workdir)
    env = box.env()
    # 注入 PYTHONPATH=workdir，确保 python/.venv 优先导入当前副本代码而非原仓库可编辑包
    env["PYTHONPATH"] = f"{workdir}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        box.command(cmd),
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _run_acceptance_tests(
    task: dict[str, Any],
    workdir: Path,
    sandbox: TaskSandbox | None = None,
) -> tuple[bool, str]:
    """执行 PR 自带的测试命令并返回 (是否全部通过, 测试输出摘要)。

    验收测试跑的是模型改过的代码，同样必须在沙盒里跑：不隔离的话，模型只要在代码里
    留一段 `open(参考路径)`，判分时就等于让它在外面替自己读答案。
    """
    test_cmd = task["test_cmd"]
    box = sandbox if sandbox is not None else TaskSandbox.for_workdir(workdir)
    env = box.env()
    env["PYTHONPATH"] = f"{workdir}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        box.command(test_cmd, shell=isinstance(test_cmd, str)),
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=int(task.get("test_timeout_sec", 90)),
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output[-800:]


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

    # 题目出网只放通本机网关（Magpie）；云端 base_url 不放通，连不上就记环境错误
    endpoints = gateway_endpoints_for_base_url(model_cfg.base_url)

    tasks = _load_coding_tasks(coding_dir)
    if not tasks:
        raise ValueError(f"改代码目录里没有有效任务: {coding_dir}")
    if limit is not None:
        # 按目录名排序后的前 N 题，保证同一次配置每次挑到同样的题，成绩才能前后比
        tasks = tasks[: max(1, int(limit))]

    items: list[dict[str, Any]] = []
    total_elapsed = 0.0
    total_calls = 0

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
            if sandbox_problem:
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
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    workdir = tmp_path / "repo"
                    agent_dir = tmp_path / "pi_agent"
                    _prepare_isolated_repo(task, workdir)
                    # 一题一个笼子：唯一可写区是本题临时目录，pi 与验收测试共用同一份策略
                    box = TaskSandbox.for_workdir(workdir, tmp_root=tmp_path, endpoints=endpoints)
                    # 策略先自检一次：这台机器上跑不通就记环境错误，不把锅甩给模型
                    box.validate()
                    pi_rc, _pi_out, pi_err = _run_pi_agent(
                        model_cfg,
                        workdir,
                        agent_dir,
                        prompt,
                        timeout_sec,
                        max_tokens,
                        sandbox=box,
                    )
                    # pi 没跑起来（非零退出）时这一题等于没做成：429 / 超时 / 连不上是环境问题，
                    # 其他崩溃归为工具故障，两者都不能当成「模型答错」拉低分数
                    if pi_rc != 0:
                        env_kind = classify_env_error(f"{pi_err}\n{_pi_out}") or TOOL_FAILURE
                        attempts.append(
                            {
                                "repeat": rep,
                                "passed": False,
                                "score": 0.0,
                                "elapsed_sec": round(time.perf_counter() - t0, 3),
                                "error": f"pi 退出码 {pi_rc}: {pi_err.strip()[:300] or _pi_out.strip()[:300]}",
                                "env_error": True,
                                "env_error_kind": env_kind,
                                "pi_returncode": pi_rc,
                            }
                        )
                        continue
                    diff_stat = subprocess.run(
                        ["git", "-C", str(workdir), "diff", "--stat"],
                        capture_output=True,
                        text=True,
                    ).stdout.strip()
                    _inject_ground_truth_tests(task, workdir)
                    passed, test_tail = _run_acceptance_tests(task, workdir, sandbox=box)
                    elapsed = time.perf_counter() - t0
                    attempts.append(
                        {
                            "repeat": rep,
                            "passed": passed,
                            "score": 1.0 if passed else 0.0,
                            "elapsed_sec": round(elapsed, 3),
                            "pi_returncode": pi_rc,
                            "diff_stat": diff_stat[:300],
                            "test_output": test_tail,
                            "pi_err": pi_err[:300] if pi_rc != 0 else "",
                            "sandbox": box.describe(),
                        }
                    )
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

    # 环境错误（429/超时/连不上/沙盒起不来）的尝试作废，只用有效尝试算分
    return build_category_result(
        category="coding",
        layer="personal",
        display_name="改代码（隔离副本 + 沙盒 + pi + PR测试）",
        items=items,
        repeats=repeats,
        total_elapsed=total_elapsed,
        total_calls=total_calls,
        extra={
            "sandbox": {
                "available": not sandbox_problem,
                "problem": sandbox_problem,
                "endpoints": [f"{h}:{p}" for h, p in endpoints],
            }
        },
    )
