"""公开层每个套件的冒烟：从 run_public_suite 一路走到真实的 inspect-ai eval。

为什么要有这个文件（给不懂代码的人看）：
以前的测试要么只测「建题」、要么只单独测判分器，没有一个把「建出来的题交给
inspect 去跑」。结果 IFEval / IFBench 把判分器塞错了形状，整类崩溃却全绿。

这里只换掉两样外部东西：
  * 题库下载 —— 换成每个套件 3 道自编小题（不联网）；
  * 被测模型和评委 —— 换成本机起的假接口（不花额度）。
建题、判分器、inspect eval、算分全部是真代码。

数据流向：假题库 -> run_public_suite -> inspect eval -> 假接口回答 -> 判分 -> 成绩字典。
"""

from __future__ import annotations

import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from benchmine import public_banks as pb  # noqa: E402
from benchmine import public_runner as pr  # noqa: E402  (要在 openbench 之前导入)
from benchmine import code_sandbox as sb  # noqa: E402
from benchmine.config import ModelConfig  # noqa: E402

QUESTIONS = 3


def _fake_answer(request_text: str) -> str:
    """按题面给出一个「标准正确答案」，这样每个套件都应该拿满分。"""
    if "expert evaluator" in request_text:
        return '{"score": 10, "reason": "ok"}'
    option = re.search(r"([A-D])\) RIGHT", request_text)
    if option:
        return f"ANSWER: {option.group(1)}"
    if "GRAPH" in request_text:
        return "Final Answer: [a]"
    if "CODE" in request_text:
        return "```python\ndef one():\n    return 1\n```"
    return "helloworld"


class _FakeOpenAI(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - 标准库约定的方法名
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        # ensure_ascii=False：题面原样匹配
        text = json.dumps(body["messages"], ensure_ascii=False).replace("\\n", "\n")
        payload = json.dumps(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": _fake_answer(text)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture(scope="module")
def base_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def _model(alias: str, vendor: str, url: str) -> ModelConfig:
    return ModelConfig(alias=alias, display_name=alias, vendor=vendor, base_url=url, model=f"{alias}-model")


def _instruction_records(instruction_id: str) -> list[dict[str, Any]]:
    return [
        {"key": i, "prompt": f"say it {i}", "instruction_id_list": [instruction_id], "kwargs": [{}]}
        for i in range(QUESTIONS)
    ]


def _fake_gpqa_dataset(_path: str, *, sample_fields: Any, **_kw: Any):
    from inspect_ai.dataset import MemoryDataset

    samples = []
    for i in range(QUESTIONS):
        record = {"Question": f"q{i}", "Correct Answer": "RIGHT"}
        record.update({f"Incorrect Answer {n}": f"wrong{n}" for n in (1, 2, 3)})
        sample = sample_fields(record)
        sample.id = i + 1
        samples.append(sample)
    return MemoryDataset(samples)


def _fake_load_dataset(path: str, *_args: Any, **_kw: Any) -> list[dict[str, Any]]:
    """C-Eval 与 GraphWalks 共用 public_runner.load_dataset。"""
    if path == "parquet":
        return [{"prompt": f"GRAPH {i}", "answer_nodes": ["a"], "problem_type": "bfs"} for i in range(QUESTIONS)]
    return [{"question": f"题{i}", "A": "w", "B": "RIGHT", "C": "w", "D": "w", "answer": "B"} for i in range(QUESTIONS)]


@pytest.fixture
def fake_banks(monkeypatch):
    """把所有题库下载换成本地小题；每个题库 3 道（刚好够出结论）。"""
    import openbench.datasets.ifbench
    import openbench.datasets.ifeval
    import openbench.utils.mcq

    monkeypatch.setattr(openbench.utils.mcq, "hf_dataset", _fake_gpqa_dataset)
    monkeypatch.setattr(
        openbench.datasets.ifeval, "load_dataset", lambda *a, **kw: _instruction_records("punctuation:no_comma")
    )
    monkeypatch.setattr(
        openbench.datasets.ifbench, "load_dataset", lambda *a, **kw: _instruction_records("format:no_whitespace")
    )
    monkeypatch.setattr(pb, "ensure_nltk_data", lambda: None)
    monkeypatch.setattr(pr, "load_dataset", _fake_load_dataset)
    monkeypatch.setattr(pr, "hf_hub_download", lambda *a, **kw: "fake.parquet")

    writing = [
        {"index": i, "lang": "zh", "query": f"写一段话{i}", "checklist": [{"name": "结构"}]} for i in range(QUESTIONS)
    ]
    monkeypatch.setattr(pb, "load_writingbench_records", lambda: writing)
    monkeypatch.setattr(
        pb,
        "load_ifevalcode_records",
        lambda **_kw: [
            {"id": i, "english_question": f"CODE {i}", "programming_language": "python"} for i in range(QUESTIONS)
        ],
    )


SUITES = {
    "gpqa_diamond": {"limit": QUESTIONS},
    "ifeval": {"limit": QUESTIONS},
    "ifbench": {"limit": QUESTIONS},
    "writingbench_zh": {"limit": QUESTIONS},
    "ceval_hard": {"subjects": ["law"], "limit_per_subject": QUESTIONS},
    "graphwalks": {"limit": QUESTIONS, "min_context_size": 0},
    "ifevalcode": {"limit": QUESTIONS},
}


def _run(suite_id: str, base_url: str, log_dir: Path) -> dict[str, Any]:
    return pr.run_public_suite(
        _model("fake", "fakevendor", base_url),
        suite_id,
        SUITES[suite_id],
        log_dir=log_dir,
        judge_cfg=_model("judge", "othervendor", base_url),
    )


def test_smoke_covers_every_public_suite_in_config():
    """配置里新增套件时，这里必须跟着加冒烟。"""
    from benchmine.config import load_benchmarks_config

    public = load_benchmarks_config(Path(__file__).resolve().parents[1])["public"]
    configured = {name for name, value in public.items() if isinstance(value, dict)}
    assert configured == set(SUITES) | {"livecodebench"}


@pytest.mark.parametrize("suite_id", list(SUITES))
def test_public_suite_runs_through_real_eval(suite_id, base_url, fake_banks, tmp_path):
    if suite_id == "ifevalcode" and not sb.sandbox_available():
        pytest.skip("本机没有 sandbox-exec（只有 macOS 有）")

    result = _run(suite_id, base_url, tmp_path / "logs")

    assert result.get("error") is None, result.get("error")
    assert result["inspect_status"] == "success"
    assert (result["errors"], result["env_errors"]) == (0, 0), result["env_error_records"]
    assert result["graded_task_count"] == QUESTIONS
    assert result["score_measured"] is True
    assert result["score"] == 1.0
    if suite_id in ("ifeval", "ifbench"):
        assert result["metrics"]["strict_prompt_accuracy"] == 1.0


def test_writingbench_uses_judge_from_public_template(base_url, fake_banks, tmp_path):
    import shutil

    import yaml
    from benchmine.config import load_benchmarks_config, load_models_config

    repo_configs = Path(__file__).resolve().parents[1] / "configs"
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copyfile(repo_configs / "benchmarks.yaml", configs / "benchmarks.yaml")
    models_file = configs / "models.yaml"
    models = yaml.safe_load((repo_configs / "models.yaml").read_text(encoding="utf-8"))
    models["judge"].update(base_url=base_url, model="readers-judge", api_key_env="")
    models_file.write_text(yaml.safe_dump(models), encoding="utf-8")
    _, judge = load_models_config(tmp_path)
    cfg = load_benchmarks_config(tmp_path)["public"]["writingbench_zh"]

    result = pr.run_public_suite(
        _model("fake", "fakevendor", base_url), "writingbench_zh", cfg,
        log_dir=tmp_path / "logs", judge_cfg=judge,
    )

    assert result["judge_model"] == "readers-judge"
    assert result["score"] == 1.0
    assert result["score_measured"] is True


@pytest.mark.parametrize("suite_id", ["ifeval", "ifbench"])
def test_crashing_instruction_scorer_is_env_error_not_category_crash(
    suite_id, base_url, fake_banks, monkeypatch, tmp_path
):
    """每道题的判分器都崩（比如缺 nltk 数据）：记环境错误，整类不能跟着崩。"""
    import openbench.ifbench.instructions_registry as ifbench_registry
    import openbench.scorers.ifeval as ifeval_scorers

    class _Broken:
        def __init__(self, _instruction_id: str) -> None:
            raise LookupError("missing resource")

    monkeypatch.setitem(ifeval_scorers.INSTRUCTION_REGISTRY, "punctuation:no_comma", _Broken)
    monkeypatch.setitem(ifbench_registry.INSTRUCTION_DICT, "format:no_whitespace", _Broken)

    result = _run(suite_id, base_url, tmp_path / "logs")

    assert result.get("error") is None, result.get("error")
    assert result["env_error_counts"] == {"tool_failure": QUESTIONS}
    assert result["errors"] == 0
    assert result["score_measured"] is False
