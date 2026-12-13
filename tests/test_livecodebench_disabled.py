import json
from pathlib import Path

import pytest
import yaml

from benchmine import cli, public_runner, refresh
from benchmine.bench_version import load_version, question_fingerprint
from benchmine.config import LIVECODEBENCH_DISABLED_REASON, ModelConfig
from benchmine.plan import build_plan
from benchmine.profile import UserProfile
from benchmine.scoring import TOOL_FAILURE, ToolFailureError

@pytest.fixture
def public_config(tmp_path):
    root = Path(__file__).resolve().parents[1]
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in ("benchmarks.yaml", "bench_version.yaml"):
        (configs / name).write_bytes((root / "configs" / name).read_bytes())
    return yaml.safe_load((configs / "benchmarks.yaml").read_text(encoding="utf-8"))


def test_livecodebench_is_absent_from_plans(tmp_path, public_config):
    suite = public_config["public"]["livecodebench"]
    assert suite["enabled"] is False
    assert load_version(tmp_path)["fingerprint"] == question_fingerprint(tmp_path, public_config)
    for tier in ("quick", "default", "deep", "full"):
        assert "livecodebench" not in public_config["tiers"][tier]["limits"]
        assert "livecodebench" not in build_plan(
            UserProfile(), bench_cfg=public_config, tier=tier,
        ).category_ids()

    suite.update(enabled=True, limit=48)
    for cfg in (public_config, {}):
        plan = build_plan(UserProfile(), bench_cfg=cfg, only=["livecodebench"])
        assert plan.categories == []
        assert LIVECODEBENCH_DISABLED_REASON in plan.notes


@pytest.mark.parametrize("command", ["run", "compare"])
def test_cli_rejects_explicit_livecodebench(command, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "local-demo", "--only", "livecodebench"])
    assert exc.value.code == 2
    assert LIVECODEBENCH_DISABLED_REASON in capsys.readouterr().err


def test_direct_livecodebench_entry_refuses_before_loading_data_or_inference(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("停用的套件不应访问数据或模型")

    monkeypatch.setattr(public_runner, "hf_hub_download", forbidden)
    monkeypatch.setattr(public_runner, "inspect_eval", forbidden)
    monkeypatch.setattr("datasets.load_dataset", forbidden)
    bank = tmp_path / "bank.jsonl"
    bank.write_text(json.dumps({"public_test_cases": [{"input": "hi", "output": "hello"}]}), encoding="utf-8")
    old_config = {"enabled": True, "file": str(bank)}

    with pytest.raises(ToolFailureError, match=LIVECODEBENCH_DISABLED_REASON):
        public_runner.build_livecodebench_task(old_config)

    logs = tmp_path / "logs"
    model = ModelConfig("demo", "Demo", "local", "http://127.0.0.1:1/v1", "demo")
    result = public_runner.run_public_suite(model, "livecodebench", old_config, log_dir=logs)
    assert result["error"] == LIVECODEBENCH_DISABLED_REASON
    assert result["score_measured"] is False
    assert result["task_count"] == 0
    assert result["env_error_records"][0]["kind"] == TOOL_FAILURE
    assert not logs.exists()

    refresh_plan = refresh.collect_candidates(tmp_path, {
        "refresh": {"sources": [{"name": "LiveCodeBench", "kind": "local_dataset"}]},
    })
    assert refresh_plan.candidates == []
    assert any(LIVECODEBENCH_DISABLED_REASON in note for note in refresh_plan.notes)
