import importlib.util
import sys
from copy import deepcopy
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location(
    "glm_parallel_compare", SCRIPTS / "glm_parallel_compare.py"
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_budget_reserves_cleanup_and_applies_combined_limit():
    assert bench.time_budget(1800, 8, 20) == 1320
    assert bench.time_budget(600, 8, 20) == 600
    with pytest.raises(ValueError, match="cleanup"):
        bench.time_budget(1800, 0.1, 20)
    with pytest.raises(ValueError, match="positive"):
        bench.time_budget(1800, 8, 0)


def test_generation_mismatch_does_not_claim_speedup():
    report = {
        "status": "MEASURED",
        "workload": {"concurrency": [1]},
        "checkpoint_config_sha256": "same",
        "cases": [
            {"concurrency": 1, "generated_ids": [[[1, 2]]], "output_tokens_per_second": 10.0}
        ],
    }
    ep = deepcopy(report)
    ep["cases"][0]["output_tokens_per_second"] = 12.0
    assert bench.summarize(report, ep)["cases"][0]["ep_over_tp"] == 1.2
    ep["cases"][0]["generated_ids"] = [[[1, 3]]]
    result = bench.summarize(report, ep)
    assert result["status"] == "GENERATION_MISMATCH_DIAGNOSTIC_ONLY"
    assert result["cases"][0]["ep_over_tp"] is None
    ep["cases"][0]["generated_ids"] = report["cases"][0]["generated_ids"]
    ep["all_ranks_numerics_pass"] = False
    result = bench.summarize(report, ep)
    assert result["status"] == "NUMERICS_FAILED_DIAGNOSTIC_ONLY"
    assert result["cases"][0]["ep_over_tp"] is None
    ep["workload"]["concurrency"] = [4]
    with pytest.raises(ValueError, match="different workloads"):
        bench.summarize(report, ep)


def test_default_only_prints_plan_and_failure_stops_second_layout(monkeypatch, tmp_path, capsys):
    model, output = tmp_path / "model", tmp_path / "result"
    model.mkdir()
    (model / "config.json").write_text("{}")
    args = [
        "compare",
        "--model",
        str(model),
        "--output",
        str(output),
        "--max-cost-usd",
        "8",
        "--hourly-cost-usd",
        "20",
    ]
    calls = []

    def fail(command, timeout, cwd, log):
        calls.append((command, timeout))
        return {"returncode": 2, "timed_out": False, "seconds": 1, "output": "numerics failed"}

    monkeypatch.setattr(bench, "run_bounded", fail)
    monkeypatch.setattr(sys, "argv", args)
    assert bench.main() == 0
    assert "PLAN_ONLY" in capsys.readouterr().out
    assert not output.exists() and not calls
    monkeypatch.setattr(sys, "argv", args + ["--execute"])
    assert bench.main() == 2
    assert len(calls) == 1 and 0 < calls[0][1] <= 1320
    assert '"status": "STOPPED_NO_RETRY"' in (output / "comparison.json").read_text()
