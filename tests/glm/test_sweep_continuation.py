"""Budget/scope guard tests without requiring the optional Modal dependency."""

import ast
from copy import deepcopy
from pathlib import Path

import pytest


def test_continuation_only_admits_the_one_missing_point_with_reconciled_budget():
    source = Path(__file__).resolve().parents[2] / "scripts/modal_glm_sweep_finish.py"
    tree = ast.parse(source.read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate_continuation"
    )
    namespace = {"RESERVE_USD": 6.5}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    validate = namespace["validate_continuation"]
    previous = {
        "comparison": {
            "status": "PARTIAL_DIAGNOSTIC_ONLY",
            "layouts": [
                {
                    "ep": ep,
                    "cases": [
                        {"concurrency": c, "status": "COMPLETE_DIAGNOSTIC_ONLY"}
                        for c in (1, 4, 8, 16, 32, 64)
                        if (ep, c) != (4, 64)
                    ],
                }
                for ep in (1, 4)
            ],
        }
    }
    apps = [{"state": "stopped", "tasks": "0"}]
    ledger = {
        "runs": [],
        "reserved_usd": 35.5,
        "limit_usd": 44.4,
        "short_sweep_authorization": {"additional_limit_usd": 20},
    }
    validate(previous, apps, ledger)
    bad = deepcopy(previous)
    bad["comparison"]["layouts"][0]["cases"].pop()
    with pytest.raises(ValueError, match="one unfinished"):
        validate(bad, apps, ledger)
    with pytest.raises(ValueError, match="Stop and reconcile"):
        validate(previous, [{"state": "ephemeral", "tasks": "1"}], ledger)
    with pytest.raises(ValueError, match="Insufficient budget"):
        validate(previous, apps, ledger | {"reserved_usd": 36})
    with pytest.raises(ValueError, match="No retry"):
        validate(
            previous, apps, ledger | {"runs": [{"stage": "short-sweep-finish", "finished": 1}]}
        )
    bad = deepcopy(previous)
    bad["comparison"]["status"] = "COMPLETE_DIAGNOSTIC_ONLY"
    with pytest.raises(ValueError, match="incomplete"):
        validate(bad, apps, ledger)
