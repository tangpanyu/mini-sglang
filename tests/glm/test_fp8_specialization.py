import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from glm_fp8_specialization_check import check  # noqa: E402


def test_unused_routed_row_count_preserves_sm90_ptx(tmp_path):
    report = check(tmp_path / "check.json")
    assert report["status"] == "PASS_OFFLINE_PTX_ONLY"
    assert len(report["rows"]) == 4
    assert all(r["ptx_identical"] and r["native_bitwise_equal"] is None for r in report["rows"])
