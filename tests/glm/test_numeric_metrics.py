"""Check that diagnostic statistics distinguish shifts from distribution changes."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from glm_prefix_compare import metrics  # noqa: E402


def test_constant_shift_preserves_distribution():
    expected = torch.tensor([[1, 2, 3], [3, 2, 1]], dtype=torch.float64)
    result = metrics(expected + 100, expected)
    assert result["raw_max_abs"] == result["raw_mean_abs"] == 100
    assert result["centered_max_abs"] == 0
    assert result["probability_max_abs"] == 0
    assert result["top1_match_count"] == 2
    assert not result["raw_atol_0_03_rtol_0_pass"]


def test_relative_score_change_changes_probability():
    actual = torch.tensor([[math.log(3), 0]], dtype=torch.float64)
    result = metrics(actual, torch.zeros_like(actual))
    assert result["probability_max_abs"] == pytest.approx(0.25)
    assert result["total_variation_max"] == pytest.approx(0.25)
    assert result["kl_expected_to_actual_max"] == pytest.approx(math.log(4 / 3) / 2)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_rejected(value):
    with pytest.raises(AssertionError):
        metrics(torch.tensor([[value, 0]]), torch.zeros(1, 2))
