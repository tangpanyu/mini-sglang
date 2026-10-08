"""Reject false reproducibility from matching argmax or invalid tensor pairs."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

scripts = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location(
    "glm_prefix_repeat_check", scripts / "glm_prefix_repeat_check.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_constant_shift_is_not_reproducible():
    logits = torch.tensor([[1.0, 3.0]])
    shifted = logits + 1
    assert torch.equal(logits.argmax(-1), shifted.argmax(-1))
    report = module.tensor_comparison(logits, shifted)
    assert not report["exact_equal"] and not report["bitwise_equal"]
    assert report["max_abs"] == 1 and report["different_elements"] == 2


@pytest.mark.parametrize("damage", ["nan", "inf", "dtype", "shape"])
def test_invalid_repeat_tensor_is_rejected(damage):
    original = torch.tensor([[1.0, 3.0]])
    other = original.clone()
    if damage in ("nan", "inf"):
        other[0, 0] = float(damage)
    elif damage == "dtype":
        other = other.double()
    else:
        other = other.flatten()
    with pytest.raises(ValueError):
        module.tensor_comparison(original, other)


def test_bytewise_criterion_distinguishes_signed_zero():
    report = module.tensor_comparison(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert report["exact_equal"] and report["max_abs"] == 0
    assert not report["bitwise_equal"]


def test_identical_bf16_state_is_reproducible():
    state = torch.arange(12).reshape(2, 2, 3).bfloat16()
    report = module.tensor_comparison(state, state.clone())
    assert report["exact_equal"] and report["bitwise_equal"]
    assert report["max_abs"] == 0 and report["different_elements"] == 0


def test_only_process_logging_id_is_exempt_from_runtime_comparison():
    original = {"allow_tf32": False, "environment": {"SGLANG_RUN_ID": "first", "FLA_X": "0"}}
    other = copy.deepcopy(original)
    other["environment"]["SGLANG_RUN_ID"] = "second"
    assert module.same_runtime(original, other)
    assert original["environment"]["SGLANG_RUN_ID"] == "first"
    other["allow_tf32"] = True
    assert not module.same_runtime(original, other)
    other["allow_tf32"] = False
    other["environment"]["FLA_X"] = "1"
    assert not module.same_runtime(original, other)
