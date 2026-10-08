"""Alignment must reject environment skew, partial coverage and false equality."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

scripts = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location("glm_align_path", scripts / "glm_align_path.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    "field", ["torch", "triton", "allow_tf32", "allow_bf16_reduced_precision_reduction"]
)
def test_alignment_rejects_runtime_differences(field):
    expected = {
        "python": "same",
        "torch_cuda": "13.0",
        "gpu": "same",
        "allow_tf32": False,
        "allow_bf16_reduced_precision_reduction": True,
        "float32_matmul_precision": "highest",
        "packages": {"torch": "2.13.0", "triton": "3.7.1", "transformers": "5.12.1"},
    }
    actual = copy.deepcopy(expected)
    if field in actual["packages"]:
        actual["packages"][field] = "different"
    else:
        actual[field] = not actual[field]
    with pytest.raises(ValueError, match="not aligned"):
        module.require_same_runtime(actual, expected)


def identical_result():
    value = {}
    for mode in ("whole", "chunk"):
        value[f"{mode}_logits_vs_sglang"] = {"bitwise_equal": True}
        value[f"{mode}_layers_vs_sglang"] = [{"bitwise_equal": True} for _ in range(3)]
    return value


def test_partial_layer_capture_cannot_pass_alignment():
    value = identical_result()
    assert module.alignment_passed(value)
    value["chunk_layers_vs_sglang"] = []
    assert not module.alignment_passed(value)


def test_same_argmax_is_not_path_alignment():
    value = identical_result()
    value["whole_logits_vs_sglang"] = module.difference(
        torch.tensor([[1.0, 2.0]]), torch.tensor([[2.0, 3.0]])
    )
    assert not module.alignment_passed(value)


def test_signed_zero_is_not_bytewise_path_alignment():
    value = identical_result()
    value["whole_logits_vs_sglang"] = module.difference(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not module.alignment_passed(value)
