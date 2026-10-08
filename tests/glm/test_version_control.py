"""Reject hidden non-target changes in Torch/Triton numeric experiments."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

scripts = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location(
    "glm_version_control", scripts / "glm_version_control.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def controls():
    return {
        "runtime": {
            "python": "same",
            "torch_cuda": "13.0",
            "gpu": "same",
            "capability": [8, 6],
            "allow_tf32": False,
            "allow_bf16_reduced_precision_reduction": True,
            "float32_matmul_precision": "highest",
            "deterministic_algorithms": False,
            "environment": {},
        },
        "packages": {"torch": "2.13.0", "triton": "3.7.1", "transformers": "5.12.1"},
        "cuda_libraries": {"libcublas": {"path": "same", "inode": 1}},
        "checkpoint_identity": "same",
        "config_sha256": "same",
        "input_ids": [1, 2],
        "sources": "same",
        "fla_sha256": "same",
        "autotune_configs": {"kernel": {"warps": 4}},
    }


def test_single_torch_change_is_allowed():
    expected = controls()
    actual = copy.deepcopy(expected)
    actual["packages"]["torch"] = "2.14.0"
    module.require_control(actual, expected, "torch")


def test_same_version_self_comparison_cannot_establish_a_version_effect():
    with pytest.raises(ValueError, match="did not change"):
        module.require_control(controls(), controls(), "torch")


@pytest.mark.parametrize("damage", ["triton", "cuda", "autotune", "precision", "input", "fla"])
def test_torch_only_comparison_rejects_hidden_changes(damage):
    expected = controls()
    actual = copy.deepcopy(expected)
    actual["packages"]["torch"] = "2.14.0"
    if damage == "triton":
        actual["packages"]["triton"] = "3.8.0"
    elif damage == "cuda":
        actual["cuda_libraries"]["libcublas"]["inode"] = 2
    elif damage == "autotune":
        actual["autotune_configs"]["kernel"]["warps"] = 8
    elif damage == "precision":
        actual["runtime"]["allow_tf32"] = True
    elif damage == "input":
        actual["input_ids"] = [1, 3]
    else:
        actual["fla_sha256"] = "different"
    with pytest.raises(ValueError):
        module.require_control(actual, expected, "torch")


def test_triton_factor_includes_its_selected_configurations():
    expected = controls()
    actual = copy.deepcopy(expected)
    actual["packages"]["triton"] = "3.8.0"
    actual["autotune_configs"]["kernel"]["warps"] = 8
    module.require_control(actual, expected, "triton")


def test_package_preparation_preserves_sources_and_cuda_provider(tmp_path):
    base, newer = tmp_path / "base", tmp_path / "newer"
    for directory, torch_version, triton_version in (
        (base, "2.13.0", "3.7.1"),
        (newer, "2.14.0", "3.8.0"),
    ):
        directory.mkdir()
        for name in (
            "torch",
            "torchgen",
            "functorch",
            "triton",
            f"torch-{torch_version}.dist-info",
            f"triton-{triton_version}.dist-info",
        ):
            (directory / name).mkdir()
            (directory / name / "source").write_text("original")
        for name in ("nvidia", "cuda"):
            (directory / name).mkdir()
    root = tmp_path / "control"
    module.prepare_controls(root, base, newer)
    assert (root / "torch-2.14.0/nvidia").resolve() == base / "nvidia"
    assert (root / "torch-2.14.0/torch/source").stat().st_ino == (
        newer / "torch/source"
    ).stat().st_ino
    assert (newer / "torch/source").read_text() == "original"
