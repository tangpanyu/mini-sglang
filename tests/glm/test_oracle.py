"""Prevent false acceptance when an independent numerical artifact is mismatched."""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch

path = Path(__file__).resolve().parents[2] / "scripts/glm_compare_sglang.py"
spec = importlib.util.spec_from_file_location("glm_compare_sglang", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    "damage", [None, "weights", "inputs", "logits", "nan", "greedy", "no_hit", "empty"]
)
def test_raw_oracle_requires_matching_artifacts(damage):
    teacher = {"prompts": [[2, 3]], "logits": [torch.tensor([[0.0, 1.0], [2.0, 3.0]])]}
    oracle = copy.deepcopy(teacher)
    mini = {
        "checkpoint_identity": {"file_sha256": {"weights": "same"}},
        "config_sha256": "same",
        "first": [{"token_ids": [1]}],
        "repeat": [{"token_ids": [1]}],
    }
    baseline = {
        "checkpoint_identity": copy.deepcopy(mini["checkpoint_identity"]),
        "config_sha256": "same",
        "prompts": [[2, 3]],
        "first": [{"output_ids": [1]}],
        "repeat": [{"output_ids": [1], "meta_info": {"cached_tokens": 1}}],
    }
    if damage == "weights":
        baseline["checkpoint_identity"]["file_sha256"]["weights"] = "different"
    elif damage == "inputs":
        oracle["prompts"][0][0] = 4
    elif damage == "logits":
        # Same argmax and identical softmax, but raw logits differ.
        oracle["logits"][0] += 1
    elif damage == "nan":
        oracle["logits"][0][0, 0] = float("nan")
    elif damage == "greedy":
        baseline["repeat"][0]["output_ids"] = [0]
    elif damage == "no_hit":
        baseline["repeat"][0]["meta_info"]["cached_tokens"] = 0
    elif damage == "empty":
        teacher = {"prompts": [], "logits": []}
        oracle = copy.deepcopy(teacher)
        baseline.update(prompts=[], first=[], repeat=[])
        mini.update(first=[], repeat=[])
    if damage:
        with pytest.raises(AssertionError):
            module.compare_raw(teacher, mini, oracle, baseline)
    else:
        report = module.compare_raw(teacher, mini, oracle, baseline)
        assert report["status"] == "PASS" and not report["official_checkpoint"]
