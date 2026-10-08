"""Protect diagnostic identity checks and restoration after an operator failure."""

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from minisgl.layers import glm_ops as ops

scripts = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location(
    "glm_operator_ablate", scripts / "glm_operator_ablate.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_operator_failure_restores_all_dispatch_functions():
    originals = (ops.kda_beta, ops.kda, ops.gated_rms)

    def fail(_payload):
        raise RuntimeError("worker failed")

    with pytest.raises(RuntimeError, match="worker failed"):
        with module.operators("sglang_norm", fail, SimpleNamespace(linear_lower_bound=-5), None):
            x = torch.ones(1, 2, 4, dtype=torch.bfloat16)
            ops.gated_rms(x, torch.ones(4), x, 1e-5)
    assert (ops.kda_beta, ops.kda, ops.gated_rms) == originals


def test_beta_variant_preserves_fp32_information():
    logits = torch.tensor([0.005], dtype=torch.bfloat16)
    with module.operators("baseline", None, None, None):
        rounded = ops.kda_beta(logits, torch.bfloat16)
    with module.operators("beta_fp32", None, None, None):
        precise = ops.kda_beta(logits, torch.bfloat16)
    assert rounded.dtype == torch.bfloat16 and precise.dtype == torch.float32
    assert not torch.equal(rounded.float(), precise)


@pytest.mark.parametrize("damage", ["nan", "inf", "shape"])
def test_invalid_operator_result_cannot_look_like_zero_error(damage):
    original = torch.ones(2, 3)
    actual = original.clone()
    if damage == "shape":
        actual = actual.flatten()
    else:
        actual[0, 0] = float(damage)
    with pytest.raises(ValueError):
        module.difference(actual, original)


def test_oracle_rejects_different_input_before_comparing_logits(tmp_path):
    (tmp_path / "sglang-whole-a.json").write_text(
        json.dumps({"checkpoint_identity": {"hash": "same"}, "prompts": [[7, 8]]})
    )
    with pytest.raises(ValueError, match="weights or inputs"):
        module.load_oracle(tmp_path, {"hash": "same"}, [7, 9])


def test_oracle_rejects_same_weights_but_different_configuration(tmp_path):
    (tmp_path / "sglang-whole-a.json").write_text(
        json.dumps(
            {"checkpoint_identity": {"hash": "same"}, "prompts": [[7]], "config_sha256": "old"}
        )
    )
    with pytest.raises(ValueError, match="configuration"):
        module.load_oracle(tmp_path, {"hash": "same"}, [7], "new")


def test_bytewise_baseline_distinguishes_signed_zero():
    report = module.difference(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert report["exact_equal"] and not report["bitwise_equal"]


def test_broken_worker_pipe_does_not_hide_original_failure():
    class ClosedPipe:
        def write(self, _text):
            raise BrokenPipeError("worker exited")

    instance = module.OperatorWorker.__new__(module.OperatorWorker)
    instance.log = io.StringIO()
    instance.process = SimpleNamespace(poll=lambda: None, stdin=ClosedPipe(), wait=lambda **_: 1)
    instance.close()
    assert instance.log.closed
