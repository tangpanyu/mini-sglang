"""Check prefix isolation against the strict full-checkpoint loader before cloud use."""

import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from glm_prefix_parallel_check import (  # noqa: E402
    forward_prefix,
    load_prefix,
    make_prefix,
    prefix_config,
)
from minisgl.models.glm5_flash import Glm5FlashForCausalLM  # noqa: E402
from minisgl.models.glm_config import GlmConfig  # noqa: E402
from minisgl.models.glm_weight import load_glm_weights, quantize_glm_fixture  # noqa: E402

from tests.glm.test_fp8_model import QUANT  # noqa: E402


@pytest.fixture()
def checkpoint(tmp_path):
    torch.set_num_threads(1)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = Glm5FlashForCausalLM(GlmConfig(num_layers=6, index_topk=64), 0, 1)
    model.initialize_dummy("cpu", 41)
    config = quantize_glm_fixture(model, tmp_path, QUANT)
    yield tmp_path, config
    torch.set_default_dtype(previous)


@torch.inference_mode()
def test_prefix_matches_full_loader_and_preserves_observed_forward(checkpoint):
    directory, config = checkpoint
    with torch.device("meta"):
        full = Glm5FlashForCausalLM(config, 0, 1)
    load_glm_weights(full, directory, "cpu")
    c = prefix_config(directory, 5)
    prefix = make_prefix(c, 0, 1, 1)
    load_prefix(prefix, directory, "cpu")
    expected = dict(full.named_parameters())
    for name, param in prefix.named_parameters():
        assert torch.equal(param.view(torch.uint8), expected[name].view(torch.uint8)), name
    # Compare the same real forward path, with the sixth layer removed after
    # production loading, against the selectively loaded diagnostic prefix.
    full.model.layers = full.model.layers[:5]
    full.config = c
    ids = torch.tensor([3, 71, 25])
    a = forward_prefix(full, ids, "reference")
    b = forward_prefix(prefix, ids, "reference", observe=True)
    assert b["experts"].keys() == {3, 4}
    for name in a["trace"]:
        assert torch.equal(a["trace"][name], b["trace"][name]), name


@torch.inference_mode()
def test_prefix_tp_ep_slices_and_shared_parameters_match_full_loader(checkpoint):
    directory, config = checkpoint
    c = prefix_config(directory, 5)
    tp = make_prefix(c, 1, 2, 1)
    load_prefix(tp, directory, "cpu")
    for ep_size in (1, 2):
        with torch.device("meta"):
            full = Glm5FlashForCausalLM(config, 1, 2, ep_size=ep_size)
        load_glm_weights(full, directory, "cpu")
        part = make_prefix(c, 1, 2, ep_size)
        load_prefix(part, directory, "cpu", shared=tp)
        expected = dict(full.named_parameters())
        for name, value in part.named_parameters():
            assert torch.equal(value.view(torch.uint8), expected[name].view(torch.uint8)), name
            if ".mlp.experts." not in name:
                assert value is dict(tp.named_parameters())[name]


def test_prefix_still_rejects_missing_selected_parameter(checkpoint):
    directory, _ = checkpoint
    source = load_file(directory / "model.safetensors")
    del source["model.layers.3.mlp.experts.0.down_proj.weight"]
    save_file(source, directory / "model.safetensors")
    model = make_prefix(prefix_config(directory, 5), 0, 1, 1)
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        load_prefix(model, directory, "cpu")
    assert all(p.is_meta for p in model.parameters())


def test_prefix_budget_accounts_for_previous_layer_run():
    pytest.importorskip("modal")
    from modal_glm_prefix_check import plan, validate_ledger

    ledger = {
        "reserved_usd": 40.30,
        "limit_usd": 44.4,
        "runs": [
            {
                "stage": "hopper-synthetic-layer-20261018-resume",
                "finished": 1,
                "reservation_usd": 1.8,
                "settled_upper_usd": 0.46,
            }
        ],
    }
    plan()
    validate_ledger(ledger)
    ledger["runs"][0]["settled_upper_usd"] = 0.51
    with pytest.raises(RuntimeError, match="exceed"):
        validate_ledger(ledger)
