"""Independent oracles for the local diagnostic harness, not GPU acceptance."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from glm_layer_parallel_debug import (  # noqa: E402
    compute_backend,
    load_layer,
    make_weights,
    parallel,
    transport_probe,
)
from glm_local_collectives import LocalCollectives  # noqa: E402
from minisgl.models.glm_config import GlmConfig  # noqa: E402


def test_trace_uses_the_same_quantizer_as_the_selected_backend():
    from minisgl.kernel import fp8 as kernel
    from minisgl.layers import fp8

    with compute_backend("native") as quantize:
        assert quantize is kernel.quantize
    with compute_backend("reference") as quantize:
        assert quantize is fp8.quantize_activation


@pytest.mark.parametrize("count", [0, 1, 7, 17])
@pytest.mark.parametrize("skew", [False, True])
def test_transport_preserves_token_expert_identity(count, skew):
    torch.set_num_threads(1)
    transport_probe("cpu", count, skew)


def test_oracle_rejects_wrong_return_order(monkeypatch):
    original = LocalCollectives.all_to_all_single

    def corrupted(self, output, *args, **kwargs):
        original(self, output, *args, **kwargs)
        # The fourth all-to-all returns computed route rows. Corrupt only that
        # transfer, keeping all shapes/counts valid to test oracle sensitivity.
        if self.local.step == 4:
            output.copy_(output.flip(0))

    monkeypatch.setattr(LocalCollectives, "all_to_all_single", corrupted)
    with pytest.raises(AssertionError, match="token/expert order"):
        transport_probe("cpu", 7, False)


def test_failed_rank_aborts_collective():
    world = LocalCollectives(timeout=2)

    def worker(rank):
        if rank == 2:
            raise ValueError("injected compute failure")
        return world.reduce(torch.ones(2), 4)

    with pytest.raises((RuntimeError, ValueError)):
        world.run(worker)


@torch.inference_mode()
def test_tp_packing_and_ep_owned_weights_match_independent_source():
    torch.set_num_threads(1)
    c = replace(GlmConfig(), moe_intermediate_size=512, n_routed_experts=8, num_experts_per_tok=4)
    source = make_weights(c, 41)
    tp = [load_layer(c, source, r, 4, 1, "cpu") for r in range(4)]
    ep = [load_layer(c, source, r, 4, 4, "cpu") for r in range(4)]
    for expert in range(8):
        for name, half in (("gate_proj", 0), ("up_proj", 1)):
            combined = torch.cat(
                [layer.experts.gate_up_proj[expert].chunk(2, 0)[half].float() for layer in tp]
            )
            assert torch.equal(combined, source[f"mlp.experts.{expert}.{name}.weight"].float())
            complete = ep[expert // 2].experts.gate_up_proj[expert % 2].chunk(2, 0)[half]
            assert torch.equal(complete.float(), combined)
        combined_scale = torch.cat(
            [layer.experts.down_proj_scale_inv[expert] for layer in tp], dim=1
        )
        assert torch.equal(
            combined_scale, source[f"mlp.experts.{expert}.down_proj.weight_scale_inv"]
        )
    x = torch.randn(7, c.hidden_size, generator=torch.Generator().manual_seed(12)).bfloat16()
    with compute_backend("reference"):
        a, trace = parallel(tp, x)
        b, _ = parallel(ep, x)
    # Small synthetic layer only; never an official-model correctness threshold.
    torch.testing.assert_close(a, b, rtol=0.001, atol=1e-6)
    assert all(t.dtype == torch.float32 for t in trace[0]["inputs"])
