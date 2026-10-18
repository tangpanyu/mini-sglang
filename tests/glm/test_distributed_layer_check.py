"""Check the observer and independent route oracle before paying for Hopper."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from glm_distributed_layer_check import Capture, returned_route_oracle  # noqa: E402
from glm_layer_parallel_debug import compute_backend, load_layer, make_weights  # noqa: E402
from minisgl.models.glm_config import GlmConfig  # noqa: E402


def budget_module():
    pytest.importorskip("modal", reason="Optional cloud launcher dependency")
    import modal_glm_layer_check

    return modal_glm_layer_check


def test_zero_cost_unallocated_attempt_allows_requested_continuation():
    budget_module().validate_ledger(
        {
            "reserved_usd": 39.84,
            "limit_usd": 44.4,
            "runs": [
                {
                    "stage": "hopper-synthetic-layer-20261018",
                    "finished": 1,
                    "reservation_usd": 1.8,
                    "settled_upper_usd": 0,
                }
            ],
        }
    )


@pytest.mark.parametrize(
    "entry,message",
    [
        (
            {
                "stage": "hopper-synthetic-layer-20261018",
                "finished": 1,
                "reservation_usd": 1.8,
                "settled_upper_usd": 0.25,
            },
            "combined",
        ),
        ({"stage": "hopper-synthetic-layer-20261018", "reservation_usd": 1.8}, "reconciliation"),
        (
            {
                "stage": "hopper-synthetic-layer-20261018-resume",
                "finished": 1,
                "reservation_usd": 1.8,
                "settled_upper_usd": 0,
            },
            "retry",
        ),
    ],
)
def test_continuation_preserves_total_budget_and_does_not_repeat(entry, message):
    with pytest.raises(RuntimeError, match=message):
        budget_module().validate_ledger({"reserved_usd": 39.84, "limit_usd": 44.4, "runs": [entry]})


def test_route_oracle_detects_wrong_rows_with_valid_shapes():
    ids = torch.tensor([[3, 0], [1, 2], [0, 3], [2, 1], [3, 2], [1, 0], [2, 3]])
    down = torch.arange(7 * 2 * 5).reshape(7, 2, 5).float()
    # rank 1 owns tokens [1, 3); stable owner order is (2,0),(1,0),(1,1),(2,1).
    received = torch.stack([down[2, 0], down[1, 0], down[1, 1], down[2, 1]])
    record = {"rank": 1, "ep_trace": {"exchanges": [{}, {}, {}, {"received": received}]}}
    assert returned_route_oracle(record, down, ids, 1)["max_abs"] == 0
    record["ep_trace"]["exchanges"][3]["received"] = received.flip(0)
    assert returned_route_oracle(record, down, ids, 1)["max_abs"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Local CUDA observer check")
@torch.inference_mode()
def test_observer_preserves_actual_kernel_output_with_bf16_adapter():
    torch.set_num_threads(1)
    c = replace(GlmConfig(), moe_intermediate_size=512, n_routed_experts=8, num_experts_per_tok=4)
    layer = load_layer(c, make_weights(c, 41), 0, 1, 1, "cuda")
    x = torch.randn(3, c.hidden_size, generator=torch.Generator().manual_seed(12)).bfloat16().cuda()
    ids = (torch.arange(12).reshape(3, 4) % 8).cuda()
    weights = torch.full((3, 4), 0.25, device="cuda")
    # SM86 cannot execute native FP8. This checks observation plumbing using
    # the existing exact-FP8-values-in-BF16 adapter; no Hopper acceptance.
    with compute_backend("bf16-dot"):
        original = layer.experts(x, ids, weights, False)
        with Capture("native") as capture:
            observed = layer.experts(x, ids, weights, False)
    assert torch.equal(original, observed)
    data = capture.data
    assert len(data["mm"]) == len(data["quant"]) == 2
    assert torch.equal(data["gate_fp32_probe"].bfloat16(), data["mm"][0])
    reconstructed = (data["mm"][1].reshape(3, 4, -1) * weights.cpu()[:, :, None]).sum(1)
    assert torch.equal(reconstructed, data["local_weighted"])
    assert torch.equal(reconstructed.bfloat16(), observed.cpu())
