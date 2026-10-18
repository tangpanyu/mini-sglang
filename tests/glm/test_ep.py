"""Real multiprocess Gloo checks; CUDA/NCCL needs a separate multi-GPU run."""

import json
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from minisgl.distributed.ep import ExpertParallel
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import (
    load_glm_weights,
    quantize_glm_fixture,
    save_glm_fixture,
    weight_plan,
)
from safetensors.torch import load_file, save_file

from .helpers import run_tokens
from .test_fp8_model import QUANT


@torch.inference_mode()
def _dispatch_worker(rank, init):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=4, timeout=timedelta(seconds=45)
    )
    try:
        ep = ExpertParallel(rank, 4, 45)
        # Non-square, uneven ownership, empty senders/receivers, and all-empty.
        for count in (7, 1, 0):
            for skew in (False, True):
                x = torch.arange(count * 5, dtype=torch.float32).reshape(count, 5) / 8
                ids = torch.arange(count * 2).reshape(count, 2) % 8
                if skew:
                    ids = ids % 2  # every route goes to rank 0
                weights = torch.tensor([0.25, 0.75]).expand(count, 2)

                def compute(rows, local_ids):
                    assert not len(local_ids) or (local_ids.min() >= 0 and local_ids.max() < 2)
                    global_ids = local_ids + rank * 2
                    return rows * (global_ids + 1) + global_ids

                actual = ep.forward(x, ids, weights, 2, compute)
                expected = (
                    (x[:, None] * (ids[:, :, None] + 1) + ids[:, :, None]) * weights[:, :, None]
                ).sum(1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_variable_all_to_all_roundtrip(tmp_path):
    mp.spawn(_dispatch_worker, args=((tmp_path / "init").as_uri(),), nprocs=4, join=True)


@pytest.fixture(scope="module")
def ep_checkpoints(tmp_path_factory):
    torch.set_num_threads(1)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        config = replace(GlmConfig(index_topk=64), moe_intermediate_size=512)
        model = Glm5FlashForCausalLM(config).initialize_dummy("cpu", seed=41)
        with torch.no_grad():
            # Stable model-level routing isolates parallel arithmetic. The
            # dispatcher test above independently covers all expert owners.
            model.model.layers[3].mlp.gate.e_score_correction_bias.copy_(torch.arange(4))
        base = tmp_path_factory.mktemp("ep-checkpoints")
        save_glm_fixture(model, base / "bf16")
        quantize_glm_fixture(model, base / "fp8", QUANT)
        return base
    finally:
        torch.set_default_dtype(old)


def _load(directory, rank, size, ep_size, device="cpu"):
    config = GlmConfig.from_hf(json.loads((directory / "config.json").read_text()))
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(config, rank, size, ep_size=ep_size)
    finally:
        torch.set_default_dtype(old)
    return load_glm_weights(model, directory, device)


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_ep_loads_complete_local_experts(ep_checkpoints, precision):
    directory = ep_checkpoints / precision
    source = load_file(directory / "model.safetensors")
    for rank in range(4):
        model = _load(directory, rank, 4, 4)
        expert = model.model.layers[3].mlp.experts
        assert expert.expert_start == rank and expert.gate_up_proj.shape == (1, 1024, 256)
        for name, (value, axis) in weight_plan(model).items():
            expected = source[name] if axis is None else source[name].chunk(4, axis)[rank]
            if ".experts." in name:
                assert f".experts.{rank}." in name and axis is None
            assert torch.equal(value.view(torch.uint8), expected.contiguous().view(torch.uint8))


def test_remote_expert_header_still_validated(ep_checkpoints, tmp_path):
    directory = ep_checkpoints / "fp8"
    data = load_file(directory / "model.safetensors")
    name = "model.layers.3.mlp.experts.3.down_proj.weight_scale_inv"
    del data[name]
    save_file(data, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text((directory / "config.json").read_text())
    with pytest.raises(ValueError, match="missing"):
        _load(tmp_path, 0, 4, 4)


@torch.inference_mode()
def _model_worker(rank, init, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=4, timeout=timedelta(seconds=90)
    )
    try:
        ids = torch.arange(9)
        tp = _load(directory, rank, 4, 1)
        expected, before = run_tokens(tp, ids, [3, 1, 4, 1])
        ep = _load(directory, rank, 4, 4)
        # Exercise actual expert weights on all destinations independently of
        # the stabilized model router, then force ranks 1..3 to receive no work.
        serial = _load(directory, 0, 1, 1)
        tp_experts = tp.model.layers[3].mlp.experts
        ep_experts = ep.model.layers[3].mlp.experts
        reference_experts = serial.model.layers[3].mlp.experts
        for count in (1, 7):
            x = torch.randn(count, 256, generator=torch.Generator().manual_seed(12)).bfloat16()
            for skew in (False, True):
                route = torch.arange(count * 2).reshape(count, 2) % 4
                if skew:
                    route.zero_()  # also test repeated choices for one token
                weights = torch.tensor([0.375, 0.625]).expand(count, 2)
                reference = reference_experts(x, route, weights, False)
                actual_experts = ep_experts(x, route, weights, False)
                partial_experts = tp_experts(x, route, weights, False)
                torch.testing.assert_close(actual_experts, reference, rtol=0.06, atol=0.003)
                torch.testing.assert_close(actual_experts, partial_experts, rtol=0.06, atol=0.003)
        del serial
        actual, after = run_tokens(ep, ids, [3, 1, 4, 1])
        whole, _ = run_tokens(ep, ids, [9])
        torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.03)
        torch.testing.assert_close(actual, whole, rtol=0.06, atol=0.03)
        torch.testing.assert_close(after.recurrent, before.recurrent, rtol=0.06, atol=0.006)
        torch.testing.assert_close(after.conv, before.conv, rtol=0.06, atol=0.03)
        # Only initialized token slots are compared, not allocator padding.
        torch.testing.assert_close(after.latent[:, :9], before.latent[:, :9], rtol=0.06, atol=0.03)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_tp4_ep4_same_checkpoint(ep_checkpoints, tmp_path, precision):
    mp.spawn(
        _model_worker,
        args=((tmp_path / "init").as_uri(), ep_checkpoints / precision),
        nprocs=4,
        join=True,
    )


def test_reject_hybrid_and_uneven_experts():
    with torch.device("meta"):
        with pytest.raises(ValueError, match="only EP"):
            Glm5FlashForCausalLM(GlmConfig(), 0, 4, ep_size=2)
        with pytest.raises(ValueError, match="expert count"):
            Glm5FlashForCausalLM(replace(GlmConfig(), n_routed_experts=6), 0, 4, ep_size=4)


@torch.inference_mode()
def _gpu_expert_worker(rank, init, directory):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=init, rank=rank, world_size=4, timeout=timedelta(seconds=90)
    )
    try:
        tp = _load(directory, rank, 4, 1, f"cuda:{rank}")
        ep = _load(directory, rank, 4, 4, f"cuda:{rank}")
        tp.set_fp8_backend("native")
        ep.set_fp8_backend("native")
        for count in (1, 7):
            x = torch.randn(count, 256, generator=torch.Generator().manual_seed(12)).to(
                device=f"cuda:{rank}", dtype=torch.bfloat16
            )
            for skew in (False, True):
                ids = (torch.arange(count * 2).reshape(count, 2) % 4).to(x.device)
                if skew:
                    ids.zero_()
                weights = torch.tensor([0.375, 0.625], device=x.device).expand(count, 2)
                actual = ep.model.layers[3].mlp.experts(x, ids, weights, True)
                expected = tp.model.layers[3].mlp.experts(x, ids, weights, True)
                torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.003)
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Four SM90+ GPUs required")
def test_gpu_fp8_ep_dispatch_and_experts(ep_checkpoints, tmp_path):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("Native FP8 requires SM90+")
    mp.spawn(
        _gpu_expert_worker,
        args=((tmp_path / "init").as_uri(), ep_checkpoints / "fp8"),
        nprocs=4,
        join=True,
    )
