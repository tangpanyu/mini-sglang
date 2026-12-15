import json
from dataclasses import replace

import pytest
import torch
from minisgl.layers.fp8 import DTYPE, Fp8Config
from minisgl.models.glm5_flash import Glm5FlashForCausalLM, Linear
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import load_glm_weights, quantize_glm_fixture, weight_plan
from safetensors.torch import load_file, save_file

from .helpers import run_tokens

# Attention is mixed: DSA low-rank projections quantized; KDA projections stay BF16.
QUANT = Fp8Config(
    (
        "lm_head",
        "gate",
        "weights_proj",
        "kv_b_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "f_a_proj",
        "f_b_proj",
        "g_a_proj",
        "g_b_proj",
        "b_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.self_attn.o_proj",
        "model.layers.2.self_attn.o_proj",
        "wq_b",
        "wk",
    )
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.set_num_threads(1)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        c = GlmConfig(index_topk=64)
        model = Glm5FlashForCausalLM(c).initialize_dummy("cpu")
        with torch.no_grad():
            model.model.layers[3].mlp.gate.e_score_correction_bias.copy_(torch.arange(4))
        path = tmp_path_factory.mktemp("fp8")
        config = quantize_glm_fixture(model, path, QUANT)
        return path, config
    finally:
        torch.set_default_dtype(previous)


def load(path, config, rank=0, size=1, device="cpu"):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(config, rank, size)
    finally:
        torch.set_default_dtype(previous)
    load_glm_weights(model, path, device)
    return model


def test_config_roundtrip_and_model_storage(checkpoint):
    path, config = checkpoint
    assert GlmConfig.from_hf(json.loads((path / "config.json").read_text())) == config
    model = load(path, config)
    assert model.model.layers[3].mlp.experts.gate_up_proj.dtype == DTYPE
    assert model.model.layers[3].self_attn.q_a_proj.weight.dtype == DTYPE
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    assert model.model.layers[3].mlp.gate.weight.dtype == torch.float32
    assert model.model.layers[3].self_attn.kv_b_proj.weight.dtype == torch.bfloat16
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16


def test_mixed_bf16_row_projection_respects_native_selection():
    layer = Linear(128, 128, shard=1).bfloat16()
    layer.reduce_fp32 = True
    with torch.no_grad():
        layer.weight.fill_(1)
    x = torch.ones(1, 128, dtype=torch.bfloat16)
    layer.fp8_backend = "native"
    with pytest.raises(ValueError, match="SM90"):
        layer(x)
    layer.fp8_backend = "reference"
    torch.testing.assert_close(layer(x), torch.full_like(x, 128))


@pytest.mark.parametrize("size", [1, 2])
def test_weights_and_scales_tp_slices(checkpoint, size):
    path, config = checkpoint
    source = load_file(path / "model.safetensors")
    for rank in range(size):
        model = load(path, config, rank, size)
        for name, (tensor, axis) in weight_plan(model).items():
            expected = source[name] if axis is None else source[name].chunk(size, axis)[rank]
            if tensor.dtype == DTYPE:
                assert torch.equal(
                    tensor.view(torch.uint8), expected.contiguous().view(torch.uint8)
                )
            else:
                torch.testing.assert_close(tensor, expected.to(tensor.dtype), rtol=0, atol=0)


@torch.inference_mode()
def test_quantized_model_prefill_decode_and_states(checkpoint):
    path, config = checkpoint
    model = load(path, config)
    model.set_fp8_backend("reference")
    ids = torch.arange(9)
    whole, pool = run_tokens(model, ids, [9])
    split, other = run_tokens(model, ids, [3, 1, 4, 1])
    torch.testing.assert_close(whole, split, rtol=0.06, atol=0.03)
    torch.testing.assert_close(pool.recurrent[:, 0], other.recurrent[:, 0], rtol=0.06, atol=0.006)
    assert pool.latent.dtype == torch.bfloat16 and pool.recurrent.dtype == torch.float32
    assert torch.isfinite(whole).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="SM90+ FP8 Tensor Cores required",
)
@torch.inference_mode()
def test_gpu_quantized_model_matches_reference(checkpoint):
    path, config = checkpoint
    model = load(path, config, device="cuda")
    ids = torch.arange(9)
    # Keep attention identical to isolate FP8 projection and expert dispatch.
    model.set_fp8_backend("reference")
    expected, before = run_tokens(model, ids, [3, 1, 4, 1])
    model.set_fp8_backend("native")
    actual, after = run_tokens(model, ids, [3, 1, 4, 1])
    torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.03)
    torch.testing.assert_close(after.recurrent[:, 0], before.recurrent[:, 0], rtol=0.06, atol=0.006)
    torch.testing.assert_close(after.conv[:, 0], before.conv[:, 0], rtol=0.06, atol=0.03)


@pytest.mark.parametrize("damage", ["missing", "shape", "dtype", "weight_dtype"])
def test_bad_quantized_header_rejected_before_allocation(checkpoint, tmp_path, damage):
    path, config = checkpoint
    weights = load_file(path / "model.safetensors")
    name = "model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv"
    if damage == "missing":
        del weights[name]
    elif damage == "shape":
        weights[name] = weights[name][:-1]
    elif damage == "dtype":
        weights[name] = weights[name].bfloat16()
    else:
        name = name.replace("weight_scale_inv", "weight")
        weights[name] = weights[name].bfloat16()
    save_file(weights, tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = Glm5FlashForCausalLM(config)
    with pytest.raises(ValueError):
        load_glm_weights(model, tmp_path, "cpu")
    assert all(p.is_meta for p in model.parameters())


def test_reject_unaligned_tp_and_absorbed_fp8():
    c = replace(GlmConfig(), quantization=QUANT, moe_intermediate_size=128)
    with torch.device("meta"), pytest.raises(ValueError, match="align"):
        Glm5FlashForCausalLM(c, 0, 2)
    c = replace(GlmConfig(), quantization=Fp8Config(("gate", "weights_proj")))
    with torch.device("meta"), pytest.raises(ValueError, match="kv_b_proj"):
        Glm5FlashForCausalLM(c)


@torch.inference_mode()
def _tp_worker(rank, init, path, reference):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        config = GlmConfig.from_hf(json.loads((path / "config.json").read_text()))
        model = load(path, config, rank, 2)
        expected = torch.load(reference, weights_only=True)
        actual, pool = run_tokens(model, expected["ids"], [3, 1, 4, 1])
        torch.testing.assert_close(actual, expected["logits"], rtol=0.06, atol=0.03)
        heads = config.linear_num_heads // 2
        torch.testing.assert_close(
            pool.recurrent[:, 0],
            expected["recurrent"][:, rank * heads : (rank + 1) * heads],
            rtol=0.06,
            atol=0.006,
        )
    finally:
        dist.destroy_process_group()


@torch.inference_mode()
def test_same_checkpoint_tp1_tp2(checkpoint, tmp_path):
    import torch.multiprocessing as mp

    path, config = checkpoint
    ids = torch.arange(9)
    logits, pool = run_tokens(load(path, config), ids, [3, 1, 4, 1])
    reference = tmp_path / "reference.pt"
    torch.save({"ids": ids, "logits": logits, "recurrent": pool.recurrent[:, 0]}, reference)
    mp.spawn(
        _tp_worker, args=((tmp_path / "rendezvous").as_uri(), path, reference), nprocs=2, join=True
    )


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_scale_payload(checkpoint, tmp_path, value):
    path, config = checkpoint
    weights = load_file(path / "model.safetensors")
    name = "model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv"
    weights[name][0, 0] = value
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="finite and positive"):
        load(tmp_path, config)
