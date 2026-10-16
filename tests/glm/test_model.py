import pytest
import torch
from minisgl.models.config import ModelConfig
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import load_glm_weights, save_glm_fixture
from minisgl.utils.hf import cached_load_hf_config

from .helpers import run_tokens, small_config


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return Glm5FlashForCausalLM(small_config()).initialize_dummy("cpu").eval()


@pytest.mark.parametrize("length", [1, 3, 4, 5, 63, 64, 65, 127, 128, 129])
def test_reference_chunk_decode_equivalence(model, length):
    ids = torch.arange(length) % model.config.vocab_size
    whole, pool = run_tokens(model, ids, [length])
    steps, other = run_tokens(model, ids, [1] * length)
    torch.testing.assert_close(whole, steps, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(pool.recurrent[:, 0], other.recurrent[:, 0], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(pool.conv[:, 0], other.conv[:, 0], rtol=2e-4, atol=2e-5)
    count = length // 4
    torch.testing.assert_close(
        pool.index_keys[:, :count], other.index_keys[:, :count], rtol=2e-4, atol=2e-5
    )


def test_fixture_strict_loader(model, tmp_path):
    save_glm_fixture(model, tmp_path)
    c = ModelConfig.from_hf(cached_load_hf_config(str(tmp_path)))
    assert isinstance(c, GlmConfig) and c == model.config
    with torch.device("meta"):
        loaded = Glm5FlashForCausalLM(c)
    load_glm_weights(loaded, tmp_path, "cpu")
    for name, param in model.named_parameters():
        torch.testing.assert_close(param, dict(loaded.named_parameters())[name], rtol=0, atol=0)
    from safetensors.torch import save_file

    save_file({"unexpected": torch.ones(1)}, str(tmp_path / "extra.safetensors"))
    with pytest.raises(ValueError, match="unexpected"):
        load_glm_weights(loaded, tmp_path, "cpu")


def test_reject_incomplete_fp8_config():
    with pytest.raises(ValueError, match="Unsupported FP8"):
        GlmConfig.from_hf({"quantization_config": {"quant_method": "fp8"}})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_reference_cuda():
    with torch.device("meta"), torch.autocast("cuda", enabled=False):
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = Glm5FlashForCausalLM(small_config())
        finally:
            torch.set_default_dtype(previous)
    model.initialize_dummy("cuda")
    ids = torch.arange(65) % model.config.vocab_size
    a, _ = run_tokens(model, ids, [65])
    b, _ = run_tokens(model, ids, [3, 1, 1, 58, 1, 1])
    torch.testing.assert_close(a, b, rtol=0.03, atol=0.01)
