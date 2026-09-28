import json

import pytest
from minisgl.models.config import ModelConfig
from minisgl.models.glm_config import GlmConfig
from minisgl.utils.hf import cached_load_hf_config


@pytest.mark.parametrize(
    "field", ["num_hidden_layers", "hidden_size", "layer_types", "linear_attn_config"]
)
def test_missing_hf_field_does_not_fall_back_to_tiny(field):
    raw = GlmConfig().to_hf_dict()
    del raw["text_config"][field]
    with pytest.raises(ValueError, match="Missing GLM"):
        GlmConfig.from_hf(raw)


@pytest.mark.parametrize(
    "field,value",
    [("attention_bias", True), ("mla_use_nope", False), ("hidden_act", "gelu"), ("topk_group", 2)],
)
def test_reject_unimplemented_equations(field, value):
    raw = GlmConfig().to_hf_dict()
    raw["text_config"][field] = value
    with pytest.raises(ValueError, match="Unsupported GLM"):
        GlmConfig.from_hf(raw)


@pytest.mark.parametrize(
    "model_type,architecture",
    [
        ("glm5_next", "Glm5NextForConditionalGeneration"),
        ("llama", "LlamaForCausalLM"),
        ("qwen3", "Qwen3ForCausalLM"),
    ],
)
def test_architecture_registration_without_path_keywords(tmp_path, model_type, architecture):
    raw = (
        GlmConfig().to_hf_dict()
        if model_type == "glm5_next"
        else {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "vocab_size": 64,
        }
    )
    raw.pop("model_type", None)
    if "text_config" in raw:
        raw["text_config"].pop("model_type", None)
    raw["architectures"] = [architecture]
    (tmp_path / "config.json").write_text(json.dumps(raw))
    assert ModelConfig.from_hf(cached_load_hf_config(str(tmp_path))).model_type == model_type


def test_transformers5_rope_parameters_keep_llama3_scaling():
    from transformers import LlamaConfig

    hf = LlamaConfig(
        rope_theta=500000.0,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    )
    c = ModelConfig.from_hf(hf)
    assert c.rotary_config.base == 500000.0
    assert c.rotary_config.scaling["rope_type"] == "llama3"
    assert c.rotary_config.scaling["factor"] == 8.0


def test_transformers5_default_rope_has_no_scaling():
    from transformers import Qwen3Config

    c = ModelConfig.from_hf(Qwen3Config(rope_theta=1000000.0))
    assert c.rotary_config.base == 1000000.0
    assert c.rotary_config.scaling is None
