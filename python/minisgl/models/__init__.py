from __future__ import annotations

from .base import BaseLLMModel
from .config import ModelConfig, RotaryConfig
from .weight import load_hf_weight


def create_model_runner(config, device):
    if config.model_config.model_type == "glm5_next":
        from .glm_runtime import GlmModelRunner

        return GlmModelRunner(config, device)
    if config.model_config.model_type in ("llama", "qwen3"):
        from minisgl.engine.model_runner import ModelRunner

        return ModelRunner(config, device)
    raise ValueError(f"Unsupported model type: {config.model_config.model_type}")


def create_model(model_path: str, model_config: ModelConfig) -> BaseLLMModel:
    model_name = model_config.model_type
    if model_name == "glm5_next":
        from .glm5_flash import Glm5FlashForCausalLM

        return Glm5FlashForCausalLM(model_config)
    if model_name == "llama":
        from .llama import LlamaForCausalLM

        return LlamaForCausalLM(model_config)
    elif model_name == "qwen3":
        from .qwen3 import Qwen3ForCausalLM

        return Qwen3ForCausalLM(model_config)
    else:
        raise ValueError(f"Unsupported model: {model_path}")


__all__ = ["BaseLLMModel", "load_hf_weight", "create_model", "ModelConfig", "RotaryConfig"]
