from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import LlamaConfig


@lru_cache()
def _load_config(model_path: str) -> Any:
    import json
    from pathlib import Path

    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, PretrainedConfig

    path = Path(model_path) / "config.json"
    if not path.is_file():
        path = Path(hf_hub_download(model_path, "config.json"))
    raw = json.loads(path.read_text())
    architectures = set(raw.get("architectures", []))
    text = raw.get("text_config", raw)
    glm_types = {"glm5_next", "glm5_next_text", "glm5_flash_tiny"}
    if (
        raw.get("model_type") in glm_types
        or text.get("model_type") in glm_types
        or architectures
        & {"Glm5NextForConditionalGeneration", "Glm5NextForCausalLM", "Glm5FlashTinyForCausalLM"}
    ):
        # Explicit local schema; no dependency on a newer Transformers registry
        # and no execution of remote configuration code.
        class GlmHFConfig(PretrainedConfig):
            model_type = "glm5_next"

        raw["model_type"] = "glm5_next"
        return GlmHFConfig.from_dict(raw)
    if not raw.get("model_type"):
        for architecture, model_type in (
            ("LlamaForCausalLM", "llama"),
            ("Qwen3ForCausalLM", "qwen3"),
        ):
            if architecture in architectures:
                raw["model_type"] = model_type
                return AutoConfig.for_model(**raw)
    return AutoConfig.from_pretrained(model_path)


def cached_load_hf_config(model_path: str) -> LlamaConfig:
    # deep copy the config to avoid modifying the original config
    config = _load_config(model_path)
    return type(config)(**config.to_dict())
