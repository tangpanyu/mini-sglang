"""GLM initialization and resource policy, kept outside the generic scheduler."""

import torch
from minisgl.engine.model_runner import ModelRunner
from minisgl.utils import torch_dtype

from .glm5_flash import Glm5FlashForCausalLM


class GlmModelRunner(ModelRunner):
    supports_cuda_graph = False
    supports_overlap = False

    def __init__(self, config, device):
        super().__init__(config, device)
        if config.dtype != torch.bfloat16:
            raise ValueError(
                "GLM serving requires BF16 activations; FP8 weight dtype comes from quantization_config"
            )
        if config.attention_backend not in ("auto", "reference", "native"):
            raise ValueError("GLM attention_backend must be auto, reference or native")
        if config.mamba_track_interval <= 0 or config.mamba_track_interval % 64:
            raise ValueError("GLM mamba_track_interval must be a positive multiple of 64")
        if config.max_forward_len < config.mamba_track_interval:
            raise ValueError("Prefill budget must cover a checkpoint interval")
        self.mamba_cache_size = (
            config.max_running_req + 32
            if config.max_mamba_cache_size is None
            else config.max_mamba_cache_size
        )
        self.checkpoint_capacity = self.mamba_cache_size - config.max_running_req
        if self.checkpoint_capacity < 1:
            raise ValueError("max_mamba_cache_size must exceed max_running_req for checkpoints")

    def load_model(self):
        from .glm_weight import load_glm_weights

        with torch.device("meta"), torch_dtype(self.dtype):
            model = Glm5FlashForCausalLM(
                self.model_config,
                ep_size=self.config.ep_size,
                ep_timeout=self.config.distributed_timeout,
            )
        backend = self.config.attention_backend
        model.backend = (
            ("native" if torch.cuda.get_device_capability(self.device)[0] >= 9 else "reference")
            if backend == "auto"
            else backend
        )
        if self.config.use_dummy_weight:
            model.initialize_dummy(self.device)
        else:
            load_glm_weights(model, self.config.model_path, self.device)
        return model

    def profile_max_num_token(self, old_free_memory, new_free_memory):
        from minisgl.kvcache.glm_pool import GlmPool

        c, config = self.model_config, self.config
        fixed = GlmPool.state_bytes(c, self.dtype, config.tp_info.size) * self.mamba_cache_size
        per_token = (
            len(c.dsa_layers)
            * (c.kv_lora_rank + c.index_head_dim / c.index_kpool)
            * self.dtype.itemsize
        )
        # EP may receive all routes on one rank. Account for expanded inputs,
        # FP32 return buffers and replicated output, not just balanced traffic.
        factor = (
            max(32, 8 * c.num_experts_per_tok + 4 * config.ep_size) if config.ep_size > 1 else 32
        )
        workspace = max(
            256 * 1024**2, config.max_forward_len * c.hidden_size * self.dtype.itemsize * factor
        )
        available = (
            new_free_memory - (1 - config.memory_ratio) * old_free_memory - fixed - workspace
        )
        pages = config.num_page_override
        if pages is None:
            pages = min(
                int(available / max(per_token, 1)), config.max_seq_len * config.max_running_req
            )
        if pages < 2 or pages * per_token > available:
            raise ValueError("Insufficient memory for GLM weights, state, cache and workspace")
        return pages

    def init_memory_pool(self, num_pages):
        from minisgl.kvcache.glm_pool import GlmPool

        return GlmPool(
            self.model_config,
            num_pages + 1,
            self.mamba_cache_size,
            self.device,
            self.dtype,
            self.config.tp_info.size,
        )

    def init_attention_backend(self, pool, page_table):
        from minisgl.attention.glm import GlmBackend

        return GlmBackend()

    def build_kv_cache(self, num_pages, pool):
        from minisgl.scheduler.mamba_radix_cache import MambaRadixCache

        return MambaRadixCache(
            self.device,
            num_pages,
            pool,
            self.config.mamba_track_interval,
            self.checkpoint_capacity,
            self.config.cache_type,
        )
