"""Model-owned initialization; Engine owns execution and communication.

Names follow SGLang's ModelRunner, without its platform/configurator hierarchy.
The default implementation serves Mini's ordinary token-KV models.
"""

import torch
from minisgl.attention import create_attention_backend
from minisgl.kvcache import create_kvcache
from minisgl.models import create_model, load_hf_weight
from minisgl.utils import divide_even, torch_dtype


class ModelRunner:
    supports_cuda_graph = True
    supports_overlap = True

    def __init__(self, config, device):
        self.config, self.device = config, device
        self.model_config, self.dtype = config.model_config, config.dtype

    def load_model(self):
        with torch.device("meta"), torch_dtype(self.dtype):
            model = create_model(self.config.model_path, self.model_config)
        if self.config.use_dummy_weight:
            weights = {
                k: torch.randn_like(v, device=self.device) for k, v in model.state_dict().items()
            }
        else:
            weights = {
                k: v.to(self.dtype)
                for k, v in load_hf_weight(self.config.model_path, self.device).items()
            }
        model.load_state_dict(weights)
        return model

    def profile_max_num_token(self, old_free_memory, new_free_memory):
        c, config = self.model_config, self.config
        cache_per_page = (
            2
            * c.head_dim
            * divide_even(c.num_kv_heads, config.tp_info.size)
            * config.page_size
            * self.dtype.itemsize
            * c.num_layers
        )
        pages = config.num_page_override
        if pages is None:
            model_memory = old_free_memory - new_free_memory
            available = int(config.memory_ratio * old_free_memory) - model_memory
            pages = available // cache_per_page
        if pages <= 1:
            raise ValueError("Not enough memory for KV cache, try reducing --num-tokens")
        return pages

    def init_memory_pool(self, num_pages):
        return create_kvcache(
            num_layers=self.model_config.num_layers,
            num_kv_heads=self.model_config.num_kv_heads,
            num_pages=num_pages + 1,
            head_dim=self.model_config.head_dim,
            device=self.device,
            dtype=self.dtype,
        )

    def init_attention_backend(self, pool, page_table):
        return create_attention_backend(
            self.model_config, pool, self.config.attention_backend, page_table
        )

    def build_kv_cache(self, num_pages, pool):
        from minisgl.scheduler.cache import CacheManager

        return CacheManager(self.device, num_pages, self.config.cache_type)
