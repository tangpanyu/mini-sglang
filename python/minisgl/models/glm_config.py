"""Text-only GLM-5.3-Flash configuration shared by tiny and full checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from minisgl.layers.fp8 import Fp8Config


@dataclass(frozen=True)
class GlmConfig:
    model_type: str = "glm5_next"
    vocab_size: int = 512
    hidden_size: int = 256
    num_layers: int = 4
    num_qo_heads: int = 8
    q_lora_rank: int = 64
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    qk_rope_head_dim: int = 0
    v_head_dim: int = 256
    linear_num_heads: int = 8
    linear_head_dim: int = 128
    short_conv_kernel_size: int = 4
    linear_lower_bound: float = -5.0
    intermediate_size: int = 512
    moe_intermediate_size: int = 256
    n_routed_experts: int = 4
    n_shared_experts: int = 1
    num_experts_per_tok: int = 2
    routed_scaling_factor: float = 2.5
    first_k_dense_replace: int = 3
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-5
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    index_n_heads: int = 8
    index_head_dim: int = 128
    index_topk: int = 8
    index_kpool: int = 4
    max_position_embeddings: int = 8192
    layer_types: tuple[str, ...] = ()
    mlp_layer_types: tuple[str, ...] = ()
    tie_word_embeddings: bool = False
    quantization: Fp8Config | None = None

    def __post_init__(self):
        if not self.layer_types:
            object.__setattr__(
                self,
                "layer_types",
                tuple(
                    "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention"
                    for i in range(self.num_layers)
                ),
            )
        if not self.mlp_layer_types:
            object.__setattr__(
                self,
                "mlp_layer_types",
                tuple(
                    "dense" if i < self.first_k_dense_replace else "sparse"
                    for i in range(self.num_layers)
                ),
            )
        if len(self.layer_types) != self.num_layers or len(self.mlp_layer_types) != self.num_layers:
            raise ValueError("Layer schedules must contain num_hidden_layers entries")
        if set(self.layer_types) - {"linear_attention", "deepseek_sparse_attention"}:
            raise ValueError("Unsupported GLM attention schedule")
        if set(self.mlp_layer_types) - {"dense", "sparse"}:
            raise ValueError("Unsupported GLM MLP schedule")
        if self.qk_rope_head_dim != 0 or self.hc_mult != 4 or self.index_kpool != 4:
            raise ValueError("GLM adapter requires NoPE, hc_mult=4 and index_kpool=4")
        if self.index_topk < 4 or self.index_topk % 4:
            raise ValueError("index_topk must be a positive multiple of index_kpool")
        if self.index_head_dim <= 0 or self.index_head_dim & (self.index_head_dim - 1):
            raise ValueError("Hadamard index_head_dim must be a positive power of two")
        if self.short_conv_kernel_size < 2:
            raise ValueError("short_conv_kernel_size must be at least two")
        if self.tie_word_embeddings:
            raise ValueError("Tied GLM embeddings are not supported")
        if not 0 < self.num_experts_per_tok <= self.n_routed_experts:
            raise ValueError("Invalid expert top-k")

    @property
    def kda_layers(self):
        return tuple(i for i, t in enumerate(self.layer_types) if t == "linear_attention")

    @property
    def dsa_layers(self):
        return tuple(i for i, t in enumerate(self.layer_types) if t == "deepseek_sparse_attention")

    @classmethod
    def from_hf(cls, config):
        raw = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        text = raw.get("text_config", raw)
        raw_quant = raw.get("quantization_config") or text.get("quantization_config")
        quantization = Fp8Config.from_hf(raw_quant) if raw_quant else None
        for key, expected in (
            ("scoring_func", "sigmoid"),
            ("n_group", 1),
            ("norm_topk_prob", True),
            ("index_kpool_always_select_tail", True),
            ("index_kpool_compress", True),
            ("mhc", True),
            ("mla_use_nope", True),
            ("attention_bias", False),
            ("hidden_act", "silu"),
            ("topk_group", 1),
        ):
            if text.get(key, expected) != expected:
                raise ValueError(f"Unsupported GLM setting: {key}={text[key]}")
        names = {f.name for f in fields(cls)}
        # HF ingestion must never quietly become the default random tiny shape
        # because a required production field was absent. Direct GlmConfig()
        # remains the explicit way to construct a tiny configuration.
        required = (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "layer_types",
            "linear_attn_config",
            "q_lora_rank",
            "kv_lora_rank",
        )
        missing = [key for key in required if key not in text]
        if missing:
            raise ValueError(f"Missing GLM configuration fields: {missing}")
        linear = text["linear_attn_config"]
        if {"num_heads", "head_dim", "short_conv_kernel_size", "gate_lower_bound"} - linear.keys():
            raise ValueError("Incomplete linear_attn_config")
        args = {
            k: v for k, v in text.items() if k in names and k not in ("model_type", "quantization")
        }
        args["quantization"] = quantization
        args["num_layers"] = text.get("num_hidden_layers", text.get("num_layers", 4))
        args["num_qo_heads"] = text.get("num_attention_heads", text.get("num_qo_heads", 8))
        for source, target in (
            ("num_heads", "linear_num_heads"),
            ("head_dim", "linear_head_dim"),
            ("gate_lower_bound", "linear_lower_bound"),
            ("short_conv_kernel_size", "short_conv_kernel_size"),
        ):
            if source in linear:
                args[target] = linear[source]
        for key in ("layer_types", "mlp_layer_types"):
            if key in args:
                args[key] = tuple(args[key])
        return cls(**args)

    def to_hf_dict(self):
        text = asdict(self)
        text.pop("quantization")
        text["model_type"] = "glm5_next_text"
        text["num_hidden_layers"] = text.pop("num_layers")
        text["num_attention_heads"] = text.pop("num_qo_heads")
        text["linear_attn_config"] = {
            "num_heads": self.linear_num_heads,
            "head_dim": self.linear_head_dim,
            "gate_lower_bound": self.linear_lower_bound,
            "short_conv_kernel_size": self.short_conv_kernel_size,
            "kda_layers": list(self.kda_layers),
            "full_attn_layers": list(self.dsa_layers),
        }
        text.update(
            dtype="bfloat16",
            torch_dtype="bfloat16",
            eos_token_id=[0],
            mla_use_nope=True,
            mhc=True,
            n_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            moe_router_dtype="float32",
            index_kpool_compress=True,
            index_kpool_always_select_tail=True,
        )
        result = {
            "model_type": "glm5_next",
            "architectures": ["Glm5NextForConditionalGeneration"],
            "text_config": text,
            "torch_dtype": "bfloat16",
        }
        if self.quantization is not None:
            result["quantization_config"] = self.quantization.to_hf_dict()
        return result
