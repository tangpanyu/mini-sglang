"""Debug a complete tiny FP8 GLM: checkpoint loading, prefill, decode and prefix reuse.

The first run creates a random four-layer fixture in artifacts/glm/tiny-fp8-debug.
Later runs reuse it. This is a CUDA/TP1 learning entry, not an official-model check.
"""

import argparse
import json
from pathlib import Path

import torch
from minisgl.core import SamplingParams
from minisgl.layers.fp8 import DTYPE, Fp8Config
from minisgl.llm import LLM
from minisgl.models.glm5_flash import Glm5FlashForCausalLM, Linear
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import quantize_glm_fixture
from minisgl.utils.arch import resolve_sm90_backend


@torch.inference_mode()
def prepare_fixture(directory):
    if directory.exists():
        # Reuse complete fixtures; never silently overwrite an existing directory.
        config = GlmConfig.from_hf(json.loads((directory / "config.json").read_text()))
        if config.quantization is None or config.num_layers != 4 or config.hidden_size != 256:
            raise ValueError("Expected a four-layer, hidden_size=256 tiny FP8 checkpoint")
        if not (directory / "model.safetensors").is_file():
            raise ValueError("Incomplete fixture: model.safetensors is missing")
        print(f"Reusing tiny FP8 fixture: {directory}", flush=True)
        return

    print(f"Creating random tiny FP8 fixture: {directory}", flush=True)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(GlmConfig(index_topk=64), 0, 1)
        model.initialize_dummy("cpu", seed=0)
        for name, parameter in model.named_parameters():
            if name.endswith("e_score_correction_bias"):
                parameter.copy_(torch.arange(len(parameter)))
        # KDA stays BF16. Dense/shared MLP, routed experts and DSA low-rank
        # projections use FP8, matching the existing mixed-fixture test coverage.
        quantization = Fp8Config(
            (
                "lm_head",
                "gate",
                "weights_proj",
                "kv_b_proj",
                "wq_b",
                "wk",
                "model.layers.0.self_attn",
                "model.layers.1.self_attn",
                "model.layers.2.self_attn",
            )
        )
        quantize_glm_fixture(model, directory, quantization)
    finally:
        torch.set_default_dtype(previous)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/glm/tiny-fp8-debug"))
    parser.add_argument("--fp8-backend", choices=["reference", "native"], default="native")
    parser.add_argument("--attention-backend", choices=["reference", "native"], default="native")
    parser.add_argument("--cache", choices=["radix", "naive"], default="radix")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The complete serving path requires CUDA; fp8_debug.py supports CPU Linear")
    try:
        for backend in (args.fp8_backend, args.attention_backend):
            resolve_sm90_backend(backend, torch.device("cuda"))
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    prepare_fixture(args.model_dir)

    # 断点 1：F11 进入构造/加载，追 _configure_fp8 -> enable_fp8、load_glm_weights。
    # 不启动 API server；offline LLM 的 scheduler/engine 在当前进程运行。
    llm = LLM(
        str(args.model_dir),
        attention_backend=args.attention_backend,
        cache_type=args.cache,
        max_running_req=2,
        num_page_override=256,
        max_seq_len_override=256,
        max_extend_tokens=64,
        cuda_graph_max_bs=0,
        use_pynccl=False,
        max_mamba_cache_size=6,
    )
    try:
        model = llm.engine.model
        model.set_fp8_backend(args.fp8_backend)
        fp8_layers = [
            name for name, mod in model.named_modules() if isinstance(mod, Linear) and mod.is_fp8
        ]
        fp8_parameters = sum(p.dtype == DTYPE for p in model.parameters())
        assert fp8_layers and fp8_parameters
        print(
            f"Loaded: {fp8_parameters} FP8 parameters; FP8 Linear layers: {fp8_layers}", flush=True
        )

        forward_shapes = []
        original_forward = model.forward

        def traced_forward():
            # 断点 2：F11 进入模型 forward；返回后可直接查看 logits。
            logits = original_forward()
            assert torch.isfinite(logits).all(), "Nonfinite logits"
            forward_shapes.append(list(logits.shape))
            return logits

        model.forward = traced_forward
        # 65-token prompt 被拆成 64+1；再生成 3 个 token，经过 prefill 和 decode。
        # tiny tokenizer 只认识 t2、t3 等合成词；随机模型输出不具有语言意义。
        prompt = " ".join(f"t{i}" for i in range(2, 67))
        params = SamplingParams(max_tokens=3, ignore_eos=True)
        print("Generating: 65-token prompt, 3 new tokens", flush=True)
        # 断点 3：F11 进入完整 scheduler -> engine -> model -> sampler 链。
        first = llm.generate([prompt], params)
        first_shapes = list(forward_shapes)
        forward_shapes.clear()
        hit_offset = len(llm.cache_manager.hits)
        second = llm.generate([prompt], params)
        repeat_hits = llm.cache_manager.hits[hit_offset:]
        assert first[0]["token_ids"] == second[0]["token_ids"], "Repeated generation changed"
        assert len(first[0]["token_ids"]) == 3
        if args.cache == "radix":
            assert max(repeat_hits, default=0) >= 64, repeat_hits
        else:
            assert not any(repeat_hits), repeat_hits
        llm.cache_manager.check_integrity()
        assert not llm.cache_manager.active
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "scope": "random tiny FP8, TP1",
                    "gpu": torch.cuda.get_device_name(),
                    "attention_backend": model.backend,
                    "fp8_backend": args.fp8_backend,
                    "cache": args.cache,
                    "fp8_parameter_count": fp8_parameters,
                    "first": first,
                    "second": second,
                    "repeat_hits": repeat_hits,
                    "first_forward_shapes": first_shapes,
                    "repeat_forward_shapes": forward_shapes,
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
