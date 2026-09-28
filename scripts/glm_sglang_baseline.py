"""Independent SGLang baseline; run in the SGLang environment, not Mini's.

Loads the SAME safetensors fixture (never dummy), records full-vocabulary
teacher-forced log-probabilities and greedy outputs through the public API.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from glm_artifact import checkpoint_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--memory", type=float, default=0.65)
    parser.add_argument("--inputs-json", type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--mamba-cache-size", type=int)
    parser.add_argument("--trace-layers", action="store_true")
    args = parser.parse_args()
    for key, value in {
        "SGLANG_DISABLE_DSA_INDEXER_FUSION": "1",
        "SGLANG_DSA_FUSE_TOPK": "0",
        "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH": "1",
        "SGLANG_OPT_USE_TILELANG_MHC_PRE": "0",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
        "SGLANG_OPT_USE_TILELANG_MHC_POST": "0",
    }.items():
        os.environ.setdefault(key, value)
    path = Path(args.model).resolve()
    config = json.loads((path / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    prompts = (
        json.loads(args.inputs_json.read_text())
        if args.inputs_json
        else [list(range(2, 67)), list(range(2, 66)) + [100]]
    )
    limit = 480 if args.raw_output else 240
    if not prompts or any(
        not isinstance(prompt, list)
        or not 1 <= len(prompt) <= limit
        or any(type(token) is not int or not 0 <= token < vocab for token in prompt)
        for prompt in prompts
    ):
        raise ValueError(f"Expected nonempty token-ID prompts of at most {limit} tokens")
    identity = checkpoint_identity(path)
    if vocab > 4096 and not (args.inputs_json and args.raw_output):
        raise ValueError("Official baseline requires explicit --inputs-json and --raw-output")
    control = None
    if args.raw_output:
        args.raw_output = args.raw_output.resolve()
        args.raw_output.mkdir(parents=True, exist_ok=True)
        if any(args.raw_output.iterdir()):
            raise ValueError("Raw capture directory must be empty (avoid mixing separate runs)")
        control = args.raw_output / "capture.json"
        os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "sglang_logits_capture"
        os.environ["MINISGL_SGLANG_CAPTURE_CONTROL"] = str(control)
    import sglang as sgl

    # A shallow server-argument override leaves nested vision_config as a dict.
    # Deserialize through SGLang's normal config constructor instead. Only the
    # unused wrapper metadata changes; text_config and weight files are identical.
    wrapper = tempfile.TemporaryDirectory(prefix="glm-sglang-wrapper-")
    wrapper_path = Path(wrapper.name)
    wrapper_config = dict(config)
    wrapper_config.setdefault(
        "vision_config",
        {
            "hidden_size": 128,
            "num_heads": 8,
            "swiglu_limit": 10.0,
            "depth": 1,
            "intermediate_size": 256,
            "out_hidden_size": config["text_config"]["hidden_size"],
        },
    )
    (wrapper_path / "config.json").write_text(json.dumps(wrapper_config))
    for file in path.glob("*.safetensors*"):
        (wrapper_path / file.name).symlink_to(file)
    extra = {}
    if args.mamba_cache_size is not None:
        extra["max_mamba_cache_size"] = args.mamba_cache_size
    engine = sgl.Engine(
        model_path=str(wrapper_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        tp_size=args.tp,
        attention_backend="dsa",
        disable_overlap_schedule=True,
        dsa_prefill_backend="fa3",
        dsa_decode_backend="fa3",
        dsa_paged_mqa_logits_backend="torch",
        dsa_topk_backend="torch",
        kv_cache_dtype="bfloat16",
        page_size=64,
        mamba_radix_cache_strategy="extra_buffer",
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        mem_fraction_static=args.memory,
        context_length=512 if args.raw_output else 256,
        chunked_prefill_size=args.chunk_size or (512 if args.raw_output else 128),
        max_running_requests=4,
        max_total_tokens=1024,
        random_seed=0,
        log_level="warning",
        enable_multimodal=False,
        disable_shared_experts_fusion=True,
        model_loader_extra_config={"enable_multithread_load": False},
        **extra,
    )
    try:
        params = {"temperature": 0.0, "max_new_tokens": 4, "ignore_eos": True}
        if args.raw_output:
            import torch

            teacher, first, repeat = [], [], []
            for index, prompt in enumerate(prompts):
                engine.flush_cache()
                destination = args.raw_output / f"prompt-{index}"
                control.write_text(
                    json.dumps({"directory": str(destination), "trace_layers": args.trace_layers})
                )
                first.append(
                    engine.generate(
                        input_ids=prompt,
                        sampling_params=params,
                        return_logprob=True,
                        logprob_start_len=0,
                    )
                )
                control.unlink()
                shards = [
                    torch.load(p, weights_only=True) for p in sorted(destination.glob("*.pt"))
                ]
                if not shards:
                    raise RuntimeError("SGLang raw-logit instrumentation produced no tensors")
                logits = torch.cat(shards)
                assert logits.shape == (len(prompt), vocab), logits.shape
                assert torch.isfinite(logits).all()
                teacher.append(logits)
                repeat.append(engine.generate(input_ids=prompt, sampling_params=params))
            torch.save({"prompts": prompts, "logits": teacher}, args.raw_output / "teacher.pt")
        else:
            first = engine.generate(
                input_ids=prompts,
                sampling_params=params,
                return_logprob=True,
                logprob_start_len=0,
                token_ids_logprob=[list(range(vocab)) for _ in prompts],
            )
            repeat = engine.generate(input_ids=prompts, sampling_params=params)
        result = {
            "model": str(path),
            "checkpoint_identity": identity,
            "config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
            "prompts": prompts,
            "requested_chunk_size": args.chunk_size,
            "trace_layers": args.trace_layers,
            "first": first,
            "repeat": repeat,
            "scope": (
                "Raw full-vocabulary logits captured after SGLang TP gather"
                if args.raw_output
                else "Full-vocabulary normalized logits (log-softmax), not raw logits"
            ),
        }
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"output": args.output, "generations": [x["output_ids"] for x in first]}))
    finally:
        engine.shutdown()
        wrapper.cleanup()


if __name__ == "__main__":
    main()
