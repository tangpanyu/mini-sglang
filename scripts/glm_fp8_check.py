"""FP8 checkpoint functional smoke with separate, explicitly reported numerical checks.

Run with torchrun for TP. This does not claim independent SGLang parity.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from glm_tp_check import evaluate
from minisgl.core import SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.llm import LLM


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=65)
    parser.add_argument("--ep-size", type=int, default=1)
    args = parser.parse_args()
    if not 65 <= args.tokens <= 128:
        raise ValueError("Use 65..128 prompt tokens to exercise a prefix checkpoint")
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    started = time.monotonic()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise ValueError("Use a fresh output directory")
    llm = LLM(
        args.model,
        tp_info=DistributedInfo(rank, size),
        ep_size=args.ep_size,
        attention_backend="native",
        max_running_req=2,
        num_page_override=256,
        max_seq_len_override=256,
        max_extend_tokens=64,
        cuda_graph_max_bs=0,
        use_pynccl=False,
        max_mamba_cache_size=6,
        distributed_timeout=180,
    )
    try:
        model = llm.engine.model
        if model.config.quantization is None:
            raise ValueError("This check requires an FP8 checkpoint")
        model.set_fp8_backend("native")
        report = {
            "status": "LOADED",
            "model": args.model,
            "tp": size,
            "ep": args.ep_size,
            "gpu": torch.cuda.get_device_name(),
            "fp8_backend": "native",
            "attention_backend": "native",
            "activation_dtype": str(llm.engine.model.model.embed_tokens.weight.dtype),
            "parameter_bytes_per_rank": sum(
                p.numel() * p.element_size() for p in model.parameters()
            ),
            "fp8_parameter_count": sum(p.dtype == torch.float8_e4m3fn for p in model.parameters()),
            "independent_sglang_parity": "NOT_RUN",
        }

        def save():
            if rank == 0:
                report["elapsed_seconds"] = time.monotonic() - started
                (args.output / "report.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n"
                )
                print(json.dumps(report, ensure_ascii=False), flush=True)

        save()
        text = "请简要解释推理服务中的前缀缓存和写时复制。" * 12
        ids = llm.tokenizer.encode(text, add_special_tokens=False)[: args.tokens]
        assert len(ids) == args.tokens
        tensor_ids = torch.tensor(ids)
        whole = evaluate(model, tensor_ids, [len(ids)], "native")
        report["status"] = "WHOLE_PREFILL_COMPLETED"
        save()
        chunks = [64] * (len(ids) // 64) + ([len(ids) % 64] if len(ids) % 64 else [])
        partial = evaluate(model, tensor_ids, chunks, "native")
        metrics = {}
        for name in whole:
            a, b = whole[name], partial[name]
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            assert finite, f"Nonfinite {name}"
            metrics[name] = {
                "finite": finite,
                "max_abs": float((a - b).abs().max()) if a.numel() else 0.0,
                "allclose": torch.allclose(a, b, rtol=0.06, atol=0.03),
                "rtol": 0.06,
                "atol": 0.03,
            }
        report["whole_chunk"] = metrics
        report["whole_chunk_pass"] = all(m["allclose"] for m in metrics.values())
        report["status"] = "PREFILL_CHECKED"
        if rank == 0:
            torch.save({"ids": ids, "whole": whole, "chunked": partial}, args.output / "prefill.pt")
        save()
        params = SamplingParams(max_tokens=2, ignore_eos=True)
        first = llm.generate([ids], params)
        hit_offset = len(llm.cache_manager.hits)
        second = llm.generate([ids], params)
        assert first == second, "Repeated prefix changed generation"
        assert len(first[0]["token_ids"]) == 2
        hits = llm.cache_manager.hits[hit_offset:]
        assert max(hits, default=0) >= 64, "No prefix checkpoint reused"
        llm.cache_manager.check_integrity()
        assert not llm.cache_manager.active
        report.update(
            status="FUNCTIONAL_PASS"
            if report["whole_chunk_pass"]
            else "FUNCTIONAL_PASS_NUMERICS_FAIL",
            generated=first,
            repeat_hits=hits,
            prefix_reuse_pass=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        save()
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
