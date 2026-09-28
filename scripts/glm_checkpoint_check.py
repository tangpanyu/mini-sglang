"""Strict checkpoint load, teacher forcing, chunking and prefix reuse.

Use torchrun --nproc_per_node=8 for the official BF16 checkpoint. The same
entry accepts a saved tiny fixture and TP1 for inexpensive local validation.
This exports raw logits for an independent oracle; self-consistency alone is
not official model acceptance.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from glm_artifact import checkpoint_identity
from glm_tp_check import evaluate
from minisgl.core import SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.llm import LLM


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs-json", type=Path)
    parser.add_argument("--backend", choices=["reference", "native"], default="native")
    parser.add_argument("--trace-layers", action="store_true")
    args = parser.parse_args()
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Use an empty output directory to avoid mixing separate checkpoint runs")
    identity = checkpoint_identity(args.model)
    llm = LLM(
        args.model,
        tp_info=DistributedInfo(rank, size),
        attention_backend=args.backend,
        max_running_req=2,
        num_page_override=2048,
        max_seq_len_override=512,
        max_extend_tokens=64,
        cuda_graph_max_bs=0,
        use_pynccl=False,
        max_mamba_cache_size=6,
        distributed_timeout=180,
    )
    try:
        if args.inputs_json:
            prompts = json.loads(args.inputs_json.read_text())
        else:
            common = "推理服务会把多个请求组成批次，并复用已经计算的前缀。" * 8
            prompts = [
                llm.tokenizer.encode(common + suffix, add_special_tokens=False)
                for suffix in ("请解释前缀缓存。", "请解释写时复制。")
            ]
        if not prompts or any(not 1 <= len(p) <= 480 for p in prompts):
            raise ValueError("Corpus must contain nonempty token-ID prompts of at most 480 tokens")
        teacher, errors = [], []
        for prompt_index, prompt in enumerate(prompts):
            traces, handles = [], []
            if args.trace_layers and rank == 0:
                for layer_index, layer in enumerate(llm.engine.model.model.layers):
                    handles.append(
                        layer.register_forward_hook(
                            lambda _m, _a, out, index=layer_index: traces.append(
                                (index, out.cpu().clone())
                            )
                        )
                    )
            ids = torch.tensor(prompt)
            whole = evaluate(llm.engine.model, ids, [len(ids)], args.backend)
            first_trace = dict(traces)
            traces.clear()
            chunks = [64] * (len(ids) // 64) + ([len(ids) % 64] if len(ids) % 64 else [])
            chunked = evaluate(llm.engine.model, ids, chunks, args.backend)
            for handle in handles:
                handle.remove()
            teacher.append(whole["logits"])
            if rank == 0:
                # Save before asserting, so a failed first prompt still has a
                # numerical artifact. State tensors here contain rank 0 heads.
                torch.save(
                    {"whole": whole, "chunked": chunked}, args.output / f"prefill-{prompt_index}.pt"
                )
                torch.save(
                    {"prompts": prompts[: len(teacher)], "logits": teacher},
                    args.output / "teacher.pt",
                )
                if args.trace_layers:
                    layer_errors = []
                    for index, full in first_trace.items():
                        partial = torch.cat([out for layer_id, out in traces if layer_id == index])
                        error = (full.float() - partial.float()).abs()
                        layer_errors.append(
                            {
                                "layer": index,
                                "max_abs": float(error.max()),
                                "mean_abs": float(error.mean()),
                                "per_token_max": error.flatten(1).amax(-1).tolist(),
                            }
                        )
                    (args.output / f"layers-{prompt_index}.json").write_text(
                        json.dumps(layer_errors, indent=2) + "\n"
                    )
                (args.output / "progress.json").write_text(
                    json.dumps(
                        {
                            "status": "PREFILL_EVIDENCE_SAVED",
                            "prompt_index": prompt_index,
                            "state_rank": 0,
                            "tp": size,
                            "checkpoint_identity": identity,
                            "checks_complete": False,
                        },
                        indent=2,
                    )
                    + "\n"
                )
            if size > 1:
                torch.distributed.barrier()  # rank 0 artifacts precede any rank's assertion.
            for key in ("logits", "recurrent", "conv", "index"):
                torch.testing.assert_close(whole[key], chunked[key], rtol=0.06, atol=0.03)
            errors.append(float((whole["logits"] - chunked["logits"]).abs().max()))
        params = SamplingParams(max_tokens=4, ignore_eos=True)
        first = llm.generate(prompts, params)
        initial_hits = list(llm.cache_manager.hits)
        repeat = llm.generate(prompts, params)
        assert first == repeat, "Prefix reuse changed greedy generation"
        assert all(len(item["token_ids"]) == 4 for item in first)
        llm.cache_manager.check_integrity()
        assert not llm.cache_manager.active and llm.table_manager.available_size == 2
        if rank == 0:
            torch.save({"prompts": prompts, "logits": teacher}, args.output / "teacher.pt")
            report = {
                "status": "SELF_CONSISTENCY_PASS",
                "independent_baseline": "NOT_COMPARED",
                "tp": size,
                "backend": args.backend,
                "model": args.model,
                "checkpoint_identity": identity,
                "config_sha256": hashlib.sha256(
                    Path(args.model, "config.json").read_bytes()
                ).hexdigest(),
                "prompt_lengths": list(map(len, prompts)),
                "max_chunk_logit_errors": errors,
                "first": first,
                "repeat": repeat,
                "initial_hits": initial_hits,
                "repeat_hits": llm.cache_manager.hits[len(initial_hits) :],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
            (args.output / "report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            )
            print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
