"""One TP4 / TP4+EP4 worker: numerical gate, then offline generation throughput.

Invoked by glm_parallel_compare.py, never a cloud launcher. Uses fresh processes
for each layout so TP globals and cache ownership cannot leak between runs.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from glm_latency import TokenTrace, latency_summary
from glm_tp_check import evaluate
from minisgl.core import SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.llm import LLM


def compare_tensors(actual, expected):
    metrics = {}
    for name in actual:
        a, b = actual[name], expected[name]
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        # Preserve the pre-existing full-model smoke criterion, not a new
        # looser threshold chosen to obtain performance numbers.
        metrics[name] = {
            "finite": finite,
            "max_abs": float((a - b).abs().max()) if a.numel() else 0.0,
            "allclose": finite and torch.allclose(a, b, rtol=0.06, atol=0.03),
            "rtol": 0.06,
            "atol": 0.03,
        }
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ep-size", required=True, type=int, choices=[1, 4])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--input-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--diagnostic-throughput",
        action="store_true",
        help="Record timings despite finite numerical mismatches; never claim acceptance",
    )
    args = parser.parse_args()
    rank, size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if size != 4 or min(args.input_tokens, args.output_tokens, args.repeats, *args.concurrency) < 1:
        raise ValueError("Requires four ranks and positive workload dimensions")
    if (args.ep_size == 4) != (args.reference is not None):
        raise ValueError("EP4 requires the same-run TP4 reference")
    started = time.monotonic()
    report = {
        "status": "INITIALIZING",
        "tp": size,
        "ep": args.ep_size,
        "model": str(args.model),
        "workload": {
            "input_tokens": args.input_tokens,
            "output_tokens": args.output_tokens,
            "concurrency": args.concurrency,
            "repeats": args.repeats,
            "warmups_per_concurrency": 1,
            "cache": "naive",
        },
        "measurement": "offline generate wall time including prefill, decode and detokenization",
        "latency_scope": {
            "start": "all requests submitted together immediately before LLM.generate",
            "end": "rank0 scheduler token delivery after required device-to-host copy",
            "ttft": "first token delivery minus submission, includes scheduler waiting",
            "e2e": "last token delivery minus submission; excludes final text decoding",
            "tpot": "(last-first)/(output_tokens-1); undefined for one output token",
            "itl": "adjacent token deliveries; includes scheduling stalls",
            "quantiles": "linear interpolation at (n-1)*q; small diagnostic sample",
            "excluded": "HTTP, network, client queue, input text tokenization",
        },
        "independent_sglang_parity": "NOT_RUN",
        "diagnostic_throughput": args.diagnostic_throughput,
        "cases": [],
    }

    def save():
        if rank == 0:
            report["elapsed_seconds"] = time.monotonic() - started
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "stage": report["status"],
                        "ep": args.ep_size,
                        "elapsed_seconds": report["elapsed_seconds"],
                        "completed_cases": len(report["cases"]),
                    }
                ),
                flush=True,
            )

    args.output.mkdir(parents=True, exist_ok=True)
    save()
    batch = max(args.concurrency)
    length = max(128, args.input_tokens + args.output_tokens + 64)
    llm = LLM(
        str(args.model),
        tp_info=DistributedInfo(rank, size),
        ep_size=args.ep_size,
        attention_backend="native",
        max_running_req=batch,
        num_page_override=(batch + 1) * length,
        max_seq_len_override=length,
        max_extend_tokens=64,
        cuda_graph_max_bs=0,
        use_pynccl=False,
        max_mamba_cache_size=batch + 4,
        distributed_timeout=90,
        cache_type="naive",
    )
    try:
        model = llm.engine.model
        if model.config.quantization is None:
            raise ValueError("Comparison is scoped to an FP8 checkpoint")
        model.set_fp8_backend("native")
        report.update(
            status="LOADED",
            load_seconds=time.monotonic() - started,
            gpu=torch.cuda.get_device_name(),
            parameter_bytes_per_rank=sum(p.numel() * p.element_size() for p in model.parameters()),
            versions={
                p: importlib.metadata.version(p) for p in ("torch", "triton", "transformers")
            },
            backend={
                "attention": "native",
                "fp8": "native",
                "tp": "torch/NCCL",
                "ep": "torch/NCCL variable all_to_all_single",
            },
            checkpoint_config_sha256=hashlib.sha256(
                (args.model / "config.json").read_bytes()
            ).hexdigest(),
        )
        save()
        ids = torch.randint(
            3, model.config.vocab_size, (65,), generator=torch.Generator().manual_seed(17)
        )
        whole = evaluate(model, ids, [65], "native")
        split = evaluate(model, ids, [64, 1], "native")
        report["whole_chunk"] = compare_tensors(whole, split)
        torch.save(
            {"ids": ids, "whole": whole, "split": split}, args.output / f"check-rank{rank}.pt"
        )
        passed = all(m["allclose"] for m in report["whole_chunk"].values())
        if args.reference is not None:
            reference = torch.load(args.reference / f"check-rank{rank}.pt", weights_only=True)
            if not torch.equal(ids, reference["ids"]):
                raise ValueError("Reference input mismatch")
            report["tp_ep_whole"] = compare_tensors(whole, reference["whole"])
            report["tp_ep_chunked"] = compare_tensors(split, reference["split"])
            passed &= all(
                m["allclose"]
                for key in ("tp_ep_whole", "tp_ep_chunked")
                for m in report[key].values()
            )
        # Per-rank state checks matter; do not accept rank 0 alone.
        (args.output / f"checks-rank{rank}.json").write_text(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k in ("whole_chunk", "tp_ep_whole", "tp_ep_chunked")
                },
                indent=2,
            )
            + "\n"
        )
        check_keys = ("whole_chunk", "tp_ep_whole", "tp_ep_chunked")
        finite = all(
            m["finite"] for key in check_keys if key in report for m in report[key].values()
        )
        flag = torch.tensor([int(passed), int(finite)], device="cuda", dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        report["all_ranks_numerics_pass"], report["all_ranks_finite"] = map(bool, flag.tolist())
        if not report["all_ranks_finite"] or (
            not report["all_ranks_numerics_pass"] and not args.diagnostic_throughput
        ):
            report["status"] = "NUMERICS_FAILED_NO_BENCHMARK"
            save()
            return 2
        del whole, split
        report["status"] = (
            "CHECKS_PASSED" if report["all_ranks_numerics_pass"] else "DIAGNOSTIC_ONLY"
        )
        save()
        params = SamplingParams(max_tokens=args.output_tokens, ignore_eos=True, temperature=0.0)
        for concurrency in args.concurrency:
            prompts = torch.randint(
                3,
                model.config.vocab_size,
                (concurrency, args.input_tokens),
                generator=torch.Generator().manual_seed(71),
            ).tolist()
            warm_started = time.monotonic()
            llm.generate(prompts, params)
            torch.cuda.synchronize()
            warm_seconds = time.monotonic() - warm_started
            durations, generated, traces = [], [], []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(args.repeats):
                dist.barrier()
                torch.cuda.synchronize()
                trace = TokenTrace(concurrency)
                original_send = llm.send_result

                def timed_send(reply):
                    trace.receive(reply)
                    original_send(reply)

                llm.send_result = timed_send
                tick = time.monotonic()
                try:
                    outputs = llm.generate(prompts, params)
                finally:
                    llm.send_result = original_send
                torch.cuda.synchronize()
                elapsed = torch.tensor(time.monotonic() - tick, device="cuda", dtype=torch.float64)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                durations.append(elapsed.item())
                tokens = [out["token_ids"] for out in outputs]
                if len(tokens) != concurrency or any(len(t) != args.output_tokens for t in tokens):
                    raise RuntimeError("Incomplete generation; refuse to report throughput")
                generated.append(tokens)
                traces.append(trace.requests(args.output_tokens))
                llm.cache_manager.check_integrity()
                if llm.cache_manager.active:
                    raise RuntimeError("Leaked active requests after measurement")
            median = statistics.median(durations)
            memory = {
                "rank": rank,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            memory_per_rank = [None] * size
            dist.all_gather_object(memory_per_rank, memory)
            case = {
                "concurrency": concurrency,
                "seconds": durations,
                "median_seconds": median,
                "output_tokens_per_second": concurrency * args.output_tokens / median,
                "requests_per_second": concurrency / median,
                "input_tokens_per_second": concurrency * args.input_tokens / median,
                "total_tokens_per_second": concurrency
                * (args.input_tokens + args.output_tokens)
                / median,
                "aggregate_output_tokens_per_second": (
                    concurrency * args.output_tokens * args.repeats / sum(durations)
                ),
                "latency": latency_summary(traces),
                "request_trials": traces,
                "memory_per_rank": memory_per_rank,
                "warmup_seconds": warm_seconds,
                "generated_ids": generated,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
            report["cases"].append(case)
            save()
        report["status"] = "MEASURED"
        save()
        return 0
    except Exception as error:
        report.update(status="ERROR", error=str(error))
        save()
        raise
    finally:
        llm.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
