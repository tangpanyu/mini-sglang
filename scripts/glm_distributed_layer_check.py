"""One synthetic GLM MoE layer on real distributed collectives, without a model.

torchrun --standalone --nproc_per_node=4 scripts/glm_distributed_layer_check.py
    --device cuda --backend native --shape official-width --output DIR

CPU/reference is a harness check only. CUDA/native requires four SM90+ GPUs.
Saves original operator outputs, sends/receives, and uninstrumented repeats.
No checkpoint downloads, serving, generation, or performance acceptance.
"""

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from glm_layer_parallel_debug import compare, load_layer, make_weights, routes, sum_ranks
from minisgl.distributed.ep import ExpertParallel
from minisgl.layers import fp8
from minisgl.models.glm_config import GlmConfig


def cpu(tensor):
    return tensor.detach().cpu().clone()


class Capture:
    """Observe production calls; the extra FP32 gate probe never replaces output."""

    def __init__(self, backend):
        self.backend = backend
        self.data = {"exchanges": [], "quant": [], "mm": [], "reductions": []}
        self.stack = ExitStack()

    def __enter__(self):
        original_experts = fp8.experts
        original_exchange = dist.all_to_all_single
        original_reduce = dist.all_reduce

        def experts(*args, **kwargs):
            result = original_experts(*args, **kwargs)
            self.data.update(input=cpu(args[0]), ids=cpu(args[5]), local_weighted=cpu(result))
            return result

        def exchange(output, input, *args, **kwargs):
            result = original_exchange(output, input, *args, **kwargs)
            self.data["exchanges"].append({"sent": cpu(input), "received": cpu(output)})
            return result

        def reduce(tensor, *args, **kwargs):
            before = cpu(tensor)
            result = original_reduce(tensor, *args, **kwargs)
            self.data["reductions"].append({"before": before, "after": cpu(tensor)})
            return result

        self.stack.enter_context(patch.object(fp8, "experts", experts))
        self.stack.enter_context(patch.object(dist, "all_to_all_single", exchange))
        self.stack.enter_context(patch.object(dist, "all_reduce", reduce))
        if self.backend == "native":
            from minisgl.kernel import fp8 as kernel

            original_mm, original_quant = kernel._mm, kernel.quantize
            data = self.data

            class MM:
                def __getitem__(self, grid):
                    def launch(*args, **kwargs):
                        result = original_mm[grid](*args, **kwargs)
                        output = cpu(args[4])
                        data["mm"].append(output)
                        if len(data["mm"]) == 1:
                            probe = torch.empty_like(args[4], dtype=torch.float32)
                            probe_args = (*args[:4], probe, *args[5:])
                            original_mm[grid](*probe_args, **kwargs)
                            data["gate_fp32_probe"] = cpu(probe)
                            assert torch.equal(probe.to(args[4].dtype).cpu(), output)
                        return result

                    return launch

            def quantize(x):
                q, s = original_quant(x)
                data["quant"].append({"input": cpu(x), "q": cpu(q), "scale": cpu(s)})
                return q, s

            self.stack.enter_context(patch.object(kernel, "_mm", MM()))
            self.stack.enter_context(patch.object(kernel, "quantize", quantize))
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


def replicated(tensor):
    copies = [torch.empty_like(tensor) for _ in range(4)]
    dist.all_gather(copies, tensor.contiguous())
    assert all(torch.equal(copies[0], t) for t in copies), "Rank replicas disagree"


def transport_probe(ep, device, count, skew, dtype):
    x = (torch.arange(count * 5, device=device).reshape(count, 5) % 64 / 8).to(dtype)
    ids = torch.arange(count * 3, device=device).reshape(count, 3) % 8
    if skew:
        ids.zero_()
    weights = torch.tensor([0.125, 0.375, 0.5], device=device).expand(count, 3)

    def compute(rows, local_ids):
        global_ids = local_ids + ep.rank * 2
        return rows.float() * (global_ids + 1) + global_ids

    actual = ep.forward(x, ids, weights, 2, compute)
    expected = (
        ((x.float()[:, None] * (ids[:, :, None] + 1) + ids[:, :, None]) * weights[:, :, None])
        .sum(1)
        .to(dtype)
    )
    assert torch.equal(actual, expected), "NCCL/Gloo changed token/expert identity"
    return {"tokens": count, "skew": skew, "dtype": str(dtype), "bitwise_equal": True}


def returned_route_oracle(record, serial_down, ids, local_experts):
    """Independently address each returned row by token and choice, without argsort."""
    rank, total = record["rank"], len(ids)
    begin, end = total * rank // 4, total * (rank + 1) // 4
    addresses = [(t, k) for t in range(begin, end) for k in range(ids.shape[1])]
    addresses.sort(key=lambda tk: int(ids[tk].item()) // local_experts)
    expected = (
        torch.stack([serial_down[t, k] for t, k in addresses])
        if addresses
        else (serial_down.new_empty((0, serial_down.shape[-1])))
    )
    return compare(record["ep_trace"]["exchanges"][3]["received"], expected)


def analyze(records, local_experts):
    first = records[0]
    ids, weights = first["ids"], first["weights"]
    result = {
        "tokens": len(ids),
        "seed": first["seed"],
        "tp_vs_ep": compare(first["tp"], first["ep"]),
        "ep_vs_serial": compare(first["ep"], first["serial"]),
        "tp_vs_serial": compare(first["tp"], first["serial"]),
        "ep_experts_vs_serial": compare(first["ep_experts"], first["serial_experts"]),
        "uninstrumented_repeats_equal": True,
        "replicas_and_routing_equal": True,
        "shared_tp_identical": True,
    }
    partials = [r["tp_trace"]["local_weighted"] for r in records]
    ordered = sum_ranks(partials)
    result["rank_order_sum_vs_collective_bf16"] = compare(ordered.bfloat16(), first["tp_experts"])
    result["rank_order_sum_vs_collective_fp32"] = compare(
        ordered, first["tp_trace"]["reductions"][0]["after"]
    )
    result["early_bf16_counterfactual"] = compare(
        sum_ranks([p.bfloat16() for p in partials]), first["tp_experts"]
    )
    full = first["serial_trace"]
    if not full["mm"]:
        return result
    stages = {}
    for label, values, expected in (
        ("gate_up_bf16", [r["tp_trace"]["mm"][0] for r in records], full["mm"][0]),
        (
            "gate_up_fp32_probe",
            [r["tp_trace"]["gate_fp32_probe"] for r in records],
            full["gate_fp32_probe"],
        ),
    ):
        joined = torch.cat([torch.cat([v.chunk(2, -1)[h] for v in values], -1) for h in (0, 1)], -1)
        stages[label] = compare(joined, expected)
    for name in ("input", "q", "scale"):
        joined = torch.cat([r["tp_trace"]["quant"][1][name].float() for r in records], -1)
        stages["activation_" + name] = compare(joined, full["quant"][1][name].float())
    stages["down_fp32"] = compare(
        sum_ranks([r["tp_trace"]["mm"][1] for r in records]), full["mm"][1]
    )
    stages["weighted_fp32"] = compare(ordered, full["local_weighted"])
    result["stages"] = stages
    down = full["mm"][1].reshape(*ids.shape, -1)
    result["ep_returned_routes_vs_serial"] = [
        returned_route_oracle(r, down, ids, local_experts) for r in records
    ]
    result["serial_reconstruction"] = compare(
        (down * weights[:, :, None]).sum(1).bfloat16(), first["serial_experts"]
    )
    return result


@torch.inference_mode()
def run(args):
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != 4:
        raise ValueError("Exactly four ranks required")
    torch.set_num_threads(1)
    device = f"cuda:{rank}" if args.device == "cuda" else "cpu"
    if args.device == "cuda":
        torch.cuda.set_device(rank)
        if args.backend != "native" or torch.cuda.get_device_capability()[0] < 9:
            raise ValueError("CUDA check requires native FP8 on SM90+")
    elif args.backend != "reference":
        raise ValueError("CPU harness check requires reference backend")
    dist.init_process_group(
        "nccl" if args.device == "cuda" else "gloo", timeout=timedelta(seconds=90)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"status": "STARTED", "backend": args.backend, "device": device, "cases": []}
    started = time.monotonic()

    def write():
        if rank == 0:
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    try:
        ep = ExpertParallel(rank, 4, 90)
        probes = []
        for count in (0, 1, 7, 17):
            for skew in (False, True):
                for dtype in (torch.float32, torch.bfloat16):
                    probes.append(transport_probe(ep, device, count, skew, dtype))
        report["transport_probes"] = probes
        write()
        if rank == 0:
            print("Exact distributed transport probes completed", flush=True)
        large = args.shape == "official-width"
        c = replace(
            GlmConfig(),
            hidden_size=4096 if large else 256,
            moe_intermediate_size=2048 if large else 512,
            n_routed_experts=16 if large else 8,
            num_experts_per_tok=8 if large else 4,
        )
        source = make_weights(c, 41)
        digest = hashlib.sha256()
        for key, value in sorted(source.items()):
            digest.update(key.encode())
            digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
        report.update(
            weight_seed=41,
            weight_sha256=digest.hexdigest(),
            shape=vars(c),
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        )
        hashes = [None] * 4
        dist.all_gather_object(hashes, digest.hexdigest())
        assert len(set(hashes)) == 1
        serial = load_layer(c, source, 0, 1, 1, device)
        tp = load_layer(c, source, rank, 4, 1, device)
        expert = load_layer(c, source, rank, 4, 4, device)
        expert.experts.ep = ep
        for layer in (serial, tp, expert):
            for module in layer.modules():
                if hasattr(module, "fp8_backend"):
                    module.fp8_backend = args.backend
        del source
        write()
        for case, pair in enumerate(args.cases):
            count, seed = map(int, pair.split(":"))
            x = (
                torch.randn(count, c.hidden_size, generator=torch.Generator().manual_seed(seed))
                .bfloat16()
                .to(device)
            )
            ids, weights = routes(serial, x)
            for tensor in (x, ids, weights):
                replicated(tensor)
            for layer in (tp, expert):
                ri, rw = routes(layer, x)
                assert torch.equal(ids, ri) and torch.equal(weights, rw)
            before = cpu(x)
            record = {
                "rank": rank,
                "seed": seed,
                "input": before,
                "ids": cpu(ids),
                "weights": cpu(weights),
            }
            for name, layer in (("serial", serial), ("tp", tp), ("ep", expert)):
                raw = layer.experts(x, ids, weights, False)
                with Capture(args.backend) as capture:
                    observed = layer.experts(x, ids, weights, False)
                assert torch.equal(raw, observed), "Instrumentation/repeat changed output"
                record[name + "_experts"] = cpu(raw)
                record[name + "_trace"] = capture.data
                shared = layer.shared_experts(x)
                record[name] = cpu(raw + shared)
                record[name + "_shared"] = cpu(shared)
                replicated(raw)
                assert torch.equal(before, cpu(x)), "Input mutation"
            assert torch.equal(record["tp_shared"], record["ep_shared"])
            if rank != 0:
                record["serial_trace"] = {}  # Already stored once by rank 0.
            torch.save(record, args.output / f"case-{case}-rank-{rank}.pt")
            dist.barrier()
            if rank == 0:
                rows = [
                    torch.load(args.output / f"case-{case}-rank-{r}.pt", weights_only=True)
                    for r in range(4)
                ]
                result = analyze(rows, c.n_routed_experts // 4)
                report["cases"].append(result)
                write()
                print(json.dumps(result), flush=True)
            dist.barrier()
        report["status"] = "SYNTHETIC_LAYER_DIAGNOSED_FULL_MODEL_ROOT_CAUSE_OPEN"
    except Exception as error:
        report.update(status="FAILED_NO_RETRY", error=repr(error))
        raise
    finally:
        report["seconds"] = time.monotonic() - started
        report["peak_cuda_bytes"] = (
            torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
        )
        root = Path(__file__).resolve().parents[1]
        report["source_sha256"] = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                root / "scripts/glm_layer_parallel_debug.py",
                root / "python/minisgl/kernel/fp8.py",
                root / "python/minisgl/layers/fp8.py",
                root / "python/minisgl/distributed/ep.py",
                root / "python/minisgl/models/glm5_flash.py",
            )
        }
        write()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--backend", choices=("reference", "native"), default="reference")
    parser.add_argument("--shape", choices=("small", "official-width"), default="small")
    parser.add_argument("--cases", nargs="+", default=["1:12", "7:12", "17:12", "65:12"])
    args = parser.parse_args()
    if any(len(p.split(":")) != 2 or int(p.split(":")[0]) <= 0 for p in args.cases):
        parser.error("Cases must be positive token_count:seed pairs")
    run(args)


if __name__ == "__main__":
    main()
