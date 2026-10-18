"""Local, saved-tensor diagnosis of one GLM MoE layer, without multiple GPUs.

Production MoE, Experts, weight_plan, and EP.forward run unchanged. Only the
collectives are replaced by blocking tensor copies. FP8 reference runs on SM86;
bf16-dot replays the production Triton indices using EXACT FP8 values widened
to BF16, not dequantized weights. Neither mode validates Hopper FP8 or NCCL.
"""

import argparse
import hashlib
import json
import platform
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from glm_local_collectives import LocalCollectives, snapshot
from minisgl.distributed.ep import ExpertParallel
from minisgl.layers import fp8
from minisgl.models.glm5_flash import MLP, Experts, Linear, MoE
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import weight_plan
from safetensors import safe_open
from torch import nn


def compare(a, b):
    """Subtract in FP64; never round a BF16 subtraction before reporting it."""
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    assert a.shape == b.shape
    d = a - b
    if not d.numel():
        return {"max_abs": 0.0, "mae": 0.0, "rms": 0.0, "equal_fraction": 1.0}
    return {
        "max_abs": d.abs().max().item(),
        "mae": d.abs().mean().item(),
        "rms": d.square().mean().sqrt().item(),
        "relative_l2": (d.norm() / b.norm().clamp_min(1e-30)).item(),
        "equal_fraction": (a == b).double().mean().item(),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
    }


@contextmanager
def compute_backend(name):
    """Serialize expert/projection compute; transport has its own rendezvous."""
    lock = threading.RLock()
    original_linear, original_experts = fp8.linear, fp8.experts
    if name == "bf16-dot":
        from minisgl.kernel import fp8 as kernel

        def quantize(x):
            q, s = fp8.quantize_activation(x)
            return q.bfloat16(), s  # E4M3 values are exactly representable in BF16.

    def linear(x, weight, scale, backend="auto", output_dtype=None):
        with lock:
            if name == "reference":
                return original_linear(x, weight, scale, "reference", output_dtype)
            return kernel.linear(x, weight.bfloat16(), scale, output_dtype)

    def experts(x, gu, down, gs, ds, ids, weights, limit, backend="auto", output_dtype=None):
        with lock:
            if name == "reference":
                return original_experts(
                    x, gu, down, gs, ds, ids, weights, limit, "reference", output_dtype
                )
            return kernel.experts(
                x, gu.bfloat16(), down.bfloat16(), gs, ds, ids, weights, limit, output_dtype
            )

    with patch.object(fp8, "linear", linear), patch.object(fp8, "experts", experts):
        if name == "bf16-dot":
            with patch.object(kernel, "quantize", quantize):
                yield
        else:
            yield


def make_weights(c, seed):
    generator = torch.Generator().manual_seed(seed)
    weights = {}

    def matrix(name, n, k, quantized=True):
        value = (torch.randn(n, k, generator=generator) * 0.02).bfloat16()
        if quantized:
            q, scale = fp8.quantize_weight(value)
            weights[name + ".weight"], weights[name + ".weight_scale_inv"] = q, scale
        else:
            weights[name + ".weight"] = value.float()

    matrix("mlp.gate", c.n_routed_experts, c.hidden_size, False)
    weights["mlp.gate.e_score_correction_bias"] = (
        torch.randn(c.n_routed_experts, generator=generator) * 0.01
    )
    for expert in range(c.n_routed_experts):
        prefix = f"mlp.experts.{expert}"
        matrix(prefix + ".gate_proj", c.moe_intermediate_size, c.hidden_size)
        matrix(prefix + ".up_proj", c.moe_intermediate_size, c.hidden_size)
        matrix(prefix + ".down_proj", c.hidden_size, c.moe_intermediate_size)
    mid = c.moe_intermediate_size * c.n_shared_experts
    matrix("mlp.shared_experts.gate_proj", mid, c.hidden_size)
    matrix("mlp.shared_experts.up_proj", mid, c.hidden_size)
    matrix("mlp.shared_experts.down_proj", c.hidden_size, mid)
    return weights


def load_layer(c, weights, rank, size, ep_size, device, dense=False):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            holder = nn.Module()
            holder.mlp = (
                MLP(c, c.intermediate_size, rank, size)
                if dense
                else MoE(c, rank, size, ExpertParallel(rank, size) if ep_size > 1 else None)
            )
            for module in list(holder.modules()):
                if isinstance(module, Experts):
                    module.enable_fp8()
                elif isinstance(module, Linear):
                    module.reduce_fp32 = module.shard == 1
                    if not module.fp32 and any(n.endswith("weight_scale_inv") for n in weights):
                        module.enable_fp8()
    finally:
        torch.set_default_dtype(previous)
    holder.to_empty(device=device)
    with torch.no_grad():
        for name, (target, axis) in weight_plan(holder).items():
            source = weights[name]
            if axis is not None:
                source = source.chunk(size, dim=axis)[rank]
            assert source.shape == target.shape and source.dtype == target.dtype, name
            target.copy_(source)
    return holder.mlp


def routes(layer, x):
    scores = layer.gate(x).sigmoid()
    ids = (
        (scores + layer.gate.e_score_correction_bias).topk(layer.c.num_experts_per_tok, -1).indices
    )
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * layer.c.routed_scaling_factor
    return ids, weights


def parallel(layers, x, ids=None, weights=None):
    transport = LocalCollectives(len(layers))
    copies = [x.clone() for _ in layers]
    before = snapshot(x)

    def run(rank):
        if ids is None:
            result = layers[rank](copies[rank])
        else:
            result = layers[rank].experts(copies[rank], ids.clone(), weights.clone(), False)
        return snapshot(result)

    results = transport.run(run)
    assert all(torch.equal(snapshot(t), before) for t in copies), "Input was mutated"
    assert all(torch.equal(results[0], r) for r in results[1:]), "Replicas disagree"
    return results[0], transport.trace


def transport_probe(device, count, skew):
    """An exact token/expert-coded answer independent of GEMM/FP8 tolerances."""
    x = torch.arange(count * 5, device=device, dtype=torch.float32).reshape(count, 5) / 8
    ids = torch.arange(count * 3, device=device).reshape(count, 3) % 8
    if skew:
        ids.zero_()  # repeated routes and three entirely idle destinations
    weights = x.new_tensor([0.125, 0.375, 0.5]).expand(count, 3)
    transport = LocalCollectives()

    def run(rank):
        def compute(rows, local_ids):
            global_ids = local_ids + rank * 2
            return rows * (global_ids + 1) + global_ids

        return snapshot(ExpertParallel(rank, 4).forward(x.clone(), ids, weights, 2, compute))

    actual = transport.run(run)
    expected = snapshot(
        ((x[:, None] * (ids[:, :, None] + 1) + ids[:, :, None]) * weights[:, :, None]).sum(1)
    )
    assert all(torch.equal(a, expected) for a in actual), "EP changed token/expert order"
    return {"tokens": count, "skew": skew, "bitwise_equal": True}


def trace_experts(layer, x, ids, weights):
    """Trace all routes before expert summation; compare production output separately."""
    e = layer.experts
    shape = (*ids.shape,)
    gu = x.new_empty((*shape, 2 * e.mid), dtype=torch.float32)
    down = x.new_empty((*shape, x.shape[1]), dtype=torch.float32)
    for expert in range(len(e.gate_up_proj)):
        tokens, choices = torch.where(ids == expert)
        if not len(tokens):
            continue
        values = fp8.linear(
            x[tokens],
            e.gate_up_proj[expert],
            e.gate_up_proj_scale_inv[expert],
            output_dtype=torch.float32,
        )
        gu[tokens, choices] = values
        g, u = values.to(x.dtype).chunk(2, -1)
        act = F.silu(g.clamp(max=e.limit)) * u.clamp(-e.limit, e.limit)
        down[tokens, choices] = fp8.linear(
            act, e.down_proj[expert], e.down_proj_scale_inv[expert], output_dtype=torch.float32
        )
    g, u = gu.to(x.dtype).chunk(2, -1)
    activation = F.silu(g.clamp(max=e.limit)) * u.clamp(-e.limit, e.limit)
    q, scale = fp8.quantize_activation(activation.flatten(0, 1))
    return {
        "gate_up_fp32": gu,
        "gate_up_bf16": gu.to(x.dtype),
        "activation": activation,
        "activation_q": q.reshape(*shape, -1),
        "activation_scale": scale.reshape(*shape, -1),
        "down_fp32": down,
        "weighted": (down * weights[:, :, None]).sum(1),
    }


def sum_ranks(values):
    result = values[0].clone()
    for value in values[1:]:
        result.add_(value)
    return result


def stage_comparison(full, parts, weights):
    joined = {}
    for name in ("gate_up_fp32", "gate_up_bf16"):
        joined[name] = torch.cat(
            [torch.cat([p[name].chunk(2, -1)[half] for p in parts], -1) for half in (0, 1)], -1
        )
    for name in ("activation", "activation_q", "activation_scale"):
        # torch.cat does not support Float8 in every Torch build.
        joined[name] = torch.cat([p[name].float() for p in parts], -1)
    joined["down_fp32"] = sum_ranks([p["down_fp32"] for p in parts])
    joined["weighted"] = sum_ranks([p["weighted"] for p in parts])
    metrics = {name: compare(value.float(), full[name].float()) for name, value in joined.items()}
    metrics["cast_once"] = compare(joined["weighted"].bfloat16(), full["weighted"].bfloat16())
    metrics["cast_each_rank_first"] = compare(
        sum_ranks([p["weighted"].bfloat16() for p in parts]), full["weighted"].bfloat16()
    )
    metrics["weight_after_rank_sum"] = compare(
        (joined["down_fp32"] * weights[:, :, None]).sum(1), joined["weighted"]
    )
    metrics["reverse_rank_order"] = compare(
        sum_ranks([p["weighted"] for p in reversed(parts)]), joined["weighted"]
    )
    return metrics


def down_oracle(layer, full, parts, ids):
    """FP64 arithmetic on the SAME quantized operands for token 0, choice 0."""
    expert = ids[0, 0].item()
    q = full["activation_q"][0, 0].cpu().double()
    scale = full["activation_scale"][0, 0].cpu().double()
    weight = layer.experts.down_proj[expert].cpu().double()
    ws = layer.experts.down_proj_scale_inv[expert].cpu().double().repeat_interleave(128, 0)
    expected = torch.zeros(weight.shape[0], dtype=torch.float64)
    for block in range(len(scale)):
        span = slice(block * 128, (block + 1) * 128)
        expected += (weight[:, span] @ q[span]) * scale[block] * ws[:, block]
    tp = sum_ranks([p["down_fp32"][0, 0] for p in parts])
    return {
        "serial_vs_fp64": compare(full["down_fp32"][0, 0], expected),
        "tp_vs_fp64": compare(tp, expected),
        "token": 0,
        "choice": 0,
        "expert": expert,
        "scope": "fixed activation quantization; no FP8 quantization error",
    }


def replay_down_groups(layer, full, parts, ids):
    """Keep all 128-wide dots fixed; change ONLY addition parentheses."""
    expert = ids[0, 0].item()
    tokens, choices = torch.where(ids == expert)
    q = full["activation_q"][tokens, choices]
    scales = full["activation_scale"][tokens, choices]
    if any(
        not torch.equal(part["activation_q"][tokens, choices].float(), shard.float())
        for part, shard in zip(parts, q.chunk(4, -1))
    ):
        return {"status": "SKIPPED_ACTIVATION_QUANTIZATION_ALREADY_DIFFERS"}
    weight = layer.experts.down_proj[expert]
    ws = layer.experts.down_proj_scale_inv[expert].repeat_interleave(128, 0)
    terms = []
    for block in range(scales.shape[1]):
        span = slice(block * 128, (block + 1) * 128)
        terms.append(
            F.linear(q[:, span].float(), weight[:, span].float())
            * scales[:, block, None]
            * ws[None, :, block]
        )
    sequential = torch.zeros_like(terms[0])
    partials = []
    for rank in range(4):
        partial = torch.zeros_like(sequential)
        width = len(terms) // 4
        for term in terms[rank * width : (rank + 1) * width]:
            sequential.add_(term)
            partial.add_(term)
        partials.append(partial)
    combined = sum_ranks(partials)
    expected_full = full["down_fp32"][tokens, choices]
    expected_tp = sum_ranks([p["down_fp32"][tokens, choices] for p in parts])
    # Exact replay is the criterion here, not a loosened model tolerance.
    assert torch.equal(sequential, expected_full)
    assert torch.equal(combined, expected_tp)
    flat = (combined - sequential).abs().argmax().item()
    row, channel = divmod(flat, sequential.shape[1])
    return {
        "status": "EXACT_REPLAY_BY_CHANGING_ADDITION_GROUPS_ONLY",
        "expert": expert,
        "token": tokens[row].item(),
        "choice": choices[row].item(),
        "channel": channel,
        "block_terms": [t[row, channel].item() for t in terms],
        "rank_partials": [p[row, channel].item() for p in partials],
        "serial": sequential[row, channel].item(),
        "tp": combined[row, channel].item(),
        "difference": compare(combined, sequential),
    }


def explain_collectives(tp_trace, ep_trace, full, ids, weights, tp_out, ep_out, local_experts):
    """Check transferred route outputs against the independent, unsharded trace."""
    exchanges = [step for step in ep_trace if step["kind"] == "all_to_all"]
    returned = exchanges[3]["outputs"]
    size, tokens, choices = len(returned), *ids.shape
    host_ids = ids.tolist()
    routed = torch.empty_like(full["down_fp32"])
    before_cast, rounded = [], []
    gathered = next(t for t in ep_trace if t["kind"] == "all_gather")["inputs"]
    for rank, payload in enumerate(returned):
        begin, end = tokens * rank // size, tokens * (rank + 1) // size
        # An explicit Python list of (original token, choice), independently of
        # the implementation's flattened order/inverse scatter.
        addresses = [(t, k) for t in range(begin, end) for k in range(choices)]
        addresses.sort(key=lambda pair: host_ids[pair[0]][pair[1]] // local_experts)
        if addresses:
            ts, ks = zip(*addresses)
            routed[list(ts), list(ks)] = payload.to(routed.device)
        values = (routed[begin:end] * weights[begin:end, :, None]).sum(1)
        before_cast.append(values)
        rounded.append(values.bfloat16())
        assert torch.equal(snapshot(rounded[-1]), gathered[rank][: end - begin])
    tp_reduces = [t for t in tp_trace if t["kind"] == "all_reduce"]
    ep_shared = next(t for t in ep_trace if t["kind"] == "all_reduce")["output"]
    assert torch.equal(tp_reduces[1]["output"], ep_shared), "Shared expert changed"
    tp_pre = tp_reduces[0]["output"].to(routed.device)
    ep_pre = torch.cat(before_cast)
    shared = ep_shared.to(routed.device).bfloat16()
    predicted_tp = snapshot(tp_pre.bfloat16() + shared)
    predicted_ep = snapshot(torch.cat(rounded) + shared)
    assert torch.equal(predicted_tp, tp_out) and torch.equal(predicted_ep, ep_out)
    flat = (tp_out.float() - ep_out.float()).abs().argmax().item()
    token, channel = divmod(flat, tp_out.shape[1])
    lo = tp_pre[token, channel].bfloat16().item()
    hi = ep_pre[token, channel].bfloat16().item()
    return {
        "ep_returned_routes_vs_serial": compare(routed, full["down_fp32"]),
        "tp_vs_ep_before_cast": compare(tp_pre, ep_pre),
        "shared_expert_bitwise_equal": True,
        "final_reconstruction_bitwise_equal": True,
        "example": {
            "token": token,
            "channel": channel,
            "tp_before_cast": tp_pre[token, channel].item(),
            "ep_before_cast": ep_pre[token, channel].item(),
            "tp_bf16": lo,
            "ep_bf16": hi,
            "rounding_midpoint": (lo + hi) / 2 if lo != hi else None,
            "shared_bf16": shared[token, channel].item(),
            "tp_final": tp_out[token, channel].item(),
            "ep_final": ep_out[token, channel].item(),
        },
    }


def dense_check(directory, device, output):
    """Reuse real, local BF16 layer-0 parameters, then locally quantize that copy."""
    c = GlmConfig.from_hf(json.loads((directory / "config.json").read_text()))
    weights = {}
    with safe_open(directory / "model.safetensors", framework="pt") as reader:
        for projection in ("gate_proj", "up_proj", "down_proj"):
            key = f"mlp.{projection}.weight"
            weights[key] = reader.get_tensor("model.layers.0." + key)
    x = (
        torch.randn(7, c.hidden_size, generator=torch.Generator().manual_seed(12))
        .bfloat16()
        .to(device)
    )
    report = {
        "source": str(directory),
        "layer": 0,
        "input": "synthetic, seed=12, tokens=7",
        "bf16_down": "FP32 partials, matching mixed-FP8 model policy",
        "cases": {},
    }
    for precision in ("bf16", "locally-quantized-fp8"):
        if precision != "bf16":
            quantized = {}
            for name, value in weights.items():
                q, scale = fp8.quantize_weight(value)
                quantized[name], quantized[name.replace(".weight", ".weight_scale_inv")] = q, scale
            weights = quantized
        serial = load_layer(c, weights, 0, 1, 1, device, dense=True)
        tp = [load_layer(c, weights, r, 4, 1, device, dense=True) for r in range(4)]
        full, partial = [], []
        for layer in [serial, *tp]:
            gate, up = layer.gate_proj(x), layer.up_proj(x)
            act = F.silu(gate.clamp(max=layer.limit)) * up.clamp(-layer.limit, layer.limit)
            y = layer.down_proj.linear_method(act)
            (full if layer is serial else partial).append(
                {"gate": gate, "up": up, "activation": act, "down_fp32": y}
            )
        expected = serial(x)
        actual, trace = parallel(tp, x)
        joined = {
            name: torch.cat([p[name] for p in partial], -1) for name in ("gate", "up", "activation")
        }
        joined["down_fp32"] = sum_ranks([p["down_fp32"] for p in partial])
        metrics = {name: compare(value, full[0][name]) for name, value in joined.items()}
        metrics["final"] = compare(actual, expected)
        metrics["cast_each_rank_first"] = compare(
            sum_ranks([p["down_fp32"].bfloat16() for p in partial]), expected
        )
        report["cases"][precision] = metrics
        save_tensors(
            output / f"dense-{precision}.pt",
            {
                "x": x,
                "serial": full[0],
                "tp": partial,
                "collectives": trace,
                "actual": actual,
                "expected": expected,
            },
        )
        del serial, tp, full, partial, joined
    (output / "dense-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def save_tensors(path, values):
    def cpu(value):
        if isinstance(value, torch.Tensor):
            return snapshot(value)
        if isinstance(value, dict):
            return {k: cpu(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cpu(v) for v in value]
        return value

    torch.save(cpu(values), path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--shape", choices=("small", "official-width"), default="small")
    parser.add_argument("--backend", choices=("reference", "bf16-dot"), default="reference")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 7, 17])
    parser.add_argument("--seeds", type=int, nargs="+", default=[12, 13, 14])
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--dense-checkpoint", type=Path)
    args = parser.parse_args()
    if args.backend == "bf16-dot" and args.device != "cuda":
        parser.error("bf16-dot requires CUDA")
    if min(args.tokens) < 1:
        parser.error("Arithmetic cases need at least one token")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    c = (
        replace(GlmConfig(), moe_intermediate_size=512, n_routed_experts=8, num_experts_per_tok=4)
        if args.shape == "small"
        else replace(
            GlmConfig(),
            hidden_size=4096,
            moe_intermediate_size=2048,
            n_routed_experts=16,
            num_experts_per_tok=8,
        )
    )
    if args.fixture:
        fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
        assert fixture["config"] == c.to_hf_dict()
        weights = fixture["weights"]
    else:
        weights = make_weights(c, 41)
        torch.save(
            {
                "config": c.to_hf_dict(),
                "weights": weights,
                "origin": "SYNTHETIC one MoE layer; seed=41, std=0.02",
            },
            args.output / "fixture.pt",
        )
    serial = load_layer(c, weights, 0, 1, 1, args.device)
    tp = [load_layer(c, weights, r, 4, 1, args.device) for r in range(4)]
    ep = [load_layer(c, weights, r, 4, 4, args.device) for r in range(4)]
    report = {
        "status": "RUNNING",
        "hardware": platform.platform(),
        "torch": torch.__version__,
        "device": args.device,
        "backend": args.backend,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "weights": "SYNTHETIC; not the official MoE checkpoint",
        "shape": {
            k: getattr(c, k)
            for k in (
                "hidden_size",
                "moe_intermediate_size",
                "n_routed_experts",
                "num_experts_per_tok",
            )
        },
        "transport": "host snapshots; blocking copies; rank-ordered FP32 reduce",
        "scope": "one MoE FFN incl router/shared expert; no attention, mHC or model logits",
        "precision_flags": {"tf32": False, "bf16_reduced_precision_reduction": False},
        "transport_probes": [],
        "cases": [],
    }

    def write():
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    for count in (0, 1, 7, 17):
        for skew in (False, True):
            report["transport_probes"].append(transport_probe(args.device, count, skew))
    write()
    traced = traced_difference = False
    with compute_backend(args.backend):
        for seed in args.seeds:
            for count in args.tokens:
                x = (
                    torch.randn(count, c.hidden_size, generator=torch.Generator().manual_seed(seed))
                    .bfloat16()
                    .to(args.device)
                )
                ids, routing_weights = routes(serial, x)
                expected = serial(x)
                a, ta = parallel(tp, x)
                b, tb = parallel(ep, x)
                # Fresh copies and a second complete invocation expose stale buffers.
                repeated, _ = parallel(ep, x)
                assert torch.equal(b, repeated), "EP invocation is not repeatable"
                for layer in [*tp, *ep]:
                    ri, rw = routes(layer, x)
                    assert torch.equal(ri, ids) and torch.equal(rw, routing_weights)
                case = {
                    "seed": seed,
                    "tokens": count,
                    "routing_equal": True,
                    "ep_repeat_bitwise": True,
                    "tp_vs_ep": compare(a, b),
                    "tp_vs_serial": compare(a, expected),
                    "ep_vs_serial": compare(b, expected),
                }
                print(json.dumps(case), flush=True)
                first_difference = not traced_difference and case["tp_vs_ep"]["max_abs"] > 0
                if (not traced and count > 1) or first_difference:
                    full = trace_experts(serial, x, ids, routing_weights)
                    parts = [trace_experts(layer, x, ids, routing_weights) for layer in tp]
                    case["stages"] = stage_comparison(full, parts, routing_weights)
                    case["down_fp64_oracle"] = down_oracle(serial, full, parts, ids)
                    if args.backend == "reference":
                        case["addition_replay"] = replay_down_groups(serial, full, parts, ids)
                    case["collective_explanation"] = explain_collectives(
                        ta, tb, full, ids, routing_weights, a, b, c.n_routed_experts // 4
                    )
                    actual_experts = serial.experts(x, ids, routing_weights, False)
                    case["trace_vs_production"] = compare(
                        full["weighted"].bfloat16(), actual_experts
                    )
                    filename = "stages.pt" if not traced else "first-difference.pt"
                    save_tensors(
                        args.output / filename,
                        {
                            "input": x,
                            "ids": ids,
                            "route_weights": routing_weights,
                            "serial": full,
                            "tp": parts,
                            "tp_collectives": ta,
                            "ep_collectives": tb,
                            "outputs": {"serial": expected, "tp": a, "ep": b},
                        },
                    )
                    traced = True
                    traced_difference = traced_difference or first_difference
                # Forced repeats and idle expert ranks, while still computing real weights.
                skew_ids = torch.zeros_like(ids)
                sa, _ = parallel(tp, x, skew_ids, routing_weights)
                sb, _ = parallel(ep, x, skew_ids, routing_weights)
                case["repeated_routes_tp_vs_ep"] = compare(sa, sb)
                report["cases"].append(case)
                write()
    del serial, tp, ep, weights
    if args.dense_checkpoint:
        if args.backend != "reference":
            raise ValueError("Real dense comparison uses the reference backend explicitly")
        with compute_backend("reference"):
            report["dense"] = dense_check(args.dense_checkpoint, args.device, args.output)
    report["status"] = "LOCAL_DIAGNOSTIC_COMPLETE_FULL_MODEL_ROOT_CAUSE_OPEN"
    report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
    root = Path(__file__).resolve().parents[1]
    report["source_sha256"] = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            root / "scripts/glm_local_collectives.py",
            root / "python/minisgl/models/glm5_flash.py",
            root / "python/minisgl/layers/fp8.py",
            root / "python/minisgl/kernel/fp8.py",
            root / "python/minisgl/distributed/ep.py",
        ]
    }
    write()


if __name__ == "__main__":
    main()
