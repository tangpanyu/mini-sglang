"""Trace a trained decoder prefix with TP/EP; never load the full checkpoint.

This diagnostic uses the production sharding plan and metadata validator. Only
embedding and the requested initial decoder layers are loaded. There is no
truncated-model language-quality claim, lm_head, generation or benchmark.
"""

import argparse
import hashlib
import json
import os
import re
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from glm_distributed_layer_check import Capture, cpu
from glm_layer_parallel_debug import compare
from minisgl.kvcache.glm_pool import GlmPool
from minisgl.models.glm5_flash import Glm5FlashForCausalLM, MoE, reduce
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import _canonical, validate_glm_metadata, weight_plan
from safetensors import safe_open


def prefix_config(directory, layers):
    c = GlmConfig.from_hf(json.loads((Path(directory) / "config.json").read_text()))
    if not 1 <= layers <= c.num_layers:
        raise ValueError("Prefix length must be within the checkpoint backbone")
    return replace(
        c,
        num_layers=layers,
        layer_types=c.layer_types[:layers],
        mlp_layer_types=c.mlp_layer_types[:layers],
    )


def make_prefix(c, rank, size, ep_size):
    with torch.device("meta"):
        model = Glm5FlashForCausalLM(c, rank, size, ep_size=ep_size)
    # These parameters are deliberately outside the diagnostic's scope.
    del model.lm_head
    del model.model.norm
    return model


def selected_headers(directory, layers):
    directory = Path(directory)

    def selected(raw):
        name = _canonical(raw)
        match = re.match(r"model.layers\.(\d+)\.", name)
        return name == "model.embed_tokens.weight" or bool(match and int(match[1]) < layers)

    index = directory / "model.safetensors.index.json"
    declared = json.loads(index.read_text())["weight_map"] if index.exists() else None
    if declared is not None:
        declared = {n: f for n, f in declared.items() if selected(n)}
        files = sorted(set(declared.values()))
    else:
        files = [p.name for p in sorted(directory.glob("*.safetensors"))]
    entries = []
    for filename in files:
        with safe_open(directory / filename, framework="pt", device="cpu") as reader:
            for raw in reader.keys():
                if selected(raw):
                    view = reader.get_slice(raw)
                    entries.append((raw, filename, view.get_shape(), view.get_dtype()))
    return entries, declared


@torch.no_grad()
def load_prefix(model, directory, device, shared=None):
    entries, declared = selected_headers(directory, model.config.num_layers)
    metadata = validate_glm_metadata(model, entries, declared)
    model.to_empty(device=device)
    reused = set()
    if shared is not None:
        # Attention, dense MLP, router, shared experts and mHC have identical TP
        # ownership. Share these immutable parameters; routed experts differ.
        old = dict(shared.named_parameters())
        for name, param in list(model.named_parameters()):
            if ".mlp.experts." not in name:
                if old[name].shape != param.shape or old[name].dtype != param.dtype:
                    raise ValueError(f"Shared parameter mismatch: {name}")
                parent, leaf = name.rsplit(".", 1)
                setattr(model.get_submodule(parent), leaf, old[name])
                reused.add(name)
    destinations = weight_plan(model)
    by_file = {}
    for raw, filename, _, _ in entries:
        name = _canonical(raw)
        if name in destinations and name not in reused:
            by_file.setdefault(filename, []).append(raw)
    loaded_bytes = 0
    for filename, names in sorted(by_file.items()):
        with safe_open(Path(directory) / filename, framework="pt", device="cpu") as reader:
            for raw in names:
                name = _canonical(raw)
                destination, axis = destinations[name]
                view = reader.get_slice(raw)
                if name.endswith(".A_log"):
                    tensor = view[:].reshape(-1).chunk(model.tp_size)[model.rank]
                elif axis is not None:
                    selection = [slice(None)] * len(view.get_shape())
                    width = view.get_shape()[axis] // model.tp_size
                    selection[axis] = slice(model.rank * width, (model.rank + 1) * width)
                    tensor = view[tuple(selection)]
                else:
                    tensor = view[:]
                if tensor.shape != destination.shape:
                    raise ValueError(f"Bad diagnostic slice: {name}")
                if name.endswith("weight_scale_inv") and not (
                    torch.isfinite(tensor).all() and (tensor > 0).all()
                ):
                    raise ValueError(f"Invalid FP8 scales: {name}")
                destination.copy_(tensor.to(device=device, dtype=destination.dtype))
                loaded_bytes += tensor.numel() * tensor.element_size()
                del tensor
        if model.rank == 0:
            print(
                json.dumps(
                    {
                        "loaded_shard": filename,
                        "ep": model.ep_size,
                        "rank_loaded_bytes": loaded_bytes,
                    }
                ),
                flush=True,
            )
    return {**metadata, "read_payload_bytes": loaded_bytes, "shared_parameters": len(reused)}


@torch.inference_mode()
def forward_prefix(model, ids, backend, observe=False):
    device = next(model.parameters()).device
    c = model.config
    pool = GlmPool(c, len(ids) + 8, 1, device, torch.bfloat16, model.tp_size)
    state = pool.allocate()
    table = torch.randperm(len(ids) + 8, generator=torch.Generator().manual_seed(17)).to(device)[
        None
    ]
    req = SimpleNamespace(
        kv=state, cached_len=0, device_len=len(ids), extend_len=len(ids), table_idx=0
    )
    pool.reserve_groups(state, len(ids))
    trace, experts, handles, originals = {}, {}, [], []
    for i, layer in enumerate(model.model.layers):
        for name in ("self_attn", "input_layernorm", "post_attention_layernorm", "mlp", ""):
            module = layer.get_submodule(name) if name else layer
            key = f"layer{i}.{name or 'output'}"
            handles.append(
                module.register_forward_hook(
                    lambda _m, _a, out, key=key: trace.__setitem__(key, cpu(out))
                )
            )
        if observe and isinstance(layer.mlp, MoE):
            module = layer.mlp.experts
            original = module.forward
            originals.append((module, original))

            def wrapped(x, indices, weights, native=False, original=original, i=i):
                inputs = {"input": cpu(x), "indices": cpu(indices), "weights": cpu(weights)}
                with Capture(backend) as capture:
                    y = original(x, indices, weights, native)
                experts[i] = {**inputs, "output": cpu(y), "capture": capture.data}
                return y

            module.forward = wrapped
    try:
        local = ids.to(device).long() - model.rank * (c.vocab_size // model.tp_size)
        valid = (local >= 0) & (local < model.model.embed_tokens.num_embeddings)
        x = model.model.embed_tokens(local.clamp(0, model.model.embed_tokens.num_embeddings - 1))
        x = reduce(x * valid[:, None], model.tp_size)
        x = x[:, None].expand(-1, c.hc_mult, -1).contiguous()
        for layer in model.model.layers:
            x = layer(
                x,
                [state],
                pool,
                [req],
                [0, len(ids)],
                table,
                table[0, : len(ids)],
                backend == "native",
            )
        return {
            "trace": trace,
            "experts": experts,
            "output": cpu(x),
            "recurrent": cpu(pool.recurrent[:, state.mamba_pool_idx]),
            "conv": cpu(pool.conv[:, state.mamba_pool_idx]),
        }
    finally:
        for handle in handles:
            handle.remove()
        for module, original in originals:
            module.forward = original


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--tokens", type=int, default=65)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    rank, size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.bfloat16)
    device = f"cuda:{rank}" if a.device == "cuda" else "cpu"
    if a.device == "cuda":
        torch.cuda.set_device(rank)
    backend = "native" if a.device == "cuda" else "reference"
    dist.init_process_group("nccl" if a.device == "cuda" else "gloo", timeout=timedelta(seconds=60))
    started = time.monotonic()
    a.output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "STARTED",
        "scope": "trained prefix; no full-model acceptance",
        "layers": a.layers,
        "tp": size,
        "backend": backend,
        "model_directory": str(a.model),
    }
    try:
        c = prefix_config(a.model, a.layers)
        # Same IDs as the original official TP/EP numerical probe.
        ids = torch.randint(
            3, c.vocab_size, (a.tokens,), generator=torch.Generator().manual_seed(17)
        )
        report.update(
            config=c.to_hf_dict(),
            ids=ids.tolist(),
            config_sha256=hashlib.sha256((a.model / "config.json").read_bytes()).hexdigest(),
        )
        for marker in ("READY.json", "DOWNLOAD_READY.json"):
            if (a.model / marker).exists():
                report[marker] = json.loads((a.model / marker).read_text())
        tp_model = make_prefix(c, rank, size, 1)
        report["tp_load"] = load_prefix(tp_model, a.model, device)
        tp_model.set_fp8_backend(backend)
        tp = forward_prefix(tp_model, ids, backend, observe=True)
        torch.save(tp, a.output / f"tp-rank{rank}.pt")
        repeated = forward_prefix(tp_model, ids, backend)
        report["tp_repeat"] = {k: compare(v, repeated["trace"][k]) for k, v in tp["trace"].items()}
        del repeated
        if rank == 0:
            print("TP_PREFIX_SAVED", flush=True)
            (a.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        ep_model = make_prefix(c, rank, size, size)
        report["ep_load"] = load_prefix(ep_model, a.model, device, shared=tp_model)
        ep_model.set_fp8_backend(backend)
        ep = forward_prefix(ep_model, ids, backend, observe=True)
        torch.save(ep, a.output / f"ep-rank{rank}.pt")
        repeated = forward_prefix(ep_model, ids, backend)
        report["ep_repeat"] = {k: compare(v, repeated["trace"][k]) for k, v in ep["trace"].items()}
        del repeated
        report["stages"] = {k: compare(v, ep["trace"][k]) for k, v in tp["trace"].items()}
        report["routes"] = {
            i: {
                "ids": compare(v["indices"], ep["experts"][i]["indices"]),
                "weights": compare(v["weights"], ep["experts"][i]["weights"]),
            }
            for i, v in tp["experts"].items()
        }
        report["frozen_input_ep"] = {}
        for i, inputs in tp["experts"].items():
            module = ep_model.model.layers[i].mlp.experts
            with Capture(backend) as capture:
                y = module(
                    inputs["input"].to(device),
                    inputs["indices"].to(device),
                    inputs["weights"].to(device),
                    backend == "native",
                )
            torch.save(
                {"output": cpu(y), "capture": capture.data},
                a.output / f"frozen-layer{i}-rank{rank}.pt",
            )
            report["frozen_input_ep"][i] = compare(inputs["output"], cpu(y))
        fingerprints = {
            layout: {i: digest(v["input"]) for i, v in data["experts"].items()}
            for layout, data in (("tp", tp), ("ep", ep))
        }
        all_fingerprints = [None] * size
        dist.all_gather_object(all_fingerprints, fingerprints)
        report["expert_inputs_identical_across_ranks"] = all(
            f == all_fingerprints[0] for f in all_fingerprints
        )
        report.update(
            status="TRAINED_PREFIX_TRACED_FULL_MODEL_CAUSE_OPEN", seconds=time.monotonic() - started
        )
        if a.device == "cuda":
            report.update(
                gpu=torch.cuda.get_device_name(), peak_cuda_bytes=torch.cuda.max_memory_allocated()
            )
        if rank == 0:
            (a.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        k: report[k]
                        for k in ("status", "seconds", "stages", "routes", "frozen_input_ep")
                    }
                ),
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
