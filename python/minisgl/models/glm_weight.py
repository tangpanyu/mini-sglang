"""Strict, rank-local streaming loader for official GLM BF16/FP8 safetensors."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

from .glm5_flash import Experts, Linear


def _canonical(name):
    return name.replace("model.language_model.", "model.").removeprefix("language_model.")


def _ignored(name, layers):
    if name.startswith(("model.visual.", "visual.")):
        return True
    match = re.match(r"model.layers\.(\d+)\.", name)
    # GLM-5.3-Flash has exactly one MTP layer, immediately after the backbone.
    return bool(match and int(match[1]) == layers)


def weight_plan(model, *, all_experts=False):
    """canonical source -> (destination view, full-source shard axis)."""
    result = {}
    modules = dict(model.named_modules())
    for name, param in model.named_parameters():
        parent, leaf = name.rsplit(".", 1)
        module = modules[parent]
        if isinstance(module, Experts):
            count = module.total_experts if all_experts else len(module.gate_up_proj)
            for index in range(count):
                # Header validation still covers remote experts. Their local
                # representative supplies only expected shape/dtype, never data.
                expert = index % len(module.gate_up_proj)
                source_expert = index if all_experts else module.expert_start + index
                is_scale = leaf.endswith("_scale_inv")
                suffix = "weight_scale_inv" if is_scale else "weight"
                if leaf.startswith("gate_up_proj"):
                    width = module.mid // 128 if is_scale else module.mid
                    for i, projection in enumerate(("gate_proj", "up_proj")):
                        result[f"{parent}.{source_expert}.{projection}.{suffix}"] = (
                            param[expert, i * width : (i + 1) * width],
                            None if module.ep else 0,
                        )
                else:
                    result[f"{parent}.{source_expert}.down_proj.{suffix}"] = (
                        param[expert],
                        None if module.ep else 1,
                    )
        else:
            axis = (
                module.shard
                if isinstance(module, Linear) and leaf in ("weight", "weight_scale_inv")
                else None
            )
            if name == "model.embed_tokens.weight" or name.endswith(
                ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", ".A_log", ".dt_bias")
            ):
                axis = 0
            result[name] = (param, axis)
    return result


def validate_glm_metadata(model, entries, declared=None):
    """Validate every header before allocating device parameters or reading payloads.

    entries is an iterable of (raw name, shard filename, shape, safetensors dtype).
    Both local loading and the remote header-only audit use this same contract.
    """
    plan = weight_plan(model, all_experts=True)
    source, ignored, conversions = {}, Counter(), Counter()
    for raw, filename, shape, dtype in entries:
        name = _canonical(raw)
        if _ignored(name, model.config.num_layers):
            ignored["vision" if name.startswith(("model.visual.", "visual.")) else "mtp"] += 1
            continue
        if name in source:
            raise ValueError(f"Duplicate checkpoint tensor: {name}")
        if declared is not None and declared.get(raw) != filename:
            raise ValueError(f"Safetensors index mismatch: {raw}")
        source[name] = (filename, raw, tuple(shape), dtype)
    missing, extra = plan.keys() - source.keys(), source.keys() - plan.keys()
    if missing or extra:
        raise ValueError(
            f"GLM checkpoint mismatch; missing={sorted(missing)[:12]}, unexpected={sorted(extra)[:12]}"
        )
    if declared is not None:
        # Detect an index entry absent from all actual shard headers as well.
        indexed = {
            _canonical(n) for n in declared if not _ignored(_canonical(n), model.config.num_layers)
        }
        if indexed != source.keys():
            raise ValueError("Safetensors index/header names disagree")
    for name, (_, _, shape, dtype) in source.items():
        destination, axis = plan[name]
        full_shape = list(destination.shape)
        if axis is not None:
            full_shape[axis] *= model.tp_size
        if name.endswith(".A_log"):
            # Accept [H] and singleton-expanded [1, 1, H, 1], not any reshape
            # with the same number of elements (which could change head order).
            matches = math.prod(shape) == full_shape[0] and sum(d != 1 for d in shape) <= 1
        else:
            matches = list(shape) == full_shape
        if not matches:
            raise ValueError(f"{name}: checkpoint shape {shape} != expected {tuple(full_shape)}")
        if destination.dtype == torch.float8_e4m3fn:
            if dtype != "F8_E4M3":
                raise ValueError(f"{name}: expected FP8 E4M3 checkpoint, got {dtype}")
        elif name.endswith("weight_scale_inv"):
            if dtype != "F32":
                raise ValueError(f"{name}: FP8 block scales must be F32")
        elif dtype not in ("BF16", "F32"):
            raise ValueError(f"{name}: unsupported checkpoint dtype {dtype}")
        if dtype == "F32" and destination.dtype != torch.float32:
            raise ValueError(f"{name}: refusing FP32 checkpoint downcast to {destination.dtype}")
        conversions[f"{dtype}->{destination.dtype}"] += 1
    return {
        "tensor_count": len(source),
        "ignored": dict(ignored),
        "dtype_conversions": dict(conversions),
        "tp_size": model.tp_size,
        "ep_size": model.ep_size,
        "rank_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
    }


@torch.no_grad()
def load_glm_weights(model, path, device):
    directory = Path(path)
    if not directory.is_dir():
        from huggingface_hub import snapshot_download

        directory = Path(
            snapshot_download(path, allow_patterns=["*.json", "*.safetensors", "*.model"])
        )
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors found in {directory}")
    # Read only headers here. A late malformed tensor must fail before a large
    # allocation or any parameter copy, not halfway through loading 643 GB.
    entries = []
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as reader:
            for raw in reader.keys():
                view = reader.get_slice(raw)
                entries.append((raw, file.name, view.get_shape(), view.get_dtype()))
    index = directory / "model.safetensors.index.json"
    declared = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    validate_glm_metadata(model, entries, declared)
    if model.rank == 0:
        print(
            f"Checkpoint headers validated; loading {len(files)} shards (TP={model.tp_size})",
            flush=True,
        )
    model.to_empty(device=device)
    destinations = weight_plan(model)
    for shard_index, file in enumerate(files, 1):
        with safe_open(file, framework="pt", device="cpu") as reader:
            for raw in reader.keys():
                name = _canonical(raw)
                if name not in destinations:
                    continue
                destination, axis = destinations[name]
                view = reader.get_slice(raw)
                shape = view.get_shape()
                # Official A_log is occasionally serialized with singleton axes.
                if name.endswith(".A_log"):
                    tensor = view[:].reshape(-1)
                    tensor = tensor.chunk(model.tp_size)[model.rank]
                elif axis is not None:
                    if shape[axis] % model.tp_size:
                        raise ValueError(f"Tensor axis does not divide TP: {name}")
                    size = shape[axis] // model.tp_size
                    selection = [slice(None)] * len(shape)
                    selection[axis] = slice(model.rank * size, (model.rank + 1) * size)
                    tensor = view[tuple(selection)]
                else:
                    tensor = view[:]
                if tensor.shape != destination.shape:
                    raise ValueError(
                        f"{name}: checkpoint {tuple(tensor.shape)} != model {tuple(destination.shape)}"
                    )
                if name.endswith("weight_scale_inv") and not (
                    torch.isfinite(tensor).all() and (tensor > 0).all()
                ):
                    raise ValueError(f"{name}: FP8 block scales must be finite and positive")
                destination.copy_(tensor.to(device=device, dtype=destination.dtype))
                del tensor
        if model.rank == 0 and (shard_index % 10 == 0 or shard_index == len(files)):
            print(f"Checkpoint loaded {shard_index}/{len(files)} shards on rank 0", flush=True)
    return model


def save_glm_fixture(model, directory):
    """Small TP1 fixture in the same naming/layout used by official weights."""
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import TokenizersBackend

    if model.tp_size != 1:
        raise ValueError("Create fixtures on TP1, then test the real sharding loader")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    weights = {
        name: (view.detach().cpu().contiguous().clone())
        for name, (view, _) in weight_plan(model).items()
    }
    save_file(weights, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(model.config.to_hf_dict(), indent=2) + "\n")
    vocab = {"<eos>": 0, "<unk>": 1}
    vocab.update({f"t{i}": i for i in range(2, model.config.vocab_size)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = TokenizersBackend(
        tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>", pad_token="<eos>"
    )
    fast.save_pretrained(str(directory))


def create_glm_fixture(directory, seed=0):
    """Reproducible BF16 composition fixture with a separated MoE routing margin.

    Tiny random near-ties amplify BF16 rounding into discrete routing changes.
    The 65-token composition check uses 64 selected tokens and distinct expert
    selection biases; sparse pruning and all experts are tested independently.
    This fixture is a correctness input, not an accuracy or language benchmark.
    """
    from .glm5_flash import Glm5FlashForCausalLM
    from .glm_config import GlmConfig

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(GlmConfig(index_topk=64), 0, 1)
        model.initialize_dummy("cpu", seed)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.endswith("e_score_correction_bias"):
                    parameter.copy_(torch.arange(len(parameter)))
        save_glm_fixture(model, directory)
        return model
    finally:
        torch.set_default_dtype(previous)


def quantize_glm_fixture(model, directory, quantization):
    """Export a small BF16 fixture in the official mixed FP8/scale naming scheme.

    This is test tooling, not a production checkpoint conversion/loading path.
    Each expert gate/up matrix is quantized separately before packing on load.
    """
    from dataclasses import replace

    from minisgl.layers.fp8 import DTYPE, quantize_weight
    from safetensors.torch import save_file

    from .glm5_flash import Glm5FlashForCausalLM

    if model.tp_size != 1 or model.config.quantization is not None:
        raise ValueError("Quantize an unquantized TP1 fixture")
    if sum(p.numel() * p.element_size() for p in model.parameters()) > 512 * 1024**2:
        raise ValueError("FP8 fixture export is limited to 512 MiB source parameters")
    config = replace(model.config, quantization=quantization)
    with torch.device("meta"):
        target = Glm5FlashForCausalLM(config, 0, 1)
    plan = weight_plan(target)
    weights = {}
    for name, (view, _) in weight_plan(model).items():
        value = view.detach().cpu().contiguous()
        if plan[name][0].dtype == DTYPE:
            weights[name], weights[name.removesuffix("weight") + "weight_scale_inv"] = (
                quantize_weight(value)
            )
        else:
            weights[name] = value.clone()
    # Reuse tokenizer export; then replace only the fixture weights/config.
    save_glm_fixture(model, directory)
    directory = Path(directory)
    save_file(weights, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(config.to_hf_dict(), indent=2) + "\n")
    return config
