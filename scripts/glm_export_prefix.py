"""CPU-only trained dense-prefix fixture for numerical diagnosis, not acceptance."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from glm_artifact import checkpoint_identity
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import _canonical, weight_plan
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    config = GlmConfig.from_hf(json.loads((a.model / "config.json").read_text()))
    if config.first_k_dense_replace < 3:
        raise ValueError("This diagnostic requires the official three initial dense layers")
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    common = "推理服务会把多个请求组成批次，并复用已经计算的前缀。" * 8
    original_ids = tokenizer.encode(common + "请解释前缀缓存。", add_special_tokens=False)
    vocabulary = sorted(set(original_ids))
    remap = {token: index for index, token in enumerate(vocabulary)}
    prefix = replace(
        config,
        num_layers=3,
        layer_types=config.layer_types[:3],
        mlp_layer_types=config.mlp_layer_types[:3],
        vocab_size=len(vocabulary),
    )
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Glm5FlashForCausalLM(prefix, 0, 1)
    wanted = weight_plan(model)
    index = json.loads((a.model / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    for raw, filename in index.items():
        if _canonical(raw) in wanted:
            files.setdefault(filename, []).append(raw)
    tensors = {}
    for filename, names in sorted(files.items()):
        with safe_open(a.model / filename, framework="pt", device="cpu") as reader:
            for raw in names:
                name = _canonical(raw)
                view = reader.get_slice(raw)
                if name in ("model.embed_tokens.weight", "lm_head.weight"):
                    value = torch.cat([view[i : i + 1] for i in vocabulary])
                else:
                    value = view[:]
                tensors[name] = value.contiguous().clone()
        print(f"Exported diagnostic tensors from {filename}", flush=True)
    if tensors.keys() != wanted.keys():
        raise ValueError("Incomplete diagnostic prefix export")
    a.output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, a.output / "model.safetensors")
    (a.output / "config.json").write_text(json.dumps(prefix.to_hf_dict(), indent=2) + "\n")
    report = {
        "scope": "Trained layers 0..2, selected embedding/lm_head rows; not a full model or language-quality test",
        "source_checkpoint": checkpoint_identity(a.model),
        "original_token_ids": original_ids,
        "vocabulary_rows": vocabulary,
        "input_ids": [remap[t] for t in original_ids],
        "bytes": sum(t.numel() * t.element_size() for t in tensors.values()),
    }
    (a.output / "diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
