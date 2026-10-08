"""Compare trained dense-prefix activations by submodule on a local GPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from glm_artifact import checkpoint_identity, runtime_identity
from glm_diagnose import difference
from glm_tp_check import evaluate
from minisgl.models.glm5_flash import Glm5FlashForCausalLM, Linear
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import load_glm_weights


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tensor-output", type=Path)
    p.add_argument(
        "--backends", nargs="+", choices=("reference", "native"), default=["reference", "native"]
    )
    p.add_argument("--strict-gemm", action="store_true")
    p.add_argument(
        "--fp32-linear",
        action="store_true",
        help="Diagnostic only: FP32 linear accumulation, then cast to original dtype",
    )
    a = p.parse_args()
    if a.tensor_output:
        a.tensor_output.mkdir(parents=True, exist_ok=True)
        if any(a.tensor_output.iterdir()):
            raise ValueError("Tensor output directory must be empty")
    if a.strict_gemm:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    config = GlmConfig.from_hf(json.loads((a.model / "config.json").read_text()))
    fixture = json.loads((a.model / "diagnostic.json").read_text())
    ids = torch.tensor(fixture["input_ids"])
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Glm5FlashForCausalLM(config, 0, 1)
    load_glm_weights(model, a.model, "cuda")
    if a.fp32_linear:
        for module in model.modules():
            if isinstance(module, Linear):
                assert module.size == 1
                module.forward = lambda x, layer=module: torch.nn.functional.linear(
                    x.float(), layer.weight.float()
                ).to(layer.weight.dtype)
    trace = []
    handles = [
        module.register_forward_hook(
            lambda _m, _a, out, key=name: trace.append((key, out.detach().cpu().clone()))
        )
        for name, module in model.named_modules()
        if name.startswith("model.layers.")
    ]
    report = {
        "scope": fixture["scope"],
        "source_checkpoint": fixture["source_checkpoint"],
        "gpu": torch.cuda.get_device_name(),
        "tp": 1,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "fp32_linear_diagnostic": a.fp32_linear,
        "checkpoint_identity": checkpoint_identity(a.model),
        "config_sha256": hashlib.sha256((a.model / "config.json").read_bytes()).hexdigest(),
        "input_ids": ids.tolist(),
        "random_seed": 0,
        "runtime": runtime_identity(torch),
        "cases": {},
    }
    for backend in a.backends:
        trace.clear()
        whole = evaluate(model, ids, [len(ids)], backend)
        first = dict(trace)
        trace.clear()
        counts = [64] * (len(ids) // 64) + ([len(ids) % 64] if len(ids) % 64 else [])
        chunked = evaluate(model, ids, counts, backend)
        if a.tensor_output:
            layer_names = [f"model.layers.{i}" for i in range(config.num_layers)]
            torch.save(
                {
                    "ids": ids,
                    "whole": whole,
                    "chunked": chunked,
                    "whole_layers": {name: first[name] for name in layer_names},
                    "chunked_layers": {
                        name: torch.cat([out for key, out in trace if key == name])
                        for name in layer_names
                    },
                },
                a.tensor_output / f"{backend}.pt",
            )
        stages = []
        for name, full in first.items():
            partial = torch.cat([out for key, out in trace if key == name])
            stages.append({"module": name, "shape": list(full.shape), **difference(full, partial)})
        report["cases"][backend] = {
            "outputs": {
                key: difference(whole[key], chunked[key]) for key in whole if whole[key].numel()
            },
            "submodules": stages,
        }
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({"backend": backend, "outputs": report["cases"][backend]["outputs"]}),
            flush=True,
        )
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    main()
