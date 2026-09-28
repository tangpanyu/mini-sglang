"""Small functional isolates for the official prefill/chunk mismatch, no profiling."""

import json
from dataclasses import replace

import torch
from glm_tp_check import evaluate
from minisgl.layers import glm_ops as ops
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig


def difference(a, b):
    return {
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        "max_abs": float((a.float() - b.float()).abs().max()),
        "mean_abs": float((a.float() - b.float()).abs().mean()),
    }


@torch.inference_mode()
def main():
    torch.manual_seed(53)
    device, dtype = "cuda", torch.bfloat16
    report = {
        "gpu": torch.cuda.get_device_name(),
        "scope": "Synthetic functional isolates; not official acceptance",
    }
    # Real official TP8 KDA head count and head dimension, with slow and fast gates.
    for decay in (-5.0, -0.01):
        q, k, v = [torch.randn(134, 8, 128, device=device, dtype=dtype) for _ in range(3)]
        g = torch.full(q.shape, decay, device=device, dtype=torch.float32)
        beta = torch.rand(134, 8, device=device, dtype=dtype)
        a = torch.zeros(8, 128, 128, device=device)
        b, c = a.clone(), a.clone()
        whole = ops.kda(q, k, v, g, beta, a, True)
        pieces = [
            ops.kda(q[i:j], k[i:j], v[i:j], g[i:j], beta[i:j], b, True)
            for i, j in ((0, 64), (64, 128), (128, 134))
        ]
        reference = ops.kda(q, k, v, g, beta, c, False)
        report[f"kda_decay_{decay}"] = {
            "chunk": difference(whole, torch.cat(pieces)),
            "reference": difference(whole, reference),
            "state": difference(a, b),
        }
    # Candidate widths pad to 64/128/192; the old pruning fixture never used 192.
    q = torch.randn(134, 8, 512, device=device, dtype=dtype) * 0.1
    backing = torch.randn(143, 512, device=device, dtype=dtype)
    backing[0] = float("nan")
    latent = backing[1:]
    locations = torch.arange(134, device=device)[None].expand(134, -1).clone()
    locations.masked_fill_(locations > torch.arange(134, device=device)[:, None], -1)
    whole = ops.sparse_attention(q, latent, locations, 256**-0.5, True)
    pieces = [
        ops.sparse_attention(q[i:j], latent, locations[i:j, :j].contiguous(), 256**-0.5, True)
        for i, j in ((0, 64), (64, 128), (128, 134))
    ]
    reference = ops.sparse_attention(q, latent, locations, 256**-0.5, False)
    report["sparse_width_and_negative_sentinel"] = {
        "chunk": difference(whole, torch.cat(pieces)),
        "reference": difference(whole, reference),
    }
    torch.set_default_dtype(dtype)
    for layers in (1, 4, 45):
        c = GlmConfig(num_layers=layers, index_topk=2048)
        if layers == 1:
            c = replace(c, layer_types=("deepseek_sparse_attention",))
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(c)
        model.initialize_dummy(device)
        ids = torch.arange(134) % c.vocab_size
        traces = []
        handles = [
            layer.register_forward_hook(
                lambda _m, _a, out, i=i: traces.append((i, out.cpu().float()))
            )
            for i, layer in enumerate(model.model.layers)
        ]
        whole = evaluate(model, ids, [134], "native")
        first = dict(traces)
        traces.clear()
        chunked = evaluate(model, ids, [64, 64, 6], "native")
        layer_errors = [
            difference(first[i], torch.cat([out for layer_id, out in traces if layer_id == i]))
            for i in range(layers)
        ]
        report[f"model_{layers}_layers"] = {
            key: difference(whole[key], chunked[key])
            for key in ("logits", "recurrent", "conv", "index")
            if whole[key].numel()
        }
        report[f"model_{layers}_layers"]["layer_outputs"] = layer_errors
        for handle in handles:
            handle.remove()
        del model
    print("DIAGNOSIS=" + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
