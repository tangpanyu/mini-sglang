"""Align the complete trained three-layer Mini path to the SGLang oracle.

Run in the oracle's Python environment. Mini owns its model, weights, requests
and state pool; only primitives, fusion, layouts and precision are aligned. No
SGLang model forward is called to generate Mini's result.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from glm_artifact import checkpoint_identity, runtime_identity
from glm_operator_ablate import difference, load_oracle
from glm_prefix_compare import metrics
from glm_prefix_repeat_check import source_identity
from glm_tp_check import evaluate
from minisgl.layers import glm_ops as ops
from minisgl.models.glm5_flash import KDA, MLP, Glm5FlashForCausalLM, Norm
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import load_glm_weights


def require_same_runtime(actual, expected):
    for key in (
        "python",
        "torch_cuda",
        "gpu",
        "allow_tf32",
        "allow_bf16_reduced_precision_reduction",
        "float32_matmul_precision",
    ):
        if actual[key] != expected[key]:
            raise ValueError(f"Runtime not aligned: {key}")
    for package in ("torch", "triton", "transformers"):
        if actual["packages"][package] != expected["packages"][package]:
            raise ValueError(f"Package not aligned: {package}")


def alignment_passed(result):
    return all(
        result[f"{mode}_logits_vs_sglang"]["bitwise_equal"]
        and len(result[f"{mode}_layers_vs_sglang"]) == 3
        and all(x["bitwise_equal"] for x in result[f"{mode}_layers_vs_sglang"])
        for mode in ("whole", "chunk")
    )


def load_fla(directory):
    """Use the original FLA Python source without installing into the oracle env."""
    spec = importlib.util.spec_from_file_location(
        "fla", directory / "__init__.py", submodule_search_locations=[str(directory)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["fla"] = module
    spec.loader.exec_module(module)


@contextmanager
def aligned_path(model):
    from sglang.kernels.ops.attention.dsv4 import silu_and_mul_clamp
    from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated
    from sglang.kernels.ops.attention.fla.kda import chunk_kda
    from sglang.kernels.ops.layernorm.mhc import hc_contract, hc_expand, hc_post, hc_pre
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
    from sglang.srt.layers.layernorm import rmsnorm
    from sglang.srt.layers.vocab_parallel_embedding import pad_vocab_size

    c = model.config
    if model.tp_size != 1 or c.dsa_layers or any(x != "dense" for x in c.mlp_layer_types):
        raise ValueError("Alignment currently requires TP1 KDA/dense-only diagnostic")
    methods = []
    original_mhc = (ops.mhc_pre, ops.mhc_post)

    def replace(module, function):
        methods.append((module, module.forward))
        module.forward = MethodType(function, module)

    def pre(x, fn, scale, base, config, native=False):
        y, comb, post, fused = hc_pre(
            x.flatten(1),
            fn,
            scale,
            base,
            config.hc_mult,
            config.rms_norm_eps,
            config.hc_eps,
            config.hc_sinkhorn_iters,
        )
        if fused:
            raise RuntimeError("Unexpected fused mHC norm; oracle uses the Torch mHC path")
        return y, post, comb.reshape(-1, config.hc_mult, config.hc_mult)

    def post(y, residual, post_mix, comb, native=False):
        return hc_post(y, residual.flatten(1), post_mix, comb.flatten(1), c.hc_mult).reshape_as(
            residual
        )

    def norm(self, x):
        return rmsnorm(x, self.weight, self.eps)

    def mlp_forward(self, x, native=False):
        packed = F.linear(x, self._align_gate_up)
        intermediate = torch.empty((len(x), packed.shape[-1] // 2), device=x.device, dtype=x.dtype)
        silu_and_mul_clamp(packed, intermediate, float(self.limit))
        return F.linear(intermediate, self.down_proj.weight)

    def kda_forward(self, x, state, pool, layer_id, native):
        config, heads, dim = self.c, self.heads, self.c.linear_head_dim
        packed = F.linear(x, self._align_qkvbfg)
        mixed, raw_beta, fg_a = packed.split((3 * heads * dim, heads, 2 * dim), dim=-1)
        raw_gate, out_gate = torch.bmm(
            fg_a.view(-1, 2, dim).transpose(0, 1), self._align_fg_b.transpose(-1, -2)
        )
        row, slot = pool.kda_map[layer_id], state.mamba_pool_idx
        # Match SGLang's [slot,history,channel] storage and transposed conv view.
        conv_state = pool.conv[row, slot].T.contiguous()[None].transpose(-1, -2)
        bounds = torch.tensor([0, len(x)], dtype=torch.int32, device=x.device)
        indices = torch.zeros(1, dtype=torch.int32, device=x.device)
        qkv = causal_conv1d_fn(
            mixed.T,
            self._align_conv,
            None,
            conv_state,
            query_start_loc=bounds,
            seq_lens_cpu=[len(x)],
            cache_indices=indices,
            has_initial_state=torch.tensor([state.length > 0], device=x.device),
            activation="silu",
        ).T
        pool.conv[row, slot].copy_(conv_state[0])
        q, k, v = [part.unflatten(-1, (heads, dim))[None] for part in qkv.chunk(3, -1)]
        recurrent = pool.recurrent[row, slot].transpose(-1, -2).contiguous()[None]
        y = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=raw_gate[None].unflatten(-1, (heads, dim)),
            beta=raw_beta[None],
            initial_state=recurrent,
            initial_state_indices=indices,
            cu_seqlens=bounds,
            use_qk_l2norm_in_kernel=True,
            A_log=self.A_log.reshape(1, 1, heads, 1),
            dt_bias=self.dt_bias.reshape(heads, dim),
            lower_bound=config.linear_lower_bound,
            beta_is_raw=True,
        )
        pool.recurrent[row, slot].copy_(recurrent[0].transpose(-1, -2))
        y = (
            rms_norm_gated(
                y,
                out_gate.unflatten(-1, (heads, dim)),
                self.o_norm.weight,
                None,
                activation="sigmoid",
                eps=config.rms_norm_eps,
            )
            .squeeze(0)
            .flatten(-2)
        )
        return F.linear(y, self.o_proj.weight)

    def head_forward(self, x):
        return torch.matmul(x.to(self.weight.dtype), self._align_padded_weight.T)[:, : c.vocab_size]

    original_tokens = model.forward_tokens

    def forward_tokens(self, input_ids, reqs, pool, page_table, out_loc, backend=None):
        offsets = [0]
        for req in reqs:
            offsets.append(offsets[-1] + req.extend_len)
        if offsets[-1] != len(input_ids):
            raise ValueError("Packed token count differs")
        # Same F.embedding / repeat / contract operations as the TP1 oracle.
        x = F.embedding(input_ids.long(), self.model.embed_tokens.weight)
        x = hc_expand(x, c.hc_mult).unflatten(-1, (c.hc_mult, c.hidden_size))
        states = [req.kv for req in reqs]
        for layer in self.model.layers:
            x = layer(x, states, pool, reqs, offsets, page_table, out_loc, True)
        x = self.model.norm(hc_contract(x.flatten(1), c.hc_mult))
        logits = self.lm_head(x).float()
        for state, req in zip(states, reqs):
            state.length = req.device_len
        return logits

    try:
        for module in model.modules():
            if isinstance(module, KDA):
                module._align_qkvbfg = torch.cat(
                    [
                        getattr(module, n).weight
                        for n in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")
                    ]
                )
                module._align_fg_b = torch.stack((module.f_b_proj.weight, module.g_b_proj.weight))
                module._align_conv = torch.cat(
                    [getattr(module, n).weight for n in ("q_conv1d", "k_conv1d", "v_conv1d")]
                ).squeeze(1)
                replace(module, kda_forward)
            elif isinstance(module, MLP):
                module._align_gate_up = torch.cat((module.gate_proj.weight, module.up_proj.weight))
                replace(module, mlp_forward)
            elif isinstance(module, Norm):
                replace(module, norm)
        model.lm_head._align_padded_weight = F.pad(
            model.lm_head.weight, (0, 0, 0, pad_vocab_size(c.vocab_size) - c.vocab_size)
        )
        replace(model.lm_head, head_forward)
        model.forward_tokens = MethodType(forward_tokens, model)
        ops.mhc_pre, ops.mhc_post = pre, post
        yield
    finally:
        model.forward_tokens = original_tokens
        ops.mhc_pre, ops.mhc_post = original_mhc
        for module, original in reversed(methods):
            module.forward = original
        for module in model.modules():
            for name in tuple(vars(module)):
                if name.startswith("_align_"):
                    delattr(module, name)


@torch.inference_mode()
def main(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    sg_runtime = json.loads((args.oracle / "sglang-whole-a/prompt-0/runtime.json").read_text())
    for key, value in sg_runtime["environment"].items():
        if key != "SGLANG_RUN_ID":
            os.environ[key] = value
    runtime = runtime_identity(torch)
    require_same_runtime(runtime, sg_runtime)
    repo = Path(__file__).resolve().parents[1]
    sources, patch = source_identity(repo, args.sglang_source)
    (root / "sglang-python.patch").write_bytes(patch)
    shutil.copy2(__file__, root / "executed-glm_align_path.py")
    identity = checkpoint_identity(args.model)
    config_hash = hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
    fixture = json.loads((args.model / "diagnostic.json").read_text())
    ids = torch.tensor(fixture["input_ids"])
    oracle = load_oracle(args.oracle, identity, ids.tolist(), config_hash)
    previous = json.loads((args.oracle / "report.json").read_text())
    assert (
        sources["sglang_source_sha256"]
        == previous["manifest"]["sources_before"]["sglang_source_sha256"]
    )
    config = GlmConfig.from_hf(json.loads((args.model / "config.json").read_text()))
    if config.num_layers != 3 or config.vocab_size != 20 or len(ids) != 134:
        raise ValueError(
            "This diagnostic requires the original three-layer, 20-row, 134-token piece"
        )
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Glm5FlashForCausalLM(config, 0, 1)
    load_glm_weights(model, args.model, "cuda")
    load_fla(args.fla_source)
    trace = []
    handles = [
        layer.register_forward_hook(
            lambda _m, _a, out, i=i: trace.append((i, out.detach().cpu().clone()))
        )
        for i, layer in enumerate(model.model.layers)
    ]
    report = {
        "status": "RUNNING",
        "runtime": runtime,
        "oracle_runtime": sg_runtime,
        "checkpoint_identity": identity,
        "config_sha256": config_hash,
        "input_ids": ids.tolist(),
        "vocabulary_rows": fixture["vocabulary_rows"],
        "sources_before": sources,
        "variants": {},
        "fla_source": str(args.fla_source),
        "limits": [
            "Three trained KDA/dense layers, TP1, 20 selected vocabulary rows",
            "Mini retains its model, weight loading, request state and GlmPool; no SGLang model forward used",
            "No DSA/MoE/TP or full-model 18.60 acceptance",
        ],
    }
    original = torch.load(args.oracle / "mini-native-a/native.pt", weights_only=True)
    try:
        for variant in ("same_env_native", "same_env_aligned"):
            tensors = {}
            from contextlib import nullcontext

            with aligned_path(model) if variant == "same_env_aligned" else nullcontext():
                for mode, counts in (("whole", [134]), ("chunk", [64, 64, 6])):
                    trace.clear()
                    tensors[mode] = evaluate(model, ids, counts, "native")
                    tensors[f"{mode}_layers"] = {
                        str(i): torch.cat([x for j, x in trace if j == i]) for i in range(3)
                    }
            torch.save(tensors, root / f"{variant}.pt")
            result = {
                "whole_vs_chunk": metrics(tensors["whole"]["logits"], tensors["chunk"]["logits"])
            }
            for mode, old_mode in (("whole", "whole"), ("chunk", "chunked")):
                result[f"{mode}_vs_sglang"] = metrics(tensors[mode]["logits"], oracle[mode])
                result[f"{mode}_logits_vs_sglang"] = difference(
                    tensors[mode]["logits"], oracle[mode]
                )
                result[f"{mode}_vs_original_mini"] = {
                    k: difference(v, original[old_mode][k]) for k, v in tensors[mode].items()
                }
                expected_layers = []
                directory = args.oracle / f"sglang-{mode}-a/prompt-0/layers"
                for i in range(3):
                    expected = torch.cat(
                        [
                            torch.load(p, weights_only=True)["hidden_states"]
                            for p in sorted(directory.glob(f"layer-{i:02d}-*.pt"))
                        ]
                    )
                    actual = tensors[f"{mode}_layers"][str(i)]
                    if i == 2:
                        actual = actual.mean(1)
                    expected_layers.append(difference(actual.reshape_as(expected), expected))
                result[f"{mode}_layers_vs_sglang"] = expected_layers
            report["variants"][variant] = result
            (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "variant": variant,
                        "whole": result["whole_vs_sglang"],
                        "chunk": result["chunk_vs_sglang"],
                    }
                ),
                flush=True,
            )
        after, _ = source_identity(repo, args.sglang_source)
        report["sources_after"] = after
        assert after == sources
        aligned = report["variants"]["same_env_aligned"]
        report["status"] = (
            "PASS_ALIGNED_THREE_LAYER_PATH" if alignment_passed(aligned) else "DIFFERENCE_REMAINS"
        )
    except Exception as error:
        report["status"] = "FAILED_EXECUTION"
        report["error"] = repr(error)
        raise
    finally:
        for handle in handles:
            handle.remove()
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sglang-source", type=Path, default=Path("/home/tpy/reps/sglang"))
    parser.add_argument(
        "--fla-source",
        type=Path,
        default=Path("/home/tpy/miniconda3/envs/mini-sglang/lib/python3.12/site-packages/fla"),
    )
    main(parser.parse_args())
