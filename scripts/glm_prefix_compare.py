"""Compare saved trained-prefix diagnostics, without loading a model or using a GPU.

The exported vocabulary has only 20 selected rows. Its probabilities are a
conditional distribution over those rows, not the full official vocabulary.
"""

import argparse
import json
from pathlib import Path

import torch


def metrics(actual, expected):
    assert actual.shape == expected.shape and actual.ndim == 2
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    a, b = actual.double(), expected.double()
    delta = a - b
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    pa, pb = la.exp(), lb.exp()
    mismatch = (a.argmax(-1) != b.argmax(-1)).nonzero().flatten()
    kl = (pb * (lb - la)).sum(-1)
    tv = (pa - pb).abs().sum(-1) / 2
    centered = delta - delta.mean(-1, keepdim=True)
    return {
        "shape": list(a.shape),
        "finite": True,
        "raw_max_abs": float(delta.abs().max()),
        "raw_mean_abs": float(delta.abs().mean()),
        "raw_atol_0_03_rtol_0_pass": bool((delta.abs() <= 0.03).all()),
        "centered_max_abs": float(centered.abs().max()),
        "logprob_max_abs": float((la - lb).abs().max()),
        "probability_max_abs": float((pa - pb).abs().max()),
        "probability_mean_abs": float((pa - pb).abs().mean()),
        "total_variation_max": float(tv.max()),
        "total_variation_mean": float(tv.mean()),
        "kl_expected_to_actual_max": float(kl.max()),
        "kl_expected_to_actual_mean": float(kl.mean()),
        "top1_match_count": a.shape[0] - len(mismatch),
        "top1_total": a.shape[0],
        "top1_mismatches": [
            {
                "token_position": int(i),
                "actual": int(a[i].argmax()),
                "expected": int(b[i].argmax()),
                "expected_top2_logit_margin": float(b[i].topk(2).values.diff().abs()[0]),
            }
            for i in mismatch.tolist()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/glm"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    sglang, layers, baselines, chunk_rows = {}, {}, {}, {}
    for mode in ("whole", "chunk"):
        directory = root / f"trained-sglang-{mode}"
        teacher = torch.load(directory / "teacher.pt", weights_only=True)
        baselines[mode] = json.loads((root / f"trained-sglang-{mode}.json").read_text())
        assert teacher["prompts"] == baselines[mode]["prompts"]
        sglang[mode] = teacher["logits"][0]
        chunk_rows[mode] = [
            len(torch.load(p, weights_only=True))
            for p in sorted((directory / "prompt-0").glob("*.pt"))
        ]
        layers[mode] = []
        for i in range(3):
            pieces = [
                torch.load(p, weights_only=True)
                for p in sorted((directory / "prompt-0/layers").glob(f"layer-{i:02d}-*.pt"))
            ]
            assert pieces and all(p["residual"] is None for p in pieces)
            layers[mode].append(torch.cat([p["hidden_states"] for p in pieces]))
    assert chunk_rows == {"whole": [134], "chunk": [64, 64, 6]}, chunk_rows
    assert baselines["whole"]["checkpoint_identity"] == baselines["chunk"]["checkpoint_identity"]
    assert baselines["whole"]["config_sha256"] == baselines["chunk"]["config_sha256"]
    provenance = json.loads((root / "trained-alignment-provenance.json").read_text())
    assert (
        provenance["fixture"]["model.safetensors"]["sha256"]
        == baselines["whole"]["checkpoint_identity"]["file_sha256"]["model.safetensors"]
    )
    assert provenance["fixture"]["config.json"]["sha256"] == baselines["whole"]["config_sha256"]
    report = {
        "status": "DIAGNOSTIC_COMPLETE_NOT_OFFICIAL_ACCEPTANCE",
        "scope": "Trained layers 0..2; 20 selected vocabulary rows; TP1",
        "probability_scope": "Renormalized over 20 selected rows only, not the full model distribution",
        "metrics_dtype_device": "CPU FP64; no model computation changed",
        "checkpoint_identity": baselines["whole"]["checkpoint_identity"],
        "config_sha256": baselines["whole"]["config_sha256"],
        "provenance": provenance,
        "actual_sglang_prefill_rows": chunk_rows,
        "sglang_whole_vs_chunk": metrics(sglang["whole"], sglang["chunk"]),
        "sglang_greedy": {mode: b["first"][0]["output_ids"] for mode, b in baselines.items()},
        "sglang_prefix_hits": {
            mode: b["repeat"][0]["meta_info"]["cached_tokens"] for mode, b in baselines.items()
        },
        "mini": {},
        "limits": [
            "Mini greedy and cross-framework recurrent/conv states not compared in this experiment",
            "No DSA, MoE or TP collectives in the exported three-layer fixture",
            "Raw criterion retained; no new probability tolerance chosen after observing results",
        ],
    }
    for label, directory, backend in (
        ("mini_env_reference", "trained-prefix-alignment-mini", "reference"),
        ("mini_env_native", "trained-prefix-alignment-mini", "native"),
        ("sglang_env_reference", "trained-prefix-same-env", "reference"),
    ):
        data = torch.load(root / directory / f"{backend}.pt", weights_only=True)
        assert data["ids"].tolist() == baselines["whole"]["prompts"][0]
        result = {"whole_vs_chunk": metrics(data["whole"]["logits"], data["chunked"]["logits"])}
        for mini_mode, sg_mode in (("whole", "whole"), ("chunked", "chunk")):
            result[f"{mini_mode}_vs_sglang"] = metrics(data[mini_mode]["logits"], sglang[sg_mode])
            stage = []
            for i, expected in enumerate(layers[sg_mode]):
                actual = data[f"{mini_mode}_layers"][f"model.layers.{i}"]
                if i == 2:
                    actual = actual.mean(1)  # SGLang contracts mHC at the last layer boundary.
                actual = actual.reshape_as(expected)
                error = (actual.double() - expected.double()).abs()
                stage.append(
                    {
                        "layer": i,
                        "shape": list(actual.shape),
                        "max_abs": float(error.max()),
                        "mean_abs": float(error.mean()),
                    }
                )
            result[f"{mini_mode}_layers_vs_sglang"] = stage
        report["mini"][label] = result
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"output": str(args.output), "sglang_whole_vs_chunk": report["sglang_whole_vs_chunk"]}
        )
    )


if __name__ == "__main__":
    main()
