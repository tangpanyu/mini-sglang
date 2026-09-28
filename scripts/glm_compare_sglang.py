"""Compare full-vocabulary teacher-forced distributions from two frameworks."""

import argparse
import json
from pathlib import Path

import torch


def compare_raw(teacher, mini, oracle, baseline, atol=0.03):
    assert teacher["prompts"] and all(teacher["prompts"]), "Empty teacher corpus"
    assert teacher["prompts"] == oracle["prompts"] == baseline["prompts"], "Input token IDs differ"
    assert mini["config_sha256"] == baseline["config_sha256"], "Source config differs"
    assert mini["checkpoint_identity"] == baseline["checkpoint_identity"], (
        "Checkpoint weights differ"
    )
    errors, normalized_errors = [], []
    assert len(teacher["logits"]) == len(teacher["prompts"])
    assert len(mini["first"]) == len(mini["repeat"]) == len(teacher["prompts"])
    assert len(baseline["first"]) == len(baseline["repeat"]) == len(teacher["prompts"])
    for index, (actual, expected) in enumerate(
        zip(teacher["logits"], oracle["logits"], strict=True)
    ):
        assert actual.ndim == 2 and actual.shape[0] == len(teacher["prompts"][index])
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
        errors.append(float((actual - expected).abs().max()))
        normalized_errors.append(
            float((actual.log_softmax(-1) - expected.log_softmax(-1)).abs().max())
        )
        expected_ids = baseline["first"][index]["output_ids"]
        assert mini["first"][index]["token_ids"] == expected_ids
        assert mini["repeat"][index]["token_ids"] == expected_ids
        assert baseline["repeat"][index]["output_ids"] == expected_ids
        assert baseline["repeat"][index]["meta_info"]["cached_tokens"] > 0
    return {
        "status": "PASS",
        "scope": "Same-weight full-vocabulary raw logits and greedy/prefix",
        "max_raw_logit_errors": errors,
        "max_logprob_errors": normalized_errors,
        "atol": atol,
        "rtol": 0,
        "raw_logits_compared": True,
        "official_checkpoint": mini["checkpoint_identity"].get("repo")
        == "zai-org/GLM-5.3-Flash-BF16",
        "checkpoint_identity": mini["checkpoint_identity"],
        "sglang_repeat_hits": [r["meta_info"]["cached_tokens"] for r in baseline["repeat"]],
    }


def compare(teacher, mini, baseline, atol=0.03):
    assert teacher["prompts"] == baseline["prompts"], "Input token IDs differ"
    assert mini["config_sha256"] == baseline["config_sha256"], "Source config differs"
    assert mini["checkpoint_identity"] == baseline["checkpoint_identity"], (
        "Checkpoint weights differ"
    )
    errors = []
    for i, (raw, item) in enumerate(zip(teacher["logits"], baseline["first"], strict=True)):
        metadata = item["meta_info"]
        # Prompt input_token_ids_logprobs has no distribution before token 0.
        # Positions 1..L-1 predict prompt tokens; first output predicts token L.
        rows = metadata["input_token_ids_logprobs"][1:] + metadata["output_token_ids_logprobs"][:1]
        assert len(rows) == len(raw)
        expected = torch.tensor([[entry[0] for entry in row] for row in rows])
        assert all([entry[1] for entry in row] == list(range(raw.shape[-1])) for row in rows)
        actual = raw.log_softmax(-1)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
        errors.append(float((actual - expected).abs().max()))
        assert mini["first"][i]["token_ids"] == item["output_ids"]
        assert mini["repeat"][i]["token_ids"] == baseline["repeat"][i]["output_ids"]
    return {
        "status": "PASS",
        "scope": "Same-weight tiny full-vocabulary normalized logits and greedy/prefix",
        "max_logprob_errors": errors,
        "atol": atol,
        "rtol": 0,
        "raw_logits_compared": False,
        "official_checkpoint": False,
        "checkpoint_identity": mini["checkpoint_identity"],
        "sglang_repeat_hits": [r["meta_info"].get("cached_tokens") for r in baseline["repeat"]],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mini", type=Path, required=True)
    p.add_argument("--sglang", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sglang-raw", type=Path)
    a = p.parse_args()
    teacher = torch.load(a.mini / "teacher.pt", weights_only=True)
    mini = json.loads((a.mini / "report.json").read_text())
    baseline = json.loads(a.sglang.read_text())
    if a.sglang_raw:
        report = compare_raw(teacher, mini, torch.load(a.sglang_raw, weights_only=True), baseline)
    else:
        report = compare(teacher, mini, baseline)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
