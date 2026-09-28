"""Audit official shard headers on CPU, without downloading tensor payloads."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import torch
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import validate_glm_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="zai-org/GLM-5.3-Flash-BF16")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--directory", type=Path, default=Path("artifacts/glm/audit"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--tp", default="1,2,8")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    headers_path, config_path = (args.directory / n for n in ("headers.json", "config.json"))
    if not args.offline:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        revision = api.model_info(args.repo, revision=args.revision).sha
        config_path.write_bytes(
            Path(hf_hub_download(args.repo, "config.json", revision=revision)).read_bytes()
        )
        metadata = api.get_safetensors_metadata(args.repo, revision=revision)
        headers_path.write_text(
            json.dumps(
                {"repo": args.repo, "revision": revision, "metadata": dataclasses.asdict(metadata)}
            )
        )
    document = json.loads(headers_path.read_text())
    metadata = document["metadata"]
    config = GlmConfig.from_hf(json.loads(config_path.read_text()))
    entries = [
        (name, file, tensor["shape"], tensor["dtype"])
        for file, header in metadata["files_metadata"].items()
        for name, tensor in header["tensors"].items()
    ]
    results = []
    torch.set_default_dtype(torch.bfloat16)
    for size in map(int, args.tp.split(",")):
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(config, 0, size)
        results.append(validate_glm_metadata(model, entries, metadata["weight_map"]))
        del model
    report = {
        "repo": document["repo"],
        "revision": document["revision"],
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "headers_sha256": hashlib.sha256(headers_path.read_bytes()).hexdigest(),
        "shards": len(metadata["files_metadata"]),
        "all_tensor_count": len(entries),
        "checkpoint_bytes": metadata["metadata"]["total_size"],
        "checks": results,
        "status": "PASS",
        "scope": "Name/shape/dtype/index audit only; no tensor payloads or inference",
    }
    (args.directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
