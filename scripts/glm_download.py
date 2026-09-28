"""CPU-only, revision-pinned checkpoint preparation on a persistent volume."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import validate_glm_metadata
from safetensors import safe_open

REPO = "zai-org/GLM-5.3-Flash-BF16"
REVISION = "a5b45eb41df6402735dedc900be14a42e8d5e538"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    Path("/models/glm53-bf16/READY.json").unlink(missing_ok=True)
    path = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            local_dir="/models/glm53-bf16",
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.model",
                "*.jinja",
                "*.txt",
                "README.md",
                "LICENSE*",
            ],
            max_workers=args.workers,
        )
    )
    config = GlmConfig.from_hf(json.loads((path / "config.json").read_text()))
    entries = []
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                tensor = reader.get_slice(name)
                entries.append((name, file.name, tensor.get_shape(), tensor.get_dtype()))
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Glm5FlashForCausalLM(config, 0, 8)
    report = validate_glm_metadata(
        model,
        entries,
        json.loads((path / "model.safetensors.index.json").read_text())["weight_map"],
    )
    report.update(repo=REPO, revision=REVISION, checkpoint=str(path), status="READY")
    (path / "READY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
