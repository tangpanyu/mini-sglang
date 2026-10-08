"""Stdlib-only checkpoint provenance shared by isolated framework environments."""

import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def runtime_identity(torch):
    """Record the actual worker's software, GPU and precision settings."""
    versions = {}
    for package in ("torch", "triton", "transformers", "fla-core", "sglang", "sgl-kernel"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    device = torch.cuda.current_device()
    return {
        "python": sys.executable,
        "packages": versions,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "allow_bf16_reduced_precision_reduction": (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "environment": {
            key: value
            for key, value in sorted(os.environ.items())
            if key.startswith(("FLA_", "SGLANG_"))
            or key in ("PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG")
        },
    }


def checkpoint_identity(directory):
    directory = Path(directory)
    ready = directory / "READY.json"
    if ready.is_file():
        data = json.loads(ready.read_text())
        return {
            "repo": data["repo"],
            "revision": data["revision"],
            "index_sha256": hashlib.sha256(
                (directory / "model.safetensors.index.json").read_bytes()
            ).hexdigest(),
        }
    files = sorted(directory.glob("*.safetensors"))
    # Local trained-prefix diagnostics are larger than 1 GiB. Still avoid
    # re-hashing a full hundreds-of-GB checkpoint in each GPU worker.
    if sum(f.stat().st_size for f in files) > 4 * 1024**3:
        raise ValueError("Large checkpoints require the revision-pinned CPU preparation READY.json")
    hashes = {}
    for path in files:
        with path.open("rb") as handle:
            hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"file_sha256": hashes}
