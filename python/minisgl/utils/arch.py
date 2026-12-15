from __future__ import annotations

from functools import lru_cache
from typing import Tuple


@lru_cache(maxsize=None)
def _get_torch_cuda_version() -> Tuple[int, int] | None:
    import torch
    import torch.version

    if not torch.cuda.is_available() or not torch.version.cuda:
        return None
    return torch.cuda.get_device_capability()


def is_arch_supported(major: int, minor: int = 0) -> bool:
    arch = _get_torch_cuda_version()
    if arch is None:
        return False
    return arch >= (major, minor)


def is_sm90_supported() -> bool:
    return is_arch_supported(9, 0)


def is_sm100_supported() -> bool:
    return is_arch_supported(10, 0)


def resolve_sm90_backend(backend: str, device) -> str:
    """Keep CPU fixtures usable and require native kernels for CUDA auto."""
    if backend == "reference" or (backend == "auto" and device.type == "cpu"):
        return "reference"
    if backend not in ("auto", "native"):
        raise ValueError(f"Unknown backend {backend!r}. Choose auto, native or reference.")

    import torch

    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 9:
        raise ValueError(
            "Native execution requires an NVIDIA SM90+ GPU. "
            "Select reference explicitly for a numerical comparison."
        )
    return "native"
