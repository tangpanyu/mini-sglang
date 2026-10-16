"""Block-scaled E4M3 W8A8 contract and readable numerical references.

Stored weight_scale_inv is a *dequantization multiplier*, despite its name.
Weights use 128x128 blocks; activations use one scale per token/128 channels.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

BLOCK = 128
DTYPE = torch.float8_e4m3fn
MAX = 448.0


@dataclass(frozen=True)
class Fp8Config:
    ignored: tuple[str, ...] = ()

    @classmethod
    def from_hf(cls, raw):
        expected = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [BLOCK, BLOCK],
        }
        for key, value in expected.items():
            if raw.get(key) != value:
                raise ValueError(
                    f"Unsupported FP8 setting {key}={raw.get(key)!r}; expected {value}"
                )
        ignored = raw.get("modules_to_not_convert", [])
        if not isinstance(ignored, (list, tuple)) or any(not isinstance(n, str) for n in ignored):
            raise ValueError("FP8 modules_to_not_convert must contain module names")
        return cls(tuple(ignored))

    def to_hf_dict(self):
        return {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [BLOCK, BLOCK],
            "modules_to_not_convert": list(self.ignored),
        }

    def excludes(self, name):
        # Full module prefixes and bare component names used by the official config.
        return any(
            name == p or name.startswith(p + ".") or ("." not in p and p in name.split("."))
            for p in self.ignored
        )


def quantize_activation(x):
    """Reference dynamic per-token/group quantization, including a masked tail."""
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError("Expected a [tokens, channels] activation")
    rows, width = x.shape
    groups = (width + BLOCK - 1) // BLOCK
    padded = F.pad(x.float(), (0, groups * BLOCK - width)).reshape(rows, groups, BLOCK)
    scale = padded.abs().amax(-1).clamp_min(1e-10) / MAX
    q = (padded / scale[..., None]).clamp(-MAX, MAX).to(DTYPE)
    return q.reshape(rows, groups * BLOCK)[:, :width].contiguous(), scale


def quantize_weight(weight):
    """Fixture utility: block-quantize one matrix, never an entire loaded model."""
    n, k = weight.shape
    nr, kr = (n + BLOCK - 1) // BLOCK, (k + BLOCK - 1) // BLOCK
    blocks = F.pad(weight.float(), (0, kr * BLOCK - k, 0, nr * BLOCK - n))
    blocks = blocks.reshape(nr, BLOCK, kr, BLOCK)
    scales = blocks.abs().amax((1, 3)).clamp_min(1e-10) / MAX
    q = (blocks / scales[:, None, :, None]).clamp(-MAX, MAX).to(DTYPE)
    return q.reshape(nr * BLOCK, kr * BLOCK)[:n, :k].contiguous(), scales


def dequantize_weight(weight, scale):
    n, k = weight.shape
    return weight.float() * scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:n, :k]


def native_available(x):
    return x.is_cuda and torch.cuda.get_device_capability(x.device)[0] >= 9


def _validate(x, weight, scale):
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("FP8 linear expects X[M,K], W[N,K]")
    if weight.dtype != DTYPE or scale.dtype != torch.float32:
        raise ValueError("FP8 weights require E4M3 with FP32 scales")
    if scale.shape != ((weight.shape[0] + 127) // 128, (weight.shape[1] + 127) // 128):
        raise ValueError("Invalid FP8 block scale shape")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("FP8 linear requires a floating activation, not prequantized input")
    if x.device != weight.device or x.device != scale.device:
        raise ValueError("FP8 tensors must be on the same device")


def linear(x, weight, scale, backend="auto", output_dtype=None):
    _validate(x, weight, scale)
    if backend not in ("auto", "reference", "native"):
        raise ValueError(f"Unknown FP8 backend {backend}")
    use_native = native_available(x) if backend == "auto" else backend == "native"
    if use_native:
        if not native_available(x):
            raise ValueError("Native FP8 requires an NVIDIA SM90+ GPU")
        from minisgl.kernel.glm.fp8 import linear as kernel

        return kernel(x, weight, scale, output_dtype)
    q, s = quantize_activation(x)
    # Scale after each 128-wide dot, just like the native block-scaled GEMM.
    # Reconstructing two FP32 matrices first adds different rounding points.
    result = torch.zeros((len(x), len(weight)), device=x.device, dtype=torch.float32)
    row_scales = scale.repeat_interleave(BLOCK, 0)[: len(weight)]
    for group in range(s.shape[1]):
        span = slice(group * BLOCK, (group + 1) * BLOCK)
        dot = F.linear(q[:, span].float(), weight[:, span].float())
        result += dot * s[:, group, None] * row_scales[None, :, group]
    return result.to(output_dtype or x.dtype)


def experts(
    x,
    gate_up,
    down,
    gate_scale,
    down_scale,
    indices,
    weights,
    limit,
    backend="auto",
    output_dtype=None,
):
    if backend not in ("auto", "reference", "native"):
        raise ValueError(f"Unknown FP8 backend {backend}")
    if backend == "native" or (backend == "auto" and native_available(x)):
        if not native_available(x):
            raise ValueError("Native FP8 requires an NVIDIA SM90+ GPU")
        from minisgl.kernel.glm.fp8 import experts as kernel

        return kernel(
            x, gate_up, down, gate_scale, down_scale, indices, weights, limit, output_dtype
        )
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(len(gate_up)):
        tokens, choice = torch.where(indices == expert)
        if tokens.numel() == 0:
            continue
        g, u = linear(x[tokens], gate_up[expert], gate_scale[expert], "reference").chunk(2, -1)
        y = F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)
        y = linear(y, down[expert], down_scale[expert], "reference", output_dtype).float()
        result.index_add_(0, tokens, y * weights[tokens, choice, None])
    return result.to(output_dtype or x.dtype)
