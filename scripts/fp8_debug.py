"""Step through GLM Linear's FP8 setup, activation quantization and block scaling.

Run: python scripts/fp8_debug.py --device cpu --backend reference
No checkpoint or server is needed. The default shape includes partial 128-wide blocks.
"""

import argparse

import torch
import torch.nn.functional as F
from minisgl.layers import fp8
from minisgl.models.glm5_flash import Linear


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--backend", choices=["reference", "native"], default="reference")
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    device = torch.device(args.device)
    if args.backend == "native" and (
        device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 9
    ):
        parser.error("Native FP8 requires SM90+; use --backend reference on CPU/RTX 3070")

    # 固定 CPU 随机源，让 CPU/CUDA 调试使用同一份输入。
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    tokens, outputs, inputs = 3, 137, 259
    x = (torch.randn(tokens, inputs, generator=generator) * 0.2).bfloat16().to(device)
    original_weight = torch.randn(outputs, inputs, generator=generator) * 0.05
    original_weight[:128, :128] *= 20  # 让不同块的 scale 明显不同。
    original_weight = original_weight.bfloat16().to(device)

    # 断点 1：F11 进入 enable_fp8，观察参数容器和 linear_method 的变化。
    layer = Linear(inputs, outputs).to(device)
    layer.enable_fp8()
    layer.fp8_backend = args.backend

    # 仅为这个独立例子现场量化权重；真实模型由 checkpoint 加载器填参数。
    weight_q, weight_scale = fp8.quantize_weight(original_weight)
    layer.weight.copy_(weight_q)
    layer.weight_scale_inv.copy_(weight_scale)

    # 断点 2：F11 沿 forward -> _quantized -> fp8.linear 进入真实算子。
    # reference 循环内观察 q、s、row_scales、group、span、dot、result。
    y = layer(x)

    # 独立核对：先按元素恢复两边的数值，再做 FP64 matmul。
    # 这是量化后数学结果的对照，不要求与原 BF16 权重计算完全相同。
    q, s = fp8.quantize_activation(x)
    activation_scales = s.repeat_interleave(fp8.BLOCK, dim=1)[:, :inputs]
    expanded_weight_scales = weight_scale.repeat_interleave(fp8.BLOCK, 0)
    expanded_weight_scales = expanded_weight_scales.repeat_interleave(fp8.BLOCK, 1)
    expanded_weight_scales = expanded_weight_scales[:outputs, :inputs]
    restored_x = q.double() * activation_scales.double()
    restored_weight = weight_q.double() * expanded_weight_scales.double()
    expected = F.linear(restored_x, restored_weight)
    baseline = F.linear(x.double(), original_weight.double())
    assert torch.isfinite(y).all(), "Nonfinite FP8 output"
    rtol, atol = (0.008, 0.02) if args.backend == "reference" else (0.016, 0.008)
    torch.testing.assert_close(y.double(), expected, rtol=rtol, atol=atol)

    # 断点 3：此处可同时查看输入、量化值、scale、恢复后的矩阵和输出。
    torch.set_printoptions(precision=6, linewidth=110)
    print(f"device={device}, backend={args.backend}, seed={args.seed}")
    print(f"x={tuple(x.shape)}, weight={tuple(weight_q.shape)}, output={tuple(y.shape)}")
    print(f"FP8 dtype={weight_q.dtype}, output dtype={y.dtype}")
    print("groups: [0:128], [128:256], [256:259] (tail)")
    print("activation scales [token, input group]:\n", s.cpu())
    print("weight scales [output block, input block]:\n", weight_scale.cpu())
    print("x[0, :8]:", x[0, :8].float().cpu())
    print("q[0, :8]:", q[0, :8].float().cpu())
    print("restored_x[0, :8]:", restored_x[0, :8].cpu())
    print("output[:, :4]:\n", y[:, :4].float().cpu())
    print(f"FP64 quantized oracle max_abs={(y.double() - expected).abs().max().item():.8g}")
    print(f"Original-weight baseline max_abs={(y.double() - baseline).abs().max().item():.8g}")
    print(f"PASS: quantized oracle rtol={rtol}, atol={atol}; synthetic Linear only")


if __name__ == "__main__":
    main()
