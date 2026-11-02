"""Identical quantized inputs, staged BF16 reference, CUDA-graph full-path timing."""

import argparse
import ctypes as C
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path

import torch

PTR = C.c_void_p
VARIANT_NAMES = (
    "fused_serial", "fused_silu", "persistent_serial", "persistent_overlap",
    "silu_chunk8", "silu_chunk2",
)


class Args(C.Structure):
    _fields_ = [
        (name, PTR)
        for name in (
            "x",
            "wg",
            "wu",
            "sx",
            "sg",
            "su",
            "out",
            "scale",
            "debug_g",
            "debug_u",
            "debug_h",
        )
    ] + [("m", C.c_int), ("d", C.c_int), ("n", C.c_int), ("limit", C.c_float)]


def ptr(t):
    return t.data_ptr() if t is not None else None


def check(code):
    if code:
        raise RuntimeError(f"CUDA/CUTLASS launch error {code}")


class Kernels:
    def __init__(self, library=None):
        self.lib = C.CDLL(library or os.environ["FFN_LIBRARY"])
        self.variant_count = self.lib.ffn_variant_count() if hasattr(self.lib, "ffn_variant_count") else 4
        self.lib.ffn_run.argtypes = [C.POINTER(Args), C.c_int, PTR]
        self.lib.ffn_epilogue.argtypes = [PTR, PTR, PTR, C.c_int, C.c_int, C.c_float, PTR]
        self.cut = C.CDLL(os.environ["CUTLASS_LIBRARY"])
        self.cut.cutlass_run.argtypes = [
            PTR,
            PTR,
            PTR,
            PTR,
            PTR,
            C.c_int,
            C.c_int,
            C.c_int,
            PTR,
            C.c_size_t,
            C.c_int,
            PTR,
        ]

    def fused(self, tensors, out, scale, variant, debug=None):
        x, wg, wu, sx, sg, su = tensors
        m, d = x.shape
        n = wg.shape[0]
        dbg = debug or [None] * 3
        args = Args(*map(ptr, (*tensors, out, scale, *dbg)), m, d, n, 10.0)
        check(self.lib.ffn_run(C.byref(args), variant, torch.cuda.current_stream().cuda_stream))

    def epi(self, gu, out, scale):
        check(
            self.lib.ffn_epilogue(
                ptr(gu),
                ptr(out),
                ptr(scale),
                gu.shape[0],
                out.shape[1],
                10.0,
                torch.cuda.current_stream().cuda_stream,
            )
        )

    def cutlass(self, x, w, sx, sw, gu, workspace, variant):
        check(
            self.cut.cutlass_run(
                ptr(x),
                ptr(w),
                ptr(sx),
                ptr(sw),
                ptr(gu),
                x.shape[0],
                w.shape[0],
                x.shape[1],
                ptr(workspace),
                workspace.numel(),
                variant,
                torch.cuda.current_stream().cuda_stream,
            )
        )


def quant_x(x):
    blocks = x.reshape(x.shape[0], -1, 128)
    # PyTorch tensor / Python scalar may multiply by rounded 1/448.
    # Use one correctly rounded FP32 division, matching the C++ contract.
    scale = (blocks.abs().amax(-1).clamp_min(1e-10).double() / 448).float()
    return (blocks / scale[..., None]).to(torch.float8_e4m3fn).reshape_as(x), scale


def quant_w(w):
    n, d = w.shape
    b = w.reshape(n // 128, 128, d // 128, 128)
    scale = b.abs().amax((1, 3)).clamp_min(1e-10) / 448
    return (b / scale[:, None, :, None]).to(torch.float8_e4m3fn).reshape_as(w), scale


def inputs(m, d, n, seed=1147, zero=False):
    torch.manual_seed(seed)
    x = torch.randn(m, d, device="cuda")
    w = torch.randn(2 * n, d, device="cuda") * (2.5 / d**0.5)
    # 不同组的 scale 不相同，避免统一缩放错误逃过验证。
    x *= torch.linspace(0.5, 1.5, d // 128, device="cuda").repeat_interleave(128)
    if zero:
        x.zero_()
    xq, sx = quant_x(x)
    wq, sw = quant_w(w)
    return (xq, wq[:n], wq[n:], sx, sw[: n // 128], sw[n // 128 :]), wq, sw


def reference(tensors):
    x, wg, wu, sx, sg, su = tensors
    m, d = x.shape
    n = wg.shape[0]
    acc = []
    for w, sw in ((wg, sg), (wu, su)):
        a = torch.zeros(m, n, device="cuda", dtype=torch.float32)
        for k in range(d // 128):
            dot = x[:, k * 128 : (k + 1) * 128].float() @ w[:, k * 128 : (k + 1) * 128].float().T
            a.add_(dot * (sx[:, k, None] * sw[:, k].repeat_interleave(128)[None, :]))
        acc.append(a.to(torch.bfloat16))
    g, u = acc
    h = (torch.nn.functional.silu(g.clamp(max=10)) * u.clamp(-10, 10)).to(torch.bfloat16)
    q, s = quant_x(h.float())
    return g.float(), u.float(), h.float(), q, s


def metrics(a, b):
    a, b = a.float(), b.float()
    delta = a - b
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return {
        "finite": finite,
        "max_abs": float(delta.abs().max()),
        "nrmse": float(delta.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)),
        "unequal_fraction": float((a != b).float().mean()),
    }


def validate(kernels, m, d, n, zero=False):
    tensors, _, _ = inputs(m, d, n, zero=zero)
    previous = os.environ.get("FFN_PREVIOUS_LIBRARY")
    old_engine = Kernels(previous) if previous else kernels
    expected = reference(tensors)
    values = []
    results = []
    for variant in range(kernels.variant_count):
        raw = torch.full((m * n + 256,), 0x55, dtype=torch.uint8, device="cuda")
        out = raw[128:-128].view(torch.float8_e4m3fn).reshape(m, n)
        scale = torch.full((m, n // 128), float("nan"), device="cuda")
        debug = [torch.full((m, n), float("nan"), device="cuda") for _ in range(3)]
        kernels.fused(tensors, out, scale, variant, debug)
        torch.cuda.synchronize()
        assert bool((raw[:128] == 0x55).all() and (raw[-128:] == 0x55).all()), "output canary"
        deq = out.float() * scale.repeat_interleave(128, dim=1)
        ref_deq = expected[3].float() * expected[4].repeat_interleave(128, dim=1)
        row = {"variant": variant, "stages": {}}
        for name, got, ref, bound in zip(
            ("g", "u", "h", "dequant_hq", "scale"),
            (*debug, deq, scale),
            (*expected[:3], ref_deq, expected[4]),
            (0.004, 0.004, 0.008, 0.02, 0.008),
        ):
            stat = metrics(got, ref)
            row["stages"][name] = stat
            assert stat["finite"] and stat["nrmse"] <= bound, (m, d, n, name, stat)
            if zero:
                assert torch.equal(got, ref), (name, "zero")
        current = (*debug, out.view(torch.uint8), scale)
        if values:
            assert all(torch.equal(a, b) for a, b in zip(current, values[0])), (
                "variant mismatch",
                variant,
            )
        else:
            values.append(tuple(v.clone() for v in current))
        # Capture/replay 必须读取修改后的输入。
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kernels.fused(tensors, out, scale, variant, debug)
        old = tensors[0].view(torch.uint8).clone()
        tensors[0].view(torch.uint8).bitwise_xor_(128)
        graph.replay()
        eager_out = torch.empty_like(out)
        eager_scale = torch.empty_like(scale)
        kernels.fused(tensors, eager_out, eager_scale, variant)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), eager_out.view(torch.uint8)) and torch.equal(
            scale, eager_scale
        )
        tensors[0].view(torch.uint8).copy_(old)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), values[0][3]) and torch.equal(scale, values[0][4])
        row["graph_changed_input_and_restore"] = "pass"
        for input_scale in tensors[3:]:
            saved_scale = input_scale.clone()
            input_scale.mul_(0.5)
            graph.replay()
            old_engine.fused(tensors, eager_out, eager_scale, 3)
            torch.cuda.synchronize()
            assert torch.equal(out.view(torch.uint8), eager_out.view(torch.uint8)) and torch.equal(
                scale, eager_scale
            ), "graph changed scale mismatch"
            input_scale.copy_(saved_scale)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), values[0][3]) and torch.equal(scale, values[0][4])
        row["graph_changed_scales_and_restore"] = "pass"
        results.append(row)
    if previous := os.environ.get("FFN_PREVIOUS_LIBRARY"):
        old = Kernels(previous)
        oq = torch.empty_like(out)
        oscale = torch.empty_like(scale)
        od = [torch.empty_like(debug[0]) for _ in range(3)]
        old.fused(tensors, oq, oscale, 3, od)
        torch.cuda.synchronize()
        assert all(
            torch.equal(a, b) for a, b in zip((*od, oq.view(torch.uint8), oscale), values[0])
        ), "previous build mismatch"
    # 独立 down 的 FP32 误差传播检查，固定 4096 个输出通道。
    if d == 4096:
        torch.manual_seed(45)
        down = torch.randn(4096, n, device="cuda") / n**0.5
        got_deq = values[0][3].view(torch.float8_e4m3fn).float() * values[0][4].repeat_interleave(
            128, dim=1
        )
        s = metrics(got_deq[:16] @ down.T, ref_deq[:16] @ down.T)
        assert s["finite"] and s["nrmse"] < 0.025, s
    else:
        s = None
    return {"m": m, "d": d, "n": n, "zero": zero, "variants": results, "down_fp32_error": s}


def validate_epilogue(kernels):
    vals = torch.tensor(
        [-30, -10.0625, -10, -9.9375, -1, -0.00390625, 0, 0.00390625, 1, 9.9375, 10, 10.0625, 30],
        device="cuda",
    )
    g = vals.repeat(80)[:1024].reshape(4, 256).to(torch.bfloat16)
    u = vals.flip(0).repeat(80)[:1024].reshape(4, 256).to(torch.bfloat16)
    gu = torch.cat((g, u), 1)
    h = torch.nn.functional.silu(g.clamp(max=10)) * u.clamp(-10, 10)
    rq, rs = quant_x(h.float())
    q = torch.empty_like(rq)
    s = torch.empty_like(rs)
    kernels.epi(gu, q, s)
    torch.cuda.synchronize()
    if not torch.equal(q.view(torch.uint8), rq.view(torch.uint8)) or not torch.equal(s, rs):
        mismatch = (q.view(torch.uint8) != rq.view(torch.uint8)).nonzero()
        print(
            "EPI_DIAGNOSTIC",
            {
                "q": metrics(q, rq),
                "scale": metrics(s, rs),
                "actual_s": s.tolist(),
                "ref_s": rs.tolist(),
                "examples": [
                    {
                        "index": ij.tolist(),
                        "g": float(g[tuple(ij)]),
                        "u": float(u[tuple(ij)]),
                        "h": float(h[tuple(ij)]),
                        "q": float(q[tuple(ij)]),
                        "refq": float(rq[tuple(ij)]),
                    }
                    for ij in mismatch[:16]
                ],
            },
            flush=True,
        )
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8)) and torch.equal(s, rs), (
        "clamp/rounding boundary"
    )
    return {"status": "pass", "gates": vals.tolist(), "bf16_activation_and_product": True}


def timing(functions, rounds=3, samples=24, repeats=8):
    graphs = {}
    for name, fn in functions.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                fn()
        graphs[name] = graph
    measurements = {name: [] for name in functions}
    for rnd in range(rounds):
        names = list(functions)
        random.Random(713 + rnd).shuffle(names)
        for name in names:
            g = graphs[name]
            for _ in range(3):
                g.replay()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
            for st, en in zip(starts, ends):
                st.record()
                g.replay()
                en.record()
            torch.cuda.synchronize()
            measurements[name].append(
                [st.elapsed_time(en) * 1000 / repeats for st, en in zip(starts, ends)]
            )
    return {
        name: {
            "median_us": statistics.median(sum(rows, [])),
            "round_medians_us": [statistics.median(r) for r in rows],
            "samples_us": rows,
        }
        for name, rows in measurements.items()
    }


def benchmark(kernels, m, d, n, with_deepgemm):
    tensors, w, sw = inputs(m, d, n)
    x, _, _, sx, _, _ = tensors
    outs = {}
    fns = {}
    for v, name in enumerate(VARIANT_NAMES[:kernels.variant_count]):
        q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device="cuda")
        s = torch.empty(m, n // 128, device="cuda")
        outs[name] = (q, s)
        fns[name] = lambda v=v, q=q, s=s: kernels.fused(tensors, q, s, v)
    workspace = torch.empty(2**22, dtype=torch.uint8, device="cuda")
    if previous := os.environ.get("FFN_PREVIOUS_LIBRARY"):
        old = Kernels(previous)
        oq = torch.empty_like(q)
        oscale = torch.empty_like(s)
        fns["previous_overlap"] = lambda: old.fused(tensors, oq, oscale, 3)
        outs["previous_overlap"] = (oq, oscale)
    for variant in range(2):
        gu = torch.empty(m, 2 * n, dtype=torch.bfloat16, device="cuda")
        sxt = torch.empty(d // 128, m, device="cuda").T
        q = torch.empty_like(outs["fused_serial"][0])
        s = torch.empty_like(outs["fused_serial"][1])
        name = f"cutlass_m{128 if variant == 0 else 256}_plus_epi"

        def run(variant=variant, gu=gu, sxt=sxt, q=q, s=s):
            sxt.copy_(sx)
            kernels.cutlass(x, w, sxt, sw, gu, workspace, variant)
            kernels.epi(gu, q, s)

        fns[name] = run
        outs[name] = (q, s)
    if with_deepgemm:
        import deep_gemm

        gu = torch.empty(m, 2 * n, dtype=torch.bfloat16, device="cuda")
        q = torch.empty_like(outs["fused_serial"][0])
        s = torch.empty_like(outs["fused_serial"][1])

        def dg_run(gu=gu, q=q, s=s):
            deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)
            kernels.epi(gu, q, s)

        fns["deepgemm_plus_epi"] = dg_run
        outs["deepgemm_plus_epi"] = (q, s)
    checks = {}
    for name, fn in fns.items():
        fn()
        torch.cuda.synchronize()
        q, s = outs[name]
        rq, rs = outs["fused_serial"]
        stat = metrics(
            q.float() * s.repeat_interleave(128, 1), rq.float() * rs.repeat_interleave(128, 1)
        )
        checks[name] = stat
        assert stat["finite"] and stat["nrmse"] < 0.02, (name, stat)
    return {"m": m, "d": d, "n": n, "correctness": checks, "timing": timing(fns)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "bench", "sanitize", "all"], default="smoke")
    p.add_argument("--deepgemm", action="store_true")
    p.add_argument("--output", default="/tmp/result.json")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    result = {
        "mode": args.mode,
        "torch": torch.__version__,
        "device": str(torch.cuda.get_device_properties(0)),
        "binary_sha256": {
            k: hashlib.sha256(Path(os.environ[k]).read_bytes()).hexdigest()
            for k in ("FFN_LIBRARY", "CUTLASS_LIBRARY", "FFN_PREVIOUS_LIBRARY")
            if k in os.environ
        },
        "validation": [],
        "benchmarks": [],
    }

    def save():
        result["seconds"] = time.monotonic() - start
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")

    save()
    k = Kernels()
    result["epilogue_boundaries"] = validate_epilogue(k)
    save()
    cases = [
        (1, 128, 128, False),
        (63, 256, 384, False),
        (129, 256, 256, False),
        (129, 384, 256, False),
        (257, 128, 12288, False),
        (1025, 256, 2176, False),
        (257, 4096, 12288, False),
        (65, 1024, 128, False),
        (129, 8192, 256, False),
        (3, 32896, 128, False),  # 257 K groups: weight-scale chunk rollover.
        (7, 256, 256, True),
    ]
    if args.mode == "sanitize":
        cases = [(129, 256, 256, False), (257, 128, 12288, True)]
    if args.mode in ("smoke", "sanitize", "all"):
        for case in cases:
            row = validate(k, *case)
            result["validation"].append(row)
            save()
            print("VALIDATED", case, flush=True)
    if args.mode in ("bench", "all"):
        for m in (16, 128, 512, 2048, 8192):
            row = benchmark(k, m, 4096, 12288, args.deepgemm)
            result["benchmarks"].append(row)
            save()
            print(
                "BENCH",
                m,
                {n: round(v["median_us"], 3) for n, v in row["timing"].items()},
                flush=True,
            )
    result["status"] = "pass"
    save()
    print("PASS", result["seconds"], flush=True)


if __name__ == "__main__":
    main()
