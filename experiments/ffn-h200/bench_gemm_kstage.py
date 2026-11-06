"""Matched pure GEMM BF16 TMA-output controls, bounded validation and timing."""
import argparse
import ctypes as C
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
from bench import Kernels, check, inputs, metrics, ptr, reference, timing

BUILD = Path(os.environ.get("GEMM_KSTAGE_BUILD", "/kstage-build"))
LABELS = ("k128_s5_tma", "k128_s6_tma", "k256_s3_tma", "k256_s2_alias_producer",
          "k256_s2_consumer_immediate", "k256_s2_consumer_deferred_one",
          "k256_s2_consumer_deferred_two", "k256_s2_producer_handoff",
          "k256_s2_consumer_half_output", "k256_s3_consumer_half_output",
          "k256_s3_wg_mbarrier", "retired_wg_named", "k256_s3_wg_mbarrier_uniform",
          "k256_s3_wg_mbarrier_private_scales", "k256_s3_wg_mbarrier_single_arrive",
          "k256_s3_wg_mbarrier_uniform_desc", "k256_s3_wg_mbarrier_direct_desc",
          "k256_s3_wg_mbarrier_early_scales", "k256_s3_wg_mbarrier_direct_early")


class Args(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in
                ("x", "wg", "wu", "sx", "sg", "su", "sx_transposed", "gate", "up")] + \
               [(n, C.c_int) for n in ("m", "d", "n")]


class Engine:
    def __init__(self, name="libgemm_kstage.so"):
        self.sha256 = hashlib.sha256((BUILD/name).read_bytes()).hexdigest()
        self.lib = C.CDLL(str(BUILD/name))
        self.lib.gemm_kstage_run.argtypes = [C.POINTER(Args), C.c_int, C.c_void_p]
        self.lib.gemm_kstage_run.restype = C.c_int

    def run(self, tensors, scratch, output, variant):
        x, w = tensors[:2]
        args = Args(*map(ptr, (*tensors, scratch, *output)), x.shape[0], x.shape[1], w.shape[0])
        check(self.lib.gemm_kstage_run(C.byref(args), variant, torch.cuda.current_stream().cuda_stream))


def allocate(shape):
    m, d, n = shape
    scratch = torch.empty((d//128, (m+3)//4*4), device="cuda", dtype=torch.float32)
    guards = [torch.full((m*n + 256,), -1234, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    output = [g[128:-128].view(m, n) for g in guards]
    return scratch, output, guards


def validate(engine, original, old, shape, seed, graph=False, zero=False, variants=range(3), extra_engines=(), primary_schedule="interleaved"):
    tensors, _, _ = inputs(*shape, seed=seed, zero=zero)
    m, _, n = shape
    scratch, output, guards = allocate(shape)
    debug = [torch.empty((m, n), device="cuda") for _ in range(2)]
    q = torch.full((m, n), 0x55, device="cuda", dtype=torch.uint8)
    scale = torch.full((m, n//128), -1234., device="cuda")
    def reference_old():
        old.fused(tensors, q.view(torch.float8_e4m3fn), scale, 10, [*debug, None])
    reference_old()
    torch.cuda.synchronize()
    expected = [x.to(torch.bfloat16) for x in debug]
    checks = []
    for v in variants:
        name = LABELS[v]
        schedules = ((original, "compiler"), *extra_engines, (engine, primary_schedule)) \
            if original.sha256 != engine.sha256 else ((engine, "compiler"),)
        for e, schedule in schedules:
            print("CHECK_BEGIN", shape, name, schedule, flush=True)
            for x in output:
                x.fill_(float("nan"))
            e.run(tensors, scratch, output, v)
            torch.cuda.synchronize()
            comparisons = [metrics(a, b) for a, b in zip(output, expected)]
            assert all(torch.equal(a, b) for a, b in zip(output, expected)), (shape, name, schedule, comparisons)
            assert all((g[:128] == -1234).all() and (g[-128:] == -1234).all() for g in guards)
            checks.append({"variant": name, "schedule": schedule, "bf16_bitwise": True, "guard_untouched": True})
        if graph:
            for graph_engine in (engine, *(e for e, _ in extra_engines)):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    graph_engine.run(tensors, scratch, output, v)
                for s in tensors[3:]:
                    saved = s.clone()
                    s.mul_(1.125)
                    g.replay()
                    reference_old()
                    torch.cuda.synchronize()
                    assert all(torch.equal(a, b.to(torch.bfloat16)) for a, b in zip(output, debug))
                    s.copy_(saved)
                reference_old()
                torch.cuda.synchronize()
    result = {"shape": shape, "seed": seed, "zero": zero, "checks": checks, "graph_scale_mutations": graph}
    if m <= 300 and shape[1] <= 512:
        ref = reference(tensors)
        result["independent_reference"] = [metrics(a, b) for a, b in zip(expected, ref[:2])]
        assert all(x["finite"] and x["nrmse"] < .004 for x in result["independent_reference"])
    assert (q == 0x55).all() and (scale == -1234).all()
    print("CHECK", shape, "PASS", flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=("sanity", "sync", "race-smoke", "race", "bench", "profile"))
    p.add_argument("--suite", choices=("stage", "output-overlap", "half-output", "wg-output", "wg-scales", "wg-arrive", "descriptor", "deepgemm-align", "scale-schedule", "v16-schedule"), default="stage")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    engine, original = Engine(), Engine("libgemm_kstage_original.so")
    late_fmul = Engine("libgemm_kstage_late_fmul.so") if args.suite == "scale-schedule" else None
    four_desc = Engine("libgemm_kstage_four_desc.so") \
        if args.suite == "scale-schedule" and (BUILD/"libgemm_kstage_four_desc.so").is_file() else None
    extra = (((late_fmul, "late_fmul"),) if late_fmul else ()) + \
            (((four_desc, "four_desc_interleaved"),) if four_desc else ())
    q4_after_lds = Engine("libgemm_kstage_q4_after_lds.so") if args.suite == "v16-schedule" else None
    desc_pipeline = Engine("libgemm_kstage_desc_pipeline.so") if args.suite == "v16-schedule" else None
    primary_schedule = "desc_pipeline_q4_after_lds" if q4_after_lds else "interleaved"
    if q4_after_lds:
        extra = ((q4_after_lds, "q4_after_lds"), (desc_pipeline, "desc_pipeline"))
    old = Kernels(str(BUILD/"libffn_m128s5.so"))
    # Retire the two-issuer candidate (6); keep its ID/label for archived reports.
    variants = {"stage": (0, 1, 2), "output-overlap": (2, 3, 4, 5, 7),
                "half-output": (2, 5, 8, 9), "wg-output": (2, 9, 10, 12),
                "wg-scales": (9, 12, 13), "wg-arrive": (13, 14),
                "descriptor": (13, 15), "deepgemm-align": (15, 16, 17, 18),
                "scale-schedule": (18,), "v16-schedule": (16,)}[args.suite]
    result = {"mode": args.mode, "device": str(torch.cuda.get_device_properties()),
                  "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in BUILD.glob("*.so")}}
    result["suite"] = args.suite
    if args.mode == "race-smoke":
        assert args.suite == "wg-arrive"
        # A self-contained CPU oracle avoids invoking an excluded WGMMA
        # reference kernel while racecheck instruments only gemm_kstage.
        shape = (129, 384, 256)
        tensors, _, _ = inputs(*shape, seed=217)
        x, wg, wu, sx, sg, su = [t.float().cpu() for t in tensors]
        expected = []
        for w, sw in ((wg, sg), (wu, su)):
            acc = torch.zeros(shape[0], shape[2])
            for k in range(shape[1] // 128):
                part = x[:, k*128:(k+1)*128] @ w[:, k*128:(k+1)*128].T
                acc.add_(part * (sx[:, k, None] * sw[:, k].repeat_interleave(128)[None, :]))
            expected.append(acc.to(torch.bfloat16))
        scratch, output, guards = allocate(shape)
        result["checks"] = []
        for e, schedule in ((original, "compiler"), (engine, "interleaved")):
            print("CHECK_BEGIN", shape, LABELS[14], schedule, flush=True)
            e.run(tensors, scratch, output, 14)
            torch.cuda.synchronize()
            comparisons = [metrics(a.cpu(), b) for a, b in zip(output, expected)]
            assert all(c["finite"] and c["nrmse"] < .004 for c in comparisons)
            assert all((g[:128] == -1234).all() and (g[-128:] == -1234).all() for g in guards)
            result["checks"].append({"shape": shape, "schedule": schedule,
                                     "independent_cpu_reference": comparisons, "guard_untouched": True})
    elif args.mode == "race":
        race_variants = {"wg-scales": (13,), "wg-arrive": (14,), "descriptor": (15,),
                         "deepgemm-align": (16, 17, 18), "scale-schedule": (18,), "v16-schedule": (16,)}.get(args.suite, (10, 12))
        race_shapes = ((129, 384, 256), (17, 32896, 128), (17024, 256, 128)) \
            if args.suite in ("wg-scales", "wg-arrive", "descriptor", "deepgemm-align", "scale-schedule", "v16-schedule") else ((17, 128, 128), (129, 384, 256))
        if args.suite == "wg-arrive":
            race_shapes = race_shapes[1:]  # The separately gated smoke test covered the first shape.
        result["checks"] = [validate(engine, original, old, shape, 217, variants=race_variants, extra_engines=extra, primary_schedule=primary_schedule)
                            for shape in race_shapes]
    elif args.mode == "sync":
        # More than 132 tiles exercises reuse of READY/FREE across persistent tasks.
        result["checks"] = [validate(engine, original, old, shape, 117, variants=variants, extra_engines=extra, primary_schedule=primary_schedule) for shape in
                            ((129, 384, 256), (17024, 256, 128))]
    elif args.mode == "sanity":
        result["checks"] = [validate(engine, original, old, shape, 713, graph=True, variants=variants, extra_engines=extra, primary_schedule=primary_schedule) for shape in
                            ((17, 128, 128), (129, 384, 256), (129, 512, 256), (129, 32896, 128))]
    else:
        if args.mode == "bench":
            result["checks"] = [validate(engine, original, old, shape, seed, graph=shape[0] < 300, zero=z, variants=variants, extra_engines=extra, primary_schedule=primary_schedule)
                                for shape, seed, z in [((257, 512, 256), 29, False),
                                                      ((17, 256, 128), 19, True),
                                                      ((2048, 4096, 12288), 1147, False)]]
        shape = (2048, 4096, 12288)
        tensors, w, sw = inputs(*shape)
        scratch, output, guards = allocate(shape)
        q = torch.empty((shape[0], shape[2]), device="cuda", dtype=torch.float8_e4m3fn)
        scale = torch.empty((shape[0], shape[2]//128), device="cuda")
        funcs = {LABELS[v]: (lambda v=v: engine.run(tensors, scratch, output, v)) for v in variants}
        if late_fmul:
            funcs = {
                LABELS[16]: lambda: original.run(tensors, scratch, output, 16),
                LABELS[18]: lambda: original.run(tensors, scratch, output, 18),
                "k256_s3_wg_mbarrier_late_fmul": lambda: late_fmul.run(tensors, scratch, output, 18),
                "k256_s3_wg_mbarrier_interleaved_lds": lambda: engine.run(tensors, scratch, output, 18),
            }
            if four_desc:
                funcs["k256_s3_wg_mbarrier_four_desc_interleaved"] = lambda: four_desc.run(tensors, scratch, output, 18)
        if q4_after_lds:
            funcs = {
                LABELS[16]: lambda: original.run(tensors, scratch, output, 16),
                "k256_s3_wg_mbarrier_v16_q4_after_lds": lambda: q4_after_lds.run(tensors, scratch, output, 16),
                "k256_s3_wg_mbarrier_v16_desc_pipeline": lambda: desc_pipeline.run(tensors, scratch, output, 16),
                "k256_s3_wg_mbarrier_v16_desc_pipeline_q4_after_lds": lambda: engine.run(tensors, scratch, output, 16),
            }
        if args.suite == "stage":
            funcs["v10_k128_s5_no_output"] = lambda: old.fused(tensors, q, scale, 10)
        # The runner makes NVCC version queries work but rejects compilation.
        # An optional cache miss cannot silently spend GPU time compiling.
        try:
            import deep_gemm
            gu = torch.empty((shape[0], 2*shape[2]), device="cuda", dtype=torch.bfloat16)
            def dg():
                deep_gemm.fp8_gemm_nt((tensors[0], tensors[3]), (w, sw), gu)
            dg()
            engine.run(tensors, scratch, output, variants[-1])
            torch.cuda.synchronize()
            result["deepgemm_reference"] = [metrics(output[0], gu[:, :shape[2]]), metrics(output[1], gu[:, shape[2]:])]
            assert all(x["finite"] and x["nrmse"] < .02 for x in result["deepgemm_reference"])
            if q4_after_lds:
                assert torch.equal(output[0], gu[:, :shape[2]]) and torch.equal(output[1], gu[:, shape[2]:])
            if four_desc:
                four_desc.run(tensors, scratch, output, 18)
                torch.cuda.synchronize()
                result["four_desc_deepgemm_reference"] = [metrics(output[0], gu[:, :shape[2]]), metrics(output[1], gu[:, shape[2]:])]
                assert torch.equal(output[0], gu[:, :shape[2]]) and torch.equal(output[1], gu[:, shape[2]:])
            funcs["deepgemm_bf16_output"] = dg
        except RuntimeError as exc:
            if "NVCC compilation failed" not in str(exc):
                raise
            result["deepgemm_skipped"] = "Cached kernel unavailable; GPU compilation disabled: " + str(exc)
        result["shape"] = shape
        result["scope"] = "Input-scale preparation + GEMM; all GEMM controls and DeepGEMM write BF16 G/U; stage suite also includes old v10 without output"
        if args.mode == "bench":
            result["timing"] = timing(funcs, rounds=9, samples=20, repeats=8)
            print("TIMING", {n: r["median_us"] for n, r in result["timing"].items()}, flush=True)
        else:
            for fn in funcs.values():
                for _ in range(3):
                    fn()
            torch.cuda.synchronize()
            result["action_order"] = list(funcs) + list(reversed(funcs))
            torch.cuda.profiler.start()
            try:
                for i, name in enumerate(result["action_order"]):
                    torch.cuda.nvtx.range_push(f"kstage_{i}_{name}")
                    funcs[name]()
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
    result["clock_after"] = subprocess.check_output(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv"], text=True)
    result["status"] = "pass"
    (args.out/f"{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", args.mode, flush=True)


if __name__ == "__main__":
    main()
