"""Numerics, whole-kernel perturbation check, and per-warp clock capture."""
import argparse
import ctypes
import json
import random
import statistics
from pathlib import Path

import deep_gemm
import numpy as np
import torch

from bench import inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("bench", "sanity", "profile"), default="bench")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    tensors, w, sw = inputs(2048, 4096, 12288)
    x, _, _, sx, _, _ = tensors
    sa = sx.t().contiguous().t()
    output = torch.empty((2048, 24576), device="cuda", dtype=torch.bfloat16)
    reference = torch.empty_like(output)
    trace = torch.zeros((132, 12, 8, 33, 7), device="cuda", dtype=torch.int32)
    lib = ctypes.CDLL("/probe/libprobe.so")
    vp = ctypes.c_void_p
    lib.probe_create.argtypes = [ctypes.POINTER(vp)] + [vp] * 6
    lib.probe_create.restype = ctypes.c_int
    lib.probe_run.argtypes = [vp, ctypes.c_int, ctypes.c_uint32, vp]
    lib.probe_run.restype = ctypes.c_int
    lib.probe_destroy.argtypes = [vp]
    handle = vp()
    rc = lib.probe_create(ctypes.byref(handle), *[vp(t.data_ptr()) for t in (x, w, sa, sw, output, trace)])
    assert rc == 0, ("create", rc)

    def run(mode=0, offset=0):
        rc = lib.probe_run(handle, mode, offset, torch.cuda.current_stream().cuda_stream)
        assert rc == 0, ("launch", mode, offset, rc)

    deep_gemm.fp8_gemm_nt((x, sa), (w, sw), reference)
    run()
    torch.cuda.synchronize()
    checks = {"baseline_equal_deepgemm": bool(torch.equal(reference, output))}
    assert checks["baseline_equal_deepgemm"], (output.float()-reference.float()).abs().max().item()
    # Independent FP32 reference for sampled rows/columns, using the actual FP8
    # values and independently reading both input scale layouts.
    rows = torch.tensor([0, 1, 63, 64, 127, 128, 255, 256, 1023, 2047], device="cuda")
    cols = torch.tensor([0, 63, 127, 128, 1023, 12287, 12288, 24575], device="cuda")
    expected = torch.zeros((len(rows), len(cols)), device="cuda")
    for k in range(32):
        partial = x[rows, k*128:(k+1)*128].float() @ w[cols, k*128:(k+1)*128].float().T
        expected += partial * sx[rows, k, None] * sw[cols//128, k][None, :]
    actual = output[rows[:, None], cols].float()
    checks["sample_reference_nrmse"] = float(((actual-expected).square().mean()/expected.square().mean()).sqrt())
    assert checks["sample_reference_nrmse"] < .005, checks
    variants = [(0, 0), (1, 0), (2, 0), (2, 64), (2, 128), (2, 256), (2, 512), (2, 1024), (3, 256)]
    if args.mode == "sanity":
        variants = [(0, 0), (1, 0), (2, 256), (3, 256)]
    for mode, offset in variants:
        run(mode, offset)
        torch.cuda.synchronize()
        equal = bool(torch.equal(reference, output))
        checks[f"mode{mode}_offset{offset}_equal"] = equal
        assert equal, (mode, offset)
    print("CHECKS", json.dumps(checks), flush=True)
    if args.mode == "sanity":
        lib.probe_destroy(handle)
        return
    if args.mode == "profile":
        torch.cuda.cudart().cudaProfilerStart()
        run(0, 0)
        run(1, 0)
        run(2, 0)
        run(2, 256)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        lib.probe_destroy(handle)
        return

    funcs = {f"probe_{mode}_{offset}": (lambda mode=mode, offset=offset: run(mode, offset))
             for mode, offset in variants}
    funcs["installed_deepgemm"] = lambda: deep_gemm.fp8_gemm_nt((x, sa), (w, sw), reference)
    graphs = {}
    for name, fn in funcs.items():
        for _ in range(4): fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(8): fn()
        graphs[name] = graph
    torch.cuda.synchronize()
    samples = {name: [] for name in funcs}
    rng = random.Random(4242)
    for _ in range(5):
        names = list(funcs)
        rng.shuffle(names)
        for name in names:
            g = graphs[name]
            for _ in range(3): g.replay()
            for _ in range(15):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(); g.replay(); end.record(); end.synchronize()
                samples[name].append(start.elapsed_time(end)*1000/8)
    times = {name: {"median_us": statistics.median(v), "min_us": min(v), "max_us": max(v)}
             for name, v in samples.items()}
    print("TIMINGS", json.dumps(times), flush=True)
    for mode, offset in ((1, 0), (3, 256)):
        captures = []
        for _ in range(5):
            trace.zero_()
            run(mode, offset)
            captures.append(trace.cpu().numpy().view(np.uint32))
        np.savez_compressed(f"/tmp/probe-trace-{mode}-{offset}.npz", clocks=np.stack(captures))
    result = {"shape": [2048,24576,4096], "device": torch.cuda.get_device_name(),
              "checks": checks, "timings": times, "samples_us": samples,
              "trace_axes": ["repetition", "cta", "task", "warp", "wave", "event"],
              "trace_events": ["before_wgmma", "after_commit", "after_wait", "after_scale"],
              "additional_trace_events": ["before_scale_b_lds", "before_tma_wait", "after_tma_wait"],
              "trace_wave_ring": "last 16 K blocks, 2 waves per K block",
              "trace_task_header": "wave 32: before B preload, before barrier, after barrier, four zeros",
              "clock_unit": "SM cycles, uint32 wraparound", "torch": torch.__version__}
    Path("/tmp/probe-result.json").write_text(json.dumps(result, indent=2)+"\n")
    lib.probe_destroy(handle)


if __name__ == "__main__":
    main()
