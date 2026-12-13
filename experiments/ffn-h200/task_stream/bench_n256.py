"""Same-stream, dense FP8 FFN front half. All timed paths start at row-major SX."""

import argparse
import ctypes as C
import json
import random
import subprocess
import time
from pathlib import Path
from statistics import median

import torch
from bench import check, inputs, metrics, ptr, reference
from bench_gemm_kstage import Args, allocate

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "carry_gate": 32,
    "n256_k128_s4": 1,
    "n256_k128_s4_late": 3,
    "warp": 5,
    "post": 6,
    "demand": 7,
    "pair": 9,
    "mc": 10,
    "mc_post": 11,
    "mc_demand": 12,
    "compact": 15,
    "dual": 16,
}
CONTROLS = {
    "warp": "n256_k128_s4_late",
    "post": "warp",
    "demand": "post",
    "pair": "warp",
    "mc": "pair",
    "mc_post": "mc",
    "mc_demand": "mc_post",
    "compact": "n256_k128_s4_late",
    "dual": "compact",
}
SHAPES = [(2048, 4096, 12288), (8192, 4096, 12288), (1024, 4096, 3072), (128, 4096, 3072)]


def functions(tensors, scratch, h, w=None, sw=None):
    lib = C.CDLL(str(ROOT / "gemm_packed_roll.so"))
    x, wg, _, sx, _, _ = tensors
    m, d = x.shape
    n = wg.shape[0]
    args = Args(*map(ptr, (*tensors, scratch, None, h)), m, d, n)
    funcs = {}
    for name, mode in VARIANTS.items():
        # Odd counts have no valid partner for the final tile. Exercise the
        # fallback during validation, but don't report it as a multicast time.
        if w is not None and 9 <= mode <= 12 and ((m + 127) // 128) % 2:
            continue
        fn = lib.gemm_kstage_run if name == "carry_gate" else lib.gemm_n256_run
        fn.argtypes = [C.POINTER(Args), C.c_int, C.c_void_p]
        fn.restype = C.c_int
        funcs[name] = lambda fn=fn, mode=mode: check(
            fn(C.byref(args), mode, torch.cuda.current_stream().cuda_stream)
        )
    if w is not None:
        import deep_gemm

        gu = torch.empty((m, 2 * n), dtype=torch.bfloat16, device="cuda")
        epi = C.CDLL(str(ROOT / "libpublic_swiglu.so")).public_swiglu_run
        epi.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p]
        epi.restype = C.c_int

        def split():
            deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)
            check(epi(ptr(gu), ptr(h), m, n, 0, torch.cuda.current_stream().cuda_stream))

        funcs["deepgemm_vllm"] = split
    return funcs


def check_guards(guards):
    for buf in guards:
        assert bool((buf[:128] == -1234).all() and (buf[-128:] == -1234).all())


def validate(shape, seed, zero=False, sanitize=False):
    ts, _, _ = inputs(*shape, seed=seed, zero=zero)
    scratch, (_, h), guards = allocate(shape)
    fns = functions(ts, scratch, h)
    fns["carry_gate"]()
    expected = h.clone()
    assert torch.isfinite(expected).all()
    result = {"shape": shape, "zero": zero, "seed": seed}
    if shape[0] <= 129 and shape[1] <= 1152 and not sanitize:
        ref = reference(ts)[2]
        result["torch"] = metrics(expected, ref)
        assert result["torch"]["nrmse"] < 0.004, result
    for name, fn in fns.items():
        h.fill_(float("nan"))
        if shape[0] == 129 and shape[1] == 1152:
            print("CHECK", name, flush=True)
        fn()
        assert torch.equal(h, expected), (name, shape, metrics(h, expected))
        if not sanitize:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            for scale in ts[3:]:
                saved = scale.clone()
                scale.mul_(1.125)
                h.fill_(float("nan"))
                graph.replay()
                actual = h.clone()
                h.fill_(float("nan"))
                fns["carry_gate"]()
                assert torch.equal(h, actual), (name, shape, "changed scale")
                scale.copy_(saved)
            graph.replay()
            assert torch.equal(h, expected)
        check_guards(guards)
    result.update(all_equal=True, graph_mutations=not sanitize, guards=True)
    print("PASS", shape, zero, flush=True)
    return result


def hardware():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,clocks.sm,power.draw,power.limit,temperature.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def compare(shape, seed, rounds, profile=False):
    torch.cuda.empty_cache()
    ts, w, sw = inputs(*shape, seed=seed)
    scratch, (_, h), guards = allocate(shape)
    fns = functions(ts, scratch, h, w, sw)
    fns["carry_gate"]()
    expected = h.clone()
    assert torch.isfinite(expected).all()
    graphs, comparisons = {}, {}
    for name, fn in fns.items():
        h.fill_(float("nan"))
        fn()
        torch.cuda.synchronize()
        comparison = metrics(h, expected)
        if name == "deepgemm_vllm":
            assert comparison["finite"] and comparison["nrmse"] < 0.02, comparison
        else:
            assert torch.equal(h, expected), (name, shape, comparison)
        comparisons[name] = comparison
        if profile:
            continue
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        h.fill_(float("nan"))
        g.replay()
        if name == "deepgemm_vllm":
            assert metrics(h, expected)["nrmse"] < 0.02
        else:
            assert torch.equal(h, expected)
        check_guards(guards)
        graphs[name] = g
    if profile:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for fn in fns.values():
            fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return {}

    # Hold the clocks under load, then mirror the random order in each block.
    # All graph nodes (including SX transpose, activation and H store) are timed.
    warm, repeats = (8, 16) if shape[0] >= 8192 else (32, 64)
    begin = time.monotonic()
    while time.monotonic() - begin < 1.0:
        for g in graphs.values():
            for _ in range(16):
                g.replay()
        torch.cuda.synchronize()
    hw = [hardware()]
    samples = []
    for rnd in range(rounds):
        names = list(graphs)
        random.Random(839 + rnd).shuffle(names)
        pending = []
        for name in names + names[::-1]:
            g = graphs[name]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for _ in range(warm):
                g.replay()
            start.record()
            for _ in range(repeats):
                g.replay()
            end.record()
            pending.append((name, start, end))
        torch.cuda.synchronize()
        times = {n: [] for n in graphs}
        for name, start, end in pending:
            times[name].append(start.elapsed_time(end) * 1000 / repeats)
        samples.append({"order": names, "us": times})
    hw.append(hardware())
    paired = {n: [median(s["us"][n]) for s in samples] for n in graphs}
    med = {n: median(v) for n, v in paired.items()}
    diffs = {}
    for n in graphs:
        baselines = ["carry_gate", "deepgemm_vllm"]
        if n in CONTROLS:
            baselines.append(CONTROLS[n])
        if n.endswith("_late"):
            baselines.append(n.removesuffix("_late"))
        for base in baselines:
            diff = [(a / b - 1) * 100 for a, b in zip(paired[n], paired[base])]
            diffs[n + "_vs_" + base] = {
                "median_pct": median(diff),
                "wins": sum(x < 0 for x in diff),
            }
    print("GRAPH_US", shape, med, flush=True)
    return {
        "shape": shape,
        "seed": seed,
        "repeats": repeats,
        "warm": warm,
        "samples": samples,
        "comparisons": comparisons,
        "median_us": med,
        "paired": diffs,
        "hardware": hw,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "bench", "sanitize", "profile"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", type=int, default=0, choices=range(len(SHAPES)))
    p.add_argument("--rounds", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {"hw": hardware(), "torch": str(torch.__version__), "cuda": torch.version.cuda}
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.mode in ("check", "sanitize"):
            cases = [(17, 384, 128), (129, 1152, 128), (256, 1024, 128), (129, 256, 128)]
            if args.mode == "check":
                cases += [
                    (128, 128, 128),
                    (513, 640, 256),
                    (1025, 256, 12288),
                    (1280, 640, 12288),
                    (17, 32896, 128),
                    (129, 640, 256),
                ]
            report["checks"] = [
                validate(s, 517 + i, i == len(cases) - 1, args.mode == "sanitize")
                for i, s in enumerate(cases)
            ]
        else:
            report.update(compare(SHAPES[args.case], 1147, args.rounds, args.mode == "profile"))
    torch.cuda.synchronize()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
