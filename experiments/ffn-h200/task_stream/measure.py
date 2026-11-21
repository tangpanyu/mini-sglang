"""Compare FP8 dense Gate/Up/SwiGLU variants on identical data and one CUDA stream."""
import argparse
import ctypes
import json
from pathlib import Path
import random
import statistics
import subprocess
import torch

from bench import check, inputs, metrics, ptr, reference, timing
from bench_gemm_kstage import Args, allocate

SHAPE = (2048, 4096, 12288)
LIB = Path("/ffn/lib")
VARIANTS = {
    "m128_loop": ("gemm_kstage", 1), "m128_unroll2": ("gemm_kstage", 2),
    "m128_unroll4": ("gemm_kstage", 4), "m128_io4": ("gemm_kstage", 5),
    "m128_math4": ("gemm_kstage", 6), "m256_whole": ("gemm_m256", 0),
    "m256_split": ("gemm_m256", 1), "m256_early": ("gemm_m256", 2),
    "s3_drain": ("gemm_m256", 3), "s3_stream": ("gemm_m256", 4),
    "s3_stream_early": ("gemm_m256", 5), "s3_drain_two_weights": ("gemm_m256", 6),
    "frozen_v6": ("frozen_v6", 1),
}
DEFAULT_NAMES = ",".join(VARIANTS)
VARIANTS.update({
    "work_control": ("gemm_work_queue", 0),
    "work_queue": ("gemm_work_queue", 1),
    "work_queue_math4": ("gemm_work_queue", 2),
    "work_queue_next": ("gemm_work_queue", 3),
    "work_local_next": ("gemm_work_queue", 4),
})

PAIRS = [
    ("m128_loop", "m128_unroll2"),
    ("m256_whole", "m256_split"),
    ("m256_split", "m256_early"),
    ("s3_drain", "s3_stream"),
    ("s3_stream", "s3_stream_early"),
    ("s3_drain", "s3_drain_two_weights"),
    ("m256_whole", "s3_stream"),
]
TICKET_PAIRS = [
    ("m128_loop", "work_control"),
    ("m128_loop", "m128_math4"),
    ("work_control", "work_queue"),
    ("m128_math4", "work_queue_math4"),
    ("work_queue", "work_queue_math4"),
    ("work_queue", "work_queue_next"),
    ("work_control", "work_local_next"),
    ("m128_loop", "work_queue_next"),
    ("s3_stream", "work_queue"),
    ("s3_stream", "work_queue_next"),
]


def verified_graphs(fns, output, expected, repeats):
    graphs = {}
    for name, fn in fns.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                fn()
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, expected), ("invalid graph replay", name)
        graphs[name] = graph
    return graphs


def time_pairs(graphs, repeats, warm_replays=1, timed_replays=2):
    # Adjacent ABBA/BAAB samples reduce the effect of a linear frequency drift.
    candidates = PAIRS + (TICKET_PAIRS if any(n.startswith("work_") for n in graphs) else [])
    pairs = [(a, b) for a, b in candidates if a in graphs and b in graphs]
    if not pairs:
        raise ValueError("Paired timing needs both members of at least one comparison")
    samples = {a + " -> " + b: [] for a, b in pairs}
    for rnd in range(24):
        order = pairs.copy()
        random.Random(193 + rnd).shuffle(order)
        pending = []
        for a, b in order:
            slots = (a, b, b, a) if rnd % 2 == 0 else (b, a, a, b)
            for name in slots:
                graph = graphs[name]
                for _ in range(warm_replays):
                    graph.replay()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(timed_replays):
                    graph.replay()
                end.record()
                pending.append((a, b, name, start, end))
        torch.cuda.synchronize()
        times = {pair: {} for pair in pairs}
        for a, b, name, start, end in pending:
            times[a, b].setdefault(name, []).append(start.elapsed_time(end) * 1000 / (timed_replays * repeats))
        for (a, b), values in times.items():
            first, second = statistics.mean(values[a]), statistics.mean(values[b])
            samples[a + " -> " + b].append([first, second])
    result = {}
    for pair, rows in samples.items():
        changes = [100*(b/a-1) for a, b in rows]
        result[pair] = dict(median_paired_change_pct=statistics.median(changes),
                            faster_rounds=sum(x<0 for x in changes), rounds=len(changes), ab_us=rows)
    return result


class Library:
    def __init__(self, stem):
        self.lib = ctypes.CDLL(str(LIB / (stem + ".so")))
        self.run = self.lib.gemm_kstage_run
        self.run.argtypes = [ctypes.POINTER(Args), ctypes.c_int, ctypes.c_void_p]
        self.run.restype = ctypes.c_int


def gpu_state():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv"], text=True).strip()


def make_case(libraries, names, shape, seed):
    tensors, _, _ = inputs(*shape, seed=seed)
    scratch, outputs, guards = allocate(shape)
    output = outputs[1]
    args = Args(*map(ptr, (*tensors, scratch, None, output)), *shape)
    def bind(name):
        stem, index = VARIANTS[name]
        def run():
            # CUDA Graph capture uses a side stream chosen at the call site.
            stream = torch.cuda.current_stream().cuda_stream
            check(libraries[stem].run(ctypes.byref(args), index, stream))
        return run

    # Keep tensors, scratch and guarded output alive through graph replay.
    return tensors, scratch, guards, output, {name: bind(name) for name in names}


def validate(libraries, names, shape, seed, independent):
    tensors, scratch, guards, output, fns = make_case(libraries, list(dict.fromkeys(["frozen_v6", *names])), shape, seed)
    fns["frozen_v6"]()
    expected = output.clone()
    assert torch.isfinite(expected).all().item()
    independent_metrics = None
    if independent:
        _, _, h, _, _ = reference(tensors)
        independent_metrics = metrics(expected, h)
        assert independent_metrics["finite"] and independent_metrics["nrmse"] < .004, independent_metrics
    for name in names:
        if independent:
            print("checking", name, shape, flush=True)
        output.fill_(float("nan"))
        fns[name]()
        torch.cuda.synchronize()
        if not torch.equal(output, expected):
            raise ValueError((name, shape, metrics(output, expected)))
        assert all(bool((g[:128] == -1234).all() and (g[-128:] == -1234).all()) for g in guards), (shape, name)
    print("bitwise pass", shape, names, flush=True)
    return dict(shape=shape, seed=seed, bitwise=names, guards=True, independent=independent_metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "sanitize", "time", "paired", "steady", "profile"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names", default=DEFAULT_NAMES)
    parser.add_argument("--sanitizer-shape", nargs=3, type=int, metavar=("M", "D", "I"))
    args = parser.parse_args()
    names = args.names.split(",")
    torch.set_num_threads(2)
    libs = {stem: Library(stem) for stem in sorted({VARIANTS[n][0] for n in [*names, "frozen_v6"]})}
    result = dict(shape=SHAPE, device=gpu_state(), mode=args.mode, order=names,
                  scope="FP8 inputs and K128 scales to dense BF16 SwiGLU output, including input scale transpose.")
    if args.mode in ("check", "sanitize"):
        # Odd K128 count and partial M tiles cover both zero-filled TMA tails;
        # the 17025-row and target cases also reuse a CTA across multiple tasks.
        shapes = [tuple(args.sanitizer_shape or (257, 640, 256))] if args.mode == "sanitize" else [
            (17, 128, 128), (257, 640, 256), (513, 1152, 128), (17025, 384, 256), SHAPE]
        result["checks"] = [validate(libs, names, s, 4240+i, s[0] < 1000) for i, s in enumerate(shapes)]
    else:
        tensors, scratch, guards, output, case_fns = make_case(libs, list(dict.fromkeys([*names, "frozen_v6"])), SHAPE, 4244)
        fns = {name: case_fns[name] for name in names}
        if args.mode in ("time", "paired", "steady"):
            case_fns["frozen_v6"]()
            expected = output.clone()
            graphs = verified_graphs(fns, output, expected, 1 if args.mode == "time" else 8)
            result["graph_replay_bitwise"] = names
            warm = torch.cuda.CUDAGraph()
            with torch.cuda.graph(warm):
                for _ in range(8):
                    for fn in fns.values():
                        fn()
            for _ in range(64):
                warm.replay()
            torch.cuda.synchronize()
            if args.mode in ("paired", "steady"):
                warm_replays, timed_replays = (12, 4) if args.mode == "steady" else (1, 2)
                result["sample_operations"] = {"untimed": 8 * warm_replays, "timed": 8 * timed_replays}
                result["comparisons"] = time_pairs(graphs, repeats=8, warm_replays=warm_replays, timed_replays=timed_replays)
                print("paired time change %", {k:round(v["median_paired_change_pct"], 2)
                                                for k,v in result["comparisons"].items()}, flush=True)
            else:
                result["timing"] = timing(fns, rounds=9, samples=20, repeats=8)
                print("Graph us", {k:round(v["median_us"], 3) for k,v in result["timing"].items()}, flush=True)
        else:
            for fn in fns.values():
                for _ in range(3):
                    fn()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                for name, fn in fns.items():
                    torch.cuda.nvtx.range_push(name)
                    fn()
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
    result["device_after"] = gpu_state()
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
