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
ROLL_VARIANTS = {"roll_w1": 1, "roll_w2": 2, "roll_w4": 4, "roll_w8": 8,
                 "roll_stream": 0, "roll_u2": 12, "roll_u4": 14, "roll_u8": 18}
VARIANTS.update({name: ("gemm_work_queue", variant) for name, variant in ROLL_VARIANTS.items()})
CARRY_VARIANTS = {"carry_now": 0, "carry_k4": 4, "carry_k8": 8, "carry_gate": 32,
                  "carry_gate_u2": 12, "carry_gate_u4": 14, "carry_gate_u8": 18}
VARIANTS.update({name: ("gemm_packed_roll", variant) for name, variant in CARRY_VARIANTS.items()})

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
    if any(n in ROLL_VARIANTS for n in graphs):
        candidates += [(name, "roll_stream") for name in
                       ("work_queue", "work_queue_next", "s3_stream", "roll_w1", "roll_w2", "roll_w4", "roll_w8")]
        candidates += [("roll_stream", name) for name in ("roll_u2", "roll_u4", "roll_u8")]
    if any(n in CARRY_VARIANTS for n in graphs):
        candidates += [("carry_now", n) for n in ("carry_k4", "carry_k8", "carry_gate")]
        candidates += [("carry_gate", n) for n in ("carry_gate_u2", "carry_gate_u4", "carry_gate_u8")]
        candidates += [("work_queue", "carry_now"), ("work_queue", "carry_gate"),
                       ("s3_stream", "carry_gate"), ("s3_stream", "carry_gate_u8")]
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
        self.rolling = getattr(self.lib, "gemm_rolling_run", None)
        if self.rolling is not None:
            self.rolling.argtypes = self.run.argtypes
            self.rolling.restype = ctypes.c_int


def gpu_state():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv"], text=True).strip()


def make_case(libraries, names, shape, seed):
    tensors, _, _ = inputs(*shape, seed=seed)
    scratch, outputs, guards = allocate(shape)
    output = outputs[1]
    args = Args(*map(ptr, (*tensors, scratch, None, output)), *shape)
    def bind(name):
        stem, index = VARIANTS[name]
        launch = libraries[stem].rolling if name in ROLL_VARIANTS else libraries[stem].run
        if launch is None:
            raise ValueError(f"{name} requires build.py --rolling")
        def run():
            # CUDA Graph capture uses a side stream chosen at the call site.
            stream = torch.cuda.current_stream().cuda_stream
            check(launch(ctypes.byref(args), index, stream))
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


def trace_windows(lib, args, output, expected, shape, packed=False):
    # globaltimer is in ns. Each row is one CTA-0 task, math/output WG half 0.
    events = ("gate_first", "gate_fourth", "gate_eighth", "gate_last", "up_first",
              "up_last", "up_published", "store_issued" if packed else "up_epilogue", "store_source_free")
    fn = lib.lib.gemm_packed_trace if packed else lib.lib.gemm_rolling_trace
    fn.argtypes = [ctypes.POINTER(Args), ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    m, d, n = shape
    unavailable = {event for event, groups in (("gate_fourth", 4), ("gate_eighth", 8)) if d // 128 < groups}
    count = (((m + 127) // 128) * (n // 128) + 131) // 132
    result = {}
    for window in ((0, 4, 8, 32) if packed else (1, 2, 4, 8, 0)):
        times = torch.zeros((count, len(events)), device=output.device, dtype=torch.int64)
        output.fill_(float("nan"))
        check(fn(ctypes.byref(args), window, torch.cuda.current_stream().cuda_stream, ptr(times), times.numel()))
        records = [dict(zip(events, row, strict=True)) for row in times.cpu().tolist()]
        assert torch.equal(output, expected)
        for row in records:
            assert all((time == 0 if event in unavailable else time > 0) for event, time in row.items())
            assert row["gate_first"] <= row["gate_last"] <= row["up_first"] <= row["up_last"]
        overlap = {event: sum(b[event] < a["store_source_free"] for a, b in zip(records, records[1:]))
                   for event in events[:4] if event not in unavailable}
        if not packed and window == 1:
            assert overlap["gate_first"] == 0, overlap
        if packed and window == 32:
            assert all(b["gate_last"] <= a["up_published"] for a, b in zip(records, records[1:]))
        result[str(window)] = dict(records=records, before_previous_store_source_free=overlap)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "sanitize", "time", "paired", "steady", "profile", "trace", "packed_trace"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names", default=DEFAULT_NAMES)
    parser.add_argument("--shape", nargs=3, type=int, default=SHAPE, metavar=("M", "D", "I"))
    parser.add_argument("--sanitizer-shape", nargs=3, type=int, metavar=("M", "D", "I"))
    args = parser.parse_args()
    shape = tuple(args.shape)
    names = args.names.split(",")
    torch.set_num_threads(2)
    libs = {stem: Library(stem) for stem in sorted({VARIANTS[n][0] for n in [*names, "frozen_v6"]})}
    result = dict(shape=shape, device=gpu_state(), mode=args.mode, order=names,
                  scope="FP8 inputs and K128 scales to dense BF16 SwiGLU output, including input scale transpose.")
    if args.mode in ("check", "sanitize"):
        # Odd K128 count and partial M tiles cover both zero-filled TMA tails;
        # the 17025-row and target cases also reuse a CTA across multiple tasks.
        shapes = [tuple(args.sanitizer_shape or (257, 640, 256))] if args.mode == "sanitize" else [
            (17, 128, 128), (257, 640, 256), (513, 1152, 128), (17025, 384, 256), shape]
        result["checks"] = [validate(libs, names, s, 4240+i, s[0] < 1000) for i, s in enumerate(shapes)]
    else:
        tensors, scratch, guards, output, case_fns = make_case(libs, list(dict.fromkeys([*names, "frozen_v6"])), shape, 4244)
        fns = {name: case_fns[name] for name in names}
        if args.mode in ("trace", "packed_trace"):
            case_fns["frozen_v6"]()
            expected = output.clone()
            native = Args(*map(ptr, (*tensors, scratch, None, output)), *shape)
            packed = args.mode == "packed_trace"
            lib = libs["gemm_packed_roll" if packed else "gemm_work_queue"]
            result["windows"] = trace_windows(lib, native, output, expected, shape, packed)
            print("CTA 0 overlap before output source reuse",
                  {k: v["before_previous_store_source_free"] for k, v in result["windows"].items()}, flush=True)
        elif args.mode in ("time", "paired", "steady"):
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
