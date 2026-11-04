"""Summarize per-warp and whole-tile output windows without summing warps."""
import argparse
import json
from pathlib import Path

import numpy as np


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {"count": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def summarize(folder):
    clocks = np.load(folder / "probe-trace-1-0.npz")["clocks"]
    assert clocks.shape[1:] == (132, 12, 8, 8), clocks.shape
    stages = ["scale_preload", "k_loop", "previous_tma_read_wait",
              "entry_barrier", "convert_address_stsm", "fence_exit_barrier", "tma_submit"]
    warp_values = {n: [] for n in stages}
    tile_values = {n: [] for n in ("issue_span", "r2s_ready_span", "last_math_to_shared_ready",
                                 "last_math_to_tma_submit", "task_span", "next_task_gap")}
    by_position = {n: [] for n in ("first", "middle", "last")}
    totals = []
    overlaps = 0
    for capture in clocks:
        total = 0
        for cta in capture:
            valid = np.all(cta != 0, axis=(1, 2))
            count = int(valid.sum())
            assert count in (11, 12) and valid[:count].all() and not valid[count:].any()
            total += count
            raw = cta[:count].astype(np.int64)
            # A CTA uses one SM clock. Preserve relative ordering across uint32
            # wraparound, including warps which start before warp 0.
            relative = ((raw - raw[0, 0, 0] + (1 << 31)) & 0xffffffff) - (1 << 31)
            assert np.all(np.diff(relative, axis=2) >= 0)
            for task in range(count):
                a = relative[task]
                ready = a[:, 6].max() - a[:, 2].max()
                position = "first" if task == 0 else "last" if task == count-1 else "middle"
                by_position[position].append(ready)
                if task+1 < count:
                    # The next K loop begins after its scale-preload barrier.
                    overlaps += int(relative[task+1, :, 1].min() < a[:, 5].max())
                if position != "middle":
                    continue
                for i, name in enumerate(stages):
                    warp_values[name].extend((a[:, i+1]-a[:, i]).tolist())
                tile_values["issue_span"].append(a[:, 5].max()-a[:, 4].min())
                tile_values["r2s_ready_span"].append(a[:, 6].max()-a[:, 4].min())
                tile_values["last_math_to_shared_ready"].append(ready)
                tile_values["last_math_to_tma_submit"].append(a[:, 7].max()-a[:, 2].max())
                tile_values["task_span"].append(a[:, 7].max()-a[:, 0].min())
                tile_values["next_task_gap"].append(relative[task+1, :, 1].min()-a[:, 5].max())
        assert total == 1536, total
        totals.append(total)
    result = {
        "unit": "SM cycles", "captures": len(clocks), "tasks_per_capture": totals,
        "steady_scope": "exclude first and last task of each CTA",
        "per_warp": {k: stats(v) for k, v in warp_values.items()},
        "whole_tile": {k: stats(v) for k, v in tile_values.items()},
        "last_math_to_shared_ready_by_task_position": {k: stats(v) for k, v in by_position.items()},
        "next_task_k_loop_before_current_last_stsm_timestamp": overlaps,
        "tile_output_bytes": 256*128*2,
    }
    result["epilogue_ready_fraction_of_task_mean"] = (
        result["whole_tile"]["last_math_to_shared_ready"]["mean"] /
        result["whole_tile"]["task_span"]["mean"])
    (folder/"r2s-analysis.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    summarize(p.parse_args().folder)
