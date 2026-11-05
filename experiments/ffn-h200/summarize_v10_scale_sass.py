"""Verify the captured SASS and compare matching v10 NCU actions locally.

Run with Nsight Compute's extras/python on PYTHONPATH.
"""
import argparse
import hashlib
import json
from pathlib import Path

import ncu_report


METRICS = [
    "gpu__time_duration.sum", "sm__cycles_elapsed.avg", "sm__cycles_active.avg",
    "sm__cycles_elapsed.avg.per_second",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed.sum", "smsp__warps_active.avg.per_cycle_active",
    "smsp__warps_eligible.avg.per_cycle_active", "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread", "launch__shared_mem_per_block", "launch__grid_size",
    "launch__block_size", "smsp__pcsamp_sample_count",
    "l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
]
STALLS = ["short_scoreboard", "long_scoreboard", "barrier", "wait", "math_pipe_throttle", "dispatch_stall"]
ORDER = ["original", "interleaved", "interleaved", "original"]


def sample_rows(action, name, base):
    m = action.metric_by_name(name)
    if m is None:
        return []
    ids = m.correlation_ids()
    rows = [{"pc": hex(ids.as_uint64(i)-base), "samples": m.as_uint64(i),
             "sass": action.sass_by_pc(ids.as_uint64(i)).strip()}
            for i in range(m.num_instances()) if m.as_uint64(i)]
    return sorted(rows, key=lambda x: -x["samples"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--stage-depth", action="store_true")
    args = p.parse_args()
    r = ncu_report.load_report(str(args.report)).range_by_idx(0)
    assert r.num_actions() == 4
    rows = []
    order = ["stage3", "stage5", "stage5", "stage3"] if args.stage_depth else ORDER
    for i, name in enumerate(order):
        a = r.action_by_idx(i)
        m = a.metric_by_name("smsp__pcsamp_sample_count")
        ids = m.correlation_ids()
        base = min(ids.as_uint64(j) for j in range(m.num_instances()))
        assert "LDC R1, c[0x0][0x28]" in a.sass_by_pc(base), "Unverified function base"
        offset = 0x40 if name == "stage5" else 0
        pcs = tuple(pc + offset for pc in (0x10a0, 0x10b0, 0x10c0, 0x2b70, 0x2b80, 0x2b90))
        code = {hex(pc): a.sass_by_pc(base+pc).strip() for pc in pcs}
        expected = ["FMUL", "FMUL", "QGMMA"] if name == "original" else ["QGMMA", "FMUL", "FMUL"]
        assert all(code[hex(pc)].startswith(op) for pc, op in zip(pcs, expected*2)), code
        assert all("WARPGROUP.DEPBAR.LE" in a.sass_by_pc(base+pc+offset) for pc in (0x10d0, 0x2ba0))
        values = {n: a.metric_by_name(n).value() for n in METRICS if a.metric_by_name(n) is not None}
        op = a.metric_by_name("sass__inst_executed_per_opcode_with_modifier_all")
        op_ids = op.correlation_ids()
        all_ops = {str(op_ids.value(j)): op.value(j) for j in range(op.num_instances())}
        counts = {p: sum(v for k, v in all_ops.items() if k.startswith(p))
                  for p in ("QGMMA", "FFMA", "FMUL", "LDS", "STG", "R2UR", "WARPGROUP.DEPBAR")}
        samples = {}
        for reason in STALLS:
            for suffix in ("", "_not_issued"):
                metric = "smsp__pcsamp_warps_issue_stalled_"+reason+suffix
                samples[reason+suffix] = sample_rows(a, metric, base)
        short = samples["short_scoreboard_not_issued"]
        source = {n: {"sha256": hashlib.sha256(t.encode()).hexdigest(), "bytes": len(t.encode())}
                  for n, t in a.source_files().items() if n.endswith("ffn_ablation.cu")}
        assert source and all(s["bytes"] for s in source.values()), "Main source missing"
        row = {"action": i, "variant": name, "kernel": a.name(), "base": hex(base),
               "metrics": values, "opcode_counts": counts, "changed_region_sass": code,
               "short_not_issued_total": sum(s["samples"] for s in short),
               "scale_fmul_short_not_issued": sum(s["samples"] for s in short if s["sass"].startswith("FMUL")),
               "source": source, "samples": samples}
        rows.append(row)
        print(i, name, "us", values["gpu__time_duration.sum"]/1000,
              "tensor_elapsed_pct", values["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"],
              "scale_short_samples", row["scale_fmul_short_not_issued"])
    equal_ops = ("QGMMA", "FFMA", "FMUL", "LDS", "STG", "WARPGROUP.DEPBAR")
    if not args.stage_depth:
        equal_ops += ("R2UR",)
    for key in equal_ops:
        assert len({r["opcode_counts"][key] for r in rows}) == 1, (key, [r["opcode_counts"][key] for r in rows])
    equal_resources = ("launch__grid_size", "launch__block_size") if args.stage_depth else (
        "launch__registers_per_thread", "launch__shared_mem_per_block", "launch__grid_size", "launch__block_size")
    for key in equal_resources:
        assert len({r["metrics"][key] for r in rows}) == 1
    (args.report.parent/"ncu-analysis.json").write_text(json.dumps({"report": str(args.report), "actions": rows,
        "instruction_and_resource_parity": not args.stage_depth,
        "matched_opcode_counts": equal_ops, "matched_resource_metrics": equal_resources,
        "captured_binary_order_verified": True, "stage_depth_comparison": args.stage_depth,
        "clock_control": "none"}, indent=2)+"\n")


if __name__ == "__main__":
    main()
