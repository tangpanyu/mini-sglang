"""Extract small NCU evidence while the report is still on the cloud volume."""
import glob
import hashlib
import json
import os
import sys

exe_dir = os.path.dirname(os.path.realpath("/usr/local/cuda/bin/ncu"))
paths = [os.path.join(exe_dir, "extras/python")]
for pattern in ("/usr/local/cuda*/nsight-compute*/extras/python", "/opt/nvidia/nsight-compute/*/extras/python",
                "/opt/nvidia/nsight-compute/*/*/extras/python"):
    paths.extend(glob.glob(pattern))
sys.path[:0] = [p for p in paths if os.path.isdir(p)]
import ncu_report

ctx = ncu_report.load_report(sys.argv[1])
records = []
names = ["gpu__time_duration.sum", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
         "smsp__sass_inst_executed_op_shared_gmma.sum", "sass__inst_executed_global_stores",
         "smsp__sass_inst_executed_op_shared_st.sum", "smsp__sass_inst_executed_op_tma_ld.sum",
         "smsp__warps_eligible.avg.per_cycle_active", "launch__registers_per_thread",
         "smsp__pcsamp_warps_issue_stalled_barrier_not_issued",
         "smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued"]
for ri in range(ctx.num_ranges()):
    r = ctx.range_by_idx(ri)
    for ai in range(r.num_actions()):
        a = r.action_by_idx(ai)
        metrics = {}
        for name in names:
            try:
                metric = a.metric_by_name(name)
                metrics[name] = None if metric is None else metric.value()
            except Exception:
                metrics[name] = None
        m = a.metric_by_name("sass__inst_executed_per_opcode_with_modifier_all")
        ids = m.correlation_ids()
        op = {str(ids.value(i)): m.value(i) for i in range(m.num_instances())}
        counts = {p: sum(v for k, v in op.items() if k.startswith(p))
                  for p in ("QGMMA", "FFMA", "FMUL", "LDS", "STS", "UTMALDG", "MUFU.EX2", "MUFU.RCP", "F2FP", "STG")}
        source = {name: hashlib.sha256(text.encode()).hexdigest()
                  for name, text in a.source_files().items() if name.endswith("/ffn_ablation.cu")}
        records.append({"range": ri, "action": ai, "name": a.name(a.NameBase_MANGLED),
                        "metrics": metrics, "warp_opcode_counts": counts, "source_sha256": source})
with open(sys.argv[2], "w") as f:
    json.dump({"status": "pass", "actions": records, "python_paths": paths}, f, indent=2)
    f.write("\n")
print("NCU_SUMMARY", len(records), "actions", flush=True)
