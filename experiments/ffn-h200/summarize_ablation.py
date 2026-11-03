"""Extract actual instruction counts from the saved NCU full reports."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/opt/nvidia/nsight-compute/2026.1.1/extras/python")
import ncu_report

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/ffn-h200"
EVIDENCE = ART / "evidence"


def value(action, name):
    metric = action.metric_by_name(name)
    return None if metric is None else metric.value()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", help="label:comma-separated-variant-ids")
    parser.add_argument("--output", required=True)
    parser.add_argument("--build", default="ffn-component-ablation-v2")
    args = parser.parse_args()
    build = json.loads((ART / "builds" / args.build / "build.json").read_text())
    results = {}
    for spec in args.reports:
        label, ids = spec.split(":", 1)
        variants = [int(v) for v in ids.split(",")]
        run = json.loads((EVIDENCE / (label + ".json")).read_text())
        assert run["returncode"] == 0, label
        report = ncu_report.load_report(str(EVIDENCE / (label + ".ncu-rep")))
        assert report.num_ranges() == 1 and report.range_by_idx(0).num_actions() == len(variants)
        for i, variant in enumerate(variants):
            action = report.range_by_idx(0).action_by_idx(i)
            assert re.search(r"fused_ffnILi" + str(variant) + r"ELi3ELb1", action.name(action.NameBase_MANGLED))
            names = ["gpu__time_duration.sum", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                     "smsp__sass_inst_executed_op_shared_gmma.sum", "sass__inst_executed_global_stores",
                     "smsp__sass_inst_executed_op_shared_st.sum", "smsp__sass_inst_executed_op_tma_ld.sum",
                     "smsp__warps_eligible.avg.per_cycle_active", "launch__registers_per_thread",
                     "smsp__pcsamp_warps_issue_stalled_barrier_not_issued",
                     "smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued"]
            metrics = {name: value(action, name) for name in names}
            op = action.metric_by_name("sass__inst_executed_per_opcode_with_modifier_all")
            ids = op.correlation_ids()
            values = {str(ids.value(j)): op.value(j) for j in range(op.num_instances())}
            counts = {name: sum(v for k, v in values.items() if k.startswith(name))
                      for name in ("QGMMA", "FFMA", "FMUL", "LDS", "STS", "UTMALDG",
                                   "MUFU.EX2", "MUFU.RCP", "F2FP", "STG")}
            assert metrics["smsp__sass_inst_executed_op_shared_gmma.sum"] == 3145728, (variant, metrics)
            assert counts["QGMMA"] == 3145728, (variant, counts)
            if variant in (9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21):
                assert metrics["sass__inst_executed_global_stores"] == 0, (variant, metrics)
            if variant in (3, 17, 18):
                assert counts["F2FP"] == 393216, (variant, counts)
            if variant in (9, 13, 21):
                assert counts["MUFU.EX2"] == 786432, (variant, counts)
            if variant in (10, 12, 14, 15, 16, 19, 20):
                assert counts["MUFU.EX2"] == 0, (variant, counts)
            source = {name: hashlib.sha256(text.encode()).hexdigest()
                      for name, text in action.source_files().items() if name.endswith("/ffn_ablation.cu")}
            assert list(source.values()) == [build["sha256"]["ffn_ablation.cu"]], (variant, source)
            results[str(variant)] = {"label": label, "action": i, "metrics": metrics,
                                     "warp_opcode_counts": counts, "source_sha256": source}
    if "14" in results and "15" in results:
        assert results["14"]["warp_opcode_counts"]["FFMA"] > results["15"]["warp_opcode_counts"]["FFMA"] * 10
    output = {"status": "pass", "build": args.build, "shape": [2048, 4096, 12288], "profiles": results,
              "note": "NCU instruction counts are per warp; NCU durations are not CUDA Graph timings."}
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print("PASS", ", ".join("v" + k for k in results), args.output)


if __name__ == "__main__":
    main()
