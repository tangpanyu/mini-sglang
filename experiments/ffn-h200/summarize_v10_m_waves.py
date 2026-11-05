"""Read the six-action H200 report and verify the exact measured wave builds."""
import argparse
import hashlib
import json
from pathlib import Path

import ncu_report
from summarize_v10_scale_sass import METRICS, STALLS, sample_rows

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "artifacts/ffn-h200/builds/ffn-v10-m128-vs-m256-waves-compare-v2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--build", default=BUILD.name)
    p.add_argument("--allow-predicated-stores", action="store_true",
                   help="Audit the archived first revision, whose debug stores issue with all predicates false")
    args = p.parse_args()
    manifest = json.loads((BUILD.parent / args.build / "comparison.json").read_text())
    report = ncu_report.load_report(str(args.report)).range_by_idx(0)
    assert report.num_actions() == len(manifest["action_order"])
    rows = []
    for i, label in enumerate(manifest["action_order"]):
        action = report.action_by_idx(i)
        m = action.metric_by_name("smsp__pcsamp_sample_count")
        ids = m.correlation_ids()
        base = min(ids.as_uint64(j) for j in range(m.num_instances()))
        assert action.sass_by_pc(base).strip().startswith("LDC R1")
        verified = {}
        for group in manifest["versions"][label]["groups"]:
            for key, prefix in (("qgmma_pcs", "QGMMA"), ("fmul_pcs", "FMUL"), ("wait_pc", "WARPGROUP.DEPBAR")):
                for pc in ([group[key]] if key == "wait_pc" else group[key]):
                    op = action.sass_by_pc(base + int(pc, 16)).strip()
                    assert op.startswith(prefix), (label, pc, op)
                    verified[pc] = op
        values = {n: action.metric_by_name(n).value() for n in METRICS if action.metric_by_name(n) is not None}
        op = action.metric_by_name("sass__inst_executed_per_opcode_with_modifier_all")
        opids = op.correlation_ids()
        all_ops = {str(opids.value(j)): op.value(j) for j in range(op.num_instances())}
        counts = {prefix: sum(v for k, v in all_ops.items() if k.startswith(prefix)) for prefix in
                  ("QGMMA", "FFMA", "FMUL", "LDS", "STG", "LDL", "STL", "WARPGROUP.DEPBAR", "SYNCS", "R2UR", "UTMALDG")}
        sources = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in action.source_files().items()
                   if name.endswith(("ffn_ablation.cu", "ffn_v10_waves.cuh"))}
        expected = manifest["versions"][label]["sources"]
        required = ["ffn_ablation.cu"] + ([] if label == "m128s5" else ["ffn_v10_waves.cuh"])
        assert all(expected[name] in sources.values() for name in required), sources
        samples = {reason: sample_rows(action, "smsp__pcsamp_warps_issue_stalled_" + reason + "_not_issued", base)
                   for reason in STALLS + ["misc"]}
        rows.append({"action": i, "label": label, "kernel": action.name(), "base": hex(base),
                     "metrics": values, "opcode_counts": counts, "verified_sass": verified,
                     "sources": sources, "samples_not_issued": samples})
        print(i, label, "us", values["gpu__time_duration.sum"] / 1000,
              "tensor_elapsed_pct", values["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"],
              "shared_bytes", values["launch__shared_mem_per_block"])
    parity = {op: len({r["opcode_counts"][op] for r in rows}) == 1
              for op in ("QGMMA", "FFMA", "FMUL", "WARPGROUP.DEPBAR")}
    assert all(parity.values()), parity
    no_store_issues = all(r["opcode_counts"]["STG"] == 0 for r in rows)
    assert no_store_issues or args.allow_predicated_stores
    assert all(r["opcode_counts"][op] == 0 for r in rows for op in ("LDL", "STL"))
    assert all(r["metrics"]["launch__grid_size"] == 132 and r["metrics"]["launch__block_size"] == 384 for r in rows)
    result = {"report": str(args.report), "actions": rows, "arithmetic_parity": parity,
              "zero_output_and_spill_instructions": no_store_issues, "captured_schedule_and_source_verified": True,
              "clock_control": "none", "scope": "diagnostic v10 GEMM+scale; excludes the full fused epilogue"}
    (args.report.parent / "ncu-analysis.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
