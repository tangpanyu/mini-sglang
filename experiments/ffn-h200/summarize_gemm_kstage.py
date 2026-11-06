"""Read matched K-stage NCU actions; verify actual instructions and work."""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import ncu_report
from summarize_v10_scale_sass import METRICS, STALLS, sample_rows


def normalize(s, base=None):
    # NCU renders the group suffix as R24.gsb0; cuobjdump uses R24, gsb0.
    s = s.replace(".gsb", ",gsb").replace(".reuse", "")
    if base is not None:
        # NCU branch destinations are loaded virtual addresses; cuobjdump
        # displays byte offsets relative to the same function's first PC.
        s = re.sub(r"(\bBRA\s+|\bBSSY\s+B\d+,\s*)(0x[0-9a-f]+)",
                   lambda m: m[1] + hex(int(m[2], 16) - base), s)
    return re.sub(r"\s+", "", s).rstrip(";")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    args = p.parse_args()
    directory = args.report.parent
    order = json.loads((directory/"profile.json").read_text())["action_order"]
    patch = json.loads((directory/"patch.json").read_text())
    source_hash = hashlib.sha256((directory/"gemm_kstage.cu").read_bytes()).hexdigest()
    report = ncu_report.load_report(str(args.report)).range_by_idx(0)
    assert report.num_actions() == len(order)
    rows = []
    for i, label in enumerate(order):
        a = report.action_by_idx(i)
        metric = a.metric_by_name("smsp__pcsamp_sample_count")
        ids = metric.correlation_ids()
        base = min(ids.as_uint64(j) for j in range(metric.num_instances()))
        assert "LDC R1" in a.sass_by_pc(base)
        values = {n: a.metric_by_name(n).value() for n in METRICS if a.metric_by_name(n) is not None}
        op = a.metric_by_name("sass__inst_executed_per_opcode_with_modifier_all")
        names = op.correlation_ids()
        all_ops = {str(names.value(j)): op.value(j) for j in range(op.num_instances())}
        counts = {prefix: sum(v for k, v in all_ops.items() if k.startswith(prefix)) for prefix in
                  ("QGMMA", "FFMA", "FMUL", "LDS", "STS", "STG", "LDL", "STL", "R2UR",
                   "WARPGROUP.DEPBAR", "SYNCS.PHASECHK", "SYNCS.ARRIVE", "UTMALDG", "UTMASTG")}
        samples = {}
        for reason in STALLS:
            samples[reason] = sample_rows(a, "smsp__pcsamp_warps_issue_stalled_" + reason + "_not_issued", base)
        source = {n: {"sha256": hashlib.sha256(t.encode()).hexdigest(), "bytes": len(t.encode())}
                  for n, t in a.source_files().items() if n.endswith(("gemm_kstage.cu", "ffn_ablation.cu", "sm90_fp8_gemm_1d2d.cuh"))}
        moved = []
        if label.startswith(("k128_", "k256_")):
            chunks, stages, mode = {
                "k128_s5_tma": (1, 5, 0), "k128_s6_tma": (1, 6, 0), "k256_s3_tma": (2, 3, 0),
                "k256_s2_alias_producer": (2, 2, 0), "k256_s2_consumer_immediate": (2, 2, 1),
                "k256_s2_consumer_deferred_one": (2, 2, 2), "k256_s2_consumer_deferred_two": (2, 2, 3),
                "k256_s2_producer_handoff": (2, 2, 4),
                "k256_s2_consumer_half_output": (2, 2, 5),
                "k256_s3_consumer_half_output": (2, 3, 5),
                "k256_s3_wg_mbarrier": (2, 3, 6),
                "k256_s3_wg_mbarrier_uniform": (2, 3, 8),
                "k256_s3_wg_mbarrier_private_scales": (2, 3, 9),
                "k256_s3_wg_mbarrier_single_arrive": (2, 3, 10),
                "k256_s3_wg_mbarrier_uniform_desc": (2, 3, 11),
                "k256_s3_wg_mbarrier_direct_desc": (2, 3, 12),
                "k256_s3_wg_mbarrier_early_scales": (2, 3, 13),
                "k256_s3_wg_mbarrier_direct_early": (2, 3, 14),
                "k256_s3_wg_mbarrier_late_fmul": (2, 3, 14),
                "k256_s3_wg_mbarrier_interleaved_lds": (2, 3, 14),
                "k256_s3_wg_mbarrier_four_desc_interleaved": (2, 3, 14),
                "k256_s3_wg_mbarrier_v16_q4_after_lds": (2, 3, 12),
                "k256_s3_wg_mbarrier_v16_desc_pipeline": (2, 3, 12),
                "k256_s3_wg_mbarrier_v16_desc_pipeline_q4_after_lds": (2, 3, 12),
            }[label]
            assert a.name() == "gemm_kstage"
            region = next(r for r in patch["kernels"]
                          if (r["chunks"], r["stages"], r.get("output_mode", 0)) == (chunks, stages, mode)
                          and r.get("label", label) == label)
            for inst in region["instructions"]:
                actual = a.sass_by_pc(base + int(inst["to_pc"], 16)).strip()
                assert normalize(actual, base) == normalize(inst["sass"]), (label, inst, actual)
                moved.append({"pc": inst["to_pc"], "sass": actual})
            for inst in region.get("verified_sass", []):
                actual = a.sass_by_pc(base + int(inst["pc"], 16)).strip()
                assert normalize(actual, base) == normalize(inst["sass"]), (label, inst, actual)
            # Check the recorded Q4/FMUL/wait PCs even for unpatched candidates.
            # Early-scale schedules can place FMUL before Q2; do not silently
            # require the old Q4-before-FMUL order for those experiments.
            for window in region["scale_windows"]:
                q4 = a.sass_by_pc(base + int(window["q4_pc"], 16))
                wait = a.sass_by_pc(base + int(window["wait_pc"], 16))
                assert "QGMMA.64x128x32" in q4 and "gsb0" in q4
                assert "WARPGROUP.DEPBAR" in wait
                for pc in window["fmul_pcs"]:
                    assert a.sass_by_pc(base + int(pc, 16)).strip().startswith("FMUL ")
            assert any(n.endswith("gemm_kstage.cu") and r["sha256"] == source_hash for n, r in source.items())
            assert counts["STG"] == counts["LDL"] == counts["STL"] == 0
            assert counts["UTMASTG"] > 0
        rows.append({"action": i, "variant": label, "kernel": a.name(), "base": hex(base), "metrics": values,
                         "opcode_counts": counts, "all_opcode_counts": all_ops, "source": source,
                         "moved_sass": moved, "samples": samples,
                         "sample_totals": {k: sum(r["samples"] for r in v) for k, v in samples.items()}})
        print(i, label, "us", values["gpu__time_duration.sum"]/1000,
              "tensor_elapsed", values["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"])
    controls = [r for r in rows if r["variant"].startswith(("k128_", "k256_"))]
    for key in ("QGMMA", "FFMA", "FMUL", "WARPGROUP.DEPBAR", "UTMALDG"):
        assert len({r["opcode_counts"][key] for r in controls}) == 1, key
    # WG output has four 64x64 stores per tile; old paths have two 128x64 stores.
    # Normalize to copied BF16 elements instead of asserting identical op counts.
    assert len({r["opcode_counts"]["UTMASTG"] *
                (4096 if r["variant"].startswith("k256_s3_wg_mbarrier") else 8192)
                for r in controls}) == 1
    aggregate = {}
    for label in dict.fromkeys(order):
        selected = [r for r in rows if r["variant"] == label]
        aggregate[label] = {
            "metrics": {key: statistics.mean(r["metrics"][key] for r in selected) for key in selected[0]["metrics"]},
            "opcode_counts": {key: statistics.mean(r["opcode_counts"][key] for r in selected) for key in selected[0]["opcode_counts"]},
            "sample_totals": {key: statistics.mean(r["sample_totals"][key] for r in selected) for key in selected[0]["sample_totals"]}}
    (directory/"ncu-analysis.json").write_text(json.dumps({
        "report": args.report.name, "actions": rows, "aggregate": aggregate,
        "captured_sass_and_source_verified": True, "real_output_tma_verified": True,
        "equal_control_arithmetic_and_input_tma_counts": True,
        "equal_output_tma_elements": True, "clock_control": "none"}, indent=2)+"\n")


if __name__ == "__main__":
    main()
