"""Audit the four captured early-query actions; CPU only, no kernel launches."""
import argparse
import hashlib
import json
from pathlib import Path

import ncu_report
from summarize_v10_scale_sass import METRICS, STALLS, sample_rows


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "artifacts/ffn-h200/builds/ffn-v10-stage5-early-query-compare-v1"
ORDER = ("stage5", "earlyquery", "earlyquery", "stage5")
POINTS = {
    "stage5": {0xce0: "SYNCS.PHASECHK", 0xcf0: "@!P0", 0x27a0: "SYNCS.PHASECHK", 0x27b0: "@!P0",
               0x10e0: "QGMMA", 0x10f0: "FMUL", 0x1100: "FMUL", 0x2bb0: "QGMMA"},
    "earlyquery": {0xb10: "@P1", 0xca0: "@P0", 0xd00: "SYNCS.PHASECHK", 0xd10: "@!P0", 0x1470: "@P1",
                   0x26a0: "@P1", 0x2830: "@P0", 0x2890: "SYNCS.PHASECHK", 0x28a0: "@!P0", 0x2e00: "@P1",
                   0x11a0: "QGMMA", 0x11b0: "FMUL", 0x11c0: "FMUL", 0x2d40: "QGMMA"},
}
# ptxas drains the outstanding query's scoreboard slot at the loop-header
# branch before the later P0 branch consumes the token. Count both sites.
USES = {"stage5": (0xcf0, 0x27b0), "earlyquery": (0xb10, 0xca0, 0xd10, 0x26a0, 0x2830, 0x28a0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    args = p.parse_args()
    manifest = json.loads((BUILD / "comparison.json").read_text())
    r = ncu_report.load_report(str(args.report)).range_by_idx(0)
    assert r.num_actions() == len(ORDER)
    rows = []
    for i, label in enumerate(ORDER):
        a = r.action_by_idx(i)
        m = a.metric_by_name("smsp__pcsamp_sample_count")
        ids = m.correlation_ids()
        base = min(ids.as_uint64(j) for j in range(m.num_instances()))
        assert a.sass_by_pc(base).strip().startswith("LDC R1")
        code = {hex(pc): a.sass_by_pc(base + pc).strip() for pc in POINTS[label]}
        assert all(code[hex(pc)].startswith(prefix) for pc, prefix in POINTS[label].items()), code
        values = {n: a.metric_by_name(n).value() for n in METRICS if a.metric_by_name(n) is not None}
        op = a.metric_by_name("sass__inst_executed_per_opcode_with_modifier_all")
        opids = op.correlation_ids()
        all_ops = {str(opids.value(j)): op.value(j) for j in range(op.num_instances())}
        counts = {p: sum(v for k, v in all_ops.items() if k.startswith(p))
                  for p in ("QGMMA", "FFMA", "FMUL", "LDS", "STG", "WARPGROUP.DEPBAR", "SYNCS", "R2UR")}
        samples = {reason + suffix: sample_rows(a, "smsp__pcsamp_warps_issue_stalled_" + reason + suffix, base)
                   for reason in STALLS for suffix in ("", "_not_issued")}
        pc_values = {}
        for name in ("inst_executed", "thread_inst_executed_true"):
            metric = a.metric_by_name(name)
            pcids = metric.correlation_ids()
            pc_values[name] = {hex(pcids.as_uint64(j)-base): metric.value(j)
                               for j in range(metric.num_instances()) if metric.value(j)}
        source = {n: hashlib.sha256(t.encode()).hexdigest()
                  for n, t in a.source_files().items() if n.endswith("ffn_ablation.cu")}
        assert manifest["versions"][label]["source_sha256"] in source.values(), source
        long_samples = samples["long_scoreboard_not_issued"]
        row = {"action": i, "variant": label, "base": hex(base), "metrics": values, "opcode_counts": counts,
               "verified_sass": code, "samples": samples, "pc_values": pc_values, "source": source,
               "consumer_query_long_not_issued": sum(x["samples"] for x in long_samples if int(x["pc"], 16) in USES[label]),
               "long_not_issued_total": sum(x["samples"] for x in long_samples)}
        rows.append(row)
        print(i, label, "us", values["gpu__time_duration.sum"]/1000,
              "tensor_elapsed_pct", values["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"],
              "consumer_query_long_samples", row["consumer_query_long_not_issued"],
              "long_samples", row["long_not_issued_total"])
    equal_ops = ("QGMMA", "FFMA", "FMUL", "LDS", "STG", "WARPGROUP.DEPBAR")
    equal_resources = ("launch__registers_per_thread", "launch__shared_mem_per_block", "launch__grid_size", "launch__block_size")
    parity = {k: len({r["opcode_counts"][k] for r in rows}) == 1 for k in equal_ops}
    parity.update({k: len({r["metrics"][k] for r in rows}) == 1 for k in equal_resources})
    result = {"report": str(args.report), "actions": rows, "parity": parity,
              "captured_schedule_and_source_verified": True, "clock_control": "none",
              "limits": ["Source change also changes instruction scheduling and register allocation; this is not a byte-only query relocation.",
                         "PC samples are not elapsed cycles; no claim that all Long Scoreboard is eliminated.",
                         "Counters and sampling may be collected in separate replay passes."]}
    (args.report.parent / "ncu-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    assert all(parity.values()), parity


if __name__ == "__main__":
    main()
