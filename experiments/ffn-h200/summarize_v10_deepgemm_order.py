"""Verify the captured DeepGEMM-order SASS and matching work; CPU only."""
import argparse
import hashlib
import json
from pathlib import Path

import ncu_report
from summarize_v10_scale_sass import METRICS, STALLS, sample_rows


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "artifacts/ffn-h200/builds/ffn-v10-stage5-deepgemm-order-compare-v1"
ORDER = ("earlyquery", "dgorder", "dgorder", "earlyquery")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    args = p.parse_args()
    manifest = json.loads((BUILD / "comparison.json").read_text())
    expected = {pc: op for group in manifest["candidate_sass_groups"] for pc, op in group["instructions"].items()}
    r = ncu_report.load_report(str(args.report)).range_by_idx(0)
    assert r.num_actions() == 4
    rows = []
    for i, label in enumerate(ORDER):
        a = r.action_by_idx(i)
        m = a.metric_by_name("smsp__pcsamp_sample_count")
        ids = m.correlation_ids()
        base = min(ids.as_uint64(j) for j in range(m.num_instances()))
        assert a.sass_by_pc(base).strip().startswith("LDC R1")
        points = expected if label == "dgorder" else {
            "0x11a0": "QGMMA", "0x11b0": "FMUL", "0x11c0": "FMUL",
            "0x2d40": "QGMMA", "0x2d50": "FMUL", "0x2d60": "FMUL"}
        captured = {pc: a.sass_by_pc(base + int(pc, 16)).strip() for pc in points}
        assert all(captured[pc].startswith(op.split()[0]) for pc, op in points.items()), captured
        if label == "dgorder":
            def normalize(op):
                return " ".join(op.replace(".reuse", "").replace("R24.gsb0", "R24, gsb0").rstrip(";").split())
            assert all(normalize(captured[pc]) == normalize(op) for pc, op in points.items()), captured
        values = {n: a.metric_by_name(n).value() for n in METRICS if a.metric_by_name(n) is not None}
        op = a.metric_by_name("sass__inst_executed_per_opcode_with_modifier_all")
        opids = op.correlation_ids()
        all_ops = {str(opids.value(j)): op.value(j) for j in range(op.num_instances())}
        counts = {p: sum(v for k, v in all_ops.items() if k.startswith(p))
                  for p in ("QGMMA", "FFMA", "FMUL", "LDS", "STG", "LDL", "STL", "WARPGROUP.DEPBAR", "SYNCS", "R2UR")}
        samples = {reason + suffix: sample_rows(a, "smsp__pcsamp_warps_issue_stalled_" + reason + suffix, base)
                   for reason in STALLS + ["misc"] for suffix in ("", "_not_issued")}
        source = {n: hashlib.sha256(t.encode()).hexdigest()
                  for n, t in a.source_files().items() if n.endswith("ffn_ablation.cu")}
        assert manifest["versions"][label]["source_sha256"] in source.values(), source
        short = samples["short_scoreboard_not_issued"]
        row = {"action": i, "variant": label, "base": hex(base), "metrics": values,
               "opcode_counts": counts, "verified_sass": captured, "samples": samples, "source": source,
               "scale_fmul_short_not_issued": sum(x["samples"] for x in short if x["sass"].startswith("FMUL")),
               "short_not_issued_total": sum(x["samples"] for x in short),
               "long_not_issued_total": sum(x["samples"] for x in samples["long_scoreboard_not_issued"])}
        rows.append(row)
        print(i, label, "us", values["gpu__time_duration.sum"] / 1000,
              "tensor_elapsed_pct", values["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"],
              "scale_short_samples", row["scale_fmul_short_not_issued"])
    equal_ops = ("QGMMA", "FFMA", "FMUL", "LDS", "STG", "LDL", "STL", "WARPGROUP.DEPBAR")
    equal_resources = ("launch__registers_per_thread", "launch__shared_mem_per_block", "launch__grid_size", "launch__block_size")
    parity = {k: len({r["opcode_counts"][k] for r in rows}) == 1 for k in equal_ops}
    parity.update({k: len({r["metrics"][k] for r in rows}) == 1 for k in equal_resources})
    result = {"report": str(args.report), "actions": rows, "parity": parity,
              "captured_schedule_and_source_verified": True, "clock_control": "none",
              "limits": ["Source reordering also changes register allocation, address preparation and barrier placement.",
                         "PC sample counts are not elapsed time or an isolated cause of the speed difference."]}
    (args.report.parent / "ncu-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    assert all(parity.values()), parity


if __name__ == "__main__":
    main()
