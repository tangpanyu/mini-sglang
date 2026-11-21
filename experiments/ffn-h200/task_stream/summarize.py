"""Join NCU kernel symbols to the build and to randomized, replay-validated Graph timings."""
import argparse
import json
from pathlib import Path
from statistics import median

import ncu_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    folder = args.evidence
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    timing, profile, build = read("time"), read("profile"), read("build")
    assert set(timing["graph_replay_bitwise"]) == set(timing["timing"])
    assert all(command["returncode"] == 0 for command in read("steps").values())
    assert timing["device"].splitlines()[1].split(",")[1] == profile["device"].splitlines()[1].split(",")[1]
    report, = folder.glob("*.ncu-rep")
    actions = ncu_report.load_report(str(report)).range_by_idx(0)
    assert actions.num_actions() == len(profile["order"])
    native = {fn["symbol"]:fn for lib in build["builds"] for fn in lib["functions"]}
    rows = {}
    for i, label in enumerate(profile["order"]):
        action = actions.action_by_idx(i)
        symbol = action.name(action.NameBase_MANGLED)
        static = native.get(symbol)
        assert static is not None or label == "frozen_v6", (label, symbol)
        def value(name):
            metric = action.metric_by_name(name)
            if metric is None or metric.value() is None:
                raise RuntimeError(f"missing NCU metric {name} for {label}")
            return metric.value()
        requests = value("sm__icc_requests.sum")
        lookup_misses = value("sm__icc_requests_lookup_miss.sum")
        rows[label] = dict(
            graph_us=timing["timing"][label]["median_us"], round_us=timing["timing"][label]["round_medians_us"],
            ncu_us=value("gpu__time_duration.sum") / 1000, sass_instructions=static["instructions"] if static else None,
            tensor_pct=value("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
            dram_pct=value("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
            dram_read_bytes=value("dram__bytes_read.sum"), dram_write_bytes=value("dram__bytes_write.sum"),
            l2_hit_pct=value("lts__t_sector_hit_rate.pct"),
            icc_requests=requests, icc_miss=lookup_misses, icc_miss_pct=100*lookup_misses/requests,
            icc_tag_miss=value("sm__icc_requests_lookup_miss_tag_miss.sum"),
            icc_tag_hit=value("sm__icc_requests_lookup_miss_tag_hit.sum"),
            icc_tag_unavailable=value("sm__icc_requests_lookup_miss_tag_unavailable.sum"),
            no_instruction_per_issue=value("smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"),
            warp_instructions=value("smsp__inst_executed.sum"), tensor_instructions=value("smsp__inst_executed_pipe_tensor.sum"),
            l2_read_sectors=value("lts__t_sectors_op_read.sum"),
            symbol=symbol)
        for key, metric in (("shared_bytes", "launch__shared_mem_per_block"),
                            ("registers_per_thread", "launch__registers_per_thread"),
                            ("barrier_per_issue", "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")):
            if metric in action.metric_names():
                rows[label][key] = value(metric)
    pairs = {}
    comparisons = [("m128_loop", candidate) for candidate in ("m128_unroll2","m128_unroll4","m128_io4","m128_math4")]
    comparisons += [("m256_whole","m256_split"), ("m256_split","m256_early"),
                    ("s3_drain","s3_stream"), ("s3_stream","s3_stream_early"), ("s3_drain","s3_drain_two_weights")]
    if (folder/"paired.json").is_file():
        comparisons = [key.split(" -> ") for key in read("paired")["comparisons"]]
    for before, after in comparisons:
        if before not in rows or after not in rows:
            continue
        old, new = rows[before], rows[after]
        diffs = [100*(b/a-1) for a,b in zip(old["round_us"], new["round_us"], strict=True)]
        pairs[before + " -> " + after] = dict(median_time_change_pct=100*(new["graph_us"]/old["graph_us"]-1),
                                               median_paired_round_change_pct=median(diffs), faster_rounds=sum(x<0 for x in diffs),
                                               paired_round_deltas_pct=diffs)
    data = dict(shape=timing["shape"], device=timing["device"], rounds=len(next(iter(rows.values()))["round_us"]),
                rows=rows, comparisons=pairs, report=report.name)
    (folder/"summary.json").write_text(json.dumps(data, indent=2)+"\n")
    for name, r in rows.items():
        print(f"{name:24} {r['graph_us']:7.2f} us  {r['tensor_pct']:5.1f}% tensor  "
              f"{r['icc_miss_pct']:5.1f}% ICC miss  {r['no_instruction_per_issue']:5.3f} no instruction / issue")


if __name__ == "__main__":
    main()
