"""Summarize the frozen M256/H100 comparison without mixing Graph and NCU time."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import ncu_report

from summarize_kstage_swiglu import canonical
from summarize_v10_scale_sass import METRICS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    parser.add_argument('--build', type=Path, default=Path('artifacts/ffn-h200/builds/ffn-m256-g128-u128-u256-v6'))
    args = parser.parse_args()
    folder = args.report.parent
    bench = json.loads((folder/'bench.json').read_text())
    assert bench['device']['name'].startswith('NVIDIA H100')
    assert all(row['bitwise'] for row in bench['checks'].values())
    expected_hash = json.loads((args.build/'build.json').read_text())['sha256']['libgemm_m256.so']
    assert bench['libraries']['/m256-build/libgemm_m256.so'] == expected_hash
    report = ncu_report.load_report(str(args.report)).range_by_idx(0)
    block = next(b for b in (args.build/'sass.txt').read_text().split('Function : ')[1:]
                 if b.splitlines()[0].startswith('_Z9gemm_m256ILi2EE'))
    compiled = [(int(m[1], 16), m[2].strip()+';')
                for m in re.finditer(r'/\*([0-9a-f]+)\*/\s+(.*?)\s*;', block)]
    wanted = METRICS + ['dram__bytes_read.sum', 'dram__bytes_write.sum', 'dram__bytes.sum',
                        'dram__bytes.sum.per_second', 'lts__t_sector_hit_rate.pct']
    rows = []
    for i in range(report.num_actions()):
        action = report.action_by_idx(i)
        values = {key: action.metric_by_name(key).value() for key in wanted
                  if action.metric_by_name(key) is not None}
        row = dict(action=i, kernel=action.name(), metrics=values)
        metric = action.metric_by_name('sass__inst_executed_per_opcode_with_modifier_all')
        if metric is not None:
            ids = metric.correlation_ids()
            counts = {str(ids.value(j)): metric.value(j) for j in range(metric.num_instances())}
            row['counts'] = {p: sum(v for k, v in counts.items() if k.startswith(p))
                             for p in ('QGMMA', 'FFMA', 'MUFU', 'LDL', 'STL', 'UTMALDG', 'UTMASTG')}
        if action.name() == 'gemm_m256':
            metric = action.metric_by_name('smsp__pcsamp_sample_count')
            ids = metric.correlation_ids()
            base = min(ids.as_uint64(j) for j in range(metric.num_instances()))
            checked = 0
            for pc, inst in compiled:
                if not re.search(r'\b(?:QGMMA|LDS|FMUL|FFMA|UTMALDG|UTMASTG)', inst):
                    continue
                actual = action.sass_by_pc(base+pc).strip()
                assert canonical(actual, base) == canonical(inst), (hex(pc), actual, inst)
                checked += 1
            row['verified_sass_instructions'] = checked
            source_hash = hashlib.sha256((args.build/'gemm_m256.cu').read_bytes()).hexdigest()
            assert any(n.endswith('gemm_m256.cu') and hashlib.sha256(s.encode()).hexdigest() == source_hash
                       for n, s in action.source_files().items())
            row['verified_source_sha256'] = source_hash
            assert row['counts']['LDL'] == row['counts']['STL'] == 0
        rows.append(row)
    ours = next(r for r in rows if r['kernel'] == 'gemm_m256')
    dg = next(r for r in rows if 'sm90_fp8_gemm_1d2d' in r['kernel'])
    epi = next(r for r in rows if 'act_and_mul_kernel' in r['kernel'])
    assert ours['counts']['QGMMA'] == dg['counts']['QGMMA']
    timing = bench['timing']
    a, b = timing['m256_v6_original'], timing['deepgemm_vllm']
    summary = dict(
        graph_us={k: v['median_us'] for k, v in timing.items()},
        slower_than_deepgemm_vllm_pct=(a['median_us']/b['median_us']-1)*100,
        faster_than_deepgemm_vllm_rounds=sum(x < y for x, y in zip(a['round_medians_us'], b['round_medians_us'])),
        ncu_us={name: row['metrics']['gpu__time_duration.sum']/1000
                for name, row in [('m256_main', ours), ('deepgemm_main', dg), ('vllm_epilogue', epi)]},
        tensor_elapsed_pct={name: row['metrics']['sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed']
                            for name, row in [('m256_main', ours), ('deepgemm_main', dg)]},
        dram_elapsed_pct={name: row['metrics']['gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed']
                          for name, row in [('m256_main', ours), ('deepgemm_main', dg), ('vllm_epilogue', epi)]})
    output = dict(report=args.report.name, report_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
                  device=bench['device'], scope=bench['scope'], summary=summary, actions=rows,
                  interpretation='Graph includes scale preparation and epilogue. NCU durations are separate replay measurements; do not sum or subtract them as Graph components.')
    (folder/'analysis.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
