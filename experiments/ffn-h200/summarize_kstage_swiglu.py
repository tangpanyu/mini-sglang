"""Verify real SASS/work and summarize matched BF16 SwiGLU NCU actions."""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import ncu_report
from summarize_gemm_kstage import normalize
from summarize_v10_scale_sass import METRICS


def canonical(text, base=None):
    text = re.sub(r'`\([^)]*\)\s*', '', text)  # NCU's optional branch label.
    # NCU prints the TMA descriptor before the two addresses; cuobjdump last.
    text = re.sub(r'(UTMALDG\.\S+)\s+(\[[^]]+\]),\s*(\[[^]]+\]),\s*(desc\[[^]]+\])',
                  r'\1 \4, \2, \3', text)
    if base is not None:
        text = re.sub(r'(\b(?:BRA\.DIV\s+UR\d+|WARPSYNC\.COLLECTIVE\s+R\d+),\s*)(0x[0-9a-f]+)',
                      lambda m: m[1] + hex(int(m[2], 16) - base), text)
    return normalize(text, base)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    parser.add_argument('--baseline', type=Path, default=Path('artifacts/ffn-h200/builds/ffn-gemm-v16-desc-pipeline-sass-v2'))
    args = parser.parse_args()
    directory = args.report.parent
    order = json.loads((directory/'profile.json').read_text())['action_order']
    patch = json.loads((directory/'patch.json').read_text())
    baseline = json.loads((args.baseline/'patch.json').read_text())
    baseline_kernel = next(r for r in baseline['kernels'] if r['label'].endswith('v16_desc_pipeline'))
    sources = {'fused': hashlib.sha256((directory/'gemm_kstage.cu').read_bytes()).hexdigest(),
               'split': hashlib.sha256((args.baseline/'gemm_kstage.cu').read_bytes()).hexdigest()}
    report = ncu_report.load_report(str(args.report)).range_by_idx(0)
    assert report.num_actions() == len(order) == 12
    rows = []
    for i, spec in enumerate(order):
        a = report.action_by_idx(i)
        values = {k: a.metric_by_name(k).value() for k in METRICS if a.metric_by_name(k) is not None}
        op = a.metric_by_name('sass__inst_executed_per_opcode_with_modifier_all')
        ids = op.correlation_ids()
        counts = {str(ids.value(j)): op.value(j) for j in range(op.num_instances())}
        totals = {prefix: sum(v for k, v in counts.items() if k.startswith(prefix)) for prefix in
                  ('QGMMA', 'FFMA', 'FMUL', 'MUFU', 'LDS', 'STS', 'STG', 'LDL', 'STL', 'UTMALDG', 'UTMASTG')}
        verified = False
        if spec['role'] == 'main' and spec['variant'] != 'deepgemm_plus_swiglu':
            assert a.name() == 'gemm_kstage'
            metric = a.metric_by_name('smsp__pcsamp_sample_count')
            pcids = metric.correlation_ids()
            base = min(pcids.as_uint64(j) for j in range(metric.num_instances()))
            assert 'LDC R1' in a.sass_by_pc(base)
            fused = spec['variant'].startswith('fused')
            record = next(r for r in patch['kernels'] if r['label'] == spec['variant']) if fused else baseline_kernel
            check_ops = record['verified_sass'] if fused else [dict(pc=x['to_pc'], sass=x['sass']) for x in record['instructions']]
            for inst in check_ops:
                actual = a.sass_by_pc(base+int(inst['pc'], 16)).strip()
                assert canonical(actual, base) == canonical(inst['sass']), (spec, inst, actual)
            expected_source = sources['fused' if fused else 'split']
            assert any(n.endswith('gemm_kstage.cu') and hashlib.sha256(t.encode()).hexdigest() == expected_source
                       for n, t in a.source_files().items())
            assert totals['LDL'] == totals['STL'] == totals['STG'] == 0
            verified = True
        elif spec['role'] == 'epilogue':
            assert a.name() == 'kstage_swiglu_bf16'
        else:
            assert 'sm90_fp8_gemm_1d2d' in a.name()
        rows.append(dict(action=i, **spec, kernel=a.name(), metrics=values, counts=totals,
                         sass_source_verified=verified))
        print(i, spec, 'us', values['gpu__time_duration.sum']/1000)
    aggregate = {}
    labels = list(dict.fromkeys(x['variant'] for x in order))
    for label in labels:
        selected = [r for r in rows if r['variant'] == label and r['role'] == 'main']
        m = {k: statistics.mean(x['metrics'][k] for x in selected) for k in selected[0]['metrics']}
        epilogue = [r for r in rows if r['variant'] == label and r['role'] == 'epilogue']
        aggregate[label] = dict(main_us=m['gpu__time_duration.sum']/1000,
                               epilogue_us=statistics.mean(x['metrics']['gpu__time_duration.sum']/1000 for x in epilogue) if epilogue else 0,
                               tensor_elapsed_pct=m['sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed'],
                               sm_cycles=m['sm__cycles_elapsed.avg'], sm_GHz=m['sm__cycles_elapsed.avg.per_second']/1e9,
                               counts={k: statistics.mean(x['counts'][k] for x in selected) for k in selected[0]['counts']},
                               action_indices=[r['action'] for r in rows if r['variant'] == label])
    fused, original, split = (aggregate[x] for x in ('fused_swiglu_desc', 'fused_swiglu_compiler', 'v16_desc_plus_swiglu'))
    for k in ('QGMMA', 'FFMA', 'UTMALDG'):
        assert fused['counts'][k] == original['counts'][k] == split['counts'][k], k
    assert fused['counts']['UTMASTG'] == original['counts']['UTMASTG'] == split['counts']['UTMASTG']/2
    assert fused['counts']['MUFU'] > split['counts']['MUFU']
    bench = json.loads((directory/'bench.json').read_text())
    base_rounds = bench['timing']['v16_desc_plus_swiglu']['round_medians_us']
    for name, r in aggregate.items():
        t = bench['timing'][name]
        ratios = [a/b for a, b in zip(t['round_medians_us'], base_rounds)]
        r.update(graph_us=t['median_us'], rounds_faster_than_split=sum(x < 1 for x in ratios),
                 round_ratio_median_vs_split=statistics.median(ratios))
    (directory/'ncu-analysis.json').write_text(json.dumps(dict(report=args.report.name, actions=rows, aggregate=aggregate,
        clock_control='none', scope=bench['scope'], captured_sass_source_verified=True,
        equal_gemm_work=True, fused_output_tma_halved=True), indent=2)+'\n')
    print(json.dumps(aggregate, indent=2))


if __name__ == '__main__':
    main()
