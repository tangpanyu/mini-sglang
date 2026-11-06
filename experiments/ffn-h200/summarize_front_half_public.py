"""Keep complete-path timings, separate semantic references, and profiler scope explicit."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evidence', type=Path, default=Path('artifacts/ffn-h200/evidence'))
    args = p.parse_args()
    e = args.evidence
    names = ['ffn-front-half-public-m2048-d4096-i12288-full-01',
             'ffn-front-half-public-m2048-d4096-i12288-confirm-02',
             'ffn-front-half-public-m2048-d4096-i12288-vector-confirm-03']
    runs = []
    for i, name in enumerate(names):
        directory = e/name
        b = json.loads((directory/('bench.json' if i == 0 else 'confirm.json')).read_text())
        remote = json.loads((directory/'remote-result.json').read_text())
        assert remote['returncode'] == 0 and b['status'] == 'pass'
        # These all share our BF16 activation boundary, not just an NRMSE threshold.
        for candidate in ('ours_fused19_desc','deepgemm_vllm','cutlass_m128_vllm','cutlass_m256_vllm'):
            assert b['checks'][candidate]['bitwise'], candidate
        t = b['timing']
        ours, deep = t['ours_fused19_desc'], t['deepgemm_vllm']
        runs.append(dict(directory=name, shape=b['shape'], scope=b['scope'],
                         graph_us={k:v['median_us'] for k,v in t.items()},
                         ours_slower_than_deepgemm_vllm_pct=100*(ours['median_us']/deep['median_us']-1),
                         ours_minus_deepgemm_vllm_us=ours['median_us']-deep['median_us'],
                         deepgemm_vllm_faster_rounds=sum(x<y for x,y in zip(deep['round_medians_us'],ours['round_medians_us'])),
                         round_count=len(ours['round_medians_us']),
                         gemm_only_us={k:v['median_us'] for k,v in b['gemm_only'].items()},
                         epilogue_only_us={k:v['median_us'] for k,v in b['epilogue_only'].items()},
                         sglang_version='original upstream integer vector' if i==2 else 'superseded scalarized vector adapter',
                         matched_main_shape_bitwise=True))
    summary = dict(runs=runs, primary=names[-1],
        conclusion='DeepGEMM + public vLLM vector SwiGLU is the best measured same-semantics path; no universal SOTA claim',
        sglang_semantics='FP32 SiLU intermediate, separate from the BF16 intermediate in ours/vLLM',
        measurement='Unfixed clocks; randomized 9 rounds x 20 samples x 8 graph repeats; confirmation runs globally warmed up',
        profiling='First full report has 7 actions: ours, DeepGEMM and activation; CUTLASS main kernels absent due to original regex. Graph comparisons include CUTLASS.')
    target = e/'ffn-front-half-public-local-01/comparison.json'
    target.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    main()
