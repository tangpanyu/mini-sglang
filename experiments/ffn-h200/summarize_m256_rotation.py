"""Verify M256 rotated epilogues against exact compiled SASS."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import ncu_report
from summarize_v10_scale_sass import METRICS, STALLS, sample_rows
from summarize_kstage_swiglu import canonical


def main():
    p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('--build',type=Path,required=True)
    args=p.parse_args();folder=args.report.parent
    b=json.loads((folder/'bench.json').read_text());prof=json.loads((folder/'profile.json').read_text())
    labels=prof['profile_order'];order=[(labels[0],'main'),(labels[1],'main'),(labels[2],'main'),(labels[3],'main'),(labels[4],'main'),(labels[4],'epilogue')]
    r=ncu_report.load_report(str(args.report)).range_by_idx(0);assert r.num_actions()==len(order)
    compiled={}
    for block in (args.build/'sass.txt').read_text().split('Function : ')[1:]:
        name=block.splitlines()[0]
        match=re.search('ILi2ELi([12])E',name)
        if not match:continue
        variant=int(match[1])-1
        compiled[variant]=[(int(m[1],16),m[2].strip()+';') for m in re.finditer(r'/\*([0-9a-f]+)\*/\s+(.*?)\s*;',block)]
    rows=[]
    for i,(label,role) in enumerate(order):
        a=r.action_by_idx(i);vals={k:a.metric_by_name(k).value() for k in METRICS if a.metric_by_name(k) is not None}
        op=a.metric_by_name('sass__inst_executed_per_opcode_with_modifier_all');ids=op.correlation_ids()
        counts={str(ids.value(j)):op.value(j) for j in range(op.num_instances())}
        prefixes=('QGMMA','FFMA','FMUL','MUFU','MUFU.EX2','MUFU.RCP','F2F.','F2FP.',
                  'LDS','STS','STG','LDL','STL','UTMALDG','UTMASTG','R2UR','SYNCS',
                  'WARPGROUP.DEPBAR','BAR.','BRA','SHF','LOP3','UIADD3','ULEA','UMOV','IMAD')
        totals={prefix:sum(v for k,v in counts.items() if k.startswith(prefix)) for prefix in prefixes}
        stalls={};verified=False;source_hashes={}
        if role=='main':
            met=a.metric_by_name('smsp__pcsamp_sample_count');ids=met.correlation_ids()
            base=min(ids.as_uint64(j) for j in range(met.num_instances()))
            for stall in STALLS + ['no_instructions','branch_resolving']:
                metric='smsp__pcsamp_warps_issue_stalled_'+stall+'_not_issued'
                rows_s=sample_rows(a,metric,base)
                stalls[stall]=dict(available=a.metric_by_name(metric) is not None,
                                  samples=sum(x['samples'] for x in rows_s),top=rows_s[:8])
            if i<2:
                assert a.name()=='gemm_m256'
                checks=0
                for pc,inst in compiled[i]:
                    if not re.search(r'\b(?:QGMMA|LDS|FMUL|FFMA|UTMALDG|UTMASTG)',inst):continue
                    actual=a.sass_by_pc(base+pc).strip()
                    assert canonical(actual,base)==canonical(inst),(i,hex(pc),actual,inst)
                    checks+=1
                for source in ('gemm_m256.cu','m256_rotation.cuh'):
                    expected=hashlib.sha256((args.build/source).read_bytes()).hexdigest()
                    assert any(n.endswith(source) and hashlib.sha256(t.encode()).hexdigest()==expected for n,t in a.source_files().items()),source
                    source_hashes[source]=expected
                assert totals['LDL']==totals['STL']==0
                verified=checks
            if i<3:
                executed=a.metric_by_name('inst_executed');pcids=executed.correlation_ids()
                trace=[(pcids.as_uint64(j),executed.value(j)) for j in range(executed.num_instances()) if executed.value(j)]
                (folder/f'executed-{i}.tsv').write_text('pc\twarp_instructions\tsass\n'+''.join(
                    f'{pc-base:06x}\t{count}\t{a.sass_by_pc(pc).strip()}\n' for pc,count in sorted(trace)))
        rows.append(dict(action=i,label=label,role=role,kernel=a.name(),metrics=vals,counts=totals,stall_samples=stalls,
                         verified_sass_instructions=verified,source_hashes=source_hashes))
    summary={}
    old=b['timing'][labels[2]];dg=b['timing'][labels[4]]
    for label in labels:
        main=next(x for x in rows if x['label']==label and x['role']=='main');v=main['metrics'];t=b['timing'][label]
        summary[label]=dict(graph_us=t['median_us'],main_us=v['gpu__time_duration.sum']/1000,
            tensor_elapsed_pct=v['sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed'],sm_cycles=v['sm__cycles_elapsed.avg'],
            shared_bytes=v['launch__shared_mem_per_block'],counts=main['counts'],
            slower_than_original_pct=(t['median_us']/old['median_us']-1)*100,slower_than_deepgemm_vllm_pct=(t['median_us']/dg['median_us']-1)*100,
            faster_than_original_rounds=sum(x<y for x,y in zip(t['round_medians_us'],old['round_medians_us'])))
    assert len({summary[k]['counts']['QGMMA'] for k in labels})==1
    for op in ('FFMA','MUFU.EX2','UTMASTG','WARPGROUP.DEPBAR'):
        assert len({summary[k]['counts'][op] for k in labels[:3]})==1,(op,[summary[k]['counts'][op] for k in labels[:3]])
    for name in labels:assert b['checks'][name]['bitwise']
    result=dict(report=args.report.name,report_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
        scope=b['scope'],actions=rows,summary=summary,
        interpretation='Same QGMMA work; stall samples are warp states, not time shares. Graph includes scale preparation and epilogue; NCU main alone does not.')
    (folder/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
