"""Summarize per-warp intervals; never treat clock differences as pure ISA costs."""
import argparse
import csv
import json
import statistics
from pathlib import Path


OPCODES = {'ffma': 'FFMA', 'fmul': 'FMUL', 'fadd': 'FADD', 'ex2': 'MUFU.EX2',
           'rcp_fadd': 'MUFU.RCP', 'bf16pack': 'F2FP.BF16.F32.PACK_AB',
           'iadd': 'IADD3', 'lop3': 'LOP3.LUT', 'shf': 'SHF.R.W.U32', 'lds': 'LDS'}
SCHEDULES = {0: 'Q only', 1: 'Q1 Q2 Q3 Q4 then SiLU before wait',
             3: 'Q1 Q2 Q3 then SiLU then Q4', 4: 'compiler interleaved',
             9: 'wait before SiLU SFU (some arithmetic hoisted)'}


def stats(values):
    q = statistics.quantiles(values, n=4)
    return dict(median=statistics.median(values), p25=q[0], p75=q[2], minimum=min(values), maximum=max(values))


def main():
    p = argparse.ArgumentParser();p.add_argument('evidence', type=Path);a=p.parse_args()
    cases=json.loads((a.evidence/'cases.json').read_text())
    sass=json.loads((a.evidence/'sass-summary.json').read_text())
    result=json.loads((a.evidence/'result.json').read_text())
    assert result['returncode']==0 and len(result['commands'])==4
    rows=list(csv.DictReader((a.evidence/'samples.csv').open()))
    grouped={}
    for r in rows:
        r={k:int(v) for k,v in r.items()}
        grouped.setdefault((r['case'],r['sample']),[]).append(r)
    summaries=[];intervals={}
    for i,c in enumerate(cases):
        # Worst warp interval is not an SM-wide makespan: start times can differ.
        per_sample=[max(r['cycles'] for r in grouped[i,s]) for s in range(31)]
        issue=[max(r['issue'] for r in grouped[i,s]) for s in range(31)]
        intervals[i]=per_sample
        summaries.append(dict(case=i,**c,schedule=SCHEDULES[c['position']] if c['q'] else None,
                              cycles=stats(per_sample),issue_boundary_cycles=stats(issue)))
    scalar=[]
    for op,opcode in OPCODES.items():
        for chains in ((1,) if op=='lds' else (1,8)):
            ids=[next(i for i,c in enumerate(cases) if c['op']==op and c['chains']==chains and c['n']==n)
                 for n in (64,256)]
            actual=[sass[cases[i]['name']]['ops'].get(opcode,0) for i in ids]
            denominator=actual[1]-actual[0]
            assert denominator==(96 if op=='iadd' else 192)
            slopes=[(b-a)/denominator for a,b in zip(intervals[ids[0]],intervals[ids[1]])]
            scalar.append(dict(op=op,opcode=opcode,chains=chains,cycles_per_instruction=stats(slopes),
                               actual_instruction_delta=denominator,
                               note='per RCP+FADD pair' if op=='rcp_fadd' else 'per machine opcode'))
    comparison=[]
    for threads in (128,256):
        for work in (8,16,32):
            ids={pos:next(i for i,c in enumerate(cases) if c['threads']==threads and c['work']==work and c['position']==pos)
                 for pos in (1,3,4,9)}
            comparison.append(dict(threads=threads,work=work,
                cycles={SCHEDULES[pos]:stats(intervals[i]) for pos,i in ids.items()},
                concentrated_minus_compiler=stats([a-b for a,b in zip(intervals[ids[1]],intervals[ids[4]])]),
                compiler_minus_serial=stats([a-b for a,b in zip(intervals[ids[4]],intervals[ids[9]])])))
    output=dict(scope='SM90a compiled microbench, one CTA; worst-warp intervals; not FFN speedup',
                gpu=(a.evidence/'gpu.txt').read_text(),
                gpu_note='Clock/power snapshot collected after timing, not the clock during each sample',
                interval_note='Includes fence, in-window descriptor setup, clocks and output dependency check; issue_boundary is the source commit boundary, not pure issue latency',
                scalar=scalar,wgmma=[s for s in summaries if s['q']],comparison=comparison,
                all_cases=summaries)
    (a.evidence/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    for s in scalar:print(s['op'],s['chains'],s['cycles_per_instruction'])
    for s in summaries:
        if s['q']:print(s['threads'],s['name'],s['cycles']['median'],s['issue_boundary_cycles']['median'])


if __name__=='__main__':main()
