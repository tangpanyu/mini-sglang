"""Build small SM90a dependency/throughput and WGMMA overlap probes locally.

These measure compiled instruction sequences, not a universal ISA latency table.
All timing endpoints and operation counts must be checked in the emitted SASS.
"""
import argparse
import hashlib
import json
import re
import struct
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OPS = {
    'ffma': 'fma.rn.f32 f{j}, f{j}, 0f3f7fff00, 0f35800000;',
    'fmul': 'mul.rn.f32 f{j}, f{j}, 0f3f7fff00;',
    'fadd': 'add.rn.f32 f{j}, f{j}, 0f35800000;',
    'ex2': 'neg.f32 f{j}, f{j}; ex2.approx.ftz.f32 f{j}, f{j};',
    'rcp_fadd': 'rcp.approx.ftz.f32 f{j}, f{j}; add.f32 f{j}, f{j}, 0f3f800000;',
    'bf16pack': 'cvt.rn.bf16x2.f32 u{j}, f{j}, f{j}; mov.b32 f{j}, u{j};',
    'iadd': 'add.u32 u{j}, u{j}, %3;',
    'lop3': 'lop3.b32 u{j}, u{j}, %3, 0xabcdef12, 0x96;',
    'shf': 'shf.r.wrap.b32 u{j}, u{j}, u{j}, 13;',
}


def asm_string(lines):
    return json.dumps('{\n' + '\n'.join(lines) + '\n}')


def scalar(op, n, chains):
    name = f'probe_{op}_{n}_{chains}'
    integer = op in ('iadd', 'lop3', 'shf')
    code = [f'.reg .f32 f<{chains}>;', f'.reg .b32 u<{chains}>;',
            '.reg .b32 t0,t1,v; .reg .pred p;', 'mov.u32 t0, %%clock;']
    for j in range(chains):
        code += [f'xor.b32 u{j}, t0, %3;', f'add.u32 u{j}, u{j}, {j + 1};',
                 f'and.b32 u{j}, u{j}, 0x007fffff;', f'or.b32 u{j}, u{j}, 0x3f000000;',
                 f'mov.b32 f{j}, u{j};']
    for i in range(n):
        code.append(OPS[op].format(j=i % chains))
    for j in range(chains):
        if not integer:
            code.append(f'mov.b32 u{j}, f{j};')
    code.append('mov.b32 v, u0;')
    code += [f'or.b32 v, v, u{j};' for j in range(1, chains)]
    # End clock depends on every chain. A zero sink is treated as a test failure.
    code += ['mov.u32 t1, t0;', 'setp.ne.u32 p, v, 0;', '@p mov.u32 t1, %%clock;',
             'sub.u32 %0, t1, t0;', 'mov.u32 %1, v;', 'mov.u32 %2, t0;']
    return name, f'''extern "C" __global__ void {name}(Sample* out, uint32_t seed) {{
  uint32_t dt, sink, start;
  asm volatile({asm_string(code)} : "=r"(dt), "=r"(sink), "=r"(start)
               : "r"(seed + threadIdx.x) : "memory");
  out[threadIdx.x] = {{dt, 0, sink, start}};
}}
'''


def lds(n):
    name = f'probe_lds_{n}_1'
    code = ['.reg .b32 t0,t1,p,v; .reg .pred q;', 'mov.u32 t0, %%clock;',
            'and.b32 v,t0,31;', 'shl.b32 v,v,7;', 'add.u32 p,%3,v;']
    code += ['ld.volatile.shared.u32 p,[p];'] * n
    code += ['mov.u32 t1,t0;', 'setp.ne.u32 q,p,0;', '@q mov.u32 t1,%%clock;',
             'sub.u32 %0,t1,t0;', 'mov.u32 %1,p;', 'mov.u32 %2,t0;']
    return name, f'''extern "C" __global__ void {name}(Sample* out, uint32_t seed) {{
  __shared__ uint32_t ring[1024];
  uint32_t base = uint32_t(__cvta_generic_to_shared(ring));
  for(int i=threadIdx.x; i<1024; i+=32) ring[i]=base+((i+32)%1024)*4;
  __syncthreads();
  uint32_t dt,sink,start;
  asm volatile({asm_string(code)} : "=r"(dt), "=r"(sink), "=r"(start)
               : "r"(base + threadIdx.x*4) : "memory");
  out[threadIdx.x] = {{dt,0,sink,start}};
}}
'''


def wgmma(qcount, work, position):
    name = f'probe_q{qcount}_silu{work}_pos{position}'
    code = ['.reg .f32 d<64>;', f'.reg .f32 f<{max(work, 1)}>, e<{max(work, 1)}>;',
            '.reg .b32 t0,tq,te,v; .reg .pred p;', '.reg .b64 a<4>,b<4>;']
    for q in range(4):
        code += [f'add.u64 a{q},%4,{q * 2};', f'add.u64 b{q},%5,{q * 2};']
    for j in range(work):
        code += [f'mov.f32 f{j},%6;', f'add.f32 f{j},f{j},{0.001 * j:.8f};']
    code += ['mov.u32 t0,%%clock;', 'wgmma.fence.sync.aligned;']

    def post():
        # Bounded, finite SiLU-like independent chains; not CUDA __expf's special cases.
        body = []
        for j in range(work):
            body += [f'mul.f32 e{j},f{j},0fbfb8aa3b;',
                     f'ex2.approx.ftz.f32 e{j},e{j};',
                     f'add.f32 e{j},e{j},0f3f800000;',
                     f'rcp.approx.ftz.f32 e{j},e{j};',
                     f'mul.f32 f{j},f{j},e{j};']
        return body

    for q in range(qcount):
        code += [f'setp.ne.u32 p,{q},0;',
                 'wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 '
                 '{' + ','.join(f'd{i}' for i in range(64)) + f'}},a{q % 4},b{q % 4},p,1,1;']
        if position == q + 1:
            code += post()
    code += ['wgmma.commit_group.sync.aligned;', 'mov.u32 tq,%%clock;',
             'wgmma.wait_group.sync.aligned 0;']
    if position == 9:
        code += post()
    if work:
        code += ['mov.b32 v,f0;']
        for j in range(1, work):
            code += [f'mov.b32 %2,f{j};', f'shf.l.wrap.b32 %2,%2,%2,{j % 31 + 1};', 'xor.b32 v,v,%2;']
    else:
        code += ['mov.b32 v,d0;']
    code += ['mov.u32 te,t0;', 'setp.ne.u32 p,v,0;', '@p mov.u32 te,%%clock;',
             'sub.u32 %0,te,t0;', 'sub.u32 %1,tq,t0;', 'mov.b32 %2,d0;', 'mov.u32 %3,v;']
    return name, f'''extern "C" __global__ __launch_bounds__(256) void {name}(Sample* out, uint32_t seed) {{
  __shared__ __align__(1024) unsigned char sm[32768];
  for(int i=threadIdx.x; i<32768; i+=blockDim.x) sm[i]=0x38;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  uint64_t a=0x4000004000010000ULL | (uint32_t(__cvta_generic_to_shared(sm))>>4);
  uint64_t b=0x4000004000010000ULL | (uint32_t(__cvta_generic_to_shared(sm+16384))>>4);
  uint32_t dt,issue,value,sink;
  asm volatile({asm_string(code)} : "=r"(dt), "=r"(issue), "=r"(value), "=r"(sink)
               : "l"(a), "l"(b), "f"(0.25f + float(seed & 7)*0.01f) : "memory");
  out[threadIdx.x] = {{dt,issue,value,sink}};
}}
'''


def generate():
    parts = ['''#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
struct Sample { uint32_t cycles, issue, value, sink; };
static void check(cudaError_t e) { if(e!=cudaSuccess) { fprintf(stderr,"CUDA: %s\\n",cudaGetErrorString(e)); exit(2); } }
''']
    cases=[]
    for op in OPS:
        for chains in (1,8):
            for n in (64,256):
                name,source=scalar(op,n,chains); parts.append(source)
                cases.append(dict(name=name,op=op,n=n,chains=chains,threads=32,q=0,work=0,position=0))
    for n in (64,256):
        name,source=lds(n);parts.append(source)
        cases.append(dict(name=name,op='lds',n=n,chains=1,threads=32,q=0,work=0,position=0))
    for qcount in (1,2,4,8):
        name,source=wgmma(qcount,0,0); parts.append(source)
        for threads in (128,256):
            cases.append(dict(name=name,op='wgmma',n=qcount,chains=0,threads=threads,q=qcount,work=0,position=0))
    for work in (8,16,32):
        for position in (1,3,4,9):
            name,source=wgmma(4,work,position);parts.append(source)
            for threads in (128,256):
                cases.append(dict(name=name,op='wgmma',n=4,chains=0,threads=threads,q=4,work=work,position=position))
    launches='\n'.join(f'case {i}: {c["name"]}<<<1,{c["threads"]}>>>(d,seed);break;' for i,c in enumerate(cases))
    table=',\n'.join('{'+f'"{c["name"]}",{c["threads"]},{c["q"]},{c["n"]},{c["chains"]},{c["work"]},"{c["op"]}"'+'}' for c in cases)
    parts.append(f'''
void launch(int c, Sample* d, uint32_t seed) {{ switch(c) {{ {launches} }} check(cudaGetLastError()); }}
struct Case {{const char* name; int threads,q,n,chains,work; const char* op;}};
Case cases[]={{ {table} }};
uint32_t bits(float f) {{uint32_t u;memcpy(&u,&f,4);return u;}}
float unbits(uint32_t u) {{float f;memcpy(&f,&u,4);return f;}}
void verify_scalar(const Case& c,Sample s,uint32_t seed,int tid) {{
  if(c.q || c.chains!=1 || !strcmp(c.op,"lds"))return;
  uint32_t u=(((s.sink^(seed+tid))+1)&0x007fffff)|0x3f000000;
  float f=unbits(u);bool exact=false;
  for(int i=0;i<c.n;++i){{
    if(!strcmp(c.op,"ffma"))f=std::fma(f,unbits(0x3f7fff00),unbits(0x35800000));
    else if(!strcmp(c.op,"fmul"))f*=unbits(0x3f7fff00);
    else if(!strcmp(c.op,"fadd"))f+=unbits(0x35800000);
    else if(!strcmp(c.op,"ex2"))f=std::exp2(-f);
    else if(!strcmp(c.op,"rcp_fadd"))f=1.0f/f+1.0f;
    else if(!strcmp(c.op,"bf16pack")){{u=bits(f);u=(u+0x7fff+((u>>16)&1))>>16;u|=u<<16;f=unbits(u);}}
    else if(!strcmp(c.op,"iadd")){{u+=seed+tid;exact=true;}}
    else if(!strcmp(c.op,"lop3")){{u^=(seed+tid)^0xabcdef12;exact=true;}}
    else if(!strcmp(c.op,"shf")){{u=(u>>13)|(u<<19);exact=true;}}
  }}
  if(exact?s.value!=u:(!std::isfinite(unbits(s.value)) || std::abs(unbits(s.value)-f)>1e-5f*std::max(1.0f,std::abs(f)))){{
    fprintf(stderr,"Scalar reference mismatch %s tid=%d got=%g expected=%g\\n",c.name,tid,unbits(s.value),f);exit(5);}}
}}
int main(int argc,char** argv) {{
  bool smoke=argc>1 && !strcmp(argv[1],"--smoke");
  cudaDeviceProp p{{}};check(cudaGetDeviceProperties(&p,0));
  if(p.major!=9) {{fprintf(stderr,"Requires Hopper, got %s\\n",p.name);return 3;}}
  fprintf(stderr,"device=%s SMs=%d runtime=%d.%d\\n",p.name,p.multiProcessorCount,p.major,p.minor);
  Sample* d; check(cudaMalloc(&d,256*sizeof(Sample)));std::vector<Sample> h(256);
  int nc=sizeof(cases)/sizeof(cases[0]);std::vector<int> order(nc);
  for(int i=0;i<nc;++i)order[i]=i;
  std::mt19937 rng(71);
  printf("case,threads,sample,warp,cycles,issue,value,sink\\n");
  for(int r=-3;r<(smoke?1:31);++r){{
    uint32_t hashes[6][256]={{}};bool have_hash[6]={{}};
    std::shuffle(order.begin(),order.end(),rng);
    for(int c:order){{
      check(cudaMemset(d,0,256*sizeof(Sample)));launch(c,d,12345+r+3);
      check(cudaMemcpy(h.data(),d,256*sizeof(Sample),cudaMemcpyDeviceToHost));
      for(int t=0;t<cases[c].threads;++t){{
        auto s=h[t];float f;memcpy(&f,&s.value,4);
        if(!s.cycles || (!smoke && s.cycles>10000000) || (cases[c].q && f!=32.0f*cases[c].q)){{
          fprintf(stderr,"Bad sample c=%d t=%d cycles=%u value=%g\\n",c,t,s.cycles,f);return 4;}}
        verify_scalar(cases[c],s,12345+r+3,t);
        if(cases[c].work){{
          int key=(cases[c].work==8?0:(cases[c].work==16?1:2))*2+(cases[c].threads==256);
          if(have_hash[key] && hashes[key][t]!=s.sink){{fprintf(stderr,"SiLU hash mismatch case=%d tid=%d\\n",c,t);return 6;}}
          hashes[key][t]=s.sink;
          if(t==cases[c].threads-1)have_hash[key]=true;
        }}
      }}
      if(r>=0)for(int t=0;t<cases[c].threads;t+=32){{auto s=h[t];
        printf("%d,%d,%d,%d,%u,%u,%u,%u\\n",c,cases[c].threads,r,t/32,s.cycles,s.issue,s.value,s.sink);}}
    }}
  }}
  check(cudaFree(d));return 0;
}}
''')
    return '\n'.join(parts), cases


def patch_q_schedules(executable, sass, out):
    """Use duplicate compiler kernels for two controlled machine-order variants.

    Preserve every non-Q instruction's order and at least its old fixed-delay
    distance to the next non-Q instruction. No register renaming or deletion.
    """
    from patch_v10_scale_sass import elf_sections
    raw=executable.read_bytes();changed=bytearray(raw);sections={};records=[];allowed=set()
    for m in re.finditer(b'\x7fELF',raw):
        if m.start() and struct.unpack_from('<H',raw,m.start()+18)[0]==190:
            for name,sec in elf_sections(raw,m.start()):
                if name.startswith('.text.probe_'):
                    sections[name[6:]]=(m.start()+sec[4],sec[5])
    for body in re.split(r'\s+Function : ',sass)[1:]:
        name=body.splitlines()[0].strip()
        if not re.fullmatch(r'probe_q4_silu(8|16|32)_pos[13]',name):continue
        ops={int(pc,16):s for pc,s in re.findall(r'/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s*/\*',body)}
        qs=[pc for pc,s in ops.items() if s.startswith('QGMMA.')];assert len(qs)==4
        start,size=sections[name]
        control_name=name[:-1]+'4';cs,cz=sections[control_name]
        assert raw[start:start+size]==raw[cs:cs+cz],name
        selected=qs[1:] if name.endswith('1') else qs[1:3]
        segment=list(range(qs[0]+16,qs[-1]+16,16))
        moved=[*selected,*(pc for pc in segment if pc not in selected)]
        replacements={};edits=[]
        for pc in selected:
            hi=struct.unpack_from('<Q',raw,start+pc+8)[0];cc=(hi>>41)&0x1ffff
            assert cc>>11==0 and (cc>>5)&7==7 and (cc>>8)&7==7,(name,pc)
        for pc in segment:
            if pc in qs:continue
            assert not re.search(r'\b(?:BRA|WARPGROUP|SYNCS|R2UR|UMOV|UIADD)',ops[pc]),ops[pc]
            assert set(map(int,re.findall(r'\bR(\d+)\b',ops[pc]))).isdisjoint(range(24,88)),ops[pc]
            assert set(map(int,re.findall(r'\bUR(\d+)\b',ops[pc]))).isdisjoint(range(4,20)),ops[pc]
            following=pc+16;extra=0
            while following in selected:
                extra+=(struct.unpack_from('<Q',raw,start+following+8)[0]>>41)&15
                following+=16
            if extra:
                encoded=bytearray(raw[start+pc:start+pc+16]);hi=struct.unpack_from('<Q',encoded,8)[0]
                stall=(hi>>41)&15;assert stall+extra<=15,(name,pc,stall,extra)
                struct.pack_into('<Q',encoded,8,(hi & ~(15<<41))|((stall+extra)<<41))
                replacements[pc]=bytes(encoded);edits.append(dict(pc=hex(pc),old=stall,new=stall+extra))
        for dst,src in zip(segment,moved):
            changed[start+dst:start+dst+16]=replacements.get(src,raw[start+src:start+src+16])
            allowed.update(range(start+dst,start+dst+16))
        records.append(dict(kernel=name,source_q_pcs=list(map(hex,qs)),
                            ordering='Q1-Q2-Q3-Q4 then work' if name.endswith('1') else 'Q1-Q2-Q3 then work then Q4',
                            pc_map=[dict(old=hex(s),new=hex(d)) for d,s in zip(segment,moved)],stall_extensions=edits))
    assert len(records)==6
    assert all(i in allowed for i,(a,b) in enumerate(zip(raw,changed)) if a!=b)
    (out/'instruction_probe.compiler').write_bytes(raw)
    executable.write_bytes(changed)
    (out/'patch.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(raw).hexdigest(),
       patched_sha256=hashlib.sha256(changed).hexdigest(),records=records),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    source,cases=generate();cu=a.out/'instruction_probe.cu';cu.write_text(source)
    (a.out/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    cmd=['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-lineinfo','-gencode=arch=compute_90a,code=sm_90a',
         '--ptxas-options=-v,--warn-on-spills',str(cu),'-o',str(a.out/'instruction_probe')]
    result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (a.out/'compile.log').write_text(result.stdout)
    if result.returncode: raise RuntimeError(result.stdout[-6000:])
    sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(a.out/'instruction_probe')],text=True)
    (a.out/'compiler.sass').write_text(sass)
    patch_q_schedules(a.out/'instruction_probe',sass,a.out)
    sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(a.out/'instruction_probe')],text=True)
    (a.out/'sass.txt').write_text(sass)
    sections=re.split(r'\s+Function : ',sass)[1:];summary={}
    for section in sections:
        name=section.splitlines()[0].strip()
        inst=re.findall(r'/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s*/\*',section)
        ops=Counter(s.split()[1] if s.startswith('@') else s.split()[0] for _,s in inst)
        clocks=[pc for pc,s in inst if 'SR_CLOCK' in s]
        qs=[pc for pc,s in inst if 'QGMMA.' in s]
        summary[name]=dict(instructions=len(inst),ops=dict(ops),clocks=clocks,qgmma=qs)
        assert not ops.get('LDL') and not ops.get('STL'),name
    (a.out/'sass-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    assert '0 bytes spill stores' in result.stdout
    assert not re.search(r'\b[1-9][0-9]* bytes spill',result.stdout)
    (a.out/'build.json').write_text(json.dumps(dict(command=cmd,returncode=result.returncode,
        nvcc=subprocess.check_output(['/usr/local/cuda/bin/nvcc','--version'],text=True),
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.out.iterdir() if p.is_file()}),indent=2)+'\n')
    print('Built',len(cases),'cases;',len(summary),'kernels; zero spills')

if __name__=='__main__':main()
