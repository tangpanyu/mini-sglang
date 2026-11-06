"""M256 G + two M128 U passes, matched complete-front-half comparison."""
import argparse
import ctypes as C
import hashlib
import json
import os
import subprocess
from pathlib import Path
import torch
from bench import Kernels, check, inputs, metrics, ptr, timing
from bench_gemm_kstage import Args, Engine, allocate
from bench_front_half_public import PublicEpilogue

LABELS = ['m256_gk128_s4_uk128_s6', 'm256_gk128_s4_uk256_s3']

class Candidate:
    def __init__(self, path='/m256-build/libgemm_m256.so'):
        self.path = Path(path)
        self.lib = C.CDLL(str(self.path))
        self.fn = self.lib.gemm_kstage_run
        self.fn.argtypes = [C.POINTER(Args), C.c_int, C.c_void_p]
        self.fn.restype = C.c_int
    def run(self, tensors, scratch, out, variant):
        x,w=tensors[:2]
        args=Args(*map(ptr,(*tensors,scratch,*out)),x.shape[0],x.shape[1],w.shape[0])
        check(self.fn(C.byref(args),variant,torch.cuda.current_stream().cuda_stream))


def oracle(tensors):
    x,wg,wu,sx,sg,su=[t.cpu().double() for t in tensors]
    values=[]
    for w,sw in ((wg,sg),(wu,su)):
        acc=torch.zeros(x.shape[0],w.shape[0],dtype=torch.float64)
        for k in range(x.shape[1]//128):
            acc += (x[:,128*k:128*(k+1)] @ w[:,128*k:128*(k+1)].T) * (sx[:,k,None] * sw[:,k].repeat_interleave(128)[None,:])
        values.append(acc.to(torch.bfloat16).float())
    g,u=values
    return (torch.nn.functional.silu(g.clamp(max=10)).bfloat16().float()*u.clamp(-10,10)).bfloat16().cuda()


def validate(candidate, baseline, shape, seed, graph=False, independent=False, zero=False):
    tensors,_,_=inputs(*shape,seed=seed,zero=zero)
    scratch,out,guards=allocate(shape)
    expected=torch.empty_like(out[1])
    if independent:
        expected.copy_(oracle(tensors))
    else:
        baseline.run(tensors,scratch,[None,expected],19)
    checks=[]
    for variant,label in enumerate(LABELS):
        print('CHECK_BEGIN',shape,label,flush=True)
        out[1].fill_(float('nan'))
        candidate.run(tensors,scratch,out,variant)
        torch.cuda.synchronize()
        comparison=metrics(out[1],expected)
        assert comparison['finite'] and comparison['nrmse']<.004,(shape,label,comparison)
        if not independent: assert torch.equal(out[1],expected),(shape,label,comparison)
        assert bool((out[0]==-1234).all())
        assert all(bool((g[:128]==-1234).all() and (g[-128:]==-1234).all()) for g in guards)
        if graph:
            cg=torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg): candidate.run(tensors,scratch,[None,out[1]],variant)
            for scale in tensors[3:]:
                saved=scale.clone();scale.mul_(1.125)
                cg.replay()
                baseline.run(tensors,scratch,[None,expected],19)
                torch.cuda.synchronize()
                assert torch.equal(out[1],expected),(label,'graph mutation')
                scale.copy_(saved)
            baseline.run(tensors,scratch,[None,expected],19)
        checks.append(dict(label=label,comparison=comparison,bitwise=torch.equal(out[1],expected) if not graph else True,guards=True,graph_scale_mutations=graph))
    print('CHECK_PASS',shape,flush=True)
    return dict(shape=shape,seed=seed,zero=zero,independent_fp64=independent,checks=checks)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['sanity','race','sync','bench','profile'])
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    new,old=Candidate(),Engine()
    result=dict(mode=a.mode,device=str(torch.cuda.get_device_properties()),libraries={
        str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [new.path,Path('/kstage-build/libgemm_kstage.so')]})
    if a.mode in ('sanity','race','sync'):
        shapes=([(17,384,128),(513,1152,128)] if a.mode=='race' else
                [(1,128,128),(129,640,256),(257,1024,256),(513,1152,128),(17024,256,256),(257,32896,128)])
        result['checks']=[validate(new,old,s,731+i,graph=a.mode=='sanity' and i in (1,4),independent=a.mode=='race') for i,s in enumerate(shapes)]
        if a.mode=='sanity':result['checks'].append(validate(new,old,(257,384,128),891,zero=True))
    else:
        import deep_gemm
        shape=(2048,4096,12288);m,d,n=shape
        tensors,w,sw=inputs(*shape);x,_,_,sx,_,_=tensors
        scratch,_,_=allocate(shape)
        gu=torch.empty((m,2*n),device='cuda',dtype=torch.bfloat16)
        h=torch.empty((m,n),device='cuda',dtype=torch.bfloat16)
        sx_col=torch.empty((d//128,m),device='cuda').T
        workspace=torch.empty(2**22,device='cuda',dtype=torch.uint8)
        epi=PublicEpilogue();cut=Kernels()
        def dg():
            deep_gemm.fp8_gemm_nt((x,sx),(w,sw),gu)
            epi(gu,h)
        def cutlass():
            sx_col.copy_(sx)
            cut.cutlass(x,w,sx_col,sw,gu,workspace,1)
            epi(gu,h)
        funcs={LABELS[0]:lambda:new.run(tensors,scratch,[None,h],0),
               LABELS[1]:lambda:new.run(tensors,scratch,[None,h],1),
               'fused19_desc':lambda:old.run(tensors,scratch,[None,h],19),
               'deepgemm_vllm':dg,'cutlass_m256_vllm':cutlass}
        if a.mode == 'bench' and Path('/m256-busy/libgemm_m256.so').exists():
            busy=Candidate('/m256-busy/libgemm_m256.so')
            for v,label in enumerate(LABELS):
                funcs[label+'_busy']=lambda v=v:busy.run(tensors,scratch,[None,h],v)
            result['libraries'][str(busy.path)]=hashlib.sha256(busy.path.read_bytes()).hexdigest()
        dg();expected=h.clone();result['checks']={}
        for name,fn in funcs.items():
            fn();torch.cuda.synchronize()
            comparison=metrics(h,expected)
            assert torch.equal(h,expected),(name,comparison)
            result['checks'][name]=dict(bitwise=True,comparison=comparison)
        result.update(shape=shape,scope='FP8 X/W and FP32 K128 scales -> BF16 H; scale layout preparation + G/U + clamp/SiLU/multiply. No Wdown or output quantization.')
        if a.mode=='bench':
            warm=torch.cuda.CUDAGraph()
            with torch.cuda.graph(warm):
                for _ in range(32):
                    for fn in funcs.values():fn()
            for _ in range(128):warm.replay()
            torch.cuda.synchronize()
            result['warmup']='128 replays of 32 launches per candidate'
            result['timing']=timing(funcs,rounds=9,samples=20,repeats=8)
            print('TIMING',{k:v['median_us'] for k,v in result['timing'].items()},flush=True)
        else:
            for fn in funcs.values():
                for _ in range(3):fn()
            torch.cuda.synchronize()
            result['profile_order']=list(funcs)
            torch.cuda.profiler.start()
            try:
                for name,fn in funcs.items():
                    torch.cuda.nvtx.range_push(name);fn();torch.cuda.synchronize();torch.cuda.nvtx.range_pop()
            finally:torch.cuda.profiler.stop()
    result['status']='pass'
    result['clock_after']=subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu','--format=csv'],text=True)
    (a.out/(a.mode+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('PASS',a.mode,flush=True)

if __name__=='__main__':main()
