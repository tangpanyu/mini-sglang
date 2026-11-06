"""Complete BF16 FFN front half: public block-FP8 GEMMs and public SwiGLU."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch
from bench import Kernels, check, inputs, metrics, ptr, timing
from bench_gemm_kstage import Engine, allocate
from bench_kstage_swiglu import Epilogue


class PublicEpilogue:
    def __init__(self):
        self.lib = C.CDLL('/public-build/libpublic_swiglu.so')
        self.fn = self.lib.public_swiglu_run
        self.fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p]
        self.fn.restype = C.c_int

    def __call__(self, gu, h, variant=0):
        assert gu.is_contiguous() and h.is_contiguous() and gu.shape == (h.shape[0], 2*h.shape[1])
        check(self.fn(ptr(gu), ptr(h), *h.shape, variant, torch.cuda.current_stream().cuda_stream))


def epi_checks(epi, scalar):
    result = []
    for m, n in [(1, 8), (17, 128), (129, 256), (3, 12288)]:
        gu = (torch.randn(m, 2*n, device='cuda') * 15).bfloat16()
        gu.flatten()[:8] = torch.tensor([-100, -10, -1, 0, 1, 10, 100, 0.01], device='cuda')
        storage = torch.full((m*n+256,), -1234, device='cuda', dtype=torch.bfloat16)
        h = storage[128:-128].view(m,n)
        g, u = gu[:, :n], gu[:, n:]
        scalar_ref = torch.empty_like(h)
        scalar(g, u, scalar_ref)
        for v in (0, 1):
            epi(gu, h, v)
            ref = scalar_ref if v == 0 else (torch.nn.functional.silu(g.float().clamp(max=10))*u.float().clamp(-10,10)).bfloat16()
            value = metrics(h, ref)
            assert value['finite'] and value['nrmse'] < .0005, (m,n,v,value)
            assert bool((storage[:128] == -1234).all() and (storage[-128:] == -1234).all())
            result.append(dict(shape=[m,n], variant=v, comparison=value, bitwise=torch.equal(h,ref), guards=True))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['sanity', 'bench', 'confirm', 'profile'], required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    epi, engine = PublicEpilogue(), Engine()
    scalar = Epilogue(engine)
    result = dict(mode=a.mode, device=str(torch.cuda.get_device_properties()),
                  epilogue_checks=epi_checks(epi, scalar))
    if a.mode != 'sanity':
        import deep_gemm
        shape = (2048,4096,12288)
        m,d,n = shape
        tensors,w,sw = inputs(*shape)
        x,_,_,sx,_,_ = tensors
        scratch,_,_ = allocate(shape)
        kernels = Kernels()
        workspace = torch.empty(2**22,device='cuda',dtype=torch.uint8)
        gu = torch.empty((m,2*n),device='cuda',dtype=torch.bfloat16)
        h = torch.empty((m,n),device='cuda',dtype=torch.bfloat16)
        sxt = torch.empty((d//128,m),device='cuda').T
        def dg():
            deep_gemm.fp8_gemm_nt((x,sx),(w,sw),gu)
        def cut(v):
            sxt.copy_(sx)
            kernels.cutlass(x,w,sxt,sw,gu,workspace,v)
        def complete(fn,v=0):
            fn()
            epi(gu,h,v)
        def old():
            dg()
            scalar(gu[:,:n],gu[:,n:],h)
        funcs = {
            'ours_fused19_desc': lambda:engine.run(tensors,scratch,[None,h],19),
            'deepgemm_vllm': lambda:complete(dg),
            'cutlass_m128_vllm': lambda:complete(lambda:cut(0)),
            'cutlass_m256_vllm': lambda:complete(lambda:cut(1)),
            'deepgemm_sglang_fp32_activation': lambda:complete(dg,1),
            'deepgemm_old_scalar': old,
        }
        dg()
        dg_output = gu.clone()
        scalar(gu[:,:n],gu[:,n:],h)
        reference = h.clone()
        sg_ref = (torch.nn.functional.silu(gu[:,:n].float().clamp(max=10))*gu[:,n:].float().clamp(-10,10)).bfloat16()
        result['checks'] = {}
        for name, fn in funcs.items():
            fn()
            torch.cuda.synchronize()
            ref = sg_ref if 'sglang' in name else reference
            value = metrics(h,ref)
            assert value['finite'] and value['nrmse'] < .004, (name,value)
            result['checks'][name] = dict(comparison=value,bitwise=torch.equal(h,ref))
            if name.startswith('cutlass'):
                value = metrics(gu,dg_output)
                assert value['finite'] and value['nrmse'] < .004
                result['checks'][name]['gemm_vs_deepgemm'] = value
        result.update(shape=shape, scope='row-major FP8 inputs with FP32 K128 scales -> BF16 H; includes scale preparation, GEMM, clamp+SwiGLU+multiply; excludes Wdown and output quantization',
                      libraries={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
                                 [Path('/public-build/libpublic_swiglu.so'),Path(os.environ['CUTLASS_LIBRARY']),Path('/kstage-build/libgemm_kstage.so')]})
        if a.mode in ('bench', 'confirm'):
            if a.mode == 'confirm':
                funcs = {k:funcs[k] for k in ('ours_fused19_desc','deepgemm_vllm','cutlass_m256_vllm','deepgemm_sglang_fp32_activation')}
                warm = torch.cuda.CUDAGraph()
                with torch.cuda.graph(warm):
                    for _ in range(32):
                        for fn in funcs.values(): fn()
                for _ in range(128): warm.replay()
                torch.cuda.synchronize()
                result['global_warmup'] = '128 graph replays, 32 launches of each candidate per replay'
            result['timing'] = timing(funcs,rounds=9,samples=20,repeats=8)
            # Distinct measurements, not components subtracted from end-to-end medians.
            dg()
            result['epilogue_only'] = timing({
                'vllm':lambda:epi(gu,h), 'sglang_fp32_activation':lambda:epi(gu,h,1),
                'old_scalar':lambda:scalar(gu[:,:n],gu[:,n:],h)},rounds=5,samples=20,repeats=8)
            result['gemm_only'] = timing({'deepgemm':dg,'cutlass_m128':lambda:cut(0),
                                         'cutlass_m256':lambda:cut(1)},rounds=5,samples=20,repeats=8)
            print('TIMING', {k:v['median_us'] for k,v in result['timing'].items()},flush=True)
        else:
            names = list(funcs)[:5]
            for name in names:
                for _ in range(3): funcs[name]()
            torch.cuda.synchronize()
            result['profile_order'] = names
            torch.cuda.profiler.start()
            try:
                for name in names:
                    torch.cuda.nvtx.range_push(name)
                    funcs[name]()
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
    result['status'] = 'pass'
    result['clock_after'] = subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu','--format=csv'],text=True)
    (a.out/(a.mode+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('PASS',a.mode,flush=True)

if __name__ == '__main__':
    main()
