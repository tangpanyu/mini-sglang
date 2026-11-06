"""BF16 SwiGLU: fused compiler/SASS vs the same epilogue after GEMM."""
import argparse
import ctypes as C
import hashlib
import json
import subprocess
from pathlib import Path

import torch
from bench import check, inputs, metrics, ptr, timing
from bench_gemm_kstage import BUILD, Engine, allocate


class Epilogue:
    def __init__(self, engine):
        self.fn = engine.lib.gemm_kstage_swiglu
        self.fn.argtypes = [C.c_void_p] * 3 + [C.c_int] * 3 + [C.c_void_p]
        self.fn.restype = C.c_int

    def __call__(self, g, u, h):
        assert g.shape == u.shape == h.shape and g.stride(0) == u.stride(0)
        check(self.fn(ptr(g), ptr(u), ptr(h), *h.shape, g.stride(0), torch.cuda.current_stream().cuda_stream))


def validate(engines, split, epi, shape, seed=713, graph=False, zero=False):
    tensors, _, _ = inputs(*shape, seed=seed, zero=zero)
    scratch, gu, _ = allocate(shape)
    _, out, guards = allocate(shape)
    expected = torch.empty_like(out[1])
    def ref():
        split.run(tensors, scratch, gu, 16)
        epi(*gu, expected)
    ref()
    checks = []
    for label, engine in engines.items():
        print('CHECK_BEGIN', shape, label, flush=True)
        out[1].fill_(float('nan'))
        engine.run(tensors, scratch, out, 19)
        torch.cuda.synchronize()
        comparison = metrics(out[1], expected)
        assert torch.equal(out[1], expected), (shape, label, comparison)
        assert bool((out[0] == -1234).all()), 'G output must remain untouched'
        assert all(bool((g[:128] == -1234).all() and (g[-128:] == -1234).all()) for g in guards)
        if graph:
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                engine.run(tensors, scratch, [None, out[1]], 19)
            for scale in tensors[3:]:
                saved = scale.clone()
                scale.mul_(1.125)
                cg.replay()
                ref()
                torch.cuda.synchronize()
                assert torch.equal(out[1], expected), (shape, label, 'graph scale')
                scale.copy_(saved)
            cg.replay()
            ref()
            torch.cuda.synchronize()
            assert torch.equal(out[1], expected)
        checks.append({'label': label, 'bitwise_split_reference': True, 'guards': True,
                       'gate_output_untouched': True, 'graph_scale_updates': graph, 'comparison': comparison})
    # Independent small FP64 dot products, with the same documented BF16 boundaries.
    if shape[0] < 300 and shape[1] <= 512:
        x, wg, wu, sx, sg, su = [v.cpu().double() for v in tensors]
        values = []
        for w, scales in ((wg, sg), (wu, su)):
            acc = torch.zeros(shape[0], shape[2], dtype=torch.float64)
            for k in range(shape[1] // 128):
                acc += (x[:, k*128:(k+1)*128] @ w[:, k*128:(k+1)*128].T) * (
                    sx[:, k, None] * scales[:, k].repeat_interleave(128)[None, :])
            values.append(acc.to(torch.bfloat16))
        golden = torch.nn.functional.silu(values[0].clamp(max=10)) * values[1].clamp(-10, 10)
        independent = metrics(expected.cpu(), golden)
        assert independent['finite'] and independent['nrmse'] < .004, independent
    else:
        independent = None
    print('CHECK', shape, 'PASS', flush=True)
    return dict(shape=shape, seed=seed, zero=zero, checks=checks, independent_cpu=independent)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('sanity', 'sync', 'race', 'bench', 'profile'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    original, patched = Engine('libgemm_kstage_original.so'), Engine()
    split = Engine('libgemm_kstage_split.so')
    epi = Epilogue(original)
    engines = {'fused_swiglu_compiler': original, 'fused_swiglu_desc': patched}
    result = {'mode': args.mode, 'device': str(torch.cuda.get_device_properties()),
              'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in BUILD.glob('*.so')}}
    if args.mode in ('sanity', 'sync', 'race'):
        shapes = {'sanity': ((17, 128, 128), (129, 384, 256), (129, 512, 256), (17, 32896, 128)),
                  'sync': ((129, 384, 256), (17024, 256, 128)),
                  'race': ((129, 384, 256), (17, 32896, 128), (17024, 256, 128))}[args.mode]
        result['checks'] = [validate(engines, split, epi, s, graph=args.mode == 'sanity') for s in shapes]
    else:
        shape = (2048, 4096, 12288)
        if args.mode == 'bench':
            result['checks'] = [validate(engines, split, epi, s, seed=1147, zero=z) for s, z in
                                [((257, 512, 256), False), ((17, 256, 128), True), (shape, False)]]
        tensors, w, sw = inputs(*shape)
        scratch, gu, _ = allocate(shape)
        output = torch.empty_like(gu[0])
        funcs = {name: (lambda e=e: e.run(tensors, scratch, [None, output], 19)) for name, e in engines.items()}
        def separated():
            split.run(tensors, scratch, gu, 16)
            epi(*gu, output)
        funcs['v16_desc_plus_swiglu'] = separated
        import deep_gemm
        dg_gu = torch.empty((shape[0], shape[2]*2), dtype=torch.bfloat16, device='cuda')
        def deep():
            deep_gemm.fp8_gemm_nt((tensors[0], tensors[3]), (w, sw), dg_gu)
            epi(dg_gu[:, :shape[2]], dg_gu[:, shape[2]:], output)
        deep()  # Cache only; runner forbids compilation.
        expected = output.clone()
        result['matched_deepgemm'] = {}
        for name, fn in funcs.items():
            fn()
            torch.cuda.synchronize()
            result['matched_deepgemm'][name] = metrics(output, expected)
            assert torch.equal(output, expected), (name, result['matched_deepgemm'][name])
        funcs['deepgemm_plus_swiglu'] = deep
        result['shape'] = shape
        result['scope'] = 'Scale preparation + gate/up GEMM + clamp/BF16 SiLU and multiplication -> BF16 H; no FP8 output or down projection'
        if args.mode == 'bench':
            result['timing'] = timing(funcs, rounds=9, samples=20, repeats=8)
            print('TIMING', {n: r['median_us'] for n, r in result['timing'].items()}, flush=True)
        else:
            for fn in funcs.values():
                for _ in range(3): fn()
            torch.cuda.synchronize()
            order = list(funcs) + list(reversed(funcs))
            result['action_order'] = [dict(variant=name, role=role) for name in order
                                      for role in (('main', 'epilogue') if 'plus' in name else ('main',))]
            torch.cuda.profiler.start()
            try:
                for name in order:
                    torch.cuda.nvtx.range_push(name)
                    funcs[name]()
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
    result['clock_after'] = subprocess.check_output(['nvidia-smi', '--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu', '--format=csv'], text=True)
    result['status'] = 'pass'
    (args.out/f'{args.mode}.json').write_text(json.dumps(result, indent=2)+'\n')
    print('PASS', args.mode, flush=True)


if __name__ == '__main__':
    main()
