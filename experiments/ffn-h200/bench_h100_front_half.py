"""H100 comparison using the frozen M256 v6 binary and the existing FFN scope."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch

from bench import inputs, metrics, timing
from bench_front_half_public import PublicEpilogue
from bench_gemm_kstage import allocate
from bench_m256_front_half import Candidate, oracle


def device_info():
    p = torch.cuda.get_device_properties()
    assert 'H100' in p.name and p.multi_processor_count == 132, str(p)
    return dict(name=p.name, sm_count=p.multi_processor_count,
                total_memory=p.total_memory, capability=[p.major, p.minor])


def validate(candidate):
    checks = []
    for i, shape in enumerate([(17, 384, 128), (513, 1152, 128), (17024, 128, 128)]):
        tensors, _, _ = inputs(*shape, seed=731+i)
        scratch, out, guards = allocate(shape)
        expected = oracle(tensors)
        out[1].fill_(float('nan'))
        candidate.run(tensors, scratch, out, 1)
        torch.cuda.synchronize()
        value = metrics(out[1], expected)
        assert value['finite'] and value['nrmse'] < .004, (shape, value)
        assert bool((out[0] == -1234).all())
        assert all(bool((g[:128] == -1234).all() and (g[-128:] == -1234).all()) for g in guards)
        checks.append(dict(shape=shape, independent_fp64=True, comparison=value, guards=True))
        print('CHECK_PASS', shape, value, flush=True)
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=['sanity', 'bench', 'profile'], required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    candidate = Candidate()
    files = [candidate.path, Path('/public-build/libpublic_swiglu.so')]
    result = dict(mode=args.mode, device=device_info(), torch=torch.__version__,
                  libraries={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if args.mode == 'sanity':
        result['checks'] = validate(candidate)
    else:
        import deep_gemm
        shape = (2048, 4096, 12288)
        m, d, n = shape
        tensors, w, sw = inputs(*shape)
        x, _, _, sx, _, _ = tensors
        scratch, _, _ = allocate(shape)
        gu = torch.empty((m, 2*n), device='cuda', dtype=torch.bfloat16)
        h = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
        epi = PublicEpilogue()

        def dg():
            deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)
            epi(gu, h)

        funcs = {
            'm256_v6_original': lambda: candidate.run(tensors, scratch, [None, h], 1),
            'deepgemm_vllm': dg,
        }
        dg()
        expected = h.clone()
        result['checks'] = {}
        for name, fn in funcs.items():
            fn()
            torch.cuda.synchronize()
            value = metrics(h, expected)
            assert torch.equal(h, expected), (name, value)
            result['checks'][name] = dict(bitwise=True, comparison=value)
        result.update(shape=shape, variant=1,
                      scope='FP8 X/W and FP32 K128 scales -> BF16 H; scale layout preparation + G/U + clamp/SiLU/multiply. No Wdown or output quantization.')
        if args.mode == 'bench':
            warm = torch.cuda.CUDAGraph()
            with torch.cuda.graph(warm):
                for _ in range(32):
                    for fn in funcs.values():
                        fn()
            for _ in range(128):
                warm.replay()
            torch.cuda.synchronize()
            result['warmup'] = '128 graph replays, 32 launches of each candidate per replay'
            result['timing'] = timing(funcs, rounds=9, samples=20, repeats=8)
            print('TIMING', {k: v['median_us'] for k, v in result['timing'].items()}, flush=True)
        else:
            for fn in funcs.values():
                for _ in range(3):
                    fn()
            torch.cuda.synchronize()
            result['profile_order'] = list(funcs)
            torch.cuda.profiler.start()
            try:
                for name, fn in funcs.items():
                    torch.cuda.nvtx.range_push(name)
                    fn()
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
    result['status'] = 'pass'
    result['clock_after'] = subprocess.check_output([
        'nvidia-smi', '--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu',
        '--format=csv'], text=True)
    (args.out/(args.mode+'.json')).write_text(json.dumps(result, indent=2)+'\n')
    print('PASS', args.mode, flush=True)


if __name__ == '__main__':
    main()
