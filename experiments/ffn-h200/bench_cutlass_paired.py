"""Validate and time CUTLASS paired FP8 SwiGLU against SGLang's epilogue."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path

import torch

from bench import Kernels, check, inputs, metrics, ptr, reference, timing
from bench_front_half_public import PublicEpilogue
from bench_gemm_kstage import Engine


class Paired:
    def __init__(self, env_key='PAIRED_LIBRARY'):
        path = Path(os.environ[env_key])
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.lib = C.CDLL(str(path))
        self.lib.cutlass_paired_run.argtypes = ([C.c_void_p] * 6 + [C.c_int] * 3 +
            [C.c_void_p, C.c_size_t, C.c_int, C.c_void_p])
        self.lib.cutlass_paired_run.restype = C.c_int
        assert self.lib.cutlass_paired_check_layout() == 0, 'MMA lane pairing'
        self.tile_m = self.lib.cutlass_paired_info(2, 0)
        assert self.tile_m in (128, 256)

    @staticmethod
    def pack(tensors):
        _, g, u, _, sg, su = tensors
        n, k = g.shape
        # 64 G rows followed by their 64 U rows; two halves of each original
        # N128 scale block receive the same original scale value.
        w = torch.stack((g.reshape(-1, 64, k), u.reshape(-1, 64, k)), 1).reshape(2*n, k).contiguous()
        gs, us = sg.repeat_interleave(2, 0), su.repeat_interleave(2, 0)
        sw = torch.stack((gs, us), 1).reshape(-1, k // 128).contiguous()
        return w, sw

    def run(self, tensors, packed, scratch, out, workspace, variant):
        x, _, _, sx, _, _ = tensors
        w, sw = packed
        m, k = x.shape
        n = out.shape[1]
        code = self.lib.cutlass_paired_run(ptr(x), ptr(w), ptr(sx), ptr(sw), ptr(scratch), ptr(out),
            m, n, k, ptr(workspace), workspace.numel(), variant, torch.cuda.current_stream().cuda_stream)
        check(code)

    def info(self):
        return {str(v): {'tile_m': self.tile_m, 'stages': self.lib.cutlass_paired_info(0, v),
                         'shared_bytes': self.lib.cutlass_paired_info(1, v)} for v in (0, 1)}


def make_output(m, n):
    raw = torch.full((m*n + 256,), -1234, device='cuda', dtype=torch.bfloat16)
    return raw, raw[128:-128].view(m, n)


def guarded(raw):
    return bool((raw[:128] == -1234).all() and (raw[-128:] == -1234).all())


def sgl_reference(tensors):
    g, u = reference(tensors)[:2]
    return (torch.nn.functional.silu(g.clamp(max=10)) * u.clamp(-10, 10)).bfloat16()


def validate_small(paired, variant, zero=False, distinct_scales=False):
    m, d, n = paired.tile_m + 4, 384, 256  # Row tail, multiple K128 and G/U blocks.
    tensors, _, _ = inputs(m, d, n, seed=211, zero=zero)
    if distinct_scales:
        # Adjacent G/U N64 halves must not accidentally share their scales.
        # Differences across both original N128 and K128 groups also expose
        # a row or K-stride error in the prepacked scale array.
        sg, su = tensors[4:6]
        sg.mul_(torch.tensor([[.0625, 1.75, .25], [1.5, .0625, 4.0]], device='cuda'))
        su.mul_(torch.tensor([[8.0, .125, 2.0], [.25, 8.0, .125]], device='cuda'))
    packed = paired.pack(tensors)
    scratch = torch.empty((d//128, m), device='cuda', dtype=torch.float32)
    workspace = torch.empty(2**22, device='cuda', dtype=torch.uint8)
    raw, output = make_output(m, n)
    paired.run(tensors, packed, scratch, output, workspace, variant)
    torch.cuda.synchronize()
    expected = sgl_reference(tensors)
    value = metrics(output, expected)
    assert value['finite'] and value['nrmse'] < .004 and guarded(raw), (variant, value, guarded(raw))
    if zero:
        assert torch.equal(output, expected)
    return {'variant': variant, 'tile_m': paired.tile_m, 'shape': [m, d, n],
            'zero': zero, 'distinct_scales': distinct_scales,
            'reference': value, 'guards': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('sanity', 'bench'), required=True)
    parser.add_argument('--variants', default='0,1,2,3')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    variants = [int(v) for v in args.variants.split(',')]
    assert variants and set(variants) <= {0, 1, 2, 3}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    pairs = {0: Paired()} if any(v < 2 for v in variants) else {}
    if any(v >= 2 for v in variants): pairs[1] = Paired('PAIRED_LIBRARY_M256')
    result = {'mode': args.mode, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
              'clock_control': 'none', 'variants': variants,
              'paired_sha256': {str(k): v.sha256 for k, v in pairs.items()}, 'layout_check': 'pass',
              'resource': {str(k): v.info() for k, v in pairs.items()},
              'scope': 'M1024,D4096,I3072; FP8 X/W, FP32 K128 scales, BF16 SwiGLU; '
                       'input scale transpose timed, packed weights/scales prepared before timing; '
                       'no input/output quantization, Wdown, or TP communication'}
    result['small_checks'] = [validate_small(pairs[v // 2], v % 2, zero, distinct) for v in variants
                              for zero, distinct in ((False, False), (False, True), (True, False))]
    print('SMALL_PASS', result['small_checks'], flush=True)
    if args.mode == 'bench':
        import deep_gemm
        m, d, n = 1024, 4096, 3072
        tensors, w, sw = inputs(m, d, n, seed=1147)
        x, _, _, sx, _, _ = tensors
        packed = Paired.pack(tensors)
        scratch = torch.empty((d//128, m), device='cuda', dtype=torch.float32)
        workspace = torch.empty(2**22, device='cuda', dtype=torch.uint8)
        epilogue = PublicEpilogue()
        gu = torch.empty((m, 2*n), device='cuda', dtype=torch.bfloat16)
        raws, outputs = {}, {}
        for name in ['deepgemm_sglang', 'ours19', 'cutlass_m128_sglang', 'cutlass_m256_sglang'] + [f'paired_{v}' for v in variants]:
            raws[name], outputs[name] = make_output(m, n)
        old = Engine()
        old_scratch = torch.empty((d//128, m), device='cuda', dtype=torch.float32)
        kernels = Kernels()
        result['libraries'] = {
            'ours19_sha256': old.sha256,
            'cutlass_baseline_sha256': hashlib.sha256(Path(os.environ['CUTLASS_LIBRARY']).read_bytes()).hexdigest(),
            'public_epilogue_sha256': hashlib.sha256(Path('/public-build/libpublic_swiglu.so').read_bytes()).hexdigest(),
        }
        cutlass_sx = torch.empty((d//128, m), device='cuda', dtype=torch.float32).T
        def deep():
            deep_gemm.fp8_gemm_nt((x, sx), (w, sw), gu)
            epilogue(gu, outputs['deepgemm_sglang'], 2)
        def cutlass(v):
            name = 'cutlass_m128_sglang' if v == 0 else 'cutlass_m256_sglang'
            cutlass_sx.copy_(sx)
            kernels.cutlass(x, w, cutlass_sx, sw, gu, workspace, v)
            epilogue(gu, outputs[name], 2)
        functions = {'deepgemm_sglang': deep,
            'ours19': lambda: old.run(tensors, old_scratch, [None, outputs['ours19']], 19),
            'cutlass_m128_sglang': lambda: cutlass(0),
            'cutlass_m256_sglang': lambda: cutlass(1)}
        for v in variants:
            functions[f'paired_{v}'] = lambda v=v: pairs[v // 2].run(
                tensors, packed, scratch, outputs[f'paired_{v}'], workspace, v % 2)
        for fn in functions.values():
            fn()
        torch.cuda.synchronize()
        expected = outputs['deepgemm_sglang']
        result['checks'] = {}
        for name, output in outputs.items():
            value = metrics(output, expected)
            ok = guarded(raws[name])
            result['checks'][name] = {'vs_sglang': value, 'guards': ok}
            assert value['finite'] and value['nrmse'] < .004 and ok, (name, value, ok)
        # This subset independently evaluates each K128 FP32-scaled matmul.
        x0, wg, wu, sx0, sg, su = tensors
        ref = sgl_reference((x0[:8], wg[:128], wu[:128], sx0[:8], sg[:1], su[:1]))
        result['reference_subset'] = {}
        for name, output in outputs.items():
            value = metrics(output[:8, :128], ref)
            result['reference_subset'][name] = value
            assert value['finite'] and value['nrmse'] < .004, (name, value)
        result['paired_modes_bitwise_equal'] = {}
        for a, b in ((0, 1), (2, 3)):
            if a in variants and b in variants:
                key = f'{a}_vs_{b}'
                result['paired_modes_bitwise_equal'][key] = bool(torch.equal(outputs[f'paired_{a}'], outputs[f'paired_{b}']))
                assert result['paired_modes_bitwise_equal'][key]
        result['graph_changed_scale'] = {}
        for v in variants:
            name = f'paired_{v}'
            before = outputs[name].clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): functions[name]()
            saved = sx.clone()
            sx.mul_(.5)
            graph.replay()
            _, eager = make_output(m, n)
            pairs[v // 2].run(tensors, packed, scratch, eager, workspace, v % 2)
            torch.cuda.synchronize()
            assert torch.equal(outputs[name], eager), f'{name}: graph changed sx'
            sx.copy_(saved)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(outputs[name], before), f'{name}: graph restored sx'
            result['graph_changed_scale'][name] = 'pass'
        for _ in range(16):
            for fn in functions.values(): fn()
        torch.cuda.synchronize()
        result['timing'] = timing(functions, rounds=9, samples=20, repeats=8)
        print('TIMING', {k: v['median_us'] for k, v in result['timing'].items()}, flush=True)
    result['status'] = 'pass'
    (args.out / f'{args.mode}.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PASS', args.mode, flush=True)


if __name__ == '__main__':
    main()
