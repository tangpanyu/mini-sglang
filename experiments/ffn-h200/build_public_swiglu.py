"""Extract pinned public device kernels; adapt only types and C ABI launch plumbing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = [
    ('vllm', 'vllm-project/vllm', '11199bcb7872a7d5bd39a59c81402ef3edc6f434',
     ['csrc/activation_kernels.cu', 'csrc/cuda_vec_utils.cuh', 'LICENSE']),
    ('sglang', 'sgl-project/sglang', '0afb736d0aab96e3ab80b4c54a376213a1db67a6',
     ['python/sglang/kernels/jit/csrc/deepseek_v4/silu_and_mul_masked_post_quant.cuh',
      'python/sglang/kernels/jit/include/sgl_kernel/vec.cuh', 'LICENSE'])]
HASHES = {
    'vllm-activation_kernels.cu': '27ba079b069fab4fa633b0ed23aad7fee6428c2a31330013dc98a1e2a6ef1e08',
    'vllm-cuda_vec_utils.cuh': '2e60942f56be0c8d19b244cd8c4b46fdef97af5b491bbe01c6bb80b924d0a7f4',
    'vllm-LICENSE': 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
    'sglang-silu_and_mul_masked_post_quant.cuh': 'beafd9e467346280a4545c3c0764e850b9c9dce6808602e9ec71e0d5bbe74ebc',
    'sglang-LICENSE': '1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747',
    'sglang-vec.cuh': '11224cc483b7fbc93e2bcb1c2092715d80f1fa645920f4c82ee0e1d45a4eb551',
}

def build(out, cache):
    out.mkdir(parents=True, exist_ok=False)
    provenance = []
    for label, repo, commit, paths in PINS:
        for path in paths:
            name = label + '-' + Path(path).name
            url = f'https://raw.githubusercontent.com/{repo}/{commit}/{path}'
            data = (cache/name).read_bytes() if (cache/name).is_file() else urllib.request.urlopen(url, timeout=45).read()
            assert hashlib.sha256(data).hexdigest() == HASHES[name], name
            (out/name).write_bytes(data)
            provenance.append(dict(repo=repo, commit=commit, path=path, url=url, local=name,
                                   sha256=hashlib.sha256(data).hexdigest()))
    vllm = (out/'vllm-activation_kernels.cu').read_text()
    vpart = vllm[vllm.index('namespace vllm {'):vllm.index('template <typename T>\n__device__ __forceinline__ T gelu_kernel')]
    sg = (out/'sglang-silu_and_mul_masked_post_quant.cuh').read_text()
    spart = sg[sg.index('template <bool kApplySwigluLimit, bool kPrecise'):sg.index('// Writes the inclusive prefix sum')]
    spart += sg[sg.index('struct SiluAndMulClampParams'):sg.index('// ---- Host wrapper')]
    vec = (out/'sglang-vec.cuh').read_text()
    vec = vec[vec.index('namespace details {'):vec.index('/// Sum `M` vectors')]
    # SGLang's BF16-only type/cast/vector operations; no changes to its kernel body.
    compat = r'''
#define SGL_DEVICE __device__ __forceinline__
namespace sglang {
using bf16_t = __nv_bfloat16;
using bf16x2_t = __nv_bfloat162;
using fp32x2_t = float2;
namespace device {
template<class T> using packed_t = bf16x2_t;
constexpr int kMaxVecBytes = 16;
// UPSTREAM_VECTOR
template<class T, class U> SGL_DEVICE T cast(U x) {
  if constexpr (std::is_same_v<T, float2>) return __bfloat1622float2(x);
  else return __float22bfloat162_rn(x);
}
template<bool PDL> SGL_DEVICE void PDLWaitPrimary() { static_assert(!PDL); }
template<bool PDL> SGL_DEVICE void PDLTriggerSecondary() { static_assert(!PDL); }
}
'''
    wrapper = r'''
extern "C" int public_swiglu_run(const void* in, void* out, int m, int n, int variant, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || n % 8 || variant < 0 || variant > 1) return int(cudaErrorInvalidValue);
  int threads = std::min(n / 8, 1024);
  if (variant == 0) {
    using T = c10::BFloat16;
    vllm::act_and_mul_kernel<T, __nv_bfloat162, vllm::silu_kernel<T>,
      vllm::packed_silu_kernel<__nv_bfloat162>, true, true, true, false>
      <<<m, threads, 0, stream>>>((T*)out, (const T*)in, n, 10.f, 1.f, 0.f);
  } else {
    unsigned blocks = (n / 8 + threads - 1) / threads;
    sglang::SiluAndMulClampParams p{in, out, 10.f, unsigned(n/8), blocks};
    sglang::silu_mul_clamp_kernel<__nv_bfloat16, false><<<m*blocks, threads, 0, stream>>>(p);
  }
  return int(cudaGetLastError());
}
'''
    source = '#include <algorithm>\n#include <type_traits>\n#include "vllm-cuda_vec_utils.cuh"\n#define VLLM_LDG __ldg\n'
    source += vpart + '\n}\n' + compat.replace('// UPSTREAM_VECTOR', vec) + spart + '\n}\n' + wrapper
    (out/'public_swiglu.cu').write_text(source)
    import torch
    include = Path(torch.__file__).parent/'include'
    command = ['/usr/local/cuda/bin/nvcc', '-std=c++17', '-O3', '-use_fast_math', '-arch=sm_90a',
               '-lineinfo', '--ptxas-options=-v,--warn-on-spills', '-shared', '-Xcompiler=-fPIC',
               '-I'+str(include), str(out/'public_swiglu.cu'), '-o', str(out/'libpublic_swiglu.so')]
    run = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (out/'compile.log').write_text(run.stdout)
    meta = dict(command=command, returncode=run.returncode, upstream=provenance,
                scope='Unchanged device bodies; C ABI launch adapter; SGLang BF16 type/vector adapter, PDL disabled',
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    (out/'build.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(run.stdout)
    run.check_returncode()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=ROOT/'artifacts/ffn-h200/evidence/ffn-front-half-public-local-01')
    a = p.parse_args()
    build(a.out.resolve(), a.cache.resolve())
