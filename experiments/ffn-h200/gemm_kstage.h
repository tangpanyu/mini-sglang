#pragma once
#include <cuda_runtime.h>
#include <cutlass/float8.h>
#include <cutlass/bfloat16.h>

// Variants 0..18: separate BF16 G/U. Variant19: BF16 SiLU(G)*U in up;
// gate is unused/nullable. Clamp and BF16 rounding match the existing FFN.
struct GemmKStageArgs {
  const cutlass::float_e4m3_t *x, *wg, *wu;
  const float *sx, *sg, *su;
  float *sx_transposed;
  cutlass::bfloat16_t *gate, *up;
  int m, d, n;
};
extern "C" int gemm_kstage_run(const GemmKStageArgs*, int variant, cudaStream_t);
extern "C" int gemm_kstage_swiglu(const void* g, const void* u, void* h,
                                  int m, int n, int stride, cudaStream_t);
