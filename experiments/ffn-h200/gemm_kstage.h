#pragma once
#include <cuda_runtime.h>
#include <cutlass/float8.h>
#include <cutlass/bfloat16.h>

// Pure gate/up GEMMs. Output is BF16; no activation, multiplication or quantization.
struct GemmKStageArgs {
  const cutlass::float_e4m3_t *x, *wg, *wu;
  const float *sx, *sg, *su;
  float *sx_transposed;
  cutlass::bfloat16_t *gate, *up;
  int m, d, n;
};
extern "C" int gemm_kstage_run(const GemmKStageArgs*, int variant, cudaStream_t);
