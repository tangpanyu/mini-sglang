#pragma once
#include <cuda_runtime.h>
#include <cutlass/float8.h>

struct FfnArgs {
  const cutlass::float_e4m3_t *x, *wg, *wu;
  const float *sx, *sg, *su;
  cutlass::float_e4m3_t *out;
  float *scale;
  float *debug_g, *debug_u, *debug_h;
  int m, d, n;
  float limit;
};

extern "C" int ffn_run(const FfnArgs *, int variant, cudaStream_t);
extern "C" int ffn_epilogue(const void *gu, void *out, float *scale, int m, int n, float limit,
                            cudaStream_t);
