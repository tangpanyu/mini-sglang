// Additional SM86 compute-result test, no cloud execution.
// Device build: nvcc -O3 -arch=sm_86 -lineinfo -DPROBE_DEVICE -cubin
// this_file.cu Host build: nvcc -O3 this_file.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef PROBE_DEVICE
__device__ __forceinline__ unsigned long long tick() {
  unsigned long long t;
  asm volatile("mov.u64 %0,%%clock64;" : "=l"(t)::"memory");
  return t;
}
template <bool Trace>
__device__ __forceinline__ void body(float* out, unsigned long long* times,
                                     int rounds, int steps) {
  __shared__ float scales[32];
  int lane = threadIdx.x;
  scales[lane] = float(lane) * 0.03125f;
  __syncthreads();
  unsigned addr = __cvta_generic_to_shared(&scales[lane]);
  float b0 = 2.f, b1 = 3.f, b2 = 4.f, b3 = 5.f;
  unsigned long long sums[6] = {}, t[7];
  unsigned long long begin = tick();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    if constexpr (Trace) t[0] = tick();
    float a;
    asm volatile("ld.shared.f32 %0,[%1];" : "=f"(a) : "r"(addr) : "memory");
    if constexpr (Trace) t[1] = tick();
    asm volatile("mul.f32 %0,%0,0f3f000000; ex2.approx.ftz.f32 %0,%0;"
                 : "+f"(a));
    // Requested compiler read/write constraints; these emit no GPU wait.
    asm volatile("" : "+f"(a), "+f"(b0), "+f"(b1), "+f"(b2), "+f"(b3));
    if constexpr (Trace) t[2] = tick();
#pragma unroll 1
    for (int j = 0; j < steps; ++j)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
          "{%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"
          : "+f"(b0), "+f"(b1), "+f"(b2), "+f"(b3)
          : "r"(0x28002800), "r"(0x2c002c00));
    asm volatile("" : "+f"(a), "+f"(b0), "+f"(b1), "+f"(b2), "+f"(b3));
    if constexpr (Trace) t[3] = tick();
    float c;
    asm volatile("add.f32 %0,%1,%2;" : "=f"(c) : "f"(a), "f"(b0));
    if constexpr (Trace) t[4] = tick();
    asm volatile("st.global.f32 [%0],%1;" ::"l"(out + r * 32 + lane), "f"(c)
                 : "memory");
    if constexpr (Trace) {
      t[5] = tick();
#pragma unroll
      for (int s = 0; s < 5; ++s) sums[s] += t[s + 1] - t[s];
      t[6] = tick();
      sums[5] += t[6] - t[5];
    }
  }
  unsigned long long issued = tick();
  asm volatile("membar.gl;" ::: "memory");
  unsigned long long end = tick();
  if (lane == 0) {
    times[0] = issued - begin;
    times[1] = end - issued;
    times[2] = end - begin;
#pragma unroll
    for (int s = 0; s < 6; ++s) times[3 + s] = sums[s];
  }
}
extern "C" __global__ void compute_plain(float* out, unsigned long long* times,
                                         int rounds, int steps) {
  body<false>(out, times, rounds, steps);
}
extern "C" __global__ void compute_trace(float* out, unsigned long long* times,
                                         int rounds, int steps) {
  body<true>(out, times, rounds, steps);
}
#else
#define CK(call)                                  \
  do {                                            \
    CUresult e = (call);                          \
    if (e) {                                      \
      const char* s;                              \
      cuGetErrorString(e, &s);                    \
      std::fprintf(stderr, "%s: %s\n", #call, s); \
      return 1;                                   \
    }                                             \
  } while (0)
int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(stderr, "Usage: %s cubin kernel rounds steps samples\n",
                 argv[0]);
    return 2;
  }
  int rounds = std::atoi(argv[3]), steps = std::atoi(argv[4]),
      samples = std::atoi(argv[5]);
  if (rounds < 1 || rounds > 4096 || steps < 0 || steps > 1024 || samples < 1 ||
      samples > 201)
    return 2;
  CK(cuInit(0));
  CUdevice dev;
  CK(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CK(cuCtxCreate(&ctx, nullptr, 0, dev));
  CUmodule mod;
  CK(cuModuleLoad(&mod, argv[1]));
  CUfunction fn;
  CK(cuModuleGetFunction(&fn, mod, argv[2]));
  size_t count = (rounds + 2) * 32;
  CUdeviceptr all, ts;
  CK(cuMemAlloc(&all, count * 4));
  CK(cuMemAlloc(&ts, 9 * 8));
  CUdeviceptr out = all + 32 * 4;
  void* args[] = {&out, &ts, &rounds, &steps};
  std::vector<float> got(count, -123.f);
  CK(cuMemcpyHtoD(all, got.data(), count * 4));
  CK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
  CK(cuCtxSynchronize());
  CK(cuMemcpyDtoH(got.data(), all, count * 4));
  float maxerr = 0;
  for (size_t i = 0; i < count; ++i) {
    float expected = -123.f;
    if (i >= 32 && i < count - 32) {
      int lane = (i - 32) % 32, r = (i - 32) / 32;
      expected = std::exp2(float(lane) * 0.015625f) +
                 (2.f + (r + 1) * steps * 0.03125f);
    }
    float err = std::abs(got[i] - expected);
    maxerr = std::max(err, maxerr);
    if (!std::isfinite(got[i]) ||
        err > std::max(1e-6f, std::abs(expected) * 3e-7f)) {
      std::fprintf(stderr, "FAIL %zu %.9g %.9g\n", i, got[i], expected);
      return 3;
    }
  }
  for (int i = 0; i < 8; ++i) {
    CK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
  }
  CK(cuCtxSynchronize());
  std::printf(
      "{\"kernel\":\"%s\",\"rounds\":%d,\"steps\":%d,\"max_abs_error\":%.9g,"
      "\"samples\":[",
      argv[2], rounds, steps, maxerr);
  for (int i = 0; i < samples; ++i) {
    CK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
    CK(cuCtxSynchronize());
    unsigned long long t[9];
    CK(cuMemcpyDtoH(t, ts, sizeof(t)));
    std::printf("%s[", i ? "," : "");
    for (int j = 0; j < 9; ++j) std::printf("%s%llu", j ? "," : "", t[j]);
    std::printf("]");
  }
  std::puts("]}");
  CK(cuMemFree(all));
  CK(cuMemFree(ts));
  CK(cuModuleUnload(mod));
  CK(cuCtxDestroy(ctx));
}
#endif
