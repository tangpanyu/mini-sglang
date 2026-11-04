// Single-warp SM86 probes. Build the device half as a cubin, host half with
// -lcuda. SASS and dependency-control validation is performed by
// run_store_compute_phases.py.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int Lanes = 32, Copies = 16, Stages = 6;
constexpr float Mul = 0x1.000002p0f;

#ifdef PROBE_DEVICE
__device__ __forceinline__ unsigned long long tick() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory");
  return t;
}
__device__ __forceinline__ void fma_step(float& value, float add) {
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(value) : "f"(Mul), "f"(add));
}
__device__ __forceinline__ void mma_step(float (&b)[4]) {
  // A=1/32, B=1/16: every m16n8k16 instruction adds exactly 1/32 to C.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"
      : "+f"(b[0]), "+f"(b[1]), "+f"(b[2]), "+f"(b[3])
      : "r"(0x28002800), "r"(0x2c002c00));
}
template <bool Guard>
__device__ __forceinline__ void register_fence(float& a, float (&b)[4]) {
  // Compiler operand constraints, not a GPU release/acquire or memory fence.
  if constexpr (Guard)
    asm volatile("" : "+f"(a), "+f"(b[0]), "+f"(b[1]), "+f"(b[2]), "+f"(b[3]));
}
template <bool Trace, bool Mma, bool Guard, bool LiveBase = false>
__device__ __forceinline__ void body(float* output, float* final,
                                     unsigned long long* timing, int rounds,
                                     int steps, unsigned store_mask) {
  int lane = threadIdx.x;
  float a = 1.f + lane * 0x1p-8f;
  float b[4] = {2.f + lane * 0x1p-7f, 3.f, 4.f, 5.f};
  unsigned long long sums[Stages] = {};
  unsigned long long t[Stages + 1];
  unsigned long long begin = tick();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    if constexpr (Trace) t[0] = tick();
    fma_step(a, 0x1p-10f);
    register_fence<Guard>(a, b);
    if constexpr (Trace) t[1] = tick();
    float* base = output + r * (LiveBase ? Copies + 1 : Copies) * Lanes + lane;
#ifndef OMIT_OUTPUT_STORES
#pragma unroll
    for (int c = 0; c < Copies; ++c) {
      float* dst = base + c * Lanes;
      unsigned enabled = store_mask & (1u << c);
      asm volatile(
          "{.reg .pred p; setp.ne.u32 p,%2,0; @p st.global.f32 [%0],%1;}" ::"l"(
              dst),
          "f"(a), "r"(enabled)
          : "memory");
    }
#endif
    register_fence<Guard>(a, b);
    if constexpr (Trace) t[2] = tick();
#pragma unroll 1
    for (int j = 0; j < steps; ++j) {
      if constexpr (Mma)
        mma_step(b);
      else
        fma_step(b[0], 0x1p-12f);
    }
    register_fence<Guard>(a, b);
    if constexpr (Trace) t[3] = tick();
    // Same A accumulator is reused after B. Check the physical destination in
    // SASS.
    fma_step(a, 0x1p-11f);
    if constexpr (Trace) t[4] = tick();
    // LiveBase uses the SAME base again after B, extending the actual PTX
    // operand lifetime. An empty asm alone does not promise physical registers.
    float* dst = LiveBase ? base + Copies * Lanes
                          : output + rounds * Copies * Lanes + r * Lanes + lane;
    unsigned enabled = store_mask & (1u << Copies);
#ifndef OMIT_OUTPUT_STORES
    asm volatile(
        "{.reg .pred p; setp.ne.u32 p,%2,0; @p st.global.f32 [%0],%1;}" ::"l"(
            dst),
        "f"(b[0]), "r"(enabled)
        : "memory");
#endif
    if constexpr (Trace) {
      t[5] = tick();
      // Capture accounting cost separately. Stage clocks do not imply
      // completion.
#pragma unroll
      for (int s = 0; s < 5; ++s) sums[s] += t[s + 1] - t[s];
      t[6] = tick();
      sums[5] += t[6] - t[5];
    }
  }
  unsigned long long issued = tick();
  asm volatile("membar.gl;" ::: "memory");
  unsigned long long drained = tick();
  // All results observable, including when the output store predicates are off.
  final[lane * 5] = a;
#pragma unroll
  for (int i = 0; i < 4; ++i) final[lane * 5 + 1 + i] = b[i];
  if (lane == 0) {
    timing[0] = issued - begin;
    timing[1] = drained - issued;
    timing[2] = drained - begin;
#pragma unroll
    for (int s = 0; s < Stages; ++s) timing[3 + s] = sums[s];
  }
}
#define KERNEL(name, trace, mma, guard)                               \
  extern "C" __global__ void name(float* out, float* end,             \
                                  unsigned long long* ts, int rounds, \
                                  int steps, unsigned mask) {         \
    body<trace, mma, guard>(out, end, ts, rounds, steps, mask);       \
  }
KERNEL(phase_fma_plain, false, false, false)
KERNEL(phase_fma_trace, true, false, false)
KERNEL(phase_mma_plain, false, true, false)
KERNEL(phase_mma_trace, true, true, false)
KERNEL(guard_fma_plain, false, false, true)
KERNEL(guard_fma_trace, true, false, true)
KERNEL(guard_mma_plain, false, true, true)
KERNEL(guard_mma_trace, true, true, true)
#undef KERNEL
#define KERNEL(name, trace, mma)                                      \
  extern "C" __global__ void name(float* out, float* end,             \
                                  unsigned long long* ts, int rounds, \
                                  int steps, unsigned mask) {         \
    body<trace, mma, true, true>(out, end, ts, rounds, steps, mask);  \
  }
KERNEL(live_fma_plain, false, false)
KERNEL(live_fma_trace, true, false)
KERNEL(live_mma_plain, false, true)
KERNEL(live_mma_trace, true, true)
#else
#define CK(call)                                  \
  do {                                            \
    CUresult e = (call);                          \
    if (e != CUDA_SUCCESS) {                      \
      const char* s = nullptr;                    \
      cuGetErrorString(e, &s);                    \
      std::fprintf(stderr, "%s: %s\n", #call, s); \
      std::exit(1);                               \
    }                                             \
  } while (0)
int main(int argc, char** argv) {
  if (argc != 7 && argc != 8) {
    std::fprintf(stderr,
                 "Usage: %s cubin kernel rounds steps copies samples [mask]\n",
                 argv[0]);
    return 2;
  }
  int rounds = std::atoi(argv[3]), steps = std::atoi(argv[4]),
      copies = std::atoi(argv[5]), samples = std::atoi(argv[6]);
  bool mma = std::strstr(argv[2], "mma"), live = std::strstr(argv[2], "live");
  if (rounds < 1 || rounds > 4096 || steps < 0 || steps > 4096 || copies < 0 ||
      copies > 16 || samples < 1 || samples > 201 ||
      (mma && rounds * steps > (1 << 22)))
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
  size_t count = size_t(rounds) * (Copies + 1) * Lanes + 2 * Lanes;
  CUdeviceptr all, fin, ts;
  CK(cuMemAlloc(&all, count * 4));
  CK(cuMemAlloc(&fin, Lanes * 5 * 4));
  CK(cuMemAlloc(&ts, (3 + Stages) * 8));
  CUdeviceptr out = all + Lanes * 4;
  unsigned mask = copies ? ((1u << copies) - 1u) | (1u << Copies) : 0;
  if (argc == 8) mask = std::strtoul(argv[7], nullptr, 0);
  if (mask > 0x1ffff) return 2;
  void* params[] = {&out, &fin, &ts, &rounds, &steps, &mask};
  auto launch = [&]() {
    CK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
  };
  std::vector<float> expected(count, -123.f), actual(count), end(Lanes * 5),
      end_expected(Lanes * 5);
  for (int lane = 0; lane < Lanes; ++lane) {
    float a = 1.f + lane * 0x1p-8f, b = 2.f + lane * 0x1p-7f;
    for (int r = 0; r < rounds; ++r) {
      a = std::fma(a, Mul, 0x1p-10f);
      for (int c = 0; c < Copies; ++c)
        if (mask & (1u << c))
          expected[Lanes + (r * (live ? Copies + 1 : Copies) + c) * Lanes +
                   lane] = a;
      for (int j = 0; j < steps; ++j)
        b = mma ? b + 0.03125f : std::fma(b, Mul, 0x1p-12f);
      a = std::fma(a, Mul, 0x1p-11f);
      if (mask & (1u << Copies))
        expected[Lanes +
                 (live ? r * (Copies + 1) + Copies : rounds * Copies + r) *
                     Lanes +
                 lane] = b;
    }
    end_expected[lane * 5] = a;
    end_expected[lane * 5 + 1] = b;
    for (int i = 1; i < 4; ++i)
      end_expected[lane * 5 + i + 1] =
          float(i + 2) + (mma ? float(rounds * steps) * 0.03125f : 0.f);
  }
  std::vector<float> blank(count, -123.f);
  CK(cuMemcpyHtoD(all, blank.data(), count * 4));
  launch();
  CK(cuCtxSynchronize());
  CK(cuMemcpyDtoH(actual.data(), all, count * 4));
  CK(cuMemcpyDtoH(end.data(), fin, Lanes * 5 * 4));
  for (size_t i = 0; i < count; ++i)
    if (std::memcmp(&actual[i], &expected[i], 4)) {
      std::fprintf(stderr, "output mismatch %zu: %.9g != %.9g\n", i, actual[i],
                   expected[i]);
      return 3;
    }
  for (size_t i = 0; i < end.size(); ++i)
    if (std::memcmp(&end[i], &end_expected[i], 4)) {
      std::fprintf(stderr, "final mismatch %zu: %.9g != %.9g\n", i, end[i],
                   end_expected[i]);
      return 3;
    }
  for (int i = 0; i < 8; ++i) launch();
  CK(cuCtxSynchronize());
  std::array<unsigned long long, 3 + Stages> values;
  CUevent ev0, ev1;
  CK(cuEventCreate(&ev0, 0));
  CK(cuEventCreate(&ev1, 0));
  std::vector<float> event_us;
  std::printf(
      "{\"kernel\":\"%s\",\"rounds\":%d,\"steps\":%d,\"copies\":%d,\"mask\":%u,"
      "\"check\":\"bitwise+canaries PASS\",\"samples\":[",
      argv[2], rounds, steps, copies, mask);
  for (int i = 0; i < samples; ++i) {
    CK(cuEventRecord(ev0, nullptr));
    launch();
    CK(cuEventRecord(ev1, nullptr));
    CK(cuEventSynchronize(ev1));
    float ms;
    CK(cuEventElapsedTime(&ms, ev0, ev1));
    event_us.push_back(ms * 1000.f);
    CK(cuMemcpyDtoH(values.data(), ts, sizeof(values)));
    std::printf("%s[", i ? "," : "");
    for (int j = 0; j < 3 + Stages; ++j)
      std::printf("%s%llu", j ? "," : "", values[j]);
    std::printf("]");
  }
  std::printf("],\"event_us\":[");
  for (int i = 0; i < samples; ++i)
    std::printf("%s%.3f", i ? "," : "", event_us[i]);
  std::puts("]}");
  CK(cuEventDestroy(ev0));
  CK(cuEventDestroy(ev1));
  CK(cuMemFree(all));
  CK(cuMemFree(fin));
  CK(cuMemFree(ts));
  CK(cuModuleUnload(mod));
  CK(cuCtxDestroy(ctx));
}
#endif
