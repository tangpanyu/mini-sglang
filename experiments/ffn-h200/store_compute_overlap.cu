// RTX 3070 / sm_86: compute A -> store A -> independent compute B -> store B.
// Build: nvcc -O3 -lineinfo -arch=sm_86 -Xptxas=-v store_compute_overlap.cu -o probe
// Run: ./probe [--profile | --check]
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA(call) do { const auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e)); \
  std::exit(1); } } while (0)

constexpr const char* kNames[] = {"stores_off", "stores_on"};
constexpr int kLanes = 32;
constexpr int kRounds = 1024;
constexpr int kSamples = 21;
constexpr int kCopies = 16;
constexpr float kMul = 0x1.000002p0f;
constexpr float kAddA = 0x1p-10f;
constexpr float kAddB = 0x1p-12f;

__device__ __forceinline__ void step(float& x, float increment) {
  // Explicit FP32 FMA keeps the requested arithmetic chain in the generated code.
  asm volatile("fma.rn.f32 %0, %0, %1, %2;"
               : "+f"(x) : "f"(kMul), "f"(increment));
}

__device__ __forceinline__ void store(float* dst, float x, int enabled) {
  // Same binary in both runs. When enabled=0, STG is predicated off, but the
  // instruction/loop overhead remains. This is NOT a pure arithmetic baseline.
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %2, 0; @p st.global.f32 [%0], %1; }"
               :: "l"(dst), "f"(x), "r"(enabled) : "memory");
}

__device__ __forceinline__ void fence() {
  // A common final drain; no fence occurs between A's store and B's arithmetic.
  asm volatile("membar.gl;" ::: "memory");
}

template <int Steps>
__global__ void store_compute_overlap(float* out_a, float* out_b,
                                      unsigned long long* cycles, int rounds, int stores_enabled) {
  const int lane = threadIdx.x;
  float a = 1.0f + float(lane) * 0x1p-8f;
  float b = 2.0f + float(lane) * 0x1p-7f;
  const auto begin = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; ++r) {
    const int i = r * kLanes + lane;
    // A remains live for the NEXT iteration. B must retain its own accumulator.
    step(a, kAddA);                       // 1. compute A
#pragma unroll
    for (int copy = 0; copy < kCopies; ++copy)
      store(out_a + r * kCopies * kLanes + copy * kLanes + lane, a,
            stores_enabled & (1 << copy));
                                         // 2. register A -> 16 coalesced vectors
#pragma unroll 1
    for (int j = 0; j < Steps; ++j) {
      // A real loop boundary prevents hoisting the whole chain before store A.
      // Check the generated SASS after building with another compiler version.
      step(b, kAddB);                     // 3. compute B, no data from A
    }
    store(out_b + i, b, stores_enabled & (1 << kCopies));  // 4. B -> global
  }
  // Same final drain in all variants, so timing does not omit pending stores.
  fence();
  const auto end = clock64();
  if (lane == 0) *cycles = end - begin;
}

struct Buffers {
  float *a, *b;
  unsigned long long* cycles;
  explicit Buffers(int rounds) {
    CUDA(cudaMalloc(&a, (rounds * kCopies + 2) * kLanes * sizeof(float)));
    CUDA(cudaMalloc(&b, (rounds + 2) * kLanes * sizeof(float)));
    CUDA(cudaMalloc(&cycles, sizeof(*cycles)));
  }
  ~Buffers() { cudaFree(a); cudaFree(b); cudaFree(cycles); }
};

template <int Steps>
void launch(int stores_enabled, Buffers& d, int rounds) {
  // A single warp: any overlap here cannot come from another warp in this kernel.
  const int mask = stores_enabled ? (1 << (kCopies + 1)) - 1 : 0;
  store_compute_overlap<Steps><<<1, kLanes>>>(d.a + kLanes, d.b + kLanes, d.cycles, rounds, mask);
  CUDA(cudaGetLastError());
}

template <int Steps>
void check(Buffers& d, int rounds) {
  const size_t count_a = size_t(rounds * kCopies + 2) * kLanes;
  const size_t count_b = size_t(rounds + 2) * kLanes;
  const size_t bytes_a = count_a * sizeof(float), bytes_b = count_b * sizeof(float);
  // Negative finite canaries also make missing writes fail the comparison.
  std::vector<float> expected_a(count_a, -123.0f), expected_b(count_b, -123.0f);
  for (int lane = 0; lane < kLanes; ++lane) {
    float a = 1.0f + float(lane) * 0x1p-8f;
    float b = 2.0f + float(lane) * 0x1p-7f;
    for (int r = 0; r < rounds; ++r) {
      a = std::fma(a, kMul, kAddA);
      for (int j = 0; j < Steps; ++j) b = std::fma(b, kMul, kAddB);
      for (int copy = 0; copy < kCopies; ++copy)
        expected_a[(r * kCopies + copy + 1) * kLanes + lane] = a;
      expected_b[(r + 1) * kLanes + lane] = b;
    }
  }
  std::vector<float> host_a(count_a, -123.0f), host_b(count_b, -123.0f);
  const std::vector<float> empty_a(count_a, -123.0f), empty_b(count_b, -123.0f);
  for (int m = 0; m < 2; ++m) {
    std::fill(host_a.begin(), host_a.end(), -123.0f);
    std::fill(host_b.begin(), host_b.end(), -123.0f);
    CUDA(cudaMemcpy(d.a, host_a.data(), bytes_a, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d.b, host_b.data(), bytes_b, cudaMemcpyHostToDevice));
    launch<Steps>(m, d, rounds);
    CUDA(cudaMemcpy(host_a.data(), d.a, bytes_a, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(host_b.data(), d.b, bytes_b, cudaMemcpyDeviceToHost));
    if (std::memcmp(host_a.data(), m ? expected_a.data() : empty_a.data(), bytes_a) ||
        std::memcmp(host_b.data(), m ? expected_b.data() : empty_b.data(), bytes_b)) {
      std::fprintf(stderr, "FAIL: steps=%d mode=%s (CPU FP32 FMA or canaries)\n", Steps, kNames[m]);
      std::exit(2);
    }
  }
  std::printf("CHECK steps=%d rounds=%d CPU bitwise + output canaries: PASS\n", Steps, rounds);
}

template <int Steps>
void benchmark(Buffers& d) {
  check<Steps>(d, kRounds);
  for (int j = 0; j < 12; ++j) launch<Steps>(j % 2, d, kRounds);
  CUDA(cudaDeviceSynchronize());
  std::array<std::vector<double>, 2> times;
  std::array<std::vector<double>, 2> events;
  cudaEvent_t begin, end;
  CUDA(cudaEventCreate(&begin));
  CUDA(cudaEventCreate(&end));
  for (int rep = 0; rep < kSamples; ++rep) {
    for (int k = 0; k < 2; ++k) {
      const int m = (rep + k) % 2;  // Rotate order to reduce clock/thermal bias.
      CUDA(cudaEventRecord(begin));
      launch<Steps>(m, d, kRounds);
      CUDA(cudaEventRecord(end));
      CUDA(cudaEventSynchronize(end));
      unsigned long long elapsed;
      CUDA(cudaMemcpy(&elapsed, d.cycles, sizeof(elapsed), cudaMemcpyDeviceToHost));
      float ms;
      CUDA(cudaEventElapsedTime(&ms, begin, end));
      times[m].push_back(double(elapsed) / kRounds);
      events[m].push_back(double(ms) * 1000.0);
    }
  }
  for (int m = 0; m < 2; ++m) {
    const auto raw = times[m];
    std::sort(times[m].begin(), times[m].end());
    std::sort(events[m].begin(), events[m].end());
    std::printf("RESULT steps=%d mode=%s cycles_per_round=%.3f p10=%.3f p90=%.3f kernel_us=%.3f samples=[",
                Steps, kNames[m], times[m][kSamples / 2], times[m][kSamples / 10],
                times[m][kSamples * 9 / 10], events[m][kSamples / 2]);
    for (int j = 0; j < kSamples; ++j) std::printf("%s%.3f", j ? "," : "", raw[j]);
    std::puts("]");
  }
  const double off = times[0][kSamples / 2], on = times[1][kSamples / 2];
  std::printf("COMPARE steps=%d store_extra_cycles=%.3f overhead_pct=%.2f\n",
              Steps, on - off, (on - off) * 100.0 / off);
  CUDA(cudaEventDestroy(begin));
  CUDA(cudaEventDestroy(end));
}

int main(int argc, char** argv) {
  const bool profile = argc == 2 && std::strcmp(argv[1], "--profile") == 0;
  const bool check_only = argc == 2 && std::strcmp(argv[1], "--check") == 0;
  if (argc > 2 || (argc == 2 && !profile && !check_only)) {
    std::fprintf(stderr, "Usage: %s [--profile | --check]\n", argv[0]);
    return 2;
  }
  cudaDeviceProp prop{};
  CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("DEVICE %s sm_%d%d; blocks=1 threads=32 rounds=%d copies=%d; warmed buffers; unlocked clocks\n",
              prop.name, prop.major, prop.minor, kRounds, kCopies);
  Buffers d(kRounds);
  if (profile) {
    // Same kernel binary, stores predicated off/on. Include a zero-compute control.
    for (int m = 0; m < 2; ++m) launch<0>(m, d, kRounds);
    for (int m = 0; m < 2; ++m) launch<128>(m, d, kRounds);
    CUDA(cudaDeviceSynchronize());
  } else if (check_only) {
    check<0>(d, 17);
    check<8>(d, 17);
    check<32>(d, 17);
    check<128>(d, 17);
  } else {
    benchmark<0>(d);
    benchmark<8>(d);
    benchmark<32>(d);
    benchmark<128>(d);
  }
}
