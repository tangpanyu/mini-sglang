// One warp computes eight different 16x8 MMA output fragments per round.
// The selected fragments are written once each to different addresses.
// nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 -Xptxas=-v mma_multioutput_store_3070.cu -o probe
// ./probe [--check | --check-fast | --profile]
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA(call) do { auto e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e)); \
  std::exit(1); } } while (0)

constexpr int kTiles = 8;             // 8 x (16 x 8) = one logical 16 x 64 result.
constexpr int kTileElements = 128;     // One tile contains 32 lanes x 4 floats.
constexpr int kRoundElements = kTiles * kTileElements;
constexpr int kGuard = 32;
constexpr int kSamples = 31;
constexpr int kXA = 0;
constexpr int kWA = kXA + 16 * 16;
constexpr int kXB = kWA + kTiles * 16 * 8;
constexpr int kWB = kXB + 16 * 16;
constexpr int kInputCount = kWB + kTiles * 16 * 8;
constexpr float kCanary = -123.0f;
constexpr std::array<int, 4> kAmounts{{0, 2, 4, 8}};

struct Result { float v[4]; };
struct Inputs {
  uint32_t xa[4], xb[4];
  uint32_t wa[kTiles][2], wb[kTiles][2];
};

__device__ __forceinline__ uint32_t pack(__half lo, __half hi) {
  return uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
}

__device__ __forceinline__ Inputs load_inputs(const __half* input) {
  Inputs p;
  const int group = threadIdx.x / 4;
  const int pair = 2 * (threadIdx.x % 4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = group + (i % 2) * 8;
    const int col = pair + (i / 2) * 8;
    p.xa[i] = pack(input[kXA + row * 16 + col], input[kXA + row * 16 + col + 1]);
    p.xb[i] = pack(input[kXB + row * 16 + col], input[kXB + row * 16 + col + 1]);
  }
#pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = pair + i * 8;
      const int offset = tile * 16 * 8 + row * 8 + group;
      p.wa[tile][i] = pack(input[kWA + offset], input[kWA + offset + 8]);
      p.wb[tile][i] = pack(input[kWB + offset], input[kWB + offset + 8]);
    }
  }
  return p;
}

__device__ __forceinline__ void mma(Result& acc, const uint32_t* x, const uint32_t* w) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(acc.v[0]), "+f"(acc.v[1]), "+f"(acc.v[2]), "+f"(acc.v[3])
               : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(w[0]), "r"(w[1]));
}

template<int BSteps>
__device__ __forceinline__ void compute_all(Result (&c)[kTiles], const Inputs& p, int round) {
  const float sa = float(round) * 0x1p-12f;
  const float sb = float(round) * 0x1p-13f;
#pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    Result a{{sa, sa, sa, sa}}, b{{sb, sb, sb, sb}};
    mma(a, p.xa, p.wa[tile]);
#pragma unroll
    for (int i = 0; i < 4; ++i) a.v[i] = __expf(a.v[i]);
#pragma unroll
    for (int step = 0; step < BSteps; ++step) mma(b, p.xb, p.wb[tile]);
#pragma unroll
    for (int i = 0; i < 4; ++i) c[tile].v[i] = __fadd_rn(a.v[i], b.v[i]);
  }
}

__device__ __forceinline__ void store_selected(float* out, int round,
                                               const Result (&c)[kTiles], int amount) {
#pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    // Each tile has a different output address; amount is a runtime argument.
    float* dst = out + round * kRoundElements + tile * kTileElements + threadIdx.x * 4;
    asm volatile("{ .reg .pred p; setp.lt.u32 p, %5, %6;\n"
                 "@p st.global.v4.f32 [%0], {%1,%2,%3,%4}; }"
                 :: "l"(dst), "f"(c[tile].v[0]), "f"(c[tile].v[1]),
                    "f"(c[tile].v[2]), "f"(c[tile].v[3]), "r"(tile), "r"(amount)
                 : "memory");
  }
}

__device__ __forceinline__ void store_sink(float* out, const Result (&c)[kTiles]) {
#pragma unroll
  for (int tile = 0; tile < kTiles; ++tile) {
    float* dst = out + tile * kTileElements + threadIdx.x * 4;
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(c[tile].v[0]), "f"(c[tile].v[1]),
                    "f"(c[tile].v[2]), "f"(c[tile].v[3]) : "memory");
  }
}

template<int BSteps, bool Rotated>
__global__ void mma_multioutput_store(const __half* input, float* out, float* sink,
                                     unsigned long long* cycles, int rounds, int amount) {
  const auto begin = clock64();
  const Inputs p = load_inputs(input);
  Result pending[kTiles];
  if constexpr (!Rotated) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      compute_all<BSteps>(pending, p, r);
      store_selected(out, r, pending, amount);
    }
  } else {
    compute_all<BSteps>(pending, p, 0);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      store_selected(out, r - 1, pending, amount);
      compute_all<BSteps>(pending, p, r);
    }
    store_selected(out, rounds - 1, pending, amount);
  }
  asm volatile("membar.gl;" ::: "memory");
  const auto end = clock64();
  if (threadIdx.x == 0) *cycles = end - begin;
  // Keep and validate all last-round results, outside the measured interval.
  store_sink(sink, pending);
}

struct Buffers {
  __half* input = nullptr;
  float* out = nullptr;
  float* sink = nullptr;
  unsigned long long* cycles = nullptr;
  std::vector<__half> host_input;

  Buffers() : host_input(kInputCount) {
    uint32_t state = 0x8a53c117;
    for (auto& x : host_input) {
      state = state * 1664525u + 1013904223u;
      x = __float2half(float(int((state >> 16) % 15) - 7) / 64.0f);
    }
    CUDA(cudaMalloc(&input, kInputCount * sizeof(__half)));
    CUDA(cudaMemcpy(input, host_input.data(), kInputCount * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out, (1024 * kRoundElements + 2 * kGuard) * sizeof(float)));
    CUDA(cudaMalloc(&sink, kRoundElements * sizeof(float)));
    CUDA(cudaMalloc(&cycles, sizeof(*cycles)));
  }
  ~Buffers() { cudaFree(input); cudaFree(out); cudaFree(sink); cudaFree(cycles); }
};

template<int BSteps>
void launch(Buffers& d, int rounds, int amount, bool rotated) {
  if (rotated)
    mma_multioutput_store<BSteps, true><<<1, 32>>>(d.input, d.out + kGuard, d.sink, d.cycles, rounds, amount);
  else
    mma_multioutput_store<BSteps, false><<<1, 32>>>(d.input, d.out + kGuard, d.sink, d.cycles, rounds, amount);
  CUDA(cudaGetLastError());
}

template<int BSteps>
void check(Buffers& d, int rounds) {
  const size_t count = size_t(rounds) * kRoundElements + 2 * kGuard;
  std::vector<float> blank(count, kCanary), reference(count), actual(count), expected(count), sink(kRoundElements);
  CUDA(cudaMemcpy(d.out, blank.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  launch<BSteps>(d, rounds, kTiles, false);
  CUDA(cudaMemcpy(reference.data(), d.out, count * sizeof(float), cudaMemcpyDeviceToHost));
  double max_abs = 0;
  int distinct = 0;
  for (int tile = 0; tile < kTiles; ++tile)
    for (int lane = 0; lane < 32; ++lane)
      for (int v = 0; v < 4; ++v) {
        const int row = lane / 4 + (v / 2) * 8;
        const int col = (lane % 4) * 2 + v % 2;
        double a = 0, b = 0;
        for (int k = 0; k < 16; ++k) {
          a += double(__half2float(d.host_input[kXA + row * 16 + k])) *
               __half2float(d.host_input[kWA + tile * 128 + k * 8 + col]);
          b += double(__half2float(d.host_input[kXB + row * 16 + k])) *
               __half2float(d.host_input[kWB + tile * 128 + k * 8 + col]);
        }
        for (int r = 0; r < rounds; ++r) {
          const size_t idx = kGuard + size_t(r) * kRoundElements + tile * kTileElements + lane * 4 + v;
          const double ref = std::exp(a + double(r) / 4096.0) + BSteps * b + double(r) / 8192.0;
          const double error = std::abs(double(reference[idx]) - ref);
          max_abs = std::max(max_abs, error);
          if (!std::isfinite(reference[idx]) || error > 2e-6 + 2e-6 * std::abs(ref)) {
            std::fprintf(stderr, "FAIL CPU B=%d rounds=%d tile=%d r=%d lane=%d v=%d got=%.9g ref=%.12g\n",
                         BSteps, rounds, tile, r, lane, v, reference[idx], ref);
            std::exit(2);
          }
        }
        if (tile > 0 && reference[kGuard + tile * kTileElements + lane * 4 + v] !=
                            reference[kGuard + lane * 4 + v]) ++distinct;
      }
  if (distinct == 0) { std::fprintf(stderr, "FAIL tiles unexpectedly identical\n"); std::exit(2); }
  for (int amount : kAmounts) {
    expected = blank;
    for (int r = 0; r < rounds; ++r)
      for (int tile = 0; tile < amount; ++tile) {
        const size_t at = kGuard + size_t(r) * kRoundElements + tile * kTileElements;
        std::copy_n(reference.begin() + at, kTileElements, expected.begin() + at);
      }
    for (bool rotated : {false, true}) {
      CUDA(cudaMemcpy(d.out, blank.data(), count * sizeof(float), cudaMemcpyHostToDevice));
      launch<BSteps>(d, rounds, amount, rotated);
      CUDA(cudaMemcpy(actual.data(), d.out, count * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(sink.data(), d.sink, kRoundElements * sizeof(float), cudaMemcpyDeviceToHost));
      if (std::memcmp(actual.data(), expected.data(), count * sizeof(float)) ||
          std::memcmp(sink.data(), reference.data() + kGuard + size_t(rounds - 1) * kRoundElements,
                      kRoundElements * sizeof(float))) {
        std::fprintf(stderr, "FAIL output B=%d rounds=%d amount=%d rotated=%d\n", BSteps, rounds, amount, rotated);
        std::exit(2);
      }
    }
  }
  std::printf("CHECK B=%d rounds=%d amounts=0,2,4,8 modes=2 CPU_FP64=PASS bitwise=PASS "
              "untouched=PASS guards=PASS distinct_values=%d max_abs=%.9g\n",
              BSteps, rounds, distinct, max_abs);
}

struct Samples { std::vector<double> clocks, event_us; };
template<int BSteps>
void benchmark(Buffers& d) {
  constexpr int rounds = 1024;
  std::array<Samples, 8> samples;
  for (int warm = 0; warm < 2; ++warm)
    for (int cell = 0; cell < 8; ++cell) launch<BSteps>(d, rounds, kAmounts[cell / 2], cell % 2);
  CUDA(cudaDeviceSynchronize());
  cudaEvent_t begin, end;
  CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
  for (int rep = 0; rep < kSamples; ++rep)
    for (int k = 0; k < 8; ++k) {
      const int cell = (rep * 3 + k * 5) % 8;
      CUDA(cudaEventRecord(begin));
      launch<BSteps>(d, rounds, kAmounts[cell / 2], cell % 2);
      CUDA(cudaEventRecord(end)); CUDA(cudaEventSynchronize(end));
      float ms;
      unsigned long long ticks;
      CUDA(cudaEventElapsedTime(&ms, begin, end));
      CUDA(cudaMemcpy(&ticks, d.cycles, sizeof(ticks), cudaMemcpyDeviceToHost));
      samples[cell].clocks.push_back(double(ticks) / rounds);
      samples[cell].event_us.push_back(double(ms) * 1000);
    }
  for (int cell = 0; cell < 8; ++cell) {
    auto s = samples[cell];
    const auto raw = s.clocks;
    std::sort(s.clocks.begin(), s.clocks.end());
    std::sort(s.event_us.begin(), s.event_us.end());
    std::printf("RESULT B=%d rounds=%d tiles=%d amount=%d mode=%s cycles_per_round=%.3f p10=%.3f p90=%.3f kernel_us=%.3f samples=[",
                BSteps, rounds, kTiles, kAmounts[cell / 2], cell % 2 ? "rotated" : "direct",
                s.clocks[kSamples / 2], s.clocks[kSamples / 10], s.clocks[kSamples * 9 / 10],
                s.event_us[kSamples / 2]);
    for (int j = 0; j < kSamples; ++j) std::printf("%s%.3f", j ? "," : "", raw[j]);
    std::puts("]");
  }
  CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
}

template<int BSteps>
void profile(Buffers& d) {
  for (int amount : kAmounts)
    for (bool rotated : {false, true}) {
      std::printf("PROFILE B=%d amount=%d mode=%s\n", BSteps, amount, rotated ? "rotated" : "direct");
      launch<BSteps>(d, 1024, amount, rotated);
      CUDA(cudaDeviceSynchronize());
    }
}

int main(int argc, char** argv) {
  const bool checks = argc == 2 && std::strcmp(argv[1], "--check") == 0;
  const bool fast = argc == 2 && std::strcmp(argv[1], "--check-fast") == 0;
  const bool profiling = argc == 2 && std::strcmp(argv[1], "--profile") == 0;
  if (argc > 2 || (argc == 2 && !checks && !fast && !profiling)) {
    std::fprintf(stderr, "Usage: %s [--check | --check-fast | --profile]\n", argv[0]); return 2;
  }
  cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("DEVICE %s sm_%d%d; one warp; 8 distinct 16x8 output tiles; output layout=[round,tile,lane,fragment]; unlocked clocks\n",
              prop.name, prop.major, prop.minor);
  Buffers d;
  if (profiling) { profile<1>(d); profile<4>(d); }
  else if (checks || fast) {
    for (int rounds : {1, 2, 17, 1024}) {
      if (fast && rounds == 1024) continue;
      check<1>(d, rounds); check<4>(d, rounds);
    }
  } else { benchmark<1>(d); benchmark<4>(d); }
}
