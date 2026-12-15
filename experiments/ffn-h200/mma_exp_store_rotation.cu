// sm_86: compare direct compute/store with a peeled first compute and final store.
// nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 -Xptxas=-v mma_exp_store_rotation.cu -o probe
// ./probe [--check | --profile | --dependency]
// MMA register mapping follows NVIDIA PTX ISA, m16n8k16 floating-point fragments.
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

constexpr int kTile = 128;  // One warp computes a 16 x 8 output tile.
constexpr int kGuard = 32;
constexpr int kSamples = 31;
constexpr const char* kSchedule[] = {"direct", "rotated", "gate_raw_a", "gate_exp_a"};

struct Operands { uint32_t x[4], w[2]; };
struct Result { float v[4]; };

__device__ __forceinline__ uint32_t pack(__half lo, __half hi) {
  return uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
}

__device__ __forceinline__ Operands load_operands(const __half* x, const __half* w) {
  const int group = threadIdx.x / 4, pair = 2 * (threadIdx.x % 4);
  Operands p;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = group + (i % 2) * 8, col = pair + (i / 2) * 8;
    p.x[i] = pack(x[row * 16 + col], x[row * 16 + col + 1]);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = pair + i * 8, col = group;
    p.w[i] = pack(w[row * 8 + col], w[(row + 1) * 8 + col]);
  }
  return p;
}

__device__ __forceinline__ void mma(Result& acc, const Operands& p) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(acc.v[0]), "+f"(acc.v[1]), "+f"(acc.v[2]), "+f"(acc.v[3])
      : "r"(p.x[0]), "r"(p.x[1]), "r"(p.x[2]), "r"(p.x[3]), "r"(p.w[0]), "r"(p.w[1]));
}

template <int BSteps, int Gate = 0>
__device__ __forceinline__ Result compute_c(const Operands& pa, const Operands& pb,
                                           int round, float runtime_zero) {
  const float seed_a = float(round) * 0x1p-12f;
  Result a{{seed_a, seed_a, seed_a, seed_a}};
  mma(a, pa);                              // Compute A with one Tensor Core MMA.
  const Result raw_a = a;
#pragma unroll
  for (int i = 0; i < 4; ++i) a.v[i] = __expf(a.v[i]);

  float seed_b = float(round) * 0x1p-13f;
  if constexpr (Gate != 0) {
    // Diagnostic only: both controls add the same four FFMAs. The zero is a
    // runtime kernel argument, so ptxas must retain the dependency. Gate 1
    // depends on A before exp; gate 2 depends on all four completed exp values.
#pragma unroll
    for (int i = 0; i < 4; ++i)
      seed_b = __fmaf_rn(Gate == 1 ? raw_a.v[i] : a.v[i], runtime_zero, seed_b);
  }
  Result b{{seed_b, seed_b, seed_b, seed_b}};
#pragma unroll
  for (int j = 0; j < BSteps; ++j) mma(b, pb);  // Independent B MMA chain.
  Result c;
#pragma unroll
  for (int i = 0; i < 4; ++i) c.v[i] = __fadd_rn(a.v[i], b.v[i]);
  return c;
}

__device__ __forceinline__ void store_c(float* out, int round, const Result& c) {
  // Output layout is [round, lane, fragment_element], not row-major tile order.
  float* dst = out + round * kTile + threadIdx.x * 4;
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(dst), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]) : "memory");
}

template <int BSteps, bool Rotated, int Gate = 0>
__global__ void mma_exp_store_rotation(const __half* inputs, float* out,
                                        unsigned long long* cycles, int rounds, float runtime_zero) {
  const auto begin = clock64();
  const auto pa = load_operands(inputs, inputs + 256);
  const auto pb = load_operands(inputs + 384, inputs + 640);
  if constexpr (!Rotated) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      const Result c = compute_c<BSteps, Gate>(pa, pb, r, runtime_zero);
      store_c(out, r, c);
    }
  } else {
    Result pending = compute_c<BSteps, Gate>(pa, pb, 0, runtime_zero);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      store_c(out, r - 1, pending);         // Store the previous result first.
      pending = compute_c<BSteps, Gate>(pa, pb, r, runtime_zero);
    }
    store_c(out, rounds - 1, pending);      // Exactly one final store, no lost tile.
  }
  asm volatile("membar.gl;" ::: "memory"); // Common tail, no per-round fence.
  const auto end = clock64();
  if (threadIdx.x == 0) *cycles = end - begin;
}

struct Buffers {
  __half* input;
  float* out;
  unsigned long long* cycles;
  std::vector<__half> host_input;
  explicit Buffers() : host_input(768) {
    // Reproducible nonuniform dyadic inputs; all dot-products are exact here.
    uint32_t state = 0x8a53c117;
    for (auto& x : host_input) {
      state = state * 1664525u + 1013904223u;
      x = __float2half(float(int((state >> 16) % 15) - 7) / 64.0f);
    }
    CUDA(cudaMalloc(&input, host_input.size() * sizeof(__half)));
    CUDA(cudaMemcpy(input, host_input.data(), host_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out, (1024 * kTile + 2 * kGuard) * sizeof(float)));
    CUDA(cudaMalloc(&cycles, sizeof(*cycles)));
  }
  ~Buffers() { cudaFree(input); cudaFree(out); cudaFree(cycles); }
};

template <int BSteps>
void launch(int schedule, Buffers& d, int rounds) {
  if (schedule == 0)
    mma_exp_store_rotation<BSteps, false><<<1, 32>>>(d.input, d.out + kGuard, d.cycles, rounds, 0.0f);
  else if (schedule == 1)
    mma_exp_store_rotation<BSteps, true><<<1, 32>>>(d.input, d.out + kGuard, d.cycles, rounds, 0.0f);
  else if (schedule == 2)
    mma_exp_store_rotation<BSteps, false, 1><<<1, 32>>>(d.input, d.out + kGuard, d.cycles, rounds, 0.0f);
  else
    mma_exp_store_rotation<BSteps, false, 2><<<1, 32>>>(d.input, d.out + kGuard, d.cycles, rounds, 0.0f);
  CUDA(cudaGetLastError());
}

template <int BSteps>
void check(Buffers& d, int rounds) {
  const int count = rounds * kTile + 2 * kGuard;
  std::vector<float> host(count, -123.0f), direct;
  std::array<double, kTile> dot_a{}, dot_b{};
  for (int row = 0; row < 16; ++row)
    for (int col = 0; col < 8; ++col)
      for (int k = 0; k < 16; ++k) {
        dot_a[row * 8 + col] += double(__half2float(d.host_input[row * 16 + k])) * __half2float(d.host_input[256 + k * 8 + col]);
        dot_b[row * 8 + col] += double(__half2float(d.host_input[384 + row * 16 + k])) * __half2float(d.host_input[640 + k * 8 + col]);
      }
  double max_abs = 0;
  for (int schedule = 0; schedule < 4; ++schedule) {
    std::fill(host.begin(), host.end(), -123.0f);
    CUDA(cudaMemcpy(d.out, host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    launch<BSteps>(schedule, d, rounds);
    CUDA(cudaMemcpy(host.data(), d.out, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < kGuard; ++i)
      if (host[i] != -123.0f || host[count - 1 - i] != -123.0f) {
        std::fprintf(stderr, "FAIL: output guard\n"); std::exit(2);
      }
    for (int r = 0; r < rounds; ++r)
      for (int lane = 0; lane < 32; ++lane)
        for (int v = 0; v < 4; ++v) {
          const int row = lane / 4 + (v / 2) * 8, col = (lane % 4) * 2 + v % 2;
          const int i = row * 8 + col;
          const double ref = std::exp(dot_a[i] + double(r) / 4096) + BSteps * dot_b[i] + double(r) / 8192;
          const float actual = host[kGuard + r * kTile + lane * 4 + v];
          const double err = std::abs(actual - ref);
          max_abs = std::max(max_abs, err);
          if (!std::isfinite(actual) || err > 2e-6 + 2e-6 * std::abs(ref)) {
            std::fprintf(stderr, "FAIL B=%d rounds=%d mode=%s r=%d lane=%d v=%d got=%.9g ref=%.12g\n",
                         BSteps, rounds, kSchedule[schedule], r, lane, v, actual, ref);
            std::exit(2);
          }
        }
    if (schedule == 0) direct = host;
    else if (std::memcmp(direct.data(), host.data(), count * sizeof(float))) {
      std::fprintf(stderr, "FAIL: schedules differ bitwise\n"); std::exit(2);
    }
  }
  std::printf("CHECK B=%d rounds=%d bitwise_four_modes=PASS cpu_fp64=PASS canaries=PASS max_abs=%.9g\n",
              BSteps, rounds, max_abs);
}

template <int BSteps>
void benchmark(Buffers& d, int rounds, bool dependency = false) {
  check<BSteps>(d, rounds);
  const int first = dependency ? 2 : 0;
  for (int j = 0; j < 12; ++j) launch<BSteps>(first + j % 2, d, rounds);
  CUDA(cudaDeviceSynchronize());
  std::array<std::vector<double>, 2> clocks, events;
  cudaEvent_t begin, end;
  CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
  for (int rep = 0; rep < kSamples; ++rep)
    for (int k = 0; k < 2; ++k) {
      const int schedule = (rep + k) % 2;
      CUDA(cudaEventRecord(begin));
      launch<BSteps>(first + schedule, d, rounds);
      CUDA(cudaEventRecord(end));
      CUDA(cudaEventSynchronize(end));
      float ms;
      unsigned long long ticks;
      CUDA(cudaEventElapsedTime(&ms, begin, end));
      CUDA(cudaMemcpy(&ticks, d.cycles, sizeof(ticks), cudaMemcpyDeviceToHost));
      clocks[schedule].push_back(double(ticks) / rounds);
      events[schedule].push_back(double(ms) * 1000);
    }
  for (int s = 0; s < 2; ++s) {
    const auto raw = clocks[s];
    std::sort(clocks[s].begin(), clocks[s].end());
    std::sort(events[s].begin(), events[s].end());
    std::printf("RESULT B=%d rounds=%d mode=%s cycles_per_round=%.3f p10=%.3f p90=%.3f kernel_us=%.3f samples=[",
                BSteps, rounds, kSchedule[first + s], clocks[s][kSamples / 2], clocks[s][kSamples / 10],
                clocks[s][kSamples * 9 / 10], events[s][kSamples / 2]);
    for (int i = 0; i < kSamples; ++i) std::printf("%s%.3f", i ? "," : "", raw[i]);
    std::puts("]");
  }
  const double direct = clocks[0][kSamples / 2], rotated = clocks[1][kSamples / 2];
  if (dependency)
    std::printf("DEPENDENCY B=%d rounds=%d exp_gate_extra_cycles=%.3f overhead_pct=%.3f\n",
                BSteps, rounds, rotated - direct, 100 * (rotated - direct) / direct);
  else
    std::printf("COMPARE B=%d rounds=%d rotated_saved_cycles=%.3f reduction_pct=%.3f\n",
                BSteps, rounds, direct - rotated, 100 * (direct - rotated) / direct);
  CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
}

int main(int argc, char** argv) {
  const bool profile = argc == 2 && std::strcmp(argv[1], "--profile") == 0;
  const bool checks = argc == 2 && std::strcmp(argv[1], "--check") == 0;
  const bool dependency = argc == 2 && std::strcmp(argv[1], "--dependency") == 0;
  if (argc > 2 || (argc == 2 && !profile && !checks && !dependency)) {
    std::fprintf(stderr, "Usage: %s [--check | --profile | --dependency]\n", argv[0]); return 2;
  }
  cudaDeviceProp prop{};
  CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("DEVICE %s sm_%d%d; one warp; FP16 m16n8k16, FP32 accumulation, __expf; unlocked clocks; mode=%s\n",
              prop.name, prop.major, prop.minor, profile ? "profile" : checks ? "check" : dependency ? "dependency" : "benchmark");
  Buffers d;
  if (profile) {
    for (int s = 0; s < 4; ++s) launch<1>(s, d, 1024);
    for (int s = 0; s < 4; ++s) launch<64>(s, d, 1024);
    CUDA(cudaDeviceSynchronize());
  } else if (checks) {
    for (int r : {1, 2, 17, 100, 1024}) {
      check<1>(d, r); check<4>(d, r); check<16>(d, r); check<64>(d, r); check<256>(d, r);
    }
  } else {
    for (int r : {100, 1024}) {
      benchmark<1>(d, r, dependency); benchmark<4>(d, r, dependency); benchmark<16>(d, r, dependency);
      benchmark<64>(d, r, dependency); benchmark<256>(d, r, dependency);
    }
  }
}
