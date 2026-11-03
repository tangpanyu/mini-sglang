// Launch original and instruction-patched cubins through the CUDA Driver API.
// Arithmetic, output regions and clock64 timing are from mma_dynamic_stride_grouped.cu.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(2); } } while (0)
#define DRIVER(call) do { CUresult e = (call); if (e != CUDA_SUCCESS) { \
  const char* s = nullptr; cuGetErrorString(e, &s); \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, s ? s : "driver error"); std::exit(2); } } while (0)

constexpr int kTile = 128, kCopies = 16, kGuard = 32, kMaxRounds = 1024;
constexpr float kCanary = -123.0f;

struct Buffers {
  __half* input = nullptr;
  float *out = nullptr, *final_c = nullptr;
  unsigned long long* cycles = nullptr;
  std::vector<__half> host_input;
  uint32_t seed = 0x8a53c117u;
  Buffers() : host_input(768) {
    if (const char* value = std::getenv("SASS_INPUT_SEED")) seed = std::strtoul(value, nullptr, 0);
    uint32_t state = seed;
    for (auto& x : host_input) {
      state = state * 1664525u + 1013904223u;
      x = __float2half(float(int((state >> 16) % 15) - 7) / 64.0f);
    }
    if (const char* input_case = std::getenv("SASS_INPUT_CASE")) {
      if (std::strcmp(input_case, "exp_range") != 0) {
        std::fprintf(stderr, "Unknown SASS_INPUT_CASE: %s\n", input_case);
        std::exit(2);
      }
      // A alternates -88 and +88 across rows, exercising both sides of
      // __expf's range predicate while the final FP32 result remains finite.
      for (int row = 0; row < 16; ++row)
        for (int k = 0; k < 16; ++k)
          host_input[row * 16 + k] = __float2half(row % 2 ? -1.0f : 1.0f);
      for (int i = 256; i < 384; ++i) host_input[i] = __float2half(-5.5f);
    }
    CUDA(cudaMalloc(&input, host_input.size() * sizeof(__half)));
    CUDA(cudaMemcpy(input, host_input.data(), host_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out, (kMaxRounds * kCopies * kTile + 2 * kGuard) * sizeof(float)));
    CUDA(cudaMalloc(&final_c, kTile * sizeof(float)));
    CUDA(cudaMalloc(&cycles, sizeof(*cycles)));
  }
  ~Buffers() { cudaFree(input); cudaFree(out); cudaFree(final_c); cudaFree(cycles); }
};

struct Modules {
  CUmodule original = nullptr, pairs2 = nullptr, pairs3 = nullptr, extra = nullptr;
  CUfunction width = nullptr, direct = nullptr, rotated = nullptr;
  CUfunction patch2 = nullptr, patch3 = nullptr, extra_fn = nullptr, group16direct = nullptr, group16rotated = nullptr;
  explicit Modules(const char* dir) {
    DRIVER(cuInit(0));
    CUDA(cudaFree(nullptr));  // Make the runtime primary context current for the Driver API.
    std::string p(dir);
    DRIVER(cuModuleLoad(&original, (p + "/original.cubin").c_str()));
    DRIVER(cuModuleLoad(&pairs2, (p + "/pairs2.cubin").c_str()));
    // The extra candidate is opt-in; the launch directory chooses its cubin.
    if (std::getenv("SASS_PROBE_ENABLE3"))
      DRIVER(cuModuleLoad(&pairs3, (p + "/pairs3.cubin").c_str()));
    if (const char* extra_path = std::getenv("SASS_PROBE_EXTRA_CUBIN"))
      DRIVER(cuModuleLoad(&extra, extra_path));
    const char* wd = "_Z20mma_exp_store_volumeILi1ELb0ELi0EEvPK6__halfPfS3_Pyiiii";
    const char* dr = "_Z20mma_exp_store_volumeILi1ELb0ELi1EEvPK6__halfPfS3_Pyiiii";
    const char* rt = "_Z20mma_exp_store_volumeILi1ELb1ELi1EEvPK6__halfPfS3_Pyiiii";
    const char* gd = "_Z21mma_exp_store_groupedILi1ELb0ELi16EEvPK6__halfPfS3_Pyiiii";
    const char* gr = "_Z21mma_exp_store_groupedILi1ELb1ELi16EEvPK6__halfPfS3_Pyiiii";
    DRIVER(cuModuleGetFunction(&width, original, wd));
    DRIVER(cuModuleGetFunction(&direct, original, dr));
    DRIVER(cuModuleGetFunction(&rotated, original, rt));
    DRIVER(cuModuleGetFunction(&patch2, pairs2, rt));
    if (pairs3) DRIVER(cuModuleGetFunction(&patch3, pairs3, rt));
    if (extra) DRIVER(cuModuleGetFunction(&extra_fn, extra,
        std::getenv("SASS_PROBE_EXTRA_DIRECT") ? dr : rt));
    DRIVER(cuModuleGetFunction(&group16direct, original, gd));
    DRIVER(cuModuleGetFunction(&group16rotated, original, gr));
    for (auto f : {direct, rotated, patch2}) {
      int n = 0;
      DRIVER(cuFuncGetAttribute(&n, CU_FUNC_ATTRIBUTE_NUM_REGS, f));
      if (n != 40) { std::fprintf(stderr, "Unexpected register count: %d\n", n); std::exit(2); }
    }
  }
  ~Modules() { if (extra) cuModuleUnload(extra); if (pairs3) cuModuleUnload(pairs3); cuModuleUnload(pairs2); cuModuleUnload(original); }
};

void launch(CUfunction fn, Buffers& d, int rounds, int amount, int copy_stride) {
  float* dst = d.out + kGuard;
  int lane_stride = 4;
  void* args[] = {&d.input, &dst, &d.final_c, &d.cycles, &rounds, &amount, &lane_stride, &copy_stride};
  DRIVER(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
}

void check(const Modules& m, Buffers& d, bool lite) {
  int comparisons = 0;
  double maximum_error = 0;
  const double reference_rtol = std::getenv("SASS_INPUT_CASE") ? 2e-5 : 2e-6;
  const std::vector<int> rounds_list = std::getenv("SASS_PROBE_TAIL_CASES") ?
      std::vector<int>{1,2,3,4,5,6,7,8,9,15,16,17} :
      (lite ? std::vector<int>{1,2,17} : std::vector<int>{1,2,17,1024});
  const std::vector<int> amounts = lite ? std::vector<int>{0,1,16} :
      std::vector<int>{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
  for (int rounds : rounds_list) {
    launch(m.width, d, rounds, 4, 0);
    std::vector<float> ref(rounds * kTile), final(kTile);
    CUDA(cudaMemcpy(ref.data(), d.out + kGuard, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int lane = 0; lane < 32; ++lane) for (int v = 0; v < 4; ++v) {
      const int row = lane / 4 + (v / 2) * 8, col = (lane % 4) * 2 + v % 2;
      double a = 0, b = 0;
      for (int k = 0; k < 16; ++k) {
        a += double(__half2float(d.host_input[row * 16 + k])) * __half2float(d.host_input[256 + k * 8 + col]);
        b += double(__half2float(d.host_input[384 + row * 16 + k])) * __half2float(d.host_input[640 + k * 8 + col]);
      }
      for (int r = 0; r < rounds; ++r) {
        double expected = std::exp(a + double(r) / 4096) + b + double(r) / 8192;
        double err = std::abs(double(ref[r * kTile + lane * 4 + v]) - expected);
        maximum_error = std::max(maximum_error, err);
        if (!std::isfinite(ref[r * kTile + lane * 4 + v]) || err > 2e-6 + reference_rtol * std::abs(expected)) {
          std::fprintf(stderr, "CPU reference FAIL rounds=%d r=%d lane=%d value=%d got=%.9g expected=%.9g error=%.9g\n",
                       rounds, r, lane, v, ref[r * kTile + lane * 4 + v], expected, err);
          std::exit(2);
        }
      }
    }
    const int count = rounds * kCopies * kTile + 2 * kGuard;
    std::vector<float> blank(count, kCanary), expected(count), actual(count);
    for (int stride : {0,kTile}) for (int amount : amounts) {
      expected = blank;
      for (int r = 0; r < rounds; ++r) for (int copy = 0; copy < amount; ++copy)
        std::copy_n(ref.data() + r * kTile, kTile, expected.data() + kGuard + r * kCopies * kTile + copy * stride);
      int mode_index = 0;
      for (CUfunction fn : {m.rotated,m.patch2,m.patch3,m.extra_fn}) {
        if (!fn) continue;
        if (std::getenv("SASS_PROBE_TRACE")) {
          std::fprintf(stderr, "CASE rounds=%d amount=%d stride=%d mode=%d\n", rounds, amount, stride, mode_index);
          std::fflush(stderr);
        }
        CUDA(cudaMemcpy(d.out, blank.data(), count * sizeof(float), cudaMemcpyHostToDevice));
        launch(fn, d, rounds, amount, stride);
        CUDA(cudaMemcpy(actual.data(), d.out, count * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(final.data(), d.final_c, kTile * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(actual.data(), expected.data(), count * sizeof(float)) ||
            std::memcmp(final.data(), ref.data() + (rounds - 1) * kTile, kTile * sizeof(float))) {
          std::fprintf(stderr, "FAIL rounds=%d amount=%d stride=%d fn=%p\n", rounds, amount, stride, (void*)fn);
          for (int i = 0, printed = 0; i < count && printed < 8; ++i) {
            if (std::memcmp(&actual[i], &expected[i], sizeof(float))) {
              std::fprintf(stderr, "  out[%d] actual=%.9g expected=%.9g\n", i, actual[i], expected[i]);
              ++printed;
            }
          }
          for (int i = 0, printed = 0; i < kTile && printed < 8; ++i) {
            float want = ref[(rounds - 1) * kTile + i];
            if (std::memcmp(&final[i], &want, sizeof(float))) {
              std::fprintf(stderr, "  final[%d] actual=%.9g expected=%.9g\n", i, final[i], want);
              ++printed;
            }
          }
          std::exit(2);
        }
        ++comparisons;
        ++mode_index;
      }
    }
  }
  std::printf("CHECK %s seed=%u comparisons=%d output=PASS guards=PASS cpu_fp64=PASS max_abs=%.9g cpu_rtol=%.1g\n",
              lite ? "lite" : "all", d.seed, comparisons, maximum_error, reference_rtol);
}

struct Cell { const char* mode; CUfunction fn; int stride; };
std::vector<Cell> cells(const Modules& m) {
  std::vector<Cell> result;
  for (int stride : {0,kTile}) {
    result.push_back({"direct",m.direct,stride});
    result.push_back({"rotated",m.rotated,stride});
    result.push_back({"sass2",m.patch2,stride});
    if (m.patch3) {
      const char* name = std::getenv("SASS_PROBE_VARIANT_NAME");
      result.push_back({name ? name : "sass3",m.patch3,stride});
    }
    if (m.extra_fn) {
      const char* name = std::getenv("SASS_PROBE_EXTRA_NAME");
      result.push_back({name ? name : "extra",m.extra_fn,stride});
    }
    result.push_back({"group16_direct",m.group16direct,stride});
    result.push_back({"group16_rotated",m.group16rotated,stride});
  }
  return result;
}

void benchmark(const Modules& m, Buffers& d) {
  constexpr int rounds = 1024, samples = 51;
  const auto v = cells(m);
  std::vector<std::vector<double>> ticks(v.size());
  for (int warm = 0; warm < 8; ++warm) for (const auto& c : v) launch(c.fn, d, rounds, 16, c.stride);
  CUDA(cudaDeviceSynchronize());
  for (int sample = 0; sample < samples; ++sample) for (int j = 0; j < int(v.size()); ++j) {
    const int idx = (sample * 5 + j * 11) % int(v.size()); // 11 is coprime with 10, 12, and 14.
    launch(v[idx].fn, d, rounds, 16, v[idx].stride);
    unsigned long long cycle_count;
    CUDA(cudaMemcpy(&cycle_count, d.cycles, sizeof(cycle_count), cudaMemcpyDeviceToHost));
    ticks[idx].push_back(double(cycle_count) / rounds);
  }
  for (size_t i = 0; i < v.size(); ++i) {
    auto sorted = ticks[i]; std::sort(sorted.begin(), sorted.end());
    std::printf("RESULT B=1 rounds=%d amount=16 stride=%d mode=%s cycles_per_round=%.3f p10=%.3f p90=%.3f samples=[",
                rounds, v[i].stride, v[i].mode, sorted[samples / 2], sorted[samples / 10], sorted[samples * 9 / 10]);
    for (int j = 0; j < samples; ++j) std::printf("%s%.3f", j ? "," : "", ticks[i][j]);
    std::puts("]");
  }
}

void profile(const Modules& m, Buffers& d) {
  for (const auto& c : cells(m)) {
    std::printf("PROFILE B=1 rounds=1024 amount=16 stride=%d mode=%s\n", c.stride, c.mode);
    std::fflush(stdout);
    launch(c.fn, d, 1024, 16, c.stride);
    CUDA(cudaDeviceSynchronize());
  }
}

int main(int argc, char** argv) {
  if (argc != 3) { std::fprintf(stderr, "Usage: %s cubin_directory --check-lite|--check|--bench|--profile|--smoke3\n", argv[0]); return 2; }
  Modules m(argv[1]);
  Buffers d;
  if (!std::strcmp(argv[2], "--check-lite")) check(m, d, true);
  else if (!std::strcmp(argv[2], "--check")) check(m, d, false);
  else if (!std::strcmp(argv[2], "--smoke3")) {
    if (!m.patch3) { std::fprintf(stderr, "Set SASS_PROBE_ENABLE3=1 for this diagnostic.\n"); return 2; }
    launch(m.patch3, d, 2, 0, kTile);  // all repeated stores predicated off
    CUDA(cudaDeviceSynchronize());
    std::puts("SMOKE3 executed (not a correctness test)");
  }
  else if (!std::strcmp(argv[2], "--dump3")) {
    if (!m.patch3) { std::fprintf(stderr, "Set SASS_PROBE_ENABLE3=1 for this diagnostic.\n"); return 2; }
    launch(m.patch3, d, 2, 0, kTile);
    std::vector<float> values(kTile);
    CUDA(cudaMemcpy(values.data(), d.final_c, kTile * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 16; ++i) std::printf("final[%d]=%.9g\n", i, values[i]);
  }
  else if (!std::strcmp(argv[2], "--bench")) benchmark(m, d);
  else if (!std::strcmp(argv[2], "--profile")) profile(m, d);
  else { std::fprintf(stderr, "Unknown mode: %s\n", argv[2]); return 2; }
}
