// RTX 3070: 1..8 distinct MMA output fragments, direct vs rotated writeback.
// Each output fragment is four FP32 values per thread / one STG.E.128.
// Different fragments use different FP16 input matrices and output addresses.
// A runtime flag controls real stores without removing MMA/exp/FADD work.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA(call) do { auto err = (call); if (err != cudaSuccess) { \
  std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
  std::exit(1); } } while (0)

constexpr int kMaxFragments = 8;
constexpr int kTile = 128;        // 32 threads * 4 FP32 values
constexpr int kInputPerFragment = 768;
constexpr int kRounds = 1024;
constexpr int kGuard = 32;
constexpr float kCanary = -123.0f;

struct Operands { uint32_t x[4], w[2]; };
struct Result { float v[4]; };
template<int N> struct ResultGroup { Result tile[N]; };

__device__ __forceinline__ uint32_t pack(__half lo, __half hi) {
  return uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
}

// Same m16n8k16 FP16 operand mapping as mma_exp_store_volume.cu.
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

__device__ __forceinline__ void mma(Result& a, const Operands& p) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(a.v[0]), "+f"(a.v[1]), "+f"(a.v[2]), "+f"(a.v[3])
      : "r"(p.x[0]), "r"(p.x[1]), "r"(p.x[2]), "r"(p.x[3]),
        "r"(p.w[0]), "r"(p.w[1]));
}

template<int N, int BSteps>
__device__ __forceinline__ ResultGroup<N> compute_group(
    const Operands (&pa)[N], const Operands (&pb)[N], int round) {
  ResultGroup<N> result;
  const float sa = float(round) * 0x1p-12f, sb = float(round) * 0x1p-13f;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    Result a{{sa,sa,sa,sa}}, b{{sb,sb,sb,sb}};
    mma(a, pa[k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) a.v[i] = __expf(a.v[i]);
#pragma unroll
    for (int j = 0; j < BSteps; ++j) mma(b, pb[k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) result.tile[k].v[i] = __fadd_rn(a.v[i], b.v[i]);
  }
  return result;
}

__device__ __forceinline__ void store_if(float* dst, const Result& c, int enabled) {
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %5, 0;\n"
      "@p st.global.v4.f32 [%0], {%1,%2,%3,%4}; }"
      :: "l"(dst), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
         "r"(enabled) : "memory");
}

__device__ __forceinline__ void store_final(float* dst, const Result& c) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
      :: "l"(dst), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3])
      : "memory");
}

template<int N>
__device__ __forceinline__ void store_group(
    float* out, int round, const ResultGroup<N>& c, int enabled) {
#pragma unroll
  for (int k = 0; k < N; ++k) {
    float* dst = out + (round * N + k) * kTile + threadIdx.x * 4;
    store_if(dst, c.tile[k], enabled);
  }
}

// Same eight computed fragments in every run.  Runtime predication chooses
// the first 0..8 distinct fragments to store; disabled stores still consume
// their C operands so ptxas cannot discard the arithmetic.
__device__ __forceinline__ void store_if_selected(
    float* dst, const Result& c, int tile, int selected) {
  asm volatile("{ .reg .pred p; setp.lt.u32 p, %5, %6;\n"
      "@p st.global.v4.f32 [%0], {%1,%2,%3,%4}; }"
      :: "l"(dst), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
         "r"(tile), "r"(selected) : "memory");
}

template<int N>
__device__ __forceinline__ void store_selected(
    float* out, int round, const ResultGroup<N>& c, int selected) {
#pragma unroll
  for (int k = 0; k < N; ++k) {
    float* dst = out + (round * N + k) * kTile + threadIdx.x * 4;
    store_if_selected(dst, c.tile[k], k, selected);
  }
}

template<int N, int BSteps, bool Rotated>
__global__ void small_store(const __half* inputs, float* out, float* final_c,
                            unsigned long long* cycles, int rounds, int enabled) {
  Operands pa[N], pb[N];
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const __half* in = inputs + k * kInputPerFragment;
    pa[k] = load_operands(in, in + 256);
    pb[k] = load_operands(in + 384, in + 640);
  }

  const auto begin = clock64();
  ResultGroup<N> pending;
  if constexpr (!Rotated) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      pending = compute_group<N,BSteps>(pa, pb, r);
      store_group<N>(out, r, pending, enabled);
    }
  } else {
    pending = compute_group<N,BSteps>(pa, pb, 0);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      store_group<N>(out, r - 1, pending, enabled);
      pending = compute_group<N,BSteps>(pa, pb, r);
    }
    store_group<N>(out, rounds - 1, pending, enabled);
  }
  asm volatile("membar.gl;" ::: "memory");
  const auto end = clock64();
  if (threadIdx.x == 0) *cycles = end - begin;
  // Outside the timed region: preserve all fragments even when stores are off.
#pragma unroll
  for (int k = 0; k < N; ++k) store_final(final_c + k * kTile + threadIdx.x * 4, pending.tile[k]);
}

template<int BSteps, bool Rotated>
__global__ void fixed_eight_store(const __half* inputs, float* out, float* final_c,
                                  unsigned long long* cycles, int rounds, int selected) {
  constexpr int N = 8;
  Operands pa[N], pb[N];
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const __half* in = inputs + k * kInputPerFragment;
    pa[k] = load_operands(in, in + 256);
    pb[k] = load_operands(in + 384, in + 640);
  }
  const auto begin = clock64();
  ResultGroup<N> pending;
  if constexpr (!Rotated) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      pending = compute_group<N,BSteps>(pa, pb, r);
      store_selected<N>(out, r, pending, selected);
    }
  } else {
    pending = compute_group<N,BSteps>(pa, pb, 0);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      store_selected<N>(out, r - 1, pending, selected);
      pending = compute_group<N,BSteps>(pa, pb, r);
    }
    store_selected<N>(out, rounds - 1, pending, selected);
  }
  asm volatile("membar.gl;" ::: "memory");
  const auto end = clock64();
  if (threadIdx.x == 0) *cycles = end - begin;
#pragma unroll
  for (int k = 0; k < N; ++k) store_final(final_c + k * kTile + threadIdx.x * 4, pending.tile[k]);
}

struct Buffers {
  __half* input;
  float *out, *final_c;
  unsigned long long* cycles;
  std::vector<__half> host_input;
  Buffers() : host_input(kMaxFragments * kInputPerFragment) {
    const char* seed = std::getenv("SMALL_STORE_SEED");
    uint32_t state = seed ? uint32_t(std::strtoul(seed, nullptr, 0)) : 0x8a53c117u;
    for (auto& x : host_input) {
      state = state * 1664525u + 1013904223u;
      x = __float2half(float(int((state >> 16) % 15) - 7) / 64.0f);
    }
    CUDA(cudaMalloc(&input, host_input.size() * sizeof(__half)));
    CUDA(cudaMemcpy(input, host_input.data(), host_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out, (kRounds * kMaxFragments * kTile + 2 * kGuard) * sizeof(float)));
    CUDA(cudaMalloc(&final_c, kMaxFragments * kTile * sizeof(float)));
    CUDA(cudaMalloc(&cycles, sizeof(*cycles)));
  }
  ~Buffers() { cudaFree(input); cudaFree(out); cudaFree(final_c); cudaFree(cycles); }
};

template<int N, int BSteps>
void launch_one(Buffers& d, int rounds, int enabled, bool rotated) {
  if (rotated) small_store<N,BSteps,true><<<1,32>>>(d.input,d.out+kGuard,d.final_c,d.cycles,rounds,enabled);
  else small_store<N,BSteps,false><<<1,32>>>(d.input,d.out+kGuard,d.final_c,d.cycles,rounds,enabled);
  CUDA(cudaGetLastError());
}

template<int BSteps>
void launch_count(Buffers& d, int n, int rounds, int enabled, bool rotated) {
  switch (n) {
    case 1: launch_one<1,BSteps>(d,rounds,enabled,rotated); break;
    case 2: launch_one<2,BSteps>(d,rounds,enabled,rotated); break;
    case 3: launch_one<3,BSteps>(d,rounds,enabled,rotated); break;
    case 4: launch_one<4,BSteps>(d,rounds,enabled,rotated); break;
    case 5: launch_one<5,BSteps>(d,rounds,enabled,rotated); break;
    case 6: launch_one<6,BSteps>(d,rounds,enabled,rotated); break;
    case 7: launch_one<7,BSteps>(d,rounds,enabled,rotated); break;
    case 8: launch_one<8,BSteps>(d,rounds,enabled,rotated); break;
    default: std::fprintf(stderr,"invalid fragment count %d\n",n); std::exit(2);
  }
}

void launch(Buffers& d, int b, int n, int rounds, int enabled, bool rotated) {
  if (b==1) launch_count<1>(d,n,rounds,enabled,rotated);
  else if (b==8) launch_count<8>(d,n,rounds,enabled,rotated);
  else { std::fprintf(stderr,"invalid B steps %d\n",b); std::exit(2); }
}

template<int BSteps>
void launch_fixed_one(Buffers& d, int rounds, int selected, bool rotated) {
  if (rotated) fixed_eight_store<BSteps,true><<<1,32>>>(d.input,d.out+kGuard,d.final_c,d.cycles,rounds,selected);
  else fixed_eight_store<BSteps,false><<<1,32>>>(d.input,d.out+kGuard,d.final_c,d.cycles,rounds,selected);
  CUDA(cudaGetLastError());
}

void launch_fixed(Buffers& d, int b, int rounds, int selected, bool rotated) {
  if (b==1) launch_fixed_one<1>(d,rounds,selected,rotated);
  else if (b==8) launch_fixed_one<8>(d,rounds,selected,rotated);
  else { std::fprintf(stderr,"invalid B steps %d\n",b); std::exit(2); }
}

// Check every output against an independent CPU FP64 reference.  Additionally
// compare both variants bitwise, test the disabled-store case and guards, and
// verify the fragments really differ from one another.
void check_case(Buffers& d, int b, int n, int rounds) {
  const size_t count = size_t(rounds) * n * kTile;
  std::vector<float> blank(count + 2*kGuard, kCanary), actual(blank.size()), direct;
  std::vector<float> final(n*kTile), expected_final(n*kTile);
  double max_abs=0;
  for (bool rotated : {false,true}) for (int enabled : {1,0}) {
    CUDA(cudaMemcpy(d.out,blank.data(),blank.size()*sizeof(float),cudaMemcpyHostToDevice));
    launch(d,b,n,rounds,enabled,rotated);
    CUDA(cudaMemcpy(actual.data(),d.out,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(final.data(),d.final_c,final.size()*sizeof(float),cudaMemcpyDeviceToHost));
    if (enabled && !rotated) {
      direct=actual;
      for (int k=0;k<n;++k) for (int lane=0;lane<32;++lane) for (int v=0;v<4;++v) {
        const int row=lane/4+(v/2)*8, col=(lane%4)*2+v%2;
        const __half* in=d.host_input.data()+k*kInputPerFragment;
        double a=0, bv=0;
        for (int t=0;t<16;++t) {
          a += double(__half2float(in[row*16+t])) * __half2float(in[256+t*8+col]);
          bv += double(__half2float(in[384+row*16+t])) * __half2float(in[640+t*8+col]);
        }
        for (int r=0;r<rounds;++r) {
          const double expected=std::exp(a+double(r)/4096)+b*bv+double(r)/8192;
          const float got=actual[kGuard+(r*n+k)*kTile+lane*4+v];
          const double err=std::abs(double(got)-expected);
          max_abs=std::max(max_abs,err);
          if (!std::isfinite(got) || err>2e-6+2e-6*std::abs(expected)) {
            std::fprintf(stderr,"FAIL CPU B=%d n=%d rounds=%d tile=%d lane=%d v=%d r=%d got=%g expected=%g\n",
                         b,n,rounds,k,lane,v,r,double(got),expected); std::exit(2);
          }
        }
      }
      for (int k=1;k<n;++k) for (int j=0;j<k;++j) {
        if (!std::memcmp(actual.data()+kGuard+j*kTile,actual.data()+kGuard+k*kTile,kTile*sizeof(float))) {
          std::fprintf(stderr,"FAIL duplicate tile B=%d n=%d tiles=%d,%d\n",b,n,j,k); std::exit(2);
        }
      }
      std::copy(actual.begin()+kGuard+(rounds-1)*n*kTile,
                actual.begin()+kGuard+rounds*n*kTile,expected_final.begin());
      for (int i=0;i<kGuard;++i) {
        if (actual[i]!=kCanary || actual[kGuard+count+i]!=kCanary) {
          std::fprintf(stderr,"FAIL guards B=%d n=%d rounds=%d\n",b,n,rounds); std::exit(2);
        }
      }
    } else if (enabled) {
      if (std::memcmp(actual.data(),direct.data(),actual.size()*sizeof(float))) {
        std::fprintf(stderr,"FAIL bitwise B=%d n=%d rounds=%d\n",b,n,rounds); std::exit(2);
      }
    } else if (std::memcmp(actual.data(),blank.data(),actual.size()*sizeof(float))) {
      std::fprintf(stderr,"FAIL disabled store B=%d n=%d rounds=%d rotated=%d\n",b,n,rounds,rotated); std::exit(2);
    }
    if (std::memcmp(final.data(),expected_final.data(),final.size()*sizeof(float))) {
      std::fprintf(stderr,"FAIL final C B=%d n=%d rounds=%d enabled=%d rotated=%d\n",b,n,rounds,enabled,rotated); std::exit(2);
    }
  }
  std::printf("CHECK B=%d n=%d rounds=%d variants=4 cpu_fp64=PASS bitwise=PASS distinct=PASS guards=PASS max_abs=%.9g\n",
              b,n,rounds,max_abs);
}

void check_fixed(Buffers& d, int b, int rounds) {
  constexpr int N=8;
  const size_t count=size_t(rounds)*N*kTile;
  std::vector<float> blank(count+2*kGuard,kCanary), ref(blank.size()), expected(blank.size()), actual(blank.size());
  std::vector<float> final(N*kTile), final_ref(N*kTile);
  // The full-output small_store<N=8> variant is checked against CPU FP64 by
  // --check; use it as a per-element bitwise reference for every partial run.
  CUDA(cudaMemcpy(d.out,blank.data(),blank.size()*sizeof(float),cudaMemcpyHostToDevice));
  launch(d,b,N,rounds,1,false);
  CUDA(cudaMemcpy(ref.data(),d.out,ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(final_ref.data(),d.final_c,final_ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
  for (int selected=0;selected<=N;++selected) for (bool rotated : {false,true}) {
    expected=blank;
    for (int r=0;r<rounds;++r) for (int k=0;k<selected;++k) {
      const size_t offset=kGuard+(r*N+k)*kTile;
      std::copy_n(ref.begin()+offset,kTile,expected.begin()+offset);
    }
    CUDA(cudaMemcpy(d.out,blank.data(),blank.size()*sizeof(float),cudaMemcpyHostToDevice));
    launch_fixed(d,b,rounds,selected,rotated);
    CUDA(cudaMemcpy(actual.data(),d.out,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(final.data(),d.final_c,final.size()*sizeof(float),cudaMemcpyDeviceToHost));
    if (std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float)) ||
        std::memcmp(final.data(),final_ref.data(),final.size()*sizeof(float))) {
      std::fprintf(stderr,"FAIL fixed B=%d rounds=%d stores=%d rotated=%d\n",b,rounds,selected,rotated); std::exit(2);
    }
  }
  std::printf("CHECK_FIXED B=%d rounds=%d comparisons=18 ref=PASS disabled=PASS guards=PASS final=PASS\n",b,rounds);
}

struct Cell { int b,n,enabled; bool rotated; };
std::vector<Cell> cells() {
  std::vector<Cell> v;
  for (int b : {1,8}) for (int n=1;n<=8;++n)
    for (int enabled : {0,1}) for (bool rotated : {false,true})
      v.push_back({b,n,enabled,rotated});
  return v;
}

void benchmark(Buffers& d) {
  constexpr int samples=31;
  const auto v=cells();
  std::vector<std::vector<double>> ticks(v.size());
  for (int warm=0;warm<6;++warm) for (const auto& c:v) launch(d,c.b,c.n,kRounds,c.enabled,c.rotated);
  CUDA(cudaDeviceSynchronize());
  for (int sample=0;sample<samples;++sample) for (int j=0;j<int(v.size());++j) {
    const int idx=(sample*7+j*21)%int(v.size());
    const auto c=v[idx];
    launch(d,c.b,c.n,kRounds,c.enabled,c.rotated);
    unsigned long long elapsed;
    CUDA(cudaMemcpy(&elapsed,d.cycles,sizeof(elapsed),cudaMemcpyDeviceToHost));
    ticks[idx].push_back(double(elapsed)/kRounds);
  }
  for (size_t i=0;i<v.size();++i) {
    auto sorted=ticks[i]; std::sort(sorted.begin(),sorted.end());
    const auto c=v[i];
    std::printf("RESULT B=%d stores=%d enabled=%d mode=%s rounds=%d cycles_per_round=%.3f p10=%.3f p90=%.3f samples=[",
                c.b,c.n,c.enabled,c.rotated?"rotated":"direct",kRounds,
                sorted[samples/2],sorted[samples/10],sorted[samples*9/10]);
    for (int j=0;j<samples;++j) std::printf("%s%.3f",j?",":"",ticks[i][j]);
    std::puts("]");
  }
}

void profile(Buffers& d) {
  for (const auto c:cells()) if (c.b==1 || c.n==1 || c.n==4 || c.n==8) {
    std::printf("PROFILE B=%d stores=%d enabled=%d mode=%s rounds=%d\n",
                c.b,c.n,c.enabled,c.rotated?"rotated":"direct",kRounds);
    std::fflush(stdout);
    launch(d,c.b,c.n,kRounds,c.enabled,c.rotated);
    CUDA(cudaDeviceSynchronize());
  }
}

struct FixedCell { int b,selected; bool rotated; };
std::vector<FixedCell> fixed_cells() {
  std::vector<FixedCell> v;
  for (int b : {1,8}) for (int selected=0;selected<=8;++selected)
    for (bool rotated : {false,true}) v.push_back({b,selected,rotated});
  return v;
}

void benchmark_fixed(Buffers& d) {
  constexpr int samples=31;
  const auto v=fixed_cells();
  std::vector<std::vector<double>> ticks(v.size());
  for (int warm=0;warm<6;++warm) for (const auto c:v)
    launch_fixed(d,c.b,kRounds,c.selected,c.rotated);
  CUDA(cudaDeviceSynchronize());
  for (int sample=0;sample<samples;++sample) for (int j=0;j<int(v.size());++j) {
    const int idx=(sample*7+j*13)%int(v.size()); // 13 and 36 are coprime
    const auto c=v[idx];
    launch_fixed(d,c.b,kRounds,c.selected,c.rotated);
    unsigned long long elapsed;
    CUDA(cudaMemcpy(&elapsed,d.cycles,sizeof(elapsed),cudaMemcpyDeviceToHost));
    ticks[idx].push_back(double(elapsed)/kRounds);
  }
  for (size_t i=0;i<v.size();++i) {
    auto sorted=ticks[i]; std::sort(sorted.begin(),sorted.end());
    const auto c=v[i];
    std::printf("FIXED B=%d stores=%d mode=%s rounds=%d cycles_per_round=%.3f p10=%.3f p90=%.3f samples=[",
                c.b,c.selected,c.rotated?"rotated":"direct",kRounds,
                sorted[samples/2],sorted[samples/10],sorted[samples*9/10]);
    for (int j=0;j<samples;++j) std::printf("%s%.3f",j?",":"",ticks[i][j]);
    std::puts("]");
  }
}

void profile_fixed(Buffers& d) {
  for (const auto c:fixed_cells()) {
    std::printf("PROFILE_FIXED B=%d stores=%d mode=%s rounds=%d\n",
                c.b,c.selected,c.rotated?"rotated":"direct",kRounds);
    std::fflush(stdout);
    launch_fixed(d,c.b,kRounds,c.selected,c.rotated);
    CUDA(cudaDeviceSynchronize());
  }
}

int main(int argc, char** argv) {
  Buffers d;
  if (argc==2 && !std::strcmp(argv[1],"--check")) {
    for (int b : {1,8}) for (int n=1;n<=8;++n) for (int rounds : {1,2,17,1024})
      check_case(d,b,n,rounds);
    for (int b : {1,8}) for (int rounds : {1,2,17,1024}) check_fixed(d,b,rounds);
  } else if (argc==2 && !std::strcmp(argv[1],"--check-mem")) {
    for (int b : {1,8}) for (int n : {1,3,5,8}) for (int rounds : {1,17})
      check_case(d,b,n,rounds);
    for (int b : {1,8}) for (int rounds : {1,17}) check_fixed(d,b,rounds);
  } else if (argc==2 && !std::strcmp(argv[1],"--profile")) profile(d);
  else if (argc==2 && !std::strcmp(argv[1],"--profile-fixed")) profile_fixed(d);
  else if (argc==2 && !std::strcmp(argv[1],"--fixed")) benchmark_fixed(d);
  else if (argc==1) benchmark(d);
  else { std::fprintf(stderr,"Usage: %s [--check | --check-mem | --profile | --profile-fixed | --fixed]\n",argv[0]); return 2; }
}
