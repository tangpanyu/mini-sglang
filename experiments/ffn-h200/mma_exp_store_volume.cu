// RTX 3070: change active stores while keeping the same computation/binary.
// nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 -Xptxas=-v mma_exp_store_volume.cu -o probe
// ./probe [--check | --profile | --overlap]
// --overlap keeps this experiment's original C=exp(mma_A)+mma_B and stores.
// Compile with -DVOLUME_STAGE_TRACE=1 for phase clocks, or
// -DVOLUME_OPERAND_FENCE=1 for empty-asm read/write constraints.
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

constexpr int kTile = 128, kCopies = 16, kGuard = 32, kSamples = 31;
constexpr float kCanary = -123.0f;
struct Operands { uint32_t x[4], w[2]; };
struct Result { float v[4]; };

#ifndef VOLUME_STAGE_TRACE
#define VOLUME_STAGE_TRACE 0
#endif
#ifndef VOLUME_OPERAND_FENCE
#define VOLUME_OPERAND_FENCE 0
#endif
constexpr int kStages = 5;  // A MMA, exp(A), B MMA, A+B, C store.
__device__ __forceinline__ unsigned long long phase_clock() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(value) :: "memory");
  return value;
}
__device__ __forceinline__ void operand_fence(Result& value) {
#if VOLUME_OPERAND_FENCE
  // Compiler read/write operands; emits no hardware release/acquire instruction.
  asm volatile("" : "+f"(value.v[0]), "+f"(value.v[1]),
                    "+f"(value.v[2]), "+f"(value.v[3]));
#endif
}

// Same FP16 matrix/fragment mapping and arithmetic as mma_exp_store_rotation.cu.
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
__device__ __forceinline__ void mma(Result& a, const Operands& p) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(a.v[0]), "+f"(a.v[1]), "+f"(a.v[2]), "+f"(a.v[3])
      : "r"(p.x[0]), "r"(p.x[1]), "r"(p.x[2]), "r"(p.x[3]), "r"(p.w[0]), "r"(p.w[1]));
}
template<int BSteps>
__device__ __forceinline__ Result compute_c(const Operands& pa, const Operands& pb, int round,
                                           unsigned long long* stages) {
  const float sa = float(round) * 0x1p-12f, sb = float(round) * 0x1p-13f;
  Result a{{sa,sa,sa,sa}}, b{{sb,sb,sb,sb}}, c;
#if VOLUME_STAGE_TRACE
  unsigned long long t0 = phase_clock();
#endif
  mma(a, pa);
  operand_fence(a);
#if VOLUME_STAGE_TRACE
  unsigned long long t1 = phase_clock();
#endif
#pragma unroll
  for (int i = 0; i < 4; ++i) a.v[i] = __expf(a.v[i]);
  operand_fence(a);
  operand_fence(b);
#if VOLUME_STAGE_TRACE
  unsigned long long t2 = phase_clock();
#endif
#pragma unroll
  for (int j = 0; j < BSteps; ++j) mma(b, pb);
  operand_fence(a);
  operand_fence(b);
#if VOLUME_STAGE_TRACE
  unsigned long long t3 = phase_clock();
#endif
#pragma unroll
  for (int i = 0; i < 4; ++i) c.v[i] = __fadd_rn(a.v[i], b.v[i]);
#if VOLUME_STAGE_TRACE
  unsigned long long t4 = phase_clock();
  stages[0] += t1 - t0;
  stages[1] += t2 - t1;
  stages[2] += t3 - t2;
  stages[3] += t4 - t3;
#endif
  return c;
}
__device__ __forceinline__ void store_all(float* dst, const Result& c) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
      :: "l"(dst), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]) : "memory");
}

// Runtime predication prevents removal of exp/add results in partial/off runs.
// Width family: three candidate instructions; exactly one active for 1/2/4.
// Repeat family: sixteen candidate instructions; first 'amount' are active.
// Predicated-off instructions still have scheduling overhead: compare within a family.
template<int Family>
__device__ __forceinline__ void store_c(float* out, int round, const Result& c,
                                      int amount, int lane_stride, int copy_stride) {
  if constexpr (Family == 0) {
    float* dst = out + round * kTile + threadIdx.x * lane_stride;
    asm volatile("{ .reg .pred p1,p2,p4;\n"
        "setp.eq.u32 p1, %5, 1; setp.eq.u32 p2, %5, 2; setp.eq.u32 p4, %5, 4;\n"
        "@p1 st.global.f32 [%0], %1;\n"
        "@p2 st.global.v2.f32 [%0], {%1,%2};\n"
        "@p4 st.global.v4.f32 [%0], {%1,%2,%3,%4}; }"
        :: "l"(dst), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]), "r"(amount) : "memory");
  } else {
#pragma unroll
    for (int copy = 0; copy < kCopies; ++copy) {
      float* dst = out + round * (kCopies * kTile) + copy * copy_stride + threadIdx.x * 4;
      asm volatile("{ .reg .pred p; setp.lt.u32 p, %5, %6;\n"
          "@p st.global.v4.f32 [%0], {%1,%2,%3,%4}; }"
          :: "l"(dst), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
             "r"(copy), "r"(amount) : "memory");
    }
  }
}

template<int Family>
__device__ __forceinline__ void timed_store_c(float* out, int round, Result& c,
                                             int amount, int lane_stride, int copy_stride,
                                             unsigned long long* stages) {
  operand_fence(c);
#if VOLUME_STAGE_TRACE
  const auto begin = phase_clock();
#endif
  store_c<Family>(out, round, c, amount, lane_stride, copy_stride);
#if VOLUME_STAGE_TRACE
  stages[4] += phase_clock() - begin;
#endif
  operand_fence(c);
}

template<int BSteps, bool Rotated, int Family>
__global__ void mma_exp_store_volume(const __half* inputs, float* out, float* final_c,
                                    unsigned long long* cycles, int rounds,
                                    int amount, int lane_stride, int copy_stride) {
  const auto begin = clock64();
  const auto pa = load_operands(inputs, inputs + 256);
  const auto pb = load_operands(inputs + 384, inputs + 640);
  unsigned long long stages[kStages] = {};
  Result pending;
  if constexpr (!Rotated) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      pending = compute_c<BSteps>(pa, pb, r, stages);
      timed_store_c<Family>(out, r, pending, amount, lane_stride, copy_stride, stages);
    }
  } else {
    pending = compute_c<BSteps>(pa, pb, 0, stages);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      timed_store_c<Family>(out, r - 1, pending, amount, lane_stride, copy_stride, stages);
      pending = compute_c<BSteps>(pa, pb, r, stages);
    }
    timed_store_c<Family>(out, rounds - 1, pending, amount, lane_stride, copy_stride, stages);
  }
  asm volatile("membar.gl;" ::: "memory");
  const auto end = clock64();
  if (threadIdx.x == 0) {
    *cycles = end - begin;
#if VOLUME_STAGE_TRACE
#pragma unroll
    for (int i = 0; i < kStages; ++i) cycles[1+i] = stages[i];
#endif
  }
  // Common verification sink outside the clock64 region, including amount=0.
  store_all(final_c + threadIdx.x * 4, pending);
}

#ifdef VOLUME_SM_PROBE
#include "mma_exp_store_sm_probe.cuh"
#else
struct Config { const char* name; int family, amount, lane_stride, copy_stride; };
constexpr Config kConfigs[] = {
  {"width_off",0,0,4,0}, {"width_1_strided",0,1,4,0},
  {"width_2_strided",0,2,4,0}, {"width_4",0,4,4,0},
  {"width_1_packed",0,1,1,0}, {"width_2_packed",0,2,2,0},
  {"repeat_off",1,0,4,0}, {"repeat_1",1,1,4,0},
  {"repeat_2_same",1,2,4,0}, {"repeat_4_same",1,4,4,0},
  {"repeat_8_same",1,8,4,0}, {"repeat_16_same",1,16,4,0},
  {"repeat_2_distinct",1,2,4,kTile}, {"repeat_4_distinct",1,4,4,kTile},
  {"repeat_8_distinct",1,8,4,kTile}, {"repeat_16_distinct",1,16,4,kTile}
};
constexpr int kConfigCount = sizeof(kConfigs) / sizeof(kConfigs[0]);
struct Buffers {
  __half* input; float *out, *final_c; unsigned long long* cycles;
  std::vector<__half> host_input;
  Buffers() : host_input(768) {
    uint32_t state = 0x8a53c117;
    for (auto& x : host_input) {
      state = state * 1664525u + 1013904223u;
      x = __float2half(float(int((state >> 16) % 15) - 7) / 64.0f);
    }
    CUDA(cudaMalloc(&input, host_input.size() * sizeof(__half)));
    CUDA(cudaMemcpy(input, host_input.data(), host_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out, (1024 * kCopies * kTile + 2 * kGuard) * sizeof(float)));
    CUDA(cudaMalloc(&final_c, kTile * sizeof(float)));
    CUDA(cudaMalloc(&cycles, (1+kStages)*sizeof(*cycles)));
  }
  ~Buffers() { cudaFree(input); cudaFree(out); cudaFree(final_c); cudaFree(cycles); }
};
template<int BSteps>
void launch(Buffers& d, int rounds, int cfg, bool rotated) {
  const auto c = kConfigs[cfg];
#define RUN(R,F) mma_exp_store_volume<BSteps,R,F><<<1,32>>>(d.input,d.out+kGuard,d.final_c,d.cycles,rounds,c.amount,c.lane_stride,c.copy_stride)
  if (c.family == 0) { if (rotated) { RUN(true,0); } else { RUN(false,0); } }
  else { if (rotated) { RUN(true,1); } else { RUN(false,1); } }
#undef RUN
  CUDA(cudaGetLastError());
}
template<int BSteps>
void check(Buffers& d, int rounds) {
  // Full-width GPU reference: check every element independently against FP64.
  std::vector<float> reference(rounds * kTile), last(kTile), final(kTile);
  launch<BSteps>(d, rounds, 3, false);
  CUDA(cudaMemcpy(reference.data(), d.out+kGuard, reference.size()*sizeof(float), cudaMemcpyDeviceToHost));
  double max_abs = 0;
  for (int lane=0; lane<32; ++lane) for (int v=0; v<4; ++v) {
    const int row=lane/4+(v/2)*8, col=(lane%4)*2+v%2;
    double a=0,b=0;
    for (int k=0; k<16; ++k) {
      a += double(__half2float(d.host_input[row*16+k])) * __half2float(d.host_input[256+k*8+col]);
      b += double(__half2float(d.host_input[384+row*16+k])) * __half2float(d.host_input[640+k*8+col]);
    }
    for (int r=0; r<rounds; ++r) {
      const double expected=std::exp(a+double(r)/4096)+BSteps*b+double(r)/8192;
      const float actual=reference[r*kTile+lane*4+v];
      const double err=std::abs(actual-expected);
      max_abs=std::max(max_abs,err);
      if (!std::isfinite(actual) || err>2e-6+2e-6*std::abs(expected)) {
        std::fprintf(stderr,"FAIL CPU reference B=%d rounds=%d\n",BSteps,rounds); std::exit(2);
      }
    }
  }
  std::copy(reference.end()-kTile,reference.end(),last.begin());
  for (int cfg=0; cfg<kConfigCount; ++cfg) {
    const auto c=kConfigs[cfg];
    const int stride=(c.family==0 ? kTile : kCopies*kTile);
    const int count=rounds*stride+2*kGuard;
    std::vector<float> expected(count,kCanary), actual(count), blank(count,kCanary);
    for (int r=0; r<rounds; ++r) for (int lane=0; lane<32; ++lane) {
      if (c.family==0) {
        for (int v=0; v<c.amount; ++v)
          expected[kGuard+r*stride+lane*c.lane_stride+v]=reference[r*kTile+lane*4+v];
      } else {
        for (int copy=0; copy<c.amount; ++copy) for (int v=0; v<4; ++v)
          expected[kGuard+r*stride+copy*c.copy_stride+lane*4+v]=reference[r*kTile+lane*4+v];
      }
    }
    for (bool rotated : {false,true}) {
      CUDA(cudaMemcpy(d.out,blank.data(),count*sizeof(float),cudaMemcpyHostToDevice));
      launch<BSteps>(d,rounds,cfg,rotated);
      CUDA(cudaMemcpy(actual.data(),d.out,count*sizeof(float),cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(final.data(),d.final_c,kTile*sizeof(float),cudaMemcpyDeviceToHost));
      if (std::memcmp(actual.data(),expected.data(),count*sizeof(float)) ||
          std::memcmp(final.data(),last.data(),kTile*sizeof(float))) {
        std::fprintf(stderr,"FAIL output B=%d rounds=%d cfg=%s rotated=%d\n",BSteps,rounds,c.name,rotated); std::exit(2);
      }
    }
  }
  std::printf("CHECK B=%d rounds=%d configs=%d modes=2 cpu_fp64=PASS bitwise=PASS untouched=PASS canaries=PASS max_abs=%.9g\n",
              BSteps,rounds,kConfigCount,max_abs);
}
struct Samples { std::vector<double> clocks, events; };
template<int BSteps>
void benchmark(Buffers& d,int rounds) {
  std::array<Samples,kConfigCount*2> samples;
  for (int warm=0; warm<12; ++warm) for (int cfg=0; cfg<kConfigCount; ++cfg)
    launch<BSteps>(d,rounds,cfg,warm%2);
  CUDA(cudaDeviceSynchronize());
  cudaEvent_t begin,end; CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
  for (int rep=0; rep<kSamples; ++rep) for (int k=0; k<kConfigCount*2; ++k) {
    // Odd stride visits every cell; rotate order to distribute temporal noise.
    const int cell=(rep*7+k*13)%(kConfigCount*2),cfg=cell/2;
    CUDA(cudaEventRecord(begin));
    launch<BSteps>(d,rounds,cfg,cell%2);
    CUDA(cudaEventRecord(end)); CUDA(cudaEventSynchronize(end));
    float ms; unsigned long long ticks;
    CUDA(cudaEventElapsedTime(&ms,begin,end));
    CUDA(cudaMemcpy(&ticks,d.cycles,sizeof(ticks),cudaMemcpyDeviceToHost));
    samples[cell].clocks.push_back(double(ticks)/rounds);
    samples[cell].events.push_back(double(ms)*1000);
  }
  for (int cell=0; cell<kConfigCount*2; ++cell) {
    auto s=samples[cell]; const auto raw=s.clocks;
    std::sort(s.clocks.begin(),s.clocks.end()); std::sort(s.events.begin(),s.events.end());
    std::printf("RESULT B=%d rounds=%d cfg=%s mode=%s cycles_per_round=%.3f p10=%.3f p90=%.3f kernel_us=%.3f samples=[",
      BSteps,rounds,kConfigs[cell/2].name,cell%2?"rotated":"direct",s.clocks[kSamples/2],
      s.clocks[kSamples/10],s.clocks[kSamples*9/10],s.events[kSamples/2]);
    for (int j=0; j<kSamples; ++j) std::printf("%s%.3f",j?",":"",raw[j]);
    std::puts("]");
  }
  CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
}
template<int BSteps>
void profile(Buffers& d) {
  for (int cfg : {0,1,2,3,4,5,6,7,9,11,13,15}) {
    std::printf("PROFILE B=%d cfg=%s mode=direct\n",BSteps,kConfigs[cfg].name);
    launch<BSteps>(d,1024,cfg,false);
  }
  for (int cfg : {3,7,11,15}) {
    std::printf("PROFILE B=%d cfg=%s mode=rotated\n",BSteps,kConfigs[cfg].name);
    launch<BSteps>(d,1024,cfg,true);
  }
}

template<int BSteps>
void overlap(Buffers& d) {
  // The repeat family from document 20: same addresses, stores and C formula.
  // Only off / one / sixteen stores; avoid repeating the full volume sweep.
  constexpr int rounds = 1024;
  constexpr int configs[] = {6, 7, 11};
  std::array<std::vector<std::array<unsigned long long,1+kStages>>,6> records;
  CUDA(cudaMemset(d.cycles,0,(1+kStages)*sizeof(*d.cycles)));
  for(int warm=0;warm<8;++warm) for(int cell=0;cell<6;++cell)
    launch<BSteps>(d,rounds,configs[cell/2],cell%2);
  CUDA(cudaDeviceSynchronize());
  for(int rep=0;rep<kSamples;++rep) for(int j=0;j<6;++j) {
    const int cell=(j+rep)%6;
    launch<BSteps>(d,rounds,configs[cell/2],cell%2);
    std::array<unsigned long long,1+kStages> sample{};
    CUDA(cudaMemcpy(sample.data(),d.cycles,sizeof(sample),cudaMemcpyDeviceToHost));
    records[cell].push_back(sample);
  }
  for(int cell=0;cell<6;++cell) {
    std::printf("OVERLAP {\"B\":%d,\"rounds\":%d,\"cfg\":\"%s\",\"mode\":\"%s\",\"trace\":%d,\"operand_fence\":%d,\"median_cycles_per_round\":[",
      BSteps,rounds,kConfigs[configs[cell/2]].name,cell%2?"rotated":"direct",VOLUME_STAGE_TRACE,VOLUME_OPERAND_FENCE);
    for(int i=0;i<1+kStages;++i) {
      std::vector<unsigned long long> values;
      for(const auto& sample:records[cell]) values.push_back(sample[i]);
      std::sort(values.begin(),values.end());
      std::printf("%s%.6f",i?",":"",double(values[kSamples/2])/rounds);
    }
    std::printf("],\"samples\":[");
    for(int j=0;j<kSamples;++j) {
      std::printf("%s[",j?",":"");
      for(int i=0;i<1+kStages;++i) std::printf("%s%llu",i?",":"",records[cell][j][i]);
      std::printf("]");
    }
    std::puts("]}");
  }
}
int main(int argc,char** argv) {
  const bool checks=argc==2 && std::strcmp(argv[1],"--check")==0;
  const bool profiling=argc==2 && std::strcmp(argv[1],"--profile")==0;
  const bool overlapping=argc==2 && std::strcmp(argv[1],"--overlap")==0;
  if (argc>2 || (argc==2 && !checks && !profiling && !overlapping)) {
    std::fprintf(stderr,"Usage: %s [--check | --profile | --overlap]\n",argv[0]); return 2;
  }
  cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0));
  std::printf("DEVICE %s sm_%d%d; one warp; runtime-predicated stores; unlocked clocks; samples=%d\n",
              prop.name,prop.major,prop.minor,kSamples);
  Buffers d;
  if (overlapping) {
    check<1>(d,17); check<64>(d,17); check<256>(d,17);
    overlap<1>(d); overlap<64>(d); overlap<256>(d);
  }
  else if (profiling) { profile<1>(d); profile<64>(d); CUDA(cudaDeviceSynchronize()); }
  else if (checks) for (int r : {1,2,17,100,1024}) { check<1>(d,r); check<16>(d,r); check<64>(d,r); }
  else for (int r : {100,1024}) { benchmark<1>(d,r); benchmark<16>(d,r); benchmark<64>(d,r); }
}
#endif
