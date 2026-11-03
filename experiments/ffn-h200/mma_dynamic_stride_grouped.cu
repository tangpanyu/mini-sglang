// RTX 3070: compare dynamic-stride original and 2/4/8/16-address grouped stores.
// Baseline functions below are copied from mma_exp_store_volume.cu.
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
__device__ __forceinline__ Result compute_c(const Operands& pa, const Operands& pb, int round) {
  const float sa = float(round) * 0x1p-12f, sb = float(round) * 0x1p-13f;
  Result a{{sa,sa,sa,sa}}, b{{sb,sb,sb,sb}}, c;
  mma(a, pa);
#pragma unroll
  for (int i = 0; i < 4; ++i) a.v[i] = __expf(a.v[i]);
#pragma unroll
  for (int j = 0; j < BSteps; ++j) mma(b, pb);
#pragma unroll
  for (int i = 0; i < 4; ++i) c.v[i] = __fadd_rn(a.v[i], b.v[i]);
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

template<int BSteps, bool Rotated, int Family>
__global__ void mma_exp_store_volume(const __half* inputs, float* out, float* final_c,
                                    unsigned long long* cycles, int rounds,
                                    int amount, int lane_stride, int copy_stride) {
  const auto begin = clock64();
  const auto pa = load_operands(inputs, inputs + 256);
  const auto pb = load_operands(inputs + 384, inputs + 640);
  Result pending;
  if constexpr (!Rotated) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      pending = compute_c<BSteps>(pa, pb, r);
      store_c<Family>(out, r, pending, amount, lane_stride, copy_stride);
    }
  } else {
    pending = compute_c<BSteps>(pa, pb, 0);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      store_c<Family>(out, r - 1, pending, amount, lane_stride, copy_stride);
      pending = compute_c<BSteps>(pa, pb, r);
    }
    store_c<Family>(out, rounds - 1, pending, amount, lane_stride, copy_stride);
  }
  asm volatile("membar.gl;" ::: "memory");
  const auto end = clock64();
  if (threadIdx.x == 0) *cycles = end - begin;
  // Common verification sink outside the clock64 region, including amount=0.
  store_all(final_c + threadIdx.x * 4, pending);
}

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
    CUDA(cudaMalloc(&cycles, sizeof(*cycles)));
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

// Four destination addresses are operands of the same inline-PTX block.
// copy_stride and amount remain runtime kernel parameters.  In contrast to
// the original helper, this exposes four addresses together to the compiler.
__device__ __forceinline__ void store_c_grouped4(
    float* out, int round, const Result& c, int amount, int copy_stride) {
  float* base = out + round * (kCopies * kTile) + threadIdx.x * 4;
#pragma unroll
  for (int copy = 0; copy < kCopies; copy += 4) {
    float* d0 = base + (copy + 0) * copy_stride;
    float* d1 = base + (copy + 1) * copy_stride;
    float* d2 = base + (copy + 2) * copy_stride;
    float* d3 = base + (copy + 3) * copy_stride;
    asm volatile(
        "{ .reg .pred p0,p1,p2,p3; .reg .u32 i1,i2,i3;\n"
        "setp.lt.u32 p0, %8, %9;\n"
        "add.u32 i1, %8, 1; setp.lt.u32 p1, i1, %9;\n"
        "add.u32 i2, %8, 2; setp.lt.u32 p2, i2, %9;\n"
        "add.u32 i3, %8, 3; setp.lt.u32 p3, i3, %9;\n"
        "@p0 st.global.v4.f32 [%0], {%4,%5,%6,%7};\n"
        "@p1 st.global.v4.f32 [%1], {%4,%5,%6,%7};\n"
        "@p2 st.global.v4.f32 [%2], {%4,%5,%6,%7};\n"
        "@p3 st.global.v4.f32 [%3], {%4,%5,%6,%7}; }"
        :: "l"(d0), "l"(d1), "l"(d2), "l"(d3),
           "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
           "r"(copy), "r"(amount) : "memory");
  }
}

__device__ __forceinline__ void store_c_grouped2(
    float* out, int round, const Result& c, int amount, int copy_stride) {
  float* base = out + round * (kCopies * kTile) + threadIdx.x * 4;
#pragma unroll
  for (int copy = 0; copy < kCopies; copy += 2) {
    float* d0 = base + (copy + 0) * copy_stride;
    float* d1 = base + (copy + 1) * copy_stride;
    asm volatile(
        "{ .reg .pred p0,p1; .reg .u32 i1;\n"
        "setp.lt.u32 p0, %6, %7;\n"
        "add.u32 i1, %6, 1; setp.lt.u32 p1, i1, %7;\n"
        "@p0 st.global.v4.f32 [%0], {%2,%3,%4,%5};\n"
        "@p1 st.global.v4.f32 [%1], {%2,%3,%4,%5}; }"
        :: "l"(d0), "l"(d1),
           "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
           "r"(copy), "r"(amount) : "memory");
  }
}

__device__ __forceinline__ void store_c_grouped8(
    float* out, int round, const Result& c, int amount, int copy_stride) {
  float* base = out + round * (kCopies * kTile) + threadIdx.x * 4;
#pragma unroll
  for (int copy = 0; copy < kCopies; copy += 8) {
    float* d0 = base + (copy + 0) * copy_stride;
    float* d1 = base + (copy + 1) * copy_stride;
    float* d2 = base + (copy + 2) * copy_stride;
    float* d3 = base + (copy + 3) * copy_stride;
    float* d4 = base + (copy + 4) * copy_stride;
    float* d5 = base + (copy + 5) * copy_stride;
    float* d6 = base + (copy + 6) * copy_stride;
    float* d7 = base + (copy + 7) * copy_stride;
    asm volatile(
        "{ .reg .pred p0,p1,p2,p3,p4,p5,p6,p7; .reg .u32 i1,i2,i3,i4,i5,i6,i7;\n"
        "setp.lt.u32 p0, %12, %13;\n"
        "add.u32 i1, %12, 1; setp.lt.u32 p1, i1, %13;\n"
        "add.u32 i2, %12, 2; setp.lt.u32 p2, i2, %13;\n"
        "add.u32 i3, %12, 3; setp.lt.u32 p3, i3, %13;\n"
        "add.u32 i4, %12, 4; setp.lt.u32 p4, i4, %13;\n"
        "add.u32 i5, %12, 5; setp.lt.u32 p5, i5, %13;\n"
        "add.u32 i6, %12, 6; setp.lt.u32 p6, i6, %13;\n"
        "add.u32 i7, %12, 7; setp.lt.u32 p7, i7, %13;\n"
        "@p0 st.global.v4.f32 [%0], {%8,%9,%10,%11};\n"
        "@p1 st.global.v4.f32 [%1], {%8,%9,%10,%11};\n"
        "@p2 st.global.v4.f32 [%2], {%8,%9,%10,%11};\n"
        "@p3 st.global.v4.f32 [%3], {%8,%9,%10,%11};\n"
        "@p4 st.global.v4.f32 [%4], {%8,%9,%10,%11};\n"
        "@p5 st.global.v4.f32 [%5], {%8,%9,%10,%11};\n"
        "@p6 st.global.v4.f32 [%6], {%8,%9,%10,%11};\n"
        "@p7 st.global.v4.f32 [%7], {%8,%9,%10,%11}; }"
        :: "l"(d0), "l"(d1), "l"(d2), "l"(d3), "l"(d4), "l"(d5), "l"(d6), "l"(d7),
           "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
           "r"(copy), "r"(amount) : "memory");
  }
}

__device__ __forceinline__ void store_c_grouped16(
    float* out, int round, const Result& c, int amount, int copy_stride) {
  float* base = out + round * (kCopies * kTile) + threadIdx.x * 4;
#pragma unroll
  for (int copy = 0; copy < kCopies; copy += 16) {
    float* d0 = base + (copy + 0) * copy_stride;
    float* d1 = base + (copy + 1) * copy_stride;
    float* d2 = base + (copy + 2) * copy_stride;
    float* d3 = base + (copy + 3) * copy_stride;
    float* d4 = base + (copy + 4) * copy_stride;
    float* d5 = base + (copy + 5) * copy_stride;
    float* d6 = base + (copy + 6) * copy_stride;
    float* d7 = base + (copy + 7) * copy_stride;
    float* d8 = base + (copy + 8) * copy_stride;
    float* d9 = base + (copy + 9) * copy_stride;
    float* d10 = base + (copy + 10) * copy_stride;
    float* d11 = base + (copy + 11) * copy_stride;
    float* d12 = base + (copy + 12) * copy_stride;
    float* d13 = base + (copy + 13) * copy_stride;
    float* d14 = base + (copy + 14) * copy_stride;
    float* d15 = base + (copy + 15) * copy_stride;
    asm volatile(
        "{ .reg .pred p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15; .reg .u32 i1,i2,i3,i4,i5,i6,i7,i8,i9,i10,i11,i12,i13,i14,i15;\n"
        "setp.lt.u32 p0, %20, %21;\n"
        "add.u32 i1, %20, 1; setp.lt.u32 p1, i1, %21;\n"
        "add.u32 i2, %20, 2; setp.lt.u32 p2, i2, %21;\n"
        "add.u32 i3, %20, 3; setp.lt.u32 p3, i3, %21;\n"
        "add.u32 i4, %20, 4; setp.lt.u32 p4, i4, %21;\n"
        "add.u32 i5, %20, 5; setp.lt.u32 p5, i5, %21;\n"
        "add.u32 i6, %20, 6; setp.lt.u32 p6, i6, %21;\n"
        "add.u32 i7, %20, 7; setp.lt.u32 p7, i7, %21;\n"
        "add.u32 i8, %20, 8; setp.lt.u32 p8, i8, %21;\n"
        "add.u32 i9, %20, 9; setp.lt.u32 p9, i9, %21;\n"
        "add.u32 i10, %20, 10; setp.lt.u32 p10, i10, %21;\n"
        "add.u32 i11, %20, 11; setp.lt.u32 p11, i11, %21;\n"
        "add.u32 i12, %20, 12; setp.lt.u32 p12, i12, %21;\n"
        "add.u32 i13, %20, 13; setp.lt.u32 p13, i13, %21;\n"
        "add.u32 i14, %20, 14; setp.lt.u32 p14, i14, %21;\n"
        "add.u32 i15, %20, 15; setp.lt.u32 p15, i15, %21;\n"
        "@p0 st.global.v4.f32 [%0], {%16,%17,%18,%19};\n"
        "@p1 st.global.v4.f32 [%1], {%16,%17,%18,%19};\n"
        "@p2 st.global.v4.f32 [%2], {%16,%17,%18,%19};\n"
        "@p3 st.global.v4.f32 [%3], {%16,%17,%18,%19};\n"
        "@p4 st.global.v4.f32 [%4], {%16,%17,%18,%19};\n"
        "@p5 st.global.v4.f32 [%5], {%16,%17,%18,%19};\n"
        "@p6 st.global.v4.f32 [%6], {%16,%17,%18,%19};\n"
        "@p7 st.global.v4.f32 [%7], {%16,%17,%18,%19};\n"
        "@p8 st.global.v4.f32 [%8], {%16,%17,%18,%19};\n"
        "@p9 st.global.v4.f32 [%9], {%16,%17,%18,%19};\n"
        "@p10 st.global.v4.f32 [%10], {%16,%17,%18,%19};\n"
        "@p11 st.global.v4.f32 [%11], {%16,%17,%18,%19};\n"
        "@p12 st.global.v4.f32 [%12], {%16,%17,%18,%19};\n"
        "@p13 st.global.v4.f32 [%13], {%16,%17,%18,%19};\n"
        "@p14 st.global.v4.f32 [%14], {%16,%17,%18,%19};\n"
        "@p15 st.global.v4.f32 [%15], {%16,%17,%18,%19}; }"
        :: "l"(d0), "l"(d1), "l"(d2), "l"(d3), "l"(d4), "l"(d5), "l"(d6), "l"(d7), "l"(d8), "l"(d9), "l"(d10), "l"(d11), "l"(d12), "l"(d13), "l"(d14), "l"(d15),
           "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
           "r"(copy), "r"(amount) : "memory");
  }
}

template<int Group>
__device__ __forceinline__ void store_c_grouped(
    float* out, int round, const Result& c, int amount, int copy_stride) {
  if constexpr (Group == 2) store_c_grouped2(out, round, c, amount, copy_stride);
  else if constexpr (Group == 4) store_c_grouped4(out, round, c, amount, copy_stride);
  else if constexpr (Group == 8) store_c_grouped8(out, round, c, amount, copy_stride);
  else if constexpr (Group == 16) store_c_grouped16(out, round, c, amount, copy_stride);
}

// Same arithmetic, loop variants, timer scope and per-round output region as
// the original repeat family; the only intended change is store grouping.
template<int BSteps, bool Rotated, int Group>
__global__ void mma_exp_store_grouped(const __half* inputs, float* out, float* final_c,
                                       unsigned long long* cycles, int rounds,
                                       int amount, int lane_stride, int copy_stride) {
  const auto begin = clock64();
  const auto pa = load_operands(inputs, inputs + 256);
  const auto pb = load_operands(inputs + 384, inputs + 640);
  Result pending;
  if constexpr (!Rotated) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      pending = compute_c<BSteps>(pa, pb, r);
      store_c_grouped<Group>(out, r, pending, amount, copy_stride);
    }
  } else {
    pending = compute_c<BSteps>(pa, pb, 0);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      store_c_grouped<Group>(out, r - 1, pending, amount, copy_stride);
      pending = compute_c<BSteps>(pa, pb, r);
    }
    store_c_grouped<Group>(out, rounds - 1, pending, amount, copy_stride);
  }
  asm volatile("membar.gl;" ::: "memory");
  const auto end = clock64();
  if (threadIdx.x == 0) *cycles = end - begin;
  store_all(final_c + threadIdx.x * 4, pending);
}

template<int BSteps>
void launch_case(Buffers& d, int rounds, int amount, int copy_stride,
                 int group, bool rotated) {
#define RUN(G, R) mma_exp_store_grouped<BSteps,R,G><<<1,32>>>(d.input,d.out+kGuard,d.final_c,d.cycles,rounds,amount,4,copy_stride)
#define BASE(R) mma_exp_store_volume<BSteps,R,1><<<1,32>>>(d.input,d.out+kGuard,d.final_c,d.cycles,rounds,amount,4,copy_stride)
  switch (group) {
    case 0: if (rotated) { BASE(true); } else { BASE(false); } break;
    case 2: if (rotated) { RUN(2,true); } else { RUN(2,false); } break;
    case 4: if (rotated) { RUN(4,true); } else { RUN(4,false); } break;
    case 8: if (rotated) { RUN(8,true); } else { RUN(8,false); } break;
    case 16: if (rotated) { RUN(16,true); } else { RUN(16,false); } break;
    default: std::fprintf(stderr,"Invalid group=%d\n",group); std::exit(2);
  }
#undef RUN
#undef BASE
  CUDA(cudaGetLastError());
}

template<int BSteps>
void check_cases(Buffers& d, int rounds) {
  // Original full-output kernel is independently checked against CPU FP64.
  launch<BSteps>(d, rounds, 3, false);
  std::vector<float> ref(rounds*kTile), final(kTile);
  CUDA(cudaMemcpy(ref.data(), d.out+kGuard, ref.size()*sizeof(float), cudaMemcpyDeviceToHost));
  double max_abs = 0;
  for (int lane=0; lane<32; ++lane) for (int v=0; v<4; ++v) {
    const int row=lane/4+(v/2)*8, col=(lane%4)*2+v%2;
    double a=0, b=0;
    for (int k=0; k<16; ++k) {
      a += double(__half2float(d.host_input[row*16+k])) * __half2float(d.host_input[256+k*8+col]);
      b += double(__half2float(d.host_input[384+row*16+k])) * __half2float(d.host_input[640+k*8+col]);
    }
    for (int r=0; r<rounds; ++r) {
      const double expected=std::exp(a+double(r)/4096)+BSteps*b+double(r)/8192;
      const double err=std::abs(double(ref[r*kTile+lane*4+v])-expected);
      max_abs=std::max(max_abs,err);
      if (!std::isfinite(ref[r*kTile+lane*4+v]) || err>2e-6+2e-6*std::abs(expected)) {
        std::fprintf(stderr,"FAIL CPU reference B=%d rounds=%d\n",BSteps,rounds); std::exit(2);
      }
    }
  }
  const int count=rounds*kCopies*kTile+2*kGuard;
  std::vector<float> blank(count,kCanary), expected(count), actual(count);
  for (int stride : {0,kTile}) for (int amount : {0,1,4,16}) {
    expected=blank;
    for (int r=0;r<rounds;++r) for (int copy=0;copy<amount;++copy)
      for (int i=0;i<kTile;++i)
        expected[kGuard+r*kCopies*kTile+copy*stride+i]=ref[r*kTile+i];
    for (int group : {0,2,4,8,16}) for (bool rotated : {false,true}) {
      CUDA(cudaMemcpy(d.out,blank.data(),count*sizeof(float),cudaMemcpyHostToDevice));
      launch_case<BSteps>(d,rounds,amount,stride,group,rotated);
      CUDA(cudaMemcpy(actual.data(),d.out,count*sizeof(float),cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(final.data(),d.final_c,kTile*sizeof(float),cudaMemcpyDeviceToHost));
      if (std::memcmp(actual.data(),expected.data(),count*sizeof(float)) ||
          std::memcmp(final.data(),ref.data()+(rounds-1)*kTile,kTile*sizeof(float))) {
        std::fprintf(stderr,"FAIL B=%d rounds=%d amount=%d stride=%d group=%d rotated=%d\n",
                     BSteps,rounds,amount,stride,group,rotated); std::exit(2);
      }
    }
  }
  std::printf("CHECK B=%d rounds=%d comparisons=80 cpu_fp64=PASS output=PASS guards=PASS max_abs=%.9g\n",
              BSteps,rounds,max_abs);
}

struct Cell { int B, stride, group; bool rotated; };
std::vector<Cell> cells() {
  std::vector<Cell> v;
  for (int B : {1,64}) for (int stride : {0,kTile})
    for (int group : {0,2,4,8,16}) for (bool rotated : {false,true})
      v.push_back({B,stride,group,rotated});
  return v;
}
void launch_cell(Buffers& d, const Cell& c, int rounds, int amount) {
  if (c.B==1) launch_case<1>(d,rounds,amount,c.stride,c.group,c.rotated);
  else launch_case<64>(d,rounds,amount,c.stride,c.group,c.rotated);
}
void benchmark_cases(Buffers& d) {
  constexpr int rounds=1024, samples=31;
  const auto v=cells();
  std::vector<std::vector<double>> ticks(v.size());
  for (int warm=0;warm<6;++warm) for (const auto& c:v) launch_cell(d,c,rounds,16);
  CUDA(cudaDeviceSynchronize());
  for (int sample=0;sample<samples;++sample) for (int j=0;j<int(v.size());++j) {
    const int idx=(sample*7+j*21)%int(v.size());
    launch_cell(d,v[idx],rounds,16);
    unsigned long long cycle_count;
    CUDA(cudaMemcpy(&cycle_count,d.cycles,sizeof(cycle_count),cudaMemcpyDeviceToHost));
    ticks[idx].push_back(double(cycle_count)/rounds);
  }
  for (size_t i=0;i<v.size();++i) {
    auto sorted=ticks[i]; std::sort(sorted.begin(),sorted.end());
    std::printf("RESULT B=%d rounds=%d amount=16 stride=%d group=%d mode=%s cycles_per_round=%.3f p10=%.3f p90=%.3f samples=[",
      v[i].B,rounds,v[i].stride,v[i].group,v[i].rotated?"rotated":"direct",
      sorted[samples/2],sorted[samples/10],sorted[samples*9/10]);
    for (int j=0;j<samples;++j) std::printf("%s%.3f",j?",":"",ticks[i][j]);
    std::puts("]");
  }
}
void profile_cases(Buffers& d) {
  for (const auto& c:cells()) {
    std::printf("PROFILE B=%d rounds=1024 amount=16 stride=%d group=%d mode=%s\n",
                c.B,c.stride,c.group,c.rotated?"rotated":"direct");
    std::fflush(stdout);
    launch_cell(d,c,1024,16);
    CUDA(cudaDeviceSynchronize());
  }
}
int main(int argc, char** argv) {
  Buffers d;
  if (argc==2 && !std::strcmp(argv[1],"--check")) {
    for (int rounds : {1,2,17,1024}) { check_cases<1>(d,rounds); check_cases<64>(d,rounds); }
  } else if (argc==2 && !std::strcmp(argv[1],"--profile")) profile_cases(d);
  else if (argc==1) benchmark_cases(d);
  else { std::fprintf(stderr,"Usage: %s [--check | --profile]\n",argv[0]); return 2; }
}
