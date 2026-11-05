// Generated diagnostic kernel; see make_ffn_ablation.py.
#include "ffn.h"
#include "tile_order.h"
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdint>
#include <type_traits>
#ifndef FFN_V10_BLOCK_M
#define FFN_V10_BLOCK_M 0
#endif
#ifndef FFN_V10_STAGES
#define FFN_V10_STAGES 4
#endif
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>
// Diagnostic switch: query the next full barrier before promoting this K group.
// Kept opt-in until the emitted schedule and H200 comparison are validated.
#ifndef FFN_EARLY_BARRIER_QUERY
#define FFN_EARLY_BARRIER_QUERY 0
#endif
#ifndef FFN_DEEPGEMM_SCALE_ORDER
#define FFN_DEEPGEMM_SCALE_ORDER 0
#endif
// DeepGEMM 5081f85: read B scales before the full wait and A scales before
// WGMMA. Keep the loads explicit; ptxas still determines machine scheduling.
// Schedule reference and upstream MIT license: SOURCES.md.
__device__ __forceinline__ float load_scale_shared(const float* ptr) {
  float value;
  asm volatile("ld.shared.f32 %0, [%1];"
               : "=f"(value) : "l"(__cvta_generic_to_shared(ptr)));
  return value;
}
using namespace cute;
using Fp8 = cutlass::float_e4m3_t;

template <int Stages = 5>
struct Config {
  static constexpr int kStages = Stages, kBlockM = 128;
  using LayoutX =
      decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{}, Shape<_128, _128, Int<Stages>>{}));
  using LayoutW = LayoutX;
  using Mma =
      decltype(make_tiled_mma(SM90_64x128x32_F32E4M3E4M3_SS_TN<>{}, Layout<Shape<_2, _1, _1>>{}));
  using Pipeline = cutlass::PipelineTmaAsync<Stages>;
  struct Storage {
    alignas(128) Fp8 x[cosize_v<LayoutX>];
    alignas(128) Fp8 w[cosize_v<LayoutX>];
    alignas(128) float scale_x[Stages][128];
    float scale_g[256];
    float scale_u[256];
    typename Pipeline::SharedStorage pipeline;
    alignas(128) uint32_t quant_probe[256];
  };
};
__device__ __forceinline__ float bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Both math WGs must finish using the previous chunk before any lane overwrites it.
// Unlike a fixed-size whole-K cache, chunking also supports D > 256 * 128.
template <class Storage>
__device__ __forceinline__ void load_weight_scales(Storage& sm, int tn, int k, int nk,
                                                   const FfnArgs& a) {
  cutlass::arch::NamedBarrier::sync(256, 0);
  int i = k + threadIdx.x;
  if (i < nk) {
    sm.scale_g[threadIdx.x] = a.sg[size_t(tn) * nk + i];
    sm.scale_u[threadIdx.x] = a.su[size_t(tn) * nk + i];
  }
  cutlass::arch::NamedBarrier::sync(256, 0);
}

// Convert [M, K/128] row-major to [K/128, padded_M] for a contiguous TMA tile.
// The descriptor uses the logical M, so TMA zero-fills the final partial tile.
__global__ void transpose_x_scales(const float* src, float* dst, int m, int nk, int padded_m) {
  __shared__ float tile[32][33];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8)
    if (x < nk && y + j < m) tile[threadIdx.y + j][threadIdx.x] = src[size_t(y + j) * nk + x];
  __syncthreads();
  int row = blockIdx.y * 32 + threadIdx.x;
  int k = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8)
    if (row < m && k + j < nk)
      dst[size_t(k + j) * padded_m + row] = tile[threadIdx.x][threadIdx.y + j];
}
template <int R, class Tensor>
__device__ __forceinline__ void activate_row(Tensor& g) {
#pragma unroll
  for (int c = 0; c < 16; ++c) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int i = c * 4 + R * 2 + j;
      float x = g(i);
      g(i) = bf16(x / (1.0f + __expf(-x)));
    }
  }
}
template <int R, bool Packed, bool GuardStore, bool KeepQuant, bool OmitStore, class Tensor, class Coord>
__device__ __forceinline__ void quant_row(const Tensor& h, Coord coord, int tm, int tn,
                                          const FfnArgs& a, uint32_t* probe) {
  // 4 lane 合作归约同一行的完整 128 列。
  float am = 1e-10f;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    am = fmaxf(am, fabsf(h(c * 4 + R * 2)));
    am = fmaxf(am, fabsf(h(c * 4 + R * 2 + 1)));
  }
  am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
  float scale = am / 448.0f;
  int row = tm * 128 + get<0>(coord(R * 2));
  if (row < a.m) {
    if constexpr (!OmitStore) if (threadIdx.x % 4 == 0) {
      if constexpr (GuardStore) {
        if (a.debug_h) a.scale[row * (a.n / 128) + tn] = scale;
      } else {
        a.scale[row * (a.n / 128) + tn] = scale;
      }
    }
    // Every pair is adjacent and starts at an even column (layout probe).
    // Preserve byte stores when the caller supplies an unaligned output base.
    if constexpr (Packed) {
      uint32_t checksum = 0;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        int i = c * 4 + R * 2;
        int col = tn * 128 + get<1>(coord(i));
        float q0 = fminf(fmaxf(h(i) / scale, -448.0f), 448.0f);
        float q1 = fminf(fmaxf(h(i + 1) / scale, -448.0f), 448.0f);
        uint16_t packed;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                     : "=h"(packed) : "f"(q1), "f"(q0));
        if constexpr (KeepQuant) checksum ^= static_cast<uint32_t>(packed);
        Fp8* out = a.out + row * a.n + col;
        if constexpr (OmitStore) {
          // Checksum below keeps every conversion live without a global store.
        } else if constexpr (GuardStore) {
          // Optional output is for validation; the timed path passes null debug_h.
          if (a.debug_h) {
            asm volatile("{ .reg .u64 addr; cvta.to.global.u64 addr, %0; "
                         "st.global.u16 [addr], %1; }" : : "l"(out), "h"(packed) : "memory");
          } else {
            asm volatile("" : : "h"(packed) : "memory");
          }
        } else {
          asm volatile("{ .reg .u64 addr; cvta.to.global.u64 addr, %0; "
                       "st.global.u16 [addr], %1; }" : : "l"(out), "h"(packed) : "memory");
        }
      }
      if constexpr (KeepQuant) {
        // One unique per-thread CTA shared location. A volatile shared store
        // keeps every packed conversion live even when all global stores skip.
        uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(probe + threadIdx.x));
        asm volatile("st.volatile.shared.u32 [%0], %1;" : : "r"(addr), "r"(checksum) : "memory");
      }
    } else {
#pragma unroll
      for (int c = 0; c < 16; ++c) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int i = c * 4 + R * 2 + j, col = tn * 128 + get<1>(coord(i));
          a.out[row * a.n + col] = Fp8(fminf(fmaxf(h(i) / scale, -448.0f), 448.0f));
        }
      }
    }
  }
}
// 0 单 tile 串行，1 up/SiLU，2 多 tile 串行，3 多 tile 两处重叠。
template <int Variant, int Stages, bool Packed, class TmaX, class TmaW>
__global__ __launch_bounds__(384) void fused_ffn(FfnArgs a, __grid_constant__ const TmaX tx,
                                                 __grid_constant__ const TmaW tg,
                                                 __grid_constant__ const TmaW tu,
                                                 __grid_constant__ const TmaDescriptor ts) {
  using C = Config<Stages>;
  using Pipeline = typename C::Pipeline;
  constexpr bool early_query = FFN_EARLY_BARRIER_QUERY && Variant == 10;
  constexpr bool deepgemm_scale_order = FFN_DEEPGEMM_SCALE_ORDER && Variant == 10;
  constexpr bool bare = Variant == 10 || Variant == 14 || Variant == 15 || Variant == 16;
  constexpr bool no_silu = bare || Variant == 12;
  constexpr bool silu_overlap = Variant != 0 && Variant != 6 && !no_silu;
  constexpr bool cross_overlap = Variant == 3 || Variant == 8 || Variant == 11 || Variant == 17 || Variant == 18;
  extern __shared__ __align__(128) unsigned char buf[];
  auto& sm = *reinterpret_cast<typename C::Storage*>(buf);
  int wg = threadIdx.x / 128;
  bool elected = elect_one_sync();
  bool leader = threadIdx.x % 128 < 32 && elected;
  typename Pipeline::Params pp{};
  pp.role = wg < 2 ? Pipeline::ThreadCategory::Consumer : Pipeline::ThreadCategory::Producer;
  pp.is_leader = wg == 2 && leader;
  // One TMA producer issues X, W and X-scale; all consumers release each stage.
  pp.num_producers = 1;
  pp.num_consumers = 256;
  pp.initializing_warp = 8;
  pp.transaction_bytes = 32768 + 128 * sizeof(float);
  Pipeline pipe(sm.pipeline, pp, Shape<_1, _1, _1>{});
  __syncthreads();
  auto sx = make_tensor(make_smem_ptr(sm.x), typename C::LayoutX{});
  auto sw = make_tensor(make_smem_ptr(sm.w), typename C::LayoutX{});
  int nk = __shfl_sync(0xffffffff, a.d / 128, 0);
  int nn = a.n / 128, tasks = ((a.m + 127) / 128) * nn;
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (leader) {
      auto state = cutlass::make_producer_start_state<Pipeline>();
      auto mx = tx.get_tma_tensor(make_shape(a.m, a.d));
      auto mg = tg.get_tma_tensor(make_shape(a.n, a.d));
      auto mu = tu.get_tma_tensor(make_shape(a.n, a.d));
      auto cx = tx.get_slice(Int<0>{}), cg = tg.get_slice(Int<0>{}), cu = tu.get_slice(Int<0>{});
      auto xdst = cx.partition_D(sx), gdst = cg.partition_D(sw), udst = cu.partition_D(sw);
      for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        auto tile = tile_coord<(Variant >= 2)>(task, (a.m + 127) / 128, nn);
        int tm = tile.m, tn = tile.n;
        auto gx = local_tile(mx, Shape<_128, _128>{}, make_coord(tm, _));
        auto gg = local_tile(mg, Shape<_128, _128>{}, make_coord(tn, _));
        auto gu = local_tile(mu, Shape<_128, _128>{}, make_coord(tn, _));
        auto xsrc = cx.partition_S(gx), gsrc = cg.partition_S(gg), usrc = cu.partition_S(gu);
        // gate
        for (int k = 0; k < nk; ++k) {
          pipe.producer_acquire(state);
          auto* b = pipe.producer_get_barrier(state);
          int s = state.index();
          copy(tx.with(*b), xsrc(_, _, _, k), xdst(_, _, _, s));
          copy(tg.with(*b), gsrc(_, _, _, k), gdst(_, _, _, s));
          SM90_TMA_LOAD_2D::copy(&ts, b, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL),
                                 sm.scale_x[s], tm * 128, k);
          ++state;
        }
        // up
        for (int k = 0; k < nk; ++k) {
          pipe.producer_acquire(state);
          auto* b = pipe.producer_get_barrier(state);
          int s = state.index();
          copy(tx.with(*b), xsrc(_, _, _, k), xdst(_, _, _, s));
          copy(tu.with(*b), usrc(_, _, _, k), udst(_, _, _, s));
          SM90_TMA_LOAD_2D::copy(&ts, b, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL),
                                 sm.scale_x[s], tm * 128, k);
          ++state;
        }
      }
      pipe.producer_tail(state);
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    typename C::Mma mma;
    auto thr = mma.get_slice(threadIdx.x);
    auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
    auto ra = thr.make_fragment_A(thr.partition_A(sx));
    auto rb = thr.make_fragment_B(thr.partition_B(sw));
    auto acc = thr.make_fragment_C(coord), part = thr.make_fragment_C(coord);
    // 同一份寄存器依次保存 G、SiLU(G)、H。
    auto pending = thr.make_fragment_C(coord);
    typename Pipeline::PipelineState state;
    cutlass::ConsumerToken next_full{cutlass::BarrierStatus::WaitAgain};
    bool has_pending = false;
    int old_tm = 0, old_tn = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<(Variant >= 2)>(task, (a.m + 127) / 128, nn);
      int tm = tile.m, tn = tile.n;
      // gate：完整归约，期间可写出上一任务的 H。
      clear(acc);
      next_full = {cutlass::BarrierStatus::WaitAgain};
      for (int k = 0; k < nk; ++k) {
        if (k % 256 == 0) load_weight_scales(sm, tn, k, nk, a);
        float early_ws, early_x0, early_x1;
        if constexpr (deepgemm_scale_order)
          early_ws = load_scale_shared(&sm.scale_g[k % 256]);
        if constexpr (early_query) pipe.consumer_wait(state, next_full);
        else pipe.consumer_wait(state);
        int s = state.index();
        if constexpr (deepgemm_scale_order) {
          early_x0 = load_scale_shared(&sm.scale_x[s][get<0>(coord(0))]);
          early_x1 = load_scale_shared(&sm.scale_x[s][get<0>(coord(2))]);
        }
        float sf0, sf1;
        mma.accumulate_ = GMMA::ScaleOut::Zero;
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          gemm(mma, ra(_, _, kk, s), rb(_, _, kk, s), part);
          mma.accumulate_ = GMMA::ScaleOut::One;
          if constexpr (deepgemm_scale_order) {
            if (kk == 0) {
              asm volatile("mul.f32 %0, %1, %2;"
                           : "=f"(sf0) : "f"(early_x0), "f"(early_ws));
              asm volatile("mul.f32 %0, %1, %2;"
                           : "=f"(sf1) : "f"(early_x1), "f"(early_ws));
            }
          }
        }
        warpgroup_commit_batch();
        if constexpr (deepgemm_scale_order) {
          // Products were calculated between the first two WGMMA calls.
        } else if constexpr (Variant == 16) {
          sf0 = a.limit; sf1 = a.limit;  // runtime constant; preserve FP32 FMA
        } else {
          float ws = sm.scale_g[k % 256];
          sf0 = sm.scale_x[s][get<0>(coord(0))] * ws;
          sf1 = sm.scale_x[s][get<0>(coord(2))] * ws;
        }
        if constexpr (cross_overlap) {
          if (has_pending) {
            if (k == 0) quant_row<0, Packed, (Variant == 8 || Variant == 11), (Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>(pending, coord, old_tm, old_tn, a, sm.quant_probe);
            if (k == 1) quant_row<1, Packed, (Variant == 8 || Variant == 11), (Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>(pending, coord, old_tm, old_tn, a, sm.quant_probe);
          }
        }
        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        pipe.consumer_release(state);
        ++state;
        if constexpr (early_query) {
          // Current part/scales are in registers; state now names the next K.
          // Never query beyond this gate/up loop, including nk == 1.
          next_full = pipe.consumer_try_wait(state, k + 1 == nk);
        }
        // Retain both scale loads and multiplications in the no-FMA control.
        // This adds one shared store per thread and K group to all three tests.
        if constexpr (Variant >= 14 && Variant <= 16) {
          float scale_check = sf0 + sf1;
          uint32_t check_addr = static_cast<uint32_t>(
              __cvta_generic_to_shared(sm.quant_probe + threadIdx.x));
          asm volatile("st.volatile.shared.f32 [%0], %1;"
                       : : "r"(check_addr), "f"(scale_check) : "memory");
#pragma unroll
          for (int i = 0; i < size(acc); ++i) asm volatile("" : : "f"(part(i)));
        }
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          if constexpr (Variant == 15) acc(i) = part(i);
          else acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
        }
      }
      if constexpr (cross_overlap) {
        if (has_pending && nk == 1) quant_row<1, Packed, (Variant == 8 || Variant == 11), (Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>(pending, coord, old_tm, old_tn, a, sm.quant_probe);
      }
      if constexpr (Variant == 9 || Variant == 12 || Variant == 13 || bare) {
        if constexpr (!bare) {
#pragma unroll
          for (int i = 0; i < size(acc); ++i) pending(i) = fminf(bf16(acc(i)), a.limit);
        }
        if (a.debug_g) {
#pragma unroll
          for (int i = 0; i < size(acc); ++i) {
            int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
            if (row < a.m) a.debug_g[row * a.n + col] = bf16(acc(i));
          }
        }
        if constexpr (bare) {
#pragma unroll
          for (int i = 0; i < size(acc); ++i) asm volatile("" : : "f"(acc(i)));
        }
      } else if constexpr (Variant == 6) {
        // Optional debug output makes the GEMM results observable to ptxas.
        // The measured path passes null debug pointers and executes no store.
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
          if (a.debug_g && row < a.m) a.debug_g[row * a.n + col] = bf16(acc(i));
          asm volatile("" : : "f"(acc(i)));
        }
      } else {
#pragma unroll
      for (int i = 0; i < size(acc); ++i) {
        int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
        float g = bf16(acc(i));
        if (a.debug_g && row < a.m) a.debug_g[row * a.n + col] = g;
        pending(i) = fminf(g, a.limit);
      }
      }
      if constexpr (!silu_overlap && Variant != 6 && !no_silu) {
        activate_row<0>(pending);
        activate_row<1>(pending);
      }

      // up：提交 WGMMA，在等待前处理已完成 gate 的 SiLU。
      clear(acc);
      next_full = {cutlass::BarrierStatus::WaitAgain};
      for (int k = 0; k < nk; ++k) {
        if (nk > 256 && k % 256 == 0) load_weight_scales(sm, tn, k, nk, a);
        float early_ws, early_x0, early_x1;
        if constexpr (deepgemm_scale_order)
          early_ws = load_scale_shared(&sm.scale_u[k % 256]);
        if constexpr (early_query) pipe.consumer_wait(state, next_full);
        else pipe.consumer_wait(state);
        int s = state.index();
        if constexpr (deepgemm_scale_order) {
          early_x0 = load_scale_shared(&sm.scale_x[s][get<0>(coord(0))]);
          early_x1 = load_scale_shared(&sm.scale_x[s][get<0>(coord(2))]);
        }
        float sf0, sf1;
        mma.accumulate_ = GMMA::ScaleOut::Zero;
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          gemm(mma, ra(_, _, kk, s), rb(_, _, kk, s), part);
          mma.accumulate_ = GMMA::ScaleOut::One;
          if constexpr (deepgemm_scale_order) {
            if (kk == 0) {
              asm volatile("mul.f32 %0, %1, %2;"
                           : "=f"(sf0) : "f"(early_x0), "f"(early_ws));
              asm volatile("mul.f32 %0, %1, %2;"
                           : "=f"(sf1) : "f"(early_x1), "f"(early_ws));
            }
          }
        }
        warpgroup_commit_batch();
        if constexpr (deepgemm_scale_order) {
          // Products were calculated between the first two WGMMA calls.
        } else if constexpr (Variant == 16) {
          sf0 = a.limit; sf1 = a.limit;  // runtime constant; preserve FP32 FMA
        } else {
          float ws = sm.scale_u[k % 256];
          sf0 = sm.scale_x[s][get<0>(coord(0))] * ws;
          sf1 = sm.scale_x[s][get<0>(coord(2))] * ws;
        }

        if constexpr (silu_overlap) {
          if (k == 0) activate_row<0>(pending);
          if (k == 1) activate_row<1>(pending);
        }

        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        pipe.consumer_release(state);
        ++state;
        if constexpr (early_query) {
          // Current part/scales are in registers; state now names the next K.
          // Never query beyond this gate/up loop, including nk == 1.
          next_full = pipe.consumer_try_wait(state, k + 1 == nk);
        }
        // Retain both scale loads and multiplications in the no-FMA control.
        // This adds one shared store per thread and K group to all three tests.
        if constexpr (Variant >= 14 && Variant <= 16) {
          float scale_check = sf0 + sf1;
          uint32_t check_addr = static_cast<uint32_t>(
              __cvta_generic_to_shared(sm.quant_probe + threadIdx.x));
          asm volatile("st.volatile.shared.f32 [%0], %1;"
                       : : "r"(check_addr), "f"(scale_check) : "memory");
#pragma unroll
          for (int i = 0; i < size(acc); ++i) asm volatile("" : : "f"(part(i)));
        }
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          if constexpr (Variant == 15) acc(i) = part(i);
          else acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
        }
      }
      if constexpr (silu_overlap) {
        if (nk == 1) activate_row<1>(pending);
      }

      // H = SiLU(gate) * up。
      if constexpr (Variant == 9 || Variant == 12 || Variant == 13 || bare) {
        if constexpr (Variant == 9 || Variant == 12) {
#pragma unroll
          for (int i = 0; i < size(acc); ++i) {
            float u = bf16(acc(i));
            pending(i) = bf16(pending(i) * fminf(fmaxf(u, -a.limit), a.limit));
            asm volatile("" : : "f"(pending(i)));
          }
        }
        if constexpr (Variant == 13) {
#pragma unroll
          for (int i = 0; i < size(acc); ++i) {
            asm volatile("" : : "f"(pending(i)), "f"(acc(i)));
          }
        }
        if (a.debug_u) {
#pragma unroll
          for (int i = 0; i < size(acc); ++i) {
            int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
            if (row < a.m) a.debug_u[row * a.n + col] = bf16(acc(i));
          }
        }
        if constexpr (!bare) {
          if (a.debug_h) {
#pragma unroll
            for (int i = 0; i < size(acc); ++i) {
              int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
              if (row < a.m) a.debug_h[row * a.n + col] = pending(i);
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < size(acc); ++i) asm volatile("" : : "f"(acc(i)));
        }
      } else if constexpr (Variant == 6) {
        // Keep the up GEMM and scale accumulation, but skip SiLU * up.
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
          if (a.debug_u && row < a.m) a.debug_u[row * a.n + col] = bf16(acc(i));
          asm volatile("" : : "f"(acc(i)));
        }
      } else {
#pragma unroll
      for (int i = 0; i < size(acc); ++i) {
        int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
        float u = bf16(acc(i));
        if (a.debug_u && row < a.m) a.debug_u[row * a.n + col] = u;
        pending(i) = bf16(pending(i) * fminf(fmaxf(u, -a.limit), a.limit));
        if (a.debug_h && row < a.m) a.debug_h[row * a.n + col] = pending(i);
        // Diagnostic: every H element remains observable to the compiler.
        // Empty asm emits no GPU instruction; this is not an output store.
        if constexpr (Variant == 4 || Variant == 5) asm volatile("" : : "f"(pending(i)));
      }
      }
      // Variant 4 has no output stores; Variant 5 only enables debug stores
      // for a separate bitwise audit of the same intermediate expressions.
      if constexpr (!cross_overlap && Variant != 4 && Variant != 5 && Variant != 6 && Variant != 9 && Variant != 12 && Variant != 13 && !bare) {
        quant_row<0, Packed, (Variant == 8 || Variant == 11), (Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>(pending, coord, tm, tn, a, sm.quant_probe);
        quant_row<1, Packed, (Variant == 8 || Variant == 11), (Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>(pending, coord, tm, tn, a, sm.quant_probe);
      }
      has_pending = true;
      old_tm = tm;
      old_tn = tn;
    }
    if constexpr (cross_overlap) {
      if (has_pending) {
        quant_row<0, Packed, (Variant == 8 || Variant == 11), (Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>(pending, coord, old_tm, old_tn, a, sm.quant_probe);
        quant_row<1, Packed, (Variant == 8 || Variant == 11), (Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>(pending, coord, old_tm, old_tn, a, sm.quant_probe);
      }
    }
  }
}
#include "ffn_v10_waves.cuh"

template <class Layout>
auto make_load(const Fp8* ptr, int rows, int cols, Layout layout) {
  auto g =
      make_tensor(make_gmem_ptr(ptr), make_layout(make_shape(rows, cols), make_stride(cols, _1{})));
  return make_tma_copy(SM90_TMA_LOAD{}, g, layout);
}
template <int Variant, bool Packed>
int launch(const FfnArgs& a, cudaStream_t stream) {
  using C = std::conditional_t<Variant == 10 && FFN_V10_BLOCK_M != 0,
      V10WaveConfig<(FFN_V10_BLOCK_M ? FFN_V10_BLOCK_M : 128), FFN_V10_STAGES>, Config<>>;
  auto layout = typename C::LayoutX{}(_, _, 0);
  auto weight_layout = typename C::LayoutW{}(_, _, 0);
  auto tx = make_load(a.x, a.m, a.d, layout);
  auto tg = make_load(a.wg, a.n, a.d, weight_layout);
  auto tu = make_load(a.wu, a.n, a.d, weight_layout);
  auto kernel = [&] {
    if constexpr (Variant == 10 && FFN_V10_BLOCK_M != 0)
      return fused_ffn_v10_waves<C::kBlockM, C::kStages, decltype(tx), decltype(tg)>;
    else return fused_ffn<Variant, C::kStages, Packed, decltype(tx), decltype(tg)>;
  }();
  auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  sizeof(typename C::Storage));
  if (err != cudaSuccess) return err;

  // Stream-ordered scratch also works under graph capture. Its lifetime is
  // bounded by the transpose and the fused kernel on this stream.
  int nk = a.d / 128;
  int padded_m = (a.m + 3) / 4 * 4;
  float* transposed = nullptr;
  err = cudaMallocAsync(&transposed, size_t(padded_m) * nk * sizeof(float), stream);
  if (err != cudaSuccess) return err;

  alignas(64) TmaDescriptor ts{};
  cuuint64_t dims[2] = {static_cast<cuuint64_t>(a.m), static_cast<cuuint64_t>(nk)};
  cuuint64_t strides[1] = {static_cast<cuuint64_t>(padded_m) * sizeof(float)};
  cuuint32_t box[2] = {C::kBlockM, 1}, element_strides[2] = {1, 1};
  CUresult descriptor_result = cuTensorMapEncodeTiled(
      &ts, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, transposed, dims, strides, box,
      element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (descriptor_result != CUDA_SUCCESS) {
    cudaFreeAsync(transposed, stream);
    return cudaErrorInvalidValue;
  }
  transpose_x_scales<<<dim3((nk + 31) / 32, (a.m + 31) / 32), dim3(32, 8), 0, stream>>>(
      a.sx, transposed, a.m, nk, padded_m);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    cudaFreeAsync(transposed, stream);
    return err;
  }
  int tasks = ((a.m + C::kBlockM - 1) / C::kBlockM) * (a.n / 128), blocks = tasks;
  if constexpr (Variant >= 2) blocks = tasks < 132 ? tasks : 132;
  kernel<<<blocks, 384, sizeof(typename C::Storage), stream>>>(a, tx, tg, tu, ts);
  err = cudaGetLastError();
  auto free_err = cudaFreeAsync(transposed, stream);
  return err != cudaSuccess ? err : free_err;
}
extern "C" int ffn_variant_count() { return 19; }
extern "C" int ffn_run(const FfnArgs* a, int variant, cudaStream_t stream) {
  if (!a || a->m <= 0 || a->d <= 0 || a->n <= 0 || a->d % 128 || a->n % 128 || !(a->limit > 0))
    return cudaErrorInvalidValue;
  const bool packed = (reinterpret_cast<uintptr_t>(a->out) & 1u) == 0;
  switch (variant) {
    case 0:
      return packed ? launch<0, true>(*a, stream) : launch<0, false>(*a, stream);
    case 1:
      return packed ? launch<1, true>(*a, stream) : launch<1, false>(*a, stream);
    case 2:
      return packed ? launch<2, true>(*a, stream) : launch<2, false>(*a, stream);
    case 3:
      return packed ? launch<3, true>(*a, stream) : launch<3, false>(*a, stream);
    // No output FP8 access in the diagnostic, so the packed specialization suffices.
    case 4:
      return launch<4, true>(*a, stream);
    case 5:
      return launch<5, true>(*a, stream);
    case 6:
      return launch<6, true>(*a, stream);
    case 8:
      return launch<8, true>(*a, stream);
    case 9:
      return launch<9, true>(*a, stream);
    case 10:
      return launch<10, true>(*a, stream);
    case 11:
      return launch<11, true>(*a, stream);
    case 12: return launch<12, true>(*a, stream); // no SiLU, keep multiply
    case 13: return launch<13, true>(*a, stream); // SiLU, no multiply
    case 14: return launch<14, true>(*a, stream); // scaled FFMA control
    case 15: return launch<15, true>(*a, stream); // same K groups, no FFMA
    case 16: return launch<16, true>(*a, stream); // runtime scale, FFMA retained
    case 17: return launch<17, true>(*a, stream); // quant + checksum + output
    case 18: return launch<18, true>(*a, stream); // same quant + checksum, no output
    default:
      return cudaErrorInvalidValue;
  }
}
// 对照 GEMM 的公共 epilogue，保留 Mini 的 BF16 舍入边界。
__global__ void epilogue(const __nv_bfloat16* gu, Fp8* out, float* scales, int m, int n,
                         float limit) {
  int row = blockIdx.x, group = blockIdx.y * 8 + threadIdx.x / 16;
  if (group >= n / 128) return;
  int col = group * 128 + (threadIdx.x % 16) * 8;
  union Vec {
    uint4 raw;
    __nv_bfloat16 vals[8];
  } gv, uv;
  gv.raw = *reinterpret_cast<const uint4*>(gu + row * (2 * n) + col);
  uv.raw = *reinterpret_cast<const uint4*>(gu + row * (2 * n) + n + col);
  float h[8], am = 1e-10f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float g = fminf(__bfloat162float(gv.vals[i]), limit);
    float u = fminf(fmaxf(__bfloat162float(uv.vals[i]), -limit), limit);
    h[i] = bf16(bf16(g / (1.0f + __expf(-g))) * u);
    am = fmaxf(am, fabsf(h[i]));
  }
  unsigned mask = __activemask();
#pragma unroll
  for (int d = 8; d; d /= 2) am = fmaxf(am, __shfl_xor_sync(mask, am, d, 16));
  float s = am / 448.0f;
  if (threadIdx.x % 16 == 0) scales[row * (n / 128) + group] = s;
  cutlass::Array<Fp8, 8> packed;
#pragma unroll
  for (int i = 0; i < 8; ++i) packed[i] = Fp8(fminf(fmaxf(h[i] / s, -448.0f), 448.0f));
  *reinterpret_cast<uint64_t*>(out + row * n + col) = *reinterpret_cast<uint64_t*>(&packed);
}
extern "C" int ffn_epilogue(const void* gu, void* out, float* scale, int m, int n, float limit,
                            cudaStream_t stream) {
  if (m <= 0 || n <= 0 || n % 128) return cudaErrorInvalidValue;
  epilogue<<<dim3(m, (n / 128 + 7) / 8), 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(gu), static_cast<Fp8*>(out), scale, m, n, limit);
  return cudaGetLastError();
}
