#include "gemm_kstage.h"
#include "tile_order.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <type_traits>

using namespace cute;
using Fp8 = cutlass::float_e4m3_t;
using Bf16 = cutlass::bfloat16_t;

// OutputMode: 0 = producer store using X; 1 = separate output, immediate wait;
// 2 = separate output, deferred wait; 3 = deferred wait with two issuing threads.
// 4 = separate output, producer store with READY/FREE arrive-sync handoffs.
// 5 = one consumer issuer reuses a 16 KiB buffer for the two N64 halves.
// 6 = warp 9 stores WG0 then WG1 through one 16 KiB slot using mbarriers.
// 8 = same protocol, explicitly broadcast the WG index within each warp.
// 9 = mode 8 with a private weight-scale cache and named barrier per math WG.
// 10 = mode 9 with WG-local output sync followed by one filled arrival.
// Mode 10 is diagnostic only: H200 racecheck reports output-slot WAW hazards.
// Keep mode 9 as the validated baseline; no timing result is accepted for 10.
// 11 = mode 9 with warp-uniform A/B descriptor bases, as in DeepGEMM.
// 12 = mode 11, explicit descriptor offsets and direct CuTe MMA atom calls.
// 13 = mode 11, B scales before full wait and A scales before WGMMA fence.
// 14 = both changes. Modes 12..14 keep the validated mode 9 output protocol.
// 15 = mode 12 with packed BF16 SiLU(G) retained across U, then one H output.
// Mode 7 was an experimental named-barrier control, withdrawn after racecheck.
template <int Chunks, int Stages, int OutputMode = 0>
struct KStageConfig {
  static_assert(Chunks == 1 || Chunks == 2);
  using Layout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{},
      Shape<_128, _128, Int<Chunks * Stages>>{}));
  // Each half of the output has 64 BF16 columns, i.e. a 128-byte inner box.
  // GMMA atoms carry a byte-pointer swizzle flag. Convert it before evaluating
  // offsets as BF16 element indices (otherwise Swizzle acts on the wrong bits).
  using OutputLayout = decltype(as_position_independent_swizzle_layout(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<Bf16>{}, Shape<_128, _64>{})));
  using Mma = decltype(make_tiled_mma(SM90_64x128x32_F32E4M3E4M3_SS_TN<>{},
      cute::Layout<Shape<_2, _1, _1>>{}));
  using Pipeline = cutlass::PipelineTmaAsync<Stages>;
  static constexpr bool FusedSilu = OutputMode == 15;
  static constexpr bool DirectDesc = OutputMode == 12 || OutputMode == 14 || FusedSilu;
  static constexpr bool EarlyScale = OutputMode == 13 || OutputMode == 14;
  static constexpr bool UniformDesc = OutputMode >= 11 && OutputMode <= 15;
  static constexpr bool SingleOutputArrive = OutputMode == 10;
  static constexpr bool WgScales = OutputMode == 9 || SingleOutputArrive || UniformDesc;
  static constexpr bool WgOutput = OutputMode == 6 || OutputMode == 8 || WgScales;
  static constexpr int ScaleCopies = WgScales ? 2 : 1;
  using WgOutputLayout = decltype(as_position_independent_swizzle_layout(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<Bf16>{}, Shape<_64, _64>{})));
  static constexpr int OutputElements = 128 * (OutputMode == 5 || WgOutput ? 64 : 128);
  struct InputStorage {
    alignas(1024) Fp8 x[cosize_v<Layout>];
    alignas(1024) Fp8 w[cosize_v<Layout>];
    alignas(128) float sx[Chunks * Stages][128];
    float sg[ScaleCopies * 256], su[ScaleCopies * 256];
    typename Pipeline::SharedStorage pipeline;
  };
  struct SeparateStorage : InputStorage {
    // Zero swizzle base phase, matching the position-independent OutputLayout.
    alignas(1024) Bf16 output[OutputElements];
  };
  struct WgOutputStorage : InputStorage {
    // Control words fit into InputStorage's alignment padding.
    alignas(8) cutlass::arch::ClusterBarrier grant[2], filled;
    alignas(1024) Bf16 output[OutputElements];
  };
  using Storage = std::conditional_t<WgOutput, WgOutputStorage,
      std::conditional_t<OutputMode == 0, InputStorage, SeparateStorage>>;
  static_assert(sizeof(Storage) <= 227 * 1024);
};

// Same atom and argument expansion as DeepGEMM's FP8MMA wrapper. Layout and
// output ownership still come from CuTe; only descriptor arithmetic is explicit.
template <class Part, size_t... I>
CUTE_DEVICE void kstage_wgmma(uint64_t const& a_desc, uint64_t const& b_desc,
                             Part& part, bool accumulate, cute::index_sequence<I...>) {
  SM90::GMMA::MMA_64x128x32_F32E4M3E4M3_SS_TN<>::fma(
      a_desc, b_desc, part(I)..., accumulate ? GMMA::ScaleOut::One : GMMA::ScaleOut::Zero);
}

CUTE_DEVICE float kstage_ld_scale(float const* ptr) {
  float value;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(value) : "l"(__cvta_generic_to_shared(ptr)));
  return value;
}

// Match the existing BF16 FFN boundaries: GEMM -> BF16 -> clamp -> SiLU
// -> BF16 -> multiply -> BF16. The packed gate needs 32 registers, not 64.
__device__ __forceinline__ float kstage_gate_activation(float x) {
  x = fminf(__bfloat162float(__float2bfloat16_rn(x)), 10.0f);
  return __fdividef(x, 1.0f + __expf(-x));
}
__device__ __forceinline__ float kstage_up_value(float x) {
  return fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(x)), -10.0f), 10.0f);
}

__global__ void kstage_swiglu_bf16(const __nv_bfloat16* g, const __nv_bfloat16* u,
                                 __nv_bfloat16* h, int m, int n, int stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < m * n) {
    int src = (i / n) * stride + i % n;
    float gate = __bfloat162float(__float2bfloat16_rn(kstage_gate_activation(__bfloat162float(g[src]))));
    h[i] = __float2bfloat16_rn(gate * kstage_up_value(__bfloat162float(u[src])));
  }
}

extern "C" int gemm_kstage_swiglu(const void* g, const void* u, void* h,
                                   int m, int n, int stride, cudaStream_t stream) {
  if (!g || !u || !h || m <= 0 || n <= 0 || stride < n) return cudaErrorInvalidValue;
  kstage_swiglu_bf16<<<(m * n + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(g), static_cast<const __nv_bfloat16*>(u),
      static_cast<__nv_bfloat16*>(h), m, n, stride);
  return cudaGetLastError();
}

// Output participants execute different producer/consumer code paths, so use
// barrier.sync/arrive, NOT bar.sync/arrive (the .aligned shorthand).
// Default: 256 math threads + producer's first warp. Hardware IDs 9/10 are
// READY/FREE; shared weight scales use CUTLASS user barrier 0 (hardware 8).
// Mode 9 has no named output barriers: hardware 8/9 belong to WG0/WG1 scales.
// Mode 10 additionally uses hardware 10/11 for WG-local output publication.
template <int Threads = 288, int Id = 9>
__device__ __forceinline__ void output_sync() {
  asm volatile("barrier.sync %0, %1;" :: "n"(Id), "n"(Threads) : "memory");
}
template <int Id>
__device__ __forceinline__ void output_arrive() {
  asm volatile("barrier.arrive %0, 288;" :: "n"(Id) : "memory");
}

__global__ void kstage_transpose_scales(const float* src, float* dst, int m, int nk, int pm) {
  __shared__ float tile[32][33];
  int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8)
    if (x < nk && y + j < m) tile[threadIdx.y + j][threadIdx.x] = src[size_t(y + j) * nk + x];
  __syncthreads();
  int row = blockIdx.y * 32 + threadIdx.x, k = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
  for (int j = 0; j < 32; j += 8)
    if (row < m && k + j < nk) dst[size_t(k + j) * pm + row] = tile[threadIdx.x][threadIdx.y + j];
}

template <int Chunks, int Stages, bool Tail, int OutputMode, class Tma>
__global__ __launch_bounds__(384) void gemm_kstage(
    GemmKStageArgs a, __grid_constant__ const Tma tx,
    __grid_constant__ const Tma tg, __grid_constant__ const Tma tu,
    __grid_constant__ const TmaDescriptor ts,
    __grid_constant__ const TmaDescriptor og, __grid_constant__ const TmaDescriptor ou) {
  using C = KStageConfig<Chunks, Stages, OutputMode>;
  using Pipeline = typename C::Pipeline;
  extern __shared__ __align__(1024) unsigned char buffer[];
  auto& sm = *reinterpret_cast<typename C::Storage*>(buffer);
  int wg = threadIdx.x / 128;
  if constexpr (OutputMode == 8 || C::WgScales) wg = __shfl_sync(0xffffffff, wg, 0);
  bool elected = elect_one_sync();
  bool leader = threadIdx.x % 128 < 32 && elected;
  typename Pipeline::Params pp{};
  pp.role = wg < 2 ? Pipeline::ThreadCategory::Consumer : Pipeline::ThreadCategory::Producer;
  pp.is_leader = wg == 2 && leader;
  pp.num_producers = 1;
  pp.num_consumers = 256;
  pp.initializing_warp = 8;
  // All K128 X/W/scale copies in a K256 stage complete the same full barrier.
  pp.transaction_bytes = Chunks * (2 * 128 * 128 + 128 * sizeof(float));
  Pipeline pipe(sm.pipeline, pp, Shape<_1, _1, _1>{});
  if constexpr (C::WgOutput) {
    if (threadIdx.x == 256) {
      sm.grant[0].init(1);
      sm.grant[1].init(1);
      sm.filled.init(C::SingleOutputArrive ? 1 : 128);  // No transaction bytes.
    }
  }
  __syncthreads();
  auto sx = make_tensor(make_smem_ptr(sm.x), typename C::Layout{});
  auto sw = make_tensor(make_smem_ptr(sm.w), typename C::Layout{});
  int nk = __shfl_sync(0xffffffff, a.d / 128, 0);
  int mm = (a.m + 127) / 128, nn = a.n / 128, tasks = mm * nn;
  // Separate output lets the producer prefetch the next GEMM throughout R2S/S2G.
  auto* output = [&] {
    if constexpr (OutputMode == 0) return reinterpret_cast<__nv_bfloat16*>(sm.x);
    else return reinterpret_cast<__nv_bfloat16*>(sm.output);
  }();
  bool store_issuer = threadIdx.x < (OutputMode == 3 ? 2 : 1);
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if constexpr (C::WgOutput) {
      if (threadIdx.x >= 288 && threadIdx.x < 320) {
        // Keep the bulk-group issuer separate from the input pipeline leader:
        // input producer_acquire must not block output grants (or vice versa).
        uint32_t filled_phase = 0;
        for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
          auto tile = tile_coord<true>(task, mm, nn);
#pragma unroll
          for (int kind = 0; kind < 2; ++kind) {
            if constexpr (C::FusedSilu) if (kind == 0) continue;
#pragma unroll
            for (int owner = 0; owner < 2; ++owner) {
              if (elected) {
                sm.grant[owner].arrive();
                sm.filled.wait(filled_phase);
                filled_phase ^= 1;
                const auto* desc = kind == 0 ? &og : &ou;
                SM90_TMA_STORE_2D::copy(desc, output,
                    tile.n * 128, tile.m * 128 + owner * 64);
                SM90_TMA_STORE_2D::copy(desc, output + 64 * 64,
                    tile.n * 128 + 64, tile.m * 128 + owner * 64);
                tma_store_arrive();
                tma_store_wait<0>();  // Finish source reads before the next grant.
              }
              // Keep the output warp together across successive handoffs.
              __syncwarp();
            }
          }
        }
        if (elected) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        return;
      }
    }
    if (threadIdx.x >= 288) return;
    auto state = cutlass::make_producer_start_state<Pipeline>();
    auto mx = tx.get_tma_tensor(make_shape(a.m, a.d));
    auto mg = tg.get_tma_tensor(make_shape(a.n, a.d));
    auto mu = tu.get_tma_tensor(make_shape(a.n, a.d));
    auto cx = tx.get_slice(Int<0>{}), cg = tg.get_slice(Int<0>{}), cu = tu.get_slice(Int<0>{});
    auto xd = cx.partition_D(sx), gd = cg.partition_D(sw), ud = cu.partition_D(sw);
    bool output_pending = false;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<true>(task, mm, nn);
      auto xs = cx.partition_S(local_tile(mx, Shape<_128, _128>{}, make_coord(tile.m, _)));
      auto gs = cg.partition_S(local_tile(mg, Shape<_128, _128>{}, make_coord(tile.n, _)));
      auto us = cu.partition_S(local_tile(mu, Shape<_128, _128>{}, make_coord(tile.n, _)));
#pragma unroll
      for (int kind = 0; kind < 2; ++kind) {
        if (leader) {
          for (int k = 0; k < nk; k += Chunks) {
            pipe.producer_acquire(state);
            auto* barrier = pipe.producer_get_barrier(state);
            int slot = state.index() * Chunks;
#pragma unroll
            for (int half = 0; half < Chunks; ++half) {
              // Even the final out-of-range K128 half is copied (TMA zero fill),
              // so the transaction-byte count stays constant for every stage.
              copy(tx.with(*barrier), xs(_, _, _, k + half), xd(_, _, _, slot + half));
              if (kind == 0) copy(tg.with(*barrier), gs(_, _, _, k + half), gd(_, _, _, slot + half));
              else copy(tu.with(*barrier), us(_, _, _, k + half), ud(_, _, _, slot + half));
              SM90_TMA_LOAD_2D::copy(&ts, barrier, uint64_t(TMA::CacheHintSm90::EVICT_NORMAL),
                                    sm.sx[slot + half], tile.m * 128, k + half);
            }
            ++state;
          }
        }
        if constexpr (OutputMode == 0) {
          output_sync();  // All input reads complete before X is repurposed.
          output_sync();  // All consumer stores/proxy fences published.
          if (leader) {
            const auto* desc = kind == 0 ? &og : &ou;
            SM90_TMA_STORE_2D::copy(desc, output, tile.n * 128, tile.m * 128);
            SM90_TMA_STORE_2D::copy(desc, output + 128 * 64, tile.n * 128 + 64, tile.m * 128);
            tma_store_arrive();
            tma_store_wait<0>();  // Source-read completion makes X reusable.
          }
          output_sync();
        } else if constexpr (OutputMode == 4) {
          // Prefetch this GEMM first, while the previous output is in flight.
          // FREE (user ID 2 / hardware 10) releases the previous output slot.
          if (output_pending) {
            if (leader) tma_store_wait<0>();
            output_arrive<10>();
          }
          // READY (user ID 1 / hardware 9) waits for consumers' R2S/fences.
          output_sync<288, 9>();
          if (leader) {
            const auto* desc = kind == 0 ? &og : &ou;
            SM90_TMA_STORE_2D::copy(desc, output, tile.n * 128, tile.m * 128);
            SM90_TMA_STORE_2D::copy(desc, output + 128 * 64, tile.n * 128 + 64, tile.m * 128);
            tma_store_arrive();
          }
          output_pending = true;
        }
      }
    }
    if constexpr (OutputMode == 4) {
      if (output_pending) {
        if (leader) tma_store_wait<0>();
        output_arrive<10>();
      }
    }
    if (leader) {
      pipe.producer_tail(state);
      // Also complete global stores before the issuing thread exits.
      if constexpr (OutputMode == 0 || OutputMode == 4)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    typename C::Mma mma;
    auto thr = mma.get_slice(threadIdx.x);
    auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
    auto uniform_fragment = [](auto fragment) {
      if constexpr (C::UniformDesc) {
        // The SS descriptors are identical within each warp. Publish that
        // fact to the compiler without changing per-thread C ownership.
        auto desc = fragment.data().desc_;
        desc.reg32_[0] = __shfl_sync(0xffffffff, desc.reg32_[0], 0);
        desc.reg32_[1] = __shfl_sync(0xffffffff, desc.reg32_[1], 0);
        return make_tensor(GMMA::DescriptorIterator{desc}, fragment.layout());
      } else {
        return fragment;
      }
    };
    auto ra = uniform_fragment(thr.make_fragment_A(thr.partition_A(sx)));
    auto rb = uniform_fragment(thr.make_fragment_B(thr.partition_B(sw)));
    auto a_desc = ra.data().desc_, b_desc = rb.data().desc_;
    const uint32_t a_base_lo = a_desc.reg32_[0], b_base_lo = b_desc.reg32_[0];
    auto part = thr.make_fragment_C(coord), acc = thr.make_fragment_C(coord);
    uint32_t gate_packed[C::FusedSilu ? 32 : 1];
    static_assert(size(part) == 64);
    typename Pipeline::PipelineState state;
    bool output_pending = false;
    uint32_t grant_phase = 0;
    float* sg = sm.sg + (C::WgScales ? wg * 256 : 0);
    float* su = sm.su + (C::WgScales ? wg * 256 : 0);
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<true>(task, mm, nn);
#pragma unroll
      for (int kind = 0; kind < 2; ++kind) {
        clear(acc);
        cutlass::ConsumerToken next_full{cutlass::BarrierStatus::WaitAgain};
        for (int k = 0; k < nk; k += Chunks) {
          if ((kind == 0 || nk > 256) && k % 256 == 0) {
            if constexpr (C::WgScales) {
              // Protect only this WG's old readers before reusing its cache.
              // B data remains shared; each WG duplicates the small B scales.
              cutlass::arch::NamedBarrier::sync(128, wg);
              int lane = threadIdx.x % 128;
#pragma unroll
              for (int offset = 0; offset < 256; offset += 128) {
                int i = k + lane + offset;
                if (i < nk) {
                  sg[lane + offset] = a.sg[size_t(tile.n) * nk + i];
                  su[lane + offset] = a.su[size_t(tile.n) * nk + i];
                }
              }
              cutlass::arch::NamedBarrier::sync(128, wg);
            } else {
              cutlass::arch::NamedBarrier::sync(256, 0);
              int i = k + threadIdx.x;
              if (i < nk) {
                sg[threadIdx.x] = a.sg[size_t(tile.n) * nk + i];
                su[threadIdx.x] = a.su[size_t(tile.n) * nk + i];
              }
              cutlass::arch::NamedBarrier::sync(256, 0);
            }
          }
          float b_scale[Chunks];
          if constexpr (C::EarlyScale) {
            // The WG-local cache is already published. These reads do not
            // depend on this input stage, unlike the A scales below.
#pragma unroll
            for (int half = 0; half < Chunks; ++half) {
              if constexpr (Tail) if (k + half >= nk) break;
              b_scale[half] = kstage_ld_scale((kind == 0 ? sg : su) + (k + half) % 256);
            }
          }
          pipe.consumer_wait(state, next_full);
          int slot = state.index() * Chunks;
          const uint32_t a_stage_lo = a_base_lo + slot * (128 * 128 / 16);
          const uint32_t b_stage_lo = b_base_lo + slot * (128 * 128 / 16);
#pragma unroll
          for (int half = 0; half < Chunks; ++half) {
            if constexpr (Tail) if (k + half >= nk) break;
            float a_scale_0, a_scale_1;
            if constexpr (C::EarlyScale) {
              // The full barrier covers this K128's A-scale TMA. Read before
              // WGMMA fence; keep the input slot until both K128 waves finish.
              a_scale_0 = kstage_ld_scale(&sm.sx[slot + half][get<0>(coord(0))]);
              a_scale_1 = kstage_ld_scale(&sm.sx[slot + half][get<0>(coord(2))]);
            }
            mma.accumulate_ = GMMA::ScaleOut::Zero;
            warpgroup_fence_operand(part);
            warpgroup_arrive();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if constexpr (C::DirectDesc) {
                a_desc.reg32_[0] = a_stage_lo + half * (128 * 128 / 16) + kk * (32 / 16);
                b_desc.reg32_[0] = b_stage_lo + half * (128 * 128 / 16) + kk * (32 / 16);
                kstage_wgmma(a_desc, b_desc, part, kk != 0, cute::make_index_sequence<64>{});
              } else {
                gemm(mma, ra(_, _, kk, slot + half), rb(_, _, kk, slot + half), part);
                mma.accumulate_ = GMMA::ScaleOut::One;
              }
            }
            warpgroup_commit_batch();
            float sf0, sf1;
            if constexpr (!C::EarlyScale) {
              float ws = kind == 0 ? sg[(k + half) % 256] : su[(k + half) % 256];
              sf0 = sm.sx[slot + half][get<0>(coord(0))] * ws;
              sf1 = sm.sx[slot + half][get<0>(coord(2))] * ws;
            }
            warpgroup_wait<0>();
            warpgroup_fence_operand(part);
            if constexpr (C::EarlyScale) {
              // As in DeepGEMM, products depend on scale loads, not on part.
              // ptxas may schedule these before the wait; inspect real SASS.
              sf0 = a_scale_0 * b_scale[half];
              sf1 = a_scale_1 * b_scale[half];
            }
            if constexpr (!Tail) {
              if (half == Chunks - 1) {
                pipe.consumer_release(state);
                ++state;
                next_full = pipe.consumer_try_wait(state, k + Chunks >= nk);
              }
            }
#pragma unroll
            for (int i = 0; i < size(acc); ++i)
              acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
          }
          if constexpr (Tail) {
            pipe.consumer_release(state);
            ++state;
            next_full = pipe.consumer_try_wait(state, k + Chunks >= nk);
          }
        }
        if constexpr (C::FusedSilu) {
          if (kind == 0) {
#pragma unroll
            for (int i = 0; i < 64; i += 2) {
              __nv_bfloat162 pair = __floats2bfloat162_rn(
                  kstage_gate_activation(acc(i)), kstage_gate_activation(acc(i + 1)));
              gate_packed[i / 2] = *reinterpret_cast<uint32_t*>(&pair);
            }
            continue;  // No G output grant, shared store, or TMA transaction.
          }
#pragma unroll
          for (int i = 0; i < 64; i += 2) {
            __nv_bfloat162 pair = *reinterpret_cast<__nv_bfloat162*>(&gate_packed[i / 2]);
            float2 gate = __bfloat1622float2(pair);
            acc(i) = gate.x * kstage_up_value(acc(i));
            acc(i + 1) = gate.y * kstage_up_value(acc(i + 1));
          }
        }
        if constexpr (C::WgOutput) {
          sm.grant[wg].wait(grant_phase);
          grant_phase ^= 1;
#pragma unroll
          for (int i = 0; i < size(acc); i += 2) {
            int row = get<0>(coord(i)) - wg * 64, col = get<1>(coord(i));
            int offset = (col / 64) * (64 * 64) + typename C::WgOutputLayout{}(row, col % 64);
            *reinterpret_cast<__nv_bfloat162*>(output + offset) =
                __floats2bfloat162_rn(acc(i), acc(i + 1));
          }
          tma_store_fence();  // Every writer publishes to the TMA async proxy.
          if constexpr (C::SingleOutputArrive) {
            // Only this WG participates. The leader publishes after all writers
            // have completed their stores and proxy fences (scale IDs are 0/1).
            // Producer warps never execute this instruction: use the
            // unaligned PTX form rather than bar.sync's CTA-wide promise.
            asm volatile("barrier.sync %0, 128;" :: "r"(wg + 10) : "memory");
            if (leader) sm.filled.arrive();
          } else {
            sm.filled.arrive();
          }
          // The shared copy now owns the result; registers can be reused without
          // waiting for S2G. The output issuer releases the slot after wait.read.
          continue;
        }
        if constexpr (OutputMode == 5) {
#pragma unroll
          for (int output_half = 0; output_half < 2; ++output_half) {
            // Reuse the same N64 buffer only after the previous TMA source read.
            // The final (right-half) store overlaps the next GEMM.
            if (store_issuer) tma_store_wait<0>();
            output_sync<256>();
#pragma unroll
            for (int i = 0; i < size(acc); i += 2) {
              int row = get<0>(coord(i)), col = get<1>(coord(i));
              if (col / 64 == output_half) {
                int offset = typename C::OutputLayout{}(row, col % 64);
                *reinterpret_cast<__nv_bfloat162*>(output + offset) =
                    __floats2bfloat162_rn(acc(i), acc(i + 1));
              }
            }
            tma_store_fence();
            output_sync<256>();
            if (store_issuer) {
              const auto* desc = kind == 0 ? &og : &ou;
              SM90_TMA_STORE_2D::copy(desc, output, tile.n * 128 + output_half * 64, tile.m * 128);
              tma_store_arrive();
            }
          }
          continue;
        }
        if constexpr (OutputMode == 0) {
          output_sync();
        } else if constexpr (OutputMode == 4) {
          if (output_pending) output_sync<288, 10>();
        } else {
          // Each issuer waits for its own previous group before anyone may
          // overwrite output. The preceding GEMM has overlapped that transfer.
          if (store_issuer) tma_store_wait<0>();
          output_sync<256>();
        }
#pragma unroll
        for (int i = 0; i < size(acc); i += 2) {
          int row = get<0>(coord(i)), col = get<1>(coord(i));
          int offset = (col / 64) * (128 * 64) + typename C::OutputLayout{}(row, col % 64);
          *reinterpret_cast<__nv_bfloat162*>(output + offset) = __floats2bfloat162_rn(acc(i), acc(i + 1));
        }
        tma_store_fence();
        if constexpr (OutputMode == 0) {
          output_sync();
          output_sync();  // Producer's TMA reads must finish before the next GEMM.
        } else if constexpr (OutputMode == 4) {
          output_arrive<9>();
          output_pending = true;
        } else {
          output_sync<256>();
          if (store_issuer) {
            const auto* desc = kind == 0 ? &og : &ou;
            if constexpr (OutputMode == 3) {
              // Lanes 0 and 1 each own one copy and one per-thread bulk group.
              SM90_TMA_STORE_2D::copy(desc, output + threadIdx.x * 128 * 64,
                                    tile.n * 128 + threadIdx.x * 64, tile.m * 128);
            } else {
              SM90_TMA_STORE_2D::copy(desc, output, tile.n * 128, tile.m * 128);
              SM90_TMA_STORE_2D::copy(desc, output + 128 * 64, tile.n * 128 + 64, tile.m * 128);
            }
            tma_store_arrive();
            if constexpr (OutputMode == 1) tma_store_wait<0>();
          }
          if constexpr (OutputMode == 1) output_sync<256>();
        }
      }
    }
    // .read only releases the shared source; also drain global writes on exit.
    if constexpr (OutputMode == 4) {
      if (output_pending) output_sync<288, 10>();
    } else if constexpr (OutputMode != 0 && !C::WgOutput)
      if (store_issuer) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
}

template <int Chunks, int Stages, int OutputMode = 0>
int launch_kstage(const GemmKStageArgs& a, cudaStream_t stream) {
  using C = KStageConfig<Chunks, Stages, OutputMode>;
  auto layout = typename C::Layout{}(_, _, 0);
  auto make_load = [&](const Fp8* ptr, int rows) {
    auto g = make_tensor(make_gmem_ptr(ptr), make_layout(make_shape(rows, a.d), make_stride(a.d, _1{})));
    return make_tma_copy(SM90_TMA_LOAD{}, g, layout);
  };
  auto tx = make_load(a.x, a.m), tg = make_load(a.wg, a.n), tu = make_load(a.wu, a.n);
  int nk = a.d / 128, pm = (a.m + 3) / 4 * 4;
  alignas(64) TmaDescriptor ts{}, og{}, ou{};
  auto encode = [](TmaDescriptor* desc, void* ptr, CUtensorMapDataType dtype,
                   uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1,
                   CUtensorMapSwizzle swizzle) {
    cuuint64_t dims[] = {d0, d1}, strides[] = {stride};
    cuuint32_t box[] = {b0, b1}, element_strides[] = {1, 1};
    return cuTensorMapEncodeTiled(desc, dtype, 2, ptr, dims, strides, box, element_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  };
  if (encode(&ts, a.sx_transposed, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, a.m, nk, pm * 4, 128, 1,
             CU_TENSOR_MAP_SWIZZLE_NONE) != CUDA_SUCCESS ||
      encode(&og, C::FusedSilu ? a.up : a.gate, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a.n, a.m, a.n * 2, 64, C::WgOutput ? 64 : 128,
             CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS ||
      encode(&ou, a.up, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a.n, a.m, a.n * 2, 64, C::WgOutput ? 64 : 128,
             CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS) return cudaErrorInvalidValue;
  kstage_transpose_scales<<<dim3((nk + 31) / 32, (a.m + 31) / 32), dim3(32, 8), 0, stream>>>(
      a.sx, a.sx_transposed, a.m, nk, pm);
  auto err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  auto kernel = nk % Chunks ? gemm_kstage<Chunks, Stages, true, OutputMode, decltype(tx)> :
                              gemm_kstage<Chunks, Stages, false, OutputMode, decltype(tx)>;
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(typename C::Storage));
  if (err != cudaSuccess) return err;
  int tasks = ((a.m + 127) / 128) * (a.n / 128);
  kernel<<<tasks < 132 ? tasks : 132, 384, sizeof(typename C::Storage), stream>>>(a, tx, tg, tu, ts, og, ou);
  return cudaGetLastError();
}

extern "C" int gemm_kstage_run(const GemmKStageArgs* a, int variant, cudaStream_t stream) {
  if (!a || a->m <= 0 || a->n <= 0 || a->d <= 0 || a->n % 128 || a->d % 128 ||
      (!a->gate && variant != 19) || !a->up || !a->sx_transposed) return cudaErrorInvalidValue;
  switch (variant) {
    case 0: return launch_kstage<1, 5>(*a, stream);
    case 1: return launch_kstage<1, 6>(*a, stream);
    case 2: return launch_kstage<2, 3>(*a, stream);
    case 3: return launch_kstage<2, 2>(*a, stream);
    case 4: return launch_kstage<2, 2, 1>(*a, stream);
    case 5: return launch_kstage<2, 2, 2>(*a, stream);
    case 6: return launch_kstage<2, 2, 3>(*a, stream);
    case 7: return launch_kstage<2, 2, 4>(*a, stream);
    case 8: return launch_kstage<2, 2, 5>(*a, stream);
    case 9: return launch_kstage<2, 3, 5>(*a, stream);
    case 10: return launch_kstage<2, 3, 6>(*a, stream);
    case 12: return launch_kstage<2, 3, 8>(*a, stream);
    case 13: return launch_kstage<2, 3, 9>(*a, stream);
    case 14: return launch_kstage<2, 3, 10>(*a, stream);
    case 15: return launch_kstage<2, 3, 11>(*a, stream);
    case 16: return launch_kstage<2, 3, 12>(*a, stream);
    case 17: return launch_kstage<2, 3, 13>(*a, stream);
    case 18: return launch_kstage<2, 3, 14>(*a, stream);
    case 19: return launch_kstage<2, 3, 15>(*a, stream);
    default: return cudaErrorInvalidValue;
  }
}
