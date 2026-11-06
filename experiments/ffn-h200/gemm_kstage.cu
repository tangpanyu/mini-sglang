#include "gemm_kstage.h"
#include "tile_order.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <cutlass/arch/reg_reconfig.h>

using namespace cute;
using Fp8 = cutlass::float_e4m3_t;
using Bf16 = cutlass::bfloat16_t;

template <int Chunks, int Stages>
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
  struct Storage {
    alignas(1024) Fp8 x[cosize_v<Layout>];
    alignas(1024) Fp8 w[cosize_v<Layout>];
    alignas(128) float sx[Chunks * Stages][128];
    float sg[256], su[256];
    typename Pipeline::SharedStorage pipeline;
  };
  static_assert(sizeof(Storage) <= 227 * 1024);
};

// 256 math threads and the producer's first warp participate. Other producer
// warps retire after releasing their registers. IDs 0/8 are reserved by CUTLASS.
__device__ __forceinline__ void output_sync() {
  asm volatile("bar.sync 9, 288;" ::: "memory");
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

template <int Chunks, int Stages, bool Tail, class Tma>
__global__ __launch_bounds__(384) void gemm_kstage(
    GemmKStageArgs a, __grid_constant__ const Tma tx,
    __grid_constant__ const Tma tg, __grid_constant__ const Tma tu,
    __grid_constant__ const TmaDescriptor ts,
    __grid_constant__ const TmaDescriptor og, __grid_constant__ const TmaDescriptor ou) {
  using C = KStageConfig<Chunks, Stages>;
  using Pipeline = typename C::Pipeline;
  extern __shared__ __align__(1024) unsigned char buffer[];
  auto& sm = *reinterpret_cast<typename C::Storage*>(buffer);
  int wg = threadIdx.x / 128;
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
  __syncthreads();
  auto sx = make_tensor(make_smem_ptr(sm.x), typename C::Layout{});
  auto sw = make_tensor(make_smem_ptr(sm.w), typename C::Layout{});
  int nk = __shfl_sync(0xffffffff, a.d / 128, 0);
  int mm = (a.m + 127) / 128, nn = a.n / 128, tasks = mm * nn;
  // Reuse the first 32 KiB of X only after both math WGs finish this GEMM.
  auto* output = reinterpret_cast<__nv_bfloat16*>(sm.x);
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x >= 288) return;
    auto state = cutlass::make_producer_start_state<Pipeline>();
    auto mx = tx.get_tma_tensor(make_shape(a.m, a.d));
    auto mg = tg.get_tma_tensor(make_shape(a.n, a.d));
    auto mu = tu.get_tma_tensor(make_shape(a.n, a.d));
    auto cx = tx.get_slice(Int<0>{}), cg = tg.get_slice(Int<0>{}), cu = tu.get_slice(Int<0>{});
    auto xd = cx.partition_D(sx), gd = cg.partition_D(sw), ud = cu.partition_D(sw);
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
      }
    }
    if (leader) {
      pipe.producer_tail(state);
      // Also complete global stores before the issuing thread exits.
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    typename C::Mma mma;
    auto thr = mma.get_slice(threadIdx.x);
    auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
    auto ra = thr.make_fragment_A(thr.partition_A(sx));
    auto rb = thr.make_fragment_B(thr.partition_B(sw));
    auto part = thr.make_fragment_C(coord), acc = thr.make_fragment_C(coord);
    static_assert(size(part) == 64);
    typename Pipeline::PipelineState state;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<true>(task, mm, nn);
#pragma unroll
      for (int kind = 0; kind < 2; ++kind) {
        clear(acc);
        cutlass::ConsumerToken next_full{cutlass::BarrierStatus::WaitAgain};
        for (int k = 0; k < nk; k += Chunks) {
          if ((kind == 0 || nk > 256) && k % 256 == 0) {
            cutlass::arch::NamedBarrier::sync(256, 0);
            int i = k + threadIdx.x;
            if (i < nk) {
              sm.sg[threadIdx.x] = a.sg[size_t(tile.n) * nk + i];
              sm.su[threadIdx.x] = a.su[size_t(tile.n) * nk + i];
            }
            cutlass::arch::NamedBarrier::sync(256, 0);
          }
          pipe.consumer_wait(state, next_full);
          int slot = state.index() * Chunks;
#pragma unroll
          for (int half = 0; half < Chunks; ++half) {
            if constexpr (Tail) if (k + half >= nk) break;
            mma.accumulate_ = GMMA::ScaleOut::Zero;
            warpgroup_fence_operand(part);
            warpgroup_arrive();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              gemm(mma, ra(_, _, kk, slot + half), rb(_, _, kk, slot + half), part);
              mma.accumulate_ = GMMA::ScaleOut::One;
            }
            warpgroup_commit_batch();
            float ws = kind == 0 ? sm.sg[(k + half) % 256] : sm.su[(k + half) % 256];
            float sf0 = sm.sx[slot + half][get<0>(coord(0))] * ws;
            float sf1 = sm.sx[slot + half][get<0>(coord(2))] * ws;
            warpgroup_wait<0>();
            warpgroup_fence_operand(part);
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
        output_sync();
#pragma unroll
        for (int i = 0; i < size(acc); i += 2) {
          int row = get<0>(coord(i)), col = get<1>(coord(i));
          int offset = (col / 64) * (128 * 64) + typename C::OutputLayout{}(row, col % 64);
          *reinterpret_cast<__nv_bfloat162*>(output + offset) = __floats2bfloat162_rn(acc(i), acc(i + 1));
        }
        tma_store_fence();
        output_sync();
        output_sync();  // Producer's TMA reads must finish before the next GEMM.
      }
    }
  }
}

template <int Chunks, int Stages>
int launch_kstage(const GemmKStageArgs& a, cudaStream_t stream) {
  using C = KStageConfig<Chunks, Stages>;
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
      encode(&og, a.gate, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a.n, a.m, a.n * 2, 64, 128,
             CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS ||
      encode(&ou, a.up, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a.n, a.m, a.n * 2, 64, 128,
             CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS) return cudaErrorInvalidValue;
  kstage_transpose_scales<<<dim3((nk + 31) / 32, (a.m + 31) / 32), dim3(32, 8), 0, stream>>>(
      a.sx, a.sx_transposed, a.m, nk, pm);
  auto err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  auto kernel = nk % Chunks ? gemm_kstage<Chunks, Stages, true, decltype(tx)> :
                              gemm_kstage<Chunks, Stages, false, decltype(tx)>;
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(typename C::Storage));
  if (err != cudaSuccess) return err;
  int tasks = ((a.m + 127) / 128) * (a.n / 128);
  kernel<<<tasks < 132 ? tasks : 132, 384, sizeof(typename C::Storage), stream>>>(a, tx, tg, tu, ts, og, ou);
  return cudaGetLastError();
}

extern "C" int gemm_kstage_run(const GemmKStageArgs* a, int variant, cudaStream_t stream) {
  if (!a || a->m <= 0 || a->n <= 0 || a->d <= 0 || a->n % 128 || a->d % 128 ||
      !a->gate || !a->up || !a->sx_transposed) return cudaErrorInvalidValue;
  switch (variant) {
    case 0: return launch_kstage<1, 5>(*a, stream);
    case 1: return launch_kstage<1, 6>(*a, stream);
    case 2: return launch_kstage<2, 3>(*a, stream);
    default: return cudaErrorInvalidValue;
  }
}
