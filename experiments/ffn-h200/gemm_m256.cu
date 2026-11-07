// M256 gate followed by two M128 up passes. Same BF16 boundaries as variant19.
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
// -> BF16 -> multiply -> BF16. M256 retains 64 packed gate registers/thread.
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


template<int UChunks> struct M256Config {
  static constexpr int GStages = 4, UStages = 6 / UChunks;
  using GPipe = cutlass::PipelineTmaAsync<GStages>;
  using UPipe = cutlass::PipelineTmaAsync<UStages>;
  using Layout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{}, Shape<_128,_128>{}));
  using OutLayout = decltype(as_position_independent_swizzle_layout(
      tile_to_shape(GMMA::Layout_K_SW128_Atom<Bf16>{}, Shape<_64,_64>{})));
  using Mma = decltype(make_tiled_mma(SM90_64x128x32_F32E4M3E4M3_SS_TN<>{},
      cute::Layout<Shape<_2,_1,_1>>{}));
  struct Storage {
    // G: X[4][256][128], W[4][128][128]. U: X[6][128][128], W[6][128][128].
    // Repartition only after all old input stages have been released.
    alignas(1024) Fp8 arena[192 * 1024];
    alignas(128) float sx[1024];
    float sg[2][256], su[2][256];
    typename GPipe::SharedStorage gp;
    typename UPipe::SharedStorage up;
    cutlass::arch::ClusterBarrier ready[2], grant[2], filled;
    int row[2], col[2];
    alignas(1024) Bf16 output[64 * 128];
  };
  static_assert(sizeof(Storage) <= 227 * 1024);
};

template<class Pipe>
CUTE_DEVICE auto m256_params(int wg, bool leader, int bytes) {
  typename Pipe::Params p{};
  p.role = wg < 2 ? Pipe::ThreadCategory::Consumer : Pipe::ThreadCategory::Producer;
  p.is_leader = wg == 2 && leader;
  p.num_producers = 1; p.num_consumers = 256; p.initializing_warp = 8;
  p.transaction_bytes = bytes;
  return p;
}

template<int Stages, class Storage, class State>
CUTE_DEVICE void drain_arena(Storage& storage, State state) {
  // Wait for every slot at the next producer generation, without acquiring it.
  // Control states remain live across G/U switches and persistent tasks.
#pragma unroll
  for (int i = 0; i < Stages; ++i) {
    storage.empty_barrier_[state.index()].wait(state.phase());
    ++state;
  }
}

template<int Waves, int Chunks, int Stages, class C, class Pipe, class State, class Coord, class Acc>
CUTE_DEVICE void m256_compute(GemmKStageArgs const& a, typename C::Storage& sm,
    Pipe& pipe, State& state, int wg, int tn, int nk, Coord const& coord,
    GmmaDescriptor ad, GmmaDescriptor bd, Acc& acc) {
  constexpr bool Gate = Waves == 2;
  constexpr int Rows = 128 * Waves;
  const uint32_t alo = ad.reg32_[0], blo = bd.reg32_[0];
  auto part = make_tensor<float>(Shape<_64>{});
  clear(acc);
  cutlass::ConsumerToken next{cutlass::BarrierStatus::WaitAgain};
  for (int k = 0; k < nk; k += Chunks) {
    if ((Gate || nk > 256) && k % 256 == 0) {
      cutlass::arch::NamedBarrier::sync(128, wg);
      int lane = threadIdx.x % 128;
#pragma unroll
      for (int off = 0; off < 256; off += 128) {
        int i = k + lane + off;
        if (i < nk) {
          sm.sg[wg][lane + off] = a.sg[size_t(tn) * nk + i];
          sm.su[wg][lane + off] = a.su[size_t(tn) * nk + i];
        }
      }
      cutlass::arch::NamedBarrier::sync(128, wg);
    }
    pipe.consumer_wait(state, next);
    int slot = state.index() * Chunks;
#pragma unroll
    for (int half = 0; half < Chunks; ++half) {
      if (k + half >= nk) break;
#pragma unroll
      for (int wave = 0; wave < Waves; ++wave) {
        uint32_t aa = alo + ((slot + half) * Rows * 128 + wave * 128 * 128) / 16;
        uint32_t bb = blo + (slot + half) * 128 * 128 / 16;
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          ad.reg32_[0] = aa + q * 2;
          bd.reg32_[0] = bb + q * 2;
          kstage_wgmma(ad, bd, part, q != 0, cute::make_index_sequence<64>{});
        }
        warpgroup_commit_batch();
        float ws = Gate ? sm.sg[wg][(k + half) % 256] : sm.su[wg][(k + half) % 256];
        float sf0 = sm.sx[(slot + half) * Rows + wave * 128 + get<0>(coord(0))] * ws;
        float sf1 = sm.sx[(slot + half) * Rows + wave * 128 + get<0>(coord(2))] * ws;
        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        if (wave == Waves - 1 && (half == Chunks - 1 || k + half + 1 == nk)) {
          pipe.consumer_release(state);
          ++state;
          next = pipe.consumer_try_wait(state, k + Chunks >= nk);
        }
#pragma unroll
        for (int i = 0; i < 64; ++i)
          acc(i, wave) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i, wave));
      }
    }
  }
}

#include "m256_rotation.cuh"

template<int UChunks, int Schedule = 0>
__global__ __launch_bounds__(384) void gemm_m256(
    GemmKStageArgs a, __grid_constant__ const TmaDescriptor xg,
    __grid_constant__ const TmaDescriptor xu, __grid_constant__ const TmaDescriptor wgmap,
    __grid_constant__ const TmaDescriptor wumap, __grid_constant__ const TmaDescriptor sgmap,
    __grid_constant__ const TmaDescriptor sumap, __grid_constant__ const TmaDescriptor outmap) {
  using C = M256Config<UChunks>;
  using GP = typename C::GPipe; using UP = typename C::UPipe;
  extern __shared__ __align__(1024) unsigned char buffer[];
  auto& sm = *reinterpret_cast<typename C::Storage*>(buffer);
  int wg = __shfl_sync(0xffffffff, int(threadIdx.x / 128), 0);
  bool elected = elect_one_sync();
  bool leader = threadIdx.x % 128 < 32 && elected;
  GP gp(sm.gp, m256_params<GP>(wg, leader, 256 * 128 + 128 * 128 + 256 * 4), Shape<_1,_1,_1>{});
  UP up(sm.up, m256_params<UP>(wg, leader, UChunks * (2 * 128 * 128 + 128 * 4)), Shape<_1,_1,_1>{});
  if (threadIdx.x == 256) {
    for (int i = 0; i < 2; ++i) { sm.ready[i].init(128); sm.grant[i].init(1); }
    sm.filled.init(128);
  }
  __syncthreads();
  int nk = __shfl_sync(0xffffffff, a.d / 128, 0);
  int mm = (a.m + 255) / 256, nn = a.n / 128, tasks = mm * nn;
  constexpr uint64_t hint = static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL);
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x >= 288 && threadIdx.x < 320) {
      if (elected) {
        uint32_t ready_phase0 = 0, ready_phase1 = 0, filled_phase = 0;
        int prefer = 0;
        int count = 4 * ((tasks - 1 - int(blockIdx.x)) / int(gridDim.x) + 1);
        for (int i = 0; i < count; ++i) {
          int owner;
          while (true) {
            if (sm.ready[prefer].test_wait(prefer ? ready_phase1 : ready_phase0)) { owner = prefer; break; }
            if (sm.ready[prefer ^ 1].test_wait(prefer ? ready_phase0 : ready_phase1)) { owner = prefer ^ 1; break; }
            __nanosleep(64);  // Both WGs are computing; avoid burning issue slots.
          }
          if (owner == 0) ready_phase0 ^= 1; else ready_phase1 ^= 1;
          prefer = owner ^ 1;
          // Snapshot metadata before grant; the owner can then queue its next tile.
          int row = sm.row[owner], col = sm.col[owner];
          sm.grant[owner].arrive();
          sm.filled.wait(filled_phase); filled_phase ^= 1;
          SM90_TMA_STORE_2D::copy(&outmap, sm.output, col, row);
          SM90_TMA_STORE_2D::copy(&outmap, sm.output + 64 * 64, col + 64, row);
          tma_store_arrive();
          tma_store_wait<0>();
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      }
      return;
    }
    if (!leader) return;
    auto gs = cutlass::make_producer_start_state<GP>();
    auto us = cutlass::make_producer_start_state<UP>();
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<true>(task, mm, nn);
      for (int k = 0; k < nk; ++k) {
        gp.producer_acquire(gs);
        auto* bar = gp.producer_get_barrier(gs);
        int slot = gs.index();
        SM90_TMA_LOAD_2D::copy(&xg, bar, hint, sm.arena + slot * 256 * 128, k * 128, tile.m * 256);
        SM90_TMA_LOAD_2D::copy(&wgmap, bar, hint, sm.arena + 128 * 1024 + slot * 128 * 128, k * 128, tile.n * 128);
        SM90_TMA_LOAD_2D::copy(&sgmap, bar, hint, sm.sx + slot * 256, tile.m * 256, k);
        ++gs;
      }
      drain_arena<C::GStages>(sm.gp, gs);
      for (int wave = 0; wave < 2; ++wave) {
        for (int k = 0; k < nk; k += UChunks) {
          up.producer_acquire(us);
          auto* bar = up.producer_get_barrier(us);
#pragma unroll
          for (int half = 0; half < UChunks; ++half) {
            int slot = us.index() * UChunks + half;
            SM90_TMA_LOAD_2D::copy(&xu, bar, hint, sm.arena + slot * 128 * 128, (k + half) * 128, tile.m * 256 + wave * 128);
            SM90_TMA_LOAD_2D::copy(&wumap, bar, hint, sm.arena + 96 * 1024 + slot * 128 * 128, (k + half) * 128, tile.n * 128);
            SM90_TMA_LOAD_2D::copy(&sumap, bar, hint, sm.sx + slot * 128, tile.m * 256 + wave * 128, k + half);
          }
          ++us;
        }
      }
      drain_arena<C::UStages>(sm.up, us);
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    typename C::Mma mma;
    auto thr = mma.get_slice(threadIdx.x);
    auto coord = thr.partition_C(make_identity_tensor(Shape<_128,_128>{}));
    auto descriptor = [&](Fp8* ptr, bool is_a) {
      auto t = make_tensor(make_smem_ptr(ptr), typename C::Layout{});
      auto desc = is_a ? thr.make_fragment_A(thr.partition_A(t)).data().desc_ :
                         thr.make_fragment_B(thr.partition_B(t)).data().desc_;
      desc.reg32_[0] = __shfl_sync(0xffffffff, desc.reg32_[0], 0);
      desc.reg32_[1] = __shfl_sync(0xffffffff, desc.reg32_[1], 0);
      return desc;
    };
    auto ad = descriptor(sm.arena, true);
    auto bg = descriptor(sm.arena + 128 * 1024, false);
    auto bu = descriptor(sm.arena + 96 * 1024, false);
    typename GP::PipelineState gs; typename UP::PipelineState us;
    uint32_t grant_phase = 0;
    if constexpr (Schedule != 0) {
      m256_rotated_consumer<Schedule,UChunks,C>(a, sm, gp, gs, up, us, wg, leader,
          tasks, mm, nn, nk, coord, ad, bg, bu, grant_phase);
    } else for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<true>(task, mm, nn);
      uint32_t gate[64];
      {
        auto acc = make_tensor<float>(Shape<_64,_2>{});
        m256_compute<2,1,C::GStages,C>(a, sm, gp, gs, wg, tile.n, nk, coord, ad, bg, acc);
#pragma unroll
        for (int wave = 0; wave < 2; ++wave) {
#pragma unroll
          for (int i = 0; i < 64; i += 2) {
            float g0 = kstage_gate_activation(acc(i,wave)), g1 = kstage_gate_activation(acc(i+1,wave));
            asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(gate[wave * 32 + i / 2]) : "f"(g0), "f"(g1));
          }
        }
      }
#pragma unroll
      for (int wave = 0; wave < 2; ++wave) {
        auto acc = make_tensor<float>(Shape<_64,_1>{});
        m256_compute<1,UChunks,C::UStages,C>(a, sm, up, us, wg, tile.n, nk, coord, ad, bu, acc);
#pragma unroll
        for (int i = 0; i < 64; i += 2) {
          uint32_t packed = gate[wave * 32 + i / 2];
          float2 g;
          // Integer consumers keep both BF16 halves packed across the U GEMM.
          asm volatile("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;"
                       : "=f"(g.x), "=f"(g.y) : "r"(packed));
          acc(i,0) = g.x * kstage_up_value(acc(i,0));
          acc(i+1,0) = g.y * kstage_up_value(acc(i+1,0));
        }
        if (leader) { sm.row[wg] = tile.m * 256 + wave * 128 + wg * 64; sm.col[wg] = tile.n * 128; }
        sm.ready[wg].arrive();
        sm.grant[wg].wait(grant_phase); grant_phase ^= 1;
#pragma unroll
        for (int i = 0; i < 64; i += 2) {
          int row = get<0>(coord(i)) - wg * 64, col = get<1>(coord(i));
          int offset = (col / 64) * 64 * 64 + typename C::OutLayout{}(row, col % 64);
          *reinterpret_cast<__nv_bfloat162*>(sm.output + offset) = __floats2bfloat162_rn(acc(i,0), acc(i+1,0));
        }
        tma_store_fence();
        sm.filled.arrive();
      }
    }
  }
}

template<int UChunks, int Schedule = 0>
int launch_m256(GemmKStageArgs const& a, cudaStream_t stream) {
  using C = M256Config<UChunks>;
  int nk = a.d / 128, pm = (a.m + 3) / 4 * 4;
  alignas(64) TmaDescriptor xg{}, xu{}, wg{}, wu{}, sg{}, su{}, out{};
  auto encode = [](TmaDescriptor& desc, void const* ptr, CUtensorMapDataType dtype,
                   uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1, CUtensorMapSwizzle swizzle) {
    cuuint64_t dims[] = {d0,d1}, strides[] = {stride};
    cuuint32_t box[] = {b0,b1}, es[] = {1,1};
    return cuTensorMapEncodeTiled(&desc, dtype, 2, const_cast<void*>(ptr), dims, strides, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  };
  auto fp8 = [&](TmaDescriptor& desc, void const* ptr, int rows, int boxrows) {
    return encode(desc, ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, a.d, rows, a.d, 128, boxrows, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  if (fp8(xg,a.x,a.m,256) || fp8(xu,a.x,a.m,128) || fp8(wg,a.wg,a.n,128) || fp8(wu,a.wu,a.n,128) ||
      encode(sg,a.sx_transposed,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,a.m,nk,pm*4,256,1,CU_TENSOR_MAP_SWIZZLE_NONE) ||
      encode(su,a.sx_transposed,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,a.m,nk,pm*4,128,1,CU_TENSOR_MAP_SWIZZLE_NONE) ||
      encode(out,a.up,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,a.n,a.m,a.n*2,64,64,CU_TENSOR_MAP_SWIZZLE_128B)) return cudaErrorInvalidValue;
  kstage_transpose_scales<<<dim3((nk+31)/32,(a.m+31)/32),dim3(32,8),0,stream>>>(a.sx,a.sx_transposed,a.m,nk,pm);
  auto err = cudaGetLastError(); if (err != cudaSuccess) return err;
  err = cudaFuncSetAttribute(gemm_m256<UChunks,Schedule>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(typename C::Storage));
  if (err != cudaSuccess) return err;
  int tasks = (a.m+255)/256 * (a.n/128);
  gemm_m256<UChunks,Schedule><<<tasks < 132 ? tasks : 132,384,sizeof(typename C::Storage),stream>>>(a,xg,xu,wg,wu,sg,su,out);
  return cudaGetLastError();
}

extern "C" int gemm_kstage_run(GemmKStageArgs const* a, int variant, cudaStream_t stream) {
  if (!a || a->m<=0 || a->d<=0 || a->n<=0 || a->d%128 || a->n%128 || !a->sx_transposed || !a->up) return cudaErrorInvalidValue;
  if (variant == 0) return launch_m256<1>(*a,stream);
  if (variant == 1) return launch_m256<2>(*a,stream);
  if (variant == 2) return launch_m256<2,1>(*a,stream); // Previous epilogue at the next wave's head.
  if (variant == 3) return launch_m256<2,2>(*a,stream); // Explicitly issue Q before the epilogue.
  return cudaErrorInvalidValue;
}
