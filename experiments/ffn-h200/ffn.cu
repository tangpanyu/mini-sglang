#include "ffn.h"
#include "tile_order.h"
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>
using namespace cute;
using Fp8 = cutlass::float_e4m3_t;

template <int Stages = 3>
struct Config {
  using LayoutX =
      decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{}, Shape<_128, _128, Int<Stages>>{}));
  using Mma =
      decltype(make_tiled_mma(SM90_64x128x32_F32E4M3E4M3_SS_TN<>{}, Layout<Shape<_2, _1, _1>>{}));
  using Pipeline = cutlass::PipelineTmaAsync<Stages>;
  struct Storage {
    alignas(128) Fp8 x[cosize_v<LayoutX>];
    alignas(128) Fp8 w[cosize_v<LayoutX>];
    float scale_x[Stages][128];
    float scale_w[Stages];
    typename Pipeline::SharedStorage pipeline;
  };
};
__device__ __forceinline__ float bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
template <class Storage>
__device__ __forceinline__ void load_scales(Storage& sm, int s, int tm, int tn, int k,
                                           const FfnArgs& a, const float* weights,
                                           bool leader, uint64_t* barrier) {
  int nk = a.d / 128;
#pragma unroll
  for (int r = threadIdx.x % 32; r < 128; r += 32) {
    int row = tm * 128 + r;
    int offset = row < a.m ? row * nk + k : 0;
    SM80_CP_ASYNC_CACHEALWAYS_ZFILL<float>::copy(a.sx[offset], sm.scale_x[s][r], row < a.m);
  }
  if (leader) SM80_CP_ASYNC_CACHEALWAYS<float>::copy(weights[tn * nk + k], sm.scale_w[s]);
  cp_async_fence();
  cp_async_wait<0>();
  cutlass::arch::ClusterBarrier::arrive(barrier);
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
template <int R, class Tensor, class Coord>
__device__ __forceinline__ void quant_row(const Tensor& h, Coord coord, int tm, int tn,
                                          const FfnArgs& a) {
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
    if (threadIdx.x % 4 == 0) a.scale[row * (a.n / 128) + tn] = scale;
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
// 0 单 tile 串行，1 up/SiLU，2 多 tile 串行，3 多 tile 两处重叠。
template <int Variant, int Stages, class TmaX, class TmaW>
__global__ __launch_bounds__(384) void fused_ffn(FfnArgs a, __grid_constant__ const TmaX tx,
                                                 __grid_constant__ const TmaW tg,
                                                 __grid_constant__ const TmaW tu) {
  using C = Config<Stages>;
  using Pipeline = typename C::Pipeline;
  constexpr bool silu_overlap = Variant != 0;
  constexpr bool cross_overlap = Variant == 3;
  extern __shared__ __align__(128) unsigned char buf[];
  auto& sm = *reinterpret_cast<typename C::Storage*>(buf);
  int wg = threadIdx.x / 128;
  bool elected = elect_one_sync();
  bool leader = threadIdx.x % 128 < 32 && elected;
  typename Pipeline::Params pp{};
  pp.role = wg < 2 ? Pipeline::ThreadCategory::Consumer : Pipeline::ThreadCategory::Producer;
  pp.is_leader = wg == 2 && leader;
  // TMA 代表和 32 个 scale lane 发布；256 个消费者各自释放。
  pp.num_producers = 33;
  pp.num_consumers = 256;
  pp.initializing_warp = 8;
  pp.transaction_bytes = 32768;
  Pipeline pipe(sm.pipeline, pp, Shape<_1, _1, _1>{});
  __syncthreads();
  auto sx = make_tensor(make_smem_ptr(sm.x), typename C::LayoutX{});
  auto sw = make_tensor(make_smem_ptr(sm.w), typename C::LayoutX{});
  int nk = __shfl_sync(0xffffffff, a.d / 128, 0);
  int nn = a.n / 128, tasks = ((a.m + 127) / 128) * nn;
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<24>();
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
          ++state;
        }
        // up
        for (int k = 0; k < nk; ++k) {
          pipe.producer_acquire(state);
          auto* b = pipe.producer_get_barrier(state);
          int s = state.index();
          copy(tx.with(*b), xsrc(_, _, _, k), xdst(_, _, _, s));
          copy(tu.with(*b), usrc(_, _, _, k), udst(_, _, _, s));
          ++state;
        }
      }
      pipe.producer_tail(state);
    } else if (threadIdx.x / 32 == 9) {
      // 生产者的第二个 warp 提前搬 scale，与 TMA 共用 full/empty 屏障。
      auto state = cutlass::make_producer_start_state<Pipeline>();
      for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        auto tile = tile_coord<(Variant >= 2)>(task, (a.m + 127) / 128, nn);
        for (int k = 0; k < nk; ++k) {
          pipe.producer_acquire(state);
          load_scales(sm, state.index(), tile.m, tile.n, k, a, a.sg, elected,
                      pipe.producer_get_barrier(state));
          ++state;
        }
        for (int k = 0; k < nk; ++k) {
          pipe.producer_acquire(state);
          load_scales(sm, state.index(), tile.m, tile.n, k, a, a.su, elected,
                      pipe.producer_get_barrier(state));
          ++state;
        }
      }
      pipe.producer_tail(state);
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<240>();
    typename C::Mma mma;
    auto thr = mma.get_slice(threadIdx.x);
    auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
    auto ra = thr.make_fragment_A(thr.partition_A(sx));
    auto rb = thr.make_fragment_B(thr.partition_B(sw));
    auto acc = thr.make_fragment_C(coord), part = thr.make_fragment_C(coord);
    // 同一份寄存器依次保存 G、SiLU(G)、H。
    auto pending = thr.make_fragment_C(coord);
    typename Pipeline::PipelineState state;
    bool has_pending = false;
    int old_tm = 0, old_tn = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<(Variant >= 2)>(task, (a.m + 127) / 128, nn);
      int tm = tile.m, tn = tile.n;
      // gate：完整归约，期间可写出上一任务的 H。
      clear(acc);
      for (int k = 0; k < nk; ++k) {
        pipe.consumer_wait(state);
        int s = state.index();
        mma.accumulate_ = GMMA::ScaleOut::Zero;
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          gemm(mma, ra(_, _, kk, s), rb(_, _, kk, s), part);
          mma.accumulate_ = GMMA::ScaleOut::One;
        }
        warpgroup_commit_batch();
        float ws = sm.scale_w[s];
        float sf0 = sm.scale_x[s][get<0>(coord(0))] * ws;
        float sf1 = sm.scale_x[s][get<0>(coord(2))] * ws;
        if constexpr (cross_overlap) {
          if (has_pending) {
            if (k == 0) quant_row<0>(pending, coord, old_tm, old_tn, a);
            if (k == 1) quant_row<1>(pending, coord, old_tm, old_tn, a);
          }
        }
        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        pipe.consumer_release(state);
        ++state;
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
        }
      }
      if constexpr (cross_overlap) {
        if (has_pending && nk == 1) quant_row<1>(pending, coord, old_tm, old_tn, a);
      }
#pragma unroll
      for (int i = 0; i < size(acc); ++i) {
        int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
        float g = bf16(acc(i));
        if (a.debug_g && row < a.m) a.debug_g[row * a.n + col] = g;
        pending(i) = fminf(g, a.limit);
      }
      if constexpr (!silu_overlap) {
        activate_row<0>(pending);
        activate_row<1>(pending);
      }

      // up：提交 WGMMA，在等待前处理已完成 gate 的 SiLU。
      clear(acc);
      for (int k = 0; k < nk; ++k) {
        pipe.consumer_wait(state);
        int s = state.index();
        mma.accumulate_ = GMMA::ScaleOut::Zero;
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          gemm(mma, ra(_, _, kk, s), rb(_, _, kk, s), part);
          mma.accumulate_ = GMMA::ScaleOut::One;
        }
        warpgroup_commit_batch();
        float ws = sm.scale_w[s];
        float sf0 = sm.scale_x[s][get<0>(coord(0))] * ws;
        float sf1 = sm.scale_x[s][get<0>(coord(2))] * ws;

        if constexpr (silu_overlap) {
          if (k == 0) activate_row<0>(pending);
          if (k == 1) activate_row<1>(pending);
        }

        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        pipe.consumer_release(state);
        ++state;
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
        }
      }
      if constexpr (silu_overlap) {
        if (nk == 1) activate_row<1>(pending);
      }

      // H = SiLU(gate) * up。
#pragma unroll
      for (int i = 0; i < size(acc); ++i) {
        int row = tm * 128 + get<0>(coord(i)), col = tn * 128 + get<1>(coord(i));
        float u = bf16(acc(i));
        if (a.debug_u && row < a.m) a.debug_u[row * a.n + col] = u;
        pending(i) = bf16(pending(i) * fminf(fmaxf(u, -a.limit), a.limit));
        if (a.debug_h && row < a.m) a.debug_h[row * a.n + col] = pending(i);
      }
      if constexpr (!cross_overlap) {
        quant_row<0>(pending, coord, tm, tn, a);
        quant_row<1>(pending, coord, tm, tn, a);
      }
      has_pending = true;
      old_tm = tm;
      old_tn = tn;
    }
    if constexpr (cross_overlap) {
      if (has_pending) {
        quant_row<0>(pending, coord, old_tm, old_tn, a);
        quant_row<1>(pending, coord, old_tm, old_tn, a);
      }
    }
  }
}
template <class Layout>
auto make_load(const Fp8* ptr, int rows, int cols, Layout layout) {
  auto g =
      make_tensor(make_gmem_ptr(ptr), make_layout(make_shape(rows, cols), make_stride(cols, _1{})));
  return make_tma_copy(SM90_TMA_LOAD{}, g, layout);
}
template <int Variant>
int launch(const FfnArgs& a, cudaStream_t stream) {
  using C = Config<>;
  auto layout = typename C::LayoutX{}(_, _, 0);
  auto tx = make_load(a.x, a.m, a.d, layout), tg = make_load(a.wg, a.n, a.d, layout),
       tu = make_load(a.wu, a.n, a.d, layout);
  auto kernel = fused_ffn<Variant, 3, decltype(tx), decltype(tg)>;
  auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  sizeof(typename C::Storage));
  if (err != cudaSuccess) return err;
  int tasks = ((a.m + 127) / 128) * (a.n / 128), blocks = tasks;
  if constexpr (Variant >= 2) blocks = tasks < 132 ? tasks : 132;
  kernel<<<blocks, 384, sizeof(typename C::Storage), stream>>>(a, tx, tg, tu);
  return cudaGetLastError();
}
extern "C" int ffn_run(const FfnArgs* a, int variant, cudaStream_t stream) {
  if (!a || a->m <= 0 || a->d <= 0 || a->n <= 0 || a->d % 128 || a->n % 128 || !(a->limit > 0))
    return cudaErrorInvalidValue;
  switch (variant) {
    case 0:
      return launch<0>(*a, stream);
    case 1:
      return launch<1>(*a, stream);
    case 2:
      return launch<2>(*a, stream);
    case 3:
      return launch<3>(*a, stream);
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
