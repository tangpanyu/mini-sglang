#pragma once

// Diagnostic v10 only: sequential gate/up GEMMs, with no fused epilogue.
// Each math WG computes one or two m64n128 waves per K=128 stage.
// The waves retain separate promoted sums and reuse one 64-float MMA fragment.
// Included after ffn_ablation.cu's scale-load and transpose helpers.
template <int BlockM, int Stages>
struct V10WaveConfig {
  static_assert(BlockM == 128 || BlockM == 256);
  static_assert(Stages >= 3 && Stages <= 4);
  static constexpr int kBlockM = BlockM, kStages = Stages;
  using LayoutX = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{},
                                       Shape<Int<BlockM>, _128, Int<Stages>>{}));
  using LayoutW = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{},
                                       Shape<_128, _128, Int<Stages>>{}));
  using Mma = typename Config<Stages>::Mma;
  using Pipeline = cutlass::PipelineTmaAsync<Stages>;
  struct Storage {
    alignas(128) Fp8 x[cosize_v<LayoutX>];
    alignas(128) Fp8 w[cosize_v<LayoutW>];
    alignas(128) float scale_x[Stages][BlockM];
    float scale_g[256], scale_u[256];
    typename Pipeline::SharedStorage pipeline;
    alignas(128) uint32_t quant_probe[256]; // Keep the control's storage overhead.
  };
  static_assert(sizeof(Storage) <= 227 * 1024);
};

template <int BlockM, int Stages, class TmaX, class TmaW>
__global__ __launch_bounds__(384) void fused_ffn_v10_waves(
    FfnArgs a, __grid_constant__ const TmaX tx,
    __grid_constant__ const TmaW tg, __grid_constant__ const TmaW tu,
    __grid_constant__ const TmaDescriptor ts) {
  using C = V10WaveConfig<BlockM, Stages>;
  using Pipeline = typename C::Pipeline;
  constexpr int Waves = BlockM / 128;
  extern __shared__ __align__(128) unsigned char buf[];
  auto& sm = *reinterpret_cast<typename C::Storage*>(buf);
  int wg = threadIdx.x / 128;
  bool elected = elect_one_sync();
  bool leader = threadIdx.x % 128 < 32 && elected;
  typename Pipeline::Params pp{};
  pp.role = wg < 2 ? Pipeline::ThreadCategory::Consumer : Pipeline::ThreadCategory::Producer;
  pp.is_leader = wg == 2 && leader;
  pp.num_producers = 1;
  pp.num_consumers = 256;
  pp.initializing_warp = 8;
  pp.transaction_bytes = BlockM * 128 + 128 * 128 + BlockM * sizeof(float);
  Pipeline pipe(sm.pipeline, pp, Shape<_1, _1, _1>{});
  __syncthreads();
  auto sx = make_tensor(make_smem_ptr(sm.x), typename C::LayoutX{});
  auto sw = make_tensor(make_smem_ptr(sm.w), typename C::LayoutW{});
  int nk = __shfl_sync(0xffffffff, a.d / 128, 0);
  int mm = (a.m + BlockM - 1) / BlockM, nn = a.n / 128;
  int tasks = mm * nn;
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (leader) {
      auto state = cutlass::make_producer_start_state<Pipeline>();
      auto mx = tx.get_tma_tensor(make_shape(a.m, a.d));
      auto mg = tg.get_tma_tensor(make_shape(a.n, a.d));
      auto mu = tu.get_tma_tensor(make_shape(a.n, a.d));
      auto cx = tx.get_slice(Int<0>{});
      auto cg = tg.get_slice(Int<0>{}), cu = tu.get_slice(Int<0>{});
      auto xdst = cx.partition_D(sx);
      auto gdst = cg.partition_D(sw), udst = cu.partition_D(sw);
      for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        auto tile = tile_coord<true>(task, mm, nn);
        auto gx = local_tile(mx, Shape<Int<BlockM>, _128>{}, make_coord(tile.m, _));
        auto gg = local_tile(mg, Shape<_128, _128>{}, make_coord(tile.n, _));
        auto gu = local_tile(mu, Shape<_128, _128>{}, make_coord(tile.n, _));
        auto xsrc = cx.partition_S(gx);
        auto gsrc = cg.partition_S(gg), usrc = cu.partition_S(gu);
#pragma unroll
        for (int kind = 0; kind < 2; ++kind) {
          for (int k = 0; k < nk; ++k) {
            pipe.producer_acquire(state);
            auto* b = pipe.producer_get_barrier(state);
            int s = state.index();
            copy(tx.with(*b), xsrc(_, _, _, k), xdst(_, _, _, s));
            if (kind == 0) copy(tg.with(*b), gsrc(_, _, _, k), gdst(_, _, _, s));
            else copy(tu.with(*b), usrc(_, _, _, k), udst(_, _, _, s));
            SM90_TMA_LOAD_2D::copy(&ts, b, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL),
                                  sm.scale_x[s], tile.m * BlockM, k);
            ++state;
          }
        }
      }
      pipe.producer_tail(state);
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    typename C::Mma mma;
    auto thr = mma.get_slice(threadIdx.x);
    auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
    auto rb = thr.make_fragment_B(thr.partition_B(sw));
    auto part = thr.make_fragment_C(coord);
    static_assert(size(part) == 64);
    float acc[Waves][64];
    typename Pipeline::PipelineState state;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
      auto tile = tile_coord<true>(task, mm, nn);
#pragma unroll
      for (int kind = 0; kind < 2; ++kind) {
#pragma unroll
        for (int wave = 0; wave < Waves; ++wave)
#pragma unroll
          for (int i = 0; i < 64; ++i) acc[wave][i] = 0;
        cutlass::ConsumerToken next_full{cutlass::BarrierStatus::WaitAgain};
        for (int k = 0; k < nk; ++k) {
          if ((kind == 0 || nk > 256) && k % 256 == 0)
            load_weight_scales(sm, tile.n, k, nk, a);
          pipe.consumer_wait(state, next_full);
          int s = state.index();
#pragma unroll
          for (int wave = 0; wave < Waves; ++wave) {
            auto sx_wave = local_tile(sx, Shape<_128, _128, Int<Stages>>{}, make_coord(wave, 0, 0));
            auto ra = thr.make_fragment_A(thr.partition_A(sx_wave));
            mma.accumulate_ = GMMA::ScaleOut::Zero;
            warpgroup_fence_operand(part);
            warpgroup_arrive();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              gemm(mma, ra(_, _, kk, s), rb(_, _, kk, s), part);
              mma.accumulate_ = GMMA::ScaleOut::One;
            }
            warpgroup_commit_batch();
            float ws = kind == 0 ? sm.scale_g[k % 256] : sm.scale_u[k % 256];
            float sf0 = sm.scale_x[s][wave * 128 + get<0>(coord(0))] * ws;
            float sf1 = sm.scale_x[s][wave * 128 + get<0>(coord(2))] * ws;
            warpgroup_wait<0>();
            warpgroup_fence_operand(part);
            // Both waves must finish reading this stage before it is released.
            if (wave == Waves - 1) {
              pipe.consumer_release(state);
              ++state;
              next_full = pipe.consumer_try_wait(state, k + 1 == nk);
            }
#pragma unroll
            for (int i = 0; i < 64; ++i)
              acc[wave][i] = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc[wave][i]);
          }
        }
        float* debug = kind == 0 ? a.debug_g : a.debug_u;
        if (debug) {
#pragma unroll
          for (int wave = 0; wave < Waves; ++wave) {
#pragma unroll
            for (int i = 0; i < 64; ++i) {
              int row = tile.m * BlockM + wave * 128 + get<0>(coord(i));
              int col = tile.n * 128 + get<1>(coord(i));
              if (row < a.m) debug[row * a.n + col] = bf16(acc[wave][i]);
            }
          }
        }
#pragma unroll
        for (int wave = 0; wave < Waves; ++wave)
#pragma unroll
          for (int i = 0; i < 64; ++i) asm volatile("" : : "f"(acc[wave][i]));
      }
    }
  }
}
