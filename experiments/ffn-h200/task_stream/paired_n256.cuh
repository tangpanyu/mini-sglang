// Included after gemm_packed_roll.cu by build.py --n256. Same task queue,
// layouts, FP8 scaling and BF16 rounding as carry_gate.
// The CTA now keeps both projections live and loads X once per K128.
namespace paired_n256 {
// All cluster variants use the same pair of consecutive M tiles. PairOnly
// pays the cluster and remote release costs but still loads both weights.
enum Policy { Local, Warp, Post, OnDemand, PairOnly, Multicast, MulticastPost,
              MulticastDemand, Compact, Dual };

template <Policy P>
struct Sync {
  static constexpr bool Cluster = P >= PairOnly && P <= MulticastDemand;
  static constexpr bool ShareB = Cluster && P != PairOnly;
  static constexpr bool WarpRelease = Cluster || P == Warp || P == Post || P == OnDemand;
  static constexpr bool AfterScale = P == Post || P == OnDemand ||
                                     P == MulticastPost || P == MulticastDemand;
  static constexpr bool WaitAtUse = P == OnDemand || P == MulticastDemand;
};

// One K128 scale group per stage, with four stages in flight.
template <Policy P>
struct Config : KStageConfig<1, 4, 15, true> {
  using Base = KStageConfig<1, 4, 15, true>;
  // Four K128 slices leave room for two 16 KiB output slots only with
  // shorter weight-scale windows. Compact controls for this layout change.
  static constexpr int Window = P == Compact || P == Dual ? 32 : 256;
  static constexpr int Slots = P == Dual ? 2 : 1;
  struct Storage {
    alignas(1024) Fp8 x[cosize_v<typename Base::Layout>];
    alignas(1024) Fp8 w[cosize_v<typename Base::Layout>];
    alignas(128) float sx[4][128];
    float sg[2 * Window], su[2 * Window];
    typename Base::Pipeline::SharedStorage pipeline;
    alignas(8) cutlass::arch::ClusterBarrier grant[2], filled[Slots];
    TaskQueue work;
    alignas(1024) Bf16 output[Slots][64 * 128];
    alignas(1024) Fp8 up[cosize_v<typename Base::Layout>];
  };
  static_assert(sizeof(Storage) <= 227 * 1024);
};

template <bool LateGrant, Policy P, class Tma>
__global__ __launch_bounds__(384) void paired_gate_up(
    GemmKStageArgs a, __grid_constant__ const Tma tx,
    __grid_constant__ const Tma tg, __grid_constant__ const Tma tu,
    __grid_constant__ const TmaDescriptor ts, __grid_constant__ const TmaDescriptor oh) {
  using C = Config<P>;
  using S = Sync<P>;
  using Pipeline = typename C::Pipeline;
  extern __shared__ __align__(1024) unsigned char buffer[];
  auto& sm = *reinterpret_cast<typename C::Storage*>(buffer);
  const int wg = __shfl_sync(0xffffffff, int(threadIdx.x) / 128, 0);
  const bool elected = elect_one_sync();
  const bool leader = threadIdx.x / 32 == 8 && elected;
  typename Pipeline::Params pp{};
  pp.role = wg < 2 ? Pipeline::ThreadCategory::Consumer : Pipeline::ThreadCategory::Producer;
  pp.is_leader = leader;
  pp.num_producers = 1;
  // For explicit release, each of the eight math warps signals each target
  // CTA once. Use CUTLASS for the local full/empty phases, not its CTA mask.
  pp.num_consumers = S::WarpRelease ? (S::Cluster ? 16 : 8) : 256;
  pp.initializing_warp = 8;
  pp.transaction_bytes = 3 * 128 * 128 + 128 * sizeof(float);
  Pipeline pipe(sm.pipeline, pp, Shape<_1, _1, _1>{}, cute::true_type{},
                cute::bool_constant<!S::WarpRelease>{});
  if (threadIdx.x == 256) {
    sm.grant[0].init(1);
    sm.grant[1].init(1);
    // Every writer contributes to the ready barrier. Reducing to one lane
    // per warp triggered WAW reports when the other WG reused this slot.
    for (int i = 0; i < C::Slots; ++i) sm.filled[i].init(128);
    sm.work.init();
  }
  if constexpr (S::Cluster) cute::cluster_sync();
  else __syncthreads();

  auto sx = make_tensor(make_smem_ptr(sm.x), typename C::Layout{});
  auto sg = make_tensor(make_smem_ptr(sm.w), typename C::Layout{});
  auto su = make_tensor(make_smem_ptr(sm.up), typename C::Layout{});
  const int nk = __shfl_sync(0xffffffff, a.d / 128, 0);
  const int mm = (a.m + 127) / 128, nn = a.n / 128;
  const int count = 1 + (mm * nn - 1 - int(blockIdx.x)) / int(gridDim.x);
  auto output = [&](int owner) {
    return reinterpret_cast<__nv_bfloat16*>(sm.output[owner % C::Slots]);
  };
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x / 32 == 10) {
      if (elected) {
        for (int task = 0; task < count; ++task)
          sm.work.publish(task, tile_coord<true>(blockIdx.x + task * gridDim.x, mm, nn), nk);
      }
      return;
    }
    if (threadIdx.x / 32 == 9) {
      for (int task = 0; task < count; ++task) {
        auto tile = sm.work.take_tile(task);
#pragma unroll
        for (int owner = 0; owner < 2; ++owner) {
          if (elected) {
            if constexpr (P != Dual) sm.grant[owner].arrive();
            sm.filled[owner % C::Slots].wait(P == Dual ? (task & 1) : owner);
            auto* out = output(owner);
            const int row = tile.m * 128 + owner * 64;
            SM90_TMA_STORE_2D::copy(&oh, out, tile.n * 128, row);
            SM90_TMA_STORE_2D::copy(&oh, out + 64 * 64, tile.n * 128 + 64, row);
            tma_store_arrive();
            tma_store_wait<0>();  // Both stores finished reading before reuse.
            if constexpr (P == Dual) sm.grant[owner].arrive();
          }
          __syncwarp();
        }
      }
      if (elected) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      return;
    }
    if (threadIdx.x / 32 != 8) return;
    auto state = cutlass::make_producer_start_state<Pipeline>();
    auto mx = tx.get_tma_tensor(make_shape(a.m, a.d));
    auto mg = tg.get_tma_tensor(make_shape(a.n, a.d));
    auto mu = tu.get_tma_tensor(make_shape(a.n, a.d));
    auto cx = tx.get_slice(Int<0>{}), cg = tg.get_slice(Int<0>{}), cu = tu.get_slice(Int<0>{});
    auto xd = cx.partition_D(sx), gd = cg.partition_D(sg), ud = cu.partition_D(su);
    for (int task = 0; task < count; ++task) {
      auto tile = sm.work.take_tile(task);
      if (!leader) continue;
      auto xs = cx.partition_S(local_tile(mx, Shape<_128, _128>{}, make_coord(tile.m, _)));
      auto gs = cg.partition_S(local_tile(mg, Shape<_128, _128>{}, make_coord(tile.n, _)));
      auto us = cu.partition_S(local_tile(mu, Shape<_128, _128>{}, make_coord(tile.n, _)));
      for (int k = 0; k < nk; ++k) {
        pipe.producer_acquire(state);
        auto* barrier = pipe.producer_get_barrier(state);
        const int s = state.index();
        copy(tx.with(*barrier), xs(_, _, _, k), xd(_, _, _, s));
        if constexpr (S::ShareB) {
          // The two ranks need the same pair of B boxes. Rank 0 multicasts
          // Gate, rank 1 multicasts Up. Both local barriers count both.
          bool gate_rank = cute::block_rank_in_cluster() == 0;
          auto* map = gate_rank ? tg.get_tma_descriptor() : tu.get_tma_descriptor();
          auto* dst = (gate_rank ? sm.w : sm.up) + s * 128 * 128;
          SM90_TMA_LOAD_MULTICAST_2D::copy(map, barrier, 3,
              uint64_t(TMA::CacheHintSm90::EVICT_NORMAL), dst, k * 128, tile.n * 128);
        } else {
          copy(tg.with(*barrier), gs(_, _, _, k), gd(_, _, _, s));
          copy(tu.with(*barrier), us(_, _, _, k), ud(_, _, _, s));
        }
        SM90_TMA_LOAD_2D::copy(&ts, barrier, uint64_t(TMA::CacheHintSm90::EVICT_NORMAL),
                               sm.sx[s], tile.m * 128, k);
        ++state;
      }
    }
    // Keep the local shared allocation alive until both CTAs have finished
    // reading every stage and no remote empty notifications remain.
    if constexpr (S::Cluster) {
      if (leader) pipe.producer_tail(state);
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<232>();
  typename C::Mma mma;
  auto thr = mma.get_slice(threadIdx.x);
  auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
  auto uniform = [](auto fragment) {
    auto desc = fragment.data().desc_;
    desc.reg32_[0] = __shfl_sync(0xffffffff, desc.reg32_[0], 0);
    desc.reg32_[1] = __shfl_sync(0xffffffff, desc.reg32_[1], 0);
    return desc;
  };
  auto da = uniform(thr.make_fragment_A(thr.partition_A(sx)));
  auto db = uniform(thr.make_fragment_B(thr.partition_B(sg)));
  const uint32_t ax = da.reg32_[0], bg = db.reg32_[0];
  const uint32_t bu = uniform(thr.make_fragment_B(thr.partition_B(su))).reg32_[0];
  auto part = thr.make_fragment_C(coord);
  auto gate = thr.make_fragment_C(coord), up = thr.make_fragment_C(coord);
  static_assert(size(part) == 64);
  auto* out = output(wg);
  auto* gs = sm.sg + wg * C::Window;
  auto* us = sm.su + wg * C::Window;
  typename Pipeline::PipelineState state;
  auto release = [&] {
    if constexpr (S::WarpRelease) {
      auto& empty = sm.pipeline.empty_barrier_[state.index()];
      cutlass::arch::fence_view_async_shared();
      __syncwarp();
      const unsigned lane = threadIdx.x % 32;
      if constexpr (S::Cluster) {
        if (lane < 2) empty.arrive(lane);
      } else if (lane == 0) {
        empty.arrive();
      }
      __syncwarp();
    } else {
      pipe.consumer_release(state);
    }
    ++state;
  };
  for (int task = 0; task < count; ++task) {
    const size_t offset = sm.work.take_scale_offset(task);
    clear(gate);
    clear(up);
    cutlass::ConsumerToken next{cutlass::BarrierStatus::WaitAgain};
    for (int k = 0; k < nk; ++k) {
      if (k % C::Window == 0) {
        cutlass::arch::NamedBarrier::sync(128, wg);
#pragma unroll
        for (int i = int(threadIdx.x) % 128; i < C::Window; i += 128) {
          if (k + i < nk) {
            gs[i] = a.sg[offset + k + i];
            us[i] = a.su[offset + k + i];
          }
        }
        cutlass::arch::NamedBarrier::sync(128, wg);
      }
      pipe.consumer_wait(state, next);
      const int s = state.index();
      const float x0 = kstage_ld_scale(&sm.sx[s][get<0>(coord(0))]);
      const float x1 = kstage_ld_scale(&sm.sx[s][get<0>(coord(2))]);
      const float g = kstage_ld_scale(gs + k % C::Window);
      const float u = kstage_ld_scale(us + k % C::Window);
      // Reuse the 64-register fragment only after promoting its projection.
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          da.reg32_[0] = ax + s * 1024 + kk * 2;
          db.reg32_[0] = (n ? bu : bg) + s * 1024 + kk * 2;
          kstage_wgmma(da, db, part, kk != 0, cute::make_index_sequence<64>{});
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        if constexpr (!S::AfterScale) {
          if (n == 1) {
            release();
            next = pipe.consumer_try_wait(state, k + 1 >= nk);
          }
        }
        auto& acc = n ? up : gate;
        const float sf0 = x0 * (n ? u : g), sf1 = x1 * (n ? u : g);
#pragma unroll
        for (int i = 0; i < 64; ++i)
          acc(i) = fmaf(part(i), (i & 2) ? sf1 : sf0, acc(i));
      }
      if constexpr (S::AfterScale) {
        release();
        if constexpr (!S::WaitAtUse)
          next = pipe.consumer_try_wait(state, k + 1 >= nk);
      }
    }
    // Consume both accumulators before starting the next tile. Preserve the
    // original BF16 boundaries, including the rounding of SiLU before Up.
    // Only the stores need exclusive access. Waiting earlier also serializes
    // the two WGs' independent activation work. Keep that order as a control.
    if constexpr (!LateGrant) sm.grant[wg].wait(task & 1);
    __nv_bfloat162 packed[32];
#pragma unroll
    for (int i = 0; i < 64; i += 2) {
      float h[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        auto val = __float2bfloat16_rn(kstage_gate_activation(gate(i+j)));
        h[j] = __bfloat162float(val) * kstage_up_value(up(i+j));
      }
      packed[i/2] = __floats2bfloat162_rn(h[0], h[1]);
    }
    if constexpr (LateGrant) {
      // Complete the register-only computation before the slot may block us.
#pragma unroll
      for (int i = 0; i < 32; ++i)
        asm volatile("" :: "r"(__bfloat16_as_ushort(packed[i].x) |
                               (uint32_t(__bfloat16_as_ushort(packed[i].y)) << 16)));
      if constexpr (P == Dual) {
        if (task > 0) sm.grant[wg].wait((task - 1) & 1);
      } else {
        sm.grant[wg].wait(task & 1);
      }
    }
#pragma unroll
    for (int i = 0; i < 64; i += 2) {
      int row = get<0>(coord(i)) - wg * 64, col = get<1>(coord(i));
      int index = (col / 64) * 4096 + typename C::WgOutputLayout{}(row, col % 64);
      *reinterpret_cast<__nv_bfloat162*>(out + index) = packed[i/2];
    }
    tma_store_fence();
    sm.filled[wg % C::Slots].arrive();
  }
}

#include "paired_stream.cuh"

enum class Epilogue { Default, Stream, StreamScalar };

template <bool LateGrant, Policy P = Local, Epilogue E = Epilogue::Default>
int launch(const GemmKStageArgs& a, cudaStream_t stream) {
  using C = Config<P>;
  auto layout = typename C::Layout{}(_, _, 0);
  auto load = [&](const Fp8* ptr, int rows) {
    auto t = make_tensor(make_gmem_ptr(ptr), make_layout(make_shape(rows, a.d), make_stride(a.d, _1{})));
    return make_tma_copy(SM90_TMA_LOAD{}, t, layout);
  };
  auto tx = load(a.x, a.m), tg = load(a.wg, a.n), tu = load(a.wu, a.n);
  int nk = a.d / 128, pm = (a.m + 3) / 4 * 4;
  alignas(64) TmaDescriptor ts{}, oh{};
  auto encode = [](TmaDescriptor* desc, void* ptr, CUtensorMapDataType dtype,
                   uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1,
                   CUtensorMapSwizzle swizzle) {
    cuuint64_t dims[] = {d0, d1}, strides[] = {stride};
    cuuint32_t box[] = {b0, b1}, steps[] = {1, 1};
    return cuTensorMapEncodeTiled(desc, dtype, 2, ptr, dims, strides, box, steps,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  };
  if (encode(&ts, a.sx_transposed, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, a.m, nk, pm * 4,
             128, 1, CU_TENSOR_MAP_SWIZZLE_NONE) != CUDA_SUCCESS ||
      encode(&oh, a.up, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a.n, a.m, a.n * 2,
             64, 64, CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS) return cudaErrorInvalidValue;
  auto kernel = paired_gate_up<LateGrant, P, decltype(tx)>;
  constexpr bool streaming = E != Epilogue::Default;
  if constexpr (streaming) {
    static_assert(P == Local);
    kernel = paired_stream<E == Epilogue::Stream, decltype(tx)>;
  }
  constexpr int bytes = streaming ? sizeof(StreamStorage) : sizeof(typename C::Storage);
  auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) return err;
  kstage_transpose_scales<<<dim3((nk+31)/32, (a.m+31)/32), dim3(32, 8), 0, stream>>>(
      a.sx, a.sx_transposed, a.m, nk, pm);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;
  int tasks = ((a.m + 127) / 128) * (a.n / 128);
  if constexpr (Sync<P>::Cluster) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(tasks < 132 ? tasks : 132);
    config.blockDim = dim3(384);
    config.dynamicSmemBytes = bytes;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, a, tx, tg, tu, ts, oh);
  }
  kernel<<<tasks < 132 ? tasks : 132, 384, bytes, stream>>>(a, tx, tg, tu, ts, oh);
  return cudaGetLastError();
}
}  // namespace paired_n256

extern "C" int gemm_n256_run(const GemmKStageArgs* a, int variant, cudaStream_t stream) {
  if (!a || a->m <= 0 || a->n <= 0 || a->d <= 0 || a->n % 128 || a->d % 128 ||
      !a->x || !a->wg || !a->wu || !a->sx || !a->sg || !a->su ||
      !a->up || !a->sx_transposed) return cudaErrorInvalidValue;
  if (variant == 1) return paired_n256::launch<false>(*a, stream);
  if (variant == 3) return paired_n256::launch<true>(*a, stream);
  using namespace paired_n256;
  // Grouped order has runs of 8 M tiles and one final run. An even run
  // length and even grid stride keep every pair on one weight tile. Avoid
  // empty partners and mismatched producer tails by falling back otherwise.
  if (variant >= 9 && variant <= 12 && ((a->m + 127) / 128) % 2)
    return launch<true>(*a, stream);
  // The streaming path loads two complete 32-float weight-scale rows
  // with bulk copies. Other D or unaligned rows use the generic pipeline.
  if ((variant == 24 || variant == 29) &&
      (a->d != 4096 || ((reinterpret_cast<uintptr_t>(a->sg) |
                         reinterpret_cast<uintptr_t>(a->su)) & 15)))
    return launch<true>(*a, stream);
  switch (variant) {
    case 5: return launch<true, Warp>(*a, stream);
    case 6: return launch<true, Post>(*a, stream);
    case 7: return launch<true, OnDemand>(*a, stream);
    case 9: return launch<true, PairOnly>(*a, stream);
    case 10: return launch<true, Multicast>(*a, stream);
    case 11: return launch<true, MulticastPost>(*a, stream);
    case 12: return launch<true, MulticastDemand>(*a, stream);
    case 15: return launch<true, Compact>(*a, stream);
    case 16: return launch<true, Dual>(*a, stream);
    case 24: return launch<true, Local, Epilogue::StreamScalar>(*a, stream);
    case 29: return launch<true, Local, Epilogue::Stream>(*a, stream);
    default: return cudaErrorInvalidValue;
  }
}
