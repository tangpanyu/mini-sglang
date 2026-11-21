// Included after the experimental M128 work-queue implementation. Reuse its
// FP8 MMA atom, BF16 rounding, scale transpose, tile order and ticket ABI.
namespace rolling_ffn {

constexpr int Stages = 4;
constexpr int Tile = 128;
constexpr int HalfRows = 64;
constexpr int TileElements = Tile * Tile;
constexpr int FragmentElements = HalfRows * Tile;
using Pipe = cutlass::PipelineTmaAsync<Stages>;
using Math = KStageConfig<2, 3, 15, true>;
using Layout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{}, Shape<_128, _128>{}));
using Barrier = cutlass::arch::ClusterBarrier;
enum Projection { Gate, Up };

// Warp 8 loads inputs. Warps 9 and 10 each retire the output of one math WG.
// Warp 11 publishes the original swizzled task stream for all four roles.
struct Shared {
  alignas(1024) Fp8 x[Stages][TileElements], w[Stages][TileElements];
  alignas(1024) Bf16 fragment[2][2][FragmentElements];  // [Gate/Up][math WG]
  alignas(128) float x_scale[Stages][Tile];
  typename Pipe::SharedStorage input;
  TaskQueue work;
  Barrier ready[2][2], free[2][2];
};
static_assert(sizeof(Shared) <= 227 * 1024);

enum Event { GateFirst, GateFourth, GateEighth, GateLast, UpFirst, UpLast,
             UpPublished, UpEpilogue, StoreSourceFree, EventCount };

template<bool Trace>
CUTE_DEVICE void stamp(unsigned long long* trace, int sequence, Event event) {
  if constexpr (Trace) {
    if (blockIdx.x == 0 && (threadIdx.x == 0 || threadIdx.x == 288)) {
      unsigned long long time;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time) :: "memory");
      trace[sequence * EventCount + event] = time;
    }
  }
}

CUTE_DEVICE void load_inputs(Shared& sm, Pipe& pipe, int count, int nk, bool elected,
    const TmaDescriptor& x, const TmaDescriptor& gate, const TmaDescriptor& up,
    const TmaDescriptor& scales) {
  auto state = cutlass::make_producer_start_state<Pipe>();
  constexpr uint64_t hint = uint64_t(TMA::CacheHintSm90::EVICT_NORMAL);
  for (int seq = 0; seq < count; ++seq) {
    const auto tile = sm.work.take_tile(seq);
    if (elected) {
      for (int kind = Gate; kind <= Up; ++kind) {
        for (int k = 0; k < nk; ++k) {
          pipe.producer_acquire(state);
          auto* bar = pipe.producer_get_barrier(state);
          const int slot = state.index();
          SM90_TMA_LOAD_2D::copy(&x, bar, hint, sm.x[slot], k * Tile, tile.m * Tile);
          SM90_TMA_LOAD_2D::copy(kind == Gate ? &gate : &up, bar, hint, sm.w[slot], k * Tile, tile.n * Tile);
          SM90_TMA_LOAD_2D::copy(&scales, bar, hint, sm.x_scale[slot], tile.m * Tile, k);
          ++state;
        }
      }
    }
  }
  if (elected) pipe.producer_tail(state);
}

template<bool Trace>
CUTE_DEVICE void store_outputs(Shared& sm, int owner, int count, bool elected,
                              const TmaDescriptor& out, unsigned long long* trace) {
  const int lane = threadIdx.x % 32;
  auto* gate = reinterpret_cast<__nv_bfloat162*>(sm.fragment[Gate][owner]);
  auto* up = reinterpret_cast<__nv_bfloat162*>(sm.fragment[Up][owner]);
  for (int seq = 0; seq < count; ++seq) {
    const auto tile = sm.work.take_tile(seq);
    const int phase = seq & 1;
    sm.ready[Gate][owner].wait(phase);
    // G and U have the same physical swizzle. Each lane consumes its own entries.
    #pragma unroll 4
    for (int i = lane; i < FragmentElements / 2; i += 32) {
      const float2 g = __bfloat1622float2(gate[i]);
      gate[i] = __floats2bfloat162_rn(kstage_gate_activation(g.x), kstage_gate_activation(g.y));
    }
    sm.ready[Up][owner].wait(phase);
    stamp<Trace>(trace, seq, UpEpilogue);
    #pragma unroll 4
    for (int i = lane; i < FragmentElements / 2; i += 32) {
      const float2 g = __bfloat1622float2(gate[i]);
      const float2 u = __bfloat1622float2(up[i]);
      up[i] = __floats2bfloat162_rn(g.x * kstage_up_value(u.x), g.y * kstage_up_value(u.y));
    }
    sm.free[Gate][owner].arrive();
    tma_store_fence();
    __syncwarp();
    if (elected) {
      const int row = tile.m * Tile + owner * HalfRows;
      const int col = tile.n * Tile;
      SM90_TMA_STORE_2D::copy(&out, sm.fragment[Up][owner], col, row);
      SM90_TMA_STORE_2D::copy(&out, sm.fragment[Up][owner] + HalfRows * 64, col + 64, row);
      tma_store_arrive();
      tma_store_wait<0>();
    }
    __syncwarp();
    stamp<Trace>(trace, seq, StoreSourceFree);
    sm.free[Up][owner].arrive();
  }
  if (elected) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

template<bool Trace>
CUTE_DEVICE void stamp_group(unsigned long long* trace, int seq, int q, int nk) {
  if constexpr (Trace) {
    if (q == 0) stamp<true>(trace, seq, GateFirst);
    if (q == 3 && q < nk) stamp<true>(trace, seq, GateFourth);
    if (q == 7 && q < nk) stamp<true>(trace, seq, GateEighth);
    if (q == nk - 1) stamp<true>(trace, seq, GateLast);
    if (q == nk) stamp<true>(trace, seq, UpFirst);
    if (q == 2 * nk - 1) stamp<true>(trace, seq, UpLast);
  }
}

template<class Part>
CUTE_DEVICE void mma_four(int slot, GmmaDescriptor x, GmmaDescriptor w, Part& part) {
  const int base = slot * (TileElements / 16);
  const auto xlo = x.reg32_[0] + base, wlo = w.reg32_[0] + base;
  #pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    x.reg32_[0] = xlo + kk * 2;
    w.reg32_[0] = wlo + kk * 2;
    kstage_wgmma(x, w, part, kk != 0, cute::make_index_sequence<64>{});
  }
}

// Put both K128 results in one hardware group. Both register banks are
// read only after the group completes. Branches and scale promotion cannot
// make ptxas lose track of an outstanding destination across loop backedges.
template<bool Pair, bool Trace, class Part>
CUTE_DEVICE void compute_groups(Pipe& pipe, Pipe::PipelineState& issued,
    GmmaDescriptor x, GmmaDescriptor w, Part& left, Part& right,
    unsigned long long* trace, int seq, int q, int nk) {
  pipe.consumer_wait(issued);
  int first = issued.index();
  ++issued;
  int second = issued.index();
  if constexpr (Pair) {
    pipe.consumer_wait(issued);
    ++issued;
    warpgroup_fence_operand(right);
  }
  warpgroup_fence_operand(left);
  warpgroup_arrive();
  mma_four(first, x, w, left);
  stamp_group<Trace>(trace, seq, q, nk);
  if constexpr (Pair) {
    mma_four(second, x, w, right);
    bool next = q + 1 == 2 * nk;
    stamp_group<Trace>(trace, seq + int(next), next ? 0 : q + 1, nk);
  }
  warpgroup_commit_batch();
  warpgroup_wait<0>();
  warpgroup_fence_operand(left);
  if constexpr (Pair) warpgroup_fence_operand(right);
}

template<bool Trace, class Part, class Coord>
CUTE_DEVICE void retire(Shared& sm, Pipe& pipe, Pipe::PipelineState& retired,
    Part& part, Part& acc, Coord const& coord, const GemmKStageArgs& a, int wg,
    int seq, int q, int nk, size_t scale_offset, float& weight_lane, unsigned long long* trace) {
  const int kind = q < nk ? Gate : Up;
  const int k = q < nk ? q : q - nk;
  const int lane = threadIdx.x % 32;
  if ((k & 31) == 0) {
    const float* ws = kind == Gate ? a.sg : a.su;
    weight_lane = k + lane < nk ? ws[scale_offset + k + lane] : 0.f;
  }
  float ws = __shfl_sync(0xffffffff, weight_lane, k & 31);
  const int slot = retired.index();
  float sf0 = sm.x_scale[slot][get<0>(coord(0))] * ws;
  float sf1 = sm.x_scale[slot][get<0>(coord(2))] * ws;
  pipe.consumer_release(retired);
  ++retired;
  if (k == 0) clear(acc);
  #pragma unroll
  for (int i = 0; i < 64; ++i)
    acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
  if (k == nk - 1) {
    if (seq) sm.free[kind][wg].wait((seq - 1) & 1);
    auto* dst = sm.fragment[kind][wg];
    #pragma unroll
    for (int i = 0; i < 64; i += 2) {
      int row = get<0>(coord(i)) - wg * HalfRows, col = get<1>(coord(i));
      int offset = (col / 64) * (64 * HalfRows) + typename Math::WgOutputLayout{}(row, col % 64);
      *reinterpret_cast<__nv_bfloat162*>(dst + offset) = __floats2bfloat162_rn(acc(i), acc(i + 1));
    }
    sm.ready[kind][wg].arrive();
    if (kind == Up) stamp<Trace>(trace, seq, UpPublished);
  }
}

template<int Unroll, bool Trace>
__global__ __launch_bounds__(384) void gemm_rolling(GemmKStageArgs a, int window,
    __grid_constant__ const TmaDescriptor x, __grid_constant__ const TmaDescriptor gate,
    __grid_constant__ const TmaDescriptor up, __grid_constant__ const TmaDescriptor scales,
    __grid_constant__ const TmaDescriptor out, unsigned long long* trace) {
  extern __shared__ __align__(1024) unsigned char buffer[];
  auto& sm = *reinterpret_cast<Shared*>(buffer);
  int warp = threadIdx.x / 32, wg = __shfl_sync(0xffffffff, int(threadIdx.x / 128), 0);
  bool elected = elect_one_sync();
  int mm = (a.m + Tile - 1) / Tile, nn = a.n / Tile, nk = a.d / Tile;
  int count = 1 + (mm * nn - 1 - int(blockIdx.x)) / int(gridDim.x);
  typename Pipe::Params pp{};
  pp.role = wg < 2 ? Pipe::ThreadCategory::Consumer : Pipe::ThreadCategory::Producer;
  pp.is_leader = warp == 8 && elected;
  pp.num_producers = 1;
  pp.num_consumers = 256;
  pp.initializing_warp = 8;
  pp.transaction_bytes = 2 * TileElements + Tile * sizeof(float);
  Pipe pipe(sm.input, pp, Shape<_1, _1, _1>{});
  if (threadIdx.x == 256) {
    for (int i = 0; i < TaskQueue::Depth; ++i) {
      sm.work.ready[i].init(1);
      sm.work.free[i].init(256 + 32 + 64);  // math, input, two output warps
    }
    for (int kind = Gate; kind <= Up; ++kind) {
      for (int owner = 0; owner < 2; ++owner) {
        sm.ready[kind][owner].init(128);
        sm.free[kind][owner].init(32);
      }
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp == 11) {
      if (elected)
        for (int seq = 0; seq < count; ++seq)
          sm.work.publish(seq, tile_coord<true>(int(blockIdx.x) + seq * int(gridDim.x), mm, nn), nk);
    } else if (warp == 8) {
      load_inputs(sm, pipe, count, nk, elected, x, gate, up, scales);
    } else {
      store_outputs<Trace>(sm, warp - 9, count, elected, out, trace);
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<232>();
  typename Math::Mma mma;
  auto thr = mma.get_slice(threadIdx.x);
  auto cd = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
  auto sx = make_tensor(make_smem_ptr(&sm.x[0][0]), Layout{});
  auto sw = make_tensor(make_smem_ptr(&sm.w[0][0]), Layout{});
  auto broadcast = [](GmmaDescriptor d) {
    d.reg32_[0] = __shfl_sync(0xffffffff, d.reg32_[0], 0);
    d.reg32_[1] = __shfl_sync(0xffffffff, d.reg32_[1], 0);
    return d;
  };
  const auto xd = broadcast(thr.make_fragment_A(thr.partition_A(sx)).data().desc_);
  const auto wd = broadcast(thr.make_fragment_B(thr.partition_B(sw)).data().desc_);
  auto even = thr.make_fragment_C(cd), odd = thr.make_fragment_C(cd), acc = thr.make_fragment_C(cd);
  Pipe::PipelineState issued, retired;
  int span = window ? window : count;
  for (int begin = 0; begin < count; begin += span) {
    int end = min(begin + span, count);
    // A window starts with Gate K128 #0. Shift the pairs by one so that
    // Up(t)'s last group and Gate(t+1)'s first group share one hardware batch.
    if (begin) sm.free[Up][wg].wait((begin - 1) & 1);
    size_t weight_offset = sm.work.take_scale_offset(begin);
    float weight_lane = 0.f;
    compute_groups<false, Trace>(pipe, issued, xd, wd, even, odd, trace, begin, 0, nk);
    retire<Trace>(sm, pipe, retired, even, acc, cd, a, wg, begin, 0, nk, weight_offset, weight_lane, trace);
    for (int base = begin; base < end; base += Unroll) {
      #pragma unroll
      for (int i = 0; i < Unroll; ++i) {
        const int seq = base + i;
        if (Unroll > 1 && seq >= end) break;
        for (int q = 1; q < 2 * nk; q += 2) {
          bool crosses_task = q + 1 == 2 * nk;
          if (crosses_task && seq + 1 == end) {
            compute_groups<false, Trace>(pipe, issued, xd, wd, even, odd, trace, seq, q, nk);
            retire<Trace>(sm, pipe, retired, even, acc, cd, a, wg, seq, q, nk, weight_offset, weight_lane, trace);
          } else {
            compute_groups<true, Trace>(pipe, issued, xd, wd, even, odd, trace, seq, q, nk);
            retire<Trace>(sm, pipe, retired, even, acc, cd, a, wg, seq, q, nk, weight_offset, weight_lane, trace);
            if (crosses_task) weight_offset = sm.work.take_scale_offset(seq + 1);
            retire<Trace>(sm, pipe, retired, odd, acc, cd, a, wg, seq + int(crosses_task),
                          crosses_task ? 0 : q + 1, nk, weight_offset, weight_lane, trace);
          }
        }
      }
    }
  }
}

template<int Unroll, bool Trace = false>
int launch(const GemmKStageArgs& a, cudaStream_t stream, int window, unsigned long long* trace = nullptr) {
  const int nk = a.d / Tile, pm = (a.m + 3) / 4 * 4;
  alignas(64) TmaDescriptor x{}, g{}, u{}, s{}, out{};
  auto encode = [](TmaDescriptor& map, const void* ptr, CUtensorMapDataType dtype,
      uint64_t width, uint64_t height, uint64_t bytes_per_row, uint32_t box_x, uint32_t box_y,
      CUtensorMapSwizzle swizzle) {
    cuuint64_t dims[] = {width, height}, strides[] = {bytes_per_row};
    cuuint32_t box[] = {box_x, box_y}, step[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, dtype, 2, const_cast<void*>(ptr), dims, strides, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  };
  auto fp8 = [&](TmaDescriptor& map, const void* ptr, int rows) {
    return encode(map, ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, a.d, rows, a.d, Tile, Tile, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  if (fp8(x, a.x, a.m) || fp8(g, a.wg, a.n) || fp8(u, a.wu, a.n) ||
      encode(s, a.sx_transposed, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, a.m, nk, pm * 4, Tile, 1, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      encode(out, a.up, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a.n, a.m, a.n * 2, 64, HalfRows, CU_TENSOR_MAP_SWIZZLE_128B))
    return cudaErrorInvalidValue;
  auto kernel = gemm_rolling<Unroll, Trace>;
  auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared));
  if (err != cudaSuccess) return err;
  kstage_transpose_scales<<<dim3((nk + 31) / 32, (a.m + 31) / 32), dim3(32, 8), 0, stream>>>(
      a.sx, a.sx_transposed, a.m, nk, pm);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  const int tasks = ((a.m + 127) / Tile) * (a.n / Tile);
  kernel<<<min(tasks, 132), 384, sizeof(Shared), stream>>>(a, window, x, g, u, s, out, trace);
  return cudaGetLastError();
}

}  // namespace rolling_ffn

extern "C" int gemm_rolling_run(const GemmKStageArgs* a, int variant, cudaStream_t stream) {
  if (!a || !a->x || !a->wg || !a->wu || !a->sx || !a->sg || !a->su || !a->up || !a->sx_transposed ||
      a->m <= 0 || a->n <= 0 || a->d <= 0 || a->n % 128 || a->d % 128) return cudaErrorInvalidValue;
  switch (variant) {
    case 0: case 1: case 2: case 4: case 8: return rolling_ffn::launch<1>(*a, stream, variant);
    case 12: return rolling_ffn::launch<2>(*a, stream, 0);
    case 14: return rolling_ffn::launch<4>(*a, stream, 0);
    case 18: return rolling_ffn::launch<8>(*a, stream, 0);
    default: return cudaErrorInvalidValue;
  }
}

extern "C" int gemm_rolling_trace(const GemmKStageArgs* a, int window, cudaStream_t stream,
                                 unsigned long long* timestamps, size_t words) {
  if (!a || !timestamps || window < 0 || a->m <= 0 || a->n <= 0 || a->d <= 0 ||
      a->n % 128 || a->d % 128) return cudaErrorInvalidValue;
  size_t tasks = size_t((a->m + 127) / 128) * (a->n / 128);
  if (words < ((tasks + 131) / 132) * rolling_ffn::EventCount) return cudaErrorInvalidValue;
  return rolling_ffn::launch<1, true>(*a, stream, window, timestamps);
}
