// Hopper FP8 block-scaled paired Gate/Up GEMM with a fused SwiGLU epilogue.
//
// Mainloop and persistent scheduler are the CUTLASS example-67 SM90 cooperative
// implementation (see SOURCES.md).  The output collective is local.  Weight
// rows are prepacked in [G64,U64] blocks, so both halves of one MMA accumulator
// belong to the same thread.  The 128-row weight scales are duplicated into
// 64-row scale blocks in the same order.  Packing is a one-time weight operation.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;
using PairedFp8 = cutlass::float_e4m3_t;
using PairedBf16 = cutlass::bfloat16_t;
#ifndef PAIRED_TILE_M
#define PAIRED_TILE_M 128
#endif
static_assert(PAIRED_TILE_M == 128 || PAIRED_TILE_M == 256);
using PairedTile = Shape<Int<PAIRED_TILE_M>, _128, _128>;
using PairedCluster = Shape<_1, _2, _1>;
using PairedScales = cutlass::detail::Sm90BlockwiseScaleConfig<
    1, 64, 128, GMMA::Major::MN, GMMA::Major::K>;
using PairedScaleA = decltype(PairedScales::deduce_layoutSFA());
using PairedScaleB = decltype(PairedScales::deduce_layoutSFB());

// Dummy supplies the CUTLASS adapter's alignment and pipeline types.  Its TMA
// output implementation is not invoked: the paired output has half as many
// columns as the GEMM.  Each math WG owns its own 64x64 BF16 output slot.
using PairedDummyEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, PairedTile, PairedCluster,
    Shape<_128, _128>, float, float, void, cutlass::layout::ColumnMajor, 1,
    PairedBf16, cutlass::layout::RowMajor, 8,
    cutlass::epilogue::TmaWarpSpecializedCooperative,
    cutlass::epilogue::fusion::Sm90EVT<cutlass::epilogue::fusion::Sm90AccFetch>>::CollectiveOp;

template <bool TmaOutput>
struct PairedEpilogue {
  using ElementC = typename PairedDummyEpilogue::ElementC;
  using StrideC = typename PairedDummyEpilogue::StrideC;
  using ElementD = typename PairedDummyEpilogue::ElementD;
  using StrideD = typename PairedDummyEpilogue::StrideD;
  using DispatchPolicy = typename PairedDummyEpilogue::DispatchPolicy;
  using ThreadEpilogueOp = typename PairedDummyEpilogue::ThreadEpilogueOp;
  using GmemTiledCopyC = typename PairedDummyEpilogue::GmemTiledCopyC;
  using GmemTiledCopyD = typename PairedDummyEpilogue::GmemTiledCopyD;
  using LoadPipeline = typename PairedDummyEpilogue::LoadPipeline;
  using LoadPipelineState = typename PairedDummyEpilogue::LoadPipelineState;
  using StorePipeline = typename PairedDummyEpilogue::StorePipeline;
  using StorePipelineState = typename PairedDummyEpilogue::StorePipelineState;
  using PipelineStorage = typename LoadPipeline::SharedStorage;
  static constexpr bool RequiresTransactionBytes = false;

  struct TensorStorage {
    // One independently synchronized 8 KiB slot per math WG.  No storage is
    // carved out in the direct-global-store control variant.
    alignas(128) cute::array<PairedBf16, TmaOutput ? 2 * 64 * 64 : 0> output;
  };
  struct SharedStorage { TensorStorage tensors; PipelineStorage pipeline; };
  struct Arguments {
    PairedBf16* output;
    int output_n;
    alignas(64) CUtensorMap tma_output;
  };
  using Params = Arguments;
  Params const& params;

  CUTLASS_HOST_DEVICE PairedEpilogue(Params const& p, TensorStorage&) : params(p) {}
  template<class Shape> static Params to_underlying_arguments(Shape const&, Arguments const& a, void*) { return a; }
  template<class Shape> static size_t get_workspace_size(Shape const&, Arguments const&) { return 0; }
  template<class Shape>
  static cutlass::Status initialize_workspace(Shape const&, Arguments const&, void*, cudaStream_t,
                                               cutlass::CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }
  template<class Shape> static bool can_implement(Shape const&, Arguments const& a) {
    return a.output && a.output_n > 0 && a.output_n % 128 == 0;
  }
  template<class Tile> CUTLASS_HOST_DEVICE static constexpr int get_load_pipe_increment(Tile) { return 1; }
  template<class Tile> CUTLASS_HOST_DEVICE static constexpr int get_store_pipe_increment(Tile) { return 1; }
  CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const&) {}
  CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }
  template<class... Args>
  CUTLASS_DEVICE auto load(LoadPipeline, LoadPipelineState s, Args&&...) { return s; }
  CUTLASS_DEVICE auto load_tail(LoadPipeline, LoadPipelineState s) { return s; }

  CUTLASS_DEVICE static float activate(float value) {
    // Match SGLang's BF16 GEMM outputs and FP32 SiLU/multiply arithmetic.
    float g = __bfloat162float(__float2bfloat16_rn(value));
    g = fminf(g, 10.0f);
    return __fdividef(g, 1.0f + __expf(-g));
  }
  CUTLASS_DEVICE static float up_value(float value) {
    float u = __bfloat162float(__float2bfloat16_rn(value));
    return fminf(fmaxf(u, -10.0f), 10.0f);
  }

  template<class ProblemShape, class TileShape, class TileCoord,
           class AccEngine, class AccLayout, class TiledMma>
  CUTLASS_DEVICE auto store(
      LoadPipeline, LoadPipelineState load_state, StorePipeline,
      StorePipelineState store_state, ProblemShape problem, TileShape tile,
      TileCoord tile_coord, Tensor<AccEngine, AccLayout> accum, TiledMma mma,
      int thread_idx, TensorStorage& shared, int = -1) {
    static_assert(decltype(size(accum))::value == PAIRED_TILE_M / 2,
                  "unexpected FP32 accumulator count/thread");
    auto coords = mma.get_thread_slice(thread_idx).partition_C(
        make_identity_tensor(take<0, 2>(tile)));
    int const wg = thread_idx / 128;
    int const lane = thread_idx % 128;
    bool const elected = cute::elect_one_sync();
    bool const leader = lane < 32 && elected;
    int const m_base = int(get<0>(tile_coord)) * PAIRED_TILE_M;
    int const n_base = int(get<1>(tile_coord)) * 64;
    int const m = int(get<0>(problem));

    #pragma unroll
    for (int wave = 0; wave < PAIRED_TILE_M / 128; ++wave) {
      if constexpr (TmaOutput) {
        // Only the issuing thread owns this WG's bulk group.  It must finish
        // reading the prior shared slot before this WG may overwrite the slot.
        if (leader) cute::tma_store_wait<0>();
        asm volatile("barrier.sync %0, 128;" :: "r"(8 + wg) : "memory");
      }
      #pragma unroll
      for (int i = 0; i < 32; i += 2) {
        int const j = wave * 64 + i;
        auto c = coords(j);
        int const row = int(get<0>(c));
        int const col = int(get<1>(c));
        float h0 = activate(accum(j)) * up_value(accum(j + 32));
        float h1 = activate(accum(j + 1)) * up_value(accum(j + 33));
        __nv_bfloat162 h = __floats2bfloat162_rn(h0, h1);
        if constexpr (TmaOutput) {
          int const offset = wg * 64 * 64 + (row - wave * 128 - wg * 64) * 64 + col;
          *reinterpret_cast<__nv_bfloat162*>(shared.output.data() + offset) = h;
        } else {
          if (m_base + row < m && n_base + col + 1 < params.output_n) {
            auto* out = reinterpret_cast<__nv_bfloat16*>(params.output);
            *reinterpret_cast<__nv_bfloat162*>(out + size_t(m_base + row) * params.output_n + n_base + col) = h;
          }
        }
      }
      if constexpr (TmaOutput) {
        // Publish each writer's shared stores before one elected lane starts S2G.
        cute::tma_store_fence();
        asm volatile("barrier.sync %0, 128;" :: "r"(8 + wg) : "memory");
        if (leader) {
          cute::SM90_TMA_STORE_2D::copy(&params.tma_output, shared.output.data() + wg * 64 * 64,
                                        n_base, m_base + wave * 128 + wg * 64);
          cute::tma_store_arrive();
        }
      }
    }
    return cute::make_tuple(load_state, store_state);
  }

  CUTLASS_DEVICE auto store_tail(LoadPipeline, LoadPipelineState load_state,
                                  StorePipeline, StorePipelineState store_state) {
    if constexpr (TmaOutput) {
      int const lane = int(threadIdx.x) % 128;
      bool const elected = cute::elect_one_sync();
      if (lane < 32 && elected) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    return cute::make_tuple(load_state, store_state);
  }
};

template<bool TmaOutput>
struct PairedGemmConfig {
  using Epilogue = PairedEpilogue<TmaOutput>;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, PairedFp8,
      cute::tuple<cutlass::layout::RowMajor, PairedScaleA>, 16, PairedFp8,
      cute::tuple<cutlass::layout::ColumnMajor, PairedScaleB>, 16, float,
      PairedTile, PairedCluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8Blockwise>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// Convert row-major [M,K/128] X scales into CUTLASS's MN-major scale layout.
__global__ void paired_transpose_x_scales(float const* src, float* dst, int m, int nk) {
  __shared__ float tile[32][33];
  int k = int(blockIdx.x) * 32 + int(threadIdx.x);
  int row = int(blockIdx.y) * 32 + int(threadIdx.y);
  #pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (row + j < m && k < nk) tile[threadIdx.y + j][threadIdx.x] = src[size_t(row + j) * nk + k];
  }
  __syncthreads();
  row = int(blockIdx.y) * 32 + int(threadIdx.x);
  k = int(blockIdx.x) * 32 + int(threadIdx.y);
  #pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (row < m && k + j < nk) dst[size_t(k + j) * m + row] = tile[threadIdx.x][threadIdx.y + j];
  }
}

template<bool TmaOutput>
int paired_launch(const void* x, const void* w, const float* sx, const float* sw, float* sx_t,
                  void* output, int m, int n, int k, void* workspace, size_t workspace_bytes,
                  cudaStream_t stream) {
  if (!x || !w || !sx || !sw || !sx_t || !output || m <= 0 || n <= 0 || k <= 0 ||
      n % 128 || k % 128 || m % 4) return int(cudaErrorInvalidValue);
  using G = typename PairedGemmConfig<TmaOutput>::Gemm;
  auto shape = make_shape(m, 2 * n, k, 1);
  auto sa = cutlass::make_cute_packed_stride(typename G::GemmKernel::StrideA{}, make_shape(m, k, 1));
  auto sb = cutlass::make_cute_packed_stride(typename G::GemmKernel::StrideB{}, make_shape(2 * n, k, 1));
  typename PairedEpilogue<TmaOutput>::Arguments epi{};
  epi.output = static_cast<PairedBf16*>(output);
  epi.output_n = n;
  if constexpr (TmaOutput) {
    cuuint64_t dims[] = {uint64_t(n), uint64_t(m)}, strides[] = {uint64_t(n) * sizeof(PairedBf16)};
    cuuint32_t box[] = {64, 64}, element_strides[] = {1, 1};
    CUresult rc = cuTensorMapEncodeTiled(&epi.tma_output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        output, dims, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return 20000 + int(rc);
  }
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, shape,
      {static_cast<const PairedFp8*>(x), sa, static_cast<const PairedFp8*>(w), sb, sx_t,
       PairedScales::tile_atom_to_shape_SFA(shape), sw, PairedScales::tile_atom_to_shape_SFB(shape)}, epi};
  args.scheduler.max_swizzle_size = 8;
  if (G::get_workspace_size(args) > workspace_bytes) return -1;
  G gemm;
  auto status = gemm.can_implement(args);
  if (status != cutlass::Status::kSuccess) return 10000 + int(status);
  status = gemm.initialize(args, workspace, stream);
  if (status != cutlass::Status::kSuccess) return 10000 + int(status);
  paired_transpose_x_scales<<<dim3((k / 128 + 31) / 32, (m + 31) / 32), dim3(32, 8), 0, stream>>>(sx, sx_t, m, k / 128);
  auto err = cudaGetLastError();
  if (err != cudaSuccess) return int(err);
  status = gemm.run(stream);
  return status == cutlass::Status::kSuccess ? int(cudaGetLastError()) : 10000 + int(status);
}

extern "C" int cutlass_paired_run(const void* x, const void* w, const float* sx, const float* sw,
    float* sx_t, void* output, int m, int n, int k, void* workspace, size_t workspace_bytes,
    int tma_output, cudaStream_t stream) {
  if (tma_output == 0) return paired_launch<false>(x,w,sx,sw,sx_t,output,m,n,k,workspace,workspace_bytes,stream);
  if (tma_output == 1) return paired_launch<true>(x,w,sx,sw,sx_t,output,m,n,k,workspace,workspace_bytes,stream);
  return int(cudaErrorInvalidValue);
}

extern "C" int cutlass_paired_info(int which, int tma_output) {
  if (tma_output == 0) {
    using C = PairedGemmConfig<false>;
    if (which == 0) return C::Main::DispatchPolicy::Stages;
    if (which == 1) return sizeof(typename C::Kernel::SharedStorage);
    if (which == 2) return PAIRED_TILE_M;
  } else if (tma_output == 1) {
    using C = PairedGemmConfig<true>;
    if (which == 0) return C::Main::DispatchPolicy::Stages;
    if (which == 1) return sizeof(typename C::Kernel::SharedStorage);
    if (which == 2) return PAIRED_TILE_M;
  }
  return -1;
}

// Host-only proof of the hardcoded WGMMA fragment pairing, including adjacent
// BF16 output pairs and the row owned by each WG.  This runs without an H200.
extern "C" int cutlass_paired_check_layout() {
  using Main = PairedGemmConfig<true>::Main;
  typename Main::TiledMma mma;
  for (int t = 0; t < 256; ++t) {
    auto coords = mma.get_thread_slice(t).partition_C(make_identity_tensor(Shape<Int<PAIRED_TILE_M>, _128>{}));
    for (int wave = 0; wave < PAIRED_TILE_M / 128; ++wave) {
      for (int i = 0; i < 32; i += 2) {
        int j = wave * 64 + i;
        auto a = coords(j), b = coords(j + 1), u = coords(j + 32), v = coords(j + 33);
        int row = int(get<0>(a)), col = int(get<1>(a));
        if (row / 128 != wave || (row % 128) / 64 != t / 128 || col >= 64 || col % 2 ||
            int(get<0>(b)) != row || int(get<1>(b)) != col + 1 ||
            int(get<0>(u)) != row || int(get<1>(u)) != col + 64 ||
            int(get<0>(v)) != row || int(get<1>(v)) != col + 65) return -1;
      }
    }
  }
  // CUTLASS's scale-copy partition for N64 puts both output scale slots in
  // each lane.  The local override consequently permits only lane 0 to copy.
  auto scale = make_tensor(counting_iterator<int>{}, typename Main::SmemLayoutSFB{});
  auto copy = make_tiled_copy(typename Main::CopyAtomSFB{}, Layout<Shape<_32>>{}, Layout<Shape<_1>>{});
  for (int t = 0; t < 2; ++t) {
    auto partition = copy.get_slice(t).partition_D(scale);
    auto compact = filter_zeros(partition(_, _, _, _0{}));
    if (size(compact) != 2 || int(compact(0)) != 0 || int(compact(1)) != 1) return -2;
  }
  auto global_layout = PairedScales::tile_atom_to_shape_SFB(make_shape(PAIRED_TILE_M, 512, 384, 1));
  auto global = make_tensor(counting_iterator<int>{}, global_layout);
  auto tiles = local_tile(global, PairedTile{}, make_coord(_, _, _), Step<X, _1, _1>{});
  for (int n = 0; n < 4; ++n) {
    auto slice = tiles(_, _, n, _, 0);
    auto partition = copy.get_slice(0).partition_S(slice);
    for (int k = 0; k < 3; ++k) {
      auto compact = filter_zeros(partition(_, _, _, k));
      if (size(compact) != 2 || int(compact(0)) != (2*n) * 3 + k ||
          int(compact(1)) != (2*n + 1) * 3 + k) return -3;
    }
  }
  return 0;
}
