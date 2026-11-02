// Configuration based on NVIDIA CUTLASS example 67 (BSD-3-Clause).
// See SOURCES.md and licenses/CUTLASS.txt.
#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>

#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
using namespace cute;
using FP8 = cutlass::float_e4m3_t;
using BF16 = cutlass::bfloat16_t;
using ScaleConfig =
    cutlass::detail::Sm90BlockwiseScaleConfig<1, 128, 128, GMMA::Major::MN, GMMA::Major::K>;
using LA = decltype(ScaleConfig::deduce_layoutSFA());
using LB = decltype(ScaleConfig::deduce_layoutSFB());

template <int M>
struct Baseline {
  using Tile = Shape<Int<M>, _128, _128>;
  using Cluster = Shape<_1, _2, _1>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cluster, Shape<_128, _128>, float,
      float, void, cutlass::layout::ColumnMajor, 1, BF16, cutlass::layout::RowMajor, 8,
      cutlass::epilogue::TmaWarpSpecializedCooperative,
      cutlass::epilogue::fusion::Sm90EVT<cutlass::epilogue::fusion::Sm90AccFetch>>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, FP8,
      cute::tuple<cutlass::layout::RowMajor, LA>, 16, FP8,
      cute::tuple<cutlass::layout::ColumnMajor, LB>, 16, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8Blockwise>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

template <int BM>
int run(const void* x, const void* w, const float* sx, const float* sw, void* out, int m, int n,
        int k, void* workspace, size_t workspace_size, cudaStream_t stream) {
  using G = typename Baseline<BM>::Gemm;
  auto shape = make_shape(m, n, k, 1);
  auto sa =
      cutlass::make_cute_packed_stride(typename G::GemmKernel::StrideA{}, make_shape(m, k, 1));
  auto sb =
      cutlass::make_cute_packed_stride(typename G::GemmKernel::StrideB{}, make_shape(n, k, 1));
  auto sc =
      cutlass::make_cute_packed_stride(typename G::GemmKernel::StrideC{}, make_shape(m, n, 1));
  auto sd =
      cutlass::make_cute_packed_stride(typename G::GemmKernel::StrideD{}, make_shape(m, n, 1));
  typename G::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      shape,
      {static_cast<const FP8*>(x), sa, static_cast<const FP8*>(w), sb, sx,
       ScaleConfig::tile_atom_to_shape_SFA(shape), sw, ScaleConfig::tile_atom_to_shape_SFB(shape)},
      {{}, nullptr, sc, static_cast<BF16*>(out), sd}};
  args.scheduler.max_swizzle_size = 8;
  if (G::get_workspace_size(args) > workspace_size) return -1;
  G gemm;
  auto status = gemm.can_implement(args);
  if (status != cutlass::Status::kSuccess) return 10000 + int(status);
  status = gemm.initialize(args, workspace, stream);
  if (status != cutlass::Status::kSuccess) return 10000 + int(status);
  status = gemm.run(stream);
  return status == cutlass::Status::kSuccess ? int(cudaGetLastError()) : 10000 + int(status);
}
extern "C" int cutlass_run(const void* x, const void* w, const float* sx, const float* sw,
                           void* out, int m, int n, int k, void* workspace, size_t workspace_size,
                           int variant, cudaStream_t stream) {
  if (variant == 0) return run<128>(x, w, sx, sw, out, m, n, k, workspace, workspace_size, stream);
  return run<256>(x, w, sx, sw, out, m, n, k, workspace, workspace_size, stream);
}
