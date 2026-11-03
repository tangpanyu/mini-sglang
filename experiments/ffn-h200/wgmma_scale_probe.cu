// Standalone launcher for the pinned DeepGEMM diagnostic generated alongside
// this file. Original header: DeepSeek MIT license; see licenses/DeepGEMM.txt.
#include <cuda.h>
#include <cuda_runtime.h>
#include "probe_kernel.cuh"

namespace {
constexpr int M = 2048, N = 24576, K = 4096, Sms = 132, Smem = 216448;
struct Context { CUtensorMap a, b, d, sa; float* sb; uint32_t* trace; };
int tensor_map(CUtensorMap& map, void* ptr, CUtensorMapDataType type,
               int inner, int outer, int box_inner, int box_outer,
               int elem, bool swizzle) {
    cuuint64_t dims[2] = {static_cast<unsigned>(inner), static_cast<unsigned>(outer)};
    cuuint64_t strides[1] = {static_cast<unsigned>(inner * elem)};
    cuuint32_t box[2] = {static_cast<unsigned>(box_inner), static_cast<unsigned>(box_outer)};
    cuuint32_t steps[2] = {1, 1};
    return cuTensorMapEncodeTiled(&map, type, 2, ptr, dims, strides, box, steps,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template<int Mode> auto kernel() {
    return deep_gemm::wgmma_scale_probe_impl<cute::UMMA::Major::K,
        0, N, K, 1, 256, 128, 128, 128, 128, 128, 3, 128, 256,
        2, true, Sms, deep_gemm::GemmType::Normal, cutlass::bfloat16_t, Mode>;
}
template<int Mode> int launch(Context* c, uint32_t offset, cudaStream_t stream) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Sms); config.blockDim = dim3(384);
    config.dynamicSmemBytes = Smem + ((Mode == 1 || Mode == 3) ? 8192 : 0);
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2, 1, 1};
    config.attrs = &attr; config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel<Mode>(), c->sb, static_cast<int*>(nullptr),
                              M, N, K, c->a, c->b, c->d, c->sa, c->trace, offset);
}
}
extern "C" int probe_create(void** handle, void* a, void* b, void* sa, void* sb,
                            void* d, void* trace) {
    auto c = new Context{};
    int rc = 0;
    if (!(rc = tensor_map(c->a, a, CU_TENSOR_MAP_DATA_TYPE_UINT8, K, M, 128, 256, 1, true)) &&
        !(rc = tensor_map(c->b, b, CU_TENSOR_MAP_DATA_TYPE_UINT8, K, N, 128, 128, 1, true)) &&
        !(rc = tensor_map(c->d, d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, N, M, 64, 256, 2, true)) &&
        !(rc = tensor_map(c->sa, sa, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, M, K/128, 256, 1, 4, false))) {
        c->sb = static_cast<float*>(sb); c->trace = static_cast<uint32_t*>(trace);
        rc = cudaFuncSetAttribute(kernel<0>(), cudaFuncAttributeMaxDynamicSharedMemorySize, Smem);
        if (!rc) rc = cudaFuncSetAttribute(kernel<1>(), cudaFuncAttributeMaxDynamicSharedMemorySize, Smem+8192);
        if (!rc) rc = cudaFuncSetAttribute(kernel<2>(), cudaFuncAttributeMaxDynamicSharedMemorySize, Smem);
        if (!rc) rc = cudaFuncSetAttribute(kernel<3>(), cudaFuncAttributeMaxDynamicSharedMemorySize, Smem+8192);
    }
    if (rc) { delete c; return rc; }
    *handle = c; return 0;
}
extern "C" int probe_run(void* handle, int mode, uint32_t offset, cudaStream_t stream) {
    auto c = static_cast<Context*>(handle);
    switch (mode) {
    case 0: return launch<0>(c, offset, stream);
    case 1: return launch<1>(c, offset, stream);
    case 2: return launch<2>(c, offset, stream);
    case 3: return launch<3>(c, offset, stream);
    default: return cudaErrorInvalidValue;
    }
}
extern "C" void probe_destroy(void* handle) { delete static_cast<Context*>(handle); }
