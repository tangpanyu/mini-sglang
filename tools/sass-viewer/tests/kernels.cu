// Static import fixtures. Tests compile/disassemble these; no GPU launch.
extern "C" __global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

extern "C" __global__ void branch_sum(const float* a, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    for (int j = 0; j < (i & 7); ++j) x = x * 0.5f + a[j];
    c[i] = x;
}
