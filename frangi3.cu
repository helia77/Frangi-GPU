// GPU path of the 3D Frangi filter
#include<sstream>
#include<stdexcept>
#include"cuda_runtime.h"
#include"frangi3.h"

// turn a CUDA error into an exception
static void check(cudaError_t err, int line) {
    if (err == cudaSuccess) return;
    cudaGetLastError();                                  // clear it, or the next launch check reports it again
    std::string message = std::string(cudaGetErrorString(err)) + " (frangi3.cu line " + std::to_string(line) + ")";
    if (err == cudaErrorMemoryAllocation)
        throw GpuMemoryError(message);
    throw std::runtime_error("CUDA error: " + message);
}
#define CHECK( err ) (check( err, __LINE__ ))

// float array on the GPU, freed when it goes out of scope
struct GpuBuffer {
    float* data = nullptr;
    GpuBuffer(size_t n) { CHECK(cudaMalloc(&data, n * sizeof(float))); }
    ~GpuBuffer() { cudaFree(data); }
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
};

// 1D convolution along one axis (0 = x, 1 = y, 2 = z), the same sum as on the CPU
__global__ void dev_conv_axis(float* out, const float* in, const float* kernel, int h, int X, int Y, int Z, int axis, Border border) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    int z = blockDim.z * blockIdx.z + threadIdx.z;
    if (x >= X || y >= Y || z >= Z) return;

    size_t i = ((size_t)z * Y + y) * X + x;
    int pos = (axis == 0) ? x : (axis == 1) ? y : z;
    int n = (axis == 0) ? X : (axis == 1) ? Y : Z;
    size_t stride = (axis == 0) ? 1 : (axis == 1) ? X : (size_t)X * Y;
    const float* line = in + (i - pos * stride);         // first voxel on this line

    float conv = 0;
    for (int k = -h; k <= h; k++)
        conv += line[border_index(pos + k, n, border) * stride] * kernel[k + h];
    out[i] = conv;
}

// vesselness at one scale from the 6 Hessian volumes in D, keeps the larger value in out
__global__ void dev_frangi3(float* out, const float* D, size_t N, float scale, float alpha, float beta, float c, bool bright) {
    size_t i = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= N) return;

    float v = vesselness3_at(D, N, i, scale, alpha, beta, c, bright);
    if (v > out[i]) out[i] = v;
}

static void conv_axis(float* out, const float* in, const float* kernel, int h, int X, int Y, int Z, int axis, Border border) {
    dim3 threads(8, 8, 8);
    dim3 blocks((X + 7) / 8, (Y + 7) / 8, (Z + 7) / 8);
    dev_conv_axis<<<blocks, threads>>>(out, in, kernel, h, X, Y, Z, axis, border);
    CHECK(cudaGetLastError());
}

// Hessian of gpu_src at one scale. D holds 6 volumes, tmp holds 2, all on the GPU.
static void dev_hessian3(float* D, const float* gpu_src, float* tmp, int X, int Y, int Z, float scale, Border border) {
    size_t N = (size_t)X * Y * Z;
    std::vector<std::vector<float>> k = make_kernels1(scale);
    size_t n = k[0].size();
    int h = (int)n / 2;
    GpuBuffer gpu_k(3 * n);
    for (int i = 0; i < 3; i++)
        CHECK(cudaMemcpy(gpu_k.data + i * n, k[i].data(), n * sizeof(float), cudaMemcpyHostToDevice));

    float* Dx = tmp;
    float* Dxy = tmp + N;
    for (int ox = 0; ox < 3; ox++) {                     // the x pass is shared between components
        conv_axis(Dx, gpu_src, gpu_k.data + ox * n, h, X, Y, Z, 0, border);
        for (int i = 0; i < 6; i++) {
            if (H_ORDER[i][0] != ox) continue;
            conv_axis(Dxy, Dx, gpu_k.data + H_ORDER[i][1] * n, h, X, Y, Z, 1, border);
            conv_axis(D + i * N, Dxy, gpu_k.data + H_ORDER[i][2] * n, h, X, Y, Z, 2, border);
        }
    }
    CHECK(cudaDeviceSynchronize());
}

// throw if n_volumes float volumes of this size do not fit in the free GPU memory
static void check_memory(int X, int Y, int Z, int n_volumes) {
    size_t free_bytes, total_bytes;
    CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t need = (size_t)X * Y * Z * n_volumes * sizeof(float);
    if (need > free_bytes) {
        std::ostringstream s;
        s << "not enough GPU memory: a " << X << " x " << Y << " x " << Z << " volume needs "
            << (need >> 20) << " MB, " << (free_bytes >> 20) << " MB free";
        throw GpuMemoryError(s.str());
    }
}

bool gpu_available() {
    int n = 0;
    bool ok = cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
    if (!ok) cudaGetLastError();                         // do not leave the error for later calls
    return ok;
}

void hessian3_gpu(const float* src, float* D, int X, int Y, int Z, float scale, Border border) {
    size_t N = (size_t)X * Y * Z;
    check_memory(X, Y, Z, 9);
    GpuBuffer gpu_src(N), tmp(2 * N), gpu_D(6 * N);
    CHECK(cudaMemcpy(gpu_src.data, src, N * sizeof(float), cudaMemcpyHostToDevice));
    dev_hessian3(gpu_D.data, gpu_src.data, tmp.data, X, Y, Z, scale, border);
    CHECK(cudaMemcpy(D, gpu_D.data, 6 * N * sizeof(float), cudaMemcpyDeviceToHost));
}

// src is uploaded once and the result downloaded once
void frangi3_gpu(const float* src, float* out, int X, int Y, int Z, const std::vector<float>& scales,
    float alpha, float beta, float c, Border border, bool bright) {
    size_t N = (size_t)X * Y * Z;
    check_memory(X, Y, Z, 10);
    GpuBuffer gpu_src(N), tmp(2 * N), D(6 * N), gpu_out(N);
    CHECK(cudaMemcpy(gpu_src.data, src, N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(gpu_out.data, 0, N * sizeof(float)));

    const int threads = 256;
    for (float scale : scales) {
        dev_hessian3(D.data, gpu_src.data, tmp.data, X, Y, Z, scale, border);
        dev_frangi3<<<(unsigned int)((N + threads - 1) / threads), threads>>>(gpu_out.data, D.data, N, scale, alpha, beta, c, bright);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
    }
    CHECK(cudaMemcpy(out, gpu_out.data, N * sizeof(float), cudaMemcpyDeviceToHost));
}
