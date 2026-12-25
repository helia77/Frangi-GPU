#include<iostream>
#include<cstdlib>
#include"cuda_runtime.h"
#include<cuda_runtime_api.h>
#include"device_launch_parameters.h"
#include"tira/image.h"
#include"frangi3.h"
//#include"frangi.h"

#define _USE_MATH_DEFINES
#define __CUDACC__
# define PI 3.14159265358979323846  /* pi */

// print the CUDA error and stop
static void HandleError(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        std::cerr << cudaGetErrorString(err) << " in " << file << " at line " << line << std::endl;
        exit(EXIT_FAILURE);
    }
}
#define HANDLE_ERROR( err ) (HandleError( err, __FILE__, __LINE__ )) 


//  convolution on device
__global__ void dev_conv(float* out, float* img, float* kernel, int img_w, int out_h, int out_w, int K) {
    size_t i = blockDim.y * blockIdx.y + threadIdx.y;
    size_t j = blockDim.x * blockIdx.x + threadIdx.x;
    
    // i and j being smaller than output's width and height, manage the edges perfectly
    if (i >= out_h || j >= out_w) return;

    float conv = 0;
    for (int ki = 0; ki < K; ki++)
        for (int kj = 0; kj < K; kj++)
            conv += img[(i + ki) * img_w + j + kj] * kernel[ki*K + kj];
        
    out[i * out_w + j] = conv;

}

// convolving a kernel with an image using GPU
tira::image<float> convolution_gpu(tira::image<float>& img, float* kernel, int k_size) {

    tira::image<float> src(img);
    int size = src.width() * src.height();		        // size of the image
    
    // output sizes after convolution
    int y_height = src.height() - k_size + 1;
    int y_width = src.width() - k_size + 1;
    int y_size = y_height * y_width;
    float* y_output = (float*)malloc(y_size * sizeof(float));

    // -------------------------------------- GPU ---------------------------------------- //
    int d;
    HANDLE_ERROR(cudaGetDevice(&d));
    //std::cout << "Current device: " << d << std::endl;
    cudaDeviceProp prop;
    HANDLE_ERROR(cudaGetDeviceProperties(&prop, d));
    
    float* gpu_gKernel;
    float* gpu_image;
    float* gpu_output_x;
    float* gpu_output_y;
    
    // allocate memory for image, kernel, and convoled output
    HANDLE_ERROR(cudaMalloc(&gpu_gKernel, k_size * k_size * sizeof(float)));
    HANDLE_ERROR(cudaMalloc(&gpu_image, size * sizeof(float)));
    HANDLE_ERROR(cudaMalloc(&gpu_output_y, y_size * sizeof(float)));

    float* imageArr = img.data();
    float* gKernel = kernel;

    // copy image and kernel from main memory to Device
    HANDLE_ERROR(cudaMemcpy(gpu_image, imageArr, size * sizeof(float), cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemcpy(gpu_gKernel, gKernel, k_size * k_size * sizeof(float), cudaMemcpyHostToDevice));


    size_t blockDim = sqrt(prop.maxThreadsPerBlock);
    dim3 threads(blockDim, blockDim);
    //std::cout << "w: " << width << std::endl << "h: " << height << std::endl;
    dim3 blocks(src.width() / threads.x + 1, src.height() / threads.y + 1);

    // starting GPU timer
    /*cudaEvent_t g_start;
    cudaEvent_t g_stop;
    cudaEventCreate(&g_start);
    cudaEventCreate(&g_stop);
    cudaEventRecord(g_start, NULL);*/

    // convolving
    dev_conv << < blocks, threads >> > (gpu_output_y, gpu_image, gpu_gKernel, src.width(), y_height, y_width, k_size);
    HANDLE_ERROR(cudaGetLastError());               // launch errors
    HANDLE_ERROR(cudaDeviceSynchronize());          // errors while the kernel runs
    
    // copy back the results to main memory
    HANDLE_ERROR(cudaMemcpy(y_output, gpu_output_y, y_size * sizeof(float), cudaMemcpyDeviceToHost));

    // GPU timer ends
    /*cudaEventRecord(g_stop, NULL);
    cudaEventSynchronize(g_stop);
    float eTime;
    cudaEventElapsedTime(&eTime, g_start, g_stop);
    std::cout << "Takes " << eTime << " ms to convolve on GPU" << std::endl;*/

    HANDLE_ERROR(cudaFree(gpu_gKernel));
    HANDLE_ERROR(cudaFree(gpu_image));
    HANDLE_ERROR(cudaFree(gpu_output_y));

    tira::image<float> output(y_output, y_width, y_height);    // copies y_output
    free(y_output);

    return output;
}


// ---------------------------------------- 3D ---------------------------------------- //

// 1D convolution along one axis (0 = x, 1 = y, 2 = z), indices clamped to the volume as on the CPU
__global__ void dev_conv_axis(float* out, const float* in, const float* kernel, int h, int X, int Y, int Z, int axis) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    int z = blockDim.z * blockIdx.z + threadIdx.z;
    if (x >= X || y >= Y || z >= Z) return;

    size_t i = ((size_t)z * Y + y) * X + x;
    int pos = (axis == 0) ? x : (axis == 1) ? y : z;
    int last = ((axis == 0) ? X : (axis == 1) ? Y : Z) - 1;
    size_t stride = (axis == 0) ? 1 : (axis == 1) ? X : (size_t)X * Y;
    const float* line = in + (i - pos * stride);         // first voxel on this line

    float conv = 0;
    for (int k = -h; k <= h; k++) {
        int p = pos + k;
        p = (p < 0) ? 0 : (p > last) ? last : p;
        conv += line[p * stride] * kernel[k + h];
    }
    out[i] = conv;
}

// vesselness at one scale from the 6 Hessian volumes in D, keeps the larger value in out
__global__ void dev_frangi3(float* out, const float* D, size_t N, float scale, float alpha, float beta, float c) {
    size_t i = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= N) return;

    float H[6];
    for (int j = 0; j < 6; j++)
        H[j] = D[j * N + i] * scale * scale;             // correct for scale
    float v = vesselness3(H, alpha, beta, c);
    if (v > out[i]) out[i] = v;
}

static void conv_axis(float* out, const float* in, const float* kernel, int h, int X, int Y, int Z, int axis) {
    dim3 threads(8, 8, 8);
    dim3 blocks((X + 7) / 8, (Y + 7) / 8, (Z + 7) / 8);
    dev_conv_axis<<<blocks, threads>>>(out, in, kernel, h, X, Y, Z, axis);
    HANDLE_ERROR(cudaGetLastError());
}

// Hessian of gpu_src at one scale. D holds 6 volumes, tmp holds 2, all on the GPU.
static void dev_hessian3(float* D, const float* gpu_src, float* tmp, int X, int Y, int Z, float scale) {
    size_t N = (size_t)X * Y * Z;
    std::vector<std::vector<float>> k = make_kernels1(scale);
    int n = (int)k[0].size(), h = n / 2;
    float* gpu_k;
    HANDLE_ERROR(cudaMalloc(&gpu_k, 3 * n * sizeof(float)));
    for (int i = 0; i < 3; i++)
        HANDLE_ERROR(cudaMemcpy(gpu_k + i * n, k[i].data(), n * sizeof(float), cudaMemcpyHostToDevice));

    float* Dx = tmp;
    float* Dxy = tmp + N;
    for (int ox = 0; ox < 3; ox++) {                     // the x pass is shared between components
        conv_axis(Dx, gpu_src, gpu_k + ox * n, h, X, Y, Z, 0);
        for (int i = 0; i < 6; i++) {
            if (H_ORDER[i][0] != ox) continue;
            conv_axis(Dxy, Dx, gpu_k + H_ORDER[i][1] * n, h, X, Y, Z, 1);
            conv_axis(D + i * N, Dxy, gpu_k + H_ORDER[i][2] * n, h, X, Y, Z, 2);
        }
    }
    HANDLE_ERROR(cudaDeviceSynchronize());
    HANDLE_ERROR(cudaFree(gpu_k));
}

// stop if n_volumes float volumes of this size do not fit in the free GPU memory
static void check_memory(int X, int Y, int Z, int n_volumes) {
    size_t free_bytes, total_bytes;
    HANDLE_ERROR(cudaMemGetInfo(&free_bytes, &total_bytes));
    size_t need = (size_t)X * Y * Z * n_volumes * sizeof(float);
    if (need > free_bytes) {
        std::cerr << "not enough GPU memory: a " << X << " x " << Y << " x " << Z << " volume needs "
            << (need >> 20) << " MB, " << (free_bytes >> 20) << " MB free" << std::endl;
        exit(EXIT_FAILURE);
    }
}

// 3D Hessian at one scale on the GPU, returns 6 volumes the size of src
std::vector<tira::volume<float>> hessian3_gpu(tira::volume<float>& src, float scale) {
    int X = src.X(), Y = src.Y(), Z = src.Z();
    size_t N = (size_t)X * Y * Z;
    check_memory(X, Y, Z, 9);

    float *gpu_src, *tmp, *D;
    HANDLE_ERROR(cudaMalloc(&gpu_src, N * sizeof(float)));
    HANDLE_ERROR(cudaMalloc(&tmp, 2 * N * sizeof(float)));
    HANDLE_ERROR(cudaMalloc(&D, 6 * N * sizeof(float)));
    HANDLE_ERROR(cudaMemcpy(gpu_src, src.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    dev_hessian3(D, gpu_src, tmp, X, Y, Z, scale);

    std::vector<tira::volume<float>> out(6, tira::volume<float>(X, Y, Z));
    for (int i = 0; i < 6; i++)
        HANDLE_ERROR(cudaMemcpy(out[i].data(), D + i * N, N * sizeof(float), cudaMemcpyDeviceToHost));

    HANDLE_ERROR(cudaFree(gpu_src));
    HANDLE_ERROR(cudaFree(tmp));
    HANDLE_ERROR(cudaFree(D));
    return out;
}

// 3D Frangi filter on the GPU, max over the scales. src is uploaded once and the result downloaded once.
tira::volume<float> frangi3_gpu(tira::volume<float>& src, float alpha, float beta, float c, const std::vector<float>& scales) {
    int X = src.X(), Y = src.Y(), Z = src.Z();
    size_t N = (size_t)X * Y * Z;
    check_memory(X, Y, Z, 10);

    float *gpu_src, *tmp, *D, *gpu_out;
    HANDLE_ERROR(cudaMalloc(&gpu_src, N * sizeof(float)));
    HANDLE_ERROR(cudaMalloc(&tmp, 2 * N * sizeof(float)));
    HANDLE_ERROR(cudaMalloc(&D, 6 * N * sizeof(float)));
    HANDLE_ERROR(cudaMalloc(&gpu_out, N * sizeof(float)));
    HANDLE_ERROR(cudaMemcpy(gpu_src, src.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemset(gpu_out, 0, N * sizeof(float)));

    const int threads = 256;
    for (float scale : scales) {
        dev_hessian3(D, gpu_src, tmp, X, Y, Z, scale);
        dev_frangi3<<<(unsigned int)((N + threads - 1) / threads), threads>>>(gpu_out, D, N, scale, alpha, beta, c);
        HANDLE_ERROR(cudaGetLastError());
        HANDLE_ERROR(cudaDeviceSynchronize());
    }

    tira::volume<float> output(X, Y, Z);
    HANDLE_ERROR(cudaMemcpy(output.data(), gpu_out, N * sizeof(float), cudaMemcpyDeviceToHost));

    HANDLE_ERROR(cudaFree(gpu_src));
    HANDLE_ERROR(cudaFree(tmp));
    HANDLE_ERROR(cudaFree(D));
    HANDLE_ERROR(cudaFree(gpu_out));
    return output;
}
