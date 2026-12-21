/*
    cg-bench helper: sums a device buffer with CUB/hipCUB directly (variant 2).
    Compiled as HIP or CUDA, kept separate from main.cc so that main.cc does not need the GPU compiler.
*/
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#if defined(__HIPCC__) || AC_USE_HIP
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#define cub hipcub
#define GPU_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "cg-bench GPU error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemset hipMemset
#define gpuMemcpy hipMemcpy
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuDeviceSynchronize hipDeviceSynchronize
#else
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#define GPU_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cg-bench GPU error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(EXIT_FAILURE); } } while (0)
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemset cudaMemset
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuDeviceSynchronize cudaDeviceSynchronize
#endif

static void*  tmp       = NULL;
static size_t tmp_bytes = 0;
static double* d_out    = NULL;

extern "C" void
cgbench_zero(double* d, const size_t count)
{
	GPU_CHECK(gpuMemset(d, 0, count * sizeof(double)));
	GPU_CHECK(gpuDeviceSynchronize());
}

// Sums two buffers of the same length, one cub::DeviceReduce::Sum each, on the default stream.
// Temp storage is queried and allocated once (outside the timing after the first call).
extern "C" void
cgbench_cub_sum2(const double* a, const double* b, const size_t count, double* res)
{
	if (d_out == NULL) {
		GPU_CHECK(gpuMalloc((void**)&d_out, 2 * sizeof(double)));
		size_t bytes = 0;
		GPU_CHECK(cub::DeviceReduce::Sum(NULL, bytes, a, d_out, (int)count));
		tmp_bytes = bytes;
		GPU_CHECK(gpuMalloc(&tmp, tmp_bytes));
	}
	size_t bytes = tmp_bytes;
	GPU_CHECK(cub::DeviceReduce::Sum(tmp, bytes, a, d_out, (int)count));
	bytes = tmp_bytes;
	GPU_CHECK(cub::DeviceReduce::Sum(tmp, bytes, b, d_out + 1, (int)count));
	GPU_CHECK(gpuMemcpy(res, d_out, 2 * sizeof(double), gpuMemcpyDeviceToHost));
}

extern "C" void
cgbench_free(void)
{
	if (tmp) GPU_CHECK(gpuFree(tmp));
	if (d_out) GPU_CHECK(gpuFree(d_out));
	tmp = NULL; d_out = NULL; tmp_bytes = 0;
}
