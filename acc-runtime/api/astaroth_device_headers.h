#pragma once
#pragma GCC system_header // NOTE: Silences errors originating from CUDA/HIP
                          // headers

#if AC_CPU_BUILD

#include <limits.h>
#include <stdint.h>

//TP: emulate GPU half precision (IEEE binary16: ~3 digits, overflow to inf above 65504) on the CPU
#if defined(__FLT16_MAX__)
typedef _Float16 __half;
#else
#warning "_Float16 not supported by the compiler: __half is emulated with float in the CPU build"
typedef float __half;
#endif
typedef int cudaStream_t;
typedef int cudaError_t;
typedef int cudaSharedMemConfig;
typedef int cudaStream_t;
typedef int cudaMemcpyKind;
typedef int cudaEvent_t;
typedef struct
{
	int warpSize;
	int multiProcessorCount;
	int maxThreadsPerBlock;
	int sharedMemPerBlock;
	const char* name;
	int major,minor;
	double clockRate;
	int singleToDoublePrecisionPerfRatio;
	int computeMode;
	int memoryClockRate;
	int memoryBusWidth;
	int   ECCEnabled;
	double totalGlobalMem;
	int localL1CacheSupported;
	int globalL1CacheSupported;
	int l2CacheSize;
	int regsPerBlock;
	int streamPrioritiesSupported;
	int maxThreadsDim[3];
} cudaDeviceProp; 
typedef int cudaDeviceAttr;
#define cudaStreamNonBlocking (0)

#define cudaSharedMemBankSizeEightByte (0)

#define cudaSuccess (0)
#define cudaFailure (1)
#define cudaErrorInvalidConfiguration (2)
#define cudaErrorLaunchOutOfResources (3)
#define cudaErrorNotReady (4)

#define cudaMemcpyDeviceToHost   (0)
#define cudaMemcpyHostToDevice   (1)
#define cudaMemcpyDeviceToDevice (2)
#define cudaMemcpyHostToHost     (3)
#define cudaMemcpyDefault        (4)
#define cudaDevAttrCooperativeLaunch (0)
#define cudaDevAttrClockRate (0)
#define cudaDevAttrMemoryClockRate (0)
#define cudaDevAttrSingleToDoublePrecisionPerfRatio (0)
#define cudaDevAttrComputeMode (0)

#undef __host__
#define __host__
#undef __forceinline__
#define __forceinline__
#undef __device__
#define __device__
#undef __global__
#define __global__
#undef __launch_bounds__
#define __launch_bounds__(x)
#undef __syncthreads
#define __syncthreads()
#undef __shared__
#define __shared__
#undef __constant__
#define __constant__

#define blockIdx ((dim3){0, 0, 0})
#define blockDim ((dim3){1, 1, 1})
#define gridDim ((dim3){1, 1, 1})
#define make_int3(x, y, z) ((int3){x, y, z})
#define make_float3(x, y, z) ((float3){x, y, z})
#define make_double3(x, y, z) ((double3){x, y, z})
#define KERNEL_LAUNCH(func,bpg,tpb,...) \
	func

#define KERNEL_VBA_LAUNCH(func,bpg,tpb,...) \
	func

#else 

#if AC_USE_HIP

#ifndef __HIP_PLATFORM_HCC__
#define __HIP_PLATFORM_HCC__
#endif

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_fp16.h>         // Half-precision floats
#include <hip/hip_runtime_api.h>  // Streams

#include "hip.h"
#if PROFILING_ENABLED
#include <roctracer/roctracer_ext.h> // Profiling
#endif
#else

#if PROFILING_ENABLED
#include <cuda_profiler_api.h> // Profiling
#endif
#include <cuda_runtime_api.h>  // Streams
#include <cuda_fp16.h>         // Half-precision floats
#endif

#define KERNEL_LAUNCH(func,bpg,tpb,...) \
	func<<<bpg,tpb,__VA_ARGS__>>>

#define KERNEL_VBA_LAUNCH(func,bpg,tpb,...) \
	func<<<bpg,tpb,__VA_ARGS__>>>

#endif

#if AC_CPU_BUILD
#define AC_READ_ONLY_LOAD(expr) expr
#else
#define AC_READ_ONLY_LOAD(expr) __ldg(&expr)
#endif
