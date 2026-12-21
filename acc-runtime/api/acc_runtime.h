  /*
      Copyright (C) 2014-2026, Johannes Pekkila, Miikka Vaisala, Touko Puro.

      This file is part of Astaroth.

      Astaroth is free software: you can redistribute it and/or modify
      it under the terms of the GNU General Public License as published by
      the Free Software Foundation, either version 3 of the License, or
      (at your option) any later version.

      Astaroth is distributed in the hope that it will be useful,
      but WITHOUT ANY WARRANTY; without even the implied warranty of
      MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
      GNU General Public License for more details.

      You should have received a copy of the GNU General Public License
      along with Astaroth.  If not, see <http://www.gnu.org/licenses/>.
  */
#pragma once

#include <stdbool.h>
#include <stdio.h>

#include "ac_mpi.h"
#include "astaroth_device_headers.h"
#include "builtin_enums.h"
#include "datatypes.h"
#include "errchk.h"
#include "func_define.h"

// clang-format off
#include "profiles_info.h"
#include "scalar_reduce_buffer_defs.h"
#include "user_built-in_constants.h"
#include "user_defines.h"
#include "user_input_typedefs.h"
// clang-format on

#if AC_RUNTIME_COMPILATION
#include <dlfcn.h>
#endif

#ifndef AC_RUNTIME_SOURCE
#include <string.h>

#ifdef __cplusplus
#include <type_traits>
#endif
#endif

#ifdef __cplusplus
#include "is_array_param.h"
#include "is_comptime_param.h"
#include "is_output_param.h"
#endif

#define AC_INDEX_ORDER(i,j,k,x,y,z) \
	i + x*j + x*y*k

#define DEVICE_INLINE __device__ __forceinline__

#define AC_SIZE(arr) sizeof(arr)/sizeof(arr[0])

// If using C++ or C at version 23 or higher.
#if defined(__cplusplus) || (__STDC_VERSION__ >= 202311L)
#define CONSTEXPR constexpr
#define MAYBE_UNUSED [[maybe_unused]]
#else
#define CONSTEXPR
#define MAYBE_UNUSED
#endif
//TP: kernels reducing profiles which keep the coordinate of the inner of the y and z block loops keep its partial sums
//    in a fixed size per-thread array (see acc/profile_reduce_block_loops.h), so the factor of that loop may not exceed this
#define AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR (16)

typedef struct KernelReduceOutput {
  int variable;
  AcType type;
  AcReduceOp op;
  AcReductionPostProcessingOp postprocess_op;
  AcKernel kernel;
#ifdef __cplusplus
  bool operator==(const KernelReduceOutput& other) const
  {
	  return (variable == other.variable) &&
		 (type == other.type) &&
		 (op == other.op) &&
		 (kernel == other.kernel);
  }
#endif
} KernelReduceOutput;


typedef struct
{
	const AcReduceOp reduce_op;
	const AcReductionPostProcessingOp post_processing_op;
	const AcKernel map_vtxbuf_single;
	const AcKernel map_vtxbuf_vec;
	const AcKernel map_vtxbuf_vec_scal;
	const char* name;
} AcReduction;

#define NUM_REDUCE_SCRATCHPADS (2)


typedef struct {
  Volume nn;
  AcReal3 lengths;
} AcGridInfo;


typedef struct {
#include "output_decl.h"
} AcDeviceKernelOutput;


typedef struct AcCompInfoLoaded {
#include "comp_loaded_decl.h"
#ifdef __cplusplus
#include "loaded_info_access_operators.h"
#endif
} AcCompInfoLoaded;

typedef struct AcCompInfoHasDefaultValue {
#include "comp_loaded_decl.h"
#ifdef __cplusplus
#include "loaded_info_access_operators.h"
#endif
} AcCompInfoHasDefaultValue;

typedef struct AcCompInfoConfig{
#include "comp_decl.h"
#ifdef __cplusplus
#include "comp_info_access_operators.h"
#endif
} AcCompInfoConfig;

typedef struct {
	  AcCompInfoConfig config;
	  AcCompInfoLoaded is_loaded;
	  AcCompInfoHasDefaultValue has_default_value;
} AcCompInfo;

typedef struct AcMeshInfoLoaded {
#include "info_loaded_decl.h"

#ifdef __cplusplus
#include "info_loaded_operator_decl.h"
#endif
} AcMeshInfoLoadedInfo;


typedef struct AcMeshInfoScalars {
#include "device_mesh_info_decl.h"
} AcMeshInfoScalars;


typedef struct AcMeshInfo {

#include "device_mesh_info_decl.h"
#include "array_decl.h"

  AcMeshInfoLoadedInfo is_loaded;
  const char* runtime_compilation_log_dst;
  const char* runtime_compilation_build_path;
  const char* runtime_compilation_base_path;
  const char* acc_compiler_path;
  bool runtime_compilation_skip_make_if_nothing_has_changed;
  bool runtime_compilation_skip_autotuning;
  AcCommunicator* comm;
  AcCompInfo run_consts;

#ifdef __cplusplus
#include "info_access_operators.h"
#endif
} AcMeshInfo;

typedef struct {
#include "input_decl.h"
} AcInputs;

typedef struct {
  AcReal* in[NUM_PROFILES+1];
  AcReal* out[NUM_PROFILES+1];
  //TP: the in and out buffers of all profiles are slices of these two allocations, ordered by profile type (and by Profile within a type)
  //    without padding: then the reduced profiles of a reduce task are often contiguous and MPI can write the results directly into them
  //    (see ReduceTask::batched_communicate)
  AcReal* in_pool;
  AcReal* out_pool;
} ProfileBufferArray;

typedef struct {
    void* in[NUM_VTXBUF_HANDLES];
    void* out[NUM_VTXBUF_HANDLES];
    AcComplex* complex_in[NUM_COMPLEX_FIELDS+1];
    acKernelInputParams kernel_input_params;
    int reduce_offset;
    ProfileBufferArray profiles;
    int3 block_factor;
    //TP: the reduction tile of the current launch. Depends on block_factor and is thus set per launch
    int3 reduction_tile;
} DeviceVertexBufferArray;

#ifdef __cplusplus
// The address of the field in the contiguous field buffer at base (see AcContiguousFieldPointers).
// Defined in user_kernel.h (needs the device mesh info).
template <typename T>
static __device__ __forceinline__ void* ac_contiguous_field_address(void* base, const T field);
#endif

// Field pointers of a buffer side (in or out) for fields that all have the default dimensions (AC_mlocal)
// and that are laid out as acVBACreate (vba.cc) lays them out: the non-auxiliary AcReal fields back to back, followed by
// the single and the half precision ones, at the same offsets in the input and the output buffer, and the auxiliary
// fields in the same way in a region of their own that is never swapped. The pointer of a non-auxiliary field f is
// base + AC_mlocal_products.xyz*ac_contiguous_coeff[f] and the pointer of an auxiliary field is the same from
// d_ac_contiguous_aux_base (see gen_contiguous_field_layout in codegen.c), known at compile time for compile-time f.
// Lets the contiguous kernel variants pass a single pointer instead of NUM_VTXBUF_HANDLES pointers.
// vba.in[f] / vba.out[f] keep working in the generated kernels through operator[].
// Tagged since an anonymous struct with a member template is not C-compatible (clang -Wnon-c-typedef-for-linkage).
typedef struct AcContiguousFieldPointers {
    void* base;
#ifdef __cplusplus
    template <typename T>
    __device__ __forceinline__ void*
    operator[](const T field) const
    {
        return ac_contiguous_field_address(base, field);
    }
#endif
} AcContiguousFieldPointers;

// Same as DeviceVertexBufferArray but with the in/out field pointer arrays
// replaced by AcContiguousFieldPointers. Passed to the *_contiguous kernel variants
// when all fields used by the kernel are of the default size and laid out as above (see get_contiguous_vba in acc_runtime.cu).
typedef struct {
    AcContiguousFieldPointers in;
    AcContiguousFieldPointers out;
    AcComplex* complex_in[NUM_COMPLEX_FIELDS+1];
    acKernelInputParams kernel_input_params;
    int reduce_offset;
    ProfileBufferArray profiles;
    int3 block_factor;
    //TP: the reduction tile of the current launch, see DeviceVertexBufferArray
    int3 reduction_tile;
} DeviceVertexBufferArrayContiguous;

typedef struct {
  	AcReduceOp reals[NUM_REAL_SCRATCHPADS+1];	
  	AcReduceOp ints[NUM_INT_OUTPUTS+1];	
#if AC_DOUBLE_PRECISION
  	AcReduceOp floats[NUM_FLOAT_OUTPUTS+1];	
#endif
} AcScratchpadStates;

// FIXME(OM): The API for this lives in astaroth_helpers.h even though it
// should probably live in the ACC runtime layer. For now this works but it is
// quite intuitive.
typedef struct AcBuffer{
    AcReal* data;
    size_t count;
    bool on_device;
    AcShape shape;
    #ifdef __cplusplus
    const AcReal& operator[](const int index) {return data[index];}
    #endif
} AcBuffer;

typedef struct {
	  AcBuffer src;
	  AcBuffer transposed;
	  AcMeshOrder mem_order;
	  AcReal** cub_tmp;
	  size_t* cub_tmp_size;
	  //TP: profile reduce scratchpads are allocated lazily so src.data and transposed.data of copies of VertexBufferArray can be stale.
	  //These point to the storage of the actual pointers. Use acVBAGetProfileReduceBuffer to get a buffer with up-to-date pointers
	  AcReal** src_handle;
	  AcReal** transposed_handle;
	  size_t*  transposed_bytes;
	  //TP: reduction tile of the last kernel that wrote to the scratchpad. Determines the shape of the scratchpad contents
	  int3*    written_tile;
} AcReduceBuffer;

typedef struct {
    //Auxiliary metadata
    size_t counts[NUM_ALL_FIELDS];
    size_t bytes[NUM_ALL_FIELDS];
    AcMeshDims dims[NUM_ALL_FIELDS];
    AcMeshDims profile_dims[NUM_PROFILES+1];
    size_t profile_counts[NUM_PROFILES+1];
    AcMeshDims computational_dims;
    //All kernel parameters and memory allocated on the device
    DeviceVertexBufferArray on_device;
    size_t profile_count;

#include "scalar_reduce_buffers_in_vba.h"

    AcScratchpadStates* scratchpad_states;
    AcReduceBuffer profile_reduce_buffers[NUM_PROFILES+1];
    //IK: the transposed buffers of all reduced profiles live in this one allocation,
    //    so that the profiles of a reduce task can be reduced with a single segmented reduce call
    //TP: resized as a whole when the transposed buffer of any profile has to grow or shrink (see resize_profile_transposed_pool in vba.cc).
    //    Behind handles like the transposed buffers so that all copies of the VertexBufferArray see the current pool
    AcReal** profile_transposed_pool;
    size_t*  profile_transposed_pool_bytes;

    // If true (default) acLaunchKernelBase launches the contiguous variant of a kernel
    // (smaller kernel parameter list) when all the fields the kernel uses are of the default
    // size (AC_mlocal, AcReal) and contiguous in memory. Only has an effect if built with AC_CONTIGUOUS_KERNELS=1.
    // With AC_CONTIGUOUS_KERNELS_ONLY=1 it has to be true since only the contiguous variants exist.
    bool use_contiguous_kernels;

} VertexBufferArray;

typedef struct {
        float time;
        dim3 tpb;
        int3 block_factor;
        int launch_bound; //TP: the maximum threads per block (__launch_bounds__) of the launched kernel (see AC_LAUNCH_BOUND_VARIANTS), 0 if not autotuned
} AcAutotuneMeasurement;

static UNUSED int3
acGetFieldHalos(const AcMeshInfo info, const VertexBufferHandle vtxbuf)
{

	if(     vtxbuf_compile_time_halos[vtxbuf].x != -1
	     && vtxbuf_compile_time_halos[vtxbuf].y != -1
	     && vtxbuf_compile_time_halos[vtxbuf].z != -1
	  )
	{
		return vtxbuf_compile_time_halos[vtxbuf];
	}
	return info.int3_params[vtxbuf_run_time_halos[vtxbuf]];
}

typedef AcAutotuneMeasurement (*AcMeasurementGatherFunc)(const AcAutotuneMeasurement);

AC_BEGIN_C_DECLARATIONS

#if AC_MPI_ENABLED
   FUNC_DEFINE(AcResult, acInitializeRuntimeMPI,(const int grid_pid, const int nprocs, AcMeasurementGatherFunc));
#endif

  FUNC_DEFINE(const AcKernel*, acGetKernels,());
  FUNC_DEFINE(AcResult, acKernelFlush,(const cudaStream_t stream, AcReal* arr, const size_t n, const AcReal value));
  FUNC_DEFINE(AcResult, acKernelFlushInt,(const cudaStream_t stream, int* arr, const size_t n, const int value));
  FUNC_DEFINE(AcResult, acKernelFlushReal,(const cudaStream_t stream, AcReal* arr, const size_t n, const AcReal value));
  FUNC_DEFINE(AcResult, acKernelFlushComplex,(const cudaStream_t stream, AcComplex* arr, const size_t n, const AcComplex value));
  FUNC_DEFINE(AcResult, acKernelFlushFloat,(const cudaStream_t stream, float* arr, const size_t n, const float value));

  FUNC_DEFINE(AcResult, acPreprocessScratchPad,(VertexBufferArray, const int variable, const AcType type,const AcReduceOp op));
  FUNC_DEFINE(AcResult, acVBAAllocateProfileScratchpads,(const VertexBufferArray vba, const AcKernel kernel));
  FUNC_DEFINE(AcReduceBuffer, acVBAGetProfileReduceBuffer,(const VertexBufferArray vba, const Profile prof));
  FUNC_DEFINE(size_t, acVBAProfileScratchpadGrowthBytes,(const VertexBufferArray vba, const AcKernel kernel));
  FUNC_DEFINE(AcResult, acVBAShrinkProfileScratchpads,(const VertexBufferArray vba, const int3* kernel_tiles));
  FUNC_DEFINE(AcResult, acVBAReset,(const cudaStream_t stream, VertexBufferArray* vba));
  FUNC_DEFINE(size_t,acGetRealScratchpadSize,(const size_t i));

  FUNC_DEFINE(size3_t, acGetProfileReduceScratchPadDims,(const int profile, const AcMeshDims dims));


  FUNC_DEFINE(VertexBufferArray, acVBACreate,(const AcMeshInfo config));

  FUNC_DEFINE(AcResult, acAllocateArrays ,(const AcMeshInfo config));
  FUNC_DEFINE(AcResult, acUpdateArrays   ,(const AcMeshInfo config));
  FUNC_DEFINE(AcResult, acFreeArrays     ,(const AcMeshInfo config));

  FUNC_DEFINE(void, acVBADestroy,(VertexBufferArray* vba, const AcMeshInfo config));

  FUNC_DEFINE(AcResult, acRandInitAlt,(const uint64_t seed, const size_t count, const size_t rank));

  FUNC_DEFINE(void, acRandQuit,(void));

  FUNC_DEFINE(AcResult, acLaunchKernel,(AcKernel func, const cudaStream_t stream, const Volume start, const Volume end, VertexBufferArray));
  FUNC_DEFINE(AcResult, acLaunchKernelWithTPB,(AcKernel kernel, const cudaStream_t stream, const Volume start_volume, const Volume end_volume, VertexBufferArray vba, const dim3 tpb));
  FUNC_DEFINE(AcResult, acLaunchKernelBase,(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba, const dim3 bpg, const dim3 tpb, const size_t smem, const cudaStream_t stream, bool perform_error_check));


  FUNC_DEFINE(AcResult, acSetReduceOffset,(AcKernel func, const Volume start, const Volume end, VertexBufferArray));

  FUNC_DEFINE(AcResult, acBenchmarkKernel,(AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba));

  FUNC_DEFINE(int3, acGetOptimTPB,(const AcKernel, const Volume start, const Volume end));

  /** NOTE: stream unused. acUniform functions are completely synchronous. */
  FUNC_DEFINE(AcResult, acLoadStencil,(const Stencil stencil, const cudaStream_t stream, const AcReal data[STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH]));

  /** NOTE: stream unused. acUniform functions are completely synchronous. */
  FUNC_DEFINE(AcResult, acStoreStencil,(const Stencil stencil, const cudaStream_t stream, AcReal data[STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH]));


  /** NOTE: stream unused. acUniform functions are completely synchronous. */
#include "load_and_store_uniform_header.h"

  // Diagnostics
  FUNC_DEFINE(Volume, acKernelLaunchGetLastTPB,(void));

  FUNC_DEFINE(AcKernel, acGetOptimizedKernel,(const AcKernel, const acKernelInputParams vba));

  FUNC_DEFINE(int, acGetKernelReduceScratchPadSize,(const AcKernel kernel));

  FUNC_DEFINE(int, acGetKernelReduceScratchPadMinSize,());
  FUNC_DEFINE(bool, acRuntimeIsInitialized,());
  FUNC_DEFINE(AcResult, acRuntimeInit,(const AcMeshInfo config));
  FUNC_DEFINE(AcResult, acRuntimeQuit, ());

static UNUSED size_t
prof_count(const Profile prof, const size3_t counts)
{
    if(NUM_PROFILES == 0) return 0;
    return 
	    	prof_types[prof] == PROFILE_X  ? counts.x  :
	    	prof_types[prof] == PROFILE_Y  ? counts.y  :
	    	prof_types[prof] == PROFILE_Z  ? counts.z  :
	    	prof_types[prof] == PROFILE_XY ? counts.x*counts.y  :
	    	prof_types[prof] == PROFILE_XZ ? counts.x*counts.z  :
	    	prof_types[prof] == PROFILE_YX ? counts.y*counts.x  :
	    	prof_types[prof] == PROFILE_YZ ? counts.y*counts.z  :
	    	prof_types[prof] == PROFILE_ZX ? counts.z*counts.x  :
	    	prof_types[prof] == PROFILE_ZY ? counts.z*counts.y  :
		0;
}
static UNUSED size_t
prof_size(const Profile prof, const size3_t counts)
{
    return prof_count(prof,counts)*sizeof(AcReal);
}

AC_END_C_DECLARATIONS

#ifdef __cplusplus
#if AC_RUNTIME_COMPILATION
#else
AcResult
acKernelFlush(const cudaStream_t stream, AcReal* arr, const size_t n,
              const AcReal value);

AcResult
acKernelFlush(const cudaStream_t stream, int* arr, const size_t n,
              const int value);
AcResult
acKernelFlush(const cudaStream_t stream, AcComplex* arr, const size_t n,
              const AcComplex value);

#if AC_DOUBLE_PRECISION
AcResult
acKernelFlush(const cudaStream_t stream, float* arr, const size_t n,
              const float value);
#endif
#endif
#ifndef AC_RUNTIME_SOURCE
#include "load_comp_info.h"


AC_BEGIN_C_DECLARATIONS

void acVBASwapBuffer(const Field field, VertexBufferArray* vba);

void acVBASwapBuffers(VertexBufferArray* vba);

void acPBASwapBuffer(const Profile profile, VertexBufferArray* vba);

void acPBASwapBuffers(VertexBufferArray* vba);

AcResult acLoadMeshInfo(const AcMeshInfo info, const cudaStream_t stream);

FUNC_DEFINE(AcResult, acLoadRealReduceRes,(cudaStream_t stream, const AcRealOutputParam param, const AcReal* value));
FUNC_DEFINE(AcResult, acLoadIntReduceRes,(cudaStream_t stream, const AcIntOutputParam param, const int* value));

#if AC_DOUBLE_PRECISION
FUNC_DEFINE(AcResult, acLoadFloatReduceRes,(cudaStream_t stream, const AcFloatOutputParam param, const float* value));
#endif


FUNC_DEFINE(AcResult, acPBAReset,(const cudaStream_t stream, ProfileBufferArray* pba, const AcMeshDims* dims));

FUNC_DEFINE(ProfileBufferArray, acPBACreate,(const size3_t count));

FUNC_DEFINE(void, acPBADestroy,(ProfileBufferArray* pba, const AcMeshDims* dims));
/**
 * Checks the mesh info for uninitialized values.
 * Returns 0 on succes and -1 on failure.
 */
FUNC_DEFINE(int, acVerifyMeshInfo,(const AcMeshInfo info));

AC_END_C_DECLARATIONS

#ifdef __cplusplus

#define GEN_LOAD_COMP_INFO(PARAM_TYPE,VAL_TYPE,TYPE) \
  static AcResult __attribute__((unused)) acLoadCompInfo(const PARAM_TYPE param, const VAL_TYPE val, AcCompInfo* info) {return acLoad##TYPE##CompInfo(param,val,info);};
#include "load_comp_info_overloads.h"
#include "load_ac_kernel_params_def.h"

#endif

  template <typename P>
  constexpr static array_info
  get_array_info(const P array)
  {
#include "get_array_info.h"
	  ERRCHK_ALWAYS(false); //did not find array info
	  return (array_info){};
  }

  static UNUSED const char* 
  get_name(const AcRealOutputParam& param)
  {
	  if constexpr(NUM_REAL_OUTPUTS == 0) return "NO REAL OUTPUTS";
          return real_output_names[param];
  }
  static UNUSED const char* 
  get_name(const AcIntOutputParam& param)
  {
	  if constexpr(NUM_INT_OUTPUTS == 0) return "NO INT OUTPUTS";
	  else return int_output_names[param];
  }
#if AC_DOUBLE_PRECISION
  static UNUSED const char* 
  get_name(const AcFloatOutputParam& param)
  {
	  if constexpr(NUM_FLOAT_OUTPUTS == 0) return "NO FLOAT OUTPUTS";
	  else return float_output_names[param];
  }
#endif
  
  static UNUSED const char* 
  get_name(const Profile& param)
  {
	  if constexpr(NUM_PROFILES==0) return "NO_PROFILES";
	  else return profile_names[param];
  }

  static UNUSED const char* 
  get_name(const Field& param)
  {
          return field_names[param];
  }

  template <typename P>
  constexpr const char*
  get_array_name(const P array)
  {
	  return get_array_info(array).name;
  }

  template <typename P>
  constexpr const char*
  get_param_name(const P param)
  {
#include "get_param_name.h"
	  //ERRCHK_ALWAYS(false); //did not find name
	  return "NOT FOUND!";
  }


  template <typename P>
  constexpr static const char*
  get_name(const P param)
  {
	  if constexpr (IsArrayParam(param)) return get_array_name(param);
	  else return get_param_name(param);
  }

  template <typename P>
  constexpr static bool
  is_dconst(const P array)
  {
	  return get_array_info(array).is_dconst;
  }

  template <typename P>
  constexpr static bool
  is_alive(const P array)
  {
	  return get_array_info(array).is_alive;
  }

  template <typename P>
  constexpr static bool
  is_accessed(const P array)
  {
	  return get_array_info(array).is_accessed;
  }


  template <typename P>
  constexpr static auto
  get_array_dims(const P array)
  {
	  return get_array_info(array).dims;
  }

  template <typename P>
  constexpr static bool
  has_const_dims(const P array)
  {
	  auto dims = get_array_dims(array);
	  int num_dims         = get_array_info(array).num_dims;
	  bool res = true;
	  for(int i = 0; i < num_dims; ++i)
		  res &= !dims[i].from_config;
	  return res;
  }

  template <typename P>
  constexpr static int
  get_array_n_dims(const P array)
  {
	  return get_array_info(array).num_dims;
  }

  template <typename P>
  constexpr static int
  get_const_dims_array_length(const P array)
  {
	  auto dims     = get_array_info(array).dims;
	  int num_dims         = get_array_info(array).num_dims;
	  int res = 1;
	  for(int i = 0; i < num_dims; ++i)
		  res *= dims[i].base;
	  return res;
  }

  template <typename P>
  constexpr static auto
  get_array_dim_sizes(const P array, const AcMeshInfo info)
  {
	  auto dims            = get_array_info(array).dims;
	  int num_dims         = get_array_info(array).num_dims;
	  std::array<size_t,20> res{};
	  for(int i = 0; i < num_dims; ++i)
	  {
		  if(!dims[i].from_config)
		  {
			  res[i] = dims[i].base;
			  continue;
		  }
		  if(dims[i].member == NULL)
		  {
			  if(dims[i].run_const)
			  {
			    res[i] = info.run_consts.config.int_params[dims[i].base];
			  }
			  else
			  {
			    res[i] = info.int_params[dims[i].base];
			  }
			  continue;
		  }
		  if(!strcmp(dims[i].member,"x"))
		  {
			  res[i] = info.int3_params[dims[i].base].x;
			  continue;
		  }
		  if(!strcmp(dims[i].member,"y"))
		  {
			  res[i] = info.int3_params[dims[i].base].y;
			  continue;
		  }
		  if(!strcmp(dims[i].member,"z"))
		  {
			  res[i] = info.int3_params[dims[i].base].z;
			  continue;
		  }
	  }
	  return res;
  }

  template <typename P>
  constexpr static size_t
  get_array_length(const P array, const AcMeshInfo info)
  {
	  auto sizes = get_array_dim_sizes(array,info);
	  size_t res = 1;
	  int num_dims         = get_array_info(array).num_dims;
	  for(int i = 0; i < num_dims; ++i)
		  res *= sizes[i];
	  return res;
  }

  //Size in bytes of the array with the dimensions in info
  template <typename P>
  constexpr static size_t
  get_array_bytes(const P array, const AcMeshInfo info)
  {
	  return sizeof(info[array][0])*get_array_length(array,info);
  }
  //The config the gmem arrays were last allocated/updated with (acAllocateArrays/acUpdateArrays)
  const AcMeshInfo& acGetArraysConfig();

  template <typename P>
  constexpr static int
  get_dconst_array_length(const P array)
  {
	  return get_array_info(array).length;
  }

  template <typename P>
  static int
  get_dconst_array_offset(const P array)
  {
	  return get_array_info(array).d_offset;
  }

  template <typename P>
  constexpr static size_t
  get_num_params()
  {
	  const int res=
#include "get_num_params.h"
		  -1;
	  static_assert(res >= 0);
	  return res;
  }

  // Helper to generate a sequence of integers at compile-time
  template<std::size_t... Is>
  constexpr std::array<int, sizeof...(Is)> make_array(std::index_sequence<Is...>) {
      return {{ Is... }};
  }
  
  // Function to create an array of integers from 0 to N-1
  template<std::size_t N>
  constexpr std::array<int, N> createIntArray() {
      return make_array(std::make_index_sequence<N>{});
  }
  
  // Function to create an array of enums from an array of integers
  template<typename P, std::size_t N, std::size_t... Is>
  constexpr std::array<P, N> createEnumArrayImpl(const std::array<int, N>& intArray, std::index_sequence<Is...>) {
      return {{ static_cast<P>(intArray[Is])... }};
  }
  
  template<typename P, std::size_t N>
  constexpr std::array<P, N> createEnumArray(const std::array<int, N>& intArray) {
      return createEnumArrayImpl<P>(intArray, std::make_index_sequence<N>{});
  }

  template <typename P>
  constexpr auto
  get_params()
  {
	  return createEnumArray<P>(
			  createIntArray<get_num_params<P>()>()
	  );
  }
  constexpr auto
  get_vtxbuf_handles()
  {
	  return createEnumArray<Field>(createIntArray<NUM_VTXBUF_HANDLES>());
  }


  template <typename P>
  constexpr auto
  get_empty_pointer(const P param)
  {
   (void)param;
#include "get_empty_pointer.h"
  }	  

  

#include "load_and_store_uniform_overloads.h"
  
  template<typename T, typename... Ts>
  struct ForEach
  {
      template<template<typename> typename F, typename... Args>
      static constexpr void run(Args&&... args)
      {
          ForEach<T>::template run<F>(std::forward<Args>(args)...);
          ForEach<Ts...>::template run<F>(std::forward<Args>(args)...);
      }
  };
  
  template<typename T>
  struct ForEach<T>
  {
      template<template<typename> typename F, typename... Args>
      static constexpr void run(Args&&... args)
      {
          F<T>{}(std::forward<Args>(args)...);
      }
  };


  using AcScalarTypes = ForEach<
#include "scalar_types.h"
  AcIntParam
  >;

  using AcScalarCompTypes = ForEach<
#include "scalar_comp_types.h"
  AcIntCompParam
  >;
  

  using AcArrayTypes = ForEach<
#include "array_types.h"
  AcIntArrayParam
  >;

  using AcArrayCompTypes = ForEach<
#include "array_comp_types.h"
  AcIntCompArrayParam
  >;

#endif
  #endif
