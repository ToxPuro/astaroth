#define AC_RUNTIME_SOURCE

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <initializer_list>
#include <vector>
#include <array>

#include "acc_runtime.h"
#include "acreal.h"
#include "astaroth_analysis.h"
#include "builtin_enums.h"
#include "func_attributes.h"
#include "host_datatypes.h"
#include "math_utils.h"

// clang-format off
#include "user_defines.h"
// clang-format on

#define rocprim__warpSize() (64)
#define rocprim__warpId()   (0)
#define rocprim__warp_shuffle(mask,val)  (val)
#define rocprim__warp_shuffle_down(val,offset)  (val)
#ifndef AC_IN_AC_LIBRARY
#define AC_IN_AC_LIBRARY
#endif
#define longlong long long

//TP: acc compiles the analysis in parallel (AC_STENCIL_ACCESSES_SPLIT) by compiling the analysis kernels in separate translation units,
//    which all include the part of this file that precedes the kernels.
//    The state and functions defined in that part are made inline so that all translation units share a single definition of them.
#if AC_STENCIL_ACCESSES_SPLIT
#define AC_ANALYSIS_SHARED        inline
#define AC_ANALYSIS_SHARED_STATIC inline
#else
#define AC_ANALYSIS_SHARED
#define AC_ANALYSIS_SHARED_STATIC static
#endif

template <typename T>
struct safe_array
{
	T val[1];
	T& operator[](const int index)
	{
		(void)index;
		return val[0];
	}
};

AC_ANALYSIS_SHARED safe_array<AcReal> AC_INTERNAL_run_const_AcReal_array_here{};
AC_ANALYSIS_SHARED safe_array<AcReal> AC_INTERNAL_run_const_array_here{};
AC_ANALYSIS_SHARED safe_array<bool>   AC_INTERNAL_run_const_bool_array_here{};
AC_ANALYSIS_SHARED safe_array<int>    AC_INTERNAL_run_const_int_array_here{};
AC_ANALYSIS_SHARED safe_array<float>  AC_INTERNAL_run_const_float_array_here{};
AC_ANALYSIS_SHARED safe_array<AcComplex>    AC_INTERNAL_run_const_AcComplex_array_here{};
AC_ANALYSIS_SHARED safe_array<AcComplexFloat>    AC_INTERNAL_run_const_AcComplexFloat_array_here{};
AC_ANALYSIS_SHARED_STATIC bool rand_uniform_called = false;

AC_ANALYSIS_SHARED safe_array<AcReal>
RCONST(AcRealCompArrayParam)
{
       return AC_INTERNAL_run_const_AcReal_array_here;
}

AC_ANALYSIS_SHARED safe_array<bool>
RCONST(AcBoolCompArrayParam)
{
       return AC_INTERNAL_run_const_bool_array_here;
}


AC_ANALYSIS_SHARED void
print(const char* , ...)
{
}
#define len(arr) sizeof(arr) / sizeof(arr[0])

static AcReal UNUSED
rand_uniform()
{
	rand_uniform_called = true;
	return AcReal(0.5065983774206012); // Chosen by a fair dice roll
}

static AcReal UNUSED
rand_uniform(const int)
{
	rand_uniform_called = true;
	return AcReal(0.5065983774206012); // Chosen by a fair dice roll
}
#define __syncthreads() 

#define vertexIdx ((int3){start.x, start.y, start.z})
#define globalVertexIdx ((int3){vertexIdx.x, vertexIdx.y, vertexIdx.z})

#define localCompdomainVertexIdx (d_mesh_info[AC_nmin])


#define local_compdomain_idx ((LOCAL_COMPDOMAIN_IDX(localCompdomainVertexIdx))

template <typename T>
T
atomicAdd(T* dst, T val)
{
	*dst += val;
	return val;
}
// Just nasty: Must evaluate all code branches given arbitrary input
// if we want automated stencil generation to work in every case
#define d_multigpu_offset ((int3){0, 0, 0})


constexpr int
IDX(const int i)
{
  (void)i; // Unused
  return 0;
}

AC_ANALYSIS_SHARED int
IDX(const int i, const int j, const int k)
{
  (void)i; // Unused
  (void)j; // Unused
  (void)k; // Unused
  return 0;
}

static int UNUSED
IDX(const int3 idx)
{
  (void)idx; // Unused
  return 0;
}

#define DEVICE_VTXBUF_IDX IDX

static int UNUSED
LOCAL_COMPDOMAIN_IDX(const int3 coord)
{
  (void)coord; // Unused
  return 0;
}
#if AC_USE_HIP
AC_ANALYSIS_SHARED uint64_t
__ballot(bool)
{
	return ~0;
}

AC_ANALYSIS_SHARED int
__ffsll(unsigned long long)
{
	return 1;
}

#else
AC_ANALYSIS_SHARED uint64_t
__ballot_sync(unsigned long, bool)
{
	return ~0;
}
template <typename T>
T
__shfl_down_sync(unsigned long, T val, int)
{
	return val;
}
template <typename T>
T
__shfl_sync(unsigned long, T val, int)
{
	return val;
}
AC_ANALYSIS_SHARED int
__ffs(unsigned long)
{
	return 1;
}

#endif
#define idx  ((int)IDX(vertexIdx.x, vertexIdx.y, vertexIdx.z))

AC_ANALYSIS_SHARED_STATIC int stencils_accessed[NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_STENCILS]{{}};
AC_ANALYSIS_SHARED_STATIC int previous_accessed[NUM_ALL_FIELDS+NUM_ALL_PROFILES]{};
AC_ANALYSIS_SHARED_STATIC int incoming_ray_value_accessed[NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1]{};
AC_ANALYSIS_SHARED_STATIC int outgoing_ray_value_accessed[NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1]{};
AC_ANALYSIS_SHARED_STATIC int written_fields[NUM_ALL_FIELDS]{};
//TP: fields written to the output buffer so far in the kernel (write, write_at_point, write_to_index; not the writes to the input buffer).
//    previous() reads the output buffer and acc treats it as pure, i.e. as the value at the start of the kernel regardless of the writes
//    (loop fusion, sinking, direct reads instead of preloads). That holds only if previous is never called on a field after a write to it,
//    which acAnalysisCheckForDSLErrors checks with this.
AC_ANALYSIS_SHARED_STATIC bool output_written_fields[NUM_ALL_FIELDS+1]{};
AC_ANALYSIS_SHARED_STATIC int  previous_after_write_field = -1;
AC_ANALYSIS_SHARED_STATIC int written_complex_fields[NUM_COMPLEX_FIELDS+1]{};
AC_ANALYSIS_SHARED_STATIC int read_complex_fields[NUM_COMPLEX_FIELDS+1]{};
AC_ANALYSIS_SHARED_STATIC int read_fields[NUM_ALL_FIELDS]{};
AC_ANALYSIS_SHARED_STATIC int field_has_stencil_op[NUM_ALL_FIELDS]{};
AC_ANALYSIS_SHARED_STATIC int field_has_ray_op[NUM_ALL_FIELDS]{};
AC_ANALYSIS_SHARED_STATIC int read_profiles[NUM_ALL_PROFILES+1]{};
AC_ANALYSIS_SHARED_STATIC int reduced_profiles[NUM_ALL_PROFILES+1]{};
AC_ANALYSIS_SHARED_STATIC int written_profiles[NUM_ALL_PROFILES+1]{};
AC_ANALYSIS_SHARED_STATIC int reduced_reals[NUM_REAL_OUTPUTS+1]{};
AC_ANALYSIS_SHARED_STATIC int reduced_ints[NUM_INT_OUTPUTS+1]{};
#if AC_DOUBLE_PRECISION
AC_ANALYSIS_SHARED_STATIC int reduced_floats[NUM_FLOAT_OUTPUTS+1]{};
#endif

AC_ANALYSIS_SHARED AcKernel current_kernel{};
#define reduce_sum_real_x  reduce_prof
#define reduce_sum_real_y  reduce_prof
#define reduce_sum_real_z  reduce_prof
#define reduce_sum_real_xy reduce_prof
#define reduce_sum_real_xz reduce_prof
#define reduce_sum_real_yx reduce_prof
#define reduce_sum_real_yz reduce_prof
#define reduce_sum_real_zx reduce_prof
#define reduce_sum_real_zy reduce_prof

AC_ANALYSIS_SHARED std::vector<KernelReduceOutput> reduce_inputs{};
AC_ANALYSIS_SHARED std::vector<KernelReduceOutput> reduce_outputs{};

AC_ANALYSIS_SHARED bool
ac_is_global(const AcRealOutputParam& param)
{
	return real_output_is_global[param];
}

AC_ANALYSIS_SHARED AcReal
output_value(const AcRealOutputParam& param)
{
	reduce_inputs.push_back((KernelReduceOutput){(int)param,AC_REAL_TYPE,AC_REDUCE_OP_SUM,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
	return (AcReal)1.0;
}

AC_ANALYSIS_SHARED int
output_value(const AcIntOutputParam& param)
{
	reduce_inputs.push_back((KernelReduceOutput){(int)param,AC_REAL_TYPE,AC_REDUCE_OP_SUM,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
	return (int)1;
}

#if AC_DOUBLE_PRECISION
AC_ANALYSIS_SHARED float
output_value(const AcFloatOutputParam& param)
{
	reduce_inputs.push_back((KernelReduceOutput){(int)param,AC_FLOAT_TYPE,AC_REDUCE_OP_SUM,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
	return (float)1.0;
}
#endif

AC_ANALYSIS_SHARED void
postprocess_reduce_result(const AcRealOutputParam dst, const AcReductionPostProcessingOp op)
{
	bool found = false;
	for(auto& output : reduce_outputs)
	{
		if(output.variable == dst && output.type == AC_REAL_TYPE)
		{
			found = true;
			output.postprocess_op = op;
		}
	}
	if(!found)
	{
		fprintf(stderr,"Applied postprocessing op on %s, but it is not reduced in %s!\n",real_output_names[dst], kernel_names[current_kernel]);
		fprintf(stderr,"Applied postprocessing op on %s, but it is not reduced in %s!\n",real_output_names[dst], kernel_names[current_kernel]);
		fprintf(stderr,"Applied postprocessing op on %s, but it is not reduced in %s!\n",real_output_names[dst], kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
}

#if AC_DOUBLE_PRECISION
AC_ANALYSIS_SHARED void
postprocess_reduce_result(const AcFloatOutputParam dst, const AcReductionPostProcessingOp op)
{
	bool found = false;
	for(auto& output : reduce_outputs)
	{
		if(output.variable == dst && output.type == AC_FLOAT_TYPE)
		{
			found = true;
			output.postprocess_op = op;
		}
	}
	if(!found)
	{
		fprintf(stderr,"Applied postprocessing op on %s, but it is not reduced in %s!\n",float_output_names[dst], kernel_names[current_kernel]);
		fprintf(stderr,"Applied postprocessing op on %s, but it is not reduced in %s!\n",float_output_names[dst], kernel_names[current_kernel]);
		fprintf(stderr,"Applied postprocessing op on %s, but it is not reduced in %s!\n",float_output_names[dst], kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
}
#endif

AC_ANALYSIS_SHARED void
reduce_sum_real(const AcReal, const AcRealOutputParam dst)
{
	if constexpr (NUM_REAL_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No real outputs but reduce_sum_real called!\n");
		fprintf(stderr,"No real outputs but reduce_sum_real called!\n");
		fprintf(stderr,"No real outputs but reduce_sum_real called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_reals[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_reals[dst] = AC_REDUCE_OP_SUM;
	reduce_outputs.push_back({(int)dst,AC_REAL_TYPE,AC_REDUCE_OP_SUM,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

AC_ANALYSIS_SHARED void
reduce_max_real(const AcReal, const AcRealOutputParam dst)
{
	if constexpr (NUM_REAL_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No real outputs but reduce_max_real called!\n");
		fprintf(stderr,"No real outputs but reduce_max_real called!\n");
		fprintf(stderr,"No real outputs but reduce_max_real called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_reals[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_reals[dst] = AC_REDUCE_OP_MAX;
	reduce_outputs.push_back({(int)dst,AC_REAL_TYPE,AC_REDUCE_OP_MAX,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

AC_ANALYSIS_SHARED void
reduce_min_real(const AcReal, const AcRealOutputParam dst)
{
	if constexpr (NUM_REAL_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No real outputs but reduce_min_real called!\n");
		fprintf(stderr,"No real outputs but reduce_min_real called!\n");
		fprintf(stderr,"No real outputs but reduce_min_real called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_reals[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",real_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_reals[dst] = AC_REDUCE_OP_MIN;
	reduce_outputs.push_back({(int)dst,AC_REAL_TYPE,AC_REDUCE_OP_MIN,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

AC_ANALYSIS_SHARED void
reduce_sum_int(const int, const AcIntOutputParam dst)
{
	if constexpr (NUM_INT_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No int outputs but reduce_sum_int called!\n");
		fprintf(stderr,"No int outputs but reduce_sum_int called!\n");
		fprintf(stderr,"No int outputs but reduce_sum_int called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_ints[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_ints[dst] = AC_REDUCE_OP_SUM;
	reduce_outputs.push_back({(int)dst,AC_INT_TYPE,AC_REDUCE_OP_SUM,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

AC_ANALYSIS_SHARED void
reduce_max_int(const int, const AcIntOutputParam dst)
{
	if constexpr (NUM_INT_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No int outputs but reduce_max_int called!\n");
		fprintf(stderr,"No int outputs but reduce_max_int called!\n");
		fprintf(stderr,"No int outputs but reduce_max_int called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_ints[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_ints[dst] = AC_REDUCE_OP_MAX;
	reduce_outputs.push_back({(int)dst,AC_INT_TYPE,AC_REDUCE_OP_MAX,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

AC_ANALYSIS_SHARED void
reduce_min_int(const int, const AcIntOutputParam dst)
{
	if constexpr (NUM_INT_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No int outputs but reduce_min_int called!\n");
		fprintf(stderr,"No int outputs but reduce_min_int called!\n");
		fprintf(stderr,"No int outputs but reduce_min_int called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_ints[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",int_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_ints[dst] = AC_REDUCE_OP_MIN;
	reduce_outputs.push_back({(int)dst,AC_INT_TYPE,AC_REDUCE_OP_MIN,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

#if AC_DOUBLE_PRECISION
AC_ANALYSIS_SHARED void
reduce_sum_float(const float, const AcFloatOutputParam dst)
{
	if constexpr (NUM_FLOAT_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No float outputs but reduce_sum_float called!\n");
		fprintf(stderr,"No float outputs but reduce_sum_float called!\n");
		fprintf(stderr,"No float outputs but reduce_sum_float called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_floats[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_floats[dst] = AC_REDUCE_OP_SUM;
	reduce_outputs.push_back({(int)dst,AC_FLOAT_TYPE,AC_REDUCE_OP_SUM,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

AC_ANALYSIS_SHARED void
reduce_max_float(const float, const AcFloatOutputParam dst)
{
	if constexpr (NUM_FLOAT_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No float outputs but reduce_max_float called!\n");
		fprintf(stderr,"No float outputs but reduce_max_float called!\n");
		fprintf(stderr,"No float outputs but reduce_max_float called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_floats[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_floats[dst] = AC_REDUCE_OP_MAX;
	reduce_outputs.push_back({(int)dst,AC_FLOAT_TYPE,AC_REDUCE_OP_MAX,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}

AC_ANALYSIS_SHARED void
reduce_min_float(const float, const AcFloatOutputParam dst)
{
	if constexpr (NUM_FLOAT_OUTPUTS == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No float outputs but reduce_min_float called!\n");
		fprintf(stderr,"No float outputs but reduce_min_float called!\n");
		fprintf(stderr,"No float outputs but reduce_min_float called!\n");
		exit(EXIT_FAILURE);
	}
	if(reduced_floats[dst]) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		fprintf(stderr,"Can not reduce %s more than once in %s!\n",float_output_names[dst],kernel_names[current_kernel]);
		exit(EXIT_FAILURE);
	}
	reduced_floats[dst] = AC_REDUCE_OP_MIN;
	reduce_outputs.push_back({(int)dst,AC_FLOAT_TYPE,AC_REDUCE_OP_MIN,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}
#endif


AC_ANALYSIS_SHARED void
reduce_prof(const AcReal, const Profile dst)
{
	if constexpr (NUM_ALL_PROFILES == 0) 
	{
		fprintf(stderr,"\nFATAL AC ERROR:\n");
		fprintf(stderr,"No profiles but trying to do a profile reduction!\n");
		fprintf(stderr,"No profiles but trying to do a profile reduction!\n");
		fprintf(stderr,"No profiles but trying to do a profile reduction!\n");
		exit(EXIT_FAILURE);
	}
	reduced_profiles[(int)dst] = AC_REDUCE_OP_SUM;
	reduce_outputs.push_back({(int)dst,AC_PROF_TYPE, AC_REDUCE_OP_SUM,AC_NO_REDUCE_POST_PROCESSING,current_kernel});
}


#define value_profile_x value_profile
#define value_profile_y value_profile
#define value_profile_z value_profile
#define value_profile_xy value_profile
#define value_profile_xz value_profile
#define value_profile_yx value_profile
#define value_profile_yz value_profile
#define value_profile_zx value_profile
#define value_profile_zy value_profile
AC_ANALYSIS_SHARED AcReal
value_profile(const Profile& prof)
{
	if constexpr (NUM_ALL_PROFILES != 0)
		read_profiles[prof] = 1;
	return 0.0;
}

static UNUSED const char* 
get_name(const AcRealOutputParam& param)
{
        return real_output_names[param];
}
static UNUSED const char* 
get_name(const AcIntOutputParam& param)
{
        return int_output_names[param];
}

static UNUSED const char* 
get_name(const Profile& param)
{
	return profile_names[param];
}

AC_BEGIN_C_DECLARATIONS

void acAnalysisCheckForDSLErrors(const AcMeshInfo info);
AcResult acAnalysisGetKernelInfo(const AcMeshInfo info, KernelAnalysisInfo* src);
KernelAnalysisInfo acAnalysisGetKernelInfoSingle(const AcMeshInfo info, const AcKernel kernel);
KernelAnalysisInfo acAnalysisGetKernelInfoSingleWithInputParams(const AcMeshInfo info, const AcKernel kernel, const acKernelInputParams input_params);
void acAnalysisGetKernelInfoSingleTo(const AcMeshInfo* info, const AcKernel kernel, const acKernelInputParams* input_params, KernelAnalysisInfo* dst);
acAnalysisBCInfo acAnalysisGetBCInfo(const AcMeshInfo info, const AcKernel bc, const AcBoundary boundary);

AC_END_C_DECLARATIONS

//#include "user_constants.h"
typedef void (*Kernel)(const int3, const int3, DeviceVertexBufferArray vba);
#define tid  ((int3){0,0,0})
#include "user_analysis_kernel_declarations.h"

constexpr AcMeshInfo
get_d_mesh_info()
{
	//TP: DCONST ints and bools have to be evaluated to 1 since PC depends on conditionals like if(int) and if(bool) being true at analysis 
	AcMeshInfo res{};
  	for(int i = 0; i < NUM_INT_PARAMS; ++i)
	  res.int_params[i] = 1;
  	for(int i = 0; i < NUM_INT3_PARAMS; ++i)
	  res.int3_params[i] = (int3){1,1,1};
  	for(int i = 0; i < NUM_BOOL_PARAMS; ++i)
	  res.bool_params[i] = true;
	return res;
	//TP: enables to assume the DSL default at compile-time
#if AC_STENCIL_ACCESSES_MAIN
    	[[maybe_unused]] auto ac_is_loaded = [&](auto param) -> bool
    	{
		(void)param;
		return false;
    	};
    	[[maybe_unused]] auto ac_get_process_decomposition = [&]() -> int3
    	{
		return (int3){1,1,1};
	};
    	[[maybe_unused]] auto ac_get_dim_products = [&](const auto& dims)
    	{
    	    	   return (AcDimProducts){
    	    	    	dims.x*dims.y,	
    	    	    	dims.x*dims.z,	
    	    	    	dims.y*dims.z,	
    	    	    	dims.x*dims.y*dims.z,	
    	    	    };
    	};

    	[[maybe_unused]] auto ac_get_dim_products_inv = [&](const auto& products)
    	{
    	    	   return (AcDimProductsInv){
    	    	    	AcReal(1.0)/products.xy,
    	    	    	AcReal(1.0)/products.xz,
    	    	    	AcReal(1.0)/products.yz,
    	    	    	AcReal(1.0)/products.xyz
    	    	    };
    	};

    	[[maybe_unused]] auto DCONST = [&](const auto& param)
    	{
    		return res[param];
    	};

    	[[maybe_unused]] auto RCONST = [&](const auto& param)
    	{
    		return res[param];
    	};

    	[[maybe_unused]] auto push_val = [&](auto param, auto val)
    	{
		res[param] = val;
    	};


	{
		#include "kernel_user_built-in_constants.h"
		#include "kernel_user_builtin_non_scalar_constants.h"
    		#include "kernel_user_constants.h"
    		#include "user_config_loader.h"
	}
#endif
}

AC_ANALYSIS_SHARED_STATIC AcMeshInfo  d_mesh_info = get_d_mesh_info();

#if !AC_STENCIL_ACCESSES_KERNELS_ONLY
AcResult
acAnalysisLoadMeshInfo(const AcMeshInfo info) 
{d_mesh_info = info ; return AC_SUCCESS;}
#endif

#include "dconst_decl.h"
#include "rconst_decl.h"

#include "arrays_accessed_decl.h"
#define DECLARE_GMEM_ARRAY(DATATYPE, DEFINE_NAME, ARR_NAME) AC_ANALYSIS_SHARED_STATIC DATATYPE ARR_NAME##return_var{}; \
							    struct tmp_struct_##ARR_NAME {const DATATYPE& operator[](const int) const {DEFINE_NAME##_arrays_accessed[ARR_NAME] = 1; return ARR_NAME##return_var;} \
								                          DATATYPE& operator[](const int) {DEFINE_NAME##_arrays_accessed[ARR_NAME] = 1; return ARR_NAME##return_var;} \
							    }; \
							    [[maybe_unused]] static tmp_struct_##ARR_NAME AC_INTERNAL_gmem_##DEFINE_NAME##_arrays_##ARR_NAME {};

#define DECLARE_DCONST_ARRAY(DATATYPE, DEFINE_NAME, ARR_NAME, LEN) AC_ANALYSIS_SHARED_STATIC DATATYPE ARR_NAME##return_var{}; \
							    struct tmp_struct_##ARR_NAME {const DATATYPE& operator[](const int) const {DEFINE_NAME##_arrays_accessed[ARR_NAME] = 1; return ARR_NAME##return_var;}}; \
							    [[maybe_unused]] static tmp_struct_##ARR_NAME AC_INTERNAL_d_##DEFINE_NAME##_arrays_##ARR_NAME {};

#define DECLARE_CONST_DIMS_GMEM_ARRAY(DATATYPE, DEFINE_NAME, ARR_NAME, DIMS) AC_ANALYSIS_SHARED_STATIC DATATYPE ARR_NAME##return_var{}; \
							    struct tmp_struct_##ARR_NAME {const DATATYPE& operator[](const int) const {DEFINE_NAME##_arrays_accessed[ARR_NAME] = 1; return ARR_NAME##return_var;} \
								                          DATATYPE& operator[](const int) {DEFINE_NAME##_arrays_accessed[ARR_NAME] = 1; return ARR_NAME##return_var;} \
							    }; \
							    [[maybe_unused]] static tmp_struct_##ARR_NAME AC_INTERNAL_gmem_##DEFINE_NAME##_arrays_##ARR_NAME {};
#include "cpu_dconst_arrays_decl.h"
#include "cpu_gmem_arrays_decl.h"

AC_ANALYSIS_SHARED AcReal smem[8 * 1024 * 1024]; // NOTE: arbitrary limit: need to allocate at
                              // least the max smem size of the device
[[maybe_unused]] constexpr int AC_IN_BOUNDS_WRITE      = (1 << 0);
[[maybe_unused]] constexpr int AC_OUT_OF_BOUNDS_WRITE  = (1 << 1);
[[maybe_unused]] constexpr int AC_WRITE_TO_INPUT  = (1 << 2);

[[maybe_unused]] constexpr int AC_IN_BOUNDS_READ      = (1 << 0);
[[maybe_unused]] constexpr int AC_OUT_OF_BOUNDS_READ  = (1 << 1);
[[maybe_unused]] constexpr int AC_STENCIL_CALL        = (1 << 2);
//TP: set together with AC_STENCIL_CALL if the stencil is called on the field only in the hoisted iteration-specific calls
//    of long rolled loops (see loop_hoisting.h in acc), then stencilgen computes it on demand instead of preloading it.
//    A call outside those clears it.
[[maybe_unused]] constexpr int AC_STENCIL_DYNAMIC_CALL = (1 << 3);
AC_ANALYSIS_SHARED_STATIC int ac_dynamic_stencils_depth = 0;
AC_ANALYSIS_SHARED void ac_dynamic_stencils_begin() { ++ac_dynamic_stencils_depth; }
AC_ANALYSIS_SHARED void ac_dynamic_stencils_end()   { --ac_dynamic_stencils_depth; }
static inline void
ac_mark_stencil_call(int& accessed)
{
	if(ac_dynamic_stencils_depth == 0)            accessed &= ~AC_STENCIL_DYNAMIC_CALL;
	else if(!(accessed & AC_STENCIL_CALL))        accessed |=  AC_STENCIL_DYNAMIC_CALL;
	accessed |= (1 | AC_STENCIL_CALL);
}

// which pairs of fields PairSum stencils are called on, used by stencilgen to precompute the pair stencils
struct AcPairStencilCall
{
	int stencil;
	int field_a;
	int field_b;
};
AC_ANALYSIS_SHARED std::vector<AcPairStencilCall> pair_stencil_calls{};

AC_ANALYSIS_SHARED void
mark_pair_stencil_call(const int stencil, const Field& field_a, const Field& field_b)
{
	// for the rest of the analysis a pair stencil looks like the stencil was called on both fields
	stencils_accessed[field_a][stencil] |= (1 | AC_STENCIL_CALL);
	stencils_accessed[field_b][stencil] |= (1 | AC_STENCIL_CALL);
	// the products commute so (a,b) and (b,a) are the same pair
	const int a = std::min((int)field_a,(int)field_b);
	const int b = std::max((int)field_a,(int)field_b);
	for(const auto& call : pair_stencil_calls)
		if(call.stencil == stencil && call.field_a == a && call.field_b == b) return;
	pair_stencil_calls.push_back({stencil,a,b});
}
#include "analysis_stencils.h"


AC_ANALYSIS_SHARED int3
VAL(const AcInt3CompParam&)
{
	return (int3){0,0,0};
}
bool
index_at_boundary(const int x, const int y, const int z);
AC_ANALYSIS_SHARED void
mark_as_written(const Field& field, const int x, const int y, const int z)
{
	const int field_index = (int)field;
	if(field_index < 0) return;
	if(field_index > NUM_FIELDS) return;
	written_fields[field] |= 
			index_at_boundary(x,y,z) ? AC_IN_BOUNDS_WRITE : AC_OUT_OF_BOUNDS_WRITE;
}

AC_ANALYSIS_SHARED void
mark_as_written(const ComplexField& field, const int x, const int y, const int z)
{
	(void)field;
	(void)x;
	(void)y;
	(void)z;
}
AC_ANALYSIS_SHARED void
mark_as_written(const Field3& field, const int x, const int y, const int z)
{
	mark_as_written(field.x,x,y,z);
	mark_as_written(field.y,x,y,z);
	mark_as_written(field.z,x,y,z);
}

AC_ANALYSIS_SHARED void
ac_dummy_write(const Field& field, const int x, const int y, const int z)
{
	mark_as_written(field, x,y,z);
	written_fields[field] |= AC_WRITE_TO_INPUT;
}


AC_ANALYSIS_SHARED void
AC_INTERNAL_write_vtxbuf(const Field& field, const int x, const int y, const int z, const AcReal&)
{
	const int field_index = (int)field;
	if(field_index < 0) return;
	if(field_index > NUM_FIELDS) return;
	mark_as_written(field, x,y,z);
	written_fields[field] |= AC_WRITE_TO_INPUT;
}

AC_ANALYSIS_SHARED void
AC_INTERNAL_write_vtxbuf_at_current_point(const Field& field, const AcReal& val)
{
	AC_INTERNAL_write_vtxbuf(field,0,0,0,val);
}

AC_ANALYSIS_SHARED void
AC_INTERNAL_write_vtxbuf3(const Field3& field, const int x, const int y, const int z, const AcReal3& val)
{
	AC_INTERNAL_write_vtxbuf(field.x,x,y,z,val.x);
	AC_INTERNAL_write_vtxbuf(field.y,x,y,z,val.y);
	AC_INTERNAL_write_vtxbuf(field.z,x,y,z,val.z);
}

AC_ANALYSIS_SHARED void
AC_INTERNAL_write_vtxbuf4(const Field4& field, const int x, const int y, const int z, const AcReal4& val)
{
	AC_INTERNAL_write_vtxbuf(field.x,x,y,z,val.x);
	AC_INTERNAL_write_vtxbuf(field.y,x,y,z,val.y);
	AC_INTERNAL_write_vtxbuf(field.z,x,y,z,val.z);
	AC_INTERNAL_write_vtxbuf(field.w,x,y,z,val.w);
}

static int3 UNUSED
ac_get_field_halos(const Field& field)
{
	const int field_index = (int)field;
	if(field_index < 0)          return (int3){NGHOST,NGHOST,NGHOST};
	if(field_index > NUM_FIELDS) return (int3){NGHOST,NGHOST,NGHOST};
	if(vtxbuf_compile_time_halos[field] != (int3){-1,-1,-1})
	{
		return vtxbuf_compile_time_halos[field];
	}
	return VAL(vtxbuf_run_time_halos[field]);
}

static bool
ac_field_has_default_dims(const Field& field)
{
	return vtxbuf_dims[field] == AC_mlocal;
}
//TP: used by the halo packing kernels AC_PACK_FULL/AC_UNPACK_FULL. Which fields are communicated depends on this analysis
//    (fields with stencil/ray ops), so during the analysis it is not known yet: assume that every field might be communicated.
//    Otherwise the code generation would e.g. not generate the writes of AC_UNPACK_FULL for fields that turn out to be communicated.
//    Utility kernels are skipped when deciding which fields are alive/communicated, so this does not keep fields alive.
static bool
is_communicated(const Field&)
{
	return true;
}
//TP: same for the field mask of the partial packing kernels: the mask params are zero during the analysis
static bool
ac_field_selected(const AcFieldMask&, const int)
{
	return true;
}
//TP: the communication precision only decides which packed buffer is used, the field accesses are the same
static bool
ac_field_comm_is_single(const Field&, const int)
{
	return false;
}
static bool
ac_field_comm_is_half(const Field&, const int)
{
	return false;
}
static float
ac_real_to_float(const AcReal x)
{
	return (float)x;
}
template <typename T>
static void
ac_store_half(T&, const int, const AcReal)
{
}
template <typename T>
static AcReal
ac_load_half(const T&, const int)
{
	return 0;
}
AC_ANALYSIS_SHARED void
write_base(const Field& field, const AcReal&)
{
	const int field_index = (int)field;
	if(field_index < 0) return;
	if(field_index >= NUM_FIELDS) return;
	written_fields[field] |= AC_IN_BOUNDS_WRITE;
	output_written_fields[field] = true;
}

AC_ANALYSIS_SHARED void
write_complex_base (const ComplexField& field, const AcComplex&)
{
	written_complex_fields[field] |= AC_IN_BOUNDS_WRITE;
}
AC_ANALYSIS_SHARED AcComplex
value_complex(const ComplexField& field)
{
	read_complex_fields[field] |= 1;
	return (AcComplex){0.0,0.0};
}

AC_ANALYSIS_SHARED void
write_at_point (const Field& field, const AcReal&, const int x, const int y, const int z)
{
	mark_as_written(field,x,y,z);
	if((int)field >= 0 && (int)field < NUM_ALL_FIELDS) output_written_fields[field] = true;
}
template <typename T, typename T2>
AcReal
safe_access(T arr, const int, const int index, const T2)
{
	//TP: not sure do the analysis indeces always correspond that well to the actual indeces so skip this for now
	//if(index < 0 || index >= dims)
	//{
	//	fprintf(stderr,"Trying to access %s out of bounds!: %d\n",real_array_names[param],index);
	//	exit(EXIT_FAILURE);
	//}
	return arr[index];
}

#define write_profile_x  write_profile
#define write_profile_y  write_profile
#define write_profile_z  write_profile
#define write_profile_xy write_profile
#define write_profile_xz write_profile
#define write_profile_yx write_profile
#define write_profile_yz write_profile
#define write_profile_zx write_profile
#define write_profile_zy write_profile
AC_ANALYSIS_SHARED AcReal
write_profile(const Profile& prof, const AcReal&)
{
	if constexpr (NUM_ALL_PROFILES != 0)
		written_profiles[prof] = 1;
	return 0.0;
}
AC_ANALYSIS_SHARED void
write_to_index (const Field& field, const int&, const AcReal&)
{
	written_fields[field] |= AC_OUT_OF_BOUNDS_WRITE;
	output_written_fields[field] = true;
}
//TP: previous() calls inside long rolled loops (between ac_rolled_loop_begin/end, see loop_hoisting.h in acc).
//    If all previous() calls on a field are like that stencilgen reads vba.out at the call instead of preloading
//    the value at the start of the kernel, so that e.g. the rk updates of 32 dust species do not need 128 registers.
//    Since writes go directly to vba.out the value read at the call would be the new one after a write,
//    so a previous() call on a field written earlier in the kernel counts as static (preloaded).
[[maybe_unused]] constexpr int AC_PREVIOUS_DYNAMIC_CALL = (1 << 3);
AC_ANALYSIS_SHARED_STATIC int ac_rolled_loop_depth = 0;
AC_ANALYSIS_SHARED_STATIC int previous_accessed_dynamically[NUM_ALL_FIELDS+NUM_PROFILES]{};
AC_ANALYSIS_SHARED void ac_rolled_loop_begin() { ++ac_rolled_loop_depth; }
AC_ANALYSIS_SHARED void ac_rolled_loop_end()   { --ac_rolled_loop_depth; }
AC_ANALYSIS_SHARED AcReal
previous_base(const Field& field)
{
	const bool written_before = (int)field < NUM_ALL_FIELDS && written_fields[field];
	if(ac_rolled_loop_depth == 0 || written_before) previous_accessed_dynamically[field] = 0;
	else if(!previous_accessed[field])               previous_accessed_dynamically[field] = 1;
	previous_accessed[field] = 1;
	if((int)field < NUM_ALL_FIELDS && output_written_fields[field] && previous_after_write_field < 0) previous_after_write_field = (int)field;
	return AcReal(1.0);
}
AC_ANALYSIS_SHARED AcReal
AC_INTERNAL_read_vtxbuf(const Field& field, const int x, const int y, const int z)
{
	const int field_index = (int)field;
	if(field_index < 0) return AcReal(1.0);
	if(field_index >= NUM_FIELDS) return AcReal(1.0);
	stencils_accessed[field][stencil_value_stencil] |= 
							index_at_boundary(x,y,z) ? AC_IN_BOUNDS_READ : AC_OUT_OF_BOUNDS_READ;
	return AcReal(1.0);
}

AC_ANALYSIS_SHARED AcReal3
AC_INTERNAL_read_vtxbuf3(const Field3& field, const int x, const int y, const int z)
{
	return (AcReal3)
	{
		AC_INTERNAL_read_vtxbuf(field.x,x,y,z),
		AC_INTERNAL_read_vtxbuf(field.y,x,y,z),
		AC_INTERNAL_read_vtxbuf(field.z,x,y,z),
	};
}

AC_ANALYSIS_SHARED AcComplex
AC_INTERNAL_read_vtxbuf_complex(const ComplexField&, const int, const int, const int)
{
	return (AcComplex){0.,0.};
}

AC_ANALYSIS_SHARED void
AC_INTERNAL_write_vtxbuf_complex(const ComplexField&, const int, const int, const int, const AcComplex)
{
}

AC_ANALYSIS_SHARED AcReal4
AC_INTERNAL_read_vtxbuf4(const Field4& field, const int x, const int y, const int z)
{
	return (AcReal4)
	{
		AC_INTERNAL_read_vtxbuf(field.x,x,y,z),
		AC_INTERNAL_read_vtxbuf(field.y,x,y,z),
		AC_INTERNAL_read_vtxbuf(field.z,x,y,z),
		AC_INTERNAL_read_vtxbuf(field.w,x,y,z),
	};
}
AC_ANALYSIS_SHARED AcReal
AC_INTERNAL_read_profile(const Profile& profile, const int)
{
	if constexpr(NUM_ALL_PROFILES > 0)
		read_profiles[profile] |= 1;
	return AcReal(1.0);
}
AC_ANALYSIS_SHARED AcReal
AC_INTERNAL_read_profile(const Profile& profile, const int, const int)
{
	if constexpr(NUM_ALL_PROFILES > 0)
		read_profiles[profile] |= 1;
	return AcReal(1.0);
}
AC_ANALYSIS_SHARED AcReal3
AC_INTERNAL_read_profile(const VecZProfile& profile, const int)
{
	if constexpr(NUM_ALL_PROFILES > 0)
	{
		read_profiles[profile.x] |= 1;
		read_profiles[profile.y] |= 1;
		read_profiles[profile.z] |= 1;
	}
	return (AcReal3){1.0,1.0,1.0};
}
#define suppress_unused_warning(...) (void)(__VA_ARGS__)

AC_ANALYSIS_SHARED_STATIC std::vector<int> executed_nodes{};
#define constexpr
#define size(arr) (int)(sizeof(arr)/sizeof(arr[0]))

template <typename T1,typename T2>
AcReal3
matmul_arr(T1, T2)
{
	return (AcReal3)
	{
			(AcReal)0.0,
			(AcReal)0.0,
			(AcReal)0.0
	};
}
AC_ANALYSIS_SHARED_STATIC bool check_for_errors = false;
AC_ANALYSIS_SHARED void
error_message(const bool error, const char* message)
{
	if(error && check_for_errors)
	{
		fprintf(stderr,"\nAstaroth DSL error: %s\n\n",message);
	}
}

AC_ANALYSIS_SHARED void
fatal_error_message(const bool error, const char* message)
{
	if(error && check_for_errors)
	{
		fprintf(stderr,"\nAstaroth DSL fatal error: %s\n\n",message);
		exit(EXIT_FAILURE);
	}
}

#if AC_STENCIL_ACCESSES_KERNELS_ONLY
//TP: acc appends a part of the analysis kernels after this point, the rest of this file is compiled only in the main translation unit
#else
#if !AC_STENCIL_ACCESSES_SPLIT
#include "user_analysis_kernels.cpp"
#endif
#undef  constexpr
#undef size


bool
index_at_boundary(const int x, const int y, const int z)
{
	return  
	      ((x < VAL(AC_nmin).x) || (x >= VAL(AC_nlocal_max).x))
	   || ((y < VAL(AC_nmin).y) || (y >= VAL(AC_nlocal_max).y))
	   || ((z < VAL(AC_nmin).z) || (z >= VAL(AC_nlocal_max).z))
	   ;
}




VertexBufferArray
vbaCreate(const size_t count)
{
  VertexBufferArray vba{};
  memset(&vba, 0, sizeof(vba));

  const size_t bytes = sizeof(AcReal) * count;
  for (size_t i = 0; i < NUM_FIELDS; ++i) {
    vba.on_device.in[i]  = malloc(bytes);
    vba.on_device.out[i] = malloc(bytes);
  }
  //TP: storage only for the alive profiles (the dead ones are at the end of the Profile enum)
  for (int i = 0; i < NUM_PROFILES; ++i) {
    vba.on_device.profiles.in[i]  = (AcReal*)malloc(bytes);
    vba.on_device.profiles.out[i] = (AcReal*)malloc(bytes);
  }

  vba.on_device.block_factor = (int3){1,1,1};
  return vba;
}

void
vbaDestroy(VertexBufferArray* vba)
{
  for (size_t i = 0; i < NUM_FIELDS; ++i) {
    free(vba->on_device.in[i]);
    free(vba->on_device.out[i]);
    vba->on_device.in[i]  = NULL;
    vba->on_device.out[i] = NULL;
  }
  for (int i = 0; i < NUM_PROFILES; ++i) {
    free(vba->on_device.profiles.in[i]);
    free(vba->on_device.profiles.out[i]);
    vba->on_device.profiles.in[i]  = NULL;
    vba->on_device.profiles.out[i] = NULL;
  }
}
VertexBufferArray VBA = vbaCreate(1000);


void
reset_info_arrays()
{
    memset(stencils_accessed, 0,sizeof(stencils_accessed));
    pair_stencil_calls.clear();
    executed_nodes.clear();
    memset(read_fields,0, sizeof(read_fields));
    memset(field_has_stencil_op,0, sizeof(field_has_stencil_op));
    memset(field_has_ray_op,0, sizeof(field_has_ray_op));
    memset(written_fields, 0,    sizeof(written_fields));
    memset(output_written_fields, 0, sizeof(output_written_fields));
    previous_after_write_field = -1;
    memset(previous_accessed, 0, sizeof(previous_accessed));
    memset(previous_accessed_dynamically, 0, sizeof(previous_accessed_dynamically));
    ac_rolled_loop_depth = 0;
    memset(incoming_ray_value_accessed, 0, sizeof(incoming_ray_value_accessed));
    memset(outgoing_ray_value_accessed, 0, sizeof(outgoing_ray_value_accessed));
    memset(written_complex_fields,0,sizeof(written_complex_fields));
    memset(read_complex_fields,0,sizeof(read_complex_fields));
    std::vector<KernelReduceOutput> empty_vec{};
    reduce_outputs = empty_vec;
    reduce_inputs  = empty_vec;
    //TP: would use memset but at least on Puhti the C++ compiler gives an incorrect warning that I am not multiplying the element size even though I am (I guess because the compiler simply sees zero if there are no profiles?)
    for(int i = 0; i  < NUM_ALL_PROFILES; ++i)
    {
	    read_profiles[i] = 0;
	    reduced_profiles[i] = 0;
	    written_profiles[i] = 0;
    }
    for(int i = 0; i < NUM_REAL_OUTPUTS; ++i)
	    reduced_reals[i] = 0;
    for(int i = 0; i < NUM_INT_OUTPUTS; ++i)
	    reduced_ints[i] = 0;
#if AC_DOUBLE_PRECISION
    for(int i = 0; i < NUM_FLOAT_OUTPUTS; ++i)
  	    reduced_floats[i] = 0;
    
#endif
    rand_uniform_called = false;
}

void
execute_kernel(const int kernel_index)
{
    reset_info_arrays();
    const Kernel kernel = kernels[kernel_index];
    current_kernel = (AcKernel)kernel_index;
    kernel((int3){0, 0, 0}, (int3){1, 1, 1}, VBA.on_device);
}
int3
get_ghosts()
{
	return (int3)
	{
		d_mesh_info[AC_nmin]
	};
}
void
execute_kernel(const AcKernel kernel_index, const AcBoundary boundary)
{

	const int3 ghosts = get_ghosts();
	reset_info_arrays();
        current_kernel = (AcKernel)kernel_index;
    	const Kernel kernel = kernels[kernel_index];
	if(BOUNDARY_X_BOT & boundary)
	{
		int3 start = (int3){0,ghosts.x,ghosts.y};
		int3 end   = start + (int3){1,1,1};
    		kernel(start,end,VBA.on_device);
	}

	if(BOUNDARY_X_TOP & boundary)
	{
		int3 start = (int3){VAL(AC_nlocal).x+ghosts.x, ghosts.y, ghosts.z};
		int3 end   = start + (int3){1,1,1};
    		kernel(start,end,VBA.on_device);
	}
	if(BOUNDARY_Y_BOT & boundary)
	{
		int3 start = (int3){ghosts.x, 0, ghosts.z};
		int3 end   = start + (int3){1,1,1};
    		kernel(start,end,VBA.on_device);
	}
	if(BOUNDARY_Y_TOP & boundary)
	{
		int3 start = (int3){ghosts.x, VAL(AC_nlocal).y+ghosts.y, ghosts.z};
		int3 end   = start + (int3){1,1,1};
    		kernel(start,end,VBA.on_device);
	}
	if(BOUNDARY_Z_BOT  & boundary)
	{
		int3 start = (int3){ghosts.x, ghosts.y, 0};
		int3 end   = start + (int3){1,1,1};
    		kernel(start,end,VBA.on_device);
	}
	if(BOUNDARY_Z_TOP & boundary)
	{
		int3 start = (int3){ghosts.x, ghosts.y, VAL(AC_nlocal).z+ghosts.z};
		int3 end   = start + (int3){1,1,1};
    		kernel(start,end,VBA.on_device);
	}
}

int
get_executed_nodes()
{ 
  //execute_kernel clears executed_nodes so collect the nodes of all kernels here
  std::vector<int> all_executed_nodes{};
  for (size_t k = 0; k < NUM_KERNELS; ++k) {
	  execute_kernel(k);
	  all_executed_nodes.insert(all_executed_nodes.end(),executed_nodes.begin(),executed_nodes.end());
  }
  FILE* fp_executed_nodes= fopen("executed_nodes.bin", "wb");
  const int size = all_executed_nodes.size();
  fwrite(&size, sizeof(int), 1, fp_executed_nodes);
  fwrite(all_executed_nodes.data(), sizeof(int), all_executed_nodes.size(), fp_executed_nodes);
  fclose(fp_executed_nodes);
  return EXIT_SUCCESS;
}	

void
acAnalysisCheckForDSLErrors(const AcMeshInfo info)
{
	d_mesh_info = info;
	check_for_errors = true;
	for(size_t k = 0; k <NUM_KERNELS; ++k)
	{
    		execute_kernel(k);
		if(previous_after_write_field >= 0)
		{
			fprintf(stderr,"\nAstaroth DSL fatal error: In Kernel %s previous(%s) is called after a write to %s.\n"
				       "acc treats previous as the value at the start of the kernel regardless of the writes in the kernel.\n"
				       "Store the value of previous in a variable before the write instead.\n\n",
				       kernel_names[k],field_names[previous_after_write_field],field_names[previous_after_write_field]);
			exit(EXIT_FAILURE);
		}
	}
	check_for_errors = false;
}


acAnalysisBCInfo 
acAnalysisGetBCInfo(const AcMeshInfo info, const AcKernel bc, const AcBoundary boundary)
{
	bool larger_input  = false;
	bool larger_output = false;
	d_mesh_info = info;
    	execute_kernel(bc,boundary);
    	for (size_t j = 0; j < NUM_ALL_FIELDS; ++j)
    	{
    	  for (size_t i = 0; i < NUM_STENCILS; ++i)
    	  {
    	    if (stencils_accessed[j][i])
    	    {
    	      if(i == 0) read_fields[j] |= stencils_accessed[j][i];
    	      field_has_stencil_op[j] |= (i != 0);
    	    }
    	    read_fields[j] |= previous_accessed[j];
    	  }
    	}

	for(size_t i = 0; i < NUM_ALL_FIELDS; ++i)
	{
		larger_input  |= (read_fields[i]    & AC_IN_BOUNDS_READ);
		larger_output |= (written_fields[i] & AC_OUT_OF_BOUNDS_WRITE);
	}
	return (acAnalysisBCInfo){larger_input,larger_output};
}

KernelAnalysisInfo
acAnalysisGetKernelInfoSingleWithInputParams(const AcMeshInfo info, const AcKernel kernel, const acKernelInputParams input_params)
{
	KernelAnalysisInfo res;
	acAnalysisGetKernelInfoSingleTo(&info,kernel,&input_params,&res);
	return res;
}

KernelAnalysisInfo
acAnalysisGetKernelInfoSingle(const AcMeshInfo info, const AcKernel kernel)
{
	KernelAnalysisInfo res;
	acAnalysisGetKernelInfoSingleTo(&info,kernel,NULL,&res);
	return res;
}

//Writes the info to dst instead of returning it since KernelAnalysisInfo is large.
//If input_params is NULL the previously loaded input params are used.
void
acAnalysisGetKernelInfoSingleTo(const AcMeshInfo* info, const AcKernel kernel, const acKernelInputParams* input_params, KernelAnalysisInfo* dst)
{
	if(input_params) VBA.on_device.kernel_input_params = *input_params;
	d_mesh_info = *info;
	KernelAnalysisInfo& res = *dst;
	//stencils_accessed is copied as a whole below, so zero only the rest
	const size_t stencils_begin = offsetof(KernelAnalysisInfo,stencils_accessed);
	const size_t stencils_end   = stencils_begin + sizeof(res.stencils_accessed);
	memset(dst,0,stencils_begin);
	memset((char*)dst + stencils_end,0,sizeof(KernelAnalysisInfo) - stencils_end);
	{
    		execute_kernel(kernel);
		res.rand_uniform_called = rand_uniform_called;
    		for (size_t j = 0; j < NUM_ALL_FIELDS; ++j)
    		{
    		  //stencil 0 is the value stencil
    		  read_fields[j] |= stencils_accessed[j][0];
    		  for (size_t i = 1; i < NUM_STENCILS; ++i)
    		    field_has_stencil_op[j] |= (stencils_accessed[j][i] != 0);
    		  read_fields[j] |= previous_accessed[j];
    		}
		static_assert(sizeof(res.stencils_accessed) == sizeof(stencils_accessed));
		memcpy(res.stencils_accessed,stencils_accessed,sizeof(stencils_accessed));
		for(const auto& call : pair_stencil_calls)
			res.pair_stencils_accessed[stencil_to_pair_stencil[call.stencil]][call.field_a][call.field_b] = true;
		for(size_t i = 0; i < NUM_ALL_FIELDS; ++i)
		{
			res.read_fields[i]    = read_fields[i];
			res.field_has_stencil_op[i] = field_has_stencil_op[i];
			res.written_fields[i] = written_fields[i];
			for(int ray = 0; ray < NUM_RAYS; ++ray)
			{
				res.ray_accessed[i][ray] = incoming_ray_value_accessed[i][ray];
				res.ray_accessed[i][ray] |= outgoing_ray_value_accessed[i][ray];
			}
		}
		for(int i = 0; i < NUM_ALL_PROFILES; ++i)
		{
			res.read_profiles[i]    = read_profiles[i];
			res.reduced_profiles[i] = reduced_profiles[i];
			res.written_profiles[i] = written_profiles[i];
			//TP: skip value stencil
			for(size_t j = 1; j < NUM_STENCILS; ++j)
				res.profile_has_stencil_op[i] |= stencils_accessed[NUM_ALL_FIELDS+i][j];
		}
		res.n_reduce_outputs = reduce_outputs.size();
		for(size_t i = 0; i < reduce_outputs.size(); ++i)
			res.reduce_outputs[i] = reduce_outputs[i];
		if(res.n_reduce_outputs > NUM_OUTPUTS)
		{
			fprintf(stderr,"Can not reduce variables multiple times in a Kernel\n");
			exit(EXIT_FAILURE);
		}
		
		std::vector<KernelReduceOutput> unique_inputs{};
		for(KernelReduceOutput entry : reduce_inputs)
		{
			if(std::find(unique_inputs.begin(), unique_inputs.end(), entry) == unique_inputs.end())
				unique_inputs.push_back(entry);
		}
		res.n_reduce_inputs = unique_inputs.size();
		for(size_t i = 0; i < unique_inputs.size(); ++i)
			res.reduce_inputs[i] = unique_inputs[i];
	}
}
AcResult
acAnalysisGetKernelInfo(const AcMeshInfo info, KernelAnalysisInfo* dst)
{
	d_mesh_info = info;
	memset(dst,0,sizeof(dst[0])*NUM_KERNELS);
	memset(&VBA.on_device.kernel_input_params,0,sizeof(VBA.on_device.kernel_input_params));
	for(size_t k = 0; k <NUM_KERNELS; ++k)
	{
		acAnalysisGetKernelInfoSingleTo(&info,AcKernel(k),NULL,&dst[k]);
	}
	return AC_SUCCESS;
}
//TP: leaves out the trailing zeros of the row since they are zero-initialized anyways.
//    Almost all entries of the arrays written to stencil_accesses.h are zero, so this keeps the header small
//    (e.g. 17MB -> few hundred kB), which speeds up the compilation of the files including it considerably.
//    Works both in C and C++ and the values stay as compile-time initializers.
static void
print_trimmed_row(FILE* fp, const int* row, const size_t n)
{
  size_t len = n;
  while (len > 0 && row[len-1] == 0) --len;
  fprintf(fp,"{");
  for (size_t i = 0; i < len; ++i)
    fprintf(fp, "%d,", row[i]);
  fprintf(fp,"},");
}

template <const size_t N>
void
print_info_array(FILE* fp, const char* name, const int arr[NUM_KERNELS][N])
{
  fprintf(fp,
          "static int %s[NUM_KERNELS][%ld] "
          "__attribute__((unused)) =  {",name,N);
  for (size_t k = 0; k < NUM_KERNELS; ++k)
    print_trimmed_row(fp,arr[k],N);
  fprintf(fp, "};\n");
}

template <const size_t N, const size_t M>
void
print_info_array(FILE* fp, const char* name, const int arr[NUM_KERNELS][N][M])
{
  fprintf(fp,
          "static int %s[NUM_KERNELS][%ld][%ld] "
          "__attribute__((unused)) =  {",name,N,M);
  for (size_t k = 0; k < NUM_KERNELS; ++k) {
    fprintf(fp,"{");
    for (size_t j = 0; j < N; ++j)
      print_trimmed_row(fp,arr[k][j],M);
    fprintf(fp,"},");
  }
  fprintf(fp, "};\n");
}

void
print_info_array(FILE* fp, const char* name, const int arr[NUM_KERNELS][0])
{
  (void)arr;
  fprintf(fp,
          "static int %s[NUM_KERNELS][%d] "
          "__attribute__((unused)) =  {",name,0);
  fprintf(fp, "};\n");
}

#if AC_STENCIL_ACCESSES_MAIN
int
main(int argc, char* argv[])
{
  //TP: Some Pencil Code code at the moment depends on the unsafe fact that all dconst ints are evaluated as 1 during analysis
  //Will remove this comment when Pencil Code does not depend on this fact anymore
  if (argc != 2) {
    fprintf(stderr, "Usage: ./main <output_file>\n");
    return EXIT_FAILURE;
  }
  if(!strcmp(argv[1],"-C")) return get_executed_nodes();
  const char* output = argv[1];
  FILE* fp           = fopen(output, "w+");
  assert(fp);
  FILE* fp_fields_read = fopen("user_read_fields.bin","wb");
  FILE* fp_written_fields = fopen("user_written_fields.bin", "wb");
  FILE* fp_field_has_stencil_op    = fopen("user_field_has_stencil_op.bin","wb");
  FILE* fp_field_has_ray_op    = fopen("user_field_has_ray_op.bin","wb");
  FILE* fp_field_has_previous_call = fopen("user_field_has_previous_call.bin","wb");
  FILE* fp_profiles_read = fopen("user_read_profiles.bin","wb");
  FILE* fp_profiles_reduced = fopen("user_reduced_profiles.bin","wb");
  FILE* fp_profiles_written = fopen("user_written_profiles.bin","wb");
  FILE* fp_profile_has_stencil_op = fopen("user_profile_has_stencil_op.bin","wb");
  FILE* fp_reals_reduced = fopen("user_reduced_reals.bin","wb");
  FILE* fp_ints_reduced = fopen("user_reduced_ints.bin","wb");
  FILE* fp_floats_reduced = fopen("user_reduced_floats.bin","wb");

  //Static since otherwise can run out of stack space
  static int  write_output[NUM_KERNELS][NUM_ALL_FIELDS]{};
  static int  write_complex_output[NUM_KERNELS][NUM_COMPLEX_FIELDS+1]{};
  static int  value_complex_output[NUM_KERNELS][NUM_COMPLEX_FIELDS+1]{};
  static int  write_profile_output[NUM_KERNELS][NUM_ALL_PROFILES]{};
  static int  output_previous_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES]{};
  static int  output_incoming_ray_value_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1]{};
  static int  output_outgoing_ray_value_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1]{};
  static int  output_reduced_profiles[NUM_KERNELS][NUM_ALL_PROFILES+1]{};
  static int  output_reduced_reals[NUM_KERNELS][NUM_REAL_OUTPUTS+1]{};
  static int  output_reduced_ints[NUM_KERNELS][NUM_INT_OUTPUTS+1]{};
#if AC_DOUBLE_PRECISION
  static int  output_reduced_floats[NUM_KERNELS][NUM_FLOAT_OUTPUTS+1]{};
#endif
  static int  output_read_profiles[NUM_KERNELS][NUM_ALL_PROFILES]{};
  std::vector<std::array<int,4>> output_pair_stencil_calls{};

  //Claude: stencils_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_STENCILS] is large (tens of MB as int) but almost all zeros
  //    (e.g. 249 non-zeros out of 11M entries in streaming-instability-sink).
  //    Earlier it was a static array with an initializer in this header, so every TU including it
  //    (grid.cc, astaroth.cc, static_analysis.cc, kernels.cu, reduce_helpers.cu, stencilgen.c) carried a full copy in .data,
  //    which bloated the objects, the shared library and the compiler temporaries.
  //    Now only the non-zero entries are written ({kernel,field,stencil,value}) and the table is a zero-initialized (.bss) array
  //    that a constructor fills from that list when the program/library is loaded.
  //    In C++ the table is defined only in the TU defining AC_DEFINE_STENCIL_ACCESSES_TABLE (static_analysis.cc);
  //    the other TUs read it via a const reference called stencils_accessed.
  //    The reference has internal linkage so it does not clash with the stencils_accessed of the analysis code (this file).
  //    C code (stencilgen.c) is a single TU executable so gets its own static table and constructor.
  //    The entries are small bit flags (at most AC_STENCIL_DYNAMIC_CALL = 1<<3) so unsigned char suffices.
  std::vector<std::array<int,4>> output_stencils_accessed_nonzeros{};
  for (size_t k = 0; k < NUM_KERNELS; ++k) {
    execute_kernel(k);
    for (size_t j = 0; j < NUM_ALL_FIELDS; ++j)
    { 
      for (size_t i = 0; i < NUM_STENCILS; ++i)
      {
        if (stencils_accessed[j][i])
        {
          if(i == 0) read_fields[j] |= stencils_accessed[j][i];
          field_has_stencil_op[j] |= (i != 0);
        }
        read_fields[j] |= previous_accessed[j];
      }
      output_previous_accessed[k][j] = previous_accessed[j] | (previous_accessed_dynamically[j] ? AC_PREVIOUS_DYNAMIC_CALL : 0);
      for(int ray = 0; ray < NUM_RAYS; ++ray)
      {
      	output_incoming_ray_value_accessed[k][j][ray] = incoming_ray_value_accessed[j][ray];
      	output_outgoing_ray_value_accessed[k][j][ray] = outgoing_ray_value_accessed[j][ray];
	field_has_ray_op[j] |= incoming_ray_value_accessed[j][ray] | incoming_ray_value_accessed[j][ray];
      }
      write_output[k][j] = written_fields[j];
    }
    for(int j = 0; j < NUM_COMPLEX_FIELDS; ++j)
    {
      write_complex_output[k][j] = written_complex_fields[j];
      value_complex_output[k][j] = read_complex_fields[j];
    }
    for(size_t j = 0; j < NUM_ALL_PROFILES; ++j)
    {
      output_reduced_profiles[k][j] = reduced_profiles[j];
      output_read_profiles[k][j]    = read_profiles[j];
      write_profile_output[k][j] = written_profiles[j];
    }
    for(int j = 0; j < NUM_REAL_OUTPUTS; ++j)
    	output_reduced_reals[k][j] = reduced_reals[j];
    for(int j = 0; j < NUM_INT_OUTPUTS; ++j)
    	output_reduced_ints[k][j] = reduced_ints[j];
#if AC_DOUBLE_PRECISION
    for(int j = 0; j < NUM_FLOAT_OUTPUTS; ++j)
	output_reduced_floats[k][j] = reduced_floats[j];
#endif

    for (size_t j = 0; j < NUM_ALL_FIELDS+NUM_ALL_PROFILES; ++j)
      for (size_t i = 0; i < NUM_STENCILS; ++i)
        if (stencils_accessed[j][i])
        {
          if(stencils_accessed[j][i] < 0 || stencils_accessed[j][i] > 255)
          {
            fprintf(stderr,"stencils_accessed[%zu][%zu][%zu] = %d does not fit in unsigned char\n",k,j,i,stencils_accessed[j][i]);
            return EXIT_FAILURE;
          }
          output_stencils_accessed_nonzeros.push_back({(int)k,(int)j,(int)i,stencils_accessed[j][i]});
        }
    for (const auto& call : pair_stencil_calls)
      output_pair_stencil_calls.push_back({(int)k,call.stencil,call.field_a,call.field_b});

    fwrite(read_fields,sizeof(int), NUM_ALL_FIELDS,fp_fields_read);
    fwrite(field_has_stencil_op,sizeof(int), NUM_ALL_FIELDS,fp_field_has_stencil_op);
    fwrite(field_has_ray_op,sizeof(int), NUM_ALL_FIELDS,fp_field_has_ray_op);
    fwrite(previous_accessed,sizeof(int), NUM_ALL_FIELDS,fp_field_has_previous_call);
    fwrite(written_fields,sizeof(int),NUM_ALL_FIELDS,fp_written_fields);
    fwrite(read_profiles   ,sizeof(int),NUM_ALL_PROFILES,fp_profiles_read);
    fwrite(reduced_profiles,sizeof(int),NUM_ALL_PROFILES,fp_profiles_reduced);
    fwrite(written_profiles,sizeof(int),NUM_ALL_PROFILES,fp_profiles_written);
    {
      //TP: any stencil call (incl. the value stencil) on the profile, used for the dead profile analysis
      int profile_has_stencil_op_output[NUM_ALL_PROFILES+1]{};
      for (size_t j = 0; j < NUM_ALL_PROFILES; ++j)
        for (size_t i = 0; i < NUM_STENCILS; ++i)
          profile_has_stencil_op_output[j] |= (stencils_accessed[NUM_ALL_FIELDS+j][i] != 0);
      fwrite(profile_has_stencil_op_output,sizeof(int),NUM_ALL_PROFILES,fp_profile_has_stencil_op);
    }
    fwrite(reduced_reals,sizeof(int),NUM_REAL_OUTPUTS,fp_reals_reduced);
    fwrite(reduced_ints,sizeof(int),NUM_INT_OUTPUTS,fp_ints_reduced);
#if AC_DOUBLE_PRECISION
    fwrite(reduced_floats,sizeof(int),NUM_FLOAT_OUTPUTS,fp_floats_reduced);
#endif
  }


  //TP: the analysis is run before the dead fields and profiles are known, so its results are in declaration order.
  //    The Field and Profile enums of the final build put the dead ones last (field_remappings and profile_remappings
  //    map an enum index to the declaration-order index), so the tables are permuted to the enum order
  //    when the program/library is loaded and are indexed directly with Field/Profile (and NUM_ALL_FIELDS+Profile).
  //    The declaration-order data (ac_decl_order_*) is read only by the permutation.
  fprintf(fp,
          "#include \"user_defines.h\"\n"
          "//declaration-order index of the field or profile with enum index j (fields first, then the profiles)\n"
          "static inline int ac_decl_order_index(const int j)\n"
          "{ return j < NUM_ALL_FIELDS ? field_remappings[j] : NUM_ALL_FIELDS + profile_remappings[j-NUM_ALL_FIELDS]; }\n"
          "//enum index of the field or profile with declaration-order index decl\n"
          "static inline int ac_enum_order_index(const int decl)\n"
          "{\n"
          "  for (int j = 0; j < NUM_ALL_FIELDS+NUM_ALL_PROFILES; ++j) if (ac_decl_order_index(j) == decl) return j;\n"
          "  return -1;\n"
          "}\n");
  // {kernel, field, stencil, value} for the non-zero entries of stencils_accessed
  fprintf(fp,"#define AC_STENCILS_ACCESSED_NONZEROS {");
  for (const auto& e : output_stencils_accessed_nonzeros)
    fprintf(fp,"{%d,%d,%d,%d},",e[0],e[1],e[2],e[3]);
  fprintf(fp,"{-1,-1,-1,0}}\n");
  fprintf(fp,
          "#define AC_STENCILS_ACCESSED_FILL(table) \\\n"
          "  static const int ac_nonzeros[][4] = AC_STENCILS_ACCESSED_NONZEROS; \\\n"
          "  for (int ac_n = 0; ac_nonzeros[ac_n][0] >= 0; ++ac_n) \\\n"
          "    table[ac_nonzeros[ac_n][0]][ac_enum_order_index(ac_nonzeros[ac_n][1])][ac_nonzeros[ac_n][2]] = (unsigned char)ac_nonzeros[ac_n][3];\n"
          "#ifdef __cplusplus\n"
          "extern unsigned char ac_stencils_accessed_table[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_STENCILS];\n"
          "#ifdef AC_DEFINE_STENCIL_ACCESSES_TABLE\n"
          "unsigned char ac_stencils_accessed_table[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_STENCILS]{};\n"
          "//Priority 101 so that the table is filled before the C++ dynamic initializers of the library that might read it\n"
          "__attribute__((constructor(101))) static void ac_fill_stencils_accessed_table(void) { AC_STENCILS_ACCESSED_FILL(ac_stencils_accessed_table) }\n"
          "#endif\n"
          "static const unsigned char (&stencils_accessed)[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_STENCILS] "
          "__attribute__((unused)) = ac_stencils_accessed_table;\n"
          "#else\n"
          "static unsigned char stencils_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_STENCILS] __attribute__((unused));\n"
          "__attribute__((constructor)) __attribute__((unused)) static void ac_fill_stencils_accessed(void) { AC_STENCILS_ACCESSED_FILL(stencils_accessed) }\n"
          "#endif\n"
          "#undef AC_STENCILS_ACCESSED_FILL\n"
          "#undef AC_STENCILS_ACCESSED_NONZEROS\n");

  // {kernel, stencil, field_a, field_b} with field_a <= field_b, terminated by a sentinel to avoid an empty array
  fprintf(fp,"static const int ac_decl_order_pair_stencil_calls[][4] __attribute__((unused)) = {");
  for (const auto& call : output_pair_stencil_calls)
    fprintf(fp,"{%d,%d,%d,%d},",call[0],call[1],call[2],call[3]);
  fprintf(fp,"{-1,-1,-1,-1}};\n");
  fprintf(fp,"static const int num_pair_stencil_calls __attribute__((unused)) = %zu;\n",output_pair_stencil_calls.size());
  //TP: in enum order, see ac_decl_order_index (the sentinel stays as it is)
  fprintf(fp,"static int pair_stencil_calls[%zu][4] __attribute__((unused));\n",output_pair_stencil_calls.size()+1);

  fclose(fp_written_fields);
  fclose(fp_fields_read);
  fclose(fp_field_has_stencil_op);
  fclose(fp_profiles_read);
  fclose(fp_profiles_reduced);
  fclose(fp_profiles_written);
  fclose(fp_profile_has_stencil_op);

  print_info_array(fp,"ac_decl_order_previous_accessed",output_previous_accessed);
  print_info_array(fp,"ac_decl_order_incoming_ray_value_accessed",output_incoming_ray_value_accessed);
  print_info_array(fp,"ac_decl_order_outgoing_ray_value_accessed",output_outgoing_ray_value_accessed);
  print_info_array(fp,"ac_decl_order_write_called",write_output);
  print_info_array(fp,"write_complex_called",write_complex_output);
  print_info_array(fp,"value_complex_called",value_complex_output);
  print_info_array(fp,"ac_decl_order_write_called_profile",write_profile_output);
  print_info_array(fp,"ac_decl_order_reduced_profiles",output_reduced_profiles);
  print_info_array(fp,"ac_decl_order_read_profiles",output_read_profiles);
  //TP: the same tables in enum order (see ac_decl_order_index), filled before the C++ dynamic initializers (priority 101)
  fprintf(fp,
          "static int previous_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES] __attribute__((unused));\n"
          "static int incoming_ray_value_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1] __attribute__((unused));\n"
          "static int outgoing_ray_value_accessed[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1] __attribute__((unused));\n"
          "static int write_called[NUM_KERNELS][NUM_ALL_FIELDS] __attribute__((unused));\n"
          "static int write_called_profile[NUM_KERNELS][NUM_ALL_PROFILES] __attribute__((unused));\n"
          "static int reduced_profiles[NUM_KERNELS][NUM_ALL_PROFILES+1] __attribute__((unused));\n"
          "static int read_profiles[NUM_KERNELS][NUM_ALL_PROFILES] __attribute__((unused));\n"
          "__attribute__((constructor(101))) __attribute__((unused)) static void ac_enum_order_analysis_tables(void)\n"
          "{\n"
          "  for (int k = 0; k < NUM_KERNELS; ++k)\n"
          "  {\n"
          "    for (int j = 0; j < NUM_ALL_FIELDS+NUM_ALL_PROFILES; ++j)\n"
          "    {\n"
          "      const int decl = ac_decl_order_index(j);\n"
          "      previous_accessed[k][j] = ac_decl_order_previous_accessed[k][decl];\n"
          "      for (int ray = 0; ray < NUM_RAYS+1; ++ray)\n"
          "      {\n"
          "        incoming_ray_value_accessed[k][j][ray] = ac_decl_order_incoming_ray_value_accessed[k][decl][ray];\n"
          "        outgoing_ray_value_accessed[k][j][ray] = ac_decl_order_outgoing_ray_value_accessed[k][decl][ray];\n"
          "      }\n"
          "    }\n"
          "    for (int j = 0; j < NUM_ALL_FIELDS; ++j)\n"
          "      write_called[k][j] = ac_decl_order_write_called[k][field_remappings[j]];\n"
          "    for (int j = 0; j < NUM_ALL_PROFILES; ++j)\n"
          "    {\n"
          "      write_called_profile[k][j] = ac_decl_order_write_called_profile[k][profile_remappings[j]];\n"
          "      reduced_profiles[k][j]     = ac_decl_order_reduced_profiles[k][profile_remappings[j]];\n"
          "      read_profiles[k][j]        = ac_decl_order_read_profiles[k][profile_remappings[j]];\n"
          "    }\n"
          "  }\n"
          "  for (int i = 0; i < num_pair_stencil_calls+1; ++i)\n"
          "  {\n"
          "    for (int c = 0; c < 4; ++c) pair_stencil_calls[i][c] = ac_decl_order_pair_stencil_calls[i][c];\n"
          "    if (i == num_pair_stencil_calls) continue;\n"
          "    pair_stencil_calls[i][2] = ac_enum_order_index(ac_decl_order_pair_stencil_calls[i][2]);\n"
          "    pair_stencil_calls[i][3] = ac_enum_order_index(ac_decl_order_pair_stencil_calls[i][3]);\n"
          "  }\n"
          "}\n");
  print_info_array(fp,"reduced_reals",output_reduced_reals);
  print_info_array(fp,"reduced_ints",output_reduced_ints);
#if AC_DOUBLE_PRECISION
  print_info_array(fp,"reduced_floats",output_reduced_floats);
#endif
  fprintf(fp,"const bool has_mem_access_info __attribute__((unused)) = true;\n");

  fclose(fp);


#include "arrays_output_accesses.h"
  fprintf(stderr,"Generated stencil accesses\n");
  return EXIT_SUCCESS;
}
#endif
#endif // AC_STENCIL_ACCESSES_KERNELS_ONLY
