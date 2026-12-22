/*
    Copyright (C) 2020-2026, Oskar Lappi, Touko Puro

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
#if AC_MPI_ENABLED
/**
 * Quick overview of tasks
 *
 * Each halo segment is assigned a HaloExchangeTask.
 * A HaloExchangeTask sends local data as a halo to a neighbor
 * and receives halo data from a (possibly different) neighbor.
 *
 * Each shell segment is assigned a ComputeTask.
 * ComputeTasks integrate their segment of the domain.
 *
 * After a task has been completed, its dependent tasks can be started with notifyDependents()
 * E.g. ComputeTasks may depend on HaloExchangeTasks because they're waiting to receive data.
 * Vv.  HaloExchangeTasks may depend on ComputeTasks because they're waiting for data to send.
 *
 * This all happens in grid.cc:GridIntegrate
 */

#include "task.h"

#include <mpi.h>
#include <stdlib.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <cstddef>
#include <map>
#include <memory>
#include <type_traits>
#include <vector>

#include "ac_helpers.h"
#include "astaroth_analysis_helpers.h"
#include "astaroth_cuda_wrappers.h"
#include "astaroth_logging.h"
#include "errchk.h"
#include "grid_detail.h"
#include "internal_device_funcs.h"

AcKernel acGetOptimizedKernel(const AcKernel, const VertexBufferArray vba);

static int
ac_pid()
{
    int pid;
    MPI_Comm_rank(acGridMPIComm(), &pid);
    return pid;
}

static AcMeshInfo
ac_get_info()
{
        return acDeviceGetLocalConfig(acGridGetDevice());
}

static bool
mpi_finalized()
{
	int res;
	MPI_Finalized(&res);
	return res; 
}

AcRedBlackState
get_red_black_state()
{
        return acDeviceGetInput(acGridGetDevice(),AC_red_black_halo_exchange);
}

#define fatal(MESSAGE, ...)                                \
    {                                                      \
        acLogFromRootProc(ac_pid(), MESSAGE, __VA_ARGS__); \
        FATAL();                                           \
    }

#define HALO_TAG_OFFSET (100) //"Namespacing" the MPI tag space to avoid collisions
#define MAX_HALO_TAG (10000) //"Namespacing" the MPI tag space to avoid collisions in case of multiple messages
#define SINGLE_PRECISION_TAG_OFFSET (1000000) //"Namespacing" the single precision tag space
#define HALF_PRECISION_TAG_OFFSET (2000000) //"Namespacing" the half precision tag space

#if AC_USE_HIP
template <typename T, typename... Args>
std::unique_ptr<T>
make_unique(Args&&... args)
{
    return std::unique_ptr<T>(new T(std::forward<Args>(args)...));
}
#else
using std::make_unique;
#endif

//TP: debugging aid for CUDA-aware MPI. With the environment variable AC_DEBUG_MPI set every MPI call given device memory
//    is logged and, with HIP, checked to lie inside a single device allocation
static bool
mpi_debug_enabled()
{
	static const bool enabled = getenv("AC_DEBUG_MPI") != NULL;
	return enabled;
}

static void
check_mpi_device_buffer(const char* call, const std::string& task, const void* ptr, const size_t bytes, const int peer, const int tag)
{
	if(!mpi_debug_enabled()) return;
	const int rank = ac_pid();
	fprintf(stderr,"[AC_DEBUG_MPI %d] %s %s: [%p,%p) %zu bytes, peer %d, tag %d\n",
		rank,call,task.c_str(),ptr,(const void*)((const char*)ptr+bytes),bytes,peer,tag);
#if AC_USE_HIP && !AC_CPU_BUILD
	hipDeviceptr_t base{};
	size_t size{};
	if(hipMemGetAddressRange(&base,&size,(hipDeviceptr_t)ptr) != hipSuccess)
	{
		(void)hipGetLastError();
		fprintf(stderr,"[AC_DEBUG_MPI %d] %s %s: %p is not in any device allocation!\n",rank,call,task.c_str(),ptr);
		fflush(stderr);
		abort();
	}
	if((const char*)ptr + bytes > (const char*)base + size)
	{
		fprintf(stderr,"[AC_DEBUG_MPI %d] %s %s: [%p,%p) exceeds its device allocation [%p,%p)!\n",
			rank,call,task.c_str(),ptr,(const void*)((const char*)ptr+bytes),base,(const void*)((const char*)base+size));
		fflush(stderr);
		abort();
	}
#endif
}


//Task definitions are plain structs which callers may copy and use to build any number of task graphs,
//so the memory they point to is kept until acGridQuit
static std::vector<std::unique_ptr<char[]>> task_definition_arrays{};
static std::vector<std::unique_ptr<LoadKernelParamsFunc>> task_definition_loaders{};

template <typename T>
T*
new_task_definition_array(const size_t n)
{
	static_assert(std::is_trivially_copyable<T>::value && alignof(T) <= alignof(std::max_align_t));
	task_definition_arrays.push_back(std::make_unique<char[]>(sizeof(T)*n));
	return reinterpret_cast<T*>(task_definition_arrays.back().get());
}

template <typename T>
T*
ptr_copy(const T* src, const int n)
{
	T* res = new_task_definition_array<T>(n);
	memcpy(res,src,sizeof(T)*n);
	return res;
}

static LoadKernelParamsFunc*
new_load_kernel_params_func(const std::function<void(ParamLoadingInfo)> loader)
{
	task_definition_loaders.push_back(std::unique_ptr<LoadKernelParamsFunc>(new LoadKernelParamsFunc({loader})));
	return task_definition_loaders.back().get();
}

void
acFreeTaskDefinitions()
{
	task_definition_arrays.clear();
	task_definition_loaders.clear();
}

template <typename T>
std::vector<T>
merge_ptrs(const T* a, const T* b, const size_t a_n, const size_t b_n)
{
	std::vector<T> res(a,a+a_n);
	res.insert(res.end(),b,b+b_n);
	return res;
}

static Volume
get_max_halo_size(const Field fields[], const size_t num_fields)
{
    Volume max_halo_size = (Volume){0,0,0};
    if(num_fields == 0) return max_halo_size;
    const auto info = ac_get_info();
    for(size_t field = 0; field < num_fields; ++field)
    {
	const int3 halos = acGetFieldHalos(info,fields[field]);
	max_halo_size.x = max(max_halo_size.x,as_size_t(halos.x));
	max_halo_size.y = max(max_halo_size.y,as_size_t(halos.y));
	max_halo_size.z = max(max_halo_size.z,as_size_t(halos.z));
    }
    if(STENCIL_ORDER != 0 && 
	(
		(max_halo_size.x == 0 && !info[AC_dimension_inactive].x) || (max_halo_size.y == 0 && !info[AC_dimension_inactive].y) || (max_halo_size.z == 0 && !info[AC_dimension_inactive].z)
	)
      )
    {
	fprintf(stderr,"In fields: ");
    	for(size_t field = 0; field < num_fields; ++field) fprintf(stderr,"%s,",field_names[fields[field]]);
	fprintf(stderr,"Halo size: %ld,%ld,%ld\n",max_halo_size.x,max_halo_size.y,max_halo_size.z);
    	ERRCHK_ALWAYS(STENCIL_ORDER == 0 || max_halo_size.x > 0);
    	ERRCHK_ALWAYS(STENCIL_ORDER == 0 || max_halo_size.y > 0);
    	ERRCHK_ALWAYS(STENCIL_ORDER == 0 || max_halo_size.z > 0);
    }
    return max_halo_size;
}



AcTaskDefinition
acRayUpdate(const AcKernel kernel, const AcBoundary boundary, const int3 ray_direction,
		Field fields_in[], const size_t num_fields_in, Field fields_out[], const size_t num_fields_out,
  		KernelParamsLoader load_func
		)
{
    AcTaskDefinition task_def{};
    task_def.task_type      = TASKTYPE_RAY_UPDATE;
    task_def.kernel_enum         = kernel;
    task_def.halo_sizes = (Volume){1,1,1};
    task_def.fields_in      = ptr_copy(fields_in,num_fields_in);
    task_def.num_fields_in  = num_fields_in;
    task_def.fields_out     = ptr_copy(fields_out,num_fields_out);
    task_def.num_fields_out = num_fields_out;
    task_def.ray_direction = ray_direction;
    task_def.boundary      = boundary;
    task_def.load_kernel_params_func = new_load_kernel_params_func(load_func);
    return task_def;
}

AcTaskDefinition
acCompute(const AcKernel kernel, 
		Field fields_in[], const size_t num_fields_in, Field fields_out[], const size_t num_fields_out,
		Profile profiles_in[], const size_t num_profiles_in, Profile profiles_out[], const size_t num_profiles_out
		)
{
    AcTaskDefinition task_def{};
    task_def.task_type      = TASKTYPE_COMPUTE;
    task_def.kernel_enum         = kernel;
    const auto max_halo_in   = get_max_halo_size(fields_in,num_fields_in);
    const auto max_halo_out  = get_max_halo_size(fields_out,num_fields_out);
    const Volume max_halo = (Volume){
		    			max(max_halo_in.x,max_halo_out.x),
		    			max(max_halo_in.y,max_halo_out.y),
		    			max(max_halo_in.z,max_halo_out.z)
	    			    };
    task_def.halo_sizes = max_halo;
    task_def.fields_in      = ptr_copy(fields_in,num_fields_in);
    task_def.num_fields_in  = num_fields_in;
    task_def.fields_out     = ptr_copy(fields_out,num_fields_out);
    task_def.num_fields_out = num_fields_out;

    task_def.profiles_in      = ptr_copy(profiles_in,num_profiles_in);
    task_def.num_profiles_in  = num_profiles_in;
    task_def.profiles_reduce_out     = ptr_copy(profiles_out,num_profiles_out);
    task_def.num_profiles_reduce_out = num_profiles_out;

    task_def.load_kernel_params_func = new_load_kernel_params_func([](ParamLoadingInfo){;});
    task_def.analysis_info = get_kernel_analysis_info(acGridGetLocalMeshInfo(),kernel);
    return task_def;
}

AcTaskDefinition
acComputeWithParams(const AcKernel kernel, Field fields_in[], const size_t num_fields_in, Field fields_out[], const size_t num_fields_out, 
		    Profile profiles_in[], const size_t num_profiles_in, Profile profiles_reduce_out[], const size_t num_profiles_reduce_out,
		    Profile profiles_write_out[], const size_t num_profiles_write_out,
                    KernelReduceOutput outputs_in[], const size_t num_outputs_in, KernelReduceOutput outputs_out[], const size_t num_outputs_out, 
		    const Volume start, const Volume end, const int onion_level,
	            KernelParamsLoader load_func)
{
    AcTaskDefinition task_def{};
    task_def.task_type      = TASKTYPE_COMPUTE;
    task_def.kernel_enum         = kernel;
    const auto max_halo_in   = get_max_halo_size(fields_in,num_fields_in);
    const auto max_halo_out  = get_max_halo_size(fields_out,num_fields_out);
    const Volume max_halo = (Volume){
		    			max(max_halo_in.x,max_halo_out.x),
		    			max(max_halo_in.y,max_halo_out.y),
		    			max(max_halo_in.z,max_halo_out.z)
	    			    };
    task_def.halo_sizes = max_halo;

    task_def.halo_sizes.x *= onion_level;
    task_def.halo_sizes.y *= onion_level;
    task_def.halo_sizes.z *= onion_level;

    task_def.start = start;
    task_def.end   = end;
    task_def.given_launch_bounds = (end.x-start.x > 0) && (end.y - start.y > 0)  && (end.z - start.z > 0);
	    			


    task_def.fields_in      = ptr_copy(fields_in,num_fields_in);
    task_def.num_fields_in  = num_fields_in;
    task_def.fields_out     = ptr_copy(fields_out,num_fields_out);
    task_def.num_fields_out = num_fields_out;

    task_def.profiles_in      = ptr_copy(profiles_in,num_profiles_in);
    task_def.num_profiles_in  = num_profiles_in;
    task_def.profiles_reduce_out     = ptr_copy(profiles_reduce_out,num_profiles_reduce_out);
    task_def.num_profiles_reduce_out = num_profiles_reduce_out;

    task_def.profiles_write_out     = ptr_copy(profiles_write_out,num_profiles_write_out);
    task_def.num_profiles_write_out = num_profiles_write_out;

    task_def.outputs_in      = ptr_copy(outputs_in,num_outputs_in);
    task_def.num_outputs_in  = num_outputs_in;
    task_def.outputs_out     = ptr_copy(outputs_out,num_outputs_out);
    task_def.num_outputs_out = num_outputs_out;

    task_def.load_kernel_params_func = new_load_kernel_params_func(load_func);
    task_def.analysis_info = get_kernel_analysis_info(acGridGetLocalMeshInfo(),kernel);
    return task_def;
}

AcTaskDefinition
acPeriodicRay(Field fields[], const size_t num_fields, const int3 direction)
{
    AcTaskDefinition task_def{};
    task_def.task_type      = TASKTYPE_PERIODIC_RAY;
    task_def.fields_in      = ptr_copy(fields,num_fields);
    task_def.num_fields_in  = num_fields;
    task_def.fields_out = ptr_copy(fields,num_fields);
    task_def.num_fields_out = num_fields;
    //Only the single layer at the downstream end of the ray (input) and the single upstream ghost layer
    //the revision reads (output) take part: sum_periodic_rays indexes the packed data as one layer per process
    task_def.halo_sizes = (Volume){1,1,1};
    task_def.ray_direction = direction;
    task_def.sending   = true;
    task_def.receiving = true;
    return task_def;
}


AcTaskDefinition
acScan(Field fields[], const size_t num_fields, const int3 direction)
{
    AcTaskDefinition task_def{};
    task_def.task_type      = TASKTYPE_SCAN;
    task_def.fields_in      = ptr_copy(fields,num_fields);
    task_def.num_fields_in  = num_fields;
    task_def.fields_out = ptr_copy(fields,num_fields);
    task_def.num_fields_out = num_fields;
    task_def.halo_sizes = get_max_halo_size(fields,num_fields);
    task_def.ray_direction = direction;
    task_def.sending   = true;
    task_def.receiving = true;
    return task_def;
}


AcTaskDefinition
acHaloExchange(Field fields[], const size_t num_fields)
{
    AcTaskDefinition task_def{};
    task_def.task_type      = TASKTYPE_HALOEXCHANGE;
    task_def.fields_in      = ptr_copy(fields,num_fields);
    task_def.num_fields_in  = num_fields;
    task_def.fields_out = ptr_copy(fields,num_fields);
    task_def.num_fields_out = num_fields;
    task_def.halo_sizes = get_max_halo_size(fields,num_fields);
    task_def.ray_direction = (int3){0,0,0};
    task_def.sending   = true;
    task_def.receiving = true;
    task_def.boundary      = BOUNDARY_XYZ;
    task_def.include_boundaries = false;
    facet_class_range* halo_types = new_task_definition_array<facet_class_range>(num_fields);
    for(size_t i = 0; i < num_fields; ++i) halo_types[i].min = 1;
    for(size_t i = 0; i < num_fields; ++i) halo_types[i].max = 3;
    task_def.halo_types = halo_types;
    task_def.red_black_state = get_red_black_state();
    return task_def;
}

AcTaskDefinition
acHaloExchangeBoundary(Field fields[], const size_t num_fields, const AcBoundary boundary)
{
	//Does XY-exchange on the upper (Z_TOP) or lower (Z_BOT) Z ghost zones
	if(boundary != BOUNDARY_Z_TOP && boundary != BOUNDARY_Z_BOT)
	{
		fatal("%s","Only Z_TOP and Z_BOT boundaries implemented!\n");
	}
	AcTaskDefinition task_def = acHaloExchange(fields,num_fields);
	task_def.include_boundaries = true;
	task_def.communicates_boundary = boundary;
	//acHaloExchange already sets halo_types to [1,3]
	return task_def;
}

AcTaskDefinition
acHaloExchangeWithBounds(Field fields[], const size_t num_fields, const Volume start, const Volume end, const int3 ray_direction, const bool sending, const bool receiving, const AcBoundary boundary, const bool include_boundaries, const facet_class_range halo_types[], const Volume halo_size)
{
    AcTaskDefinition task_def = acHaloExchange(fields,num_fields);
    task_def.halo_types = ptr_copy(halo_types,num_fields);
    task_def.start = start;
    task_def.end   = end;
    task_def.ray_direction = ray_direction;
    task_def.sending       = sending;
    task_def.receiving     = receiving;
    task_def.boundary      = boundary;
    task_def.include_boundaries = include_boundaries;
    task_def.halo_sizes.x = min(task_def.halo_sizes.x,halo_size.x);
    task_def.halo_sizes.y = min(task_def.halo_sizes.y,halo_size.y);
    task_def.halo_sizes.z = min(task_def.halo_sizes.z,halo_size.z);
    task_def.given_launch_bounds = (end.x-start.x > 0) && (end.y - start.y > 0)  && (end.z - start.z > 0);
    task_def.red_black_state = get_red_black_state();
    return task_def;
}


#include "kernel_input_param_str.h"

AcTaskDefinition
acBoundaryCondition(const AcBoundary boundary, const AcKernel kernel, const Field fields_in[], const size_t num_fields_in, const Field fields_out[], const size_t num_fields_out, const std::function<void(ParamLoadingInfo)> load_func)
{
    if((boundary & BOUNDARY_Z) && TWO_D)
    {
	    fatal("%s","Can't have Z boundary conditions in 2d simulation\n");
    }
    AcTaskDefinition task_def{};
    task_def.id = (int3){0,0,0};
    task_def.task_type              = TASKTYPE_BOUNDCOND;
    task_def.boundary               = boundary;
    task_def.kernel_enum            = kernel;
    //TP: done in case we have communicating bcs
    task_def.sending   = true;
    task_def.receiving = true;

    task_def.fields_in      = ptr_copy(fields_in,num_fields_in);
    task_def.num_fields_in  = num_fields_in;
    task_def.fields_out     = ptr_copy(fields_out,num_fields_out);
    task_def.num_fields_out = num_fields_out;
    task_def.fieldwise = strstr(kernel_input_param_strs[kernel],"Field");
    const auto max_halo_in   = get_max_halo_size(fields_in,num_fields_in);
    const auto max_halo_out  = get_max_halo_size(fields_out,num_fields_out);
    const Volume max_halo = (Volume){
		    			max(max_halo_in.x,max_halo_out.x),
		    			max(max_halo_in.y,max_halo_out.y),
		    			max(max_halo_in.z,max_halo_out.z)
	    			    };
    task_def.halo_sizes = max_halo;

    facet_class_range* halo_types = new_task_definition_array<facet_class_range>(num_fields_out);
    for(size_t i = 0; i < num_fields_out; ++i) halo_types[i].min = 1;
    for(size_t i = 0; i < num_fields_out; ++i) halo_types[i].max = 2;
    task_def.halo_types = halo_types;
    if (!strcmp(kernel_input_param_strs[kernel],"Field"))
    {
    	auto default_loader = [](ParamLoadingInfo p)
    	{
    	        acLoadKernelParams(*p.params,p.kernel,p.vtxbuf);
    	};
	task_def.load_kernel_params_func = new_load_kernel_params_func(default_loader);
    }
    else
    	task_def.load_kernel_params_func = new_load_kernel_params_func(load_func);
    if(!acDeviceGetLocalConfig(acGridGetDevice())[AC_allow_non_periodic_bcs_with_periodic_grid])
    {
    	if(kernel == BOUNDCOND_PERIODIC && !acDeviceGetLocalConfig(acGridGetDevice())[AC_periodic_grid].x && boundary & BOUNDARY_X)
    	{
    	        fatal("%s","Periodic boundary condition in X even though AC_periodic_grid.x is false!!\n");
    	}
    	if(kernel != BOUNDCOND_PERIODIC && acDeviceGetLocalConfig(acGridGetDevice())[AC_periodic_grid].x && boundary & BOUNDARY_X)
    	{
    	        fatal("%s","Non-periodic boundary condition in X even though AC_periodic_grid.x is true!!\n"
			    "To skip this check set AC_allow_non_periodic_bcs_with_periodic_grid to true!\n"
				);
    	}
    	if(kernel == BOUNDCOND_PERIODIC && !acDeviceGetLocalConfig(acGridGetDevice())[AC_periodic_grid].y && boundary & BOUNDARY_Y
    	   && !acDeviceGetLocalConfig(acGridGetDevice())[AC_pole_periodic_y])
    	{
    	        fatal("%s","Periodic boundary condition in Y even though AC_periodic_grid.y is false!!\n");
    	}
    	if(kernel != BOUNDCOND_PERIODIC && acDeviceGetLocalConfig(acGridGetDevice())[AC_periodic_grid].y && boundary & BOUNDARY_Y)
    	{
    	        fatal("%s","Non-periodic boundary condition in Y even though AC_periodic_grid.y is true!!\n"
			    "To skip this check set AC_allow_non_periodic_bcs_with_periodic_grid to true!\n"
				);
    	}
    	if(kernel == BOUNDCOND_PERIODIC && !acDeviceGetLocalConfig(acGridGetDevice())[AC_periodic_grid].z && boundary & BOUNDARY_Z)
    	{
    	        fatal("%s","Periodic boundary condition in Z even though AC_periodic_grid.z is false!!\n");
    	}
    	if(kernel != BOUNDCOND_PERIODIC && acDeviceGetLocalConfig(acGridGetDevice())[AC_periodic_grid].z && boundary & BOUNDARY_Z)
    	{
    	        fatal("%s","Non-periodic boundary condition in Z even though AC_periodic_grid.z is true!!\n"
			    "To skip this check set AC_allow_non_periodic_bcs_with_periodic_grid to true!\n"
				);
    	}
    }
    return task_def;
}

AcTaskDefinition
acBoundaryConditionWithBounds(const AcBoundary boundary, const AcKernel kernel, const Field fields_in[], const size_t num_fields_in, const Field fields_out[], const size_t num_fields_out, const Volume start, const Volume end, const facet_class_range halo_types[], const int3 id, const std::function<void(ParamLoadingInfo)> load_func)
{
	AcTaskDefinition task_def = acBoundaryCondition(boundary,kernel,fields_in,num_fields_in,fields_out,num_fields_out,load_func);
        task_def.start = start;
        task_def.end   = end;
	task_def.halo_types = ptr_copy(halo_types,num_fields_out);
    	task_def.id = id;
        task_def.given_launch_bounds = (end.x-start.x > 0) && (end.y - start.y > 0)  && (end.z - start.z > 0);
	return task_def;
}
static size_t
get_compute_output_position(const int id, const size_t start, const size_t ghost, const size_t nn, const bool boundary_included)
{
	int res = id == -1  ? (boundary_included ? start-ghost : start) : 
		id == 1  ? (boundary_included ? nn+start: nn+start-ghost) : 
		(boundary_included ? start: start+ghost);
	return as_size_t(res);
}

static size_t
get_compute_output_dim(const int id, const size_t ghost, const size_t nn, const bool boundary_included)
{
	int res = id == 0 ? 
		 (boundary_included ? nn : nn - ghost*2) : 
		 ghost;
	return as_size_t(res);
}
static size_t
get_exchange_output_pos(const int id, const size_t start, const size_t ghost, const size_t nn, const bool bottom_included, const bool shift_down, const bool shift_up)
{
	    if(bottom_included && id != 0) fatal("Bottom included but id was: %d\n",id);
	    if(bottom_included) return 0;
      	    size_t res = id == -1  ? as_size_t((int)start-(int)ghost) : id == 1 ? start+nn : start;
	    if(shift_down) res = res - ghost;
	    if(shift_up)   res = res + nn;
	    if(res >= nn+2*NGHOST)
	    {
		    fatal("Out of bounds: res=%zu,nn=%zu,ghost=%zu,start=%zu,shift_down=%d,shift_up=%d\n",res,nn,ghost,start,shift_down,shift_up);
	    }
	    return res;
}
static size_t
get_exchange_input_pos(const int id, const size_t start, const size_t ghost, const size_t nn, const bool bottom_included, const bool shift_down, const bool shift_up)
{
	const auto output_pos = get_exchange_output_pos(id,start,ghost,nn,bottom_included,shift_down,shift_up);
	size_t res = id == -1 ? output_pos + ghost : id == 1 ? output_pos - ghost : output_pos;
	return res;
}
static size_t
get_exchange_output_dim(const int id, const size_t ghost, const size_t nn, const bool bottom_included, const bool top_included, const bool shift_down, const bool shift_up, const AcRedBlackState red_black_state)
{
	if(shift_down || shift_up) return ghost;
	if(bottom_included && id != 0) fatal("Bottom included but id was: %d\n",id);
	if(top_included && id != 0) fatal("Top included but id was: %d\n",id);
	size_t res = id == 0 ? nn : ghost;
	if(bottom_included) res += ghost;
	if(top_included)    res += ghost;
    	if(red_black_state != AC_RED_BLACK_STATE_NONE)
    	{
		res = ceil_div(res,(size_t)2);
    	}
	return res;
}

static Volume
get_compute_output_position(int3 id, Volume start, Volume ghosts, Volume nn, AcBoundary computes_on_boundary, const int max_facet_class)
{
      Volume res = (Volume){
	    get_compute_output_position(id.x,start.x,ghosts.x,nn.x,computes_on_boundary & BOUNDARY_X),
	    get_compute_output_position(id.y,start.y,ghosts.y,nn.y,computes_on_boundary & BOUNDARY_Y),
	    get_compute_output_position(id.z,start.z,ghosts.z,nn.z,computes_on_boundary & BOUNDARY_Z)
      };
      const int facet_class = std::abs(id.x) + std::abs(id.y) + std::abs(id.z);
      if(max_facet_class == 2 && facet_class == 2 && id.x == 0)
      {
	      res.x -= ghosts.x;
      }
      else if(max_facet_class == 1 && facet_class == 1 && id.y != 0)
      {
	      res.x -= ghosts.x;
	      res.z -= ghosts.z;
      }
      else if(max_facet_class == 1 && facet_class == 1 && id.z != 0)
      {
	      res.x -= ghosts.x;
      }
      else if(max_facet_class == 0 && facet_class == 0)
      {
	      res.x -= ghosts.x;
	      res.y -= ghosts.y;
	      res.z -= ghosts.z;
      }
      return res;
}
static Volume
get_compute_output_dim(int3 id, Volume ghosts, Volume nn, AcBoundary computes_on_boundary, const int max_facet_class)
{
      const int facet_class = std::abs(id.x) + std::abs(id.y) + std::abs(id.z);
      Volume res = (Volume)
      {
	      get_compute_output_dim(id.x,ghosts.x,nn.x,(max_facet_class == 0 && facet_class == 0) || computes_on_boundary & BOUNDARY_X),
	      get_compute_output_dim(id.y,ghosts.y,nn.y,(max_facet_class == 0 && facet_class == 0) || computes_on_boundary & BOUNDARY_Y),
	      get_compute_output_dim(id.z,ghosts.z,nn.z,(max_facet_class == 0 && facet_class == 0) || computes_on_boundary & BOUNDARY_Z)
      };
      if(max_facet_class == 2 && facet_class == 2 && id.x == 0)
      {
	      res.x += 2*ghosts.x;
      }
      else if(max_facet_class == 1 && facet_class == 1 && id.y != 0)
      {
	      res.x += 2*ghosts.x;
	      res.z += 2*ghosts.z;
      }
      else if(max_facet_class == 1 && facet_class == 1 && id.z != 0)
      {
	      res.x += 2*ghosts.x;
      }
      else if(max_facet_class == 0 && facet_class == 0)
      {
             if(computes_on_boundary & BOUNDARY_X) res.x += 2*ghosts.x;
             if(computes_on_boundary & BOUNDARY_Y) res.y += 2*ghosts.y;
             if(computes_on_boundary & BOUNDARY_Z) res.z += 2*ghosts.z;
      }
      if((computes_on_boundary & BOUNDARY_X) == 0)
      {
	      ERRCHK_ALWAYS(res.x <= nn.x);
      }
      if((computes_on_boundary & BOUNDARY_Y) == 0)
      {
	      ERRCHK_ALWAYS(res.y <= nn.y);
      }
      if((computes_on_boundary & BOUNDARY_Z) == 0)
      {
	      ERRCHK_ALWAYS(res.z <= nn.z);
      }
      return res;
}

static Volume
get_compute_input_position(const int3 id, const Volume start, const Volume ghost, const Volume nn, const AcBoundary boundary_included, const AcBoundary depends_on_boundary, const int max_facet_class)
{
	//TP: the capping by zero is if one wants to compute a pointwise kernel on the halo based on the normal dependency rules the
	//    the input region is still one NGHOST radius surrounding the computation radius even if no stencils are used (this is needed to make multikernel launches safe
	//    i.e. kernel B accessess stencil neighbours so kernel C can not update its own point since its out can be the in of kernel B):
	//    The capping is unsafe if the user would try to use e.g. derx while including the halos but there is a separate safety check for that later
	//
	const auto output_position = get_compute_output_position(id,start,ghost,nn,boundary_included,max_facet_class);
	Volume res = output_position;
	if(depends_on_boundary & BOUNDARY_X) 
	{
		res.x = as_size_t(max((int)res.x - (int)ghost.x,0));
	}
	if(depends_on_boundary & BOUNDARY_Y) 
	{
		res.y = as_size_t(max((int)res.y - (int)ghost.y,0));
	}
	if(depends_on_boundary & BOUNDARY_Z) 
	{
		res.z = as_size_t(max((int)res.z - (int)ghost.z,0));
	}
	return res;
}

static Volume
get_compute_input_dim(const int3 id, const Volume ghost, const Volume nn, const AcBoundary boundary_included, const AcBoundary depends_on_boundary, const int max_facet_class)
{
	auto res = get_compute_output_dim(id,ghost,nn,boundary_included,max_facet_class);
	if(depends_on_boundary & BOUNDARY_X) 
	{
		res.x += 2*ghost.x;
	}
	if(depends_on_boundary & BOUNDARY_Y) 
	{
		res.y += 2*ghost.y;
	}
	if(depends_on_boundary & BOUNDARY_Z) 
	{
		res.z += 2*ghost.z;
	}
	return res;
}

Region::Region(RegionFamily family_, int tag_, const AcBoundary depends_on_boundary, const AcBoundary boundary_included, Volume start, Volume nn, const Volume ghosts, const RegionMemoryInputParams mem_, const int max_comp_facet_class, const AcRedBlackState red_black_state)
    : family(family_), tag(tag_) 
{
    halo = ghosts;
    comp_dims = nn;
    memory.profiles = {mem_.profiles, mem_.profiles + mem_.num_profiles};
    memory.reduce_outputs  = {mem_.reduce_outputs , mem_.reduce_outputs  + mem_.num_reduce_outputs};
    memory.fields = {};
    switch (family) {
    	case RegionFamily::Exchange_output: //Fallthrough
    	case RegionFamily::Exchange_input : {
    	    ERRCHK_ALWAYS(ghosts.x <= start.x);
    	    ERRCHK_ALWAYS(ghosts.y <= start.y);
    	    ERRCHK_ALWAYS(ghosts.z <= start.z);
	    for(auto& field : mem_.fields)
	    	if(vtxbuf_is_communicated[field]) memory.fields.push_back(field);
	    break;
	}
	default:
	    for(auto& field : mem_.fields)
		memory.fields.push_back(field);
	break;
      }
      id = tag_to_id(tag);
      // facet class 0 = inner core
      // facet class 1 = face
      // facet class 2 = edge
      // facet class 3 = corner
      facet_class = tag_to_facet_class(tag);
      ERRCHK_ALWAYS(facet_class <= 3);
      
      switch (family) {
      case RegionFamily::Compute_output: {
      const AcBoundary computes_on_boundary = boundary_included;
      // clang-format off
      position = get_compute_output_position(id,start,ghosts,nn,computes_on_boundary,max_comp_facet_class);
      // clang-format on
      dims = get_compute_output_dim(id,ghosts,nn,computes_on_boundary,max_comp_facet_class);
      if(dims.x == 0 || dims.y == 0 || dims.z == 0)
      {
	      fprintf(stderr,"Incorrect region dims: %zu,%zu,%zu\n",dims.x,dims.y,dims.z);
	      fprintf(stderr,"Region id: %d,%d,%d\n",id.x,id.y,id.z);
	      ERRCHK_ALWAYS(dims.x != 0 && dims.y != 0 && dims.z != 0);
      }
      break;
      }
      case RegionFamily::Compute_input: {
      const AcBoundary computes_on_boundary = boundary_included;
      // clang-format off
      position = get_compute_input_position(id,start,ghosts,nn,computes_on_boundary,depends_on_boundary,max_comp_facet_class);
      // clang-format on
      dims = get_compute_input_dim(id,ghosts,nn,computes_on_boundary,depends_on_boundary,max_comp_facet_class);

      if(dims.x == 0 || dims.y == 0 || dims.z == 0)
      {
	      fprintf(stderr,"Incorrect region dims: %zu,%zu,%zu\n",dims.x,dims.y,dims.z);
	      fprintf(stderr,"Id: %d,%d,%d\n",id.x,id.y,id.z);
	      fprintf(stderr,"Ghosts: %zu,%zu,%zu\n",ghosts.x,ghosts.y,ghosts.z);
	      ERRCHK_ALWAYS(dims.x != 0 && dims.y != 0 && dims.z != 0);
      }
      break;
      }
      case RegionFamily::Exchange_output: {
      // clang-format off
      position = {
	    get_exchange_output_pos(id.x,start.x,ghosts.x,nn.x,boundary_included & BOUNDARY_X_BOT,depends_on_boundary & BOUNDARY_X_BOT, depends_on_boundary & BOUNDARY_X_TOP),
	    get_exchange_output_pos(id.y,start.y,ghosts.y,nn.y,boundary_included & BOUNDARY_Y_BOT,depends_on_boundary & BOUNDARY_Y_BOT, depends_on_boundary & BOUNDARY_Y_TOP),
	    get_exchange_output_pos(id.z,start.z,ghosts.z,nn.z,boundary_included & BOUNDARY_Z_BOT,depends_on_boundary & BOUNDARY_Z_BOT, depends_on_boundary & BOUNDARY_Z_TOP),
      };
      // clang-format on
      dims = {
	      get_exchange_output_dim(id.x,ghosts.x,nn.x, boundary_included & BOUNDARY_X_BOT,boundary_included & BOUNDARY_X_TOP, depends_on_boundary & BOUNDARY_X_BOT, depends_on_boundary & BOUNDARY_X_TOP, red_black_state),
	      get_exchange_output_dim(id.y,ghosts.y,nn.y, boundary_included & BOUNDARY_Y_BOT,boundary_included & BOUNDARY_Y_TOP, depends_on_boundary & BOUNDARY_Y_BOT, depends_on_boundary & BOUNDARY_Y_TOP, red_black_state),
	      get_exchange_output_dim(id.z,ghosts.z,nn.z, boundary_included & BOUNDARY_Z_BOT,boundary_included & BOUNDARY_Z_TOP, depends_on_boundary & BOUNDARY_Z_BOT, depends_on_boundary & BOUNDARY_Z_TOP, red_black_state),
      	    };
      break;
      }
      case RegionFamily::Exchange_input: {
      position = {
	    get_exchange_input_pos(id.x,start.x,ghosts.x,nn.x,boundary_included & BOUNDARY_X_BOT, depends_on_boundary & BOUNDARY_X_BOT, depends_on_boundary & BOUNDARY_X_TOP),
	    get_exchange_input_pos(id.y,start.y,ghosts.y,nn.y,boundary_included & BOUNDARY_Y_BOT, depends_on_boundary & BOUNDARY_Y_BOT, depends_on_boundary & BOUNDARY_Y_TOP),
	    get_exchange_input_pos(id.z,start.z,ghosts.z,nn.z,boundary_included & BOUNDARY_Z_BOT, depends_on_boundary & BOUNDARY_Z_BOT, depends_on_boundary & BOUNDARY_Z_TOP),
      };
      //TP: input and output have same dims
      dims = {
	      get_exchange_output_dim(id.x,ghosts.x,nn.x, boundary_included & BOUNDARY_X_BOT,boundary_included & BOUNDARY_X_TOP,depends_on_boundary & BOUNDARY_X_BOT, depends_on_boundary & BOUNDARY_X_TOP, red_black_state),
	      get_exchange_output_dim(id.y,ghosts.y,nn.y, boundary_included & BOUNDARY_Y_BOT,boundary_included & BOUNDARY_Y_TOP,depends_on_boundary & BOUNDARY_Y_BOT, depends_on_boundary & BOUNDARY_Y_TOP, red_black_state),
	      get_exchange_output_dim(id.z,ghosts.z,nn.z, boundary_included & BOUNDARY_Z_BOT,boundary_included & BOUNDARY_Z_TOP,depends_on_boundary & BOUNDARY_Z_BOT, depends_on_boundary & BOUNDARY_Z_TOP, red_black_state),
      	    };
      break;
      }
      default: {
      ERROR("Unknown region family.");
      }
      }
      volume = dims.x * dims.y * dims.z;
}
      
      Region::Region(RegionFamily family_, int3 id_, Volume position_, Volume nn, Volume halos, const RegionMemoryInputParams mem_)
      : Region{family_, id_to_tag(id_), BOUNDARY_XYZ, BOUNDARY_NONE, position_, nn, halos,mem_,3, AC_RED_BLACK_STATE_NONE}
      {
      ERRCHK_ALWAYS(id_.x == id.x && id_.y == id.y && id_.z == id.z);
      }
      
      Region::Region(Volume position_, Volume dims_, Volume comp_dims_, Volume halos_, int tag_, const RegionMemory mem_, RegionFamily family_)
      : position(position_), dims(dims_), comp_dims(comp_dims_), halo(halos_), family(family_), tag(tag_)
      {
      std::vector<Field> fields{};
      switch (family) {
      case RegionFamily::Exchange_output: {} //Fallthrough
      case RegionFamily::Exchange_input : {
      	for(auto& field : mem_.fields)
      	    	if(vtxbuf_is_communicated[field]) fields.push_back(field);
      	break;
      }
      default:
      	for(auto& field : mem_.fields)
      		fields.push_back(field);
      	break;
      
      }
      id          = tag_to_id(tag);
      facet_class = (id.x == 0 ? 0 : 1) + (id.y == 0 ? 0 : 1) + (id.z == 0 ? 0 : 1);
      volume = dims.x*dims.y*dims.z;
      memory.fields = fields;
      memory.profiles = mem_.profiles;
      memory.reduce_outputs  = mem_.reduce_outputs;
      }



Region
Region::translate(int3 translation)
{
return Region(to_volume(this->position + translation), this->dims, this->comp_dims, this->halo, this->tag, this->memory,this->family);
}


bool
Region::overlaps(const Region* other) const
{

	const AcBool3 gem_overlaps = this->geometry_overlaps(other);
	const bool vtxbuffers_overlap = (gem_overlaps.x && gem_overlaps.y && gem_overlaps.z) && this->fields_overlap(other);


	bool reduce_outputs_overlap = false;
	for(auto output_1: this->memory.reduce_outputs)
		for(auto output_2: other->memory.reduce_outputs)
			reduce_outputs_overlap |= output_1.variable == output_2.variable;
	return vtxbuffers_overlap || reduce_outputs_overlap;
}
AcBool3
Region::geometry_overlaps(const Region* other) const
{
    //TP: We are conservative in cases where the computational dimensions differ since then normal geometry overlap rule do not really make sense.
    //    So if the dims differ we say the geometry always overlaps
    if(this->comp_dims != other->comp_dims) return (AcBool3){true,true,true};
    return 
    (AcBool3){
	   (this->position.x < other->position.x + other->dims.x) &&
           (other->position.x < this->position.x + this->dims.x),

           (this->position.y < other->position.y + other->dims.y) &&
           (other->position.y < this->position.y + this->dims.y),

           (this->position.z < other->position.z + other->dims.z) &&
           (other->position.z < this->position.z + this->dims.z)
    };
}
bool
Task::swaps_overlap(const Task* other)
{
	bool overlap = false;
	for(bool swap_1 : this->swap_offset)
		for(bool swap_2 : other->swap_offset)
			overlap |= (swap_1 == swap_2);
	return overlap;
}

bool
Region::fields_overlap(const Region* other) const
{
    for(auto field_1 : this->memory.fields)
	    for(auto field_2 : other->memory.fields)
		    if(field_1 == field_2) return true;
    return false;
}

AcBoundary
Region::boundary(uint3_64 decomp, int pid, AcProcMappingStrategy proc_mapping_strategy)
{
    int3 pid3d = getPid3D(pid, decomp, proc_mapping_strategy);
    return boundary(decomp, pid3d, id);
}

bool
Region::is_on_boundary(uint3_64 decomp, int pid, AcBoundary boundary, AcProcMappingStrategy proc_mapping_strategy)
{
    int3 pid3d = getPid3D(pid, decomp, proc_mapping_strategy);
    return is_on_boundary(decomp, pid3d, id, boundary);
}
// Static functions
int
Region::id_to_tag(int3 id)
{
    return ((3 + id.x) % 3) * 9 + ((3 + id.y) % 3) * 3 + (3 + id.z) % 3; }

int3
Region::tag_to_id(int _tag)
{
    int3 _id = (int3){(_tag) / 9, ((_tag) % 9) / 3, (_tag) % 3};
    _id.x    = _id.x == 2 ? -1 : _id.x;
    _id.y    = _id.y == 2 ? -1 : _id.y;
    _id.z    = _id.z == 2 ? -1 : _id.z;
    ERRCHK_ALWAYS(id_to_tag(_id) == _tag);
    return _id;
}

int
Region::tag_to_facet_class(int _tag)
{
	const int3 id = Region::tag_to_id(_tag);
	const int res = (id.x == 0 ? 0 : 1) + (id.y == 0 ? 0 : 1) + (id.z == 0 ? 0 : 1);
	ERRCHK_ALWAYS(res <= 3);
	return res;
}

AcBoundary
Region::boundary(uint3_64 decomp, int pid, int tag, AcProcMappingStrategy proc_mapping_strategy)
{
    int3 pid3d = getPid3D(pid, decomp, proc_mapping_strategy);
    int3 id    = tag_to_id(tag);
    return boundary(decomp, pid3d, id);
}

AcBoundary
Region::boundary(uint3_64 decomp, int3 pid3d, int3 id)
{
    int3 neighbor = pid3d + id;
    return (AcBoundary)((neighbor.x == -1 ? BOUNDARY_X_BOT : 0) |
                        (neighbor.x == (int)decomp.x ? BOUNDARY_X_TOP : 0) |
                        (neighbor.y == -1 ? BOUNDARY_Y_BOT : 0) |
                        (neighbor.y == (int)decomp.y ? BOUNDARY_Y_TOP : 0) |
                        (neighbor.z == -1 ? BOUNDARY_Z_BOT : 0) |
                        (neighbor.z == (int)decomp.z ? BOUNDARY_Z_TOP : 0));
}

bool
Region::is_on_boundary(uint3_64 decomp, int pid, int tag, AcBoundary boundary, AcProcMappingStrategy proc_mapping_strategy)
{
    int3 pid3d     = getPid3D(pid, decomp, proc_mapping_strategy);
    int3 region_id = tag_to_id(tag);
    return is_on_boundary(decomp, pid3d, region_id, boundary);
}

bool
Region::is_on_boundary(uint3_64 decomp, int3 pid3d, int3 id, AcBoundary boundary)
{
    AcBoundary b = Region::boundary(decomp, pid3d, id);
    return b & boundary ? true : false;
}

/* Task interface */
Task::Task(int order_, std::vector<Region> input_regions_, Region output_region_, AcTaskDefinition op,
           Device device_, std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_)
    : device(device_), vba(acDeviceGetVBA(device)), swap_offset(swap_offset_), state(wait_state), dep_cntr(), loop_cntr(),
      order(order_), active(true), boundary(BOUNDARY_NONE), input_regions(input_regions_),
      output_region(output_region_),
      launch_region(output_region_),
      input_parameters(op.parameters, op.parameters + op.num_parameters)
{
    MPI_Comm_rank(acGridMPIComm(), &rank);
}

void
Task::registerDependent(std::shared_ptr<Task> t, size_t offset)
{
    dependents.emplace_back(t, offset);
    t->registerPrerequisite(offset);
}

void
Task::registerPrerequisite(size_t offset)
{
    // Ensure targets exist
    if (offset >= dep_cntr.targets.size()) {
        size_t initial_val = dep_cntr.targets.empty() ? 0 : dep_cntr.targets.back();
        dep_cntr.targets.resize(offset + 1, initial_val);
    }
    for (; offset < dep_cntr.targets.size(); offset++) {
        dep_cntr.targets[offset]++;
    }
}

bool
Task::isPrerequisiteTo(std::shared_ptr<Task> other)
{
    for (auto dep : dependents) {
        if (dep.first.lock() == other) {
            return true;
        }
    }
    return false;
}

bool
Task::isComputeTask()      { return false;}

bool
Task::isHaloExchangeTask() { return false;}


void
Task::setIterationParams(size_t begin, size_t end)
{
    loop_cntr.i   = begin;
    loop_cntr.end = end;

    // Reset dependency counter, and ensure it has enough space
    dep_cntr.counts.resize(0);
    dep_cntr.counts.resize(end, 0);
}

bool
Task::isFinished()
{
    return loop_cntr.i == loop_cntr.end;
}

void
Task::update(std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> vtxbuf_swaps, const TraceFile* trace_file)
{
    if (isFinished())
        return;

    bool ready;
    if (state == wait_state) {
        // dep_cntr.targets contains a rising series of targets e.g. {5,10}. The reason that earlier
        // iterations of a task might have fewer prerequisites in the task graph because the
        // prerequisites would have been satisfied by work that was performed before the beginning
        // of the task graph execution.
        //
        // Therefore, in the example, dep_cntr.targets = {5,10}:
        // if the loop counter is 0 or 1, we choose targets[0] (5) and targets[1] (10) respecively
        // if the loop counter is greater than that (e.g. 3) we select the final target count (10).

        if (dep_cntr.targets.size() == 0) {
            ready = true;
        }
        else if (loop_cntr.i >= dep_cntr.targets.size()) {
            ready = (dep_cntr.counts[loop_cntr.i] == dep_cntr.targets.back());
        }
        else {
            ready = (dep_cntr.counts[loop_cntr.i] == dep_cntr.targets[loop_cntr.i]);
        }
    }
    else {
        ready = test();
    }

    if (ready) {
        advance(trace_file);
        if (state == wait_state) {
            swapVBA(vtxbuf_swaps);
            notifyDependents();
            loop_cntr.i++;
        }
    }
}

void
Task::notifyDependents()
{
    for (auto& dep : dependents) {
        std::shared_ptr<Task> dependent = dep.first.lock();
        dependent->satisfyDependency(loop_cntr.i + dep.second);
    }
}

void
Task::satisfyDependency(size_t iteration)
{
    if (iteration < loop_cntr.end) {
        dep_cntr.counts[iteration]++;
    }
}
static void
set_device(const Device device)
{
    acSetDevice(acDeviceGetId(device));
}

void
Task::syncVBA()
{
    set_device(device);
    const auto device_vba = acDeviceGetVBA(device);
    for (int i = 0; i < NUM_VTXBUF_HANDLES; ++i) {
        if (swap_offset[i]) {
            vba.on_device.in[i]  = device_vba.on_device.out[i];
            vba.on_device.out[i] = device_vba.on_device.in[i];
        }
        else {
            vba.on_device.in[i]  = device_vba.on_device.in[i];
            vba.on_device.out[i] = device_vba.on_device.out[i];
        }
    }
    for (int i = 0; i < NUM_PROFILES; ++i) {
        if (swap_offset[i+NUM_VTXBUF_HANDLES]) {
            vba.on_device.profiles.in[i]  = device_vba.on_device.profiles.out[i];
            vba.on_device.profiles.out[i] = device_vba.on_device.profiles.in[i];
        }
        else {
            vba.on_device.profiles.in[i]  = device_vba.on_device.profiles.in[i];
            vba.on_device.profiles.out[i] = device_vba.on_device.profiles.out[i];
        }
    }
}

void
Task::swapVBA(std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> device_swaps)
{
    for (int i = 0; i < NUM_VTXBUF_HANDLES; ++i) {

        if (device_swaps[i]) {
            void* tmp = vba.on_device.in[i];
            vba.on_device.in[i]   = vba.on_device.out[i];
            vba.on_device.out[i]  = tmp;
        }
    }
    for(int i = 0; i < NUM_PROFILES; ++i)
    {
	    if(device_swaps[i+NUM_VTXBUF_HANDLES])
	    {
            	AcReal* tmp = vba.on_device.profiles.in[i];
            	vba.on_device.profiles.in[i]   = vba.on_device.profiles.out[i];
            	vba.on_device.profiles.out[i]  = tmp;
	    }
    }
}

bool
Task::poll_stream()
{
    cudaError_t err = acStreamQuery(stream);
    if (err == cudaSuccess) {
        return true;
    }
    if (err == cudaErrorNotReady) {
        return false;
    }
    fprintf(stderr,
            "CUDA error in task %s while polling CUDA stream"
            " (probably occured in the CUDA kernel):\n\t%s\n",
            name.c_str(), acGetErrorString(err));
    fflush(stderr);
    exit(EXIT_FAILURE);
    return false;
}

static Volume
get_min_nn()
{
	return acGetMinNN(acDeviceGetLocalConfig(acGridGetDevice()));
}

static Volume
get_local_nn()
{
	return acGetLocalNN(acDeviceGetLocalConfig(acGridGetDevice()));
}
static Volume
get_grid_nn()
{
	return acGetGridNN(acDeviceGetLocalConfig(acGridGetDevice()));
}

typedef struct TaskGraphBuildScope
{
	size_t high_priority_streams_in_use{};
	size_t low_priority_streams_in_use{};
	std::vector<bool> buffer_taken{};
} TaskGraphBuildScope;

static struct
{
	std::vector<cudaStream_t> high_priority_streams;
	std::vector<cudaStream_t> low_priority_streams;
	std::vector<std::unique_ptr<PooledBuffer>> buffers;
	// The task graphs currently being built. A stack in case a build ever triggers another build
	std::vector<TaskGraphBuildScope> building;
} taskgraph_resources;

void
taskgraph_resources_begin_graph()
{
	taskgraph_resources.building.push_back({});
}

void
taskgraph_resources_end_graph()
{
	ERRCHK_ALWAYS(!taskgraph_resources.building.empty());
	taskgraph_resources.building.pop_back();
}
static cudaStream_t
create_stream(Device device, const bool high_priority)
{
  cudaStream_t stream;
  set_device(device);
  int low_prio, high_prio;
  acDeviceGetStreamPriorityRange(&low_prio, &high_prio);
  acStreamCreateWithPriority(&stream, cudaStreamNonBlocking, high_priority ? high_prio : low_prio);
  return stream;
}

cudaStream_t
acquire_stream(Device device, const bool high_priority)
{
	//TP: using only the default stream saves memory which is useful on
	//    low-level hardware test environments
        if(ac_get_info()[AC_only_default_stream_for_taskgraphs])
	{
		return cudaStream_t(0);
	}
	auto& pool = taskgraph_resources;
	ERRCHK_ALWAYS(!pool.building.empty());
	auto& scope   = pool.building.back();
	auto& streams = high_priority ? pool.high_priority_streams        : pool.low_priority_streams;
	auto& in_use  = high_priority ? scope.high_priority_streams_in_use : scope.low_priority_streams_in_use;
	if(in_use == streams.size())
	{
		streams.push_back(create_stream(device,high_priority));
	}
	return streams[in_use++];
}

static void
release_from_previous_user(PooledBuffer* buffer)
{
	if(buffer->user == NULL) return;
	auto& requests = buffer->user->requests;
	if(!mpi_finalized()) MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
	buffer->user = NULL;
}

// Returns the smallest pooled buffer that fits and is not yet used by the task graph being built.
// If there is none, a new buffer is added to the pool: existing buffers are never reallocated (see PooledBuffer).
static PooledBuffer*
acquire_buffer(const size_t bytes, const bool pinned)
{
	auto& pool = taskgraph_resources;
	ERRCHK_ALWAYS(!pool.building.empty());
	auto& taken = pool.building.back().buffer_taken;
	taken.resize(pool.buffers.size(),false);

	int best = -1;
	for(size_t i = 0; i < pool.buffers.size(); ++i)
	{
		const PooledBuffer& candidate = *pool.buffers[i];
		const bool fits = candidate.bytes >= bytes && (!pinned || candidate.data_pinned != NULL);
		if(taken[i] || !fits) continue;
		if(best == -1 || candidate.bytes < pool.buffers[best]->bytes) best = i;
	}
	if(best == -1)
	{
		auto buffer = std::make_unique<PooledBuffer>();
		ERRCHK_CUDA_ALWAYS(acMalloc((void**)&buffer->data, bytes));
		if(pinned) ERRCHK_CUDA_ALWAYS(acMallocHost((void**)&buffer->data_pinned, bytes));
		buffer->bytes = bytes;
		if(mpi_debug_enabled())
			fprintf(stderr,"[AC_DEBUG_MPI %d] pooled message buffer %zu: [%p,%p) %zu bytes\n",ac_pid(),pool.buffers.size(),
				(void*)buffer->data,(void*)(buffer->data+bytes),bytes);
		pool.buffers.push_back(std::move(buffer));
		taken.push_back(false);
		best = pool.buffers.size()-1;
	}
	taken[best] = true;
	return pool.buffers[best].get();
}

void
taskgraph_resources_release()
{
	auto& pool = taskgraph_resources;
	ERRCHK_ALWAYS(pool.building.empty());
	//TP: the buffer structs are kept since messages of still existing task graphs point to them
	for(auto& buffer : pool.buffers)
	{
		release_from_previous_user(buffer.get());
		if(buffer->data)        acFree(buffer->data);
		if(buffer->data_pinned) acFreeHost(buffer->data_pinned);
		buffer->data         = NULL;
		buffer->data_pinned  = NULL;
		buffer->bytes        = 0;
	}
	for(auto* streams : {&pool.high_priority_streams, &pool.low_priority_streams})
	{
		for(auto& stream : *streams)
		{
			acStreamDestroy(stream);
		}
		streams->clear();
	}
}


/* Computation */
ComputeTask::ComputeTask(AcTaskDefinition op, int order_, int region_tag, Volume start, Volume dims, Device device_,
                         std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
			 const std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries, const int max_facet_class
			 )
    : Task(order_,
           {Region(RegionFamily::Compute_input, region_tag,  get_kernel_depends_on_boundaries(acGridGetLocalMeshInfo(), fields_already_depend_on_boundaries,op.analysis_info), op.computes_on_halos, start, dims, op.halo_sizes, {std::vector<Field>(op.fields_in, op.fields_in + op.num_fields_in)  ,op.profiles_in, op.num_profiles_in,op.outputs_in,   op.num_outputs_in},max_facet_class, op.red_black_state)},
           Region(RegionFamily::Compute_output, region_tag, get_kernel_depends_on_boundaries(acGridGetLocalMeshInfo(), fields_already_depend_on_boundaries,op.analysis_info), op.computes_on_halos, start,dims,  op.halo_sizes, {std::vector<Field>(op.fields_out, op.fields_out + op.num_fields_out),
		   merge_ptrs(op.profiles_reduce_out,op.profiles_write_out,op.num_profiles_reduce_out,op.num_profiles_write_out).data(),
		   op.num_profiles_reduce_out + op.num_profiles_write_out,
		   op.outputs_out, op.num_outputs_out},max_facet_class,op.red_black_state),
           op, device_, swap_offset_)
{
    stream = acquire_stream(device, output_region.facet_class != 0);
    auto& input_region = input_regions[0];
    const auto dimension_inactive = ac_get_info()[AC_dimension_inactive];
    if(kernel_only_writes_profile(PROFILE_X,op.analysis_info))
    {
	output_region.dims.y = 1;	
	output_region.dims.z = 1;	
    }

    else if(kernel_only_writes_profile(PROFILE_Y,op.analysis_info))
    {
	output_region.dims.x = 1;	
	output_region.dims.z = 1;	
    }

    else if(kernel_only_writes_profile(PROFILE_Z,op.analysis_info))
    {
	output_region.dims.x = 1;	
	output_region.dims.y = 1;	
    }

    else if(max_facet_class == 3)
    {
	const AcBoundary bc_dependencies = get_kernel_depends_on_boundaries(acGridGetLocalMeshInfo(),fields_already_depend_on_boundaries,op.analysis_info);
	if(!(bc_dependencies & BOUNDARY_X) && !(op.computes_on_halos & BOUNDARY_X) && !dimension_inactive.x)
	{
            output_region.dims.x += 2*NGHOST;
            input_region.dims.x  += 2*NGHOST;

            output_region.position.x -= NGHOST;
            input_region.position.x  -= NGHOST;
	}
	if(!(bc_dependencies & BOUNDARY_Y) && !(op.computes_on_halos & BOUNDARY_Y) && !dimension_inactive.y)
	{
            output_region.dims.y += 2*NGHOST;
            input_region.dims.y  += 2*NGHOST;

            output_region.position.y -= NGHOST;
            input_region.position.y  -= NGHOST;
	}

	if(!(bc_dependencies & BOUNDARY_Z) && !(op.computes_on_halos & BOUNDARY_Z) && !dimension_inactive.z)
	{
            output_region.dims.z += 2*NGHOST;
            input_region.dims.z  += 2*NGHOST;

            output_region.position.z -= NGHOST;
            input_region.position.z  -= NGHOST;
	}
    }

    const auto [left_radius,right_radius] = get_kernel_radius(acGridGetLocalMeshInfo(),op.analysis_info);
    bool in_bounds    =    (int)output_region.position.x-(int)left_radius.x >= 0
    			|| (int)output_region.position.y-(int)left_radius.y >= 0
    			|| (int)output_region.position.z-(int)left_radius.z >= 0

    			|| output_region.position.x+output_region.dims.x + right_radius.x <= input_region.position.x + input_region.dims.x
    			|| output_region.position.y+output_region.dims.y + right_radius.y <= input_region.position.y + input_region.dims.y
    			|| output_region.position.z+output_region.dims.z + right_radius.z <= input_region.position.z + input_region.dims.z
    			;
    if(!in_bounds)
    {
	    fprintf(stderr,"Out of bounds ComputeTask for %s!\n",kernel_names[op.kernel_enum]);
	    ERRCHK_ALWAYS(in_bounds);
    }
    syncVBA();

    // compute_func = compute_func_;

    params = KernelParameters{op.kernel_enum, stream, 0, output_region.position,
                              output_region.position + output_region.dims, op.load_kernel_params_func};
    ERRCHK_ALWAYS((int)output_region.position.x >= 0);
    ERRCHK_ALWAYS((int)output_region.position.y >= 0);
    ERRCHK_ALWAYS((int)output_region.position.z >= 0);
    name   = "Compute " + std::to_string(order_) + ".(" + std::to_string(output_region.id.x) + "," +
           std::to_string(output_region.id.y) + "," + std::to_string(output_region.id.z) + ")";
    task_type = TASKTYPE_COMPUTE;
}

ComputeTask::ComputeTask(AcTaskDefinition op, int order_, std::vector<Region> input_regions_, Region output_region_, Device device_,std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
	        std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries
		)
    : Task(order_,
	   input_regions_,
           output_region_,
           op, device_, swap_offset_)
{
    // stream = device->streams[STREAM_DEFAULT + region_tag];
    (void)fields_already_depend_on_boundaries;
    stream = acquire_stream(device, output_region.facet_class != 0);

    syncVBA();

    // compute_func = compute_func_;

    params = KernelParameters{op.kernel_enum, stream, 0, output_region.position,
                              output_region.position + output_region.dims,  op.load_kernel_params_func};
    name   = "Compute " + std::to_string(order_) + ".(" + std::to_string(output_region.id.x) + "," +
           std::to_string(output_region.id.y) + "," + std::to_string(output_region.id.z) + ")";
    task_type = TASKTYPE_COMPUTE;
}

ComputeTask::ComputeTask(AcTaskDefinition op, int order_, Region input_region_, Region output_region_, Device device_,std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
	        std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries
		)
    : Task(order_,
	   {input_region_},
           output_region_,
           op, device_, swap_offset_)
{
    // stream = device->streams[STREAM_DEFAULT + region_tag];
    (void)fields_already_depend_on_boundaries;
    stream = acquire_stream(device, output_region.facet_class != 0);

    syncVBA();

    // compute_func = compute_func_;

    params = KernelParameters{op.kernel_enum, stream, 0, output_region.position,
                              output_region.position + output_region.dims,  op.load_kernel_params_func};
    name   = "Compute " + std::to_string(order_) + ".(" + std::to_string(output_region.id.x) + "," +
           std::to_string(output_region.id.y) + "," + std::to_string(output_region.id.z) + ")";
    task_type = TASKTYPE_COMPUTE;
}

//Thickness of the boundary layer handled by a ray update: one point, but none along inactive dimensions (no ghost zone there)
static Volume
get_ray_layer_width()
{
       const Volume min_nn = get_min_nn();
       return (Volume){std::min(min_nn.x,(size_t)1),std::min(min_nn.y,(size_t)1),std::min(min_nn.z,(size_t)1)};
}

std::shared_ptr<ComputeTask>
ComputeTask::RayUpdate(AcTaskDefinition op, int order_, const int3 boundary_id,const int3 ray_direction, Device device_,std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_,
	        std::array<int,NUM_FIELDS>& fields_already_depend_on_boundaries)
{

    const auto get_input_region = [&](const int3 id)
    {
	return Region(RegionFamily::Exchange_output, Region::id_to_tag(id), BOUNDARY_NONE, BOUNDARY_NONE, get_min_nn(), get_local_nn(), get_ray_layer_width(), {std::vector<Field>(op.fields_out,op.fields_out + op.num_fields_out),op.profiles_reduce_out, op.num_profiles_reduce_out ,op.outputs_out, op.num_outputs_out},3,op.red_black_state);
    };

    const int ndir = abs(ray_direction.x) + abs(ray_direction.y) + abs(ray_direction.z);
    std::vector<Region> input_regions{};
    if(ndir == 1)
    {
	input_regions.push_back(get_input_region(-boundary_id));
    }
    if(ndir == 2)
    {
	const int3 incoming_boundary_id = boundary_id - ray_direction;	    
	input_regions.push_back(get_input_region(incoming_boundary_id));
	int3 corner_id = incoming_boundary_id;

	if(incoming_boundary_id.x == 0 && ray_direction.x != 0) corner_id.x -= ray_direction.x;
	if(incoming_boundary_id.y == 0 && ray_direction.y != 0) corner_id.y -= ray_direction.y;
	if(incoming_boundary_id.z == 0 && ray_direction.z != 0) corner_id.z -= ray_direction.z;

	input_regions.push_back(get_input_region(corner_id));

    }
    if(ndir == 3)
    {
	    const int3 r = (int3)
	    {
		    (boundary_id.x != 0) ? ray_direction.x : 0,
		    (boundary_id.y != 0) ? ray_direction.y : 0,
		    (boundary_id.z != 0) ? ray_direction.z : 0
	    };
	    const int3 incoming_boundary_id = boundary_id - ray_direction;	    
	    input_regions.push_back(get_input_region(incoming_boundary_id));
	    input_regions.push_back(get_input_region(incoming_boundary_id-r));
	    if(incoming_boundary_id.x != 0)
	    {
		    const int3 boundary = (int3){incoming_boundary_id.x,0,0};
	    	    input_regions.push_back(get_input_region(boundary));
	    	    input_regions.push_back(get_input_region(boundary-r));
	    }
	    if(incoming_boundary_id.y != 0)
	    {
		    const int3 boundary = (int3){0,incoming_boundary_id.y,0};
	    	    input_regions.push_back(get_input_region(boundary));
	    	    input_regions.push_back(get_input_region(boundary-r));
	    }
	    if(incoming_boundary_id.z != 0)
	    {
		    const int3 boundary = (int3){0,0,incoming_boundary_id.z};
	    	    input_regions.push_back(get_input_region(boundary));
	    	    input_regions.push_back(get_input_region(boundary-r));
	    }
    }

    auto output_region = Region(RegionFamily::Exchange_input, Region::id_to_tag(boundary_id), BOUNDARY_NONE, BOUNDARY_NONE, get_min_nn(), get_local_nn(), get_ray_layer_width(), {std::vector<Field>(op.fields_out,op.fields_out+op.num_fields_out),op.profiles_reduce_out, op.num_profiles_reduce_out ,op.outputs_out, op.num_outputs_out},3,op.red_black_state);
    //TP: avoid computing on corner points twice
    if(boundary_id.x != 0)
    {
            if(ray_direction.y == 1)
            {
        	output_region.dims.y -= 1;
            }
            if(ray_direction.y == -1)
            {
        	output_region.dims.y -= 1;
        	output_region.position.y += 1;
            }
    
            if(ray_direction.z == 1)
            {
        	output_region.dims.z -= 1;
            }
            if(ray_direction.z == -1)
            {
        	output_region.dims.z -= 1;
        	output_region.position.z += 1;
            }
    }
    if(boundary_id.y != 0)
    {
            if(ray_direction.z == 1)
            {
        	output_region.dims.z -= 1;
            }
            if(ray_direction.z == -1)
            {
        	output_region.dims.z -= 1;
        	output_region.position.z += 1;
            }
    }
    return std::make_shared<ComputeTask>(op,order_,input_regions, output_region,device_,swap_offset_,fields_already_depend_on_boundaries);
}


bool
ComputeTask::isComputeTask() { return true; }

typedef struct {
    double ms = 0;
    size_t n  = 0;
} AcPhaseStat;

static std::map<std::string, AcPhaseStat>&
phase_stats()
{
    static std::map<std::string, AcPhaseStat> stats;
    return stats;
}

bool
AcPhaseTimer::enabled()
{
    if (!checked) {
        checked = true;
        on      = acDeviceGetLocalConfig(acGridGetDevice())[AC_time_reduction_phases];
        if (on) {
            acEventCreate(&start_event);
            acEventCreate(&stop_event);
        }
    }
    return on;
}

void
AcPhaseTimer::start(const cudaStream_t stream)
{
    if (enabled()) acEventRecordStream(start_event, stream);
}

void
AcPhaseTimer::stop(const cudaStream_t stream)
{
    if (!enabled()) return;
    acEventRecordStream(stop_event, stream);
    pending = true;
}

void
AcPhaseTimer::collect(const std::string& key)
{
    if (!pending) return;
    pending  = false;
    float ms = 0;
    acEventSynchronize(stop_event);
    acEventElapsedTime(&ms, start_event, stop_event);
    phase_stats()[key].ms += ms;
    phase_stats()[key].n++;
}

void
AcPhaseTimer::wall_start()
{
    if (enabled()) wall = MPI_Wtime();
}

void
AcPhaseTimer::wall_stop(const std::string& key)
{
    if (!enabled()) return;
    phase_stats()[key].ms += (MPI_Wtime() - wall) * 1e3;
    phase_stats()[key].n++;
}

void
acPrintReductionPhaseTimes()
{
    if (phase_stats().empty()) return;
    if (ac_pid() == 0)
        for (const auto& [key, s] : phase_stats())
            fprintf(stderr, "AC phase %-60s calls %8zu total %12.3f ms per call %10.4f ms\n", key.c_str(), s.n, s.ms,
                    s.n ? s.ms / s.n : 0.0);
    phase_stats().clear();
}

//TP: the stream belongs to the task graph resource pool
ComputeTask::~ComputeTask() {}


AcKernel
ComputeTask::getKernel()
{
	return params.kernel_enum;
}

void
ComputeTask::compute()
{
    params.load_func->loader({&vba.on_device.kernel_input_params, device, (int)loop_cntr.i, {}, {}, params.kernel_enum});
    timer.start(params.stream);
    acLaunchKernel(params.kernel_enum, params.stream, params.start, params.end, vba);
    timer.stop(params.stream);
}

bool
ComputeTask::test()
{
    switch (static_cast<ComputeState>(state)) {
    case ComputeState::Running: {
        return poll_stream();
    }
    default: {
        ERROR("ComputeTask in an invalid state.");
        return false;
    }
    }
}

void
ComputeTask::advance(const TraceFile* trace_file)
{
    switch (static_cast<ComputeState>(state)) {
    case ComputeState::Waiting: {
        trace_file->trace(this, "waiting", "running");
        compute();
        state = static_cast<int>(ComputeState::Running);
        break;
    }
    case ComputeState::Running: {
        trace_file->trace(this, "running", "waiting");
        timer.collect(std::string("compute ") + kernel_names[params.kernel_enum]);
        state = static_cast<int>(ComputeState::Waiting);
        break;
    }
    default:
        ERROR("ComputeTask in an invalid state.");
    }
}

/*  Communication   */

// HaloMessage contains all information needed to send or receive a single message
HaloMessage::HaloMessage(size_t length_, size_t single_length_, size_t half_length_, const int tag0, const int tag_, const std::vector<int> counterpart_ranks_, const HaloMessageType type_): requests()
{
    type         = type_;
    real_length       = length_;
    single_length = single_length_;
    half_length = half_length_;
    counterpart_ranks = counterpart_ranks_;

    tag = tag0 + tag_;
    ERRCHK_ALWAYS(tag < MAX_HALO_TAG);
    non_namespaced_tag = tag_;

    real_bytes = real_length * sizeof(AcRealPacked);
    single_bytes = single_length * sizeof(float);
    half_bytes = half_length * sizeof(__half);
    if(type == HaloMessageType::Receive) 
    {
	    real_bytes   *= counterpart_ranks.size();
	    single_bytes *= counterpart_ranks.size();
	    half_bytes   *= counterpart_ranks.size();
    }
    all_bytes = real_bytes + single_bytes + half_bytes;
    all_bytes_per_process = all_bytes;
    if(type == HaloMessageType::Receive) 
    {
	    all_bytes_per_process /= counterpart_ranks.size();
    }
    all_data        = NULL;
    all_data_pinned = NULL;
    real_data   = NULL; real_data_pinned   = NULL;
    single_data = NULL; single_data_pinned = NULL;
    half_data   = NULL; half_data_pinned   = NULL;
    //TP: the memory comes from the pool shared by all task graphs. It is never reallocated so the pointers can be set here
    if(all_bytes > 0)
    {
    	buffer = acquire_buffer(all_bytes, !ac_get_info()[AC_use_cuda_aware_mpi]);

    	all_data        = buffer->data;
    	all_data_pinned = buffer->data_pinned;

    	real_data        = (AcReal*)all_data;
    	real_data_pinned = (AcReal*)all_data_pinned;

    	single_data        = (float*)(all_data + real_bytes);
    	single_data_pinned = all_data_pinned ? (float*)(all_data_pinned + real_bytes) : NULL;

    	half_data        = (__half*)(all_data + real_bytes + single_bytes);
    	half_data_pinned = all_data_pinned ? (__half*)(all_data_pinned + real_bytes + single_bytes) : NULL;
    }

    for(size_t i = 0; i < counterpart_ranks.size() ; ++i)
    {
	requests.push_back(MPI_REQUEST_NULL);
    }
}

// Takes the pooled buffer into use: waits for the MPI requests of a message of another task graph that used it before
void
HaloMessage::bind()
{
    if(buffer == NULL || buffer->user == this) return;
    release_from_previous_user(buffer);
    buffer->user = this;
}


HaloMessage::~HaloMessage()
{
    if(!mpi_finalized()) MPI_Waitall(requests.size(),requests.data(), MPI_STATUSES_IGNORE);
    real_length = -1;
    if(buffer && buffer->user == this) buffer->user = NULL;
    buffer       = NULL;
    all_data     = NULL;
    real_data    = NULL;
    single_data  = NULL;
    half_data    = NULL;
    all_data_pinned    = NULL;
    real_data_pinned   = NULL;
    single_data_pinned = NULL;
    half_data_pinned   = NULL;
}

void
HaloMessage::pin(const Device device, const cudaStream_t stream)
{
    set_device(device);
    pinned       = true;
    ERRCHK_CUDA(acMemcpyAsync(all_data_pinned, all_data, all_bytes, cudaMemcpyDefault, stream));
}

void
HaloMessage::unpin(const Device device, const cudaStream_t stream)
{
    if (!pinned)
        return;

    set_device(device);
    pinned       = false;
    ERRCHK_CUDA(acMemcpyAsync(all_data, all_data_pinned, all_bytes, cudaMemcpyDefault, stream));
}

// HaloMessageSwapChain
HaloMessageSwapChain::HaloMessageSwapChain() {}

HaloMessageSwapChain::HaloMessageSwapChain(size_t real_length, size_t single_length, size_t half_length, const int tag0, const int tag, const std::vector<int> counterpart_ranks, const HaloMessageType type)
    : buf_idx(SWAP_CHAIN_LENGTH - 1)
{
    buffers.reserve(SWAP_CHAIN_LENGTH);
    for (int i = 0; i < SWAP_CHAIN_LENGTH; i++) {
        buffers.emplace_back(real_length,single_length,half_length,tag0, tag, counterpart_ranks,type);
    }
}

HaloMessageSwapChain::HaloMessageSwapChain(Volume dims, size_t nvars,size_t nvars_single,size_t nvars_half, const int tag0, const int tag, const std::vector<int> counterpart_ranks, const HaloMessageType type)
    : buf_idx(SWAP_CHAIN_LENGTH - 1)
{
   
    const size_t real_length = dims.x*dims.y*dims.z*nvars;
    const size_t single_length = dims.x*dims.y*dims.z*nvars_single;
    const size_t half_length = dims.x*dims.y*dims.z*nvars_half;
    buffers.reserve(SWAP_CHAIN_LENGTH);
    for (int i = 0; i < SWAP_CHAIN_LENGTH; i++) {
        buffers.emplace_back(real_length,single_length,half_length,tag0, tag, counterpart_ranks,type);
    }
}

void
HaloMessageSwapChain::update_counterpart_ranks(const std::vector<int> counterpart_ranks)
{
    for (int i = 0; i < SWAP_CHAIN_LENGTH; i++) {
	    buffers[i].counterpart_ranks = counterpart_ranks;
    }

}

HaloMessage*
HaloMessageSwapChain::get_current_buffer()
{
    buffers[buf_idx].bind();
    return &buffers[buf_idx];
}

HaloMessage*
HaloMessageSwapChain::get_fresh_buffer()
{
    buf_idx         = (buf_idx + 1) % SWAP_CHAIN_LENGTH;
    if(!mpi_finalized()) MPI_Waitall(buffers[buf_idx].requests.size(), buffers[buf_idx].requests.data(), MPI_STATUSES_IGNORE);
    buffers[buf_idx].bind();
    return &buffers[buf_idx];
}

static AcReal
shear_periodic_displacement_in_grid_cells()
{
        const auto info = ac_get_info();
        return acDeviceGetInput(acGridGetDevice(),AC_shear_delta_y)/info[AC_ds].y;
}

static int
shear_periodic_displacement_in_processes()
{
        const auto info = ac_get_info();
	return int(shear_periodic_displacement_in_grid_cells())/info[AC_nlocal].y;
}

static AcReal
shear_periodic_leftover_fraction()
{
        return shear_periodic_displacement_in_grid_cells() - int(shear_periodic_displacement_in_grid_cells());
}

static AcShearInterpolationCoeffs
shear_periodic_interpolation_coeffs()
{
        const double frac = double(shear_periodic_leftover_fraction());
        return
        {
                static_cast<AcReal>(-          (frac+1.)*frac*(frac-1.)*(frac-2.)*(frac-3.)/120.),
                static_cast<AcReal>(+(frac+2.)          *frac*(frac-1.)*(frac-2.)*(frac-3.)/24. ),
                static_cast<AcReal>(-(frac+2.)*(frac+1.)     *(frac-1.)*(frac-2.)*(frac-3.)/12. ),
                static_cast<AcReal>(+(frac+2.)*(frac+1.)*frac          *(frac-2.)*(frac-3.)/12. ),
                static_cast<AcReal>(-(frac+2.)*(frac+1.)*frac*(frac-1.)          *(frac-3.)/24. ),
                static_cast<AcReal>(+(frac+2.)*(frac+1.)*frac*(frac-1.)*(frac-2.)          /120.)
        };
}


static std::vector<int>
shear_periodic_get_rhs_recv_offsets()
{
	    const int y = shear_periodic_displacement_in_processes();
	    return {y-1,y,y+1,y+2};
}

static std::vector<int>
shear_periodic_get_lhs_recv_offsets()
{
	    const int y = shear_periodic_displacement_in_processes();
	    return {-y-2,-y-1,-y,-y+1};
}

static std::vector<int>
get_recv_counterpart_ranks(const Device device, const int rank, const int3 output_region_id, const bool shear_periodic,
                           const bool pole_periodic = false)
{
    const auto proc_strategy = acDeviceGetLocalConfig(device)[AC_proc_mapping_strategy];
    const auto decomp = uint3_64(acDeviceGetLocalConfig(device)[AC_domain_decomposition]);
    const auto my_pid = getPid3D(rank, decomp, proc_strategy);
    const auto target_pid = my_pid + output_region_id;
    const auto get_pid = [&](const int3 pid3d)
    {
	    return getPid(pid3d,decomp,proc_strategy);
    };
    if(pole_periodic)
    {
	    //Across the pole: same y process, phi+pi, i.e. z shifted by half of the decomposition
	    //(sending and receiving partner are the same process)
	    return {get_pid({target_pid.x, my_pid.y, target_pid.z + (int)decomp.z/2})};
    }
    if(shear_periodic)
    {
	    const std::vector<int> offsets = 
	        		output_region_id.x == -1
	        		? shear_periodic_get_lhs_recv_offsets()
	        		: shear_periodic_get_rhs_recv_offsets();
	    std::vector<int> res{};
	    for(const int offset : offsets)
	    {
	            res.push_back(get_pid({target_pid.x, target_pid.y + offset, target_pid.z}));
	    }
	    return res;

    }
    return {get_pid(target_pid)};
}

static std::vector<int>
get_send_counterpart_ranks(const Device device, const int rank, const int3 output_region_id, const bool shear_periodic,
                           const bool pole_periodic = false)
{
    const auto proc_strategy = acDeviceGetLocalConfig(device)[AC_proc_mapping_strategy];
    const auto decomp = uint3_64(acDeviceGetLocalConfig(device)[AC_domain_decomposition]);
    const auto my_pid = getPid3D(rank, decomp, proc_strategy);
    const auto target_pid = my_pid + output_region_id;
    const auto get_pid = [&](const int3 pid3d)
    {
	    return getPid(pid3d,decomp,proc_strategy);
    };
    if(pole_periodic)
    {
	    //Across the pole: same y process, phi+pi, i.e. z shifted by half of the decomposition
	    //(sending and receiving partner are the same process)
	    return {get_pid({target_pid.x, my_pid.y, target_pid.z + (int)decomp.z/2})};
    }
    if(shear_periodic)
    {

	//We do the inverse of the shift the receiver does on the other boundary
	const std::vector<int> offsets = 
	    		output_region_id.x == -1
	    		? shear_periodic_get_rhs_recv_offsets()
	    		: shear_periodic_get_lhs_recv_offsets();
	std::vector<int> res{};
	for(const int offset : offsets)
	{
	        res.push_back(get_pid({target_pid.x, target_pid.y - offset, target_pid.z}));
	}
	return res;

    }
    return {get_pid(target_pid)};
}

static bool
get_sending(const int3 direction, const int3 id)
{
	return 
		   ((direction.x != 0) && (direction.x == id.x)) ||
		   ((direction.y != 0) && (direction.y == id.y)) ||
		   ((direction.z != 0) && (direction.z == id.z)) ||
		   (direction == (int3){0,0,0});
}

static bool
get_receiving(const int3 direction, const int3 id)
{
	return 
		   ((direction.x != 0) && (direction.x == -id.x)) ||
		   ((direction.y != 0) && (direction.y == -id.y)) ||
		   ((direction.z != 0) && (direction.z == -id.z)) ||
		   (direction == (int3){0,0,0});
}
static std::vector<Field>
get_communicated_subset(const std::vector<Field> fields, const facet_class_range halo_types[], const int facet_class)
{
	ERRCHK_ALWAYS(halo_types != NULL);
	std::vector<Field> res{};

	const bool include_corners = acDeviceGetLocalConfig(acGridGetDevice())[AC_include_3d_halo_corners];
	for(size_t i = 0; i < fields.size(); ++i)
	{
		if((halo_types[i].min <= facet_class && facet_class <= halo_types[i].max) || include_corners) res.push_back(fields[i]);
	}
	return res;
}
size_t
get_precision_field_count(const std::vector<Field>& fields, const AcPrecision precision)
{
	size_t count = 0;
	for(auto& field : fields)
	{
		count += (vtxbuf_precision[field] == precision);
	}
	return count;
}


//TP: number of fields sent with the given precision when the communication precision is comm_precision
//    (a field is sent in the lower of its storage precision and comm_precision)
static size_t
get_comm_precision_field_count(const std::vector<Field>& fields, const AcPrecision precision, const AcPrecision comm_precision)
{
	size_t count = 0;
	for(auto& field : fields)
	{
		const AcPrecision storage = vtxbuf_precision[field];
		count += ((storage > comm_precision ? storage : comm_precision) == precision);
	}
	return count;
}
static AcPrecision
get_halo_exchange_comm_precision(const AcTaskDefinition op, const bool shear_periodic)
{
	//TP: the shear-periodic interpolation and the red-black kernels read only full precision buffers
	if(shear_periodic || op.red_black_state != AC_RED_BLACK_STATE_NONE) return AC_REAL_PRECISION;
	const AcPrecision res = acDeviceGetLocalConfig(acGridGetDevice())[AC_halo_exchange_precision];
#if AC_LAGRANGIAN_GRID
	if(res != AC_REAL_PRECISION) fatal("%s","AC_halo_exchange_precision has to be AC_REAL_PRECISION with AC_LAGRANGIAN_GRID\n");
#endif
	return res;
}

// HaloExchangeTask
HaloExchangeTask::HaloExchangeTask(AcTaskDefinition op, int order_, const Volume start, const Volume dims, int tag_0, int halo_region_tag,
                                   AcGridInfo grid_info, Device device_,
                                   std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_, const bool shear_periodic_,
                                   const bool pole_periodic_)
    : Task(order_,
	   {Region(RegionFamily::Exchange_input, halo_region_tag,  op.communicates_boundary, BOUNDARY_NONE, start, dims, op.halo_sizes, {std::vector<Field>(op.fields_in,  op.fields_in + op.num_fields_in) ,op.profiles_in, op.num_profiles_in ,op.outputs_in, op.num_outputs_in},3,op.red_black_state)},
           Region(RegionFamily::Exchange_output, halo_region_tag, op.communicates_boundary, shear_periodic_ ? BOUNDARY_Y: BOUNDARY_NONE, start, dims, op.halo_sizes, {std::vector<Field>(op.fields_out,op.fields_out+op.num_fields_out),op.profiles_reduce_out, op.num_profiles_reduce_out ,op.outputs_out, op.num_outputs_out},3,op.red_black_state),
           op, device_, swap_offset_),
      sending(op.sending ? get_sending(op.ray_direction  ,input_regions[0].id)     : false),
      receiving(op.receiving ? get_receiving(op.ray_direction,input_regions[0].id) : false),
      shear_periodic(shear_periodic_),
      pole_periodic(pole_periodic_),
      red_black(op.red_black_state),
      comm_precision(get_halo_exchange_comm_precision(op,shear_periodic_)),

      // MPI tags are namespaced to avoid collisions with other MPI tasks
      //TP: in recv_buffers the dims of input is used instead of output since normally they are the same
      //    and in case of shear periodic then output_dims is larger than the message dims
      recv_buffers(input_regions[0].dims,  
		      receiving ? get_comm_precision_field_count(input_regions[0].memory.fields,AC_REAL_PRECISION,comm_precision) : 0, 
		      receiving ? get_comm_precision_field_count(input_regions[0].memory.fields,AC_SINGLE_PRECISION,comm_precision) : 0,  
		      receiving ? get_comm_precision_field_count(input_regions[0].memory.fields,AC_HALF_PRECISION,comm_precision) : 0,  
		      tag_0, input_regions[0].tag, get_recv_counterpart_ranks(device_,rank,output_region.id,shear_periodic,pole_periodic), 
		      HaloMessageType::Receive),
      send_buffers(input_regions[0].dims,  
		      sending   ? get_comm_precision_field_count(output_region.memory.fields,AC_REAL_PRECISION,comm_precision) : 0,   
		      sending   ? get_comm_precision_field_count(output_region.memory.fields,AC_SINGLE_PRECISION,comm_precision) : 0,   
		      sending   ? get_comm_precision_field_count(output_region.memory.fields,AC_HALF_PRECISION,comm_precision) : 0,   
		      //Across a pole the partner's region has the same y direction: (x,y,z) -> (-x,y,-z)
		      tag_0, pole_periodic ? Region::id_to_tag((int3){-output_region.id.x,output_region.id.y,-output_region.id.z})
		                           : Region::id_to_tag(-output_region.id),
		      get_send_counterpart_ranks(device_,rank,output_region.id,shear_periodic,pole_periodic), HaloMessageType::Send)
{
    auto& input_region = input_regions[0];
    // Create stream for packing/unpacking
    acVerboseLogFromRootProc(rank, "Halo exchange task ctor: creating CUDA stream\n");
    stream = acquire_stream(device, true);
    acVerboseLogFromRootProc(rank, "Halo exchange task ctor: done creating CUDA stream\n");

    acVerboseLogFromRootProc(rank, "Halo exchange task ctor: syncing VBA\n");
    syncVBA();
    acVerboseLogFromRootProc(rank, "Halo exchange task ctor: done syncing VBA\n");

    if(op.ray_direction != (int3){0,0,0})
    {
    	active = (sending || receiving);
    }
    else
    {
	const size_t active_fields = get_communicated_subset(output_region.memory.fields, op.halo_types, output_region.facet_class).size();
	active = active_fields > 0;
    	//active = ((acDeviceGetLocalConfig(device)[AC_include_3d_halo_corners]) || (int)output_region.facet_class <= 2) ? true : false;
    }
    name = "Halo exchange " + std::to_string(order_) + ".(" + std::to_string(output_region.id.x) +
           "," + std::to_string(output_region.id.y) + "," + std::to_string(output_region.id.z) +
           ")";
    task_type = TASKTYPE_HALOEXCHANGE;

    //TP: HaloExchangeTasks usually have input and output regions on the same side of the boundary
    //Thus if you directly moving data through kernels you have to remap the output position to the other side of the boundary
    if(sendingToItself())
    {
	    const auto ghosts = op.halo_sizes;
	    const Volume mm = {grid_info.nn.x + ghosts.x, grid_info.nn.y + ghosts.y, grid_info.nn.z + ghosts.z};
	    output_region.position -= (int3){input_region.id.x*(int)mm.x, input_region.id.y*(int)mm.y, input_region.id.z*(int)mm.z};
	    output_region.id = -input_region.id;
    }

}
bool
HaloExchangeTask::isHaloExchangeTask(){ return true; }


HaloExchangeTask::~HaloExchangeTask()
{
    // Cancel last eager request
    // TP: this should not be needed anymore (no ongoing eager receive outside halo exchange) but also does not harm
    auto msg = recv_buffers.get_current_buffer();
    for(auto& request : msg->requests)
    {
    	if (request != MPI_REQUEST_NULL) {
    	    MPI_Cancel(&request);
    	}
    }

    set_device(device);
    // dependents.clear();
}
int3
get_red_black_offset(const Volume pos, const AcRedBlackState state)
{
	const int3 global_pos = pos + ac_get_info()[AC_multigpu_offset] - ac_get_info()[AC_nmin];
	const int parity = state == AC_RED_BLACK_STATE_RED ? 0 : 1;
	return
	(int3)
	{
		global_pos.x % 2 == parity ? 0 : 1,
		global_pos.y % 2 == parity ? 0 : 1,
		global_pos.z % 2 == parity ? 0 : 1
	};
}

void
HaloExchangeTask::pack()
{
    ERRCHK(sending);
    auto msg = send_buffers.get_fresh_buffer();
    if(red_black != AC_RED_BLACK_STATE_NONE)
    {
	const int3 offset = (int3){0,0,0};
    	acKernelPackDataRB(stream, vba, input_regions[0].position, input_regions[0].dims,
    	                         msg->real_data, input_regions[0].memory.fields.data(),
    	                         input_regions[0].memory.fields.size(),offset);
    }
    acKernelPackData(stream, vba, input_regions[0].position, input_regions[0].dims,
                             msg->real_data, msg->single_data, msg->half_data,input_regions[0].memory.fields.data(),
                             input_regions[0].memory.fields.size(), comm_precision);
}

void
HaloExchangeTask::move()
{
	if(red_black)
	{
		fatal("%s","No implementation of the move kernel for red-black exchanges!\n"
			   "Either set AC_skip_single_gpu_optim to true or use multiple procs!\n"
				);
	}
        ERRCHK(sending && receiving);
	acKernelMoveData(stream, input_regions[0].position, output_region.position, input_regions[0].dims, output_region.dims, vba, input_regions[0].memory.fields.data(), input_regions[0].memory.fields.size());
}

void
HaloExchangeTask::unpack()
{

    ERRCHK(receiving);
    auto msg = recv_buffers.get_current_buffer();
    if(!ac_get_info()[AC_use_cuda_aware_mpi])
    {
    	msg->unpin(device, stream);
    }
    if(shear_periodic)
    {

	    const int local_displacement = int(shear_periodic_displacement_in_grid_cells()) % ac_get_info()[AC_nlocal].y;
	    
	    const int ny = ac_get_info()[AC_nlocal].y;
	    const int base_offset  = output_region.id.x == -1
		    			? ny*2
					: ny*1
					;
	    const int offset = output_region.id.x == -1
	    				? base_offset - local_displacement
					: base_offset + local_displacement
					;
	    //We shift by NGHOST since we update the whole side from 0 to AC_mlocal.y
	    const int final_offset = offset-NGHOST;
	    acKernelShearUnpackData(stream, msg->real_data, output_region.position, output_region.dims,
	                               vba, output_region.memory.fields.data(),
			    		output_region.memory.fields.size(),
					shear_periodic_interpolation_coeffs(),
					final_offset
					);
    }
    else if(red_black != AC_RED_BLACK_STATE_NONE)
    {
	    const int3 offset = get_red_black_offset(input_regions[0].position,red_black);
    	    acKernelPackDataRB(stream, vba, input_regions[0].position, input_regions[0].dims,
    	                         msg->real_data, input_regions[0].memory.fields.data(),
    	                         input_regions[0].memory.fields.size(),offset);
    }
    else
    {
	    acKernelUnpackData(stream, msg->real_data, msg->single_data, msg->half_data,output_region.position, output_region.dims,
	                               vba, output_region.memory.fields.data(),
			    		output_region.memory.fields.size(), pole_periodic, comm_precision);
    }
}

void
HaloExchangeTask::sync()
{
    acStreamSynchronize(stream);
}

bool
HaloExchangeTask::sendingToItself()
{
	int n_procs;
	MPI_Comm_size(acGridMPIComm(), &n_procs);
	//For now enable optim only if there is only a single proc
	//Because reasoning about kernel moves is too difficult for the async tasks in TaskGraph
	return !shear_periodic && !pole_periodic && rank == send_buffers.get_current_buffer()->counterpart_ranks[0] && n_procs == 1 && !acDeviceGetLocalConfig(device)[AC_skip_single_gpu_optim];
}

void
HaloExchangeTask::wait_recv()
{
    auto msg = recv_buffers.get_current_buffer();
    MPI_Waitall(msg->requests.size(), msg->requests.data(), MPI_STATUSES_IGNORE);
}

void
HaloExchangeTask::wait_send()
{
    auto msg = send_buffers.get_current_buffer();
    MPI_Waitall(msg->requests.size(), msg->requests.data(), MPI_STATUSES_IGNORE);
}

void
HaloExchangeTask::receiveDevice()
{
    // TODO: change these to debug log statements at high verbosity (there will be very many of
    // these outputs)
    if (rank == 0) {
        // fprintf(stderr, "receiveDevice, getting buffer\n");
    }
    auto msg = recv_buffers.get_fresh_buffer();
    if (rank == 0) {
        // fprintf(stderr, "calling MPI_Irecv\n");
    }

    for(size_t i = 0; i < msg->counterpart_ranks.size(); ++i)
    {
	check_mpi_device_buffer("MPI_Irecv",name,msg->all_data + i*msg->all_bytes_per_process,msg->all_bytes_per_process,
			        msg->counterpart_ranks[i],msg->tag + HALO_TAG_OFFSET + i*MAX_HALO_TAG);
    	ERRCHK_ALWAYS(MPI_Irecv(msg->all_data + i*msg->all_bytes_per_process, msg->all_bytes_per_process, MPI_BYTE, msg->counterpart_ranks[i],
    	          msg->tag + HALO_TAG_OFFSET + i*MAX_HALO_TAG, acGridMPIComm(), &msg->requests[i]) == MPI_SUCCESS);
    }
    if (rank == 0) {
        // fprintf(stderr, "Returned from MPI_Irecv\n");
    }
}

void
HaloExchangeTask::sendDevice()
{
    auto msg = send_buffers.get_current_buffer();
    sync();

    for(size_t i = 0; i < msg->counterpart_ranks.size(); ++i)
    {
	check_mpi_device_buffer("MPI_Isend",name,msg->all_data,msg->all_bytes,
			        msg->counterpart_ranks[i],msg->tag + HALO_TAG_OFFSET + i*MAX_HALO_TAG);
    	ERRCHK_ALWAYS(MPI_Isend(msg->all_data, msg->all_bytes, MPI_BYTE, msg->counterpart_ranks[i],
              msg->tag + HALO_TAG_OFFSET + i*MAX_HALO_TAG, acGridMPIComm(), &msg->requests[i]) == MPI_SUCCESS);
    }
}

void
HaloExchangeTask::exchangeDevice()
{
    // set_device(device);
    receiveDevice();
    sendDevice();
}

void
HaloExchangeTask::receiveHost()
{
    // TODO: change these to debug log statements at high verbosity (there will be very many of
    // these outputs)
    if (rank == 0) {
        // fprintf("receiveHost, getting buffer\n");
    }
    auto msg = recv_buffers.get_fresh_buffer();
    for(size_t i = 0; i < msg->counterpart_ranks.size(); ++i)
    {
        ERRCHK_ALWAYS(MPI_Irecv(msg->all_data_pinned + i*msg->all_bytes_per_process, msg->all_bytes_per_process, MPI_BYTE, msg->counterpart_ranks[i],
                  msg->tag + HALO_TAG_OFFSET + i*MAX_HALO_TAG, acGridMPIComm(), &msg->requests[i]) == MPI_SUCCESS);
    }
    msg->pinned = true;
}

void
HaloExchangeTask::sendHost()
{
    auto msg = send_buffers.get_current_buffer();
    msg->pin(device, stream);
    sync();

    for(size_t i = 0; i < msg->counterpart_ranks.size(); ++i)
    {
        ERRCHK_ALWAYS(MPI_Isend(msg->all_data_pinned, msg->all_bytes, MPI_BYTE, msg->counterpart_ranks[i],
              msg->tag + HALO_TAG_OFFSET + i*MAX_HALO_TAG, acGridMPIComm(), &msg->requests[i]) == MPI_SUCCESS);
    }
}

void
HaloExchangeTask::exchangeHost()
{
    // set_device(device);
    receiveHost();
    sendHost();
}

void
HaloExchangeTask::receive()
{
    // TODO: change these fprintfs to debug log statements at high verbosity (there will be very
    // many of these outputs)
    if(ac_get_info()[AC_use_cuda_aware_mpi])
    {
      if (rank == 0) {
          // fprintf(stderr, "receiveDevice()\n");
      }
      receiveDevice();
      if (rank == 0) {
          // fprintf(stderr, "returned from receiveDevice()\n");
      }
    }
    else
    {
      if (rank == 0) {
          // fprintf(stderr, "receiveHost()\n");
      }
      receiveHost();
      if (rank == 0) {
          // fprintf(stderr, "returned from receiveHost()\n");
      }
    }
}

void
HaloExchangeTask::send()
{
    if(ac_get_info()[AC_use_cuda_aware_mpi])
    {
    	sendDevice();
    }
    else
    {
    	sendHost();
    }
}

void
HaloExchangeTask::exchange()
{
    ERRCHK(sending && receiving);
    if(ac_get_info()[AC_use_cuda_aware_mpi])
    {
    	exchangeDevice();
    }
    else
    {
    	exchangeHost();
    }
}
//We use this instead of MPI_Testall since MPI_Testall does not always allow null requests (Cray MPICH on LUMI for instance)
bool
mpi_test_all(const size_t n, MPI_Request* requests)
{
	bool requests_completed = true;
	for(size_t i = 0; i < n; ++i)
	{
		if(requests[i] == MPI_REQUEST_NULL) continue;
		int completed;
		ERRCHK_ALWAYS(MPI_Test(&requests[i],&completed, MPI_STATUS_IGNORE) == MPI_SUCCESS);
		requests_completed &= (completed == 1);
	}
	return requests_completed;
}

bool
HaloExchangeTask::test()
{
    switch (static_cast<HaloExchangeState>(state)) {
      case HaloExchangeState::Moving: {
          return poll_stream();
      }
      case HaloExchangeState::Packing: {
          return poll_stream();
      }
      case HaloExchangeState::Unpacking: {
          return poll_stream();
      }
      case HaloExchangeState::Exchanging: {
          auto msg = recv_buffers.get_current_buffer();
          return mpi_test_all(msg->requests.size(), msg->requests.data());
      }
      default: {
          ERROR("HaloExchangeTask in an invalid state.");
          return false;
      }
    }
}

void
HaloExchangeTask::advance(const TraceFile* trace_file)
{
    if (shear_periodic) 
    {
	    recv_buffers.update_counterpart_ranks(get_recv_counterpart_ranks(device,ac_pid(), output_region.id, shear_periodic));
	    send_buffers.update_counterpart_ranks(get_send_counterpart_ranks(device,ac_pid(), output_region.id, shear_periodic));
    }
    //move directly inside cuda kernels
    if (sendingToItself())
    {
    	switch (static_cast<HaloExchangeState>(state)) {

    	case HaloExchangeState::Waiting:
    	    trace_file->trace(this, "waiting", "moving");
    	    move();
    	    state = static_cast<int>(HaloExchangeState::Moving);
    	    break;
    	case HaloExchangeState::Moving:
    	    trace_file->trace(this, "moving", "waiting");
	    sync();
    	    state = static_cast<int>(HaloExchangeState::Waiting);
    	    break;
    	default: /* Fallthrough */
            	ERROR("HaloExchangeTask in an invalid state.");
        }
        return;
    }

    switch (static_cast<HaloExchangeState>(state)) {
    case HaloExchangeState::Waiting:
        trace_file->trace(this, "waiting", "packing");
    	// Post receive before send, this avoids unexpected messages
	//
	//4-apr-2025: TP: moved eager receives here from initialization for two reasons:
	//	1. If using multiple taskgraphs this way we have less active MPI communications which seem to cause stability issues
	//	2. The src processes can change dynamically and not be known at init (shearing periodic bcs)
	//    If the important point is that no message is not expected than this should handle that easily
	//    And also now we do not have to cleanup the leftover receive
	if(receiving)
	{
        	receive();
	}
	if(sending)
	{
        	pack();
        	state = static_cast<int>(HaloExchangeState::Packing);
	}
	else
	{
        	state = static_cast<int>(HaloExchangeState::Exchanging);
	}
        break;
    case HaloExchangeState::Packing:
        trace_file->trace(this, "packing", "receiving");
        sync();
        send();
	if(receiving)
	{
        	state = static_cast<int>(HaloExchangeState::Exchanging);
	}
	else
	{
        	state = static_cast<int>(HaloExchangeState::Waiting);
	}
        break;
    case HaloExchangeState::Exchanging:
        trace_file->trace(this, "receiving", "unpacking");
        sync();
        unpack();
        state = static_cast<int>(HaloExchangeState::Unpacking);
        break;
    case HaloExchangeState::Unpacking:
        trace_file->trace(this, "unpacking", "waiting");
        sync();
        state = static_cast<int>(HaloExchangeState::Waiting);
        break;
    default:
        ERROR("HaloExchangeTask in an invalid state.");
    }
}

static std::vector<Region>
batch_input_regions(const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks)
{
    std::vector<Region> res;
    for (const auto& t : tasks) res.push_back(t->input_regions[0]);
    return res;
}

static Region
batch_bounding_box(const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks)
{
    Region box = tasks[0]->output_region;
    int3 lo = to_int3(box.position);
    int3 hi = lo + to_int3(box.dims);
    for (const auto& t : tasks) {
        const int3 p = to_int3(t->output_region.position);
        const int3 q = p + to_int3(t->output_region.dims);
        lo = (int3){std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = (int3){std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
    }
    box.position = (Volume){(size_t)lo.x, (size_t)lo.y, (size_t)lo.z};
    box.dims     = (Volume){(size_t)(hi.x - lo.x), (size_t)(hi.y - lo.y), (size_t)(hi.z - lo.z)};
    box.volume   = box.dims.x * box.dims.y * box.dims.z;
    return box;
}

HaloMoveBatchTask::HaloMoveBatchTask(AcTaskDefinition op, int order_,
                                     const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks, Device device_,
                                     std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_)
    : Task(order_, batch_input_regions(tasks), batch_bounding_box(tasks), op, device_, swap_offset_)
{
    stream = acquire_stream(device, true);
    syncVBA();
    fields = tasks[0]->input_regions[0].memory.fields;

    std::vector<AcMoveSegment> segments;
    for (const auto& t : tasks) {
        const Region& in = t->input_regions[0];
        ERRCHK_ALWAYS(in.dims == t->output_region.dims);
        ERRCHK_ALWAYS(in.memory.fields == fields);
        if (in.volume == 0) continue;
        segments.push_back((AcMoveSegment){to_int3(in.position), to_int3(t->output_region.position), to_int3(in.dims), total});
        total += (int)in.volume;
        output_parts.push_back(t->output_region);
    }
    num_segments = (int)segments.size();
    if (num_segments > 0) {
        ERRCHK_CUDA_ALWAYS(acMalloc((void**)&d_segments, num_segments * sizeof(AcMoveSegment)));
        ERRCHK_CUDA_ALWAYS(acMemcpy(d_segments, segments.data(), num_segments * sizeof(AcMoveSegment), cudaMemcpyHostToDevice));
    }
    active    = true;
    name      = "Halo move batch " + std::to_string(order_) + " (" + std::to_string(num_segments) + " segments)";
    task_type = TASKTYPE_HALOEXCHANGE;
}

HaloMoveBatchTask::~HaloMoveBatchTask()
{
    set_device(device);
    if (d_segments) acFree(d_segments);
}

bool
HaloMoveBatchTask::test()
{
    return poll_stream();
}

void
HaloMoveBatchTask::advance(const TraceFile* trace_file)
{
    switch (static_cast<HaloMoveBatchState>(state)) {
    case HaloMoveBatchState::Waiting:
        trace_file->trace(this, "waiting", "moving");
        acKernelMoveSegments(stream, d_segments, num_segments, total, vba, fields.data(), fields.size());
        state = static_cast<int>(HaloMoveBatchState::Moving);
        break;
    case HaloMoveBatchState::Moving:
        trace_file->trace(this, "moving", "waiting");
        acStreamSynchronize(stream);
        state = static_cast<int>(HaloMoveBatchState::Waiting);
        break;
    default:
        ERROR("HaloMoveBatchTask in an invalid state.");
    }
}

bool
HaloExchangeBatchTask::can_batch(const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks)
{
    size_t n = 0;
    const std::vector<Field>* fields = NULL;
    for (const auto& t : tasks) {
        if (!t->active) continue;
        if (!t->sending || !t->receiving || t->shear_periodic || t->pole_periodic) return false;
        if (t->red_black != AC_RED_BLACK_STATE_NONE || t->comm_precision != AC_REAL_PRECISION) return false;
        if (t->sendingToItself()) return false;
        const Region& in = t->input_regions[0];
        if (!(in.dims == t->output_region.dims) || in.memory.fields != t->output_region.memory.fields) return false;
        if (fields == NULL) fields = &in.memory.fields;
        if (in.memory.fields != *fields) return false;
        auto send = t->send_buffers.get_current_buffer();
        auto recv = t->recv_buffers.get_current_buffer();
        if (send->counterpart_ranks.size() != 1 || recv->counterpart_ranks.size() != 1) return false;
        if ((size_t)send->real_length != in.volume * fields->size() || (size_t)recv->real_length != in.volume * fields->size()) return false;
        ++n;
    }
    return n > 1 && n <= AC_MAX_PACK_SEGMENTS;
}

HaloExchangeBatchTask::HaloExchangeBatchTask(AcTaskDefinition op, int order_,
                                             const std::vector<std::shared_ptr<HaloExchangeTask>>& tasks_, Device device_,
                                             std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_)
    : Task(order_, batch_input_regions(tasks_), batch_bounding_box(tasks_), op, device_, swap_offset_), tasks(tasks_)
{
    stream = acquire_stream(device, true);
    syncVBA();
    for (const Field f : tasks[0]->input_regions[0].memory.fields) fields.push_back((VertexBufferHandle)f);
    std::sort(fields.begin(), fields.end());
    for (const auto& t : tasks) {
        total += (int)t->input_regions[0].volume;
        output_parts.push_back(t->output_region);
    }
    active    = true;
    name      = "Halo exchange batch " + std::to_string(order_) + " (" + std::to_string(tasks.size()) + " segments)";
    task_type = TASKTYPE_HALOEXCHANGE;
}

AcPackSegments
HaloExchangeBatchTask::segments(const bool unpack)
{
    AcPackSegments segs{};
    int begin = 0;
    for (const auto& t : tasks) {
        const Region& r = unpack ? t->output_region : t->input_regions[0];
        auto msg        = unpack ? t->recv_buffers.get_current_buffer() : t->send_buffers.get_current_buffer();
        segs.seg[segs.n++] = (AcPackSegment){to_int3(r.position), to_int3(r.dims), begin, (AcReal*)msg->real_data};
        begin += (int)r.volume;
    }
    return segs;
}

bool
HaloExchangeBatchTask::test()
{
    switch (static_cast<HaloExchangeBatchState>(state)) {
    case HaloExchangeBatchState::Packing:
    case HaloExchangeBatchState::Unpacking:
        return poll_stream();
    case HaloExchangeBatchState::Exchanging: {
        bool done = true;
        for (const auto& t : tasks) {
            auto msg = t->recv_buffers.get_current_buffer();
            done &= mpi_test_all(msg->requests.size(), msg->requests.data());
        }
        return done;
    }
    default:
        ERROR("HaloExchangeBatchTask in an invalid state.");
        return false;
    }
}

void
HaloExchangeBatchTask::advance(const TraceFile* trace_file)
{
    switch (static_cast<HaloExchangeBatchState>(state)) {
    case HaloExchangeBatchState::Waiting:
        trace_file->trace(this, "waiting", "packing");
        for (const auto& t : tasks) t->receive();
        for (const auto& t : tasks) t->send_buffers.get_fresh_buffer();
        acKernelPackSegments(stream, segments(false), total, vba, fields.data(), fields.size(), false);
        state = static_cast<int>(HaloExchangeBatchState::Packing);
        break;
    case HaloExchangeBatchState::Packing:
        trace_file->trace(this, "packing", "receiving");
        for (const auto& t : tasks) t->send();
        state = static_cast<int>(HaloExchangeBatchState::Exchanging);
        break;
    case HaloExchangeBatchState::Exchanging:
        trace_file->trace(this, "receiving", "unpacking");
        if (!ac_get_info()[AC_use_cuda_aware_mpi])
            for (const auto& t : tasks) t->recv_buffers.get_current_buffer()->unpin(device, stream);
        acKernelPackSegments(stream, segments(true), total, vba, fields.data(), fields.size(), true);
        state = static_cast<int>(HaloExchangeBatchState::Unpacking);
        break;
    case HaloExchangeBatchState::Unpacking:
        trace_file->trace(this, "unpacking", "waiting");
        acStreamSynchronize(stream);
        state = static_cast<int>(HaloExchangeBatchState::Waiting);
        break;
    default:
        ERROR("HaloExchangeBatchTask in an invalid state.");
    }
}

int
get_nprocs(const int3 ray_direction)
{
  if(ray_direction.x != 0)
  {
	  return ac_get_info()[AC_domain_decomposition].x;
  }
  if(ray_direction.y != 0)
  {
	  return ac_get_info()[AC_domain_decomposition].y;
  }
  if(ray_direction.z != 0)
  {
	  return ac_get_info()[AC_domain_decomposition].z;
  }
  return -1;
}
std::vector<int>
get_ints_up_to(const size_t end)
{
	std::vector<int> res{};
	for(size_t i = 0; i < end; ++i) res.push_back(i);
	return res;
}

PeriodicRayTask::PeriodicRayTask(AcTaskDefinition op, int order_, const Volume start, const Volume dims, int tag_0, int3 halo_region_id,
                                   AcGridInfo grid_info, Device device_,
                                   std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_)
    : Task(order_,
	   {Region(RegionFamily::Exchange_input,  Region::id_to_tag(halo_region_id),  BOUNDARY_NONE, BOUNDARY_NONE, start, dims, op.halo_sizes, {std::vector<Field>(op.fields_in,  op.fields_in+op.num_fields_in) ,op.profiles_in, op.num_profiles_in ,op.outputs_in, op.num_outputs_in},3,op.red_black_state)},
           Region(RegionFamily::Exchange_output, Region::id_to_tag(-halo_region_id), BOUNDARY_NONE,  BOUNDARY_NONE, start, dims, op.halo_sizes, {std::vector<Field>(op.fields_out,op.fields_out + op.num_fields_out),op.profiles_reduce_out, op.num_profiles_reduce_out ,op.outputs_out, op.num_outputs_out},3,op.red_black_state),
           op, device_, swap_offset_),
      //Room for all fields of all processes along the ray (the gathered data), the packed data uses the first nfields*volume entries
      buffers(input_regions[0].dims, get_nprocs(op.ray_direction)*input_regions[0].memory.fields.size(),0,0,tag_0, input_regions[0].tag, get_ints_up_to(input_regions[0].memory.fields.size()), HaloMessageType::Receive)
{
    const auto sub_comms = acGridMPISubComms();
    gather_comm = MPI_COMM_NULL;
    ray_direction = op.ray_direction;

    kernel = op.kernel_enum;
    //The orientation of the ray is handled in summing the rays (sum_periodic_rays)
    //so no need to take it into account here
    if(std::abs(op.ray_direction.x) == 1)
    {
	    gather_comm = sub_comms.x;
    }
    if(std::abs(op.ray_direction.y) == 1)
    {
	    gather_comm = sub_comms.y;
    }
    if(std::abs(op.ray_direction.z) == 1)
    {
	    gather_comm = sub_comms.z;
    }
    // Create stream for packing/unpacking
    (void)grid_info;
    stream = acquire_stream(device, true);
    nprocs = get_nprocs(op.ray_direction);
}

PeriodicRayTask::~PeriodicRayTask()
{
    auto msg = buffers.get_current_buffer();
    for(auto& request : msg->requests)
    {
    	if (request != MPI_REQUEST_NULL) {
    	    MPI_Cancel(&request);
    	}
    }

    set_device(device);
}

bool
PeriodicRayTask::test()
{
    switch (static_cast<PeriodicRayTaskState>(state)) {
    case PeriodicRayTaskState::Packing: {
        return poll_stream();
    }
    case PeriodicRayTaskState::Unpacking: {
        return poll_stream();
    }
    case PeriodicRayTaskState::Computing: {
        return poll_stream();
    }
    case PeriodicRayTaskState::Communicating: {
        auto msg = buffers.get_current_buffer();
	return mpi_test_all(msg->requests.size(), msg->requests.data());
    }
    default: {
        ERROR("MPIScanTask in an invalid state.");
        return false;
    }
    }
}

void
PeriodicRayTask::compute()
{
   //TP: this can be polished but at the moment assume we use the kernel coming from stdlib
#if AC_RADIATION_RAY_INCLUDED
   //Gathered data (see communicate): field i of process iproc starts at (i*nprocs + iproc)*volume
   auto gathered_data = buffers.get_current_buffer();
   auto dst           = buffers.get_fresh_buffer();
   const size_t nvars = input_regions[0].memory.fields.size();
   const size_t volume = gathered_data->real_length/(nvars*nprocs);
   vba.on_device.kernel_input_params.sum_periodic_rays.ray_direction = ray_direction;
   vba.on_device.kernel_input_params.sum_periodic_rays.Qrad_src = &gathered_data->real_data[0];
   vba.on_device.kernel_input_params.sum_periodic_rays.Qrad_dst = &dst->real_data[0];
   vba.on_device.kernel_input_params.sum_periodic_rays.tau_src = &gathered_data->real_data[volume*nprocs];
   const Volume start{0,0,0};
   const Volume end = input_regions[0].dims;
   acLaunchKernel(sum_periodic_rays,stream,start,end,vba);
#endif
}


void
PeriodicRayTask::advance(const TraceFile* trace_file)
{
    switch (static_cast<PeriodicRayTaskState>(state)) {
    case PeriodicRayTaskState::Waiting:
        trace_file->trace(this, "waiting", "packing");
        pack();
        state = static_cast<int>(PeriodicRayTaskState::Packing);
        break;
    case PeriodicRayTaskState::Packing:
    {
        trace_file->trace(this, "packing", "communicating");
        state = static_cast<int>(PeriodicRayTaskState::Communicating);
	communicate();
        break;
    }
    case PeriodicRayTaskState::Communicating:
    {
        trace_file->trace(this, "communicating", "computing");
        state = static_cast<int>(PeriodicRayTaskState::Computing);
	compute();
        break;
    }
    case PeriodicRayTaskState::Computing:
    {
        trace_file->trace(this, "computing", "unpacking");
        state = static_cast<int>(PeriodicRayTaskState::Unpacking);
	unpack();
        break;
    }
    case PeriodicRayTaskState::Unpacking:
    {
        trace_file->trace(this, "unpacking", "waiting");
        state = static_cast<int>(PeriodicRayTaskState::Waiting);
        break;
    }

    default:
        ERROR("PeriodicRayTask in an invalid state.");
    }
}

void
PeriodicRayTask::pack()
{
    auto msg = buffers.get_fresh_buffer();
    acKernelPackData(stream, vba, input_regions[0].position, input_regions[0].dims,
                             msg->real_data, msg->single_data, msg->half_data, input_regions[0].memory.fields.data(),
                             input_regions[0].memory.fields.size());
}

void
PeriodicRayTask::unpack()
{
    //TP: we only unpack to the first Field which is assumed to Qrad or similar
    auto msg = buffers.get_current_buffer();
    acKernelUnpackData(stream, msg->real_data, msg->single_data, msg->half_data, output_region.position, output_region.dims,
                               vba, output_region.memory.fields.data(),
			        1
        	    		//output_region.memory.fields.size()
		    );
}

void
PeriodicRayTask::communicate()
{
   //The packed data has field i at i*volume; field i of process iproc is gathered to (i*nprocs + iproc)*volume
   auto packed_data = buffers.get_current_buffer();
   auto dst          = buffers.get_fresh_buffer();
   const size_t nvars = input_regions[0].memory.fields.size();
   const size_t volume = packed_data->real_length/(nvars*nprocs);

   for(size_t i = 0; i < nvars; ++i)
   {
	   check_mpi_device_buffer("MPI_Iallgather (send)",name,&packed_data->real_data[0]+i*volume,volume*sizeof(AcReal),-1,-1);
	   check_mpi_device_buffer("MPI_Iallgather (recv)",name,&dst->real_data[0]+i*volume*nprocs,volume*nprocs*sizeof(AcReal),-1,-1);
	   ERRCHK_ALWAYS(MPI_Iallgather(&packed_data->real_data[0]+i*volume,volume,AC_REAL_MPI_TYPE,
				        &dst->real_data[0]+i*volume*nprocs,volume,AC_REAL_MPI_TYPE,
					gather_comm
					,&dst->requests[i]
				   ) == MPI_SUCCESS);
   }
}


MPIScanTask::MPIScanTask(AcTaskDefinition op, int order_, const Volume start, const Volume dims, int tag_0, int3 halo_region_id,
                                   AcGridInfo grid_info, Device device_,
                                   std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_)
    : Task(order_,
	   {Region(RegionFamily::Exchange_input,  Region::id_to_tag(halo_region_id),  BOUNDARY_NONE, BOUNDARY_NONE, start, dims, op.halo_sizes, {std::vector<Field>(op.fields_in,  op.fields_in+op.num_fields_in) ,op.profiles_in, op.num_profiles_in ,op.outputs_in, op.num_outputs_in},3,op.red_black_state)},
           Region(RegionFamily::Exchange_output, Region::id_to_tag(-halo_region_id), BOUNDARY_NONE,  BOUNDARY_NONE, start, dims, op.halo_sizes, {std::vector<Field>(op.fields_out,op.fields_out + op.num_fields_out),op.profiles_reduce_out, op.num_profiles_reduce_out ,op.outputs_out, op.num_outputs_out},3,op.red_black_state),
           op, device_, swap_offset_),
      reduce_buffers(input_regions[0].dims,  
		        get_precision_field_count(input_regions[0].memory.fields,AC_REAL_PRECISION),  
		        get_precision_field_count(input_regions[0].memory.fields,AC_SINGLE_PRECISION),			
		        get_precision_field_count(input_regions[0].memory.fields,AC_HALF_PRECISION),			
		      	tag_0, input_regions[0].tag, get_recv_counterpart_ranks(device_,rank,output_region.id,false), HaloMessageType::Receive)
{
    const auto sub_comms = acGridMPISubComms();
    scan_comm = MPI_COMM_NULL;
    if(op.ray_direction == (int3){1,0,0})
    {
	    scan_comm = sub_comms.x;
    }
    if(op.ray_direction == (int3){-1,0,0})
    {
	    scan_comm = sub_comms.reverse_x;
    }
    if(op.ray_direction == (int3){0,1,0})
    {
	    scan_comm = sub_comms.y;
    }
    if(op.ray_direction == (int3){0,-1,0})
    {
	    scan_comm = sub_comms.reverse_y;
    }
    if(op.ray_direction == (int3){0,0,1})
    {
	    scan_comm = sub_comms.z;
    }
    if(op.ray_direction == (int3){0,0,-1})
    {
	    scan_comm = sub_comms.reverse_z;
    }
    // Create stream for packing/unpacking
    (void)grid_info;
    stream = acquire_stream(device, true);
}

MPIScanTask::~MPIScanTask()
{
    auto msg = reduce_buffers.get_current_buffer();
    for(auto& request : msg->requests)
    {
    	if (request != MPI_REQUEST_NULL) {
    	    MPI_Cancel(&request);
    	}
    }

    set_device(device);
    // dependents.clear();
}

bool
MPIScanTask::test()
{
    switch (static_cast<MPIScanTaskState>(state)) {
    case MPIScanTaskState::Packing: {
        return poll_stream();
    }
    case MPIScanTaskState::Unpacking: {
        return poll_stream();
    }
    case MPIScanTaskState::Communicating: {
        auto msg = reduce_buffers.get_current_buffer();
	return mpi_test_all(msg->requests.size(), msg->requests.data());
    }
    default: {
        ERROR("MPIScanTask in an invalid state.");
        return false;
    }
    }
}


void
MPIScanTask::advance(const TraceFile* trace_file)
{
    switch (static_cast<MPIScanTaskState>(state)) {
    case MPIScanTaskState::Waiting:
        trace_file->trace(this, "waiting", "packing");
        pack();
        state = static_cast<int>(MPIScanTaskState::Packing);
        break;
    case MPIScanTaskState::Packing:
    {
        trace_file->trace(this, "packing", "communicating");
        state = static_cast<int>(MPIScanTaskState::Communicating);
	communicate();
        break;
    }
    case MPIScanTaskState::Communicating:
    {
        trace_file->trace(this, "communicating", "unpacking");
        state = static_cast<int>(MPIScanTaskState::Unpacking);
	unpack();
        break;
    }
    case MPIScanTaskState::Unpacking:
    {
        trace_file->trace(this, "unpacking", "waiting");
        state = static_cast<int>(MPIScanTaskState::Waiting);
        break;
    }

    default:
        ERROR("MPIScanTask in an invalid state.");
    }
}

void
MPIScanTask::pack()
{
    auto msg = reduce_buffers.get_fresh_buffer();
    acKernelPackData(stream, vba, input_regions[0].position, input_regions[0].dims,
                             msg->real_data, msg->single_data, msg->half_data, input_regions[0].memory.fields.data(),
                             input_regions[0].memory.fields.size());
}

void
MPIScanTask::unpack()
{

    auto msg = reduce_buffers.get_current_buffer();
    acKernelUnpackData(stream, msg->real_data, msg->single_data, msg->half_data, output_region.position, output_region.dims,
                               vba, output_region.memory.fields.data(),
        	    		output_region.memory.fields.size());
}

void
MPIScanTask::communicate()
{
   auto msg = reduce_buffers.get_current_buffer();
   check_mpi_device_buffer("MPI_Iexscan",name,&msg->real_data[0],msg->real_length*sizeof(AcReal),-1,-1);
   ERRCHK_ALWAYS(MPI_Iexscan(MPI_IN_PLACE,&msg->real_data[0],msg->real_length,AC_REAL_MPI_TYPE,MPI_SUM,scan_comm,&msg->requests[0]) == MPI_SUCCESS);
}

AcSubCommunicators
dup_sub_comms()
{
       AcSubCommunicators sub_comms{};
       const auto ac_sub_comms = acGridMPISubComms();
       MPI_Comm_dup(ac_sub_comms.all,&sub_comms.all);
       MPI_Comm_dup(ac_sub_comms.x,&sub_comms.x);
       MPI_Comm_dup(ac_sub_comms.y,&sub_comms.y);
       MPI_Comm_dup(ac_sub_comms.z,&sub_comms.z);
       MPI_Comm_dup(ac_sub_comms.xy,&sub_comms.xy);
       MPI_Comm_dup(ac_sub_comms.xz,&sub_comms.xz);
       MPI_Comm_dup(ac_sub_comms.yz,&sub_comms.yz);
       return sub_comms;
}

static void
free_dup_sub_comms(AcSubCommunicators& sub_comms)
{
       // Frees what dup_sub_comms created; the reverse_* members are never duplicated
       // and stay zero-initialized, which the check below skips as well.
       MPI_Comm* comms[] = {&sub_comms.all, &sub_comms.x,  &sub_comms.y, &sub_comms.z,
                            &sub_comms.xy,  &sub_comms.xz, &sub_comms.yz};
       for (MPI_Comm* comm : comms) {
               if (*comm != MPI_COMM_NULL && *comm != MPI_Comm{})
                       MPI_Comm_free(comm); // sets *comm to MPI_COMM_NULL
       }
}

ReduceTask::ReduceTask(AcTaskDefinition op, int order_, int region_tag, const Volume start, const Volume nn, Device device_,
                         std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_, const bool split_halos)
    : Task(order_,
           {Region(RegionFamily::Compute_input, region_tag,  BOUNDARY_NONE, op.computes_on_halos, start, nn, op.halo_sizes, {std::vector<Field>(op.fields_in, op.fields_in + op.num_fields_in),op.profiles_in, op.num_profiles_in ,op.outputs_in,  op.num_outputs_in},3,op.red_black_state)},
           Region(RegionFamily::Compute_output, region_tag, BOUNDARY_NONE, op.computes_on_halos, start, nn, op.halo_sizes, {std::vector<Field>(op.fields_out, op.fields_out + op.num_fields_out),op.profiles_reduce_out,op.num_profiles_reduce_out,op.outputs_out, op.num_outputs_out},3,op.red_black_state),
           op, device_, swap_offset_)
{
    stream = acquire_stream(device, true);
    ERRCHK_ALWAYS(!(op.num_profiles_in  == 0 && op.num_outputs_in  == 0));
    ERRCHK_ALWAYS(!(op.num_profiles_reduce_out == 0 && op.num_outputs_out == 0));
    ERRCHK_ALWAYS(op.num_profiles_reduce_out == op.num_profiles_in);
    ERRCHK_ALWAYS(op.num_outputs_out  == op.num_outputs_in);

    const auto& input_region = input_regions[0];

    //TP: only if the halos of the profiles are reduced in tasks of their own (see TASKTYPE_REDUCE in task_definitions_to_tasks),
    //    otherwise this task reduces the whole profiles
    if(!split_halos) {}
    else if(kernel_reduces_only_profiles(PROFILE_X,op.analysis_info))
	    reduces_only_prof = PROFILE_X;
    else if(kernel_reduces_only_profiles(PROFILE_Y,op.analysis_info))
	    reduces_only_prof = PROFILE_Y;
    else if(kernel_reduces_only_profiles(PROFILE_Z,op.analysis_info))
	    reduces_only_prof = PROFILE_Z;

    syncVBA();
    nothing_to_communicate = input_region.memory.profiles.size() == 0;
    if(!nothing_to_communicate)
    {
	    sub_comms[0] = dup_sub_comms();
	    sub_comms[1] = dup_sub_comms();
	    sub_comms[2] = dup_sub_comms();
    }
    cuda_aware_mpi_for_profiles = ac_get_info()[AC_use_cuda_aware_mpi] && ac_get_info()[AC_use_cuda_aware_mpi_for_profile_reductions];
    const auto& reduce_outputs = input_region.memory.reduce_outputs;
    for(size_t i = 0; i < reduce_outputs.size(); ++i)
    {
	    if(reduce_outputs[i].type == AC_REAL_TYPE)   nothing_to_communicate &= !real_output_is_global[reduce_outputs[i].variable];
	    if(reduce_outputs[i].type == AC_INT_TYPE)    nothing_to_communicate &= !int_output_is_global[reduce_outputs[i].variable];
#if AC_DOUBLE_PRECISION
	    if(reduce_outputs[i].type == AC_FLOAT_TYPE)  nothing_to_communicate &= !float_output_is_global[reduce_outputs[i].variable];
#endif
    }
   reduces_profiles = input_regions[0].memory.profiles.size() > 0;

    name   = "Reduce " + std::to_string(order_) + ".(" + std::to_string(output_region.id.x) + "," +
           std::to_string(output_region.id.y) + "," + std::to_string(output_region.id.z) + ")";
    for(int i = 0; i < NUM_OUTPUTS+NUM_PROFILES; ++i)
    {
      requests[i] = MPI_REQUEST_NULL;
    }
    batched_setup();
    task_type = TASKTYPE_REDUCE;
}

static MPI_Op to_mpi_op(const AcReduceOp op);

//IK: the profile reductions are batched. All profiles of this task are transposed, then reduced with one
//    segmented reduce into batch_d_out (one value per segment, profiles of the same type next to each other).
//    batch_d_out is copied to the host in one copy (unless CUDA-aware), reduced with one MPI_Iallreduce per
//    profile type and then written back to the profile buffers with one scatter kernel.
//IK: the bounds of the reduction of one profile, the same as in reduce()
void
ReduceTask::batched_set_bounds(BatchedProfile& bp, const AcReduceBuffer& buf)
{
	const auto nn = acGetLocalNN(acDeviceGetLocalConfig(device));
	const int id  = get_id();
	const auto n_size =
		reduces_only_prof == PROFILE_X ? nn.x :
		reduces_only_prof == PROFILE_Y ? nn.y :
		reduces_only_prof == PROFILE_Z ? nn.z :
		0;
		if(on_halos())
		{
			const size_t offset    = id == 0 ? NGHOST : id == 1 ? NGHOST+n_size : 0;
			const size_t data_size = id == 0 ? n_size : NGHOST;
			bp.dst_offset = offset;
			bp.start = (Volume)
			{
				reduces_only_prof == PROFILE_X ? offset : 0,
				reduces_only_prof == PROFILE_Y ? offset : 0,
				reduces_only_prof == PROFILE_Z ? offset : 0
			};
			bp.end = bp.start + (Volume)
			{
				reduces_only_prof == PROFILE_X ? data_size : buf.src.shape.x,
				reduces_only_prof == PROFILE_Y ? data_size : buf.src.shape.y,
				reduces_only_prof == PROFILE_Z ? data_size : buf.src.shape.z
			};
			bp.transposed_start = (Volume){0,0,offset};
			bp.transposed_end   = (Volume){buf.transposed.shape.x,buf.transposed.shape.y,offset+data_size};
		}
		else
		{
			bp.dst_offset       = 0;
			bp.start            = (Volume){0,0,0};
			bp.end              = acGetVolumeFromShape(buf.src.shape);
			bp.transposed_start = (Volume){0,0,0};
			bp.transposed_end   = acGetVolumeFromShape(buf.transposed.shape);
		}
}

//TP: the transposed buffers are slices of a common pool that is reallocated when any of them has to grow or shrink,
//    and their shapes depend on the reduction tile of the last writer (see acVBAGetProfileReduceBuffer).
//    So the base of the segmented reduce and the segment offsets are recomputed whenever the buffers have changed
void
ReduceTask::batched_update_layout()
{
	//TP: there is no segmented reduce on CPUs (see batched_reduce)
	if(AC_CPU_BUILD) return;
	//TP: first make every slice large enough: growing one moves all of them, so after this no fetch reallocates the pool
	for(const auto& bp : batch_profiles) acDeviceGetProfileReduceBuffer(device,bp.prof);
	std::vector<AcReduceBuffer> bufs;
	bool changed = batch_layout.size() != batch_profiles.size();
	for(size_t i = 0; i < batch_profiles.size(); ++i)
	{
		bufs.push_back(acDeviceGetProfileReduceBuffer(device,batch_profiles[i].prof));
		const auto& buf = bufs.back();
		ERRCHK_ALWAYS(buf.transposed.data != NULL);
		if(changed) continue;
		const auto& old = batch_layout[i];
		changed = old.transposed.data != buf.transposed.data ||
			  !(acGetVolumeFromShape(old.transposed.shape) == acGetVolumeFromShape(buf.transposed.shape)) || old.transposed.shape.w != buf.transposed.shape.w ||
			  !(acGetVolumeFromShape(old.src.shape) == acGetVolumeFromShape(buf.src.shape));
	}
	if(!changed) return;
	const AcReal* base = NULL;
	for(const auto& buf : bufs)
		if(base == NULL || buf.transposed.data < base) base = buf.transposed.data;
	batch_d_in = base;
	std::vector<size_t> h_begin(batch_total), h_end(batch_total);
	for(size_t i = 0; i < batch_profiles.size(); ++i)
	{
		auto& bp = batch_profiles[i];
		const size_t count = bp.count;
		batched_set_bounds(bp,bufs[i]);
		//TP: the number of values is that of the profile, independent of the tile
		ERRCHK_ALWAYS(acGetProfileReduceNumSegments(bp.prof,bufs[i],bp.transposed_start,bp.transposed_end) == count);
		acGetProfileReduceSegmentOffsets(bp.prof,bufs[i],bp.transposed_start,bp.transposed_end,base,&h_begin[bp.out_offset],&h_end[bp.out_offset]);
	}
	ERRCHK_CUDA_ALWAYS(acMemcpy((void*)batch_d_begin,h_begin.data(),batch_total*sizeof(size_t),cudaMemcpyHostToDevice));
	ERRCHK_CUDA_ALWAYS(acMemcpy((void*)batch_d_end,  h_end.data(),  batch_total*sizeof(size_t),cudaMemcpyHostToDevice));
	//TP: the temporary storage of cub depends on the offsets
	batch_tmp_bytes = 0;
	batch_layout = bufs;
}

void
ReduceTask::batched_setup()
{
    const auto& reduce_outputs = input_regions[0].memory.reduce_outputs;
    // Scalars: group the global outputs by (type, op)
    for(size_t i = 0; i < reduce_outputs.size(); ++i)
    {
	  const auto& out = reduce_outputs[i];
	  const int var = out.variable;
	  bool global = false;
	  if(out.type == AC_REAL_TYPE)  global = real_output_is_global[var];
	  if(out.type == AC_INT_TYPE)   global = int_output_is_global[var];
#if AC_DOUBLE_PRECISION
	  if(out.type == AC_FLOAT_TYPE) global = float_output_is_global[var];
#endif
	  if(!global) continue;
	  bool found = false;
	  for(auto& g : scalar_groups)
	  {
		  if(g.type == out.type && g.op == out.op) { g.outputs.push_back(i); found = true; break; }
	  }
	  if(!found) scalar_groups.push_back(ScalarGroup{out.type,out.op,{i},0});
    }
    size_t n_real = 0, n_int = 0;
#if AC_DOUBLE_PRECISION
    size_t n_float = 0;
#endif
    for(auto& g : scalar_groups)
    {
	  if(g.type == AC_REAL_TYPE)  { g.offset = n_real;  n_real  += g.outputs.size(); }
	  if(g.type == AC_INT_TYPE)   { g.offset = n_int;   n_int   += g.outputs.size(); }
#if AC_DOUBLE_PRECISION
	  if(g.type == AC_FLOAT_TYPE) { g.offset = n_float; n_float += g.outputs.size(); }
#endif
    }
    ERRCHK_ALWAYS(scalar_groups.size() <= (size_t)NUM_OUTPUTS);
    scalar_buf_real.resize(n_real);
    scalar_buf_int.resize(n_int);
#if AC_DOUBLE_PRECISION
    scalar_buf_float.resize(n_float);
#endif

    if constexpr (NUM_PROFILES != 0)
    {
	const auto& profiles = input_regions[0].memory.profiles;
	if(profiles.size() == 0) return;
	const auto nn = acGetLocalNN(acDeviceGetLocalConfig(device));
	const int id  = get_id();
	const auto n_size =
		reduces_only_prof == PROFILE_X ? nn.x :
		reduces_only_prof == PROFILE_Y ? nn.y :
		reduces_only_prof == PROFILE_Z ? nn.z :
		0;
	const AcSubCommunicators correct_sub_comms = sub_comms[id+1];
	auto comm_of = [&](const Profile prof) -> MPI_Comm
	{
		return
		prof_types[prof] == PROFILE_X ? correct_sub_comms.yz :
		prof_types[prof] == PROFILE_Y ? correct_sub_comms.xz :
		prof_types[prof] == PROFILE_Z ? correct_sub_comms.xy :
		(prof_types[prof] == PROFILE_XY || prof_types[prof] == PROFILE_YX) ? correct_sub_comms.z :
		(prof_types[prof] == PROFILE_XZ || prof_types[prof] == PROFILE_ZX) ? correct_sub_comms.y :
		(prof_types[prof] == PROFILE_YZ || prof_types[prof] == PROFILE_ZY) ? correct_sub_comms.x :
		MPI_COMM_NULL;
	};
	// Profiles of the same type (= same communicator) next to each other
	std::vector<Profile> sorted(profiles.begin(),profiles.end());
	std::stable_sort(sorted.begin(),sorted.end(),[](const Profile a, const Profile b){ return prof_types[a] < prof_types[b]; });

	size_t out_offset = 0;
	for(const auto prof : sorted)
	{
		const auto buf = acDeviceGetProfileReduceBuffer(device,prof);
		BatchedProfile bp{};
		bp.prof = prof;
		batched_set_bounds(bp,buf);
		bp.out_offset = out_offset;
		// The number of values of the profile that this task communicates
		const size_t data_size = !on_halos() ? prof_count(prof,as_size_t(acDeviceGetLocalConfig(acGridGetDevice())[AC_mlocal])) :
					 id == 0 ? n_size : NGHOST;
		//TP: on CPUs the scratchpads hold the reduced profiles already (see batched_reduce)
		bp.count      = AC_CPU_BUILD ? data_size : acGetProfileReduceNumSegments(prof,buf,bp.transposed_start,bp.transposed_end);
		if(bp.count != data_size)
		{
			fprintf(stderr,"Batched profile reductions: profile %d gives %zu segments but %zu values are communicated\n",(int)prof,bp.count,data_size);
			ERRCHK_ALWAYS(bp.count == data_size);
		}
		out_offset += bp.count;
		if(bp.count > batch_max_count) batch_max_count = bp.count;

		const MPI_Comm comm = comm_of(prof);
		if(batch_groups.empty() || batch_groups.back().comm != comm)
			batch_groups.push_back(BatchedGroup{comm,bp.out_offset,0,NULL});
		batch_groups.back().count += bp.count;
		batch_profiles.push_back(bp);
	}
	batch_total = out_offset;
	ERRCHK_ALWAYS(batch_groups.size() <= (size_t)NUM_PROFILES);

	ERRCHK_CUDA_ALWAYS(acMalloc((void**)&batch_d_out,   batch_total*sizeof(AcReal)));
	ERRCHK_CUDA_ALWAYS(acMalloc((void**)&batch_d_begin, batch_total*sizeof(size_t)));
	ERRCHK_CUDA_ALWAYS(acMalloc((void**)&batch_d_end,   batch_total*sizeof(size_t)));
	batched_update_layout();
	if(!cuda_aware_mpi_for_profiles)
		ERRCHK_CUDA_ALWAYS(acMallocHost((void**)&batch_h_out,batch_total*sizeof(AcReal)));
	ERRCHK_CUDA_ALWAYS(acMallocHost((void**)&batch_h_desc,batch_profiles.size()*sizeof(AcProfileScatter)));
	ERRCHK_CUDA_ALWAYS(acMalloc((void**)&batch_d_desc,     batch_profiles.size()*sizeof(AcProfileScatter)));
    }
}

void
ReduceTask::batched_reduce()
{
    if(batch_total == 0) return;
    if(AC_CPU_BUILD)
    {
	    //TP: on CPUs the scratchpad of a profile holds the reduced profile laid out like the profile itself
	    for(const auto& bp : batch_profiles)
	    {
		    const auto buf = acDeviceGetProfileReduceBuffer(device,bp.prof);
		    memcpy(batch_d_out + bp.out_offset,buf.src.data + bp.dst_offset,bp.count*sizeof(AcReal));
	    }
	    return;
    }
    batched_update_layout();
    for(size_t i = 0; i < batch_profiles.size(); ++i)
	    acTransposeProfileWithBounds(batch_profiles[i].prof,batch_layout[i],stream,batch_profiles[i].start,batch_profiles[i].end);
    acSegmentedReduceBatched(stream,batch_d_in,batch_total,batch_d_begin,batch_d_end,batch_d_out,&batch_tmp,&batch_tmp_size,&batch_tmp_bytes);
}

//TP: the first destination of the group if the destinations of its profiles follow each other without gaps, otherwise NULL.
//    Holds for the reductions over the whole domain when the profile buffers of the group are adjacent in ProfileBufferArray::in_pool,
//    not for reductions on the halos (only parts of the profiles) or if only some of the profiles have been swapped
AcReal*
ReduceTask::contiguous_destination(const BatchedGroup& group)
{
    AcReal* first = NULL;
    AcReal* next  = NULL;
    for(const auto& bp : batch_profiles)
    {
	    if(bp.out_offset < group.out_offset || bp.out_offset >= group.out_offset + group.count) continue;
	    AcReal* dst = acDeviceGetProfileBuffer(device,bp.prof) + bp.dst_offset;
	    if(!first) first = dst;
	    else if(dst != next) return NULL;
	    next = dst + bp.count;
    }
    return first;
}

void
ReduceTask::batched_communicate()
{
    //TP: the profile buffers are swapped, so the destinations are looked up now (as also batched_load does)
    for(auto& group : batch_groups) group.dst = contiguous_destination(group);
    for(size_t g = 0; g < batch_groups.size(); ++g)
    {
	    const auto& group = batch_groups[g];
	    AcReal* buffer = (cuda_aware_mpi_for_profiles ? batch_d_out : batch_h_out) + group.out_offset;
	    const size_t bytes = group.count*sizeof(AcReal);
	    if(cuda_aware_mpi_for_profiles && group.dst)
	    {
		    //TP: the destinations of the group are contiguous: MPI writes the results directly into the profiles, no scatter needed
		    check_mpi_device_buffer("MPI_Iallreduce (batched profiles, send)",name,buffer,bytes,-1,-1);
		    check_mpi_device_buffer("MPI_Iallreduce (batched profiles, recv)",name,group.dst,bytes,-1,-1);
		    MPI_Iallreduce(buffer,group.dst,(int)group.count,AC_REAL_MPI_TYPE,MPI_SUM,group.comm,&requests[NUM_OUTPUTS + g]);
		    continue;
	    }
	    if(cuda_aware_mpi_for_profiles) check_mpi_device_buffer("MPI_Iallreduce (batched profiles)",name,buffer,bytes,-1,-1);
	    MPI_Iallreduce(MPI_IN_PLACE,buffer,(int)group.count,AC_REAL_MPI_TYPE,MPI_SUM,group.comm,&requests[NUM_OUTPUTS + g]);
    }
    const auto grid_comm = acGridMPIComm();
    for(size_t g = 0; g < scalar_groups.size(); ++g)
    {
	    const auto& sg = scalar_groups[g];
	    const int n = (int)sg.outputs.size();
	    if(sg.type == AC_REAL_TYPE)
	    {
		    for(int k = 0; k < n; ++k) scalar_buf_real[sg.offset+k] = local_res_real[sg.outputs[k]];
		    MPI_Iallreduce(MPI_IN_PLACE,&scalar_buf_real[sg.offset],n,AC_REAL_MPI_TYPE,to_mpi_op(sg.op),grid_comm,&requests[g]);
	    }
	    if(sg.type == AC_INT_TYPE)
	    {
		    for(int k = 0; k < n; ++k) scalar_buf_int[sg.offset+k] = local_res_int[sg.outputs[k]];
		    MPI_Iallreduce(MPI_IN_PLACE,&scalar_buf_int[sg.offset],n,MPI_INT,to_mpi_op(sg.op),grid_comm,&requests[g]);
	    }
#if AC_DOUBLE_PRECISION
	    if(sg.type == AC_FLOAT_TYPE)
	    {
		    for(int k = 0; k < n; ++k) scalar_buf_float[sg.offset+k] = local_res_float[sg.outputs[k]];
		    MPI_Iallreduce(MPI_IN_PLACE,&scalar_buf_float[sg.offset],n,MPI_FLOAT,to_mpi_op(sg.op),grid_comm,&requests[g]);
	    }
#endif
    }
}

void
ReduceTask::batched_load()
{
    for(const auto& sg : scalar_groups)
    {
	    const size_t n = sg.outputs.size();
	    if(sg.type == AC_REAL_TYPE)  for(size_t k = 0; k < n; ++k) local_res_real[sg.outputs[k]]  = scalar_buf_real[sg.offset+k];
	    if(sg.type == AC_INT_TYPE)   for(size_t k = 0; k < n; ++k) local_res_int[sg.outputs[k]]   = scalar_buf_int[sg.offset+k];
#if AC_DOUBLE_PRECISION
	    if(sg.type == AC_FLOAT_TYPE) for(size_t k = 0; k < n; ++k) local_res_float[sg.outputs[k]] = scalar_buf_float[sg.offset+k];
#endif
    }
    if(batch_total == 0) return;
    //TP: the groups with contiguous destinations (see batched_communicate) are copied directly into the profiles (or MPI wrote them there already),
    //    the others go through batch_d_out and the scatter kernel
    std::vector<AcProfileScatter> desc;
    for(const auto& group : batch_groups)
    {
	    if(group.dst)
	    {
		    if(!cuda_aware_mpi_for_profiles)
			    ERRCHK_CUDA(acMemcpyAsync(group.dst,batch_h_out + group.out_offset,group.count*sizeof(AcReal),cudaMemcpyDefault,stream));
		    continue;
	    }
	    if(!cuda_aware_mpi_for_profiles)
		    ERRCHK_CUDA(acMemcpyAsync(batch_d_out + group.out_offset,batch_h_out + group.out_offset,group.count*sizeof(AcReal),cudaMemcpyDefault,stream));
	    for(const auto& bp : batch_profiles)
		    if(bp.out_offset >= group.out_offset && bp.out_offset < group.out_offset + group.count)
			    desc.push_back(AcProfileScatter{acDeviceGetProfileBuffer(device,bp.prof) + bp.dst_offset,bp.out_offset,bp.count});
    }
    if(desc.empty()) return;
    bool changed = desc.size() != batch_desc_uploaded.size();
    for(size_t i = 0; !changed && i < desc.size(); ++i)
	    changed = desc[i].dst != batch_desc_uploaded[i].dst || desc[i].src_offset != batch_desc_uploaded[i].src_offset || desc[i].count != batch_desc_uploaded[i].count;
    if(changed)
    {
	    memcpy(batch_h_desc,desc.data(),desc.size()*sizeof(AcProfileScatter));
	    ERRCHK_CUDA(acMemcpyAsync(batch_d_desc,batch_h_desc,desc.size()*sizeof(AcProfileScatter),cudaMemcpyHostToDevice,stream));
	    batch_desc_uploaded = desc;
    }
    size_t max_count = 0;
    for(const auto& d : desc) max_count = std::max(max_count,d.count);
    acScatterProfiles(stream,batch_d_out,batch_d_desc,desc.size(),max_count);
}

bool
ReduceTask::test()
{
    switch (static_cast<ReduceState>(state)) {
    case ReduceState::Reducing: {
        return poll_stream();
    }
    case ReduceState::Transferring: {
        return poll_stream();
    }
    case ReduceState::Loading: {
        return poll_stream();
    }
    case ReduceState::Communicating: {
	return mpi_test_all((size_t)NUM_OUTPUTS+NUM_PROFILES,requests);
    }
    default: {
        ERROR("ReduceTask in an invalid state.");
        return false;
    }
    }
}

ReduceTask::~ReduceTask()
{
    if (mpi_finalized()) return;
    for (auto& comms : sub_comms) free_dup_sub_comms(comms);
    if(batch_d_out)   acFree(batch_d_out);
    if(batch_d_begin) acFree(batch_d_begin);
    if(batch_d_end)   acFree(batch_d_end);
    if(batch_d_desc)  acFree(batch_d_desc);
    if(batch_tmp)     acFree(batch_tmp);
    if(batch_h_out)   acFreeHost(batch_h_out);
    if(batch_h_desc)  acFreeHost(batch_h_desc);
}

void
ReduceTask::reduce()
{
	const auto& reduce_outputs = input_regions[0].memory.reduce_outputs;
	batched_reduce();
    	for(size_t i = 0; i < reduce_outputs.size(); ++i)
    	{
	    const auto var    = reduce_outputs[i].variable;
	    const auto op     = reduce_outputs[i].op;
	    const auto kernel = reduce_outputs[i].kernel;
	    if(reduce_outputs[i].type == AC_REAL_TYPE)
	    	acDeviceFinishReduceRealStream(device,stream,&local_res_real[i],kernel,op,(AcRealOutputParam)var);
	    else if(reduce_outputs[i].type == AC_INT_TYPE)
	    	acDeviceFinishReduceIntStream(device,stream,&local_res_int[i],kernel,op,(AcIntOutputParam)var);
#if AC_DOUBLE_PRECISION
	    else if(reduce_outputs[i].type == AC_FLOAT_TYPE)
	    	acDeviceFinishReduceFloatStream(device,stream,&local_res_float[i],kernel,op,(AcFloatOutputParam)var);
#endif
	    else if(reduce_outputs[i].type == AC_PROF_TYPE) {}
	    else
	    {
		    fprintf(stderr,"Unknown variable type: %d\n",reduce_outputs[i].type);
		    exit(EXIT_FAILURE);
	    }
    	}
}

static MPI_Op
to_mpi_op(const AcReduceOp op)
{
	switch(op)
	{
		case(AC_REDUCE_OP_SUM):
			return MPI_SUM;
		case(AC_REDUCE_OP_MIN):
			return MPI_MIN;
		case(AC_REDUCE_OP_MAX):
			return MPI_MAX;
		case(AC_REDUCE_OP_NO_REDUCE):
			fatal("%s","Should not call to_mpi_op for AC_REDUCE_OP_NO_REDUCE\n");
	}
	fatal("%s","No mapping from AcReduceOp to MPI_Op\n");
}

void
ReduceTask::transfer_to_host()
{
   if(batch_total > 0) ERRCHK_CUDA(acMemcpyAsync(batch_h_out,batch_d_out,batch_total*sizeof(AcReal),cudaMemcpyDefault,stream));
}

bool
ReduceTask::on_halos()
{
	return
          reduces_only_prof == PROFILE_X  ||
          reduces_only_prof == PROFILE_Y  ||
          reduces_only_prof == PROFILE_Z ;
}
int
ReduceTask::get_id()
{
	return
          reduces_only_prof == PROFILE_X ? output_region.id.x :
          reduces_only_prof == PROFILE_Y ? output_region.id.y :
          reduces_only_prof == PROFILE_Z ? output_region.id.z :
          -1;
}

void
ReduceTask::communicate()
{
   batched_communicate();
}
void
ReduceTask::load_outputs()
{
	batched_load();
	const auto& reduce_outputs = input_regions[0].memory.reduce_outputs;
    	for(size_t i = 0; i < reduce_outputs.size(); ++i)
    	{
	    const int var = reduce_outputs[i].variable;
	    if(reduce_outputs[i].type == AC_REAL_TYPE)
	    {
		auto val = local_res_real[i];
		if(reduce_outputs[i].postprocess_op == AC_RMS)
		{
			const auto nn = (real_output_is_global[var]) ? get_grid_nn() : get_local_nn();
			const int N = nn.x*nn.y*nn.z;
			val = sqrt(val/N);
		}
		else if(reduce_outputs[i].postprocess_op == AC_POSTPROCESS_SQRT)
		{
			val = sqrt(val);
		}
	    	acDeviceSetOutput(device,(AcRealOutputParam)var,val);
		acLoadRealReduceRes(stream,(AcRealOutputParam)var,&val);
	    }
	    else if(reduce_outputs[i].type == AC_INT_TYPE)
	    {
		auto val = local_res_int[i];
	    	acDeviceSetOutput(device,(AcIntOutputParam)var,val);
	    	acLoadIntReduceRes(stream,(AcIntOutputParam)var,&val);
	    }
#if AC_DOUBLE_PRECISION
	    else if(reduce_outputs[i].type == AC_FLOAT_TYPE)
	    {
		auto val = local_res_float[i];
		if(reduce_outputs[i].postprocess_op == AC_RMS)
		{
			const auto nn = (float_output_is_global[var]) ? get_grid_nn() : get_local_nn();
			const float N = float(nn.x*nn.y*nn.z);
			val = sqrt(val/N);
		}
		else if(reduce_outputs[i].postprocess_op == AC_POSTPROCESS_SQRT)
		{
			val = sqrt(val);
		}
	    	acDeviceSetOutput(device,(AcFloatOutputParam)var,val);
	    	acLoadFloatReduceRes(stream,(AcFloatOutputParam)var,&val);
	    }
#endif
	    else if(reduce_outputs[i].type == AC_PROF_TYPE)
	    	;
	    else
	    {
	    	fprintf(stderr,"Unknown reduce output type: %ld,%d\n",i,reduce_outputs[i].type);
		exit(EXIT_FAILURE);
	    }
    	}
}

void
ReduceTask::advance(const TraceFile* trace_file)
{
    switch (static_cast<ReduceState>(state)) {
    case ReduceState::Waiting:
        trace_file->trace(this, "waiting", "reducing");
        t_load.collect("reduce 5 load+scatter " + name);
        t_total.wall_start();
        t_reduce.start(stream);
        reduce();
        t_reduce.stop(stream);
        state = static_cast<int>(ReduceState::Reducing);
        break;
    case ReduceState::Reducing:
    {
	t_reduce.collect("reduce 2 local reduce " + name);
	if(nothing_to_communicate)
	{
        	trace_file->trace(this, "reducing", "waiting");
        	state = static_cast<int>(ReduceState::Waiting);
		t_load.start(stream);
		load_outputs();
		t_load.stop(stream);
		t_total.wall_stop("reduce 1 total (wall, without load) " + name);
        	break;
	}
	else if(!cuda_aware_mpi_for_profiles)
	{
        	trace_file->trace(this, "reducing", "transferring");
        	state = static_cast<int>(ReduceState::Transferring);
		t_host.start(stream);
		transfer_to_host();
		t_host.stop(stream);
        	break;
	}
	else
	{
        	trace_file->trace(this, "reducing", "communicating");
        	state = static_cast<int>(ReduceState::Communicating);
		t_comm.wall_start();
		communicate();
        	break;
	}
    }
    case ReduceState::Transferring:
    {
        t_host.collect("reduce 3 device to host " + name);
        trace_file->trace(this, "tranferring", "communicating");
        state = static_cast<int>(ReduceState::Communicating);
	t_comm.wall_start();
	communicate();
        break;
    }
    case ReduceState::Communicating:
    {
        t_comm.wall_stop("reduce 4 MPI (wall) " + name);
        trace_file->trace(this, "communicating", "loading");
        state = static_cast<int>(ReduceState::Loading);
	t_load.start(stream);
	load_outputs();
	t_load.stop(stream);
        break;
    }

    case ReduceState::Loading:
    {
        t_load.collect("reduce 5 load+scatter " + name);
        t_total.wall_stop("reduce 1 total (wall) " + name);
        trace_file->trace(this, "loading", "waiting");
        state = static_cast<int>(ReduceState::Waiting);
        break;
    }

    default:
        ERROR("ReduceTask in an invalid state.");
    }
}



BoundaryConditionTask::BoundaryConditionTask(
    AcTaskDefinition op, int3 boundary_normal_, int order_, int region_tag, const Volume start, const Volume nn, Device device_,
    std::array<bool, NUM_VTXBUF_HANDLES+NUM_PROFILES> swap_offset_)
    : Task(order_,
           {Region(RegionFamily::Exchange_input, region_tag,  BOUNDARY_NONE, BOUNDARY_NONE, start, nn,op.halo_sizes, {std::vector<Field>(op.fields_in, op.fields_in + op.num_fields_in)  ,op.profiles_in , op.num_profiles_in , op.outputs_in,  op.num_outputs_in},3,op.red_black_state)},
           Region(RegionFamily::Exchange_output, region_tag, BOUNDARY_NONE, BOUNDARY_NONE, start, nn,op.halo_sizes, {std::vector<Field>(op.fields_out, op.fields_out + op.num_fields_out),op.profiles_reduce_out, op.num_profiles_reduce_out, op.outputs_out, op.num_outputs_out},3,op.red_black_state),
           op, device_, swap_offset_),
       boundary_normal(boundary_normal_),
       fieldwise(op.fieldwise)
{
    // Create stream for boundary condition task
    stream = acquire_stream(device, true);
    syncVBA();


    const auto local_config = acDeviceGetLocalConfig(device);
    acAnalysisBCInfo x_info =
	    		  boundary_normal.x == -1 ? acAnalysisGetBCInfo(local_config,op.kernel_enum,BOUNDARY_X_BOT) :
	    		  boundary_normal.x == 1  ? acAnalysisGetBCInfo(local_config,op.kernel_enum,BOUNDARY_X_TOP) :
	    		  (acAnalysisBCInfo){false,false};
    acAnalysisBCInfo y_info =
	    		  boundary_normal.y == -1 ? acAnalysisGetBCInfo(local_config,op.kernel_enum,BOUNDARY_Y_BOT) :
	    		  boundary_normal.y == 1  ? acAnalysisGetBCInfo(local_config,op.kernel_enum,BOUNDARY_Y_TOP) :
	    		  (acAnalysisBCInfo){false,false};
    acAnalysisBCInfo z_info =
	    		  boundary_normal.z == -1 ? acAnalysisGetBCInfo(local_config,op.kernel_enum,BOUNDARY_Z_BOT) :
	    		  boundary_normal.z == 1  ? acAnalysisGetBCInfo(local_config,op.kernel_enum,BOUNDARY_Z_TOP) :
	    		  (acAnalysisBCInfo){false,false};




    boundary_dims = {
        boundary_normal.x == 0 ? output_region.dims.x : 1,
        boundary_normal.y == 0 ? output_region.dims.y : 1,
        boundary_normal.z == 0 ? output_region.dims.z : 1,
    };
    ERRCHK_ALWAYS(local_config[AC_dimension_inactive].x || output_region.halo.x > 0);
    ERRCHK_ALWAYS(local_config[AC_dimension_inactive].y || output_region.halo.y > 0);
    ERRCHK_ALWAYS(local_config[AC_dimension_inactive].z || output_region.halo.z > 0);

    ERRCHK_ALWAYS(boundary_dims.x > 0);
    ERRCHK_ALWAYS(boundary_dims.y > 0);
    ERRCHK_ALWAYS(boundary_dims.z > 0);

    auto& input_region = input_regions[0];

    // TODO: input_region is now set twice, overwritten here
    auto input_fields = input_region.memory.fields;

    const int3 translation = int3{(int)(output_region.dims.x + 1) * (-boundary_normal.x),
                            (int)(output_region.dims.y + 1) * (-boundary_normal.y),
                            (int)(output_region.dims.z + 1) * (-boundary_normal.z)};
    input_region = Region(output_region.translate(translation));
    input_region.memory.fields = input_fields;
    const auto ghosts = op.halo_sizes;

    if(boundary_normal.x == -1 && x_info.larger_input)
    	input_region.position.x -= ghosts.x;
    if(boundary_normal.x == 1 && x_info.larger_input)
    	input_region.dims.x += ghosts.x;

    if(boundary_normal.y == -1 && y_info.larger_input)
    	output_region.position.y -= ghosts.y;
    if(boundary_normal.y == 1  && y_info.larger_input)
    	input_region.dims.y += ghosts.y;

    if(boundary_normal.z == -1 && z_info.larger_input)
    	input_region.position.z -= ghosts.z;
    if(boundary_normal.z == 1  && z_info.larger_input)
    	input_region.dims.z += ghosts.z;

    if(boundary_normal.x == -1 && x_info.larger_output)
    	output_region.dims.x += 1;
    if(boundary_normal.x == 1  && x_info.larger_output)
    	output_region.position.x -= 1;

    if(boundary_normal.y == -1 && y_info.larger_output)
    	output_region.dims.y += 1;
    if(boundary_normal.x == 1  && y_info.larger_output)
    	output_region.position.y -= 1;

    if(boundary_normal.z == -1 && z_info.larger_output)
    	output_region.dims.z += 1;
    if(boundary_normal.z == 1  && z_info.larger_output)
    	output_region.position.z -= 1;

    ERRCHK_ALWAYS(output_region.dims.x > 0);
    ERRCHK_ALWAYS(output_region.dims.y > 0);
    ERRCHK_ALWAYS(output_region.dims.z > 0);


    std::string kernel_name = std::string(kernel_names[op.kernel_enum]);
    name = "Boundary condition " + kernel_name + " " + std::to_string(order_) + ".(" +
           std::to_string(output_region.id.x) + "," + std::to_string(output_region.id.y) + "," +
           std::to_string(output_region.id.z) + ")" + ".(" + std::to_string(boundary_normal.x) +
           "," + std::to_string(boundary_normal.y) + "," + std::to_string(boundary_normal.z) + ")";
    task_type = TASKTYPE_BOUNDCOND;
    params = KernelParameters{op.kernel_enum, stream, 0, output_region.position,
                              output_region.position + output_region.dims, op.load_kernel_params_func};
}


void
BoundaryConditionTask::populate_boundary_region()
{
     const auto nmin = to_volume(ac_get_info()[AC_nmin]);
     const auto ghost = output_region.halo;
     const auto nn = output_region.comp_dims;

     if(fieldwise)
     {
     	for (auto variable : output_region.memory.fields) {
     		params.load_func->loader({&vba.on_device.kernel_input_params, device, (int)loop_cntr.i, boundary_normal, variable, params.kernel_enum});
     		const int3 region_id = output_region.id;
     		const Volume start = {(region_id.x == 1 ? nmin.x+ nn.x
     		                                           : region_id.x == -1 ? nmin.x-ghost.x : nmin.x),
     		                         (region_id.y == 1 ? nmin.y+ nn.y
     		                                           : region_id.y == -1 ? nmin.y-ghost.y : nmin.y),
     		                         (region_id.z == 1 ? nmin.z + nn.z
     		                                           : region_id.z == -1 ? nmin.z-ghost.z : nmin.z)};
     		const Volume end = start + boundary_dims;
     		acLaunchKernel(acGetOptimizedKernel(params.kernel_enum,vba.on_device.kernel_input_params), params.stream, start, end, vba);
     	}
     }
     else
     {
     		const int3 region_id = output_region.id;
     		const Volume start = {(region_id.x == 1 ? nmin.x + nn.x
     		                                           : region_id.x == -1 ? nmin.x-ghost.x : nmin.x),
     		                         (region_id.y == 1 ? nmin.y + nn.y
     		                                           : region_id.y == -1 ? nmin.y-ghost.y : nmin.y),
     		                         (region_id.z == 1 ? nmin.z + nn.z
     		                                           : region_id.z == -1 ? nmin.z-ghost.z : nmin.z)};
     		const Volume end = start + boundary_dims;
     		acLaunchKernel(acGetOptimizedKernel(params.kernel_enum,vba.on_device.kernel_input_params), params.stream, start, end, vba);
     }
}


bool
BoundaryConditionTask::test()
{
    switch (static_cast<BoundaryConditionState>(state)) {
    case BoundaryConditionState::Running: {
        return poll_stream();
    }
    default: {
        ERROR("BoundaryConditionTask in an invalid state.");
        return false;
    }
    }
}

void
BoundaryConditionTask::advance(const TraceFile* trace_file)
{
    switch (static_cast<BoundaryConditionState>(state)) {
    case BoundaryConditionState::Waiting:
        trace_file->trace(this, "waiting", "running");
        populate_boundary_region();
        state = static_cast<int>(BoundaryConditionState::Running);
        break;
    case BoundaryConditionState::Running:
        trace_file->trace(this, "running", "waiting");
        state = static_cast<int>(BoundaryConditionState::Waiting);
        break;
    default:
        ERROR("BoundaryConditionTask in an invalid state.");
    }
}


AcBoundary
boundary_from_normal(int3 normal)
{
    return (
        AcBoundary)((normal.x == -1 ? BOUNDARY_X_BOT : 0) | (normal.x == 1 ? BOUNDARY_X_TOP : 0) |
                    (normal.y == -1 ? BOUNDARY_Y_BOT : 0) | (normal.y == 1 ? BOUNDARY_Y_TOP : 0) |
                    (normal.z == -1 ? BOUNDARY_Z_BOT : 0) | (normal.z == 1 ? BOUNDARY_Z_TOP : 0));
}

int3
normal_from_boundary(AcBoundary boundary)
{
    return int3{((BOUNDARY_X_TOP & boundary) != 0) - ((BOUNDARY_X_BOT & boundary) != 0),
                ((BOUNDARY_Y_TOP & boundary) != 0) - ((BOUNDARY_Y_BOT & boundary) != 0),
                ((BOUNDARY_Z_TOP & boundary) != 0) - ((BOUNDARY_Z_BOT & boundary) != 0)};
}

#endif // AC_MPI_ENABLED
