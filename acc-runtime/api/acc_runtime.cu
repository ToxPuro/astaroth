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

#include <math.h>
#include <sys/stat.h>

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>  // tbconfig

// clang-format off
#include "host_datatypes.h"
#include "user_defines.h"
#include "stencil_accesses.h" // Required by mem_access_helper_funcs.h
// clang-format on

#include "acc/implementation.h"
#include "acc/mem_access_helper_funcs.h"
#include "acc/string_vec.h"
#include "ac_helpers.h"
#include "astaroth_cuda_wrappers.h"
#include "device_details.h"
#include "errchk.h"
#include "kernels.h"
#include "math_utils.h"
#include "static_analysis.h"

// clang-format off
#include "kernel_static_info.h"
// clang-format on

typedef void (*Kernel)(const int3, const int3, DeviceVertexBufferArray vba);
//TP: has to be the same as for the kernels, otherwise the launch bound variants they have are silently never launched
#ifndef AC_LAUNCH_BOUND_VARIANTS
#error "AC_LAUNCH_BOUND_VARIANTS is not defined, see acc-runtime/api/CMakeLists.txt"
#endif

// clang-format off
#include "user_kernel_declarations.h"
// clang-format on

#define AcReal3(x, y, z) \
  (AcReal3) { x, y, z }
#define AcComplex(x, y) \
  (AcComplex) { x, y }
static bool initialized = false;
static AcBool3 dimension_inactive{};
static bool no_null_array_checks = false;
static bool abort_on_non_contiguous_kernel = false;
static bool uneven_grid_decomp{};
static int3 raytracing_subblock{};
static int x_ray_shared_mem_block_size{};
static int z_ray_shared_mem_block_size{};
static bool sparse_autotuning = false;
static int3 max_tpb_for_reduce_kernels{100, 100, 100};
static int3 set_tpb{0, 0, 0};

#define USE_COMPRESSIBLE_MEMORY (0)

extern __device__ AcReal __attribute__((unused)) stencils[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH];

// TP: unfortunately cannot use color output since it might not be supported in
// each env
const bool useColor = false;

#define GREEN "\033[1;32m"
#define YELLOW "\033[1;33m"
#define RESET "\033[0m"

#define COLORIZE(symbol, color) (useColor ? color symbol RESET : symbol)

//TP: When we are checking for CUDA errors we should disregard those that happened before
//TP: Cannot abort since we do not know what has caused the error: it can be arbitrary user code
void
catch_previous_errors(const AcKernel kernel, const char* msg)
{
  const auto err = acGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr,"\nWARNING: Catched previous error when %s: %s\nReason: %s\n",msg,kernel_names[kernel],acGetErrorName(err));
    fprintf(stderr,"\nWARNING: Catched previous error when %s: %s\nReason: %s\n",msg,kernel_names[kernel],acGetErrorName(err));
    fprintf(stderr,"\nWARNING: Catched previous error when %s: %s\nReason: %s\n",msg,kernel_names[kernel],acGetErrorName(err));
  }
}
void
catch_previous_errors_debug(const AcKernel kernel, const char* msg)
{
	(void)kernel;
	(void)msg;
#ifndef NDEBUG
	catch_previous_errors(kernel,msg);
#endif
}

static dim3 last_tpb = (dim3){0, 0, 0};
struct Int3Hash {
    std::size_t operator()(const int3& v) const {
        return std::hash<int>()(v.x) ^ std::hash<int>()(v.y) << 1 ^ std::hash<int>()(v.z) << 2;
    }
};
std::array<std::unordered_map<int3,int,Int3Hash>,NUM_KERNELS> reduce_offsets;
int kernel_running_reduce_offsets[NUM_KERNELS];

AcAutotuneMeasurement
return_own_measurement(const AcAutotuneMeasurement local_measurement) {return local_measurement;}

static int grid_pid = 0;
[[maybe_unused]] static int ac_nprocs   = 0;
static AcMeasurementGatherFunc gather_func  = return_own_measurement;
#if AC_MPI_ENABLED
AcResult
acInitializeRuntimeMPI(const int _grid_pid,const int _nprocs, const AcMeasurementGatherFunc mpi_gather_func)
{
	grid_pid = _grid_pid;
	ac_nprocs   = _nprocs;
	gather_func = mpi_gather_func;
	return AC_SUCCESS;
}
#endif

Volume
acKernelLaunchGetLastTPB(void)
{
  return to_volume(last_tpb);
}
int
acGetKernelReduceScratchPadSize(const AcKernel kernel)
{
	if (AC_CPU_BUILD) return 1;
	return kernel_running_reduce_offsets[(int)kernel];
}
int
acGetKernelReduceScratchPadMinSize()
{
	int res = 0; 
	for (int i = 0; i < NUM_KERNELS; ++i)
		res = (res < kernel_running_reduce_offsets[i]) ? kernel_running_reduce_offsets[i] : res;
	return res;
}


const bool SHARED_MEM_Z_RAYS = false;
size_t
get_smem(const AcKernel kernel, const Volume tpb, const size_t stencil_order,
         const size_t bytes_per_elem)
{
  if (is_raytracing_kernel(kernel) && raytracing_step_direction(kernel).x)
  {
	//TP: we pad the y dimension by one to avoid bank conflicts
	return bytes_per_elem*(tpb.y+1)*tpb.z*(x_ray_shared_mem_block_size+2)*num_fields_ray_accessed_read_and_written(kernel);
  }
  if (is_raytracing_kernel(kernel) && raytracing_step_direction(kernel).z && SHARED_MEM_Z_RAYS)
  {
	return bytes_per_elem*(tpb.x+2)*(tpb.y+2)*(z_ray_shared_mem_block_size+2)*num_fields_ray_accessed_read_and_written(kernel);
  }
  switch (IMPLEMENTATION) {
  case IMPLICIT_CACHING: {
    return 0;
  }
  case EXPLICIT_CACHING: {
    return (tpb.x + stencil_order) * (tpb.y + stencil_order) * tpb.z *
           bytes_per_elem;
  }
  case EXPLICIT_CACHING_3D_BLOCKING: {
    return (tpb.x + stencil_order) * (tpb.y + stencil_order) *
           (tpb.z + stencil_order) * bytes_per_elem;
  }
  case EXPLICIT_CACHING_4D_BLOCKING: {
    return (tpb.x + stencil_order) * (tpb.y + stencil_order) * tpb.z *
           (NUM_FIELDS)*bytes_per_elem;
  }
  case EXPLICIT_PINGPONG_txw: {
    return 2 * (tpb.x + stencil_order) * NUM_FIELDS * bytes_per_elem;
  }
  case EXPLICIT_PINGPONG_txy: {
    return 2 * (tpb.x + stencil_order) * (tpb.y + stencil_order) *
           bytes_per_elem;
  }
  case EXPLICIT_PINGPONG_txyblocked: {
    const size_t block_size = 7;
    return 2 * (tpb.x + stencil_order) * (tpb.y + stencil_order) * block_size *
           bytes_per_elem;
  }
  case EXPLICIT_PINGPONG_txyz: {
    return 2 * (tpb.x + stencil_order) * (tpb.y + stencil_order) *
           (tpb.z + stencil_order) * bytes_per_elem;
  }
  case EXPLICIT_ROLLING_PINGPONG: {
    // tpbxy slices with halos
    // tpbz depth + 1 rolling cache slab
    return EXPLICIT_ROLLING_PINGPONG_BLOCKSIZE * (tpb.x + stencil_order) *
           (tpb.y + stencil_order) * (tpb.z + 1) * bytes_per_elem;
  }
  default: {
    ERROR("Invalid IMPLEMENTATION in get_smem");
    return (size_t)-1;
  }
  }
}

/*
// Device info (TODO GENERIC)
// Use the maximum available reg count per thread
#define REGISTERS_PER_THREAD (255)
#define MAX_REGISTERS_PER_BLOCK (65536)
#if AC_DOUBLE_PRECISION
#define MAX_THREADS_PER_BLOCK                                                  \
  (MAX_REGISTERS_PER_BLOCK / REGISTERS_PER_THREAD / 2)
#else
#define MAX_THREADS_PER_BLOCK (MAX_REGISTERS_PER_BLOCK / REGISTERS_PER_THREAD)
#endif
*/

__device__ __constant__ AcMeshInfoScalars d_mesh_info;
//TP: the address of the first auxiliary field in the vertex buffers (see acVBACreate in vba.cc), through which the contiguous
//    kernel variants address the auxiliary fields (see ac_contiguous_field_address in user_kernel.h). The auxiliary fields
//    are never swapped, so it stays the same for the lifetime of the VertexBufferArray. Also kept on the host for get_contiguous_vba.
__device__ __constant__ char* d_ac_contiguous_aux_base;
static char* ac_contiguous_aux_base = NULL;
void
ac_set_contiguous_aux_base(char* base)
{
  ac_contiguous_aux_base = base;
#if AC_CPU_BUILD
  ERRCHK_CUDA_ALWAYS(acMemcpyToSymbol(&d_ac_contiguous_aux_base, &base, sizeof(base), 0, cudaMemcpyHostToDevice));
#else
  ERRCHK_CUDA_ALWAYS(acMemcpyToSymbol(d_ac_contiguous_aux_base, &base, sizeof(base), 0, cudaMemcpyHostToDevice));
#endif
}
//TP: We do this ugly macro because I want to keep the generated headers the same if we are compiling cpu analysis and for the actual gpu comp
#define DECLARE_GMEM_ARRAY(DATATYPE, DEFINE_NAME, ARR_NAME) __device__ __constant__ DATATYPE* AC_INTERNAL_gmem_##DEFINE_NAME##_arrays_##ARR_NAME 
#define DECLARE_CONST_DIMS_GMEM_ARRAY(DATATYPE, DEFINE_NAME, ARR_NAME, LEN) __device__ DATATYPE AC_INTERNAL_gmem_##DEFINE_NAME##_arrays_##ARR_NAME[LEN]
#define DECLARE_DCONST_ARRAY(DATATYPE,DEFINE_NAME,ARR_NAME,LEN) __device__ __constant__ DATATYPE AC_INTERNAL_d_##DEFINE_NAME##_arrays_##ARR_NAME[LEN];
#include "dconst_arrays_decl.h"
#include "gmem_arrays_decl.h"

typedef struct {
  AcKernel kernel;
  int3 dims;
  dim3 tpb;
  //TP: the maximum threads per block (__launch_bounds__) the launched kernel is compiled with: one of the launch bound
  //    variants (see AC_LAUNCH_BOUND_VARIANTS) or the one of the default kernel. Autotuned together with tpb
  int launch_bound;
} TBConfig;

//TP: the launch bound of the default kernel (KERNEL_PREFIX): MAX_THREADS_PER_BLOCK, without it the most the device allows
static int
get_default_launch_bound()
{
  return MAX_THREADS_PER_BLOCK ? MAX_THREADS_PER_BLOCK : get_device_prop().maxThreadsPerBlock;
}

//TP: the launch bound of the kernel launched with blocks of tpb_volume threads: requested_launch_bound if given (>0),
//    else the smallest variant the block fits in, which leaves the most registers to the kernel, else the default kernel
static int
get_launch_bound(const int requested_launch_bound, const size_t tpb_volume)
{
  if (requested_launch_bound > 0) return requested_launch_bound;
#if AC_LAUNCH_BOUND_VARIANTS
  for (int b = 0; b < AC_NUM_LAUNCH_BOUND_VARIANTS; ++b)
    if ((size_t)ac_launch_bounds[b] >= tpb_volume) return ac_launch_bounds[b];
#endif
  (void)tpb_volume;
  return get_default_launch_bound();
}

static int
get_launch_bound_index(const int launch_bound)
{
#if AC_LAUNCH_BOUND_VARIANTS
  for (int b = 0; b < AC_NUM_LAUNCH_BOUND_VARIANTS; ++b)
    if (ac_launch_bounds[b] == launch_bound) return b;
#endif
  (void)launch_bound;
  return -1;
}

//TP: the position of the kernel in ac_no_block_loop_kernel_names (see split_user_kernels in ac.y),
//    -1 if the kernel has no thread block loops and thus no variant without them
static int
get_no_block_loop_index(const AcKernel kernel)
{
  static const std::vector<int> indices = []()
  {
    std::vector<int> res(NUM_KERNELS, -1);
    for (int i = 0; i < AC_NUM_NO_BLOCK_LOOP_KERNELS; ++i)
      for (int k = 0; k < NUM_KERNELS; ++k)
        if (!strcmp(kernel_names[k], ac_no_block_loop_kernel_names[i])) res[k] = i;
    return res;
  }();
  return indices[kernel];
}

//TP: the thread block loops of a kernel are needed unless all of the loop factors are one
static bool
needs_block_loops(const int3 block_factor)
{
  return !(block_factor.x == 1 && block_factor.y == 1 && block_factor.z == 1);
}

#if !AC_CONTIGUOUS_KERNELS_ONLY
static Kernel
get_kernel_function(const AcKernel kernel, const int launch_bound, const bool block_loops)
{
#if AC_LAUNCH_BOUND_VARIANTS
  const int b = get_launch_bound_index(launch_bound);
#endif
  const int nbl = block_loops ? -1 : get_no_block_loop_index(kernel);
  if (nbl >= 0)
  {
#if AC_LAUNCH_BOUND_VARIANTS
    if (b >= 0) return ac_no_block_loop_kernels_launch_bounded[b][nbl];
#endif
    return ac_no_block_loop_kernels[nbl];
  }
#if AC_LAUNCH_BOUND_VARIANTS
  if (b >= 0) return kernels_launch_bounded[b][kernel];
#endif
  (void)launch_bound;
  return kernels[kernel];
}
#endif

#if AC_CONTIGUOUS_KERNELS
static KernelContiguous
get_kernel_function_contiguous(const AcKernel kernel, const int launch_bound, const bool block_loops)
{
#if AC_LAUNCH_BOUND_VARIANTS
  const int b = get_launch_bound_index(launch_bound);
#endif
  const int nbl = block_loops ? -1 : get_no_block_loop_index(kernel);
  if (nbl >= 0)
  {
#if AC_LAUNCH_BOUND_VARIANTS
    if (b >= 0) return ac_no_block_loop_kernels_contiguous_launch_bounded[b][nbl];
#endif
    return ac_no_block_loop_kernels_contiguous[nbl];
  }
#if AC_LAUNCH_BOUND_VARIANTS
  if (b >= 0) return kernels_contiguous_launch_bounded[b][kernel];
#endif
  (void)launch_bound;
  return kernels_contiguous[kernel];
}
#endif

//TP: acc does not generate the kernels whose body is empty after its optimizations: their entries in the kernel tables are NULL
//    (see write_kernel_tables in codegen.c). Launching them would do nothing, so they are skipped (also their autotuning)
static bool
kernel_is_empty(const AcKernel kernel)
{
#if AC_CONTIGUOUS_KERNELS_ONLY
  return kernels_contiguous[kernel] == NULL;
#else
  return kernels[kernel] == NULL;
#endif
}

static std::vector<TBConfig> tbconfigs;

//TP: thread block loop factors are chosen per kernel (not per launch dims) since all launches of a kernel have to write the
//profile reduce scratchpads with the same layout, which depends on the factor
static bool autotune_block_factors = false;
static int3 default_block_factor{1,1,1};
static int3 kernel_block_factors[NUM_KERNELS+1]{};
static bool kernel_block_factor_decided[NUM_KERNELS+1]{};

static TBConfig getOptimalTBConfig(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba);


#include "reduce_helpers_decls.h"

void
ac_resize_scratchpads_to_fit(const size_t n_elems, VertexBufferArray vba, const AcKernel kernel)
{
	ac_resize_reals_to_fit(n_elems,vba,kernel);
	ac_resize_ints_to_fit(n_elems,vba,kernel);
#if AC_DOUBLE_PRECISION
	ac_resize_floats_to_fit(n_elems,vba,kernel);
#endif
}

//TP: extra device memory the scalar reduction scratchpads would need to fit n_elems for kernel
static size_t
ac_scratchpad_growth_bytes(const size_t n_elems, const AcKernel kernel)
{
	size_t res = 0;
	res += ac_scratchpad_growth_bytes_real(n_elems,kernel);
	res += ac_scratchpad_growth_bytes_int(n_elems,kernel);
#if AC_DOUBLE_PRECISION
	res += ac_scratchpad_growth_bytes_float(n_elems,kernel);
#endif
	return res;
}

//TP: shrink the scalar reduction scratchpads to what the reduce offsets registered so far need.
//Autotuning can grow them more than needed since the number of warps depends on the tpb and block factor
//TP: scratchpads can also be grown outside of the reduce offsets (f.ex. acKernelReduceScal grows one and passes its pointer to the
//kernel it launches, which can trigger autotuning), so never shrink below the sizes they had before autotuning
typedef struct {
	size_t reals[NUM_REAL_OUTPUTS+1];
	size_t ints[NUM_INT_OUTPUTS+1];
#if AC_DOUBLE_PRECISION
	size_t floats[NUM_FLOAT_OUTPUTS+1];
#endif
} AcScratchpadSizes;

static AcScratchpadSizes
get_scratchpad_sizes()
{
	AcScratchpadSizes res{};
	for (int i = 0; i < NUM_REAL_OUTPUTS; ++i) res.reals[i] = *ac_get_scratchpad_size_real(i);
	for (int i = 0; i < NUM_INT_OUTPUTS;  ++i) res.ints[i]  = *ac_get_scratchpad_size_int(i);
#if AC_DOUBLE_PRECISION
	for (int i = 0; i < NUM_FLOAT_OUTPUTS; ++i) res.floats[i] = *ac_get_scratchpad_size_float(i);
#endif
	return res;
}

static void
ac_shrink_scratchpads_to_fit(VertexBufferArray vba, const AcScratchpadSizes& min_sizes)
{
	ac_shrink_reals_to_fit(kernel_running_reduce_offsets,min_sizes.reals,vba);
	ac_shrink_ints_to_fit(kernel_running_reduce_offsets,min_sizes.ints,vba);
#if AC_DOUBLE_PRECISION
	ac_shrink_floats_to_fit(kernel_running_reduce_offsets,min_sizes.floats,vba);
#endif
}

size_t get_free_mem();
//TP: leave some headroom so that e.g. cub temporary storage still fits after autotuning. Set from AC_autotune_memory_headroom
static size_t autotune_memory_headroom = 64ul << 20;
static bool autotune_time_profile_reductions = false;
AcResult acReduceProfile(const Profile prof, AcReduceBuffer buffer, AcReal* dst, const cudaStream_t stream);
size_t acGetProfileReduceNumSegments(const Profile prof, AcReduceBuffer buffer, const Volume start_after_transpose, const Volume end_after_transpose);

//TP: vba.on_device.reduction_tile has to be set to the tile of the configuration
static bool
scratchpads_fit_into_memory(const size_t n_elems, const AcKernel kernel, const VertexBufferArray vba)
{
	if (AC_CPU_BUILD) return true;
	const size_t growth = (kernel_calls_reduce[kernel] ? ac_scratchpad_growth_bytes(n_elems,kernel) : 0)
		            + acVBAProfileScratchpadGrowthBytes(vba,kernel);
	if (growth == 0) return true;
	const size_t free_mem = get_free_mem();
	return free_mem > autotune_memory_headroom && growth <= free_mem - autotune_memory_headroom;
}

size_t
acGetRealScratchpadSize(const size_t i)
{
	return d_reduce_scratchpads_size_real[i];
}

//The macros above generate d arrays like these:

// Astaroth 2.0 backwards compatibility START
#define d_multigpu_offset (d_mesh_info.int3_params[AC_multigpu_offset])

#include "dconst_decl.h"
#include "output_value_decl.h"
#include "get_address.h"
#include "load_dconst_arrays.h"
#include "store_dconst_arrays.h"

#define PROFILE_X_Y_OR_Z_INDEX(i,j) \
  ((i) + (j)*VAL(AC_mlocal).x)

#define PROFILE_Y_X_OR_Z_INDEX(i,j) \
  ((i) + (j)*VAL(AC_mlocal).y)

#define PROFILE_Z_X_OR_Y_INDEX(i,j) \
  ((i) + (j)*VAL(AC_mlocal).z)

#define DEVICE_VTXBUF_IDX(i, j, k)                                             \
  ((i) + (j)*VAL(AC_mlocal).x + (k)*VAL(AC_mlocal_products).xy)

#define DEVICE_VARIABLE_VTXBUF_IDX(i, j, k,dims)                                             \
  ((i) + dims.x*((j) + (k)*dims.y))

#define LOCAL_COMPDOMAIN_IDX(coord) \
	((coord.x) + (coord.y) * VAL(AC_nlocal).x + (coord.z) * VAL(AC_nlocal_products).xy)

#define print(...) {if (!DCONST(AC_autotuning_at_work)) printf(__VA_ARGS__);} //TODO is this a good idea?
// passes an array into a device function and then calls len (need to modify
// the compiler to always pass arrays to functions as references before
// re-enabling)

#define suppress_unused_warning(...) (void)(__VA_ARGS__)
#define longlong long long
#define size(arr) (int)(sizeof(arr) / sizeof(arr[0])) // Leads to bugs if the user
#define error_message(error,message) 
#define fatal_error_message(error,message) 
#define ac_dummy_write(field,x,y,z) 

#include "device_fields_info.h"
#include "device_output_info.h"
#include "contiguous_field_layout.h"

#undef size
#undef longlong
static Volume
get_bpg(Volume dims, const AcKernel kernel, const int3 block_factors, const Volume tpb)
{
	if (kernel_has_block_loops(kernel)) return get_bpg(ceil_div(dims,block_factors), tpb);
	return get_bpg(dims,tpb);
}

static int3
get_ghosts()
{
  return (int3){
	  dimension_inactive.x ? 0 : NGHOST,
	  dimension_inactive.y ? 0 : NGHOST,
	  dimension_inactive.z ? 0 : NGHOST
  };
}
static bool
is_large_launch(const int3 dims)
{
  const int3 ghosts = get_ghosts();
  if((size_t)(dims.x*dims.y*dims.z) < (size_t)get_device_prop().warpSize) return false;
  return ((int)dims.x > ghosts.x && (int)dims.y > ghosts.y && (int)dims.z > ghosts.z);
}

static bool
is_large_launch(const Volume dims)
{
  const int3 ghosts = get_ghosts();
  const auto prop = get_device_prop();
  const size_t warp_size    = prop.warpSize;
  return ((int)dims.x > ghosts.x && (int)dims.y > ghosts.y && (int)dims.z > ghosts.z
		  && dims.x*dims.y*dims.z > warp_size
		 );
}

static bool
tpb_is_legal(const Volume tpb)
{
  const auto prop = get_device_prop();
  if ((int)tpb.x > prop.maxThreadsDim[0]) return false;
  if ((int)tpb.y > prop.maxThreadsDim[1]) return false;
  if ((int)tpb.z > prop.maxThreadsDim[2]) return false;
  return true;
}

static bool
is_valid_configuration(const Volume dims, const Volume tpb, const AcKernel kernel)
{
  if (!tpb_is_legal(tpb)) return false; 
  if (dims.x == 1 && dims.y == 1) return true;
  if (dims.x == 1 && dims.z == 1) return true;
  if (dims.y == 1 && dims.z == 1) return true;
  const auto prop = get_device_prop();
  const size_t warp_size    = prop.warpSize;
  const size_t xmax         = (size_t)(warp_size * ceil_div(dims.x,warp_size));
  const size_t ymax         = (size_t)(warp_size * ceil_div(dims.y,warp_size));
  const size_t zmax         = (size_t)(warp_size * ceil_div(dims.z,warp_size));
  const bool too_large      = (tpb.x > xmax) || (tpb.y > ymax) || (tpb.z > zmax);
  if (is_coop_raytracing_kernel(kernel))
  {
	int maxBlocksPerSM{};
	ERRCHK_CUDA_ALWAYS(
		acOccupancyMaxActiveBlocksPerMultiprocessor(
			&maxBlocksPerSM,
#if AC_CONTIGUOUS_KERNELS_ONLY
			(void*)get_kernel_function_contiguous(kernel,get_launch_bound(0,tpb.x*tpb.y*tpb.z),true),
#else
			(void*)get_kernel_function(kernel,get_launch_bound(0,tpb.x*tpb.y*tpb.z),true),
#endif
			tpb.x*tpb.y*tpb.z,
			0
	));
  	const auto bpg = get_bpg(dims,to_volume(tpb));
	const int totalMaxBlocks = get_device_prop().multiProcessorCount*maxBlocksPerSM;
	if ((int)(bpg.x*bpg.y*bpg.z) > totalMaxBlocks) return false;
  }
  if (raytracing_step_direction(kernel).x)
  {
	if (((int)tpb.y - (x_ray_shared_mem_block_size)) != 0) return false;
  }

  else
  {
  	//TP: in most cases this a reasonable limitation but at least theoretically the shape of the threadblock might be more important
  	//    than warp considerations. So impose this limitation only if the user allows it
  	if (sparse_autotuning && (dims.x >= warp_size && tpb.x % warp_size != 0)) return false;
  }

  if (kernel_reduces_profile(kernel))
  {
	  if (tpb.y > (size_t)max_tpb_for_reduce_kernels.y) return false;
	  if (tpb.z > (size_t)max_tpb_for_reduce_kernels.z) return false;
	  //TP: if we enforce that tpb.x is a multiple of the warp size then 
	  //can easily do warp reduce while doing a reduction whose result is not x-dependent --> major saving in memory and performance increase
	  if (dims.x >= warp_size && tpb.x % warp_size != 0) return false;
  }
//  const bool single_tb      = (tpb.x >= dims.x) && (tpb.y >= dims.y) && (tpb.z >= dims.z);

  //TP: if not utilizing the whole warp invalid, expect if dims are so small that could not utilize a whole warp 
  const bool not_full_warp  = (tpb.x*tpb.y*tpb.z < warp_size);
  if (not_full_warp && is_large_launch(dims)) return false;

  switch (IMPLEMENTATION) {
  case IMPLICIT_CACHING: {

	    if (too_large)
	      return false;

	    return true;
	  }
	  case EXPLICIT_CACHING_4D_BLOCKING: // Fallthrough
	    if (tpb.z > 1) return false;
	    [[fallthrough]];
	  case EXPLICIT_CACHING: // Fallthrough
	  case EXPLICIT_CACHING_3D_BLOCKING: {

	    // For some reason does not work without this
	    // Probably because of break vs continue when fetching (some threads
	    // quit too early if the dims are not divisible)
	    return !(dims.x % tpb.x) && !(dims.y % tpb.y) && !(dims.z % tpb.z);
	  }
	  case EXPLICIT_PINGPONG_txw: {
	    return (tpb.y == 1) && (tpb.z == 1);
	  }
	  case EXPLICIT_PINGPONG_txy: {
	    return (tpb.z == 1);
	  }
	  case EXPLICIT_PINGPONG_txyblocked: {
	    return (tpb.z == 1);
	  }
	  case EXPLICIT_PINGPONG_txyz: {
	    return true;
	  }
	  case EXPLICIT_ROLLING_PINGPONG: {
	    // OK for every other rolling pingpong implementation
	    // return true;

	    // Required only when unrolling smem loads
	    // Ensures two unrolls is enough to fill the smem buffer
	    return (2 * tpb.x >= STENCIL_WIDTH - 1 + tpb.x) &&
		   (2 * tpb.y >= STENCIL_HEIGHT - 1 + tpb.y);
	  }
	  default: {
	    ERROR("Invalid IMPLEMENTATION in is_valid_configuration");
    return false;
  }
  }
}

#include "user_built-in_constants.h"
#include "user_builtin_non_scalar_constants.h"

bool
acRuntimeIsInitialized() { return initialized; }

static bool
file_exists(const char* filename)
{
  struct stat   buffer;
  return (stat (filename, &buffer) == 0);
}

#include "acc/profile_reduce_block_loops.h"
//TP: only the inner of the y and z block loops of kernels reducing profiles is limited,
//    and only if its partial sums are kept in an array (see AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR)
static bool
block_factor_is_valid(const AcKernel kernel, const int3 block_factor)
{
  if (!kernel_has_block_loops(kernel)) return true;
  if (profile_reduce_has_y_block_array(kernel) && block_factor.y > AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR) return false;
  if (profile_reduce_has_z_block_array(kernel) && block_factor.z > AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR) return false;
  return true;
}

static int3
get_kernel_block_factor(const AcKernel kernel)
{
  //TP: kernels without block loops do not use the factor and use the default reduction tile
  if (!kernel_has_block_loops(kernel)) return default_block_factor;
  return kernel_block_factors[kernel];
}

//TP: the warp size of the device, set in acRuntimeInit (get_device_prop queries the device each time)
static int device_warp_size = 1;

//TP: has to match the calculation of AC_reduction_tile_dimensions in acHostUpdateParams.
//    For kernels with x innermost (see x_inner_block_loops_outer_axis) the x extent depends also on tpb.x and is not covered by acHostUpdateParams:
//    their partial sums are kept per thread position without the x loop offset, so only the first min(nx, bpg.x*tpb.x) positions (or warps of them) are written
static int3
get_reduction_tile(const VertexBufferArray& vba, const AcKernel kernel, const int3 block_factor, const dim3 tpb, const int3 dims)
{
  const int3 default_tile = to_int3(vba.computational_dims.reduction_tile);
  if (AC_CPU_BUILD) return default_tile;
  const int3 nlocal = to_int3(vba.computational_dims.nn);
  int3 tile = default_tile;
  if (!(block_factor == default_block_factor))
  {
	  const int3 safety_factor = {0, max_tpb_for_reduce_kernels.y, max_tpb_for_reduce_kernels.z};
	  tile = ceil_div(nlocal,block_factor) + safety_factor;
	  tile.x = default_tile.x;
  }
  //TP: never larger than the default x extent, which kernels launched also on the halos (dims.x > nx) keep
  if (block_factor.x > 1 && tpb.x > 0 && dims.x > 0 && kernel_has_block_loops(kernel) && x_inner_block_loops_outer_axis(kernel))
  {
	  const int threads_x = (int)tpb.x;
	  const int bpg_x     = (dims.x + threads_x*block_factor.x - 1)/(threads_x*block_factor.x);
	  const int covered   = min(dims.x, bpg_x*threads_x);
	  tile.x = min(default_tile.x, nlocal.x < device_warp_size ? covered : (covered + device_warp_size - 1)/device_warp_size);
  }
  return tile;
}

static void
set_block_factor(VertexBufferArray& vba, const AcKernel kernel, const int3 block_factor, const dim3 tpb, const int3 dims)
{
  vba.on_device.block_factor   = block_factor;
  vba.on_device.reduction_tile = get_reduction_tile(vba,kernel,block_factor,tpb,dims);
}

static void
acReadOptimTBConfigs(const Volume block_factors_volume)
{
  const int3 block_factors = to_int3(block_factors_volume);
  if (!file_exists(autotune_csv_path)) return;
  const char* filename = autotune_csv_path;
  FILE *file = fopen ( filename, "r" );
  string_vec entries[1000];
  memset(entries,0,sizeof(string_vec)*1000);
  const int n_entries = get_csv_entries(entries,file);

  for (int i = 0; i < n_entries; ++i)
  {
	  string_vec entry = entries[i];
	  //TP: the header line (### Implementation,Enum,... ###) is not an entry
	  const bool header = entry.size > 0 && strstr(entry.data[0],"###") != NULL;
	  //TP: entries from before the BlockFactorsAutotuned column (17) and the LaunchBound column (18) were added have 17 columns,
	  //    the ones without the LaunchBound column 18. Both were measured with the default kernel
	  if (!header && entry.size >= 17 && entry.size <= 19)
      	  {
	     const int launch_bound = entry.size == 19 ? atoi(entry.data[18]) : get_default_launch_bound();
	     //TP: an entry for a kernel with a launch bound that is not compiled can not be used:
	     //    its tpb might not even be launchable with the kernels that are
	     const bool launch_bound_available = launch_bound == get_default_launch_bound() || get_launch_bound_index(launch_bound) >= 0;
      	     int kernel_index  = atoi(entry.data[1]);
      	     int3 read_dims = {atoi(entry.data[2]), atoi(entry.data[3]), atoi(entry.data[4])};
      	     int3 tpb = {atoi(entry.data[5]), atoi(entry.data[6]), atoi(entry.data[7])};
      	     [[maybe_unused]] double time = atof(entry.data[8]);
      	     int3 read_block_factors = {atoi(entry.data[10]), atoi(entry.data[11]), atoi(entry.data[12])};
      	     int3 read_raytracing_factors = {atoi(entry.data[13]), atoi(entry.data[14]), atoi(entry.data[15])};
	     int  was_sparse = atoi(entry.data[16]);
	     //TP: older files do not have the column telling whether the block factors were autotuned
	     const bool factors_were_autotuned = entry.size >= 18 && atoi(entry.data[17]);
	     const bool factors_match = autotune_block_factors ? factors_were_autotuned && block_factor_is_valid(AcKernel(kernel_index),read_block_factors)
		                                               : (!factors_were_autotuned && read_block_factors == block_factors);
      	     if (factors_match && read_raytracing_factors == raytracing_subblock && was_sparse == sparse_autotuning && launch_bound_available)
      	     {
		if (autotune_block_factors && !kernel_block_factor_decided[kernel_index])
		{
			kernel_block_factors[kernel_index]       = read_block_factors;
			kernel_block_factor_decided[kernel_index] = true;
		}
  		TBConfig c  =  (TBConfig){AcKernel(kernel_index),read_dims,(dim3){(uint32_t)tpb.x, (uint32_t)tpb.y, (uint32_t)tpb.z},launch_bound};
  		tbconfigs.push_back(c);
	     }
      	  }
      	  for (size_t elem = 0; elem < entry.size; ++elem)
      	         free((char*)entry.data[elem]);
      	  free_str_vec(&entry);
  }
  fclose(file);
}

AcResult
acRuntimeInit(const AcMeshInfo config)
{
  ERRCHK_ALWAYS(initialized == false);
  dimension_inactive = config[AC_dimension_inactive];
  sparse_autotuning  = config[AC_sparse_autotuning];
  no_null_array_checks = config[AC_no_null_array_checks];
  abort_on_non_contiguous_kernel = config[AC_abort_on_non_contiguous_kernel];
#if !AC_CONTIGUOUS_KERNELS
  if (abort_on_non_contiguous_kernel)
  {
	fprintf(stderr, "AC ERROR: AC_abort_on_non_contiguous_kernel is set but Astaroth was built without the contiguous kernel variants (CMake option CONTIGUOUS_KERNELS=ON)\n");
	fflush(stderr);
	ERRCHK_ALWAYS(!abort_on_non_contiguous_kernel);
  }
#endif
#if AC_CONTIGUOUS_KERNELS_ONLY
  if (!abort_on_non_contiguous_kernel)
  {
	fprintf(stderr, "AC ERROR: Astaroth was built with only the contiguous kernel variants (CMake option CONTIGUOUS_KERNELS_ONLY=ON) so AC_abort_on_non_contiguous_kernel has to be set to true\n");
	fflush(stderr);
	ERRCHK_ALWAYS(abort_on_non_contiguous_kernel);
  }
#endif
  raytracing_subblock = config[AC_raytracing_block_factors];
  x_ray_shared_mem_block_size = config[AC_x_ray_shared_mem_block_size];
  z_ray_shared_mem_block_size = config[AC_z_ray_shared_mem_block_size];
  max_tpb_for_reduce_kernels = config[AC_max_tpb_for_reduce_kernels];
  if (!AC_CPU_BUILD) device_warp_size = get_device_prop().warpSize;
  set_tpb = config[AC_set_tpb];
  autotune_block_factors = config[AC_autotune_thread_block_loop_factors];
  ERRCHK_ALWAYS(config[AC_autotune_memory_headroom] >= 0);
  autotune_memory_headroom = (size_t)config[AC_autotune_memory_headroom];
  autotune_time_profile_reductions = config[AC_autotune_time_profile_reductions];
  default_block_factor   = config[AC_thread_block_loop_factors];
  for (int kernel = 0; kernel < NUM_KERNELS; ++kernel)
  {
	  kernel_block_factors[kernel]        = default_block_factor;
	  kernel_block_factor_decided[kernel] = false;
	  if (!block_factor_is_valid(AcKernel(kernel),default_block_factor))
	  {
		  fprintf(stderr,"AC ERROR: AC_thread_block_loop_factors (%d,%d,%d) exceed AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR (%d) in the inner block loop of %s\n",
				  default_block_factor.x,default_block_factor.y,default_block_factor.z,AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR,kernel_names[kernel]);
		  ERRCHK_ALWAYS(false);
	  }
  }
  acAllocateArrays(config);
  acReadOptimTBConfigs(to_volume(config[AC_thread_block_loop_factors]));
  uneven_grid_decomp = config[AC_allow_non_divisible_grid];

  // Empty ac_autotuning.log.
  if (grid_pid == 0)
  {
	FILE *fp = fopen("ac_autotuning.log","w");
	fclose(fp);
  }
  initialized = true;
  return AC_SUCCESS;
}

#if AC_CONTIGUOUS_KERNELS
#include "kernel_input_param_str.h"

// Which fields a kernel accesses through vba.in / vba.out, as lists of the field indices so that the check done at
// each launch (get_contiguous_field_pointers) only visits the accessed fields.
// Conservative: if not known exactly all fields are marked as accessed.
typedef struct {
  int in[NUM_VTXBUF_HANDLES+1];
  int n_in;
  int out[NUM_VTXBUF_HANDLES+1];
  int n_out;
} AcKernelFieldAccesses;

static void
add_field_access(AcKernelFieldAccesses& accesses, const int field, const bool in, const bool out)
{
  if (in)  accesses.in[accesses.n_in++]   = field;
  if (out) accesses.out[accesses.n_out++] = field;
}

static std::vector<AcKernelFieldAccesses>
compute_kernel_field_accesses()
{
  std::vector<AcKernelFieldAccesses> accesses(NUM_KERNELS+1);
  for (auto& a : accesses) a.n_in = a.n_out = 0;
  for (int k = 0; k < NUM_KERNELS; ++k)
  {
    const AcKernel kernel = (AcKernel)k;
    // The static access info comes from the analysis that runs the kernels with zeroed input params.
    // If the kernel takes fields as input params (e.g. boundconds) the accessed fields are only known at run time
    // and raytracing kernels access the fields along rays, so for those all fields are assumed to be accessed.
    const bool all_fields =
           !has_mem_access_info
        || (size_t)k >= AC_SIZE(kernel_input_param_strs)
        || strstr(kernel_input_param_strs[k], "Field") != NULL
        || is_raytracing_kernel(kernel);
    // The halo packing kernels access exactly the communicated fields and only through vba.in.
    // (The analysis assumes they access every field, since which fields are communicated is decided by it.)
    if (kernel == AC_PACK_FULL || kernel == AC_UNPACK_FULL)
    {
      for (int f = 0; f < NUM_VTXBUF_HANDLES; ++f)
        add_field_access(accesses[k], f, vtxbuf_is_communicated[f], false);
      continue;
    }
    for (int f = 0; f < NUM_VTXBUF_HANDLES; ++f)
    {
      if (all_fields)
      {
        add_field_access(accesses[k], f, true, true);
        continue;
      }
      bool read = false;
      for (int s = 0; s < NUM_STENCILS; ++s) read |= stencils_accessed[k][f][s] != 0;
      //TP: the same bit as AC_WRITE_TO_INPUT in stencil_accesses.cpp: set if the kernel writes the field in place
      //    (array syntax, AC_INTERNAL_write_vtxbuf in stencilgen.c), i.e. through vba.in
      constexpr int write_to_input_bit = (1 << 2);
      const bool previous       = previous_accessed[k][f] != 0;               // reads vba.out
      const bool written        = write_called[k][f] != 0;                    // write() writes vba.out
      const bool written_in     = (write_called[k][f] & write_to_input_bit) != 0;
      //TP: only the fields actually accessed through vba.in decide the input base, so a field written only to the output
      //    does not have to be in the same half of the buffers as the fields read (they can have been swapped a different
      //    number of times, e.g. SHOCK written by three shock kernels per substep). If the field is written in place, the write()s
      //    can not be told apart from the in-place ones, so it is then on both sides.
      add_field_access(accesses[k], f, read || written_in, previous || written);
    }
  }
  return accesses;
}

static const AcKernelFieldAccesses*
get_kernel_field_accesses()
{
  // Computed once (thread-safe initialization of the function-local static)
  static const std::vector<AcKernelFieldAccesses> accesses = compute_kernel_field_accesses();
  return accesses.data();
}

// Checks whether all accessed fields are of the default dimensions (AC_mlocal) and their pointers are what
// AcContiguousFieldPointers assumes (see ac_contiguous_field_address in user_kernel.h): base + AC_mlocal_products.xyz*coeff[field]
// for the non-auxiliary fields, with the same base for all of them, and the same from ac_contiguous_aux_base for the
// auxiliary ones (coeff from contiguous_field_layout.h, see gen_contiguous_field_layout in codegen.c).
// This holds for fields of any precision. Fields that are not accessed are not checked (gaps are allowed).
static bool
get_contiguous_field_pointers(const VertexBufferArray& vba, void* const ptrs[], const int accessed[], const int n_accessed,
                              AcContiguousFieldPointers* res, const char* side, std::string* reason)
{
  const AcMeshDims& dims = vba.computational_dims;
  const long long default_count = (long long)dims.m1.x*(long long)dims.m1.y*(long long)dims.m1.z;
  intptr_t base = 0;
  int base_field = -1;
  const auto fail = [&](const int f, const std::string& why)
  {
    if (reason) *reason = std::string(side) + " field " + field_names[f] + " " + why;
    return false;
  };
  for (int i = 0; i < n_accessed; ++i)
  {
    const int f = accessed[i];
    if (ptrs[f] == NULL) return fail(f, "is NULL");
    if (vba.counts[f] != (size_t)default_count) return fail(f, "does not have the default dimensions (AC_mlocal)");
    const intptr_t offset = (intptr_t)(ac_contiguous_coeff[f]*default_count);
    if (ac_contiguous_is_aux[f])
    {
      if ((intptr_t)ptrs[f] != (intptr_t)ac_contiguous_aux_base + offset)
        return fail(f, "is auxiliary but not where the auxiliary fields are laid out (see acVBACreate)");
      continue;
    }
    const intptr_t field_base = (intptr_t)ptrs[f] - offset;
    if (base_field < 0)
    {
      base = field_base;
      base_field = f;
    }
    else if (field_base != base)
      return fail(f, std::string("is not laid out contiguously with ") + field_names[base_field]);
  }
  // base stays NULL if the kernel does not access any non-auxiliary field on this side
  res->base = (void*)base;
  return true;
}

// Returns true and fills dst if all fields accessed by the kernel are of the default size and contiguous in memory,
// in which case the contiguous variant of the kernel can be launched. If not and reason is given, writes why to it.
// The partial halo packing kernels (built-in/kernels.h) operate on the fields selected by the AcFieldMask in their
// input params (see ac_field_selected), through vba.in only. Returns false for the other kernels.
static bool
get_packing_field_accesses(const AcKernel kernel, const acKernelInputParams& params, AcKernelFieldAccesses* accesses)
{
  const AcFieldMask* mask = NULL;
  switch (kernel)
  {
    case AC_PACK_PARTIAL:         mask = &params.AC_PACK_PARTIAL.ac_fields;         break;
    case AC_UNPACK_PARTIAL:       mask = &params.AC_UNPACK_PARTIAL.ac_fields;       break;
    case AC_PACK_PARTIAL_RB:      mask = &params.AC_PACK_PARTIAL_RB.ac_fields;      break;
    case AC_MOVE_PARTIAL:         mask = &params.AC_MOVE_PARTIAL.ac_fields;         break;
    case AC_SHEAR_UNPACK_PARTIAL: mask = &params.AC_SHEAR_UNPACK_PARTIAL.ac_fields; break;
    default: return false;
  }
  accesses->n_in = accesses->n_out = 0;
  for (int f = 0; f < NUM_VTXBUF_HANDLES; ++f)
    add_field_access(*accesses, f, ((unsigned long long)mask->words[f / 64] >> (f % 64)) & 1ULL, false);
  return true;
}

static bool
get_contiguous_vba(const AcKernel kernel, const VertexBufferArray& vba, DeviceVertexBufferArrayContiguous* dst, std::string* reason)
{
  AcKernelFieldAccesses packing_accesses;
  const AcKernelFieldAccesses& accesses =
      get_packing_field_accesses(kernel, vba.on_device.kernel_input_params, &packing_accesses)
      ? packing_accesses
      : get_kernel_field_accesses()[kernel];
  if (!get_contiguous_field_pointers(vba, vba.on_device.in,  accesses.in,  accesses.n_in,  &dst->in,  "input",  reason)) return false;
  if (!get_contiguous_field_pointers(vba, vba.on_device.out, accesses.out, accesses.n_out, &dst->out, "output", reason)) return false;
  memcpy(dst->complex_in, vba.on_device.complex_in, sizeof(dst->complex_in));
  dst->kernel_input_params = vba.on_device.kernel_input_params;
  dst->reduce_offset       = vba.on_device.reduce_offset;
  dst->profiles            = vba.on_device.profiles;
  dst->block_factor        = vba.on_device.block_factor;
  dst->reduction_tile      = vba.on_device.reduction_tile;
  return true;
}
#endif

//TP: requested_launch_bound: the launch bound of the kernel to launch, 0 to choose it by tpb (see get_launch_bound)
static AcResult
launch_kernel_base(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba, const dim3 bpg, const dim3 tpb, const size_t smem, const cudaStream_t stream, bool perform_error_check, const int requested_launch_bound)
{
  if (kernel_is_empty(kernel)) return AC_SUCCESS;
  const int launch_bound = get_launch_bound(requested_launch_bound,tpb.x*tpb.y*tpb.z);
  (void)launch_bound;
  //TP: kernels with thread block loops launch their variant without them if the loops would run only once
  const bool block_loops = needs_block_loops(vba.on_device.block_factor);
  (void)block_loops;
  if (perform_error_check)
  {
  	catch_previous_errors_debug(kernel,"launching kernel");
  }
  //TP: profile reduce scratchpads are allocated lazily on the first launch of a kernel reducing them
  acVBAAllocateProfileScratchpads(vba,kernel);
#if AC_CONTIGUOUS_KERNELS_ONLY
  vba.use_contiguous_kernels = true;
#endif
#if AC_CONTIGUOUS_KERNELS
  DeviceVertexBufferArrayContiguous contiguous_vba;
  const bool contiguous = vba.use_contiguous_kernels && get_contiguous_vba(kernel, vba, &contiguous_vba, NULL);
  if (vba.use_contiguous_kernels && !contiguous && abort_on_non_contiguous_kernel)
  {
	// Recheck to get the reason, only done when aborting so the normal check stays cheap
	std::string reason = "vba.use_contiguous_kernels is false";
	if (vba.use_contiguous_kernels) get_contiguous_vba(kernel, vba, &contiguous_vba, &reason);
	fprintf(stderr, "AC ERROR: AC_abort_on_non_contiguous_kernel is set and kernel %s cannot use its contiguous variant: %s\n",
	        kernel_names[kernel], reason.c_str());
	fflush(stderr);
	ERRCHK_ALWAYS(contiguous);
  }
#else
  const bool contiguous = false;
#endif

  if (is_coop_raytracing_kernel(kernel) && acSupportsCooperativeLaunches())
  {
#if AC_CONTIGUOUS_KERNELS
	if (contiguous)
	{
		void* args[] = {(void*)&start,(void*)&end,(void*)&contiguous_vba};
		ERRCHK_CUDA(acLaunchCooperativeKernel((void*)get_kernel_function_contiguous(kernel,launch_bound,block_loops),bpg,tpb,args,smem,stream));
		return AC_SUCCESS;
	}
#endif
#if !AC_CONTIGUOUS_KERNELS_ONLY
	void* args[] = {(void*)&start,(void*)&end,(void*)&vba.on_device};
	ERRCHK_CUDA(acLaunchCooperativeKernel((void*)get_kernel_function(kernel,launch_bound,block_loops),bpg,tpb,args,smem,stream));
#endif
  }
  else
  {
#if AC_CONTIGUOUS_KERNELS
	if (contiguous)
		KERNEL_VBA_LAUNCH(get_kernel_function_contiguous(kernel,launch_bound,block_loops),bpg,tpb,smem,stream)(start,end,contiguous_vba);
	else
#endif
#if !AC_CONTIGUOUS_KERNELS_ONLY
  		KERNEL_VBA_LAUNCH(get_kernel_function(kernel,launch_bound,block_loops),bpg,tpb,smem,stream)(start,end,vba.on_device);
#endif
	(void)contiguous;
	if (perform_error_check)
	{
  		ERRCHK_CUDA_KERNEL();
	}
  }
  return AC_SUCCESS;
}

AcResult
acLaunchKernelBase(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba, const dim3 bpg, const dim3 tpb, const size_t smem, const cudaStream_t stream, bool perform_error_check)
{
  return launch_kernel_base(kernel,start,end,vba,bpg,tpb,smem,stream,perform_error_check,0);
}

static const Volume 
get_kernel_end(const AcKernel kernel, const Volume start, const Volume end)
{
	if (is_raytracing_kernel(kernel) && !AC_CPU_BUILD)
	{
		const auto step_direction = raytracing_step_direction(kernel);
		if (step_direction.z) return (Volume){end.x,end.y,start.z+1};
		if (step_direction.y) return (Volume){end.x,start.y+1,end.z};
		if (step_direction.x) return (Volume){start.x+1,end.y,end.z};
	}
	return (Volume){end.x,end.y,end.z};

}

void
update_reduce_offsets_and_resize(const AcKernel kernel, const int3 start, const dim3 tpb, const dim3 bpg, VertexBufferArray vba)
{
  if (kernel_calls_reduce[kernel] && reduce_offsets[kernel].find(start) == reduce_offsets[kernel].end())
  {
  	reduce_offsets[kernel][start] = kernel_running_reduce_offsets[kernel];
  	kernel_running_reduce_offsets[kernel] += acGetNumOfWarps(bpg,tpb);
	ac_resize_scratchpads_to_fit(kernel_running_reduce_offsets[kernel],vba,kernel);
  }
}

AcResult
acSetReduceOffset(AcKernel kernel, const Volume start_volume,
               const Volume end_volume, VertexBufferArray vba)
{
  const int3 start = to_int3(start_volume);
  const int3 end   = to_int3(get_kernel_end(kernel,start_volume,end_volume));

  const TBConfig tbconf = getOptimalTBConfig(kernel, start, end, vba);
  const dim3 tpb        = tbconf.tpb;
  const int3 dims       = tbconf.dims;
  set_block_factor(vba,kernel,get_kernel_block_factor(kernel),tpb,dims);
  const dim3 bpg        = to_dim3(get_bpg(to_volume(dims),kernel,vba.on_device.block_factor, to_volume(tpb)));
  update_reduce_offsets_and_resize(kernel,start,tpb,bpg,vba);
  return AC_SUCCESS;
}

static int3
get_kernel_dims(const AcKernel kernel, const int3 start, const int3 end)
{
  return is_coop_raytracing_kernel(kernel) ? ceil_div(end-start,raytracing_subblock) : end-start;
}

AcResult
acLaunchKernelCommon(AcKernel kernel, const cudaStream_t stream, const int3 start, const int3 end,
	             VertexBufferArray vba, const dim3 tpb, const int launch_bound)
{
  const int3 dims       = get_kernel_dims(kernel,start,end);
  set_block_factor(vba,kernel,get_kernel_block_factor(kernel),tpb,dims);
  const dim3 bpg        = to_dim3(get_bpg(to_volume(dims),kernel,vba.on_device.block_factor, to_volume(tpb)));
  if (kernel_calls_reduce[kernel] && reduce_offsets[kernel].find(start) == reduce_offsets[kernel].end())
  {
	  //TP: is launched with the whole computational domain so it is fine
	  if (dims == to_int3(vba.computational_dims.nn) && reduce_offsets[kernel].size() == 0)
	  {
  		update_reduce_offsets_and_resize(kernel,start,tpb,bpg,vba);
	  }
	  else
	  {
	  	fprintf(stderr,"Did not find reduce_offset for Kernel launch of %s starting at (%d,%d,%d)!\n",kernel_names[kernel],start.x,start.y,start.z);
	  	fflush(stderr);
	  	exit(EXIT_FAILURE);
	  }
  }
  const size_t smem = get_smem(kernel,to_volume(tpb), STENCIL_ORDER, sizeof(AcReal));

  if (kernel_calls_reduce[kernel]) vba.on_device.reduce_offset = reduce_offsets[kernel][start];
  // cudaFuncSetCacheConfig(kernel, cudaFuncCachePreferL1);
  launch_kernel_base(kernel,start,end,vba,bpg,tpb,smem,stream,true,launch_bound);
  ERRCHK_CUDA_KERNEL();

  last_tpb = tpb; // Note: a bit hacky way to get the tpb
  return AC_SUCCESS;
}

AcResult
acLaunchKernelWithTPB(AcKernel kernel, const cudaStream_t stream, const Volume start_volume,
               const Volume end_volume, VertexBufferArray vba, const dim3 tpb)
{
  const int3 start = to_int3(start_volume);
  const int3 end   = to_int3(get_kernel_end(kernel,start_volume,end_volume));
  return acLaunchKernelCommon(kernel,stream,start,end,vba,tpb,0);
}

AcResult
acLaunchKernel(AcKernel kernel, const cudaStream_t stream, const Volume start_volume,
               const Volume end_volume, VertexBufferArray vba)
{
  const int3 start = to_int3(start_volume);
  const int3 end   = to_int3(get_kernel_end(kernel,start_volume,end_volume));
  const TBConfig tbconf = getOptimalTBConfig(kernel, start, end, vba);
  return acLaunchKernelCommon(kernel,stream,start,end,vba,tbconf.tpb,tbconf.launch_bound);
}

AcResult
acBenchmarkKernel(AcKernel kernel, const int3 start, const int3 end,
                  VertexBufferArray vba)
{
  const TBConfig tbconf = getOptimalTBConfig(kernel, start, end, vba);
  const dim3 tpb        = tbconf.tpb;
  const int3 dims       = tbconf.dims;
  [[maybe_unused]] const dim3 bpg        = to_dim3(get_bpg(to_volume(dims), to_volume(tpb)));
  [[maybe_unused]] const size_t smem = get_smem(kernel,to_volume(tpb), STENCIL_ORDER, sizeof(AcReal));

  // Timer create
  cudaEvent_t tstart, tstop;
  ERRCHK_CUDA(acEventCreate(&tstart));
  ERRCHK_CUDA(acEventCreate(&tstop));

  // Warmup
  ERRCHK_CUDA(acEventRecord(tstart));
  launch_kernel_base(kernel,start,end,vba,bpg,tpb,smem,0,false,tbconf.launch_bound);
  ERRCHK_CUDA(acEventRecord(tstop));
  ERRCHK_CUDA(acEventSynchronize(tstop));
  ERRCHK_CUDA_KERNEL();
  ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());

  // Benchmark
  ERRCHK_CUDA(acEventRecord(tstart)); // Timing start
  launch_kernel_base(kernel,start,end,vba,bpg,tpb,smem,0,false,tbconf.launch_bound);
  ERRCHK_CUDA(acEventRecord(tstop)); // Timing stop
  ERRCHK_CUDA(acEventSynchronize(tstop));
  ERRCHK_CUDA_KERNEL();
  float milliseconds = 0;
  ERRCHK_CUDA(acEventElapsedTime(&milliseconds, tstart, tstop));

  ERRCHK_ALWAYS(kernel < NUM_KERNELS);
  printf("Kernel %s time elapsed: %g ms\n", kernel_names[kernel],
         static_cast<double>(milliseconds));

  // Timer destroy
  ERRCHK_CUDA(acEventDestroy(tstart));
  ERRCHK_CUDA(acEventDestroy(tstop));

  last_tpb = tpb; // Note: a bit hacky way to get the tpb
  return AC_SUCCESS;
}

AcResult
acLoadStencil(const Stencil stencil, const cudaStream_t /* stream */,
              const AcReal data[STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH])
{
  ERRCHK_ALWAYS(stencil < NUM_STENCILS);

  // Note important acDeviceSynchronize below
  //
  // Constant memory allocated for stencils is shared among kernel
  // invocations, therefore a race condition is possible when updating
  // the coefficients. To avoid this, all kernels that can access
  // the coefficients must be completed before starting async copy to
  // constant memory
  ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());

  const size_t bytes = sizeof(data[0][0][0]) * STENCIL_DEPTH * STENCIL_HEIGHT *
                       STENCIL_WIDTH;
  const cudaError_t retval = acMemcpyToSymbol(
      stencils, data, bytes, stencil * bytes, cudaMemcpyHostToDevice);

  return retval == cudaSuccess ? AC_SUCCESS : AC_FAILURE;
};

AcResult
acLoadStencils(const cudaStream_t stream,
               const AcReal data[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT]
                                [STENCIL_WIDTH])
{
  int retval = 0;
  for (size_t i = 0; i < NUM_STENCILS; ++i)
    retval |= acLoadStencil((Stencil)i, stream, data[i]);
  return (AcResult)retval;
}

AcResult
acStoreStencil(const Stencil stencil, const cudaStream_t /* stream */,
               AcReal data[STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH])
{
  ERRCHK_ALWAYS(stencil < NUM_STENCILS);

  // Ensure all acLoadUniform calls have completed before continuing
  ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());

  const size_t bytes = sizeof(data[0][0][0]) * STENCIL_DEPTH * STENCIL_HEIGHT *
                       STENCIL_WIDTH;
  const cudaError_t retval = acMemcpyFromSymbol(
      data, stencils, bytes, stencil * bytes, cudaMemcpyDeviceToHost);

  return retval == cudaSuccess ? AC_SUCCESS : AC_FAILURE;
};

AcResult
acLoadRealReduceRes(cudaStream_t stream, const AcRealOutputParam param, const AcReal* value)
{
  	const size_t offset =   (size_t)(&d_reduce_real_res_symbol[param]) - (size_t)&d_reduce_real_res_symbol;
	ERRCHK_CUDA(acMemcpyToSymbolAsync(d_reduce_real_res_symbol, value, sizeof(*value), offset, cudaMemcpyHostToDevice, stream));
	return AC_SUCCESS;
}

AcResult
acLoadIntReduceRes(cudaStream_t stream, const AcIntOutputParam param, const int* value)
{
  	const size_t offset =   (size_t)(&d_reduce_int_res_symbol[param]) - (size_t)&d_reduce_int_res_symbol;
	ERRCHK_CUDA(acMemcpyToSymbolAsync(d_reduce_int_res_symbol, value, sizeof(*value), offset, cudaMemcpyHostToDevice, stream));
	return AC_SUCCESS;
}

#if AC_DOUBLE_PRECISION
AcResult
acLoadFloatReduceRes(cudaStream_t stream, const AcFloatOutputParam param, const float* value)
{
  	const size_t offset =   (size_t)&d_reduce_float_res_symbol[param]- (size_t)&d_reduce_float_res_symbol;
	ERRCHK_CUDA(acMemcpyToSymbolAsync(d_reduce_float_res_symbol, value, sizeof(*value), offset, cudaMemcpyHostToDevice, stream));
	return AC_SUCCESS;
}
#endif

template <typename P, typename V>
static AcResult
acLoadUniform(const P param, const V value)
{
	if constexpr (std::is_same<P,AcReal>::value)
	{
  		if (isnan(value)) {
  		  fprintf(stderr,
  		          "WARNING: Passed an invalid value %g to device constant %s. "
  		          "Skipping.\n",
  		          (double)value, realparam_names[param]);
  		  return AC_FAILURE;
  		}
	}
	else if constexpr (std::is_same<P,AcReal3>::value)
	{
  		if (isnan(value.x) || isnan(value.y) || isnan(value.z)) {
  		  fprintf(stderr,
  		          "WARNING: Passed an invalid value (%g, %g, %g) to device constant "
  		          "%s. Skipping.\n",
  		          (double)value.x, (double)value.y, (double)value.z,
  		          real3param_names[param]);
  		  return AC_FAILURE;
  		}
	}
  	ERRCHK_ALWAYS(param < get_num_params<P>());
  	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize()); /* See note in acLoadStencil */

  	const size_t offset =  get_address(param) - (size_t)&d_mesh_info;
#if AC_CPU_BUILD
  	const cudaError_t retval = acMemcpyToSymbol(&d_mesh_info, &value, sizeof(value), offset, cudaMemcpyHostToDevice);
#else
  	const cudaError_t retval = acMemcpyToSymbol(d_mesh_info, &value, sizeof(value), offset, cudaMemcpyHostToDevice);
#endif
  	return retval == cudaSuccess ? AC_SUCCESS : AC_FAILURE;
}

#include "memcpy_to_gmem_arrays_decls.h"
#include "memcpy_from_gmem_arrays_decls.h"

template <typename P, typename V>
AcResult
acStoreUniform(const P param, V* value)
{
	ERRCHK_ALWAYS(param < get_num_params<P>());
	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
  	const size_t offset =  get_address(param) - (size_t)&d_mesh_info;
#if AC_CPU_BUILD
	const cudaError_t retval = acMemcpyFromSymbol(value, &d_mesh_info, sizeof(V), offset, cudaMemcpyDeviceToHost);
#else
	const cudaError_t retval = acMemcpyFromSymbol(value, d_mesh_info, sizeof(V), offset, cudaMemcpyDeviceToHost);
#endif
	return retval == cudaSuccess ? AC_SUCCESS : AC_FAILURE;
}

template <typename P, typename V>
AcResult
acStoreArrayUniform(const P array, V* values, const size_t length)
{
	ERRCHK_ALWAYS(values  != nullptr);
	const size_t bytes = length*sizeof(values[0]);
	if (!is_dconst(array))
	{
		if (!is_alive(array)) return AC_NOT_ALLOCATED;
		auto src_ptr = get_empty_pointer(array);
		acMemcpyFromGmemArray(array,src_ptr);
		ERRCHK_ALWAYS(src_ptr != nullptr);
		ERRCHK_CUDA_ALWAYS(acMemcpy(values, src_ptr, bytes, cudaMemcpyDeviceToHost));
	}
	else
		ERRCHK_CUDA_ALWAYS(store_array(values, bytes, array));
	return AC_SUCCESS;
}

template <typename P, typename V>
static AcResult
acLoadArrayUniform(const P array, const V* values, const size_t length)
{
#if AC_VERBOSE
	fprintf(stderr,"Loading %s\n",get_name(array));
	fflush(stderr);
#endif
	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
	ERRCHK_ALWAYS(values  != nullptr);
	const size_t bytes = length*sizeof(values[0]);
	if (!is_dconst(array))
	{
		if (!is_alive(array)) return AC_NOT_ALLOCATED;
		auto dst_ptr = get_empty_pointer(array);
		acMemcpyFromGmemArray(array,dst_ptr);
		if (dst_ptr == nullptr && !no_null_array_checks)
		{
			fprintf(stderr,"FATAL AC ERROR from acLoadArrayUniform when loading: %s\n",get_name(array));
			fprintf(stderr,"%s was null!\n",get_name(array));
			fflush(stderr);
			ERRCHK_ALWAYS(dst_ptr != nullptr);
			exit(EXIT_FAILURE);
		}
#if AC_VERBOSE
		fprintf(stderr,"Calling (cuda/hip)memcpy %s|%ld\n",get_name(array),length);
		fflush(stderr);
#endif
		ERRCHK_CUDA_ALWAYS(acMemcpy(dst_ptr,values,bytes,cudaMemcpyHostToDevice));
	}
	else 
		ERRCHK_CUDA_ALWAYS(load_array(values, bytes, array));
#if AC_VERBOSE
	fprintf(stderr,"Loaded %s\n",get_name(array));
	fflush(stderr);
#endif
	return AC_SUCCESS;
}
#include "load_and_store_uniform_funcs.h"

//TP: best would be to use carriage return to have a single line that keeps growing but that seems not always to be supported in SLURM environments. 
// Or at least requires actions from the user.
static void printProgressBar(FILE* stream, const int progress) {

    int barWidth = 50;
    fprintf(stream,"[");  // Start a new line
    int pos = barWidth * progress / 100;

    for (int i = 0; i < barWidth; ++i) {
        if (i < pos) {
            fprintf(stream,COLORIZE("=",GREEN));  
        } else if (i == pos) {
            fprintf(stream,COLORIZE(">",YELLOW));  
        } else {
            fprintf(stream," ");
        }
    }
    if (progress == 0)
    	fprintf(stream,"] %d%%  ", progress);
    else if (progress != 100)
    	fprintf(stream,"] %d%% ", progress);
    else
    	fprintf(stream,"] %d%%", progress);
}

static void
printAutotuningStatus(const AcKernel kernel, const float best_time, const int progress)
{
   FILE *fp = fopen("ac_autotuning.log","a");
   if (grid_pid != 0) return;
   fprintf(fp,"\nAutotuning %s ",kernel_names[kernel]);
   printProgressBar(fp,progress);
   if (best_time != INFINITY) fprintf(fp," %14e",(double)best_time);
   if (progress == 100) fprintf(fp,"\n");
   fflush(fp);
   fclose(fp);
}

static void
logAutotuningStatus(const size_t counter, const size_t num_samples, const AcKernel kernel, const float best_time)
{
    const AcReal percent_of_num_samples = AcReal(num_samples)/AcReal(100.0);
    for (size_t progress = 0; progress <= 90; ++progress)
    {
	      if (counter == floor(percent_of_num_samples*progress)  && (progress % 10 == 0))
	      {
		        printAutotuningStatus(kernel,best_time,progress);
	      }
    }
}

static AcAutotuneMeasurement
gather_best_measurement(const AcAutotuneMeasurement local_best)
{
	return gather_func(local_best);
}

static void
make_vtxbuf_input_params_safe(VertexBufferArray& vba, const AcKernel)
{
  //TP: have to set reduce offset zero since it might not be
  vba.on_device.reduce_offset = 0;
//#include "safe_vtxbuf_input_params.h"
}

static AcResult
acResetScratchPadStates(VertexBufferArray vba)
{
  if (vba.scratchpad_states) memset(vba.scratchpad_states,0,sizeof(AcScratchpadStates));
  return AC_SUCCESS;
}

//Device copies of the gmem arrays a kernel writes. The autotuner runs a kernel many times on the live data,
//so a kernel updating a gmem array in place (a[i] = a[i] + ...) would otherwise advance it many times.
struct GmemBackup
{
	void* array;
	void* copy;
	size_t bytes;
};
template <typename P>
struct backup_written_gmem_arrays_of_type
{
	void operator()(const AcKernel kernel, std::vector<GmemBackup>& backups)
	{
		for (P param : get_params<P>())
		{
			//kernel_static_info.h: the kernel contains an assignment to the array (it might not be executed)
			if (!gmem_array_possibly_written(kernel,param)[param]) continue;
			if (is_dconst(param) || !is_alive(param)) continue;
			auto ptr = get_empty_pointer(param);
			acMemcpyFromGmemArray(param,ptr);
			if (ptr == nullptr) continue;
			const size_t bytes = get_array_bytes(param,acGetArraysConfig());
			if (bytes == 0) continue;
			GmemBackup b{(void*)ptr,nullptr,bytes};
			acDeviceMalloc(&b.copy,bytes);
			ERRCHK_CUDA_ALWAYS(acMemcpy(b.copy,b.array,bytes,cudaMemcpyDeviceToDevice));
			backups.push_back(b);
		}
	}
};
static std::vector<GmemBackup>
backup_written_gmem_arrays(const AcKernel kernel)
{
	std::vector<GmemBackup> backups;
	AcArrayTypes::run<backup_written_gmem_arrays_of_type>(kernel,backups);
	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
	return backups;
}
static void
restore_written_gmem_arrays(std::vector<GmemBackup>& backups)
{
	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
	for (auto& b : backups)
	{
		ERRCHK_CUDA_ALWAYS(acMemcpy(b.array,b.copy,b.bytes,cudaMemcpyDeviceToDevice));
		acDeviceFree(&b.copy,b.bytes);
	}
	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
	backups.clear();
}

typedef struct {
	dim3 tpb;
	int3 block_factor;
	int launch_bound; //TP: the launch bound variant to launch (see AC_LAUNCH_BOUND_VARIANTS), 0 for the default kernel
} AcAutotuneSample;

static bool
is_autotuning_logged(const AcKernel kernel, const int3 dims)
{
  //TP: since autotuning should be quite fast when the dim is not NGHOST only log for actually 3d portions
  const bool builtin_kernel = strlen(kernel_names[kernel]) > 2 && kernel_names[kernel][0] == 'A' && kernel_names[kernel][1] == 'C';
  const bool large_launch   = is_large_launch(dims);
  return is_raytracing_kernel(kernel) || (!builtin_kernel && large_launch);
}

static AcAutotuneMeasurement
measure_autotune_samples(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba, const int num_iters, const std::vector<AcAutotuneSample>& samples);

static AcAutotuneMeasurement
get_best_autotune_measurement(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba, const int num_iters, const int3 block_factor)
{
  if (AC_CPU_BUILD)
  {
	  return (AcAutotuneMeasurement)
	  {
		  (float)1.0,
	          (dim3){1,1,1},
		  block_factor,
		  0 //TP: the default kernel, launch bound variants are only picked by autotuning
	  };
  }
  if(set_tpb != (int3){0,0,0})
  {
	  return (AcAutotuneMeasurement)
	  {
		  (float)1.0,
	          (dim3){(uint32_t)set_tpb.x,(uint32_t)set_tpb.y,(uint32_t)set_tpb.z},
		  block_factor,
		  0 //TP: the default kernel, launch bound variants are only picked by autotuning
	  };
  }
  const int3 dims = get_kernel_dims(kernel,start,end);

#if 0
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  size_t size = min(int(prop.l2CacheSize * 0.75), prop.persistingL2CacheMaxSize);
  cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size);
  // set-aside 3/4 of L2 cache for persisting accesses or the max allowed
#endif

  // Get device hardware information
  const auto props = get_device_prop();
#if AC_LAUNCH_BOUND_VARIANTS
  //TP: the blocks are launched with a variant of the kernel that allows them (see AC_LAUNCH_BOUND_VARIANTS),
  //    so MAX_THREADS_PER_BLOCK only decides which of the variants is the default kernel
  const int max_threads_per_block = min(props.maxThreadsPerBlock,ac_launch_bounds[AC_NUM_LAUNCH_BOUND_VARIANTS-1]);
#else
  const int max_threads_per_block = MAX_THREADS_PER_BLOCK
                                        ? min(props.maxThreadsPerBlock,
                                              MAX_THREADS_PER_BLOCK)
                                        : props.maxThreadsPerBlock;
#endif
  const size_t max_smem           = props.sharedMemPerBlock;
  // Old heuristic
  // for (int z = 1; z <= max_threads_per_block; ++z) {
  //   for (int y = 1; y <= max_threads_per_block; ++y) {
  //     for (int x = max(y, z); x <= max_threads_per_block; ++x) {

  // New: require that tpb.x is a multiple of the minimum transaction or L2
  // cache line size
  const int minimum_transaction_size_in_elems = 32 / sizeof(AcReal);
  // New: restrict tpb.x to be at most dims.x since launching threads that are known to be oob feels simply wasteful

  int3 tpb_end = dims; 
  if (is_raytracing_kernel(kernel))
  {
	const auto dir = raytracing_step_direction(kernel);
	if (dir.z) tpb_end.z = 1;
	if (dir.y) tpb_end.y = 1;
	if (dir.x) tpb_end.x = 1;
  }
  //TP: emprically and thinking about it y and z usually cannot be too big (since x is usually quite large) so we can limit then when performing sparse autotuning
  if (sparse_autotuning)
  {
	  if (!raytracing_step_direction(kernel).x)
	  {
	  	tpb_end.y = min(tpb_end.y,32);
	  }
	  tpb_end.z = min(tpb_end.z,32);
  }
  const int x_increment = min(
		  			minimum_transaction_size_in_elems,
					tpb_end.x
		            );

  std::vector<int3> samples{};
  //TP: the launch bound variant for each of the samples (0: the default kernel)
  std::vector<int> sample_launch_bounds{};
  const auto add_sample = [&](const int x, const int y, const int z)
  {
    const dim3 tpb{(unsigned int)x, (unsigned int)y, (unsigned int)z};
    if (!is_valid_configuration(to_volume(dims), to_volume(tpb),kernel)) return;
#if AC_LAUNCH_BOUND_VARIANTS
    //TP: every variant the block fits in: a larger launch bound than the smallest one that fits leaves less registers to the kernel
    //    but the compiler might still do better with it. With sparse autotuning only the smallest one
    const size_t volume = (size_t)x*y*z;
    for (int b = 0; b < AC_NUM_LAUNCH_BOUND_VARIANTS; ++b)
    {
      if ((size_t)ac_launch_bounds[b] < volume || ac_launch_bounds[b] > props.maxThreadsPerBlock) continue;
      samples.push_back((int3){x,y,z});
      sample_launch_bounds.push_back(ac_launch_bounds[b]);
      if (sparse_autotuning) break;
    }
#else
    samples.push_back((int3){x,y,z});
    sample_launch_bounds.push_back(get_default_launch_bound());
#endif
  };

  if (dims.y == 1 && dims.z == 1)
  {
  	for (int x = x_increment;
  	         x <= min(max_threads_per_block,tpb_end.x); x += x_increment) {
		add_sample(x,1,1);
	}

  }
  else if (dims.x == 1 && dims.y == 1)
  {
  	const int z_increment = min(
		  			minimum_transaction_size_in_elems,
					tpb_end.z
		            );
  	for (int z = z_increment;
  	         z <= min(max_threads_per_block,tpb_end.z); z += z_increment) {
	      add_sample(1,1,z);
	}

  }
  else
  {
  	for (int z = 1; z <= min(max_threads_per_block,tpb_end.z); ++z) {
  	  for (int y = 1; y <= min(max_threads_per_block,tpb_end.y); ++y) {
  	    for (int x = x_increment;
  	         x <= min(max_threads_per_block,tpb_end.x); x += x_increment) {


  	      if (x * y * z > max_threads_per_block)
  	        break;
  	      const dim3 tpb{(unsigned int)x, (unsigned int)y, (unsigned int)z};
  	      const size_t smem = get_smem(kernel,to_volume(tpb), STENCIL_ORDER,
  	                                   sizeof(AcReal));

  	      if (smem > max_smem)
  	        continue;

  	      //if ((x * y * z) % props.warpSize && (x*y*z) >props.warpSize)
  	      //  continue;

	      add_sample(x,y,z);
  	    }
  	  }
  	}
  }
  if (samples.size() == 0)
  {
	fprintf(stderr,"Found no suitable thread blocks for Kernel %s!\n",kernel_names[kernel]);
	fprintf(stderr,"Launch dims (%d:%d,%d:%d,%d:%d)\n",start.x,end.x,start.y,end.y,start.z,end.z);
	fprintf(stderr,"Maximum tpb were: (%d,%d,%d)\n",tpb_end.x,tpb_end.y,tpb_end.z);
	fprintf(stderr,"Dims were: (%d,%d,%d)\n",dims.x,dims.y,dims.z);
	fprintf(stderr,"X increment was: %d\n",x_increment);
	fflush(stderr);
  	ERRCHK_ALWAYS(samples.size() > 0);
  }
  std::vector<AcAutotuneSample> tpb_samples{};
  for (size_t i = 0; i < samples.size(); ++i)
	  tpb_samples.push_back((AcAutotuneSample){(dim3){(unsigned int)samples[i].x,(unsigned int)samples[i].y,(unsigned int)samples[i].z},block_factor,sample_launch_bounds[i]});
  return measure_autotune_samples(kernel,start,end,vba,num_iters,tpb_samples);
}

static AcAutotuneMeasurement
measure_autotune_samples(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba, const int num_iters, const std::vector<AcAutotuneSample>& samples)
{
  const int3 dims = get_kernel_dims(kernel,start,end);
  make_vtxbuf_input_params_safe(vba,kernel);
  const bool log = is_autotuning_logged(kernel,dims);
  AcAutotuneMeasurement best_measurement = {INFINITY,(dim3){0,0,0},(int3){0,0,0},0};
  size_t counter  = 0;
  size_t start_samples{};
  size_t end_samples{};

  const bool on_halos =
	  (start.x < (int)vba.computational_dims.n0.x) ||
	  (start.y < (int)vba.computational_dims.n0.y) ||
	  (start.z < (int)vba.computational_dims.n0.z) ||
                          
	  (end.x >=  (int)vba.computational_dims.n1.x) ||
	  (end.y >=  (int)vba.computational_dims.n1.y) ||
	  (end.z >=  (int)vba.computational_dims.n1.z);

  //TP: the packing kernels are launched asynchronously inside halo exchanges, where ranks pack their segments
  //    in different orders (and some not at all at physical boundaries). A collective gather of the measurements
  //    could then mismatch or deadlock, so they are always autotuned locally.
  const bool packing_kernel = kernel == AC_PACK_FULL || kernel == AC_UNPACK_FULL
                           || kernel == AC_PACK_PARTIAL || kernel == AC_UNPACK_PARTIAL || kernel == AC_PACK_PARTIAL_RB
                           || kernel == AC_MOVE_PARTIAL || kernel == AC_SHEAR_UNPACK_PARTIAL;
  const bool parallel_autotuning = !on_halos && !packing_kernel && AC_MPI_ENABLED && !uneven_grid_decomp;
  if (parallel_autotuning)
  {
  	const size_t portion = ceil_div(samples.size(),ac_nprocs);
  	start_samples = portion*grid_pid;
  	end_samples   = min(samples.size(), portion*(grid_pid+1));
  }
  else
  {
  	start_samples = 0;
  	end_samples   = samples.size();
  }
  const size_t n_samples = end_samples-start_samples;

  //TP: logs the percent 0% which is useful to know the autotuning has started
  if (log) logAutotuningStatus(counter,n_samples,kernel,best_measurement.time / num_iters);
  //Previous failures should not affect autotuning. Up to the user do they fix the warnings or not
  catch_previous_errors(kernel,"starting autotuning");
  static bool firstprint=true;
  if (log &&  firstprint && grid_pid == 0)
  {
	fprintf(stderr,"\nStarted autotuning: watch progress in ac_autotuning.log\n");
	firstprint=false;
  }
  acLoadUniform(AC_autotuning_at_work, true);
  auto gmem_backups = backup_written_gmem_arrays(kernel);
  size_t n_skipped_for_memory = 0;
  std::vector<Profile> timed_profiles;
  if (autotune_time_profile_reductions && !AC_CPU_BUILD)
	  for (int prof = 0; prof < NUM_PROFILES; ++prof)
		  if (kernel_reduces_profile(kernel, Profile(prof))) timed_profiles.push_back(Profile(prof));
  AcReal* reduce_dst       = NULL;
  size_t reduce_dst_count  = 0;
  for (size_t sample  = start_samples; sample < end_samples; ++sample)
  {
        const dim3 tpb = samples[sample].tpb;
        const int launch_bound = samples[sample].launch_bound;
	set_block_factor(vba,kernel,samples[sample].block_factor,tpb,dims);
        const dim3 bpg    = to_dim3(
                                get_bpg(to_volume(dims),kernel,vba.on_device.block_factor,
                                to_volume(tpb)
                                ));
	const int n_warps = acGetNumOfWarps(bpg,tpb);
	//TP: skip configurations whose reduction scratchpads would not fit into the free device memory
	if (!scratchpads_fit_into_memory(n_warps,kernel,vba))
	{
		++n_skipped_for_memory;
        	++counter;
        	if (log) logAutotuningStatus(counter,n_samples,kernel,best_measurement.time / num_iters);
		continue;
	}
	if (kernel_calls_reduce[kernel])
		ac_resize_scratchpads_to_fit(n_warps,vba,kernel);
        const size_t smem = get_smem(kernel,to_volume(tpb), STENCIL_ORDER,
                                     sizeof(AcReal));

        cudaEvent_t tstart, tstop;
        ERRCHK_CUDA(acEventCreate(&tstart));
        ERRCHK_CUDA(acEventCreate(&tstop));

        launch_kernel_base(kernel,start,end,vba,bpg,tpb,smem,0,false,launch_bound);
        ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
        std::vector<AcReduceBuffer> timed_buffers;
        for (const Profile prof : timed_profiles)
        {
		timed_buffers.push_back(acVBAGetProfileReduceBuffer(vba, prof));
		const AcReduceBuffer& buf = timed_buffers.back();
		const size_t n = acGetProfileReduceNumSegments(prof, buf, (Volume){0,0,0}, acGetVolumeFromShape(buf.transposed.shape));
		if (n > reduce_dst_count)
		{
			if (reduce_dst) acFree(reduce_dst);
			ERRCHK_CUDA_ALWAYS(acMalloc((void**)&reduce_dst, n * sizeof(AcReal)));
			reduce_dst_count = n;
		}
		acReduceProfile(prof, buf, reduce_dst, 0);
        }
        if (!timed_profiles.empty()) ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
        ERRCHK_CUDA(acEventRecord(tstart)); // Timing start
        for (int i = 0; i < num_iters; ++i)
	{
        	launch_kernel_base(kernel,start,end,vba,bpg,tpb,smem,0,false,launch_bound);
        	for (size_t p = 0; p < timed_profiles.size(); ++p) acReduceProfile(timed_profiles[p], timed_buffers[p], reduce_dst, 0);
	}
        ERRCHK_CUDA(acEventRecord(tstop)); // Timing stop
        ERRCHK_CUDA(acEventSynchronize(tstop));
        float milliseconds = 0;
        ERRCHK_CUDA(acEventElapsedTime(&milliseconds, tstart, tstop));

        ERRCHK_CUDA(acEventDestroy(tstart));
        ERRCHK_CUDA(acEventDestroy(tstop));
        ++counter;
        if (log) logAutotuningStatus(counter,n_samples,kernel,best_measurement.time / num_iters);

        // Discard failed runs (attempt to clear the error to cudaSuccess)
        const auto err = acGetLastError();
        //TP: it is fine to simply skip invalid configuration values since it can be because of too large tpb's
        //We simply do not count them for finding the optim config
        if (err == cudaErrorInvalidConfiguration) continue;
        if (err == cudaErrorLaunchOutOfResources) continue;
        if (err != cudaSuccess) {
          //TP: reset autotune results
          fprintf(stderr,"\nFailed while autotuning: %s\nReason: %s\n",kernel_names[kernel],acGetErrorName(err));
          FILE* fp = fopen(autotune_csv_path,"w");
          fclose(fp);
          ERRCHK_ALWAYS(err == cudaSuccess);
        }

        if (milliseconds < best_measurement.time) {
          best_measurement.time = milliseconds;
          best_measurement.tpb = tpb;
          best_measurement.block_factor = samples[sample].block_factor;
          best_measurement.launch_bound = launch_bound;
        }

        // printf("Auto-optimizing... Current tpb: (%d, %d, %d), time %f ms\n",
        //        tpb.x, tpb.y, tpb.z, (double)milliseconds / num_iters);
        // fflush(stdout);
  }
  if (reduce_dst) acFree(reduce_dst);
  restore_written_gmem_arrays(gmem_backups);
  acLoadUniform(AC_autotuning_at_work, false);
  if (n_skipped_for_memory > 0)
  {
	fprintf(stderr,"AC WARNING: skipped %zu/%zu autotuning configurations of %s since their reduction scratchpads would not fit into device memory\n",
			n_skipped_for_memory,n_samples,kernel_names[kernel]);
	fflush(stderr);
  }
  best_measurement =  parallel_autotuning ? gather_best_measurement(best_measurement) : best_measurement;
  if (log) printAutotuningStatus(kernel,best_measurement.time/num_iters,100);
  return best_measurement;
}

static bool
should_autotune_block_factor(const AcKernel kernel)
{
  return autotune_block_factors && !kernel_block_factor_decided[kernel] && kernel_has_block_loops(kernel)
	 && !is_raytracing_kernel(kernel) && !AC_CPU_BUILD && set_tpb == (int3){0,0,0};
}

//TP: for now simply all factors from 1 to AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR (factors beyond the dims add nothing)
static std::vector<AcAutotuneSample>
get_block_factor_samples(const AcKernel kernel, const int3 dims, const dim3 tpb, const int launch_bound)
{
  std::vector<AcAutotuneSample> res{};
  for (int z = 1; z <= min(max(dims.z,1),AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR); ++z)
	  for (int y = 1; y <= min(max(dims.y,1),AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR); ++y)
		  for (int x = 1; x <= min(max(dims.x,1),AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR); ++x)
			  if (block_factor_is_valid(kernel,(int3){x,y,z})) res.push_back((AcAutotuneSample){tpb,(int3){x,y,z},launch_bound});
  return res;
}

//TP: shrink the profile scratchpads to what the kernels autotuned so far need, since trying out small factors could have grown them
static void
shrink_profile_scratchpads(const VertexBufferArray vba, const AcKernel current_kernel, const dim3 current_tpb, const int3 current_dims)
{
  //TP: the tile can depend on the tpb (see get_reduction_tile) so take the largest one over the configurations of the kernel
  int3 kernel_tiles[NUM_KERNELS+1]{};
  for (int kernel = 0; kernel < NUM_KERNELS; ++kernel)
  {
	  const int3 block_factor = get_kernel_block_factor(AcKernel(kernel));
	  int3 tile = {0,0,0};
	  const auto include = [&](const dim3 tpb, const int3 dims)
	  {
		  const int3 t = get_reduction_tile(vba,AcKernel(kernel),block_factor,tpb,dims);
		  tile = (int3){max(tile.x,t.x),max(tile.y,t.y),max(tile.z,t.z)};
	  };
	  if (kernel == current_kernel) include(current_tpb,current_dims);
	  for (const auto& c : tbconfigs) if (c.kernel == kernel) include(c.tpb,c.dims);
	  kernel_tiles[kernel] = tile;
  }
  acVBAShrinkProfileScratchpads(vba,kernel_tiles);
}

static TBConfig
autotune(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba)
{
  const int num_iters = 2;
  const AcScratchpadSizes sizes_before_autotuning = get_scratchpad_sizes();
  int3 block_factor = get_kernel_block_factor(kernel);
  AcAutotuneMeasurement best_measurement = get_best_autotune_measurement(kernel,start,end,vba,num_iters,block_factor);
  const int3 dims = get_kernel_dims(kernel,start,end);
  if (should_autotune_block_factor(kernel))
  {
	const bool found_tpb = best_measurement.tpb.x*best_measurement.tpb.y*best_measurement.tpb.z > 0;
	if (found_tpb)
	{
		//TP: search the factors with the tpb found for the default factor and retune the tpb if a better factor is found
		const AcAutotuneMeasurement best_factor = measure_autotune_samples(kernel,start,end,vba,num_iters,get_block_factor_samples(kernel,dims,best_measurement.tpb,best_measurement.launch_bound));
		if (best_factor.time < best_measurement.time && !(best_factor.block_factor == block_factor))
		{
			block_factor = best_factor.block_factor;
			const AcAutotuneMeasurement retuned = get_best_autotune_measurement(kernel,start,end,vba,num_iters,block_factor);
			best_measurement = retuned.time <= best_factor.time ? retuned : best_factor;
		}
	}
	kernel_block_factors[kernel]        = block_factor;
	kernel_block_factor_decided[kernel] = true;
	if (grid_pid == 0)
	{
		fprintf(stderr,"Autotuned thread block loop factors of %s: (%d,%d,%d)\n",kernel_names[kernel],block_factor.x,block_factor.y,block_factor.z);
		fflush(stderr);
	}
  }
  if (autotune_block_factors) shrink_profile_scratchpads(vba,kernel,best_measurement.tpb,dims);
  const TBConfig c = {
      .kernel = kernel,
      .dims   = dims,
      .tpb    = best_measurement.tpb,
      //TP: the measurement does not have one if tpb was not autotuned (CPU build or set_tpb)
      .launch_bound = get_launch_bound(best_measurement.launch_bound,best_measurement.tpb.x*best_measurement.tpb.y*best_measurement.tpb.z)
  };
  if (grid_pid == 0)
  {
        FILE* fp = fopen(autotune_csv_path, "a");
        ERRCHK_ALWAYS(fp);
#if IMPLEMENTATION == SMEM_HIGH_OCCUPANCY_CT_CONST_TB
        fprintf(fp, "%d, (%d, %d, %d), (%d, %d, %d), %g\n", IMPLEMENTATION, nx, ny,
                nz, best_measurement.tpb.x, best_measurement.tpb.y, best_measurement.tpb.z,
                (double)best_measurement.time / num_iters);
#else
        //TP: the column 17 tells whether the block factors were autotuned, the last column is the launch bound
        //    (maximum threads per block) the launched kernel is compiled with
        fprintf(fp, "%d, %d, %d, %d, %d, %d, %d, %d, %g, %s, %d, %d, %d, %d, %d, %d, %d, %d, %d\n", IMPLEMENTATION, kernel, dims.x,
                dims.y, dims.z, best_measurement.tpb.x, best_measurement.tpb.y, best_measurement.tpb.z,
                (double)best_measurement.time / num_iters, kernel_names[kernel],
		block_factor.x,block_factor.y,block_factor.z
		,raytracing_subblock.x
		,raytracing_subblock.y
		,raytracing_subblock.z
		,sparse_autotuning
		,autotune_block_factors
		,c.launch_bound
		);
#endif
	fflush(fp);
        fclose(fp);
  }
  if (c.tpb.x * c.tpb.y * c.tpb.z <= 0) {
    fprintf(stderr,
            "Fatal error: failed to find valid thread block dimensions for (%d,%d,%d) launch of %s.\n"
            "If autotuning configurations were skipped because of memory, consider increasing AC_thread_block_loop_factors.y,AC_thread_block_loop_factors.z to reduce the scratchpad memory needed for reductions.\n"
            ,dims.x,dims.y,dims.z,kernel_names[kernel]);
  }
  ERRCHK_ALWAYS(c.tpb.x * c.tpb.y * c.tpb.z > 0);
  //TP: the reduce offset of this launch is registered after autotuning and grows the scratchpads again if needed
  ac_shrink_scratchpads_to_fit(vba,sizes_before_autotuning);
  //TP: done to ensure scratchpads are reset after autotuning
  acResetScratchPadStates(vba);
  return c;
}

static TBConfig
getOptimalTBConfig(const AcKernel kernel, const int3 start, const int3 end, VertexBufferArray vba)
{
  const int3 dims = get_kernel_dims(kernel,start,end);
  for (auto c : tbconfigs)
    if (c.kernel == kernel && c.dims == dims)
      return c;

  //TP: nothing to tune for an empty kernel since it is never launched (see kernel_is_empty)
  if (kernel_is_empty(kernel))
  {
    TBConfig c = {kernel, dims, (dim3){1,1,1}, 0};
    tbconfigs.push_back(c);
    return c;
  }
  TBConfig c = autotune(kernel,start,end,vba);
  tbconfigs.push_back(c);
  return c;
}

int3
acGetOptimTPB(const AcKernel kernel, const Volume start, const Volume end)
{
  const int3 corrected_end = to_int3(get_kernel_end(kernel,start,end));
  const int3 dims = get_kernel_dims(kernel,to_int3(start),corrected_end);
  for (auto c : tbconfigs)
    if (c.kernel == kernel && c.dims == dims)
	return (int3)
	{
		(int)c.tpb.x,
		(int)c.tpb.y,
		(int)c.tpb.z
	};
  return (int3){-1,-1,-1};
}

AcKernel
acGetOptimizedKernel(const AcKernel kernel_enum, const acKernelInputParams kernel_input_params)
{
	#include "user_kernels_ifs.h"
	(void)kernel_input_params;
	return kernel_enum;
	//return kernels[(int) kernel_enum];
}

template <typename P>
struct load_all_scalars_uniform
{
	void operator()(const AcMeshInfo& config)
	{
		for (P i : get_params<P>())
			acLoadUniform(0,  i, config[i]);
	}
};

template <typename P>
struct load_all_arrays_uniform
{
	void operator()(const AcMeshInfo& config)
	{
		for (const P array : get_params<P>())
		{
			auto config_array = config[array];
      			if (config_array != nullptr)
				acLoadArrayUniform(array,config_array, get_array_length(array,config));
		}
	}
};

AcResult
acLoadMeshInfo(const AcMeshInfo info, const cudaStream_t)
{
  /* See note in acLoadStencil */
  ERRCHK_CUDA(acDeviceSynchronize());
  AcResult retval = AC_SUCCESS;
  AcScalarTypes::run<load_all_scalars_uniform>(info);
  AcArrayTypes::run<load_all_arrays_uniform>(info);
  return retval;
}

#include "load_ac_kernel_params.h"

int
acVerifyMeshInfo(const AcMeshInfo info)
{
  int retval = 0;
  for (size_t i = 0; i < NUM_INT_PARAMS; ++i) {
    if (info.int_params[i] == INT_MIN) {
      retval = -1;
      fprintf(stderr, "--- Warning: [%s] uninitialized ---\n",
              intparam_names[i]);
    }
  }
  for (size_t i = 0; i < NUM_INT3_PARAMS; ++i) {
    if (info.int3_params[i].x == INT_MIN || info.int3_params[i].y == INT_MIN ||
        info.int3_params[i].z == INT_MIN) {
      retval = -1;
      fprintf(stderr, "--- Warning: [%s] uninitialized ---\n",
              int3param_names[i]);
    }
  }
  for (size_t i = 0; i < NUM_REAL_PARAMS; ++i) {
    if (isnan(info.real_params[i])) {
      retval = -1;
      fprintf(stderr, "--- Warning: [%s] uninitialized ---\n",
              realparam_names[i]);
    }
  }
  for (int i = 0; i < NUM_REAL3_PARAMS; ++i) {
    if (isnan(info.real3_params[i].x) || isnan(info.real3_params[i].y) ||
        isnan(info.real3_params[i].z)) {
      retval = -1;
      fprintf(stderr, "--- Warning: [%s] uninitialized ---\n",
              real3param_names[i]);
    }
  }
  return retval;
}

const AcKernel*
acGetKernels()
{
	return kernel_enums;
}
//TP: comes from src/core/kernels/reductions.cc
AcResult
acRuntimeQuit()
{
  	ERRCHK_ALWAYS(initialized == true);
	tbconfigs.clear();
	for (int kernel = 0; kernel < NUM_KERNELS; ++kernel)
	{
		reduce_offsets[kernel].clear();
		kernel_running_reduce_offsets[kernel] = 0;
	}
	initialized = false;
	return AC_SUCCESS;
}
