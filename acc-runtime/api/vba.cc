#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ac_helpers.h"
#include "acc_runtime.h"
#include "acreal.h"
#include "astaroth_cuda_wrappers.h"
#include "builtin_enums.h"
#include "common_kernels.h"
#include "astaroth_device_headers.h"
#include "errchk.h"
#include "func_attributes.h"
#include "host_datatypes.h"
#include "math_utils.h"
#include "math_utils_base.h"
#include "static_analysis.h"

#include <algorithm>
// clang-format off
#include "user_defines.h"
#include "reduce_helpers_decls.h"
// clang-format on

AcResult
acPBAReset(const cudaStream_t stream, ProfileBufferArray* pba, const AcMeshDims* dims)
{
  // Set pba.in data to all-nan and pba.out to 0
  for (int i = 0; i < NUM_PROFILES; ++i) {
    //acKernelFlush(stream, pba->in[i],  prof_count(Profile(i),dims[i].m1), (AcReal)AC_REAL_MAX);
    acKernelFlush(stream, pba->in[i],  prof_count(Profile(i),dims[i].m1), (AcReal)0);
    acKernelFlush(stream, pba->out[i], prof_count(Profile(i),dims[i].m1), (AcReal)0);
  }
  return AC_SUCCESS;
}

ProfileBufferArray
acPBACreate(const AcMeshDims* dims)
{
  ProfileBufferArray pba{};
  //TP: the same order as the profiles of a batched reduce task (see ReduceTask::batched_setup)
  int order[NUM_PROFILES+1]{};
  for (int i = 0; i < NUM_PROFILES; ++i) order[i] = i;
  std::stable_sort(order,order+NUM_PROFILES,[](const int a, const int b){ return prof_types[a] < prof_types[b]; });
  size_t total = 0;
  for (int i = 0; i < NUM_PROFILES; ++i) total += prof_size(Profile(i),dims[i].m1);
  if (total > 0) {
    acDeviceMalloc((void**)&pba.in_pool,  total);
    acDeviceMalloc((void**)&pba.out_pool, total);
  }
  size_t offset = 0;
  for (int k = 0; k < NUM_PROFILES; ++k) {
    const int i = order[k];
    const size_t count = prof_count(Profile(i),dims[i].m1);
    pba.in[i]  = count > 0 ? pba.in_pool  + offset : NULL;
    pba.out[i] = count > 0 ? pba.out_pool + offset : NULL;
    offset += count;
  }

  acPBAReset(0, &pba, dims);
  ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
  return pba;
}

size3_t
acGetProfileReduceScratchPadDims(const int profile, const AcMeshDims dims)
{
	const auto type = prof_types[profile];
    	if(type == PROFILE_YZ || type == PROFILE_ZY)
    		return
    		{
    		    	    dims.reduction_tile.x,
    		    	    dims.m1.y,
    		    	    dims.m1.z
    		};
    	if(type == PROFILE_XZ || type == PROFILE_ZX)
		return
    		{
    		    	    dims.m1.x,
    		    	    dims.reduction_tile.y,
    		    	    dims.m1.z
    		};
    	if(type == PROFILE_YX || type == PROFILE_XY)
		return
    		{
    		    	    dims.m1.x,
    		    	    dims.m1.y,
    		    	    dims.reduction_tile.z
    		};
	if(type == PROFILE_X)
	{
		return
		{
			dims.m1.x,
			dims.reduction_tile.y,
			dims.reduction_tile.z
		};
	}
	if(type == PROFILE_Y)
	{
		return
		{
			dims.reduction_tile.x,
			dims.m1.y,
			dims.reduction_tile.z
		};
	}
	if(type == PROFILE_Z)
	{
		return
		{
			dims.reduction_tile.x,
			dims.reduction_tile.y,
			dims.m1.z
		};
	}
	return dims.m1;
}

static size3_t
get_profile_reduce_scratchpad_dims(const int profile, const VertexBufferArray vba, const int3 tile)
{
	AcMeshDims dims = vba.profile_dims[profile];
	dims.reduction_tile = (Volume){(size_t)tile.x,(size_t)tile.y,(size_t)tile.z};
	return acGetProfileReduceScratchPadDims(profile,dims);
}

static int3
get_default_reduction_tile(const VertexBufferArray vba)
{
	const auto tile = vba.computational_dims.reduction_tile;
	return (int3){(int)tile.x,(int)tile.y,(int)tile.z};
}

static size_t
get_profile_reduce_scratchpad_size(const int profile, const VertexBufferArray vba, const int3 tile)
{
	if(!profile_is_reduced(Profile(profile))) return 0;
	const auto dims = get_profile_reduce_scratchpad_dims(profile,vba,tile);
	return dims.x*dims.y*dims.z*sizeof(AcReal);
}

size_t
get_free_mem()
{
    size_t free_mem=0;
    size_t total_mem=0;
    ERRCHK_CUDA_ALWAYS(acMemGetInfo(&free_mem, &total_mem));
    return free_mem;
}

void
check_if_free_memory_for_profile_reductions(const size_t bytes)
{
	if(AC_CPU_BUILD) return;
    	if(bytes > get_free_mem())
	{
       	        fprintf(stderr,"AC ERROR: Ran out of memory trying to allocate scratchpad memory for profile reductions.\n"
                               "Consider setting AC_thread_block_loop_factors.y,AC_thread_block_loop_factors.z > 1\n"
	    		   "to require less memory for profile reductions\n"
	    	   );
	        ERRCHK_ALWAYS(false);
	}
}

static AcResult ac_flush_scratchpad(VertexBufferArray vba, const int variable, const AcType type, const AcReduceOp op);

//TP: for profiles whose memory order for the reduction is the identity (e.g. Z profiles: the partial sums of each z are already contiguous)
//    the transpose would only copy the scratchpad. So the scratchpad itself is the slice of the profile in the pool and is reduced directly
static bool
profile_reduces_in_place(const Profile prof)
{
	return profile_is_reduced(prof) && acGetMeshOrderForProfile(prof_types[prof]) == XYZ;
}

//TP: the transposed buffers of the reduced profiles, and the scratchpads of the profiles reduced in place, are slices of one pool
//    (see ReduceTask::batched_setup), each padded to 32 elements. slice_bytes[prof] is the requested size of the slice of each profile.
//    If the layout changes the whole pool is reallocated (grown or shrunk) and the slices are reassigned.
//    The transposed buffers are only temporaries of the reductions, but the scratchpads hold the partial sums of the kernels that are not yet reduced:
//    their contents are kept if the size of their slice does not change, otherwise they are flushed as a resized scratchpad would be.
//    The handles are shared by all copies of the VertexBufferArray
static void
resize_profile_transposed_pool(const VertexBufferArray vba, const size_t* slice_bytes)
{
	const size_t padding = 32*sizeof(AcReal);
	bool changed = false;
	size_t total = 0;
	for(int prof = 0; prof < NUM_PROFILES; ++prof)
	{
		if(!profile_is_reduced(Profile(prof))) continue;
		const size_t bytes = ((slice_bytes[prof] + padding - 1)/padding)*padding;
		changed |= bytes != *vba.profile_reduce_buffers[prof].transposed_bytes;
		total += bytes;
	}
	if(!changed) return;
	AcReal* new_pool = NULL;
	if(total > 0)
	{
		check_if_free_memory_for_profile_reductions(total);
		ERRCHK_CUDA_ALWAYS(acMalloc((void**)&new_pool,total));
		ERRCHK_ALWAYS(new_pool);
	}
	//TP: the kernels writing the partial sums have to be done before they are moved
	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
	bool flush[NUM_PROFILES+1]{};
	size_t offset = 0;
	for(int prof = 0; prof < NUM_PROFILES; ++prof)
	{
		if(!profile_is_reduced(Profile(prof))) continue;
		const AcReduceBuffer& buffer = vba.profile_reduce_buffers[prof];
		const size_t bytes = ((slice_bytes[prof] + padding - 1)/padding)*padding;
		AcReal* slice = bytes > 0 ? (AcReal*)((char*)new_pool + offset) : NULL;
		if(profile_reduces_in_place(Profile(prof)))
		{
			const bool keep = bytes > 0 && bytes == *buffer.transposed_bytes && *buffer.transposed_handle;
			if(keep) ERRCHK_CUDA_ALWAYS(acMemcpy(slice,*buffer.transposed_handle,bytes,cudaMemcpyDeviceToDevice));
			flush[prof] = bytes > 0 && !keep;
		}
		*buffer.transposed_handle = slice;
		*buffer.transposed_bytes  = bytes;
		offset += bytes;
	}
	//TP: will break if allocated with compressed memory but too lazy to fix now: :(
	if(*vba.profile_transposed_pool) ERRCHK_CUDA_ALWAYS(acFree(*vba.profile_transposed_pool));
	*vba.profile_transposed_pool       = new_pool;
	*vba.profile_transposed_pool_bytes = total;
	for(int prof = 0; prof < NUM_PROFILES; ++prof)
	{
		if(!profile_reduces_in_place(Profile(prof))) continue;
		const int i = NUM_REAL_OUTPUTS + prof;
		const AcReduceBuffer& buffer = vba.profile_reduce_buffers[prof];
		ac_set_scratchpad_external_real(i,*buffer.transposed_handle,*buffer.transposed_bytes);
		if(flush[prof]) ac_flush_scratchpad(vba,prof,AC_PROF_TYPE,vba.scratchpad_states->reals[i]);
	}
}

static void
get_profile_transposed_slice_bytes(const VertexBufferArray vba, size_t* slice_bytes)
{
	for(int prof = 0; prof < NUM_PROFILES; ++prof)
		slice_bytes[prof] = profile_is_reduced(Profile(prof)) ? *vba.profile_reduce_buffers[prof].transposed_bytes : 0;
}

static void
allocate_profile_scratchpad(const VertexBufferArray vba, const Profile prof, const int3 tile)
{
	if(!profile_is_reduced(prof)) return;
	const int i = NUM_REAL_OUTPUTS + prof;
	const size_t bytes = get_profile_reduce_scratchpad_size(prof,vba,tile);
	const AcReduceBuffer& buffer = vba.profile_reduce_buffers[prof];
	if(*ac_get_scratchpad_size_real(i) < bytes && profile_reduces_in_place(prof))
	{
		//TP: also flushes the grown slice
		size_t slice_bytes[NUM_PROFILES+1]{};
		get_profile_transposed_slice_bytes(vba,slice_bytes);
		slice_bytes[prof] = bytes;
		resize_profile_transposed_pool(vba,slice_bytes);
	}
	else if(*ac_get_scratchpad_size_real(i) < bytes)
	{
		check_if_free_memory_for_profile_reductions(bytes);
		//TP: also flushes the new allocation
		ac_resize_scratchpad_real(i,bytes,vba.scratchpad_states->reals[i]);
	}
	//TP: if the tile changes the layout of the scratchpad changes, so entries the new writer does not touch could hold stale data written with the old layout
	else if(!(*buffer.written_tile == tile))
	{
		ac_flush_scratchpad(vba,prof,AC_PROF_TYPE,vba.scratchpad_states->reals[i]);
	}
	*buffer.written_tile = tile;
}

static size_t
profile_scratchpad_growth_bytes(const VertexBufferArray vba, const Profile prof, const int3 tile)
{
	if(!profile_is_reduced(prof)) return 0;
	const AcReduceBuffer& buffer = vba.profile_reduce_buffers[prof];
	const size_t bytes = get_profile_reduce_scratchpad_size(prof,vba,tile);
	const size_t src_bytes = *ac_get_scratchpad_size_real(NUM_REAL_OUTPUTS + prof);
	//TP: the transposed buffer has the same number of elements as the scratchpad
	const size_t transposed_bytes = *buffer.transposed_bytes;
	//TP: the scratchpad of a profile reduced in place is its slice of the pool
	if(profile_reduces_in_place(prof)) return bytes > src_bytes ? bytes - src_bytes : 0;
	return (bytes > src_bytes ? bytes - src_bytes : 0) + (bytes > transposed_bytes ? bytes - transposed_bytes : 0);
}

size_t
acVBAProfileScratchpadGrowthBytes(const VertexBufferArray vba, const AcKernel kernel)
{
	size_t res = 0;
	for(int prof = 0; prof < NUM_PROFILES; ++prof)
	{
		if(kernel_reduces_profile(kernel,Profile(prof))) res += profile_scratchpad_growth_bytes(vba,Profile(prof),vba.on_device.reduction_tile);
	}
	return res;
}

//TP: kernel_tiles[kernel] is the reduction tile of the kernel or zero if the kernel should not be taken into account
AcResult
acVBAShrinkProfileScratchpads(const VertexBufferArray vba, const int3* kernel_tiles)
{
	size_t slice_bytes[NUM_PROFILES+1]{};
	get_profile_transposed_slice_bytes(vba,slice_bytes);
	for(int prof = 0; prof < NUM_PROFILES; ++prof)
	{
		if(!profile_is_reduced(Profile(prof))) continue;
		size_t needed_bytes = 0;
		int3 needed_tile{};
		for(int kernel = 0; kernel < NUM_KERNELS; ++kernel)
		{
			if(!kernel_reduces_profile(AcKernel(kernel),Profile(prof)) || kernel_tiles[kernel].x == 0) continue;
			const size_t bytes = get_profile_reduce_scratchpad_size(prof,vba,kernel_tiles[kernel]);
			if(bytes > needed_bytes)
			{
				needed_bytes = bytes;
				needed_tile  = kernel_tiles[kernel];
			}
		}
		const int i = NUM_REAL_OUTPUTS + prof;
		const AcReduceBuffer& buffer = vba.profile_reduce_buffers[prof];
		if(profile_reduces_in_place(Profile(prof)))
		{
			//TP: shrunk (and flushed) as a slice of the pool below
			if(slice_bytes[prof] > needed_bytes)
			{
				slice_bytes[prof] = needed_bytes;
				if(needed_bytes > 0) *buffer.written_tile = needed_tile;
			}
			continue;
		}
		if(*ac_get_scratchpad_size_real(i) > needed_bytes)
		{
			ac_free_scratchpad_real(i);
			ac_allocate_scratchpad_real(i,needed_bytes,vba.scratchpad_states->reals[i]);
			if(needed_bytes > 0) *buffer.written_tile = needed_tile;
		}
		//TP: the transposed buffer has the same number of elements as the scratchpad, it is grown again lazily at the time of the reduction if needed
		if(slice_bytes[prof] > needed_bytes) slice_bytes[prof] = needed_bytes;
	}
	resize_profile_transposed_pool(vba,slice_bytes);
	return AC_SUCCESS;
}

AcResult
acVBAAllocateProfileScratchpads(const VertexBufferArray vba, const AcKernel kernel)
{
	for(int prof = 0; prof < NUM_PROFILES; ++prof)
	{
		if(kernel_reduces_profile(kernel,Profile(prof))) allocate_profile_scratchpad(vba,Profile(prof),vba.on_device.reduction_tile);
	}
	return AC_SUCCESS;
}

AcReduceBuffer
acVBAGetProfileReduceBuffer(const VertexBufferArray vba, const Profile prof)
{
	AcReduceBuffer res = vba.profile_reduce_buffers[prof];
	if(!profile_is_reduced(prof)) return res;
	//TP: the contents are laid out according to the tile of the last writer
	const int3 tile = *res.written_tile;
	allocate_profile_scratchpad(vba,prof,tile);
	const size3_t dims = get_profile_reduce_scratchpad_dims(prof,vba,tile);
	res.src.shape = (AcShape){dims.x,dims.y,dims.z,1};
	res.src.count = dims.x*dims.y*dims.z;
	res.transposed.shape = acGetTransposeBufferShape(res.mem_order,acGetVolumeFromShape(res.src.shape));
	res.transposed.count = acShapeSize(res.transposed.shape);
	const size_t transposed_bytes = res.transposed.count*sizeof(AcReal);
	if(profile_reduces_in_place(prof))
	{
		//TP: the scratchpad is the transposed buffer, allocate_profile_scratchpad made it large enough. Growing the pool here would
		//    move the partial sums only after they have been read through a stale pointer, so it must not be needed
		ERRCHK_ALWAYS(*res.transposed_bytes >= transposed_bytes);
		ERRCHK_ALWAYS(*res.transposed_handle == *res.src_handle);
	}
	else if(*res.transposed_bytes < transposed_bytes)
	{
		//TP: grows the slice of this profile in the common pool, which moves the slices of all profiles
		size_t slice_bytes[NUM_PROFILES+1]{};
		get_profile_transposed_slice_bytes(vba,slice_bytes);
		slice_bytes[prof] = transposed_bytes;
		resize_profile_transposed_pool(vba,slice_bytes);
	}
	res.src.data        = *res.src_handle;
	res.transposed.data = *res.transposed_handle;
	return res;
}

void
init_scratchpads(VertexBufferArray* vba)
{
    vba->scratchpad_states = (AcScratchpadStates*)malloc(sizeof(AcScratchpadStates));
    memset(vba->scratchpad_states,0,sizeof(AcScratchpadStates));
    // Reductions
    {
	//IK: the transposed buffers of all reduced profiles are slices of one pool so that one segmented reduce can cover several profiles.
	//TP: allocated lazily like the scratchpads, see resize_profile_transposed_pool
	vba->profile_transposed_pool = (AcReal**)malloc(sizeof(AcReal*));
	*vba->profile_transposed_pool = NULL;
	vba->profile_transposed_pool_bytes = (size_t*)malloc(sizeof(size_t));
	*vba->profile_transposed_pool_bytes = 0;
	//TP: this is dangerous since it is not always true for DSL reductions but for now keep it
    	for(int i = 0; i < NUM_REAL_SCRATCHPADS; ++i) {
	    //TP: all scratchpads, including the ones for profile reductions, are allocated lazily when a kernel needing them is launched
	    const size_t bytes = 0;
	    AcReal** tmp = ac_allocate_scratchpad_real(i,bytes,vba->scratchpad_states->reals[i]);
	    if(i < NUM_REAL_OUTPUTS)
	    {
	    	vba->reduce_buffer_real[i].src = tmp;
	    	vba->reduce_buffer_real[i].cub_tmp = (AcReal**)malloc(sizeof(AcReal*));
	    	*(vba->reduce_buffer_real[i].cub_tmp) = NULL;
	    	vba->reduce_buffer_real[i].cub_tmp_size = (size_t*)malloc(sizeof(size_t));
	    	*(vba->reduce_buffer_real[i].cub_tmp_size) = 0;

	    	vba->reduce_buffer_real[i].buffer_size = ac_get_scratchpad_size_real(i);
    		acDeviceMalloc((void**) &vba->reduce_buffer_real[i].res,sizeof(AcReal));
	    }
	    else
	    {
		    const Profile prof = (Profile)(i-NUM_REAL_OUTPUTS);
		    const auto dims = acGetProfileReduceScratchPadDims(prof,vba->profile_dims[prof]);
		    vba->profile_reduce_buffers[prof].src = 
		    {
			    *tmp,
			    dims.x*dims.y*dims.z,
			    true,
			    (AcShape) { dims.x,dims.y,dims.z,1}
		    };
		    vba->profile_reduce_buffers[prof].src_handle = tmp;
		    const AcShape shape = acGetTransposeBufferShape(acGetMeshOrderForProfile(prof_types[prof]),acGetVolumeFromShape(vba->profile_reduce_buffers[prof].src.shape));
		    vba->profile_reduce_buffers[prof].transposed = (AcBuffer){NULL,acShapeSize(shape),true,shape};
		    vba->profile_reduce_buffers[prof].transposed_handle = (AcReal**)malloc(sizeof(AcReal*));
		    *(vba->profile_reduce_buffers[prof].transposed_handle) = NULL;
		    vba->profile_reduce_buffers[prof].transposed_bytes = (size_t*)malloc(sizeof(size_t));
		    *(vba->profile_reduce_buffers[prof].transposed_bytes) = 0;
		    vba->profile_reduce_buffers[prof].written_tile = (int3*)malloc(sizeof(int3));
		    *(vba->profile_reduce_buffers[prof].written_tile) = get_default_reduction_tile(*vba);
		    vba->profile_reduce_buffers[prof].mem_order = acGetMeshOrderForProfile(prof_types[prof]);

	    	    vba->profile_reduce_buffers[prof].cub_tmp = (AcReal**)malloc(sizeof(AcReal*));
	    	    *(vba->profile_reduce_buffers[prof].cub_tmp) = NULL;
	    	    vba->profile_reduce_buffers[prof].cub_tmp_size = (size_t*)malloc(sizeof(size_t));
	    	    *(vba->profile_reduce_buffers[prof].cub_tmp_size) = 0;
	    }
    	}
    }
    {
    	for(int i = 0; i < NUM_INT_OUTPUTS; ++i) {
	    const size_t bytes = 0;
	    int** tmp = ac_allocate_scratchpad_int(i,bytes,vba->scratchpad_states->ints[i]);

	    vba->reduce_buffer_int[i].src= tmp;
	    vba->reduce_buffer_int[i].cub_tmp = (int**)malloc(sizeof(int*));
	    *(vba->reduce_buffer_int[i].cub_tmp) = NULL;
	    vba->reduce_buffer_int[i].cub_tmp_size = (size_t*)malloc(sizeof(size_t));
	    *(vba->reduce_buffer_int[i].cub_tmp_size) = 0;
	    vba->reduce_buffer_int[i].buffer_size = ac_get_scratchpad_size_int(i);
    	    acDeviceMalloc((void**) &vba->reduce_buffer_int[i].res,sizeof(int));
    	}

#if AC_DOUBLE_PRECISION
    	for(int i = 0; i < NUM_FLOAT_OUTPUTS; ++i) {
	    const size_t bytes = 0;
	    float** tmp = ac_allocate_scratchpad_float(i,bytes,vba->scratchpad_states->floats[i]);

	    vba->reduce_buffer_float[i].src = tmp;
	    vba->reduce_buffer_float[i].cub_tmp = (float**)malloc(sizeof(float*));
	    *(vba->reduce_buffer_float[i].cub_tmp) = NULL;
	    vba->reduce_buffer_float[i].cub_tmp_size = (size_t*)malloc(sizeof(size_t));
	    *(vba->reduce_buffer_float[i].cub_tmp_size) = 0;
	    vba->reduce_buffer_float[i].buffer_size = ac_get_scratchpad_size_float(i);
    	    acDeviceMalloc((void**) &vba->reduce_buffer_float[i].res,sizeof(float));
    	}
#endif
    }
}

//TP: defined in acc_runtime.cu, see d_ac_contiguous_aux_base
void ac_set_contiguous_aux_base(char* base);

static char* vba_in_buff  = NULL;
static char* vba_out_buff = NULL;


AcResult
acVBAReset(const cudaStream_t stream, VertexBufferArray* vba)
{

  for (size_t i = 0; i < NUM_VTXBUF_HANDLES; ++i) {
    ERRCHK_ALWAYS(vba->on_device.in[i]);
    ERRCHK_ALWAYS(vba->on_device.out[i]);
    if(vtxbuf_precision[i] == AC_SINGLE_PRECISION)
    {
    	acKernelFlush(stream, (float*)vba->on_device.in[i], vba->counts[i], (float)0.0);
    	acKernelFlush(stream, (float*)vba->on_device.out[i], vba->counts[i], (float)0.0);
    }
    else if(vtxbuf_precision[i] == AC_HALF_PRECISION)
    {
	//TP: not flushing since not sure how to propagate half values from host
    }
    else
    {
    	acKernelFlush(stream, (AcReal*)vba->on_device.in[i], vba->counts[i], (AcReal)0.0);
    	acKernelFlush(stream, (AcReal*)vba->on_device.out[i], vba->counts[i], (AcReal)0.0);
    }
  }

  for(int field = 0; field < NUM_COMPLEX_FIELDS; ++field)
  {
    size_t n = vba->computational_dims.m1.x*vba->computational_dims.m1.y*vba->computational_dims.m1.z;
    ERRCHK_ALWAYS(vba->on_device.complex_in[field]);
    acMultiplyInplaceComplex(AcReal(0.),n,vba->on_device.complex_in[field]);
  }
  memset(&vba->on_device.kernel_input_params,0,sizeof(acKernelInputParams));
  // Note: should be moved out when refactoring VBA to KernelParameterArray
  acPBAReset(stream, &vba->on_device.profiles, vba->profile_dims);
  return AC_SUCCESS;
}

VertexBufferArray
acVBACreate(const AcMeshInfo config)
{
  VertexBufferArray vba;
  vba.use_contiguous_kernels = true;
  vba.on_device.block_factor = config[AC_thread_block_loop_factors];

  vba.computational_dims = acGetMeshDims(config);
  vba.on_device.reduction_tile = get_default_reduction_tile(vba);

  //TP: the buffers are laid out as [AcReal fields][single precision fields][half precision fields] of the non-auxiliary
  //    fields, each in Field order, in both vba_in_buff and vba_out_buff, and vba_in_buff continues with the auxiliary fields
  //    in the same order (their output is their input). Thus the non-auxiliary fields are at the same offsets in both
  //    buffers, whichever way they have been swapped, and the auxiliary fields are always at the same addresses.
  //    The contiguous kernel variants rely on this (see gen_contiguous_field_layout in codegen.c and ac_contiguous_aux_base).
  //    If field_order is used (AC_AUX_FIELDS_AT_END is 0) the auxiliary fields are not moved but stay in their place in vba_in_buff
  //    and vba_out_buff leaves them out, as the user expects the fields to be in the declared order.
  //    The indices are [auxiliary region][precision: 0 AcReal, 1 single, 2 half]
  size_t region_bytes[2][3] = {{0,0,0},{0,0,0}};
  //TP: the sizes of the precision regions of vba_out_buff, which has no auxiliary fields
  size_t out_region_bytes[3] = {0,0,0};
  for(int i = 0; i  < NUM_FIELDS; ++i)
  {
  	vba.dims[i]    = acGetMeshDims(config,Field(i));
  	size_t count = vba.dims[i].m1.x*vba.dims[i].m1.y*vba.dims[i].m1.z;
  	size_t bytes = count*(
		       	vtxbuf_precision[i] == AC_SINGLE_PRECISION  ? sizeof(float) :
		       	vtxbuf_precision[i] == AC_HALF_PRECISION    ? sizeof(__half)   :
				                                      sizeof(AcReal)
			);
  	vba.counts[i]         = count;
  	vba.bytes[i]          = bytes;
	const int prec = vtxbuf_precision[i] == AC_SINGLE_PRECISION ? 1 : vtxbuf_precision[i] == AC_HALF_PRECISION ? 2 : 0;
	region_bytes[vtxbuf_is_auxiliary[i] && AC_AUX_FIELDS_AT_END ? 1 : 0][prec] += bytes;
	if(!vtxbuf_is_auxiliary[i]) out_region_bytes[prec] += bytes;
  }
  //TP: in_main_bytes is the size of the part of vba_in_buff before the auxiliary region (all of it without AC_AUX_FIELDS_AT_END)
  const size_t in_main_bytes = region_bytes[0][0] + region_bytes[0][1] + region_bytes[0][2];
  const size_t aux_bytes     = region_bytes[1][0] + region_bytes[1][1] + region_bytes[1][2];
  const size_t out_bytes     = out_region_bytes[0] + out_region_bytes[1] + out_region_bytes[2];
  for(int p = 0; p < NUM_PROFILES; ++p)
  {
	  vba.profile_dims[p] = acGetMeshDims(config);
  	  vba.profile_counts[p] = vba.profile_dims[p].m1.x*vba.profile_dims[p].m1.y*vba.profile_dims[p].m1.z;
  }
  for(int field = 0; field < NUM_COMPLEX_FIELDS; ++field)
  {
  	size_t count = vba.computational_dims.m1.x*vba.computational_dims.m1.y*vba.computational_dims.m1.z;
	acDeviceMalloc((void**)&vba.on_device.complex_in[field],sizeof(AcComplex)*count);
  }

  ERRCHK_ALWAYS(vba_in_buff == NULL);
  ERRCHK_ALWAYS(vba_out_buff == NULL);

  if(!AC_CPU_BUILD)
  {
    const size_t total_bytes = in_main_bytes + aux_bytes + out_bytes;
    const size_t free_mem = get_free_mem();
    if(total_bytes > free_mem)
    {
       size_t count = vba.computational_dims.m1.x*vba.computational_dims.m1.y*vba.computational_dims.m1.z;
       const size_t bytes_per_vertex = total_bytes/count;
       const size_t largest_possible_number_of_vertices = free_mem/bytes_per_vertex;
       const int largest_possible_cube_len = (int)pow((AcReal)largest_possible_number_of_vertices,1.0/3.0);
       fprintf(stderr,"AC ERROR: Ran out of memory trying to allocate a %zux%zux%zu grid.\n"
                      "An estimate for the largest grid that could possibly fit is: %dx%dx%d!\n"
                      ,vba.computational_dims.m1.x
                      ,vba.computational_dims.m1.y
                      ,vba.computational_dims.m1.z
                      ,largest_possible_cube_len
                      ,largest_possible_cube_len
                      ,largest_possible_cube_len
              );
    }
  }

  const size_t in_bytes  = in_main_bytes + aux_bytes;
  acDeviceMalloc((void**)&vba_in_buff,in_bytes);
  acDeviceMalloc((void**)&vba_out_buff,out_bytes);
  if((vba_in_buff == NULL && in_bytes != 0) || (vba_out_buff == NULL && out_bytes != 0))
  {
    fprintf(stderr,"AC ERROR: Was not able to allocate VertexBufferArray!\n");
    fprintf(stderr,"AC ERROR: Most likely out of memory!\n");
    fflush(stderr);
    ERRCHK_ALWAYS(vba_in_buff != NULL); //Was not able to allocate (most likely out of memory)
    ERRCHK_ALWAYS(vba_out_buff != NULL); //Was not able to allocate (most likely out of memory)
  }


  // Offsets of the regions, see the layout above: the auxiliary ones are in vba_in_buff after the non-auxiliary fields.
  // in_offset is the offset in vba_in_buff and out_offset in vba_out_buff of the next field of the region
  size_t in_offset[2][3], out_offset[3];
  in_offset[0][0] = 0;
  in_offset[0][1] = region_bytes[0][0];
  in_offset[0][2] = region_bytes[0][0] + region_bytes[0][1];
  in_offset[1][0] = in_main_bytes;
  in_offset[1][1] = in_main_bytes + region_bytes[1][0];
  in_offset[1][2] = in_main_bytes + region_bytes[1][0] + region_bytes[1][1];
  out_offset[0] = 0;
  out_offset[1] = out_region_bytes[0];
  out_offset[2] = out_region_bytes[0] + out_region_bytes[1];
  for (size_t i = 0; i < NUM_VTXBUF_HANDLES; ++i) {
    const int prec = vtxbuf_precision[i] == AC_SINGLE_PRECISION ? 1 : vtxbuf_precision[i] == AC_HALF_PRECISION ? 2 : 0;
    const bool aux = vtxbuf_is_auxiliary[i];
    const int region = aux && AC_AUX_FIELDS_AT_END;
    vba.on_device.in[i] = vba_in_buff + in_offset[region][prec];
    ERRCHK_ALWAYS(vba.on_device.in[i] != NULL);
    in_offset[region][prec] += vba.bytes[i];
    if (aux)
    {
      vba.on_device.out[i] = vba.on_device.in[i];
    }
    else
    {
      vba.on_device.out[i] = vba_out_buff + out_offset[prec];
      out_offset[prec] += vba.bytes[i];
    }
    ERRCHK_ALWAYS(vba.on_device.out[i] != NULL);
  }
  //TP: see gen_contiguous_field_layout in codegen.c
  ac_set_contiguous_aux_base(AC_AUX_FIELDS_AT_END ? vba_in_buff + in_main_bytes : vba_in_buff);

  // Note: should be moved out when refactoring VBA to KernelParameterArray
  vba.on_device.profiles = acPBACreate(vba.profile_dims);
  init_scratchpads(&vba);

  acVBAReset(0, &vba);
  ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
  return vba;
}


static void
destroy_profiles(VertexBufferArray* vba)
{
    for(int i = 0; i < NUM_PROFILES; ++i)
    {
        //IK: the transposed buffers are slices of profile_transposed_pool, which is freed once below
        free(vba->profile_reduce_buffers[i].transposed_handle);
        vba->profile_reduce_buffers[i].transposed_handle = NULL;
        free(vba->profile_reduce_buffers[i].transposed_bytes);
        vba->profile_reduce_buffers[i].transposed_bytes = NULL;
        free(vba->profile_reduce_buffers[i].written_tile);
        vba->profile_reduce_buffers[i].written_tile = NULL;
        vba->profile_reduce_buffers[i].transposed.data = NULL;
        ac_free_scratchpad_real(i+NUM_REAL_OUTPUTS);
        vba->profile_reduce_buffers[i].src.data = NULL;

        ERRCHK_CUDA_ALWAYS(acFree(*vba->profile_reduce_buffers[i].cub_tmp));
	free(vba->profile_reduce_buffers[i].cub_tmp);
	free(vba->profile_reduce_buffers[i].cub_tmp_size);
    }
    //TP: will break if allocated with compressed memory but too lazy to fix now: :(
    if(*vba->profile_transposed_pool) ERRCHK_CUDA_ALWAYS(acFree(*vba->profile_transposed_pool));
    free(vba->profile_transposed_pool);
    vba->profile_transposed_pool = NULL;
    free(vba->profile_transposed_pool_bytes);
    vba->profile_transposed_pool_bytes = NULL;
}

static void
destroy_real_scratchpads(VertexBufferArray* vba)
{
    for(int j = 0; j < NUM_REAL_OUTPUTS; ++j)
    {
	ac_free_scratchpad_real(j);
	vba->reduce_buffer_real[j].src = NULL;

        ERRCHK_CUDA_ALWAYS(acFree(*vba->reduce_buffer_real[j].cub_tmp));
        ERRCHK_CUDA_ALWAYS(acFree(vba->reduce_buffer_real[j].res));

	free(vba->reduce_buffer_real[j].cub_tmp);
	free(vba->reduce_buffer_real[j].cub_tmp_size);
    }
}

static void
destroy_scratchpads(VertexBufferArray* vba)
{
    destroy_real_scratchpads(vba);

    destroy_profiles(vba);

    for(int j = 0; j < NUM_INT_OUTPUTS; ++j)
    {
	ac_free_scratchpad_int(j);
	vba->reduce_buffer_int[j].src = NULL;

        ERRCHK_CUDA_ALWAYS(acFree(*vba->reduce_buffer_int[j].cub_tmp));
        ERRCHK_CUDA_ALWAYS(acFree(vba->reduce_buffer_int[j].res));

	free(vba->reduce_buffer_int[j].cub_tmp);
	free(vba->reduce_buffer_int[j].cub_tmp_size);
    }
#if AC_DOUBLE_PRECISION
    for(int j = 0; j < NUM_FLOAT_OUTPUTS; ++j)
    {
	ac_free_scratchpad_float(j);
	vba->reduce_buffer_float[j].src = NULL;

        ERRCHK_CUDA_ALWAYS(acFree(*vba->reduce_buffer_float[j].cub_tmp));
        ERRCHK_CUDA_ALWAYS(acFree(vba->reduce_buffer_float[j].res));

	free(vba->reduce_buffer_float[j].cub_tmp);
	free(vba->reduce_buffer_float[j].cub_tmp_size);
    }
#endif
    free(vba->scratchpad_states);
    vba->scratchpad_states = NULL;
}

void
acPBADestroy(ProfileBufferArray* pba, const AcMeshDims* dims)
{
  size_t total = 0;
  for (int i = 0; i < NUM_PROFILES; ++i) {
    total += prof_size(Profile(i),dims[i].m1);
    pba->in[i]  = NULL;
    pba->out[i] = NULL;
  }
  if (pba->in_pool)  acDeviceFree(&pba->in_pool,  total);
  if (pba->out_pool) acDeviceFree(&pba->out_pool, total);
  pba->in_pool  = NULL;
  pba->out_pool = NULL;
}

void
acVBADestroy(VertexBufferArray* vba, const AcMeshInfo config)
{
  destroy_scratchpads(vba);
  //TP: does not work for compressible memory TODO: fix it if needed
  acDeviceFree((void**)(&vba_in_buff), 0);
  acDeviceFree((void**)(&vba_out_buff), 0);
  for(int field = 0; field < NUM_COMPLEX_FIELDS; ++field)
  {
  	acDeviceFree(&vba->on_device.complex_in[field], 0);
  }

  acFreeArrays(config);
  // Note: should be moved out when refactoring VBA to KernelParameterArray
  acPBADestroy(&vba->on_device.profiles,vba->profile_dims);
  memset(vba->profile_dims,0,NUM_PROFILES*sizeof(vba->profile_dims[0]));
  memset(vba->bytes,0,NUM_ALL_FIELDS*sizeof(size_t));
  memset(vba->dims,0,NUM_ALL_FIELDS*sizeof(vba->dims[0]));
}

void
acVBASwapBuffer(const Field field, VertexBufferArray* vba)
{
  void* tmp     = vba->on_device.in[field];
  vba->on_device.in[field]  = vba->on_device.out[field];
  vba->on_device.out[field] = tmp;
}

void
acVBASwapBuffers(VertexBufferArray* vba)
{
  for (size_t i = 0; i < NUM_FIELDS; ++i)
    acVBASwapBuffer((Field)i, vba);
}

void
acPBASwapBuffer(const Profile profile, VertexBufferArray* vba)
{
  //TP: dead profiles (at the end of the Profile enum) have no storage
  if ((int)profile >= NUM_PROFILES) return;
  AcReal* tmp                = vba->on_device.profiles.in[profile];
  vba->on_device.profiles.in[profile]  = vba->on_device.profiles.out[profile];
  vba->on_device.profiles.out[profile] = tmp;
}

void
acPBASwapBuffers(VertexBufferArray* vba)
{
  for (int i = 0; i < NUM_PROFILES; ++i)
    acPBASwapBuffer((Profile)i, vba);
}


static AcResult
ac_flush_scratchpad(VertexBufferArray vba, const int variable, const AcType type, const AcReduceOp op)
{
	ERRCHK_ALWAYS(variable >= 0);
	const int n_elems = 
				type == AC_REAL_TYPE ?  NUM_REAL_OUTPUTS :
				type == AC_PROF_TYPE ?  NUM_PROFILES     :
				type == AC_INT_TYPE  ?  NUM_INT_OUTPUTS  :
#if AC_DOUBLE_PRECISION
				type == AC_FLOAT_TYPE  ?  NUM_FLOAT_OUTPUTS  :
#endif
				0;
	ERRCHK_ALWAYS(variable < n_elems);
	const size_t counts = 
			type == AC_INT_TYPE  ? (*vba.reduce_buffer_int[variable].buffer_size)/sizeof(int) :
#if AC_DOUBLE_PRECISION
			type == AC_FLOAT_TYPE  ? (*vba.reduce_buffer_float[variable].buffer_size)/sizeof(float) :
#endif
			type == AC_REAL_TYPE ? (*vba.reduce_buffer_real[variable].buffer_size)/sizeof(AcReal) :
			type == AC_PROF_TYPE ? (acShapeCount(vba.profile_reduce_buffers[variable].src.shape)) :
			0;

	if(type == AC_REAL_TYPE)
	{
		if constexpr (NUM_REAL_OUTPUTS == 0) return AC_FAILURE;
		AcReal* dst = *(vba.reduce_buffer_real[variable].src);
		acKernelFlush(0,dst,counts,get_reduce_state_flush_var_real(op));
	}
	else if(type == AC_PROF_TYPE)
	{
		if constexpr(NUM_PROFILES == 0) return AC_FAILURE;
		//TP: flush the whole allocation since the layout depends on the tile of the writer
		AcReal* dst = *vba.profile_reduce_buffers[variable].src_handle;
		const size_t allocated_counts = *ac_get_scratchpad_size_real(NUM_REAL_OUTPUTS+variable)/sizeof(AcReal);
		if(allocated_counts > 0) acKernelFlush(0,dst,allocated_counts,get_reduce_state_flush_var_real(op));
	}
#if AC_DOUBLE_PRECISION
	else if(type == AC_FLOAT_TYPE)
	{
		if constexpr(NUM_FLOAT_OUTPUTS  == 0) return AC_FAILURE;
		float* dst = *(vba.reduce_buffer_float[variable].src);
		acKernelFlush(0,dst,counts,get_reduce_state_flush_var_float(op));
	}
#endif
	else
	{
		if constexpr (NUM_INT_OUTPUTS == 0) return AC_FAILURE;
		int* dst = *(vba.reduce_buffer_int[variable].src);
		acKernelFlush(0,dst,counts,get_reduce_state_flush_var_int(op));
	}
  	ERRCHK_CUDA_ALWAYS(acDeviceSynchronize());
	return AC_SUCCESS;
}

static AcReduceOp*
get_reduce_buffer_states(const VertexBufferArray vba, const AcType type)
{
	return
#if AC_DOUBLE_PRECISION
			type == AC_FLOAT_TYPE  ? vba.scratchpad_states->floats :
#endif
			type == AC_INT_TYPE    ? vba.scratchpad_states->ints  :
			type == AC_REAL_TYPE   ? vba.scratchpad_states->reals :
			type == AC_PROF_TYPE   ? &vba.scratchpad_states->reals[NUM_REAL_OUTPUTS] :
			NULL;
}

static UNUSED AcReduceOp
get_reduce_buffer_state(const VertexBufferArray vba, const int variable, const AcType type)
{
	return get_reduce_buffer_states(vba,type)[variable];
}

AcResult
acPreprocessScratchPad(VertexBufferArray vba, const int variable, const AcType type,const AcReduceOp op)
{
	AcReduceOp* states = get_reduce_buffer_states(vba,type);
	if(states[variable] == op && !AC_CPU_BUILD) return AC_SUCCESS;
	states[variable] = op;
	return ac_flush_scratchpad(vba,variable,type,op);
}

