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
  for (int i = 0; i < NUM_PROFILES; ++i) {
    const size_t bytes = prof_size(Profile(i),dims[i].m1);
    acDeviceMalloc((void**)&pba.in[i],  bytes);
    acDeviceMalloc((void**)&pba.out[i], bytes);
    //pba.out[i] = pba.in[i];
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

static size_t
get_profile_reduce_scratchpad_size(const int profile, const VertexBufferArray vba)
{
	if(!profile_is_reduced(Profile(profile))) return 0;
	const auto dims = acGetProfileReduceScratchPadDims(profile,vba.profile_dims[profile]);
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

void
init_scratchpads(VertexBufferArray* vba)
{
    vba->scratchpad_states = (AcScratchpadStates*)malloc(sizeof(AcScratchpadStates));
    memset(vba->scratchpad_states,0,sizeof(AcScratchpadStates));
    // Reductions
    {
	//IK: allocate the transposed buffers of all reduced profiles in one pool (same total size as before,
	//    each slice padded to 32 elements) so that one segmented reduce can cover several profiles
	vba->profile_transposed_pool = NULL;
	size_t pool_offsets[NUM_PROFILES+1]{};
	size_t pool_count = 0;
	for(int p = 0; p < NUM_PROFILES; ++p)
	{
		const Profile prof = (Profile)p;
		if(!profile_is_reduced(prof)) continue;
		const auto dims = acGetProfileReduceScratchPadDims(prof,vba->profile_dims[prof]);
		const AcShape shape = acGetTransposeBufferShape(acGetMeshOrderForProfile(prof_types[prof]),(Volume){dims.x,dims.y,dims.z});
		pool_offsets[p] = pool_count;
		pool_count += ((acShapeSize(shape) + 31)/32)*32;
	}
	if(pool_count > 0)
	{
		check_if_free_memory_for_profile_reductions(pool_count*sizeof(AcReal));
		ERRCHK_CUDA_ALWAYS(acMalloc((void**)&vba->profile_transposed_pool,pool_count*sizeof(AcReal)));
		ERRCHK_ALWAYS(vba->profile_transposed_pool);
	}
	//TP: this is dangerous since it is not always true for DSL reductions but for now keep it
    	for(int i = 0; i < NUM_REAL_SCRATCHPADS; ++i) {
	    const size_t bytes =  
		    		  (i >= NUM_REAL_OUTPUTS) ? get_profile_reduce_scratchpad_size(i-NUM_REAL_OUTPUTS,*vba) :
				  0;
	    check_if_free_memory_for_profile_reductions(bytes);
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
	    	    check_if_free_memory_for_profile_reductions(dims.x*dims.y*dims.z*sizeof(AcReal));
		    if(profile_is_reduced(prof))
		    {
		    	const AcShape shape = acGetTransposeBufferShape(acGetMeshOrderForProfile(prof_types[prof]),acGetVolumeFromShape(vba->profile_reduce_buffers[prof].src.shape));
		    	vba->profile_reduce_buffers[prof].transposed = (AcBuffer){vba->profile_transposed_pool + pool_offsets[prof],acShapeSize(shape),true,shape};
		    }
		    else
		    {
		    	const AcShape shape = acGetTransposeBufferShape(acGetMeshOrderForProfile(prof_types[prof]),acGetVolumeFromShape(vba->profile_reduce_buffers[prof].src.shape));
		    	vba->profile_reduce_buffers[prof].transposed = (AcBuffer){NULL,acShapeSize(shape),true,shape};
		    }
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
  vba.on_device.block_factor = config[AC_thread_block_loop_factors];

  vba.computational_dims = acGetMeshDims(config);

  size_t real_in_bytes  = 0;
  size_t real_out_bytes = 0;
  size_t single_in_bytes  = 0;
  size_t single_out_bytes = 0;
  size_t half_in_bytes  = 0;
  size_t half_out_bytes = 0;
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
	if(vtxbuf_precision[i] == AC_SINGLE_PRECISION)
	{
		single_in_bytes  += vba.bytes[i];
		if(vtxbuf_is_auxiliary[i]) continue;
		single_out_bytes += vba.bytes[i];
	}
	else if(vtxbuf_precision[i] == AC_HALF_PRECISION)
	{
		half_in_bytes  += vba.bytes[i];
		if(vtxbuf_is_auxiliary[i]) continue;
		half_out_bytes += vba.bytes[i];
	}
	else
	{
		real_in_bytes  += vba.bytes[i];
		if(vtxbuf_is_auxiliary[i]) continue;
		real_out_bytes += vba.bytes[i];
	}
  }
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
    const size_t total_bytes = real_in_bytes  + single_in_bytes  + half_in_bytes
                             +real_out_bytes + single_out_bytes + half_out_bytes;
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

  const size_t in_bytes  = real_in_bytes + single_in_bytes + half_in_bytes;
  const size_t out_bytes = real_out_bytes + single_out_bytes + half_out_bytes;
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


  AcReal* vba_real_in_buff  = (AcReal*)vba_in_buff;
  AcReal* vba_real_out_buff = (AcReal*)vba_out_buff;

  float* vba_single_in_buff  = (float*)(vba_in_buff + real_in_bytes);
  float* vba_single_out_buff = (float*)(vba_out_buff + real_out_bytes);

  __half* vba_half_in_buff  = (__half*)(vba_in_buff + real_in_bytes + single_in_bytes);
  __half* vba_half_out_buff = (__half*)(vba_out_buff + real_out_bytes + single_out_bytes);


  size_t out_offset = 0;
  size_t in_offset = 0;
  size_t single_out_offset = 0;
  size_t single_in_offset = 0;
  size_t half_out_offset = 0;
  size_t half_in_offset = 0;
  for (size_t i = 0; i < NUM_VTXBUF_HANDLES; ++i) {
    if(vtxbuf_precision[i] == AC_SINGLE_PRECISION)
    {
      vba.on_device.in[i] = vba_single_in_buff + single_in_offset;
      ERRCHK_ALWAYS(vba.on_device.in[i] != NULL);
      single_in_offset += vba.counts[i];
      if (vtxbuf_is_auxiliary[i])
      {
        vba.on_device.out[i] = vba.on_device.in[i];
        ERRCHK_ALWAYS(vba.on_device.out[i] != NULL);
      }else{
        vba.on_device.out[i] = (vba_single_out_buff + single_out_offset);
        single_out_offset += vba.counts[i];
        if(vba.on_device.out[i] == NULL)
        {
         	 ERRCHK_ALWAYS(vba.on_device.out[i] != NULL);
        }
      }
    }
    else if(vtxbuf_precision[i] == AC_HALF_PRECISION)
    {
      vba.on_device.in[i] = vba_half_in_buff + half_in_offset;
      ERRCHK_ALWAYS(vba.on_device.in[i] != NULL);
      half_in_offset += vba.counts[i];
      if (vtxbuf_is_auxiliary[i])
      {
        vba.on_device.out[i] = vba.on_device.in[i];
        ERRCHK_ALWAYS(vba.on_device.out[i] != NULL);
      }else{
        vba.on_device.out[i] = (vba_half_out_buff + half_out_offset);
        half_out_offset += vba.counts[i];
        if(vba.on_device.out[i] == NULL)
        {
         	 ERRCHK_ALWAYS(vba.on_device.out[i] != NULL);
        }
      }
    }
    else
    {
      vba.on_device.in[i] = vba_real_in_buff + in_offset;
      ERRCHK_ALWAYS(vba.on_device.in[i] != NULL);
      in_offset += vba.counts[i];
      if (vtxbuf_is_auxiliary[i])
      {
        vba.on_device.out[i] = vba.on_device.in[i];
        ERRCHK_ALWAYS(vba.on_device.out[i] != NULL);
      }else{
        vba.on_device.out[i] = (vba_real_out_buff + out_offset);
        out_offset += vba.counts[i];
        if(vba.on_device.out[i] == NULL)
        {
         	 ERRCHK_ALWAYS(vba.on_device.out[i] != NULL);
        }
      }
    }
  }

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
        vba->profile_reduce_buffers[i].transposed.data = NULL;
        ac_free_scratchpad_real(i+NUM_REAL_OUTPUTS);

        ERRCHK_CUDA_ALWAYS(acFree(*vba->profile_reduce_buffers[i].cub_tmp));
	free(vba->profile_reduce_buffers[i].cub_tmp);
	free(vba->profile_reduce_buffers[i].cub_tmp_size);
    }
    //TP: will break if allocated with compressed memory but too lazy to fix now: :(
    if(vba->profile_transposed_pool) ERRCHK_CUDA_ALWAYS(acFree(vba->profile_transposed_pool));
    vba->profile_transposed_pool = NULL;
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
  for (int i = 0; i < NUM_PROFILES; ++i) {
    const size_t bytes = prof_size(Profile(i),dims[i].m1);
    acDeviceFree(&pba->in[i],  bytes);
    acDeviceFree(&pba->out[i], bytes);
    pba->in[i]  = NULL;
    pba->out[i] = NULL;
  }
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
		AcReal* dst = vba.profile_reduce_buffers[variable].src.data;
		acKernelFlush(0,dst,counts,get_reduce_state_flush_var_real(op));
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

