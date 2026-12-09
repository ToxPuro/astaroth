/*
    Copyright (C) 2014-2026, Johannes Pekkila, Touko Puro, Miikka Vaisala.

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
#include "vtxbuf_is_communicated_func.h"

#if AC_CPU_BUILD
#define KERNEL_DIMS_PREFIX \
	for(int threadIdx_x = 0; threadIdx_x < dims.x; ++threadIdx_x) \
	{ \
		for(int threadIdx_y = 0; threadIdx_y < dims.y; ++threadIdx_y) \
		{ \
			for(int threadIdx_z = 0; threadIdx_z < dims.z; ++threadIdx_z) \
			{ \
				const int3 threadIdx = (int3){threadIdx_x,threadIdx_y,threadIdx_z}; 


#define KERNEL_POSTFIX \
			} \
		} \
	} \

#else

#define KERNEL_DIMS_PREFIX
#define KERNEL_POSTFIX

#endif //AC_CPU_BUILD

#pragma once
/*
  Reduced-precision halo exchanges (AC_halo_exchange_precision, see built-in/variables.h):
  a field is communicated in the lower of its storage precision and the requested
  communication precision. The conversion happens only in the pack/unpack kernels,
  all computation stays in the storage precision.
*/
static inline __device__ AcPrecision
ac_comm_precision(const AcPrecision storage, const AcPrecision comm_precision)
{
	// AC_REAL_PRECISION < AC_SINGLE_PRECISION < AC_HALF_PRECISION
	return storage > comm_precision ? storage : comm_precision;
}
static inline __device__ __half
ac_float_to_half(const float x)
{
#if AC_CPU_BUILD
	// __half is _Float16 in the CPU build (see astaroth_device_headers.h)
	return (__half)x;
#else
	return __float2half_rn(x);
#endif
}
static inline __device__ float
ac_half_to_float(const __half x)
{
#if AC_CPU_BUILD
	return (float)x;
#else
	return __half2float(x);
#endif
}
//TP: the fields a partial packing kernel operates on are passed as a bitmask (bit f set: Field f is selected)
//    instead of a list of VertexBufferHandles, to keep the kernel parameter list short.
//    Two 64-bit words: supports up to AC_FIELD_MASK_MAX_FIELDS fields.
//    The selected fields are packed in ascending Field order (the same on the packing and unpacking side).
#define AC_FIELD_MASK_MAX_FIELDS (128)
typedef struct
{
	unsigned long long bits[2];
} AcFieldMask;
static constexpr int AC_FIELD_MASK_NUM_FIELDS = NUM_VTXBUF_HANDLES < AC_FIELD_MASK_MAX_FIELDS ? NUM_VTXBUF_HANDLES : AC_FIELD_MASK_MAX_FIELDS;
static inline __device__ bool
ac_field_selected(const AcFieldMask mask, const int field)
{
	return (mask.bits[field >> 6] >> (field & 63)) & 1ULL;
}
static AcFieldMask
ac_make_field_mask(const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs)
{
	AcFieldMask mask{};
	for(size_t i = 0; i < num_vtxbufs; ++i)
	{
		const int field = vtxbufs[i];
		if(field < 0 || field >= AC_FIELD_MASK_MAX_FIELDS)
		{
			fprintf(stderr,"AC ERROR: the packing kernels support only fields with index < %d (got %d)\n",AC_FIELD_MASK_MAX_FIELDS,field);
			fflush(stderr);
			exit(EXIT_FAILURE);
		}
		const unsigned long long bit = 1ULL << (field & 63);
		if(mask.bits[field >> 6] & bit)
		{
			fprintf(stderr,"AC ERROR: field %d given twice to a packing kernel\n",field);
			fflush(stderr);
			exit(EXIT_FAILURE);
		}
		mask.bits[field >> 6] |= bit;
	}
	return mask;
}
//TP: field pointers indexed by Field
struct GpuVtxBufHandles 
{
	void* ptr[NUM_VTXBUF_HANDLES+1];
};
static GpuVtxBufHandles
ac_get_vtxbuf_handles(const VertexBufferArray& vba)
{
	GpuVtxBufHandles handles{};
	for(int i = 0; i < NUM_VTXBUF_HANDLES; ++i) handles.ptr[i] = vba.on_device.in[i];
	return handles;
}
#include "ac_coarse_z.h"

static inline __device__ int3
is_on_boundary()
{
    const int x = (VAL(AC_domain_coordinates).x == VAL(AC_domain_decomposition).x - 1 ||
                                VAL(AC_domain_coordinates).x == 0);
    const int y = (VAL(AC_domain_coordinates).y == VAL(AC_domain_decomposition).y - 1 ||
                                VAL(AC_domain_coordinates).y == 0);
    const int z = (VAL(AC_domain_coordinates).z == VAL(AC_domain_decomposition).z - 1 ||
                                VAL(AC_domain_coordinates).z == 0);
    return (int3){x,y,z};
}

//TP: this could be rewritten to return real2 or real3 but works the way it is for now
static inline __device__ AcReal
lagrangian_correction(const int j, const Field2 coords, const int3 indexes)
{
	const int3 on_boundary = is_on_boundary();
	const AcReal x_coeff = on_boundary.x*(j == coords.x)*VAL(AC_len).x;
	const AcReal y_coeff = on_boundary.y*(j == coords.y)*VAL(AC_len).y;
        return  x_coeff*((indexes.x >= VAL(AC_nlocal_max).x) - (indexes.x < VAL(AC_nmin).x))
              + y_coeff*((indexes.y >= VAL(AC_nlocal_max).y) - (indexes.y < VAL(AC_nmin).y));
}
static inline __device__ AcReal
lagrangian_correction(const int j, const Field3 coords, const int3 indexes)
{
	const int3 on_boundary = is_on_boundary();
	const AcReal x_coeff = on_boundary.x*(j == coords.x)*VAL(AC_len).x;
	const AcReal y_coeff = on_boundary.y*(j == coords.y)*VAL(AC_len).y;
	const AcReal z_coeff = on_boundary.z*(j == coords.z)*VAL(AC_len).z;
        return  x_coeff*((indexes.x >= VAL(AC_nlocal_max).x) - (indexes.x < VAL(AC_nmin).x))
              + y_coeff*((indexes.y >= VAL(AC_nlocal_max).y) - (indexes.y < VAL(AC_nmin).y))
              + z_coeff*((indexes.z >= VAL(AC_nlocal_max).z) - (indexes.z < VAL(AC_nmin).z));
}



static __global__ void
kernel_partial_pack_data_rb(const GpuVtxBufHandles in, const int3 vba_start, const int3 dims,
                         AcRealPacked* packed, const AcFieldMask fields, const int3 offset)
{
    KERNEL_DIMS_PREFIX
    const int i_packed = threadIdx.x + blockIdx.x * blockDim.x + offset.x;
    const int j_packed = threadIdx.y + blockIdx.y * blockDim.y + offset.y;
    const int k_packed = threadIdx.z + blockIdx.z * blockDim.z + offset.z;


    // If within the start-end range (this allows threadblock dims that are not
    // divisible by end - start)
    if (i_packed >= dims.x || //
        j_packed >= dims.y || //
        k_packed >= dims.z) {
        return;
    }

    const int i_unpacked = 2*i_packed + vba_start.x;
    const int j_unpacked = 2*j_packed + vba_start.y;
    const int k_unpacked = 2*k_packed + vba_start.z;

    const int packed_idx   = i_packed +        //
                             j_packed * dims.x + //
                             k_packed * dims.x * dims.y;

    const size_t vtxbuf_offset = dims.x * dims.y * dims.z;

    size_t i = 0;
    for (int j = 0; j < AC_FIELD_MASK_NUM_FIELDS; ++j)
    {
	if(!ac_field_selected(fields,j)) continue;
        const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
	const int dst_idx = packed_idx + i * vtxbuf_offset;
        packed[dst_idx] = ((AcReal*)in.ptr[j])[unpacked_idx];
	++i;
    }
    KERNEL_POSTFIX
}


static __global__ void
kernel_partial_pack_data(const GpuVtxBufHandles in, const int3 vba_start, const int3 dims,
                         AcRealPacked* packed, float* single_packed, __half* half_packed, const AcFieldMask fields,
                 const AcPrecision comm_precision)

{
    KERNEL_DIMS_PREFIX
    const int i_packed = threadIdx.x + blockIdx.x * blockDim.x;
    const int j_packed = threadIdx.y + blockIdx.y * blockDim.y;
    const int k_packed = threadIdx.z + blockIdx.z * blockDim.z;


    // If within the start-end range (this allows threadblock dims that are not
    // divisible by end - start)
    if (i_packed >= dims.x || //
        j_packed >= dims.y || //
        k_packed >= dims.z) {
        return;
    }

    const int i_unpacked = i_packed + vba_start.x;
    const int j_unpacked = j_packed + vba_start.y;
    const int k_unpacked = coarse_z_src(j_unpacked, k_packed + vba_start.z, vba_start.z, dims.z);

    const int packed_idx   = i_packed +        //
                           j_packed * dims.x + //
                           k_packed * dims.x * dims.y;

    const size_t vtxbuf_offset = dims.x * dims.y * dims.z;

    //#pragma unroll
    size_t double_offset = 0;
    size_t single_offset = 0;
    size_t half_offset   = 0;
    for (int j = 0; j < AC_FIELD_MASK_NUM_FIELDS; ++j)
    {
	if(!ac_field_selected(fields,j)) continue;
        const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
	const AcPrecision storage = vtxbuf_device_precision[j];
	const AcPrecision comm    = ac_comm_precision(storage,comm_precision);
	if(comm == AC_SINGLE_PRECISION)
	{
		const int dst_idx = packed_idx + single_offset * vtxbuf_offset;
        	single_packed[dst_idx] = storage == AC_SINGLE_PRECISION
				       ? ((float*)in.ptr[j])[unpacked_idx]
				       : (float)((AcReal*)in.ptr[j])[unpacked_idx];
		single_offset++;
	}
	else if(comm == AC_HALF_PRECISION)
	{
		const int dst_idx = packed_idx + half_offset * vtxbuf_offset;
        	half_packed[dst_idx] = storage == AC_HALF_PRECISION   ? ((__half*)in.ptr[j])[unpacked_idx]
				     : storage == AC_SINGLE_PRECISION ? ac_float_to_half(((float*)in.ptr[j])[unpacked_idx])
				     :                                  ac_float_to_half((float)((AcReal*)in.ptr[j])[unpacked_idx]);
		half_offset++;
	}
	else
	{
		const int dst_idx = packed_idx + double_offset * vtxbuf_offset;
        	packed[dst_idx] = ((AcReal*)in.ptr[j])[unpacked_idx];
		double_offset++;
	}
    }
    KERNEL_POSTFIX
}

static __global__ void
kernel_partial_move_data(GpuVtxBufHandles in, const int3 src_start, const int3 dst_start, const int3 dims,
                         const AcFieldMask fields)
{
    KERNEL_DIMS_PREFIX
    const int i_packed = threadIdx.x + blockIdx.x * blockDim.x;
    const int j_packed = threadIdx.y + blockIdx.y * blockDim.y;
    const int k_packed = threadIdx.z + blockIdx.z * blockDim.z;

    // If within the start-end range (this allows threadblock dims that are not
    // divisible by end - start)
    if (i_packed >= dims.x || //
        j_packed >= dims.y || //
        k_packed >= dims.z) {
        return;
    }

    const int i_unpacked = i_packed + src_start.x;
    const int j_unpacked = j_packed + src_start.y;
    const int k_unpacked = coarse_z_src(j_unpacked, k_packed + src_start.z, src_start.z, dims.z);

    const int i_dst = i_packed + dst_start.x;
    const int j_dst = j_packed + dst_start.y;
    const int k_dst = k_packed + dst_start.z;



    //#pragma unroll
    for (int j = 0; j < AC_FIELD_MASK_NUM_FIELDS; ++j)
    {
	if(!ac_field_selected(fields,j)) continue;
        const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
        const int dst_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_dst, j_dst, k_dst,VAL(vtxbuf_device_dims[j]));
        ((AcReal*)in.ptr[j])[dst_idx] = ((AcReal*)in.ptr[j])[unpacked_idx];
#if AC_LAGRANGIAN_GRID
        	((AcReal*)in.ptr[j])[dst_idx] += lagrangian_correction(j, AC_COORDS, (int3){i_dst, j_dst, k_dst});
#endif
    }
    KERNEL_POSTFIX
}

//TP: does not work with variable dimensions for now!!
static __global__ void
kernel_shear_partial_unpack_data(GpuVtxBufHandles in, const AcReal* packed, const int3 vba_start, const int3 dims,
                           const AcFieldMask fields, const size_t num_vtxbufs
			   , const AcShearInterpolationCoeffs coeffs, const int offset
			   )
{
    KERNEL_DIMS_PREFIX
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = threadIdx.z + blockIdx.z * blockDim.z;

    // If within the start-end range (this allows threadblock dims that are not
    // divisible by end - start)
    if (i >= dims.x || //
        j >= dims.y || //
        k >= dims.z) {
        return;
    }

    const int i_unpacked = i + vba_start.x;
    const int j_unpacked = j + vba_start.y;
    const int k_unpacked = k + vba_start.z;

    const bool on_left_boundary = i_unpacked < NGHOST;

    const int unpacked_idx = DEVICE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked);

   
    //TP: message dimensions do not line up with kernel dims since we get volumes with ny but want to populate whole my
    const int3 message_dims = 
    {
	    dims.x,
	    VAL(AC_nlocal).y,
	    dims.z
    };
    //TP: the wonky indexing is because we get 3d halos from multiple processes and these are contiguous in y,
    //    with each process halo coming after another
    const auto get_index = [&](const int x, const int y, const int z, const int vtxbuf_index)
    {
	    return 
		    x +
		    (y % message_dims.y) * message_dims.x +
		    z * message_dims.x * message_dims.y   +
		    vtxbuf_index * message_dims.x*message_dims.y*message_dims.z +
		    (y / message_dims.y) * message_dims.x*message_dims.y*message_dims.z*num_vtxbufs;
    };
    
    const int x = i;
    const int y = j + offset;
    const int z = k;
    //TP: vtxbuf_index: the slot of field j in the packed buffer (the selected fields in ascending order, num_vtxbufs of them)
    size_t vtxbuf_index = 0;
    for(int j = 0; j < AC_FIELD_MASK_NUM_FIELDS; ++j)
    {
	if(!ac_field_selected(fields,j)) continue;
    	if(on_left_boundary)
    	{
    	    AcReal res  = coeffs.c1*packed[get_index(x,y+2,z,vtxbuf_index)];
    	    res        += coeffs.c2*packed[get_index(x,y+1,z,vtxbuf_index)];
    	    res        += coeffs.c3*packed[get_index(x,y+0,z,vtxbuf_index)];
    	    res        += coeffs.c4*packed[get_index(x,y-1,z,vtxbuf_index)];
    	    res        += coeffs.c5*packed[get_index(x,y-2,z,vtxbuf_index)];
    	    res        += coeffs.c6*packed[get_index(x,y-3,z,vtxbuf_index)];
	    ((AcReal*)in.ptr[j])[unpacked_idx] = res;
    	}
    	else
    	{
    	    AcReal res  = coeffs.c1*packed[get_index(x,y-2,z,vtxbuf_index)];
    	    res        += coeffs.c2*packed[get_index(x,y-1,z,vtxbuf_index)];
    	    res        += coeffs.c3*packed[get_index(x,y-0,z,vtxbuf_index)];
    	    res        += coeffs.c4*packed[get_index(x,y+1,z,vtxbuf_index)];
    	    res        += coeffs.c5*packed[get_index(x,y+2,z,vtxbuf_index)];
    	    res        += coeffs.c6*packed[get_index(x,y+3,z,vtxbuf_index)];
	    ((AcReal*)in.ptr[j])[unpacked_idx] = res;
    	}
	++vtxbuf_index;
    }
    KERNEL_POSTFIX
}

static __global__ void
kernel_partial_unpack_data(GpuVtxBufHandles in, const AcReal* packed, const float* single_packed, const __half* half_packed, const int3 vba_start, const int3 dims,
                           const AcFieldMask fields, const bool reverse_y, const AcPrecision comm_precision)
{
    KERNEL_DIMS_PREFIX
    const int i_packed = threadIdx.x + blockIdx.x * blockDim.x;
    const int j_packed = threadIdx.y + blockIdx.y * blockDim.y;
    const int k_packed = threadIdx.z + blockIdx.z * blockDim.z;

    // If within the start-end range (this allows threadblock dims that are not
    // divisible by end - start)
    if (i_packed >= dims.x || //
        j_packed >= dims.y || //
        k_packed >= dims.z) {
        return;
    }

    const int i_unpacked = i_packed + vba_start.x;
    //reverse_y: halo received across a pole (rows are mirrored)
    const int j_unpacked = (reverse_y ? dims.y-1-j_packed : j_packed) + vba_start.y;
    const int k_unpacked = k_packed + vba_start.z;

    const int packed_idx   = i_packed +        //
                           j_packed * dims.x + //
                           k_packed * dims.x * dims.y;

    const size_t vtxbuf_offset = dims.x * dims.y * dims.z;

    //#pragma unroll
    size_t double_offset = 0;
    size_t single_offset = 0;
    size_t half_offset = 0;
     for (int j = 0; j < AC_FIELD_MASK_NUM_FIELDS; ++j)
     {
	     if(!ac_field_selected(fields,j)) continue;
    	     const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
	     const AcPrecision storage = vtxbuf_device_precision[j];
	     const AcPrecision comm    = ac_comm_precision(storage,comm_precision);
	     if(comm == AC_SINGLE_PRECISION)
	     {
		const float val = single_packed[packed_idx + single_offset * vtxbuf_offset];
		if(storage == AC_SINGLE_PRECISION) ((float*)in.ptr[j])[unpacked_idx]  = val;
		else                               ((AcReal*)in.ptr[j])[unpacked_idx] = (AcReal)val;
		++single_offset;
	     }
	     else if(comm == AC_HALF_PRECISION)
	     {
		const __half val = half_packed[packed_idx + half_offset * vtxbuf_offset];
		if(storage == AC_HALF_PRECISION)        ((__half*)in.ptr[j])[unpacked_idx] = val;
		else if(storage == AC_SINGLE_PRECISION) ((float*)in.ptr[j])[unpacked_idx]  = ac_half_to_float(val);
		else                                    ((AcReal*)in.ptr[j])[unpacked_idx] = (AcReal)ac_half_to_float(val);
		++half_offset;
	     }
	     else
	     {
	        ((AcReal*)in.ptr[j])[unpacked_idx] = packed[packed_idx + double_offset * vtxbuf_offset];
#if AC_LAGRANGIAN_GRID
             	((AcReal*)in.ptr[j])[unpacked_idx] += lagrangian_correction(j, AC_COORDS, (int3){i_unpacked, j_unpacked, k_unpacked});
#endif
		++double_offset;
	     }
     }
     KERNEL_POSTFIX
}

AcResult
acKernelPackDataFull(const cudaStream_t stream, const VertexBufferArray vba, const Volume vba_start,
                 const Volume dims, AcRealPacked* packed)
{
    catch_previous_errors_debug(AcKernel(0),"when packing data");
    //TP: the DSL kernel AC_PACK_FULL (built-in/kernels.h) is launched through acLaunchKernel, which launches its
    //    contiguous variant (field pointers passed as a single base pointer) if the fields are contiguous in memory.
    //    It is autotuned per segment shape; acc_runtime.cu always autotunes it locally (no MPI gather), since ranks
    //    pack their segments asynchronously and in different orders.
    if (dims.x == 0 || dims.y == 0 || dims.z == 0) return AC_SUCCESS;
    VertexBufferArray dsl_vba = vba;
    acLoadKernelParams(dsl_vba.on_device.kernel_input_params, AC_PACK_FULL, (AcReal*)packed, vba_start, dims);
    return acLaunchKernel(AC_PACK_FULL, stream, vba_start, vba_start + dims, dsl_vba);
}

AcResult
acKernelUnpackDataFull(const cudaStream_t stream, const AcRealPacked* packed, const Volume vba_start,
                   const Volume dims, VertexBufferArray vba, const bool reverse_y = false)
{
    catch_previous_errors_debug(AcKernel(0),"when packing data");
    //TP: see acKernelPackDataFull
    if (dims.x == 0 || dims.y == 0 || dims.z == 0) return AC_SUCCESS;
    VertexBufferArray dsl_vba = vba;
    acLoadKernelParams(dsl_vba.on_device.kernel_input_params, AC_UNPACK_FULL, const_cast<AcReal*>(packed), vba_start, dims, reverse_y);
    return acLaunchKernel(AC_UNPACK_FULL, stream, vba_start, vba_start + dims, dsl_vba);
}


AcResult
acKernelPackData(const cudaStream_t stream, const VertexBufferArray vba,
                        const Volume vba_start, const Volume dims, 
			AcRealPacked* packed,
			float*  single_packed,
			__half* half_packed,
                        const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			const AcPrecision comm_precision)
{
    (void)stream;
    //done to ensure performance backwards compatibility
    if(num_vtxbufs == NUM_COMMUNICATED_FIELDS && (NUM_HALF_PRECISION_VTXBUF_HANDLES + NUM_SINGLE_PRECISION_VTXBUF_HANDLES) == 0
       && comm_precision == AC_REAL_PRECISION)
	    return acKernelPackDataFull(stream,vba,vba_start,dims,packed);

    catch_previous_errors_debug(AcKernel(0),"when packing data");
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(dims.x / (double)tpb.x),
                   (unsigned int)ceil(dims.y / (double)tpb.y),
                   (unsigned int)ceil(dims.z / (double)tpb.z)};

    const GpuVtxBufHandles gpu_handles = ac_get_vtxbuf_handles(vba);
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    KERNEL_LAUNCH(kernel_partial_pack_data,bpg,tpb,0,stream)(gpu_handles,to_int3(vba_start), to_int3(dims), packed, single_packed, half_packed,
                                                      fields, comm_precision);
    ERRCHK_CUDA_KERNEL();

    return AC_SUCCESS;
}

AcResult
acKernelPackDataRB(const cudaStream_t stream, const VertexBufferArray vba,
                        const Volume vba_start, const Volume dims, AcRealPacked* packed,
                        const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			const int3 offset)
{
    catch_previous_errors_debug(AcKernel(0),"when packing data");
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(dims.x / (double)tpb.x),
                   (unsigned int)ceil(dims.y / (double)tpb.y),
                   (unsigned int)ceil(dims.z / (double)tpb.z)};

    const GpuVtxBufHandles gpu_handles = ac_get_vtxbuf_handles(vba);
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    KERNEL_LAUNCH(kernel_partial_pack_data_rb,bpg,tpb,0,stream)(gpu_handles, to_int3(vba_start), to_int3(dims), packed, fields, offset);
    ERRCHK_CUDA_KERNEL();

    return AC_SUCCESS;
}


AcResult
acKernelPackData(const cudaStream_t stream, const VertexBufferArray vba,
                        const Volume vba_start, const Volume dims, AcRealPacked* packed)
{
	return acKernelPackDataFull(stream,vba,vba_start,dims,packed);
}

AcResult
acKernelUnpackData(const cudaStream_t stream, 
		          const AcRealPacked* packed, 
			  const float* single_packed,
			  const __half* half_packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs, const bool reverse_y,
			  const AcPrecision comm_precision)
{
    //done to ensure performance backwards compatibility
    if(num_vtxbufs == NUM_COMMUNICATED_FIELDS && (NUM_HALF_PRECISION_FIELDS + NUM_SINGLE_PRECISION_FIELDS) == 0
       && comm_precision == AC_REAL_PRECISION)
	    return acKernelUnpackDataFull(stream,packed,vba_start,dims,vba,reverse_y);
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(dims.x / (double)tpb.x),
                   (unsigned int)ceil(dims.y / (double)tpb.y),
                   (unsigned int)ceil(dims.z / (double)tpb.z)};
    const GpuVtxBufHandles gpu_handles = ac_get_vtxbuf_handles(vba);
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    KERNEL_LAUNCH(kernel_partial_unpack_data,bpg,tpb,0,stream)(gpu_handles,packed, single_packed, half_packed, to_int3(vba_start), to_int3(dims), 
                                                        fields, reverse_y, comm_precision);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
}

AcResult
acKernelShearUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			  const AcShearInterpolationCoeffs coeffs, const int offset
			  )
{ 
    (void)stream;
    //done to ensure performance backwards compatibility
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(dims.x / (double)tpb.x),
                   (unsigned int)ceil(dims.y / (double)tpb.y),
                   (unsigned int)ceil(dims.z / (double)tpb.z)};
    const GpuVtxBufHandles gpu_handles = ac_get_vtxbuf_handles(vba);
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    KERNEL_LAUNCH(kernel_shear_partial_unpack_data,bpg,tpb,0,stream)(gpu_handles,packed, to_int3(vba_start), to_int3(dims), 
                                                        fields, num_vtxbufs, coeffs, offset);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
}

AcResult
acKernelMoveData(const cudaStream_t stream, const Volume src_start, const Volume dst_start, const Volume src_dims, const Volume dst_dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs)
{
    (void)stream;
    if(src_dims != dst_dims)
    {
	    fprintf(stderr,"src and dst dims have to be the same\n");
	    fflush(stderr);
	    exit(EXIT_FAILURE);
    }
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(src_dims.x / (double)tpb.x),
                   (unsigned int)ceil(src_dims.y / (double)tpb.y),
                   (unsigned int)ceil(src_dims.z / (double)tpb.z)};
    const GpuVtxBufHandles gpu_handles = ac_get_vtxbuf_handles(vba);
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    KERNEL_LAUNCH(kernel_partial_move_data,bpg,tpb,0,stream)(gpu_handles,to_int3(src_start), to_int3(dst_start), to_int3(src_dims) ,
                                                        fields);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
}

AcResult
acKernelUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba)
{
	return acKernelUnpackDataFull(stream,packed,vba_start,dims,vba);
}

