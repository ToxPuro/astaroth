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
#define KERNEL_PREFIX \
	for(int threadIdx_x = 0; threadIdx_x < (int)end.x-(int)start.x; ++threadIdx_x) \
	{ \
		for(int threadIdx_y = 0; threadIdx_y < (int)end.y-(int)start.y; ++threadIdx_y) \
		{ \
			for(int threadIdx_z = 0; threadIdx_z < (int)end.z-(int)start.z; ++threadIdx_z) \
			{ \
				const int3 threadIdx = (int3){threadIdx_x,threadIdx_y,threadIdx_z}; 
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

#define KERNEL_PREFIX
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
struct GpuVtxBufHandles 
{
	//we pad by one in case there is no communicated fields
	VertexBufferHandle field[NUM_COMMUNICATED_FIELDS+1];
	void* ptr[NUM_VTXBUF_HANDLES+1];
};
/*
  Grid coarsening in z near the y boundaries (see AC_coarse_z_ncoarse in built-in/variables.h).
  Returns the coarsening factor nphi of row y (0 if the row is not coarsened).
*/
static inline __device__ int
coarse_z_nphi(const int y)
{
    const int ncoarse = VAL(AC_coarse_z_ncoarse);
    if (ncoarse <= 1) return 0;
    int k = 0;
    if (VAL(AC_domain_coordinates).y == 0)                                k = y - VAL(AC_nmin).y + 1;
    if ((k < 1 || k > ncoarse-1) && VAL(AC_domain_coordinates).y == VAL(AC_domain_decomposition).y-1)
                                                                          k = VAL(AC_nlocal_max).y - y;
    if (k < 1 || k > ncoarse-1) return 0;
    if (VAL(AC_coarse_z_rule) == 0) return (ncoarse + k - 1)/k;
    // 'two-step' (see AC_coarse_z_rule): same rule as coarse_nphi in Pencil Code's grid.f90
    const int nzg = VAL(AC_ngrid).z;
    int n1 = 1;
    for (int d = min(ncoarse, nzg); d >= 1; --d) if (nzg % d == 0) { n1 = d; break; }
    const double dth = M_PI/VAL(AC_ngrid).y;
    if (VAL(AC_coarse_z_rule) == 1)
    {
        const double target = n1*sin(0.5*dth)/sin((k-0.5)*dth)*(1.-1e-9);
        for (int d = 1; d <= nzg; ++d) if (nzg % d == 0 && d >= target) return d > 1 ? d : 0;
        return 0;
    }
    // 'two-step-nested': each factor the smallest divisor of the previous row's factor above the threshold
    int nphi = n1;
    for (int kk = 2; kk <= k; ++kk)
    {
        const double target = n1*sin(0.5*dth)/sin((kk-0.5)*dth)*(1.-1e-9);
        for (int d = 1; d <= nphi; ++d) if (nphi % d == 0 && d >= target) { nphi = d; break; }
    }
    return nphi > 1 ? nphi : 0;
}
/*
  z index of the point to be sent for the point (y,z) of a halo segment starting at z0 with z extent nz_seg.
  In the coarsened rows, a segment sent in z (z extent NGHOST, at the lower or upper end of the domain)
  takes the NGHOST nearest coarse-grid points instead of the NGHOST nearest points (as Pencil Code's mpicomm).
*/
static inline __device__ int
coarse_z_src(const int y, const int z, const int z0, const int nz_seg)
{
    if (VAL(AC_coarse_z_ncoarse) <= 1 || nz_seg != NGHOST) return z;
    const int nphi = coarse_z_nphi(y);
    if (nphi <= 1) return z;
    const int n1 = VAL(AC_nmin).z;
    const int nz = VAL(AC_nlocal).z;
    const int first = n1 + ((nphi - nz % nphi)*VAL(AC_domain_coordinates).z) % nphi;
    if (z0 == n1) return first + (z-n1)*nphi;
    if (z0 == n1+nz-NGHOST)
    {
        const int last = first + ((n1+nz-1-first)/nphi)*nphi;
        return last - (n1+nz-1-z)*nphi;
    }
    return z;
}

static __global__ void
kernel_pack_data(const GpuVtxBufHandles in, const int3 vba_start, const int3 dims,
                 AcRealPacked* packed)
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
    int i = 0;
    for (int j = 0; j < NUM_VTXBUF_HANDLES; ++j)
    {
      const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
      const int dst_idx = packed_idx + i * vtxbuf_offset;
      i += is_communicated(static_cast<Field>(j));
      if(is_communicated(static_cast<Field>(j))) packed[dst_idx] = ((AcReal*)in.ptr[j])[unpacked_idx];
    }
    KERNEL_POSTFIX
}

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
kernel_unpack_data(const AcRealPacked* packed, const int3 vba_start, const int3 dims,
                   GpuVtxBufHandles out, const bool reverse_y = false)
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

    int i = 0;
    for (int j = 0; j < NUM_VTXBUF_HANDLES; ++j)
    {
      if(is_communicated(static_cast<Field>(j)))
      {
        const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
        ((AcReal*)out.ptr[j])[unpacked_idx] = packed[packed_idx + i * vtxbuf_offset];
#if AC_LAGRANGIAN_GRID
      	((AcReal*)out.ptr[j])[unpacked_idx] += lagrangian_correction(j, AC_COORDS, (int3){i_unpacked,j_unpacked,k_unpacked});
#endif
      }
      i += is_communicated(static_cast<Field>(j));
    }
    KERNEL_POSTFIX
}

static __global__ void
kernel_partial_pack_data_rb(const GpuVtxBufHandles in, const int3 vba_start, const int3 dims,
                         AcRealPacked* packed, size_t num_vtxbufs, const int3 offset)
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

    //#pragma unroll
    for (size_t i = 0; i < num_vtxbufs; ++i)
    {
	const int j = in.field[i];
        const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
	const int dst_idx = packed_idx + i * vtxbuf_offset;
        packed[dst_idx] = ((AcReal*)in.ptr[i])[unpacked_idx];
    }
    KERNEL_POSTFIX
}


static __global__ void
kernel_partial_pack_data(const GpuVtxBufHandles in, const int3 vba_start, const int3 dims,
                         AcRealPacked* packed, float* single_packed, __half* half_packed, size_t num_vtxbufs,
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
    for (size_t i = 0; i < num_vtxbufs; ++i)
    {
	const int j = in.field[i];
        const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
	const AcPrecision storage = vtxbuf_device_precision[j];
	const AcPrecision comm    = ac_comm_precision(storage,comm_precision);
	if(comm == AC_SINGLE_PRECISION)
	{
		const int dst_idx = packed_idx + single_offset * vtxbuf_offset;
        	single_packed[dst_idx] = storage == AC_SINGLE_PRECISION
				       ? ((float*)in.ptr[i])[unpacked_idx]
				       : (float)((AcReal*)in.ptr[i])[unpacked_idx];
		single_offset++;
	}
	else if(comm == AC_HALF_PRECISION)
	{
		const int dst_idx = packed_idx + half_offset * vtxbuf_offset;
        	half_packed[dst_idx] = storage == AC_HALF_PRECISION   ? ((__half*)in.ptr[i])[unpacked_idx]
				     : storage == AC_SINGLE_PRECISION ? ac_float_to_half(((float*)in.ptr[i])[unpacked_idx])
				     :                                  ac_float_to_half((float)((AcReal*)in.ptr[i])[unpacked_idx]);
		half_offset++;
	}
	else
	{
		const int dst_idx = packed_idx + double_offset * vtxbuf_offset;
        	packed[dst_idx] = ((AcReal*)in.ptr[i])[unpacked_idx];
		double_offset++;
	}
    }
    KERNEL_POSTFIX
}

static __global__ void
kernel_partial_move_data(GpuVtxBufHandles in, const int3 src_start, const int3 dst_start, const int3 dims,
                         size_t num_vtxbufs)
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
    for (size_t i = 0; i < num_vtxbufs; ++i)
    {
	const int j = in.field[i];
        const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
        const int dst_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_dst, j_dst, k_dst,VAL(vtxbuf_device_dims[j]));
        ((AcReal*)in.ptr[i])[dst_idx] = ((AcReal*)in.ptr[i])[unpacked_idx];
#if AC_LAGRANGIAN_GRID
        	((AcReal*)in.ptr[i])[dst_idx] += lagrangian_correction(in.field[i], AC_COORDS, (int3){i_dst, j_dst, k_dst});
#endif
    }
    KERNEL_POSTFIX
}

//TP: does not work with variable dimensions for now!!
static __global__ void
kernel_shear_partial_unpack_data(GpuVtxBufHandles in, const AcReal* packed, const int3 vba_start, const int3 dims,
                           size_t num_vtxbufs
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
    for(size_t vtxbuf_index = 0; vtxbuf_index < num_vtxbufs; ++vtxbuf_index)
    {
    	if(on_left_boundary)
    	{
    	    AcReal res  = coeffs.c1*packed[get_index(x,y+2,z,vtxbuf_index)];
    	    res        += coeffs.c2*packed[get_index(x,y+1,z,vtxbuf_index)];
    	    res        += coeffs.c3*packed[get_index(x,y+0,z,vtxbuf_index)];
    	    res        += coeffs.c4*packed[get_index(x,y-1,z,vtxbuf_index)];
    	    res        += coeffs.c5*packed[get_index(x,y-2,z,vtxbuf_index)];
    	    res        += coeffs.c6*packed[get_index(x,y-3,z,vtxbuf_index)];
	    ((AcReal*)in.ptr[vtxbuf_index])[unpacked_idx] = res;
    	}
    	else
    	{
    	    AcReal res  = coeffs.c1*packed[get_index(x,y-2,z,vtxbuf_index)];
    	    res        += coeffs.c2*packed[get_index(x,y-1,z,vtxbuf_index)];
    	    res        += coeffs.c3*packed[get_index(x,y-0,z,vtxbuf_index)];
    	    res        += coeffs.c4*packed[get_index(x,y+1,z,vtxbuf_index)];
    	    res        += coeffs.c5*packed[get_index(x,y+2,z,vtxbuf_index)];
    	    res        += coeffs.c6*packed[get_index(x,y+3,z,vtxbuf_index)];
	    ((AcReal*)in.ptr[vtxbuf_index])[unpacked_idx] = res;
    	}
    }
    KERNEL_POSTFIX
}

static __global__ void
kernel_partial_unpack_data_rb(GpuVtxBufHandles in, const AcReal* packed,const int3 vba_start, const int3 dims,
                           size_t num_vtxbufs,
			   const int3 offset)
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

    //#pragma unroll
     for (size_t i = 0; i < num_vtxbufs; ++i)
     {
	     const int j = in.field[i];
    	     const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
	     ((AcReal*)in.ptr[i])[unpacked_idx] = packed[packed_idx + i * vtxbuf_offset];
#if AC_LAGRANGIAN_GRID       
             ((AcReal*)in.ptr[i])[unpacked_idx] += lagrangian_correction(j, AC_COORDS, (int3){i_unpacked, j_unpacked, k_unpacked});
#endif
     }
     KERNEL_POSTFIX
}

static __global__ void
kernel_partial_unpack_data(GpuVtxBufHandles in, const AcReal* packed, const float* single_packed, const __half* half_packed, const int3 vba_start, const int3 dims,
                           size_t num_vtxbufs, const bool reverse_y, const AcPrecision comm_precision)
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
     for (size_t i = 0; i < num_vtxbufs; ++i)
     {
	     const int j = in.field[i];
    	     const int unpacked_idx = DEVICE_VARIABLE_VTXBUF_IDX(i_unpacked, j_unpacked, k_unpacked,VAL(vtxbuf_device_dims[j]));
	     const AcPrecision storage = vtxbuf_device_precision[j];
	     const AcPrecision comm    = ac_comm_precision(storage,comm_precision);
	     if(comm == AC_SINGLE_PRECISION)
	     {
		const float val = single_packed[packed_idx + single_offset * vtxbuf_offset];
		if(storage == AC_SINGLE_PRECISION) ((float*)in.ptr[i])[unpacked_idx]  = val;
		else                               ((AcReal*)in.ptr[i])[unpacked_idx] = (AcReal)val;
		++single_offset;
	     }
	     else if(comm == AC_HALF_PRECISION)
	     {
		const __half val = half_packed[packed_idx + half_offset * vtxbuf_offset];
		if(storage == AC_HALF_PRECISION)        ((__half*)in.ptr[i])[unpacked_idx] = val;
		else if(storage == AC_SINGLE_PRECISION) ((float*)in.ptr[i])[unpacked_idx]  = ac_half_to_float(val);
		else                                    ((AcReal*)in.ptr[i])[unpacked_idx] = (AcReal)ac_half_to_float(val);
		++half_offset;
	     }
	     else
	     {
	        ((AcReal*)in.ptr[i])[unpacked_idx] = packed[packed_idx + double_offset * vtxbuf_offset];
#if AC_LAGRANGIAN_GRID
             	((AcReal*)in.ptr[i])[unpacked_idx] += lagrangian_correction(double_offset, AC_COORDS, (int3){i_unpacked, j_unpacked, k_unpacked});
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
    (void)stream;
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(dims.x / (double)tpb.x),
                   (unsigned int)ceil(dims.y / (double)tpb.y),
                   (unsigned int)ceil(dims.z / (double)tpb.z)};

    GpuVtxBufHandles handles;
    for(int i = 0; i < NUM_VTXBUF_HANDLES; ++i) handles.ptr[i] = vba.on_device.in[i];
    KERNEL_LAUNCH(kernel_pack_data,bpg,tpb,0,stream)(handles, to_int3(vba_start), to_int3(dims), packed);
    ERRCHK_CUDA_KERNEL();

    return AC_SUCCESS;
}

AcResult
acKernelUnpackDataFull(const cudaStream_t stream, const AcRealPacked* packed, const Volume vba_start,
                   const Volume dims, VertexBufferArray vba, const bool reverse_y = false)
{
    catch_previous_errors_debug(AcKernel(0),"when packing data");
    (void)stream;
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(dims.x / (double)tpb.x),
                   (unsigned int)ceil(dims.y / (double)tpb.y),
                   (unsigned int)ceil(dims.z / (double)tpb.z)};

    GpuVtxBufHandles handles;
    for(int i = 0; i < NUM_VTXBUF_HANDLES; ++i) handles.ptr[i] = vba.on_device.in[i];
    KERNEL_LAUNCH(kernel_unpack_data,bpg,tpb,0,stream)(packed, to_int3(vba_start), to_int3(dims), handles, reverse_y);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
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

    GpuVtxBufHandles gpu_handles;
    for(size_t i=0; i<num_vtxbufs; ++i)
    {
      gpu_handles.field[i] = vtxbufs[i];
      gpu_handles.ptr[i] = vba.on_device.in[vtxbufs[i]];
    }
    KERNEL_LAUNCH(kernel_partial_pack_data,bpg,tpb,0,stream)(gpu_handles,to_int3(vba_start), to_int3(dims), packed, single_packed, half_packed,
                                                      num_vtxbufs, comm_precision);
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

    GpuVtxBufHandles gpu_handles;
    for(size_t i=0; i<num_vtxbufs; ++i)
    {
      gpu_handles.field[i] = vtxbufs[i];
      gpu_handles.ptr[i] = vba.on_device.in[vtxbufs[i]];
    }
    KERNEL_LAUNCH(kernel_partial_pack_data_rb,bpg,tpb,0,stream)(gpu_handles, to_int3(vba_start), to_int3(dims), packed, num_vtxbufs,offset);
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
    GpuVtxBufHandles gpu_handles;
    for(size_t i=0; i<num_vtxbufs; ++i)
    {
      gpu_handles.field[i] = vtxbufs[i];
      gpu_handles.ptr[i] = vba.on_device.in[vtxbufs[i]];
    }
    KERNEL_LAUNCH(kernel_partial_unpack_data,bpg,tpb,0,stream)(gpu_handles,packed, single_packed, half_packed, to_int3(vba_start), to_int3(dims), 
                                                        num_vtxbufs, reverse_y, comm_precision);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
}

AcResult
acKernelUnpackDataRB(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			  const int3 offset
			  )
{
    const dim3 tpb{32, 8, 1};
    [[maybe_unused]] const dim3 bpg{(unsigned int)ceil(dims.x / (double)tpb.x),
                   (unsigned int)ceil(dims.y / (double)tpb.y),
                   (unsigned int)ceil(dims.z / (double)tpb.z)};
    GpuVtxBufHandles gpu_handles;
    for(size_t i=0; i<num_vtxbufs; ++i)
    {
      gpu_handles.field[i] = vtxbufs[i];
      gpu_handles.ptr[i] = vba.on_device.in[vtxbufs[i]];
    }
    KERNEL_LAUNCH(kernel_partial_unpack_data_rb,bpg,tpb,0,stream)(gpu_handles,packed, to_int3(vba_start), to_int3(dims), num_vtxbufs, offset);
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
    GpuVtxBufHandles gpu_handles;
    for(size_t i=0; i<num_vtxbufs; ++i)
    {
      gpu_handles.field[i] = vtxbufs[i];
      gpu_handles.ptr[i] = vba.on_device.in[vtxbufs[i]];
    }
    KERNEL_LAUNCH(kernel_shear_partial_unpack_data,bpg,tpb,0,stream)(gpu_handles,packed, to_int3(vba_start), to_int3(dims), 
                                                        num_vtxbufs, coeffs, offset);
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
    GpuVtxBufHandles gpu_handles;
    for(size_t i=0; i<num_vtxbufs; ++i)
    {
      gpu_handles.field[i] = vtxbufs[i];
      gpu_handles.ptr[i] = vba.on_device.in[vtxbufs[i]];
    }
    KERNEL_LAUNCH(kernel_partial_move_data,bpg,tpb,0,stream)(gpu_handles,to_int3(src_start), to_int3(dst_start), to_int3(src_dims) ,
                                                        num_vtxbufs);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
}

AcResult
acKernelUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba)
{
	return acKernelUnpackDataFull(stream,packed,vba_start,dims,vba);
}

