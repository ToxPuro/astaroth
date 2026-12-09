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
#pragma once
/*
  Halo packing. The kernels are the DSL kernels AC_PACK_FULL, AC_UNPACK_FULL, AC_PACK_PARTIAL, AC_UNPACK_PARTIAL,
  AC_PACK_PARTIAL_RB, AC_MOVE_PARTIAL and AC_SHEAR_UNPACK_PARTIAL in acc-runtime/built-in/kernels.h, launched through
  acLaunchKernel. It launches their contiguous variant if the fields they access are contiguous in memory: the kernel
  params are then a single base pointer (and for the partial kernels the 128-bit field mask) instead of the field pointers.
  The kernels are autotuned locally per segment shape (no MPI gather, see acc_runtime.cu), since the ranks pack their
  segments asynchronously and in different orders.

  Reduced-precision halo exchanges (AC_halo_exchange_precision, see built-in/variables.h): a field is communicated
  in the lower of its storage precision and the requested communication precision, in the real/float/__half buffer
  of that precision. The conversion happens only in the pack/unpack kernels, all computation stays in the storage precision.
*/
//TP: the fields a partial packing kernel operates on are passed as a bitmask (bit f set: Field f is selected)
//    instead of a list of VertexBufferHandles, to keep the kernel parameter list short.
//    Two 64-bit words: supports up to AC_FIELD_MASK_MAX_FIELDS fields. See ac_field_selected in ac_packing_helpers.h.
//    The selected fields are packed in ascending Field order (the same on the packing and unpacking side).
#define AC_FIELD_MASK_MAX_FIELDS (128)
typedef struct
{
	unsigned long long bits[2];
} AcFieldMask;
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
		const unsigned long long bit = 1ULL << (field % 64);
		if(mask.bits[field / 64] & bit)
		{
			fprintf(stderr,"AC ERROR: field %d given twice to a packing kernel\n",field);
			fflush(stderr);
			exit(EXIT_FAILURE);
		}
		mask.bits[field / 64] |= bit;
	}
	return mask;
}
static inline bool
ac_is_empty(const Volume dims)
{
    return dims.x == 0 || dims.y == 0 || dims.z == 0;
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
    //done to ensure performance backwards compatibility
    if(num_vtxbufs == NUM_COMMUNICATED_FIELDS && (NUM_HALF_PRECISION_VTXBUF_HANDLES + NUM_SINGLE_PRECISION_VTXBUF_HANDLES) == 0
       && comm_precision == AC_REAL_PRECISION)
	    return acKernelPackDataFull(stream,vba,vba_start,dims,packed);

    catch_previous_errors_debug(AcKernel(0),"when packing data");
    if (ac_is_empty(dims)) return AC_SUCCESS;
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    VertexBufferArray dsl_vba = vba;
    acLoadKernelParams(dsl_vba.on_device.kernel_input_params, AC_PACK_PARTIAL, (AcReal*)packed, single_packed, reinterpret_cast<float*>(half_packed), vba_start, dims,
                       (long long)fields.bits[0], (long long)fields.bits[1], (int)comm_precision);
    return acLaunchKernel(AC_PACK_PARTIAL, stream, vba_start, vba_start + dims, dsl_vba);
}

AcResult
acKernelPackDataRB(const cudaStream_t stream, const VertexBufferArray vba,
                        const Volume vba_start, const Volume dims, AcRealPacked* packed,
                        const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			const int3 offset)
{
    catch_previous_errors_debug(AcKernel(0),"when packing data");
    //TP: launched over [offset, dims) of the packed index space, see AC_PACK_PARTIAL_RB
    if (offset.x < 0 || offset.y < 0 || offset.z < 0)
    {
        fprintf(stderr,"AC ERROR: negative red-black offset (%d,%d,%d)\n",offset.x,offset.y,offset.z);
        fflush(stderr);
        exit(EXIT_FAILURE);
    }
    const Volume start = {(size_t)offset.x, (size_t)offset.y, (size_t)offset.z};
    if (ac_is_empty(dims) || start.x >= dims.x || start.y >= dims.y || start.z >= dims.z) return AC_SUCCESS;
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    VertexBufferArray dsl_vba = vba;
    acLoadKernelParams(dsl_vba.on_device.kernel_input_params, AC_PACK_PARTIAL_RB, (AcReal*)packed, vba_start, dims,
                       (long long)fields.bits[0], (long long)fields.bits[1]);
    return acLaunchKernel(AC_PACK_PARTIAL_RB, stream, start, dims, dsl_vba);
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
    catch_previous_errors_debug(AcKernel(0),"when unpacking data");
    if (ac_is_empty(dims)) return AC_SUCCESS;
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    VertexBufferArray dsl_vba = vba;
    acLoadKernelParams(dsl_vba.on_device.kernel_input_params, AC_UNPACK_PARTIAL, const_cast<AcReal*>(packed),
                       const_cast<float*>(single_packed), reinterpret_cast<float*>(const_cast<__half*>(half_packed)), vba_start, dims,
                       (long long)fields.bits[0], (long long)fields.bits[1], (int)comm_precision, reverse_y);
    return acLaunchKernel(AC_UNPACK_PARTIAL, stream, vba_start, vba_start + dims, dsl_vba);
}

AcResult
acKernelShearUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			  const AcShearInterpolationCoeffs coeffs, const int offset
			  )
{ 
    catch_previous_errors_debug(AcKernel(0),"when unpacking data");
    if (ac_is_empty(dims)) return AC_SUCCESS;
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    VertexBufferArray dsl_vba = vba;
    acLoadKernelParams(dsl_vba.on_device.kernel_input_params, AC_SHEAR_UNPACK_PARTIAL, const_cast<AcReal*>(packed), vba_start, dims,
                       (long long)fields.bits[0], (long long)fields.bits[1], (int)num_vtxbufs,
                       (AcReal)coeffs.c1, (AcReal)coeffs.c2, (AcReal)coeffs.c3, (AcReal)coeffs.c4, (AcReal)coeffs.c5, (AcReal)coeffs.c6,
                       offset);
    return acLaunchKernel(AC_SHEAR_UNPACK_PARTIAL, stream, vba_start, vba_start + dims, dsl_vba);
}

AcResult
acKernelMoveData(const cudaStream_t stream, const Volume src_start, const Volume dst_start, const Volume src_dims, const Volume dst_dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs)
{
    if(src_dims != dst_dims)
    {
	    fprintf(stderr,"src and dst dims have to be the same\n");
	    fflush(stderr);
	    exit(EXIT_FAILURE);
    }
    catch_previous_errors_debug(AcKernel(0),"when moving data");
    //TP: launched over the destination segment, see AC_MOVE_PARTIAL
    if (ac_is_empty(src_dims)) return AC_SUCCESS;
    const AcFieldMask fields = ac_make_field_mask(vtxbufs,num_vtxbufs);
    VertexBufferArray dsl_vba = vba;
    acLoadKernelParams(dsl_vba.on_device.kernel_input_params, AC_MOVE_PARTIAL, src_start, dst_start, src_dims,
                       (long long)fields.bits[0], (long long)fields.bits[1]);
    return acLaunchKernel(AC_MOVE_PARTIAL, stream, dst_start, dst_start + src_dims, dsl_vba);
}

AcResult
acKernelUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba)
{
	return acKernelUnpackDataFull(stream,packed,vba_start,dims,vba);
}

