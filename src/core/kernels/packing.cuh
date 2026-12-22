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
  params are then a single base pointer (and for the partial kernels the AcFieldMask) instead of the field pointers.
  The kernels are autotuned locally per segment shape (no MPI gather, see acc_runtime.cu), since the ranks pack their
  segments asynchronously and in different orders.

  Reduced-precision halo exchanges (AC_halo_exchange_precision, see built-in/variables.h): a field is communicated
  in the lower of its storage precision and the requested communication precision, in the real/float/__half buffer
  of that precision. The conversion happens only in the pack/unpack kernels, all computation stays in the storage precision.
*/
//TP: the fields a partial packing kernel operates on are passed as a bitmask (bit f set: Field f is selected)
//    instead of a list of VertexBufferHandles, to keep the kernel parameter list short.
//    AcFieldMask is a DSL struct (built-in/typedefs.h) sized by the number of fields, so there is no limit on the field count.
//    See ac_field_selected in ac_packing_helpers.h.
//    The selected fields are packed in ascending Field order (the same on the packing and unpacking side).
static AcFieldMask
ac_make_field_mask(const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs)
{
	AcFieldMask mask{};
	for(size_t i = 0; i < num_vtxbufs; ++i)
	{
		const int field = vtxbufs[i];
		if(field < 0 || field >= NUM_FIELDS)
		{
			fprintf(stderr,"AC ERROR: invalid field index %d given to a packing kernel (NUM_FIELDS = %d)\n",field,NUM_FIELDS);
			fflush(stderr);
			exit(EXIT_FAILURE);
		}
		const unsigned long long bit = 1ULL << (field % 64);
		unsigned long long word = (unsigned long long)mask.words[field / 64];
		if(word & bit)
		{
			fprintf(stderr,"AC ERROR: field %d given twice to a packing kernel\n",field);
			fflush(stderr);
			exit(EXIT_FAILURE);
		}
		mask.words[field / 64] = (long long)(word | bit);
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
                       fields, (int)comm_precision);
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
                       fields);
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
                       fields, (int)comm_precision, reverse_y);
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
                       fields, (int)num_vtxbufs,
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
                       fields);
    return acLaunchKernel(AC_MOVE_PARTIAL, stream, dst_start, dst_start + src_dims, dsl_vba);
}

AcResult
acKernelUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba)
{
	return acKernelUnpackDataFull(stream,packed,vba_start,dims,vba);
}


typedef struct {
    AcReal* ptr[NUM_VTXBUF_HANDLES];
} AcMoveFields;

static __global__ void
ac_move_segments_kernel(const AcMoveSegment* segments, const int num_segments, const int total, const AcMoveFields fields,
                        const int num_fields, const size_t mx, const size_t mxy)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int s = 0;
    while (s + 1 < num_segments && segments[s + 1].begin <= idx) ++s;
    const AcMoveSegment seg = segments[s];
    const int local = idx - seg.begin;
    const int i = local % seg.dims.x;
    const int j = (local / seg.dims.x) % seg.dims.y;
    const int k = local / (seg.dims.x * seg.dims.y);
    const size_t src = (seg.src.x + i) + (seg.src.y + j) * mx + (seg.src.z + k) * mxy;
    const size_t dst = (seg.dst.x + i) + (seg.dst.y + j) * mx + (seg.dst.z + k) * mxy;
    for (int f = 0; f < num_fields; ++f) fields.ptr[f][dst] = fields.ptr[f][src];
}

AcResult
acKernelMoveSegments(const cudaStream_t stream, const AcMoveSegment* d_segments, const int num_segments, const int total,
                     const VertexBufferArray vba, const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs)
{
    if (total == 0 || num_vtxbufs == 0) return AC_SUCCESS;
    ERRCHK_ALWAYS(num_vtxbufs <= NUM_VTXBUF_HANDLES);
    AcMoveFields fields{};
    for (size_t i = 0; i < num_vtxbufs; ++i) fields.ptr[i] = (AcReal*)vba.on_device.in[vtxbufs[i]];
    const size3_t m = vba.computational_dims.m1;
    const int tpb   = 256;
    ac_move_segments_kernel<<<(total + tpb - 1) / tpb, tpb, 0, stream>>>(d_segments, num_segments, total, fields,
                                                                       (int)num_vtxbufs, m.x, m.x * m.y);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
}

static __global__ void
ac_pack_segments_kernel(const AcPackSegments segs, const int total, const AcMoveFields fields, const int num_fields,
                        const size_t mx, const size_t mxy, const bool unpack)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int s = 0;
    while (s + 1 < segs.n && segs.seg[s + 1].begin <= idx) ++s;
    const AcPackSegment seg = segs.seg[s];
    const int local  = idx - seg.begin;
    const int vol    = seg.dims.x * seg.dims.y * seg.dims.z;
    const int i      = local % seg.dims.x;
    const int j      = (local / seg.dims.x) % seg.dims.y;
    const int k      = local / (seg.dims.x * seg.dims.y);
    const size_t vidx = (seg.pos.x + i) + (seg.pos.y + j) * mx + (seg.pos.z + k) * mxy;
    if (unpack)
        for (int f = 0; f < num_fields; ++f) fields.ptr[f][vidx] = seg.buf[local + f * vol];
    else
        for (int f = 0; f < num_fields; ++f) seg.buf[local + f * vol] = fields.ptr[f][vidx];
}

AcResult
acKernelPackSegments(const cudaStream_t stream, const AcPackSegments segs, const int total, const VertexBufferArray vba,
                     const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs, const bool unpack)
{
    if (total == 0 || num_vtxbufs == 0) return AC_SUCCESS;
    ERRCHK_ALWAYS(num_vtxbufs <= NUM_VTXBUF_HANDLES);
    AcMoveFields fields{};
    for (size_t i = 0; i < num_vtxbufs; ++i) fields.ptr[i] = (AcReal*)vba.on_device.in[vtxbufs[i]];
    const size3_t m = vba.computational_dims.m1;
    const int tpb   = 256;
    ac_pack_segments_kernel<<<(total + tpb - 1) / tpb, tpb, 0, stream>>>(segs, total, fields, (int)num_vtxbufs, m.x, m.x * m.y,
                                                                       unpack);
    ERRCHK_CUDA_KERNEL();
    return AC_SUCCESS;
}
