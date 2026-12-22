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
#include <stdbool.h>

#include "acc_runtime.h"
#include "common_kernels.h"
#include "func_define.h"
#include "reindex.h"
#include "transpose.h"

typedef AcReal AcRealPacked;

AC_BEGIN_C_DECLARATIONS

AcResult acKernelDummy(void);

typedef struct AcShearInterpolationCoeffs
{
	AcReal c1,c2,c3,c4,c5,c6;
} AcShearInterpolationCoeffs;

AcResult acKernelPackData(const cudaStream_t stream, const VertexBufferArray vba,
                          const Volume vba_start, const Volume dims, 
			  AcRealPacked* packed,
			  float* single_packed,
			  __half* half_packed,
			  const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			  const AcPrecision comm_precision = AC_REAL_PRECISION);

AcResult acKernelUnpackData(const cudaStream_t stream, 
			    const AcRealPacked* packed,
			    const float* single_packed,
			    const __half* half_packed,
                            const Volume vba_start, const Volume dims, VertexBufferArray vba,
                           const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs, const bool reverse_y = false,
			   const AcPrecision comm_precision = AC_REAL_PRECISION);
AcResult acKernelPackDataRB(const cudaStream_t stream, const VertexBufferArray vba,
                          const Volume vba_start, const Volume dims, AcRealPacked* packed,
			  const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
			  const int3 offset);

AcResult
acKernelShearUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                          const Volume vba_start, const Volume dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs,
                          const AcShearInterpolationCoeffs coeffs, const int offset
                          );

AcResult
acKernelMoveData(const cudaStream_t stream, const Volume src_start, const Volume dst_start, const Volume src_dims, const Volume dst_dims, VertexBufferArray vba,
                          const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs);

typedef struct {
    int3 src;
    int3 dst;
    int3 dims;
    int begin;
} AcMoveSegment;

#define AC_MAX_PACK_SEGMENTS (26)
typedef struct {
    int3 pos;
    int3 dims;
    int begin;
    AcReal* buf;
} AcPackSegment;

typedef struct {
    AcPackSegment seg[AC_MAX_PACK_SEGMENTS];
    int n;
} AcPackSegments;

AcResult
acKernelPackSegments(const cudaStream_t stream, const AcPackSegments segs, const int total, const VertexBufferArray vba,
                     const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs, const bool unpack);

AcResult
acKernelMoveSegments(const cudaStream_t stream, const AcMoveSegment* d_segments, const int num_segments, const int total,
                     const VertexBufferArray vba, const VertexBufferHandle* vtxbufs, const size_t num_vtxbufs);

size_t acKernelReduceGetMinimumScratchpadSize(const int3 max_dims);

size_t acKernelReduceGetMinimumScratchpadSizeBytes(const int3 max_dims);

AcReal acKernelReduceScal(const cudaStream_t stream, const AcReduction reduction,
                          const VertexBufferHandle vtxbuf, const Volume start, const Volume end,
			  const int scratchpad_index,
                          VertexBufferArray vba);

AcReal acKernelReduceVec(const cudaStream_t stream, const AcReduction reduction, const Volume start,
                         const Volume end, const Field3 vec, VertexBufferArray vba,
			 const int scratchpad_index
                         );

AcReal
acKernelReduceVecScal(const cudaStream_t stream, const AcReduction reduction, const Volume start,
                      const Volume end, const Field4 vtxbufs,VertexBufferArray vba,
		      const int scratchpad_index
                   );



AcResult acReduceReal(const cudaStream_t stream, const AcReduceOp, AcRealScalarReduceBuffer, const size_t count);

AcResult acReduceInt(const cudaStream_t stream, const AcReduceOp, AcIntScalarReduceBuffer, const size_t count);

#if AC_DOUBLE_PRECISION
AcResult acReduceFloat(const cudaStream_t stream, const AcReduceOp, AcFloatScalarReduceBuffer, const size_t count);
#endif

AcResult acSegmentedReduce(const cudaStream_t stream, const AcReal* d_in,
                           const size_t count, const size_t num_segments,
                           AcReal* d_out, AcReal** tmp, size_t* tmp_size);
AcResult
acReduceProfileWithBounds(const Profile prof, AcReduceBuffer buffer, AcReal* dst, const cudaStream_t stream, const Volume start, const Volume end, const Volume start_after_transpose, const Volume end_after_transpose);

AcResult
acReduceProfile(const Profile prof, AcReduceBuffer buffer, AcReal* dst, const cudaStream_t stream);

//IK: building blocks for reducing all profiles of a reduce task with a single segmented reduce call.
//    The transposed buffers of all profiles have to be in the same allocation (VertexBufferArray::profile_transposed_pool)
AcResult
acTransposeProfileWithBounds(const Profile prof, AcReduceBuffer buffer, const cudaStream_t stream, const Volume start, const Volume end);

// Number of segments (= output values) that acReduceProfileWithBounds would produce for these bounds
size_t
acGetProfileReduceNumSegments(const Profile prof, AcReduceBuffer buffer, const Volume start_after_transpose, const Volume end_after_transpose);

// Writes the begin/end offsets (relative to base) of the segments that acReduceProfileWithBounds would reduce
void
acGetProfileReduceSegmentOffsets(const Profile prof, AcReduceBuffer buffer, const Volume start_after_transpose, const Volume end_after_transpose,
                                 const AcReal* base, size_t* begin_offsets, size_t* end_offsets);

// One cub::DeviceSegmentedReduce::Sum over arbitrary segments of d_in. tmp_bytes caches the temp storage size (0 = not queried yet)
AcResult
acSegmentedReduceBatched(const cudaStream_t stream, const AcReal* d_in, const size_t num_segments,
                         const size_t* d_begin_offsets, const size_t* d_end_offsets, AcReal* d_out,
                         AcReal** tmp, size_t* tmp_size, size_t* tmp_bytes);

typedef struct {
	AcReal* dst;
	size_t  src_offset;
	size_t  count;
} AcProfileScatter;

// dst[i] = src[src_offset+i] for every descriptor, in one kernel launch (d_desc is on the device)
AcResult
acScatterProfiles(const cudaStream_t stream, const AcReal* src, const AcProfileScatter* d_desc, const size_t num_desc, const size_t max_count);


AcResult
acReduceClean();

AcResult
acKernelsClean();

// Astaroth 2.0 backwards compatibility.

AC_END_C_DECLARATIONS

#ifdef __cplusplus
// cplusplus overloads
//

AcResult acKernelUnpackData(const cudaStream_t stream, const AcRealPacked* packed,
                            const Volume vba_start, const Volume dims, VertexBufferArray vba);

AcResult acKernelPackData(const cudaStream_t stream, const VertexBufferArray vba,
                          const Volume vba_start, const Volume dims, AcRealPacked* packed);

static UNUSED AcResult
acReduce(const cudaStream_t stream, const AcReduceOp op, AcRealScalarReduceBuffer buffer, const size_t count)
{
	return acReduceReal(stream,op,buffer,count);
}

static UNUSED AcResult
acReduce(const cudaStream_t stream, const AcReduceOp op, AcIntScalarReduceBuffer buffer, const size_t count)
{
	return acReduceInt(stream,op,buffer,count);
}

#if AC_DOUBLE_PRECISION
static UNUSED AcResult
acReduce(const cudaStream_t stream, const AcReduceOp op, AcFloatScalarReduceBuffer buffer, const size_t count)
{
	return acReduceFloat(stream,op,buffer,count);
}
#endif
#endif

template <int direction>  static __global__ void packUnpackPlate(AcReal* __restrict__ buffer, VertexBufferArray vba, int3 start, int3 end);


