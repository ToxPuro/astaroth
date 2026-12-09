fixed_boundary utility 
Kernel AC_NULL_KERNEL(){}
utility Kernel AC_BUILTIN_RESET()
{
	for field in 0:NUM_VTXBUF_HANDLES{
		if(ac_field_has_default_dims(Field(field)))
		{
			write(Field(field), 0.0)
		}
	}
}
utility Kernel BOUNDCOND_PERIODIC()
{
}


boundary_condition utility Kernel BOUNDCOND_PERIODIC_DEVICE(Field f)
{
    //TP: the boundary_condition qualifier implies that the computational subdomain is skipped
    // Find the source index
    // Map to nx, ny, nz coordinates
    int i_src = vertexIdx.x - AC_nmin.x;
    int j_src = vertexIdx.y - AC_nmin.y;
    int k_src = vertexIdx.z - AC_nmin.z;

    // Translate (s.t. the index is always positive)
    i_src += AC_nlocal.x;
    j_src += AC_nlocal.y;
    k_src += AC_nlocal.z;

    //Wrap by using mod operator (a+b)%b --> mod(a,b)
    i_src = (i_src + AC_nlocal.x) % AC_nlocal.x;
    j_src = (j_src + AC_nlocal.y) % AC_nlocal.y;
    k_src = (k_src + AC_nlocal.z) % AC_nlocal.z;

    // Map to mx, my, mz coordinates
    i_src += AC_nmin.x;
    j_src += AC_nmin.y;
    k_src += AC_nmin.z;
    f[vertexIdx.x][vertexIdx.y][vertexIdx.z] = f[i_src][j_src][k_src];
}

get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
{
    const Volume local_idx = (Volume){
        threadIdx.x + blockIdx.x * blockDim.x,
        threadIdx.y + blockIdx.y * blockDim.y,
        threadIdx.z + blockIdx.z * blockDim.z,
    };

    const Volume in_pos  = local_idx + in_offset;
    const Volume out_pos = local_idx + out_offset;
    const int in_idx = in_pos.x +               //
                          in_pos.y * in_volume.x + //
                          in_pos.z * in_volume.x * in_volume.y;
    const int out_idx = out_pos.x +                //
                           out_pos.y * out_volume.x + //
                           out_pos.z * out_volume.x * out_volume.y;
    return (in_and_out_indexes){in_idx,out_idx}
}

utility Kernel AC_VOLUME_COPY(const real[] src,Volume in_offset, Volume in_volume, 
			      real[] out,Volume out_offset,Volume out_volume)
{
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    out[indexes.out_index] = src[indexes.in_index];
}

utility Kernel AC_VOLUME_COPY_COMPLEX(const complex[] src,Volume in_offset, Volume in_volume, 
			      complex[] out,Volume out_offset,Volume out_volume)
{
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    out[indexes.out_index].x = src[indexes.in_index].x;
    out[indexes.out_index].y = src[indexes.in_index].y;
}

utility Kernel AC_VOLUME_COPY_REAL_TO_COMPLEX_BATCHED(const real[] src,Volume in_offset, Volume in_volume, complex[] out,Volume out_offset,Volume out_volume, int batch_size)
{
    const size_t in_size  = in_volume.x*in_volume.y*in_volume.z
    const size_t out_size = out_volume.x*out_volume.y*out_volume.z
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    for i in 0:batch_size
    {
	const size_t idx_out = indexes.out_index + i*out_size;
	const size_t idx_in  = indexes.in_index + i*in_size;
    	out[idx_out].x = src[idx_in];
    	out[idx_out].y = 0.0;
    }
}

utility Kernel AC_VOLUME_COPY_REAL_TO_COMPLEX_FLOAT_BATCHED(const real[] src,Volume in_offset, Volume in_volume, complex_float[] out,Volume out_offset,Volume out_volume, int batch_size)
{
    const size_t in_size  = in_volume.x*in_volume.y*in_volume.z
    const size_t out_size = out_volume.x*out_volume.y*out_volume.z
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    for i in 0:batch_size
    {
	const size_t idx_out = indexes.out_index + i*out_size;
	const size_t idx_in  = indexes.in_index + i*in_size;
    	out[idx_out].x = float(src[idx_in]);
    	out[idx_out].y = 0.0;
    }
}

utility Kernel AC_VOLUME_COPY_FLOAT_TO_COMPLEX_FLOAT_BATCHED(const float[] src,Volume in_offset, Volume in_volume, complex_float[] out,Volume out_offset,Volume out_volume, int batch_size)
{
    const size_t in_size  = in_volume.x*in_volume.y*in_volume.z
    const size_t out_size = out_volume.x*out_volume.y*out_volume.z
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    for i in 0:batch_size
    {
	const size_t idx_out = indexes.out_index + i*out_size;
	const size_t idx_in  = indexes.in_index + i*in_size;
    	out[idx_out].x = src[idx_in];
    	out[idx_out].y = 0.0;
    }
}

utility Kernel AC_VOLUME_COPY_COMPLEX_TO_PLANAR_BATCHED(const complex[] src,Volume in_offset, Volume in_volume, 
			      real[] real_out,real[] imag_out,Volume out_offset,Volume out_volume, int batch_size)
{
    const size_t in_size  = in_volume.x*in_volume.y*in_volume.z
    const size_t out_size = out_volume.x*out_volume.y*out_volume.z
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    for i in 0:batch_size
    {
	const size_t idx_out = indexes.out_index + i*out_size;
	const size_t idx_in  = indexes.in_index + i*in_size;
    	real_out[idx_out]    = src[idx_in].x;
    	imag_out[idx_out]    = src[idx_in].y;
    }
}

utility Kernel AC_VOLUME_COPY_COMPLEX_FLOAT_TO_PLANAR_FLOAT_BATCHED(const complex_float[] src,Volume in_offset, Volume in_volume, 
			      float[] real_out,float[] imag_out,Volume out_offset,Volume out_volume, int batch_size)
{
    const size_t in_size  = in_volume.x*in_volume.y*in_volume.z
    const size_t out_size = out_volume.x*out_volume.y*out_volume.z
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    for i in 0:batch_size
    {
	const size_t idx_out = indexes.out_index + i*out_size;
	const size_t idx_in  = indexes.in_index + i*in_size;
    	real_out[idx_out]    = src[idx_in].x;
    	imag_out[idx_out]    = src[idx_in].y;
    }
}

utility Kernel AC_VOLUME_COPY_COMPLEX_TO_REAL_BATCHED(const complex[] src,Volume in_offset, Volume in_volume, 
			      real[] out,Volume out_offset,Volume out_volume, int batch_size)
{
    const size_t in_size  = in_volume.x*in_volume.y*in_volume.z
    const size_t out_size = out_volume.x*out_volume.y*out_volume.z
    indexes = get_copy_indexes(in_offset,out_offset,in_volume,out_volume)
    for i in 0:batch_size
    {
	const size_t idx_out = indexes.out_index + i*out_size;
	const size_t idx_in  = indexes.in_index + i*in_size;
    	out[idx_out]    = src[idx_in].x;
    }
}

utility Kernel AC_FLUSH_REAL(real[] dst, real val)
{
	dst[vertexIdx.x] = val
}
utility Kernel AC_FLUSH_FLOAT(float[] dst, float val)
{
	dst[vertexIdx.x] = val
}
utility Kernel AC_FLUSH_COMPLEX(complex[] dst, complex val)
{
	dst[vertexIdx.x] = val
}

utility Kernel AC_FLUSH_INT(int[] dst, int val)
{
	dst[vertexIdx.x] = val
}
utility Kernel AC_MULTIPLY_INPLACE(const real val, real[] array)
{
	array[vertexIdx.x] *= val
}

utility Kernel AC_COMPLEX_TO_REAL(const complex[] src, real[] dst)
{
	dst[vertexIdx.x] = src[vertexIdx.x].x
}

utility Kernel AC_REAL_TO_COMPLEX(const real[] src, complex[] dst)
{
	dst[vertexIdx.x].x = src[vertexIdx.x]
	dst[vertexIdx.x].y = 0.0
}

utility Kernel AC_PLANAR_TO_COMPLEX(const real[] real_src, const real[] imag_src, complex[] dst)
{
	dst[vertexIdx.x].x = real_src[vertexIdx.x]
	dst[vertexIdx.x].y = imag_src[vertexIdx.x]
}

utility Kernel AC_COMPLEX_TO_PLANAR(complex[] src, real[] real_dst, real[] imag_dst)
{
	real_dst[vertexIdx.x] = src[vertexIdx.x].x
	imag_dst[vertexIdx.x] = src[vertexIdx.x].y
}

utility Kernel AC_MULTIPLY_INPLACE_COMPLEX(const real val, complex[] dst)
{
	dst[vertexIdx.x].x *= val
	dst[vertexIdx.x].y *= val
}

utility Kernel AC_MULTIPLY_INPLACE_COMPLEX_FLOAT(const float val, complex_float[] dst)
{
	dst[vertexIdx.x].x *= val
	dst[vertexIdx.x].y *= val
}



//TP: DSL versions of the full halo pack/unpack kernels (all communicated fields, see kernel_pack_data and
//    kernel_unpack_data in src/core/kernels/packing.cuh). Launched by acKernelPackDataFull/acKernelUnpackDataFull
//    over the halo segment [segment_start, segment_start + segment_dims).
//    Being DSL kernels they get the contiguous variant (single base pointer for the fields) automatically.
//    The packed buffer holds the communicated fields in Field enum order, each segment_dims sized.
//TP: grid coarsening in z near the y boundaries (see AC_coarse_z_ncoarse in built-in/variables.h), DSL version of
//    coarse_z_nphi/coarse_z_src in api/ac_coarse_z.h (used by the CUDA partial packing kernels).
//    These are DSL functions instead of C++ helpers since the run_const variables they read can be compile-time
//    constants, which are declared only inside the kernels that reference them.
//    Returns the coarsening factor nphi of row y (0 if the row is not coarsened).
ac_coarse_z_nphi(int y)
{
    const int ncoarse = AC_coarse_z_ncoarse
    if(ncoarse <= 1)
    {
        return 0
    }
    int k = 0
    if(AC_domain_coordinates.y == 0)
    {
        k = y - AC_nmin.y + 1
    }
    if((k < 1 || k > ncoarse-1) && AC_domain_coordinates.y == AC_domain_decomposition.y-1)
    {
        k = AC_nlocal_max.y - y
    }
    if(k < 1 || k > ncoarse-1)
    {
        return 0
    }
    if(AC_coarse_z_rule == 0)
    {
        return (ncoarse + k - 1)/k
    }
    //'two-step' (see AC_coarse_z_rule): same rule as coarse_nphi in Pencil Code's grid.f90
    const int nzg = AC_ngrid.z
    //n1: the largest divisor of nzg not above ncoarse
    int n1 = 1
    for d in 1:nzg+1
    {
        if(d <= ncoarse && nzg % d == 0)
        {
            n1 = d
        }
    }
    const double dth = 3.14159265358979323846d/AC_ngrid.y
    if(AC_coarse_z_rule == 1)
    {
        const double target = n1*sin(0.5d*dth)/sin((k-0.5d)*dth)*(1.0d-1e-9d)
        for d in 1:nzg+1
        {
            if(nzg % d == 0 && d >= target)
            {
                if(d > 1)
                {
                    return d
                }
                return 0
            }
        }
        return 0
    }
    //'two-step-nested': each factor the smallest divisor of the previous row's factor above the threshold
    int nphi = n1
    for kk in 2:k+1
    {
        const double target = n1*sin(0.5d*dth)/sin((kk-0.5d)*dth)*(1.0d-1e-9d)
        int new_nphi = nphi
        bool found = false
        for d in 1:nphi+1
        {
            if(!found && nphi % d == 0 && d >= target)
            {
                new_nphi = d
                found = true
            }
        }
        nphi = new_nphi
    }
    if(nphi > 1)
    {
        return nphi
    }
    return 0
}
//    z index of the point to be sent for the point (y,z) of a halo segment starting at z0 with z extent nz_seg.
//    In the coarsened rows, a segment sent in z (z extent NGHOST, at the lower or upper end of the domain)
//    takes the NGHOST nearest coarse-grid points instead of the NGHOST nearest points (as Pencil Code's mpicomm).
ac_coarse_z_src(int y, int z, int z0, int nz_seg)
{
    if(AC_coarse_z_ncoarse <= 1 || nz_seg != NGHOST)
    {
        return z
    }
    const int nphi = ac_coarse_z_nphi(y)
    if(nphi <= 1)
    {
        return z
    }
    const int n1 = AC_nmin.z
    const int nz = AC_nlocal.z
    const int first = n1 + ((nphi - nz % nphi)*AC_domain_coordinates.z) % nphi
    if(z0 == n1)
    {
        return first + (z-n1)*nphi
    }
    if(z0 == n1+nz-NGHOST)
    {
        const int last = first + ((n1+nz-1-first)/nphi)*nphi
        return last - (n1+nz-1-z)*nphi
    }
    return z
}

utility Kernel AC_PACK_FULL(real[] packed, Volume segment_start, Volume segment_dims)
{
    const int i_packed = vertexIdx.x - segment_start.x
    const int j_packed = vertexIdx.y - segment_start.y
    const int k_packed = vertexIdx.z - segment_start.z
    const int packed_idx = i_packed + j_packed*segment_dims.x + k_packed*segment_dims.x*segment_dims.y
    const int segment_size = segment_dims.x*segment_dims.y*segment_dims.z
    const int k_unpacked = ac_coarse_z_src(vertexIdx.y, vertexIdx.z, segment_start.z, segment_dims.z)
    int i = 0
    for field in 0:NUM_VTXBUF_HANDLES
    {
        if(is_communicated(Field(field)))
        {
            const Field f = Field(field)
            packed[packed_idx + i*segment_size] = f[vertexIdx.x][vertexIdx.y][k_unpacked]
            i += 1
        }
    }
}

//TP: reverse_y: halo received across a pole (the rows are mirrored)
utility Kernel AC_UNPACK_FULL(const real[] packed, Volume segment_start, Volume segment_dims, bool reverse_y)
{
    const int i_packed = vertexIdx.x - segment_start.x
    int j_packed = vertexIdx.y - segment_start.y
    if(reverse_y)
    {
        j_packed = segment_dims.y - 1 - j_packed
    }
    const int k_packed = vertexIdx.z - segment_start.z
    const int packed_idx = i_packed + j_packed*segment_dims.x + k_packed*segment_dims.x*segment_dims.y
    const int segment_size = segment_dims.x*segment_dims.y*segment_dims.z
    int i = 0
    for field in 0:NUM_VTXBUF_HANDLES
    {
        if(is_communicated(Field(field)))
        {
            const Field f = Field(field)
            real unpacked_value = packed[packed_idx + i*segment_size]
#if AC_LAGRANGIAN_GRID
            //TP: the coordinate fields are not periodic: on the boundary processes the halo values
            //    received from across the periodic boundary are shifted by the domain length
            if(f == AC_COORDS.x && (AC_domain_coordinates.x == 0 || AC_domain_coordinates.x == AC_domain_decomposition.x-1))
            {
                if(vertexIdx.x >= AC_nlocal_max.x) unpacked_value += AC_len.x
                if(vertexIdx.x <  AC_nmin.x)       unpacked_value -= AC_len.x
            }
            if(f == AC_COORDS.y && (AC_domain_coordinates.y == 0 || AC_domain_coordinates.y == AC_domain_decomposition.y-1))
            {
                if(vertexIdx.y >= AC_nlocal_max.y) unpacked_value += AC_len.y
                if(vertexIdx.y <  AC_nmin.y)       unpacked_value -= AC_len.y
            }
#if TWO_D == 0
            if(f == AC_COORDS.z && (AC_domain_coordinates.z == 0 || AC_domain_coordinates.z == AC_domain_decomposition.z-1))
            {
                if(vertexIdx.z >= AC_nlocal_max.z) unpacked_value += AC_len.z
                if(vertexIdx.z <  AC_nmin.z)       unpacked_value -= AC_len.z
            }
#endif
#endif
            f[vertexIdx.x][vertexIdx.y][vertexIdx.z] = unpacked_value
            i += 1
        }
    }
}
