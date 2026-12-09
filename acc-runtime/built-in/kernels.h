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
ac_coarse_z_nphi(int ac_y)
{
    const int ac_ncoarse = AC_coarse_z_ncoarse
    if(ac_ncoarse <= 1)
    {
        return 0
    }
    int ac_k = 0
    if(AC_domain_coordinates.y == 0)
    {
        ac_k = ac_y - AC_nmin.y + 1
    }
    if((ac_k < 1 || ac_k > ac_ncoarse-1) && AC_domain_coordinates.y == AC_domain_decomposition.y-1)
    {
        ac_k = AC_nlocal_max.y - ac_y
    }
    if(ac_k < 1 || ac_k > ac_ncoarse-1)
    {
        return 0
    }
    if(AC_coarse_z_rule == 0)
    {
        return (ac_ncoarse + ac_k - 1)/ac_k
    }
    //'two-step' (see AC_coarse_z_rule): same rule as coarse_nphi in Pencil Code's grid.f90
    const int ac_nzg = AC_ngrid.z
    //n1: the largest divisor of nzg not above ncoarse
    int ac_n1 = 1
    for ac_d in 1:ac_nzg+1
    {
        if(ac_d <= ac_ncoarse && ac_nzg % ac_d == 0)
        {
            ac_n1 = ac_d
        }
    }
    const double ac_dth = 3.14159265358979323846d/AC_ngrid.y
    if(AC_coarse_z_rule == 1)
    {
        const double ac_target = ac_n1*sin(0.5d*ac_dth)/sin((ac_k-0.5d)*ac_dth)*(1.0d-1e-9d)
        for ac_d in 1:ac_nzg+1
        {
            if(ac_nzg % ac_d == 0 && ac_d >= ac_target)
            {
                if(ac_d > 1)
                {
                    return ac_d
                }
                return 0
            }
        }
        return 0
    }
    //'two-step-nested': each factor the smallest divisor of the previous row's factor above the threshold
    int ac_nphi = ac_n1
    for ac_kk in 2:ac_k+1
    {
        const double ac_target = ac_n1*sin(0.5d*ac_dth)/sin((ac_kk-0.5d)*ac_dth)*(1.0d-1e-9d)
        int ac_new_nphi = ac_nphi
        bool ac_found = false
        for ac_d in 1:ac_nphi+1
        {
            if(!ac_found && ac_nphi % ac_d == 0 && ac_d >= ac_target)
            {
                ac_new_nphi = ac_d
                ac_found = true
            }
        }
        ac_nphi = ac_new_nphi
    }
    if(ac_nphi > 1)
    {
        return ac_nphi
    }
    return 0
}
//    z index of the point to be sent for the point (y,z) of a halo segment starting at z0 with z extent nz_seg.
//    In the coarsened rows, a segment sent in z (z extent NGHOST, at the lower or upper end of the domain)
//    takes the NGHOST nearest coarse-grid points instead of the NGHOST nearest points (as Pencil Code's mpicomm).
ac_coarse_z_src(int ac_y, int ac_z, int ac_z0, int ac_nz_seg)
{
    if(AC_coarse_z_ncoarse <= 1 || ac_nz_seg != NGHOST)
    {
        return ac_z
    }
    const int ac_nphi = ac_coarse_z_nphi(ac_y)
    if(ac_nphi <= 1)
    {
        return ac_z
    }
    const int ac_n1 = AC_nmin.z
    const int ac_nz = AC_nlocal.z
    const int ac_first = ac_n1 + ((ac_nphi - ac_nz % ac_nphi)*AC_domain_coordinates.z) % ac_nphi
    if(ac_z0 == ac_n1)
    {
        return ac_first + (ac_z-ac_n1)*ac_nphi
    }
    if(ac_z0 == ac_n1+ac_nz-NGHOST)
    {
        const int ac_last = ac_first + ((ac_n1+ac_nz-1-ac_first)/ac_nphi)*ac_nphi
        return ac_last - (ac_n1+ac_nz-1-ac_z)*ac_nphi
    }
    return ac_z
}

utility Kernel AC_PACK_FULL(real[] ac_packed, Volume ac_segment_start, Volume ac_segment_dims)
{
    const int ac_i_packed = vertexIdx.x - ac_segment_start.x
    const int ac_j_packed = vertexIdx.y - ac_segment_start.y
    const int ac_k_packed = vertexIdx.z - ac_segment_start.z
    const int ac_packed_idx = ac_i_packed + ac_j_packed*ac_segment_dims.x + ac_k_packed*ac_segment_dims.x*ac_segment_dims.y
    const int ac_segment_size = ac_segment_dims.x*ac_segment_dims.y*ac_segment_dims.z
    const int ac_k_unpacked = ac_coarse_z_src(vertexIdx.y, vertexIdx.z, ac_segment_start.z, ac_segment_dims.z)
    int ac_i = 0
    for ac_field in 0:NUM_VTXBUF_HANDLES
    {
        if(is_communicated(Field(ac_field)))
        {
            const Field ac_f = Field(ac_field)
            ac_packed[ac_packed_idx + ac_i*ac_segment_size] = ac_f[vertexIdx.x][vertexIdx.y][ac_k_unpacked]
            ac_i += 1
        }
    }
}

//TP: reverse_y: halo received across a pole (the rows are mirrored)
utility Kernel AC_UNPACK_FULL(const real[] ac_packed, Volume ac_segment_start, Volume ac_segment_dims, bool ac_reverse_y)
{
    const int ac_i_packed = vertexIdx.x - ac_segment_start.x
    int ac_j_packed = vertexIdx.y - ac_segment_start.y
    if(ac_reverse_y)
    {
        ac_j_packed = ac_segment_dims.y - 1 - ac_j_packed
    }
    const int ac_k_packed = vertexIdx.z - ac_segment_start.z
    const int ac_packed_idx = ac_i_packed + ac_j_packed*ac_segment_dims.x + ac_k_packed*ac_segment_dims.x*ac_segment_dims.y
    const int ac_segment_size = ac_segment_dims.x*ac_segment_dims.y*ac_segment_dims.z
    int ac_i = 0
    for ac_field in 0:NUM_VTXBUF_HANDLES
    {
        if(is_communicated(Field(ac_field)))
        {
            const Field ac_f = Field(ac_field)
            real ac_unpacked_value = ac_packed[ac_packed_idx + ac_i*ac_segment_size]
#if AC_LAGRANGIAN_GRID
            //TP: the coordinate fields are not periodic: on the boundary processes the halo values
            //    received from across the periodic boundary are shifted by the domain length
            if(ac_f == AC_COORDS.x && (AC_domain_coordinates.x == 0 || AC_domain_coordinates.x == AC_domain_decomposition.x-1))
            {
                if(vertexIdx.x >= AC_nlocal_max.x) ac_unpacked_value += AC_len.x
                if(vertexIdx.x <  AC_nmin.x)       ac_unpacked_value -= AC_len.x
            }
            if(ac_f == AC_COORDS.y && (AC_domain_coordinates.y == 0 || AC_domain_coordinates.y == AC_domain_decomposition.y-1))
            {
                if(vertexIdx.y >= AC_nlocal_max.y) ac_unpacked_value += AC_len.y
                if(vertexIdx.y <  AC_nmin.y)       ac_unpacked_value -= AC_len.y
            }
#if TWO_D == 0
            if(ac_f == AC_COORDS.z && (AC_domain_coordinates.z == 0 || AC_domain_coordinates.z == AC_domain_decomposition.z-1))
            {
                if(vertexIdx.z >= AC_nlocal_max.z) ac_unpacked_value += AC_len.z
                if(vertexIdx.z <  AC_nmin.z)       ac_unpacked_value -= AC_len.z
            }
#endif
#endif
            ac_f[vertexIdx.x][vertexIdx.y][vertexIdx.z] = ac_unpacked_value
            ac_i += 1
        }
    }
}
