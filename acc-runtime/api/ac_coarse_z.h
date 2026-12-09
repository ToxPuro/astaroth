#pragma once
// Grid coarsening in z near the y boundaries, used by the halo packing kernels
// by the CUDA partial packing kernels in src/core/kernels/packing.cuh. The DSL kernels use the DSL versions
// ac_coarse_z_nphi/ac_coarse_z_src in built-in/kernels.h: the run_const variables read here can be compile-time
// constants, which in the generated kernel files are declared only inside the kernels referencing them.
// Requires the device mesh info (VAL) to be declared before inclusion (as in src/core/kernels/kernels.cu).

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
