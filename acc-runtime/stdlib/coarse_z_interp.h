/*
 Interpolation of the points of a grid coarsened in z which do not belong to the coarse grid
 (Pencil Code's grid coarsening in phi near the poles in spherical coordinates; the z stencils of
 the coarse-grid points are provided by the AC_COARSE_Z_* hooks in general_derivs.h).

 A client defines before including this file:
   AC_COARSE_Z_ACTIVE         bool: coarsening is active (the kernel does nothing otherwise);
                              preferably a run-time constant expression, so that the kernel body is
                              eliminated in runs without coarsening
   AC_COARSE_Z_SKIP_POINT     bool expression: the current vertex is a point of a coarsened row which
                              does not belong to the coarse grid (it is interpolated)
   AC_COARSE_Z_IPOL_IDX(k)    z index of the k-th (k=0..2*NGHOST-1) interpolation point of the current vertex
   AC_COARSE_Z_IPOL_W(k)      weight of the k-th interpolation point
 The indices and weights need to be valid (e.g. weight 0) also where AC_COARSE_Z_SKIP_POINT is false.

 The kernel coarse_z_interp writes all fields in place and has to be launched directly (not in a
 taskgraph, where the in-place writes would be followed by a buffer swap), after the halos and boundary
 conditions are up to date, since its reads at computed indices are invisible to the taskgraph's
 dependency analysis. The in-place write is safe as only coarse-grid points are read.
 It is a utility kernel, i.e., it is left out of the dead-field analysis: its writes to all fields would
 otherwise keep every declared field alive. It loops over the fields alive anyway (NUM_FIELDS after the
 elimination). The write is done at every point, not under a data-dependent condition, so that the
 kernel analysis (which runs the kernels with all gmem arrays reading 0) sees it.
*/
#ifdef AC_COARSE_Z_SKIP_POINT

elemental coarse_z_interp_field(Field f, bool skip)
{
	res = 0.0
	for k in 0:2*NGHOST
	{
		//index computed separately: nested array accesses in a field index are not allowed
		const int iz = AC_COARSE_Z_IPOL_IDX(k)
		res += AC_COARSE_Z_IPOL_W(k)*f[vertexIdx.x][vertexIdx.y][iz]
	}
	f[vertexIdx.x][vertexIdx.y][vertexIdx.z] = skip ? res : f[vertexIdx.x][vertexIdx.y][vertexIdx.z]
}

utility Kernel coarse_z_interp()
{
	if (AC_COARSE_Z_ACTIVE)
	{
		const bool skip = AC_COARSE_Z_SKIP_POINT
		for i in 0:NUM_FIELDS
		{
			coarse_z_interp_field(Field(i),skip)
		}
	}
}

#endif
