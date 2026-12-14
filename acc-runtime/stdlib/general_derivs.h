#define AC_GENERAL_DERIVS_H
hostdefine AC_GENERAL_DERIVS_ENABLED (1)

#include "$AC_HOME/acc-runtime/stdlib/general_grid/vars.h"


#define DER1_3 (1. / 60.)
#define DER1_2 (-3. / 20.)
#define DER1_1 (3. / 4.)

#define DER6UPWD_3 (  1. / 60.)
#define DER6UPWD_2 ( -6. / 60.)
#define DER6UPWD_1 ( 15. / 60.)
#define DER6UPWD_0 (-20. / 60.)

#define DER6_0 -20.0
#define DER6_1 15.0
#define DER6_2 -6.0
#define DER6_3 1.0

#define DER5_1 2.5
#define DER5_2 (-2.0)
#define DER5_3 0.5

#define DER4_0 (56.0/6.0)
#define DER4_1 (-39.0/6.0)
#define DER4_2 (12.0/6.0)
#define DER4_3 (-1.0/6.0)

#define DER3_0 (0)
#define DER3_1 (-13.0/8.0)
#define DER3_2 (1)
#define DER3_3 (-1.0/8.0)

#define DER4i2j_scaling_factor 1/(6.0*180.0)
#define DER4i2j_first 56.0
#define DER4i2j_second -39.0
#define DER4i2j_third 12.0
#define DER4i2j_fourth -1.0

#define DER4i2j_0 -490.0
#define DER4i2j_1 270.0
#define DER4i2j_2 -27.0
#define DER4i2j_3 2.0

#define DER6UPWD_3 (  1. / 60.)
#define DER6UPWD_2 ( -6. / 60.)
#define DER6UPWD_1 ( 15. / 60.)
#define DER6UPWD_0 (-20. / 60.)

#define DER1_2nd_1 (0.5)

#if defined(STENCIL_ORDER) && STENCIL_ORDER == 0
derx_2nd_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
dery_2nd_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derz_2nd_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derxx_2nd_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
deryy_2nd_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derzz_2nd_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derxx_2nd_neighbours_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
deryy_2nd_neighbours_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derzz_2nd_neighbours_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der2x2y_2nd_stencil (Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der2x2z_2nd_stencil (Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der2y2z_2nd_stencil (Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
#else
Stencil derx_2nd_stencil {
    [0][0][-1] = -DER1_2nd_1,
    [0][0][1 ]  = DER1_2nd_1,
}

Stencil dery_2nd_stencil {
    [0][-1][0] = -DER1_2nd_1,
    [0][1 ][0]  = DER1_2nd_1,
}
Stencil derz_2nd_stencil {
    [-1][0][0] = -DER1_2nd_1,
    [1 ][0][0]  = DER1_2nd_1,
}

#define DER2_2nd_1 (1)
#define DER2_2nd_0 (-2)


Stencil derxx_2nd_neighbours_stencil {
    [0][0][-1] = DER2_2nd_1,
    [0][0][1]  = DER2_2nd_1,
}

Stencil deryy_2nd_neighbours_stencil {
    [0][-1][0] = DER2_2nd_1,
    [0][1][0]  = DER2_2nd_1,
}
Stencil derzz_2nd_neighbours_stencil {
    [-1][0][0] = DER2_2nd_1,
    [1][0][0]  = DER2_2nd_1,
}

Stencil derxx_2nd_stencil {
    [0][0][-1]  = DER2_2nd_1,
    [0][0][0 ]  = DER2_2nd_0,
    [0][0][1 ]  = DER2_2nd_1
}

Stencil der2x2y_2nd_stencil {
    [0][-1][-1]  = DER2_2nd_1*DER2_2nd_1,
    [0][-1][0 ]  = DER2_2nd_0*DER2_2nd_1,
    [0][-1][1 ]  = DER2_2nd_1*DER2_2nd_1,
    [0][ 0][-1]  = DER2_2nd_1*DER2_2nd_1,
    [0][ 0][0 ]  = DER2_2nd_0*DER2_2nd_1,
    [0][ 0][1 ]  = DER2_2nd_1*DER2_2nd_1,
    [0][ 1][-1]  = DER2_2nd_1*DER2_2nd_1,
    [0][ 1][0 ]  = DER2_2nd_0*DER2_2nd_1,
    [0][ 1][1 ]  = DER2_2nd_1*DER2_2nd_1
}

Stencil der2x2z_2nd_stencil {
    [-1][0][-1]  = DER2_2nd_1*DER2_2nd_1,
    [-1][0][0 ]  = DER2_2nd_0*DER2_2nd_1,
    [-1][0][1 ]  = DER2_2nd_1*DER2_2nd_1,
    [ 0][0][-1]  = DER2_2nd_1*DER2_2nd_1,
    [ 0][0][0 ]  = DER2_2nd_0*DER2_2nd_1,
    [ 0][0][1 ]  = DER2_2nd_1*DER2_2nd_1,
    [ 1][0][-1]  = DER2_2nd_1*DER2_2nd_1,
    [ 1][0][0 ]  = DER2_2nd_0*DER2_2nd_1,
    [ 1][0][1 ]  = DER2_2nd_1*DER2_2nd_1
}

Stencil der2y2z_2nd_stencil {
    [-1][-1][0]  = DER2_2nd_1*DER2_2nd_1,
    [-1][0 ][0]  = DER2_2nd_0*DER2_2nd_1,
    [-1][1 ][0]  = DER2_2nd_1*DER2_2nd_1,
    [ 0][-1][0]  = DER2_2nd_1*DER2_2nd_1,
    [ 0][0 ][0]  = DER2_2nd_0*DER2_2nd_1,
    [ 0][1 ][0]  = DER2_2nd_1*DER2_2nd_1,
    [ 1][-1][0]  = DER2_2nd_1*DER2_2nd_1,
    [ 1][0 ][0]  = DER2_2nd_0*DER2_2nd_1,
    [ 1][1 ][0]  = DER2_2nd_1*DER2_2nd_1
}

Stencil deryy_2nd_stencil {
    [0][-1][0]  = DER2_2nd_1,
    [0][0 ][0]  = DER2_2nd_0,
    [0][1 ][0]  = DER2_2nd_1
}

Stencil derzz_2nd_stencil {
    [-1][0][0]  = DER2_2nd_1,
    [0 ][0][0]  = DER2_2nd_0,
    [1 ][0][0]  = DER2_2nd_1
}
#endif

deryy_central_coeff_helper(real inv_spacing2, real coef)
{
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = (AC_INV_R*AC_INV_R)
	}
	if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
	{
		coordinate_factor = (AC_INV_CYL_R*AC_INV_CYL_R)
	}
	grid_factor = 1.0
	if (AC_nonequidistant_grid.y)
	{
		grid_factor = AC_INV_MAPPING_FUNC_DER_Y*AC_INV_MAPPING_FUNC_DER_Y
	}
	else
	{
		grid_factor = inv_spacing2 
	}
	res = coordinate_factor*grid_factor
	//Tilde factor vanishes!
	return coef*res
}

derxx_central_coeff_helper(real coeff, real inv_spacing_2, real inv_mapping_func_der)
{
	real res = coeff
	if (!AC_nonequidistant_grid.x)
	{
		res *= inv_spacing_2
	}
	else
	{
		//Tilde factor conveniently vanishes
		 res *= (inv_mapping_func_der*inv_mapping_func_der) 
	}
	return res
}

derxx_2nd_central_coeff()
{
	return derxx_central_coeff_helper(DER2_2nd_0,AC_inv_ds_2.x,AC_nonequidistant_grid.x ? AC_INV_MAPPING_FUNC_DER_X : 0.0)
}

derxx_2nd_central_coeff(real inv_spacing_2)
{
	return derxx_central_coeff_helper(DER2_2nd_0,inv_spacing_2,AC_nonequidistant_grid.x ? AC_INV_MAPPING_FUNC_DER_X : 0.0)
}

deryy_2nd_central_coeff()
{
	return deryy_central_coeff_helper(AC_inv_ds_2.y,DER2_2nd_0)
}

deryy_2nd_central_coeff(real inv_spacing_2)
{
	return deryy_central_coeff_helper(inv_spacing_2,DER2_2nd_0)
}

derzz_central_coeff_helper(real coef, real inv_spacing2)
{
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = AC_INV_R*AC_INV_SIN_THETA;
		coordinate_factor *= coordinate_factor
	}
	grid_factor = 1.0
	if (AC_nonequidistant_grid.z)
	{
		grid_factor = AC_INV_MAPPING_FUNC_DER_Z*AC_INV_MAPPING_FUNC_DER_Z
	}
	else
	{
		grid_factor = inv_spacing2
	}
	res = coordinate_factor*grid_factor
	//Tilde factor conveniently vanishes
	return coef*res
}

derzz_2nd_central_coeff()
{
	return derzz_central_coeff_helper(DER2_2nd_0,AC_inv_ds_2.z)
}

derzz_2nd_central_coeff(real inv_spacing_2)
{
	return derzz_central_coeff_helper(DER2_2nd_0,inv_spacing_2)
}

#define UPWIND_FACTOR (1.0/60.0)

#if defined(STENCIL_ORDER) && STENCIL_ORDER == 0
#define derx_stencil  derx_2nd_stencil
#define dery_stencil  dery_2nd_stencil
#define derz_stencil  derz_2nd_stencil
#define derxx_stencil derxx_2nd_stencil
#define deryy_stencil deryy_2nd_stencil
#define derzz_stencil derzz_2nd_stencil

#define derxx_neighbours_stencil derxx_2nd_neighbours_stencil
#define deryy_neighbours_stencil deryy_2nd_neighbours_stencil
#define derzz_neighbours_stencil derzz_2nd_neighbours_stencil
#define der2x2y_stencil der2x2y_2nd_stencil
#define der2x2z_stencil der2x2z_2nd_stencil
#define der2y2z_stencil der2y2z_2nd_stencil
derxy_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derxz_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
deryz_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derxy_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derxz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
deryz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der3x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der3y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der3z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4y2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4z2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der4z2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5x1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5x1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5y1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5y1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5z1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der5z1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der6x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der6x_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der6y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der6y_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der6z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
der6z_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derx_upwind_left(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derx_upwind_right(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
dery_upwind_down(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
dery_upwind_up(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derz_upwind_back(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}
derz_upwind_front(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"Cannot use stencils if STENCIL_ORDER==0!\n");
	return 0.0
}

#define DER2_0 der2_0_warning()
der2_0_warning()
{
	fatal_error_message(true,"No derivative coefficients for STENCIL_ORDER==0!\n");
	return 0.0
}

#else

#if STENCIL_ORDER == 2

#undef UPWIND_FACTOR
#define UPWIND_FACTOR (1.0/2.0)
#define DER2_0 DER2_2nd_0
#define derx_stencil  derx_2nd_stencil
#define dery_stencil  dery_2nd_stencil
#define derz_stencil  derz_2nd_stencil
#define derxx_stencil derxx_2nd_stencil
#define deryy_stencil deryy_2nd_stencil
#define derzz_stencil derzz_2nd_stencil

#define derxx_neighbours_stencil derxx_2nd_neighbours_stencil
#define deryy_neighbours_stencil deryy_2nd_neighbours_stencil
#define derzz_neighbours_stencil derzz_2nd_neighbours_stencil
#define der2x2y_stencil der2x2y_2nd_stencil
#define der2x2z_stencil der2x2z_2nd_stencil
#define der2y2z_stencil der2y2z_2nd_stencil

#define DERX_1 (0.25)

Stencil derxy_stencil {
	[0][1][1 ]   =  DERX_1,
	[0][-1][-1]  =  DERX_1,
	[0][-1][1]   = -DERX_1,
	[0][1][-1 ]  = -DERX_1
}

Stencil derxz_stencil {
	[1 ][0][1 ]   =  DERX_1,
	[-1][0][-1]   =  DERX_1,
	[-1][0][1 ]   = -DERX_1,
	[1 ][0][-1]   = -DERX_1
}

Stencil deryz_stencil {
	[1 ][1 ][0]   =  DERX_1,
	[-1][-1][0]   =  DERX_1,
	[-1][1 ][0]   = -DERX_1,
	[1 ][-1][0]   = -DERX_1
}

Stencil derxy_non_diagonal_stencil {
    [0][-1][-1] = (-DER1_2nd_1)*(-DER1_2nd_1),
    [0][-1][ 1] = (-DER1_2nd_1)*( DER1_2nd_1),
    [0][ 1][-1] = ( DER1_2nd_1)*(-DER1_2nd_1),
    [0][ 1][ 1] = ( DER1_2nd_1)*( DER1_2nd_1),
}

Stencil derxz_non_diagonal_stencil {
    [-1][0][-1] = (-DER1_2nd_1)*(-DER1_2nd_1),
    [-1][0][ 1] = (-DER1_2nd_1)*( DER1_2nd_1),
    [ 1][0][-1] = ( DER1_2nd_1)*(-DER1_2nd_1),
    [ 1][0][ 1] = ( DER1_2nd_1)*( DER1_2nd_1),
}

Stencil deryz_non_diagonal_stencil {
    [-1][-1][0] = (-DER1_2nd_1)*(-DER1_2nd_1),
    [-1][ 1][0] = (-DER1_2nd_1)*( DER1_2nd_1),
    [ 1][-1][0] = ( DER1_2nd_1)*(-DER1_2nd_1),
    [ 1][ 1][0] = ( DER1_2nd_1)*( DER1_2nd_1),
}

der3x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not possible with Stencil order 2!\n");
	return 0.0
}

der3y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3y not possible with Stencil order 2!\n");
	return 0.0
}

der3z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3z not possible with Stencil order 2!\n");
	return 0.0
}

der4x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x not possible with Stencil order 2!\n");
	return 0.0
}

der4y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y not possible with Stencil order 2!\n");
	return 0.0
}

der4z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z not possible with Stencil order 2!\n");
	return 0.0
}
der4x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2y not possible with Stencil order 2!\n");
	return 0.0
}

der4x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2z not possible with Stencil order 2!\n");
	return 0.0
}

der4y2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2x not possible with Stencil order 2!\n");
	return 0.0
}

der4y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2z not possible with Stencil order 2!\n");
	return 0.0
}

der4z2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2x not possible with Stencil order 2!\n");
	return 0.0
}

der4z2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2y not possible with Stencil order 2!\n");
	return 0.0
}

der5x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x not possible with Stencil order 2!\n");
	return 0.0
}

der5y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y not possible with Stencil order 2!\n");
	return 0.0
}

der5z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z not possible with Stencil order 2!\n");
	return 0.0
}

der5x1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1y not possible with Stencil order 2!\n");
	return 0.0
}

der5x1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1z not possible with Stencil order 2!\n");
	return 0.0
}

der5y1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1x not possible with Stencil order 2!\n");
	return 0.0
}

der5y1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1z not possible with Stencil order 2!\n");
	return 0.0
}

der5z1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1x not possible with Stencil order 2!\n");
	return 0.0
}

der5z1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1y not possible with Stencil order 2!\n");
	return 0.0
}

der6x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x not possible with Stencil order 2!\n");
	return 0.0
}

der6x_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x_exp not possible with Stencil order 2!\n");
	return 0.0
}

der6y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y not possible with Stencil order 2!\n");
	return 0.0
}

der6y_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y_exp not possible with Stencil order 2!\n");
	return 0.0
}

der6z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z not possible with Stencil order 2!\n");
	return 0.0
}

der6z_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z_exp not possible with Stencil order 2!\n");
	return 0.0
}

derx_upwind_left(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_left not possible with Stencil order 2!\n");
	return 0.0
}

derx_upwind_right(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_right not possible with Stencil order 2!\n");
	return 0.0
}

dery_upwind_down(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_down not possible with Stencil order 2!\n");
	return 0.0
}

dery_upwind_up(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_up not possible with Stencil order 2!\n");
	return 0.0
}

derz_upwind_back(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_back not possible with Stencil order 2!\n");
	return 0.0
}

derz_upwind_front(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_front not possible with Stencil order 2!\n");
	return 0.0
}

#else

#if STENCIL_ORDER == 4

#undef UPWIND_FACTOR
#define UPWIND_FACTOR (1.0/12.0)

#undef DER1_2
#undef DER1_1
#undef DER1_0

#define DER1_2 ( -1.0 / 12.0)
#define DER1_1 (2.0/3.0)
#define DER1_0 (0)


Stencil derx_stencil {
	[0][0][-2]  = -DER1_2,
	[0][0][-1]  = -DER1_1,
	[0][0][ 1]  =  DER1_1,
	[0][0][ 2]  =  DER1_2
}
Stencil dery_stencil {
	[0][-2][0]  = -DER1_2,
	[0][-1][0]  = -DER1_1,
	[0][ 1][0]  =  DER1_1,
	[0][ 2][0]  =  DER1_2
}

Stencil derz_stencil {
	[-2][0][0]  = -DER1_2,
	[-1][0][0]  = -DER1_1,
	[ 1][0][0]  =  DER1_1,
	[ 2][0][0]  =  DER1_2
}

#define DERX_2 (-1.0/144.0)
#define DERX_1 (64.0/144.0)
Stencil derxy_stencil {
    [0][-2][-2] =  DERX_2,
    [0][-1][-1] =  DERX_1,
    [0][ 1][ 1] =  DERX_1,
    [0][ 2][ 2] =  DERX_2,
    [0][-2][ 2] = -DERX_2,
    [0][-1][ 1] = -DERX_1,
    [0][ 1][-1] = -DERX_1,
    [0][ 2][-2] = -DERX_2,
}

#define deryx derxy

Stencil derxz_stencil {
    [-2][0][-2] =  DERX_2,
    [-1][0][-1] =  DERX_1,
    [ 1][0][ 1] =  DERX_1,
    [ 2][0][ 2] =  DERX_2,
    [-2][0][ 2] = -DERX_2,
    [-1][0][ 1] = -DERX_1,
    [ 1][0][-1] = -DERX_1,
    [ 2][0][-2] = -DERX_2,
}

Stencil deryz_stencil {
    [-2][-2][0] =  DERX_2,
    [-1][-1][0] =  DERX_1,
    [ 1][ 1][0] =  DERX_1,
    [ 2][ 2][0] =  DERX_2,
    [-2][ 2][0] = -DERX_2,
    [-1][ 1][0] = -DERX_1,
    [ 1][-1][0] = -DERX_1,
    [ 2][-2][0] = -DERX_2,
}

#define derzy deryz

#define DER2_2 (-1.0/12.0)
#define DER2_1 (4.0/3.0)
#define DER2_0 (-5.0/2.0)
Stencil derxx_stencil {
	[0][0][-2]  =  DER2_2,
	[0][0][-1]  =  DER2_1,
	[0][0][ 0]  =  DER2_0,
	[0][0][ 1]  =  DER2_1,
	[0][0][ 2]  =  DER2_2
}

Stencil deryy_stencil {
	[0][-2][0]  =  DER2_2,
	[0][-1][0]  =  DER2_1,
	[0][ 0][0]  =  DER2_0,
	[0][ 1][0]  =  DER2_1,
	[0][ 2][0]  =  DER2_2
}

Stencil derzz_stencil {
	[-2][0][0]  =  DER2_2,
	[-1][0][0]  =  DER2_1,
	[ 0][0][0]  =  DER2_0,
	[ 1][0][0]  =  DER2_1,
	[ 2][0][0]  =  DER2_2
}

Stencil derxx_neighbours_stencil {
	[0][0][-2]  =  DER2_2,
	[0][0][-1]  =  DER2_1,
	[0][0][ 1]  =  DER2_1,
	[0][0][ 2]  =  DER2_2
}

Stencil deryy_neighbours_stencil {
	[0][-2][0]  =  DER2_2,
	[0][-1][0]  =  DER2_1,
	[0][ 1][0]  =  DER2_1,
	[0][ 2][0]  =  DER2_2
}

Stencil derzz_neighbours_stencil {
	[-2][0][0]  =  DER2_2,
	[-1][0][0]  =  DER2_1,
	[ 1][0][0]  =  DER2_1,
	[ 2][0][0]  =  DER2_2
}


derxy_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxy_non_diagonal stencil not implemented with Stencil order 4!\n");
	return 0.0
}

derxz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxz_non_diagonal stencil not implemented with Stencil order 4!\n");
	return 0.0
}

deryz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"deryz_non_diagonal stencil not implemented with Stencil order 4!\n");
	return 0.0
}

#undef DER3_2
#undef DER3_1
#undef DER3_0

#define DER3_2 (1.0/2.0)
#define DER3_1 (-1.0)
#define DER3_0 (0)


Stencil der3x_stencil {
	[0][0][-2]  =  -DER3_2,
	[0][0][-1]  =  -DER3_1,
	[0][0][ 1]  =  +DER3_1,
	[0][0][ 2]  =  +DER3_2
}

Stencil der3y_stencil {
	[0][-2][0]  =  -DER3_2,
	[0][-1][0]  =  -DER3_1,
	[0][ 1][0]  =  +DER3_1,
	[0][ 2][0]  =  +DER3_2
}

Stencil der3z_stencil {
	[-2][0][0]  =  -DER3_2,
	[-1][0][0]  =  -DER3_1,
	[ 1][0][0]  =  +DER3_1,
	[ 2][0][0]  =  +DER3_2
}

#undef DER4_2
#undef DER4_1
#undef DER4_0

#define DER4_2 (1)
#define DER4_1 (-4.0)
#define DER4_0 (6.0)

Stencil der4x_stencil {
	[0][0][-2]  =  DER4_2,
	[0][0][-1]  =  DER4_1,
	[0][0][ 0]  =  DER4_0,
	[0][0][ 1]  =  DER4_1,
	[0][0][ 2]  =  DER4_2
}

Stencil der4y_stencil {
	[0][0][-2]  =  DER4_2,
	[0][0][-1]  =  DER4_1,
	[0][0][ 0]  =  DER4_0,
	[0][0][ 1]  =  DER4_1,
	[0][0][ 2]  =  DER4_2
}

Stencil der4z_stencil {
	[0][0][-2]  =  DER4_2,
	[0][0][-1]  =  DER4_1,
	[0][0][ 0]  =  DER4_0,
	[0][0][ 1]  =  DER4_1,
	[0][0][ 2]  =  DER4_2
}

der4x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2y not implemented with Stencil order 4!\n");
	return 0.0
}

der2x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2y not implemented with Stencil order 4!\n");
	return 0.0
}

der2x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2z not implemented with Stencil order 4!\n");
	return 0.0
}

der2y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2y2z not implemented with Stencil order 4!\n");
	return 0.0
}

der4x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2z not implemented with Stencil order 4!\n");
	return 0.0
}

der4y2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2x not implemented with Stencil order 4!\n");
	return 0.0
}

der4y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2z not implemented with Stencil order 4!\n");
	return 0.0
}

der4z2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2x not implemented with Stencil order 4!\n");
	return 0.0
}

der4z2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2y not implemented with Stencil order 4!\n");
	return 0.0
}

der5x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x not implemented with Stencil order 4!\n");
	return 0.0
}

der5y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y not implemented with Stencil order 4!\n");
	return 0.0
}

der5z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z not implemented with Stencil order 4!\n");
	return 0.0
}

der5x1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1y not implemented with Stencil order 4!\n");
	return 0.0
}

der5x1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1z not implemented with Stencil order 4!\n");
	return 0.0
}

der5y1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1x not implemented with Stencil order 4!\n");
	return 0.0
}

der5y1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1z not implemented with Stencil order 4!\n");
	return 0.0
}

der5z1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1x not implemented with Stencil order 4!\n");
	return 0.0
}

der5z1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1y not implemented with Stencil order 4!\n");
	return 0.0
}

der6x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x not implemented with Stencil order 4!\n");
	return 0.0
}

der6x_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x_exp not implemented with Stencil order 4!\n");
	return 0.0
}

der6y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y not implemented with Stencil order 4!\n");
	return 0.0
}

der6y_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y_exp not implemented with Stencil order 4!\n");
	return 0.0
}

der6z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z not implemented with Stencil order 4!\n");
	return 0.0
}

der6z_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z_exp not implemented with Stencil order 4!\n");
	return 0.0
}

derx_upwind_left(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_left not implemented with Stencil order 4!\n");
	return 0.0
}

derx_upwind_right(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_right not implemented with Stencil order 4!\n");
	return 0.0
}

dery_upwind_down(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_down not implemented with Stencil order 4!\n");
	return 0.0
}

dery_upwind_up(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_up not implemented with Stencil order 4!\n");
	return 0.0
}

derz_upwind_back(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_back not implemented with Stencil order 4!\n");
	return 0.0
}

derz_upwind_front(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_front not implemented with Stencil order 4!\n");
	return 0.0
}
#else
#if STENCIL_ORDER == 8

#undef UPWIND_FACTOR
#define UPWIND_FACTOR (1.0/12.0)

#undef DER1_2
#undef DER1_1
#undef DER1_0

#define DER1_4 ( -1.0 / 280.0)
#define DER1_3 ( 4.0 / 105.0)
#define DER1_2 (-1.0/5.0)
#define DER1_1 (4.0/5.0)
#define DER1_0 (0)


Stencil derx_stencil {
	[0][0][-4]  = -DER1_4,
	[0][0][-3]  = -DER1_3,
	[0][0][-2]  = -DER1_2,
	[0][0][-1]  = -DER1_1,
	[0][0][ 1]  =  DER1_1,
	[0][0][ 2]  =  DER1_2,
	[0][0][ 3]  =  DER1_3,
	[0][0][ 4]  =  DER1_4
}
Stencil dery_stencil {
	[0][-4][0]  = -DER1_4,
	[0][-3][0]  = -DER1_3,
	[0][-2][0]  = -DER1_2,
	[0][-1][0]  = -DER1_1,
	[0][ 1][0]  =  DER1_1,
	[0][ 2][0]  =  DER1_2,
	[0][ 3][0]  =  DER1_3,
	[0][ 4][0]  =  DER1_4
}

Stencil derz_stencil {
	[-4][0][0]  = -DER1_4,
	[-3][0][0]  = -DER1_3,
	[-2][0][0]  = -DER1_2,
	[-1][0][0]  = -DER1_1,
	[ 1][0][0]  =  DER1_1,
	[ 2][0][0]  =  DER1_2,
	[ 3][0][0]  =  DER1_3,
	[ 4][0][0]  =  DER1_4
}

#define DERX_4 (-9.0/20160.0)
#define DERX_3 (128.0/20160.0)
#define DERX_2 (-1008.0/20160.0)
#define DERX_1 (8064.0/20160.0)
Stencil derxy_stencil {
    [0][-4][-4] =  DERX_4,
    [0][-3][-3] =  DERX_3,
    [0][-2][-2] =  DERX_2,
    [0][-1][-1] =  DERX_1,
    [0][ 1][ 1] =  DERX_1,
    [0][ 2][ 2] =  DERX_2,
    [0][ 3][ 3] =  DERX_3,
    [0][ 4][ 4] =  DERX_4,
    [0][-1][ 1] = -DERX_1,
    [0][-2][ 2] = -DERX_2,
    [0][-3][ 3] = -DERX_3,
    [0][-4][ 4] = -DERX_4,
    [0][ 1][-1] = -DERX_1,
    [0][ 2][-2] = -DERX_2,
    [0][ 3][-3] = -DERX_3,
    [0][ 4][-4] = -DERX_4
}

#define deryx derxy


Stencil derxz_stencil {
    [-4][0][-4] =  DERX_4,
    [-3][0][-3] =  DERX_3,
    [-2][0][-2] =  DERX_2,
    [-1][0][-1] =  DERX_1,
    [ 1][0][ 1] =  DERX_1,
    [ 2][0][ 2] =  DERX_2,
    [ 3][0][ 3] =  DERX_3,
    [ 4][0][ 4] =  DERX_4,
    [-1][0][ 1] = -DERX_1,
    [-2][0][ 2] = -DERX_2,
    [-3][0][ 3] = -DERX_3,
    [-4][0][ 4] = -DERX_4,
    [ 1][0][-1] = -DERX_1,
    [ 2][0][-2] = -DERX_2,
    [ 3][0][-3] = -DERX_3,
    [ 4][0][-4] = -DERX_4
}

Stencil deryz_stencil {
    [-4][-4][0] =  DERX_4,
    [-3][-3][0] =  DERX_3,
    [-2][-2][0] =  DERX_2,
    [-1][-1][0] =  DERX_1,
    [ 1][ 1][0] =  DERX_1,
    [ 2][ 2][0] =  DERX_2,
    [ 3][ 3][0] =  DERX_3,
    [ 4][ 4][0] =  DERX_4,
    [-1][ 1][0] = -DERX_1,
    [-2][ 2][0] = -DERX_2,
    [-3][ 3][0] = -DERX_3,
    [-4][ 4][0] = -DERX_4,
    [ 1][-1][0] = -DERX_1,
    [ 2][-2][0] = -DERX_2,
    [ 3][-3][0] = -DERX_3,
    [ 4][-4][0] = -DERX_4
}

#define derzy deryz

#define DER2_4 (-1.0/560.0)
#define DER2_3 (8.0/315.0)
#define DER2_2 (-1.0/5.0)
#define DER2_1 (8.0/5.0)
#define DER2_0 (-205.0/72.0)

Stencil derxx_stencil {
	[0][0][-4]  =  DER2_4,
	[0][0][-3]  =  DER2_3,
	[0][0][-2]  =  DER2_2,
	[0][0][-1]  =  DER2_1,
	[0][0][ 0]  =  DER2_0,
	[0][0][ 1]  =  DER2_1,
	[0][0][ 2]  =  DER2_2,
	[0][0][ 3]  =  DER2_3,
	[0][0][ 4]  =  DER2_4
}

Stencil deryy_stencil {
	[0][-4][0]  =  DER2_4,
	[0][-3][0]  =  DER2_3,
	[0][-2][0]  =  DER2_2,
	[0][-1][0]  =  DER2_1,
	[0][ 0][0]  =  DER2_0,
	[0][ 1][0]  =  DER2_1,
	[0][ 2][0]  =  DER2_2,
	[0][ 3][0]  =  DER2_3,
	[0][ 4][0]  =  DER2_4
}

Stencil derzz_stencil {
	[-4][0][0]  =  DER2_4,
	[-3][0][0]  =  DER2_3,
	[-2][0][0]  =  DER2_2,
	[-1][0][0]  =  DER2_1,
	[ 0][0][0]  =  DER2_0,
	[ 1][0][0]  =  DER2_1,
	[ 2][0][0]  =  DER2_2,
	[ 3][0][0]  =  DER2_3,
	[ 4][0][0]  =  DER2_4
}

Stencil derxx_neighbours_stencil {
	[0][0][-4]  =  DER2_4,
	[0][0][-3]  =  DER2_3,
	[0][0][-2]  =  DER2_2,
	[0][0][-1]  =  DER2_1,
	[0][0][ 1]  =  DER2_1,
	[0][0][ 2]  =  DER2_2,
	[0][0][ 3]  =  DER2_3,
	[0][0][ 4]  =  DER2_4
}

Stencil deryy_neighbours_stencil {
	[0][-4][0]  =  DER2_4,
	[0][-3][0]  =  DER2_3,
	[0][-2][0]  =  DER2_2,
	[0][-1][0]  =  DER2_1,
	[0][ 1][0]  =  DER2_1,
	[0][ 2][0]  =  DER2_2,
	[0][ 3][0]  =  DER2_3,
	[0][ 4][0]  =  DER2_4
}

Stencil derzz_neighbours_stencil {
	[-4][0][0]  =  DER2_4,
	[-3][0][0]  =  DER2_3,
	[-2][0][0]  =  DER2_2,
	[-1][0][0]  =  DER2_1,
	[ 1][0][0]  =  DER2_1,
	[ 2][0][0]  =  DER2_2,
	[ 3][0][0]  =  DER2_3,
	[ 4][0][0]  =  DER2_4
}



derxy_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxy_non_diagonal stencil not implemented with Stencil order 8!\n");
	return 0.0
}

derxz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxz_non_diagonal stencil not implemented with Stencil order 8!\n");
	return 0.0
}

deryz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"deryz_non_diagonal stencil not implemented with Stencil order 8!\n");
	return 0.0
}

#undef DER3_2
#undef DER3_1
#undef DER3_0


der3x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 8!\n");
	return 0.0
}

der3y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 8!\n");
	return 0.0
}

der3z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 8!\n");
	return 0.0
}

der4x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 8!\n");
	return 0.0
}

der4y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 8!\n");
	return 0.0
}

der4z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 8!\n");
	return 0.0
}

der4x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2y not implemented with Stencil order 8!\n");
	return 0.0
}

der2x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2y not implemented with Stencil order 8!\n");
	return 0.0
}

der2x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2z not implemented with Stencil order 8!\n");
	return 0.0
}

der2y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2y2z not implemented with Stencil order 8!\n");
	return 0.0
}

der4x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2z not implemented with Stencil order 8!\n");
	return 0.0
}

der4y2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2x not implemented with Stencil order 8!\n");
	return 0.0
}

der4y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2z not implemented with Stencil order 8!\n");
	return 0.0
}

der4z2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2x not implemented with Stencil order 8!\n");
	return 0.0
}

der4z2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2y not implemented with Stencil order 8!\n");
	return 0.0
}

der5x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x not implemented with Stencil order 8!\n");
	return 0.0
}

der5y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y not implemented with Stencil order 8!\n");
	return 0.0
}

der5z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z not implemented with Stencil order 8!\n");
	return 0.0
}

der5x1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1y not implemented with Stencil order 8!\n");
	return 0.0
}

der5x1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1z not implemented with Stencil order 8!\n");
	return 0.0
}

der5y1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1x not implemented with Stencil order 8!\n");
	return 0.0
}

der5y1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1z not implemented with Stencil order 8!\n");
	return 0.0
}

der5z1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1x not implemented with Stencil order 8!\n");
	return 0.0
}

der5z1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1y not implemented with Stencil order 8!\n");
	return 0.0
}

der6x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x not implemented with Stencil order 8!\n");
	return 0.0
}

der6x_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x_exp not implemented with Stencil order 8!\n");
	return 0.0
}

der6y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y not implemented with Stencil order 8!\n");
	return 0.0
}

der6y_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y_exp not implemented with Stencil order 8!\n");
	return 0.0
}

der6z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z not implemented with Stencil order 8!\n");
	return 0.0
}

der6z_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z_exp not implemented with Stencil order 8!\n");
	return 0.0
}

derx_upwind_left(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_left not implemented with Stencil order 8!\n");
	return 0.0
}

derx_upwind_right(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_right not implemented with Stencil order 8!\n");
	return 0.0
}

dery_upwind_down(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_down not implemented with Stencil order 8!\n");
	return 0.0
}

dery_upwind_up(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_up not implemented with Stencil order 8!\n");
	return 0.0
}

derz_upwind_back(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_back not implemented with Stencil order 8!\n");
	return 0.0
}

derz_upwind_front(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_front not implemented with Stencil order 8!\n");
	return 0.0
}
#else
#if STENCIL_ORDER == 10

#define DER10_1_1 (2100.0/2520.0)
#define DER10_1_2 (-600.0/2520.0)
#define DER10_1_3 (150.0/2520.0)
#define DER10_1_4 (-25.0/2520.0)
#define DER10_1_5 (2.0/2520.0)

Stencil derx_stencil {
	[0][0][-5] = -DER10_1_5,
	[0][0][-4] = -DER10_1_4,
	[0][0][-3] = -DER10_1_3,
	[0][0][-2] = -DER10_1_2,
	[0][0][-1] = -DER10_1_1,
	[0][0][ 1] =  DER10_1_1,
	[0][0][ 2] =  DER10_1_2,
	[0][0][ 3] =  DER10_1_3,
	[0][0][ 4] =  DER10_1_4,
	[0][0][ 5] =  DER10_1_5
}

Stencil dery_stencil {
	[0][-5][0] = -DER10_1_5,
	[0][-4][0] = -DER10_1_4,
	[0][-3][0] = -DER10_1_3,
	[0][-2][0] = -DER10_1_2,
	[0][-1][0] = -DER10_1_1,
	[0][ 1][0] =  DER10_1_1,
	[0][ 2][0] =  DER10_1_2,
	[0][ 3][0] =  DER10_1_3,
	[0][ 4][0] =  DER10_1_4,
	[0][ 5][0] =  DER10_1_5
}

Stencil derz_stencil {
	[-5][0][0] = -DER10_1_5,
	[-4][0][0] = -DER10_1_4,
	[-3][0][0] = -DER10_1_3,
	[-2][0][0] = -DER10_1_2,
	[-1][0][0] = -DER10_1_1,
	[ 1][0][0] =  DER10_1_1,
	[ 2][0][0] =  DER10_1_2,
	[ 3][0][0] =  DER10_1_3,
	[ 4][0][0] =  DER10_1_4,
	[ 5][0][0] =  DER10_1_5
}

#define DER10_2_0 (-73766.0/25200.0)
#define DER10_2_1 (42000.0/25200.0)
#define DER10_2_2 (-6000.0/25200.0)
#define DER10_2_3 (1000.0/25200.0)
#define DER10_2_4 (-125.0/25200.0)
#define DER10_2_5 (8.0/25200.0)

Stencil derxx_stencil {
	[0][0][-5] =  DER10_2_5,
	[0][0][-4] =  DER10_2_4,
	[0][0][-3] =  DER10_2_3,
	[0][0][-2] =  DER10_2_2,
	[0][0][-1] =  DER10_2_1,
	[0][0][ 0] =  DER10_2_0,
	[0][0][ 1] =  DER10_2_1,
	[0][0][ 2] =  DER10_2_2,
	[0][0][ 3] =  DER10_2_3,
	[0][0][ 4] =  DER10_2_4,
	[0][0][ 5] =  DER10_2_5
}

Stencil deryy_stencil {
	[0][-5][0] =  DER10_2_5,
	[0][-4][0] =  DER10_2_4,
	[0][-3][0] =  DER10_2_3,
	[0][-2][0] =  DER10_2_2,
	[0][-1][0] =  DER10_2_1,
	[0][ 0][0] =  DER10_2_0,
	[0][ 1][0] =  DER10_2_1,
	[0][ 2][0] =  DER10_2_2,
	[0][ 3][0] =  DER10_2_3,
	[0][ 4][0] =  DER10_2_4,
	[0][ 5][0] =  DER10_2_5
}

Stencil derzz_stencil {
	[-5][0][0] =  DER10_2_5,
	[-4][0][0] =  DER10_2_4,
	[-3][0][0] =  DER10_2_3,
	[-2][0][0] =  DER10_2_2,
	[-1][0][0] =  DER10_2_1,
	[ 0][0][0] =  DER10_2_0,
	[ 1][0][0] =  DER10_2_1,
	[ 2][0][0] =  DER10_2_2,
	[ 3][0][0] =  DER10_2_3,
	[ 4][0][0] =  DER10_2_4,
	[ 5][0][0] =  DER10_2_5
}

Stencil derxx_neighbours_stencil {
	[0][0][-5] =  DER10_2_5,
	[0][0][-4] =  DER10_2_4,
	[0][0][-3] =  DER10_2_3,
	[0][0][-2] =  DER10_2_2,
	[0][0][-1] =  DER10_2_1,
	[0][0][ 1] =  DER10_2_1,
	[0][0][ 2] =  DER10_2_2,
	[0][0][ 3] =  DER10_2_3,
	[0][0][ 4] =  DER10_2_4,
	[0][0][ 5] =  DER10_2_5
}

Stencil deryy_neighbours_stencil {
	[0][-5][0] =  DER10_2_5,
	[0][-4][0] =  DER10_2_4,
	[0][-3][0] =  DER10_2_3,
	[0][-2][0] =  DER10_2_2,
	[0][-1][0] =  DER10_2_1,
	[0][ 1][0] =  DER10_2_1,
	[0][ 2][0] =  DER10_2_2,
	[0][ 3][0] =  DER10_2_3,
	[0][ 4][0] =  DER10_2_4,
	[0][ 5][0] =  DER10_2_5
}

Stencil derzz_neighbours_stencil {
	[-5][0][0] =  DER10_2_5,
	[-4][0][0] =  DER10_2_4,
	[-3][0][0] =  DER10_2_3,
	[-2][0][0] =  DER10_2_2,
	[-1][0][0] =  DER10_2_1,
	[ 1][0][0] =  DER10_2_1,
	[ 2][0][0] =  DER10_2_2,
	[ 3][0][0] =  DER10_2_3,
	[ 4][0][0] =  DER10_2_4,
	[ 5][0][0] =  DER10_2_5
}

#define DER10_X_1 (DER10_2_1)/4.0
#define DER10_X_2 (DER10_2_2)/4.0
#define DER10_X_3 (DER10_2_3)/4.0
#define DER10_X_4 (DER10_2_4)/4.0
#define DER10_X_5 (DER10_2_5)/4.0


Stencil derxy_stencil {
	[0][-5][-5]  =  DER10_X_5,
	[0][-4][-4]  =  DER10_X_4,
	[0][-3][-3]  =  DER10_X_3,
	[0][-2][-2]  =  DER10_X_2,
	[0][-1][-1]  =  DER10_X_1,
	[0][ 1][ 1]  =  DER10_X_1,
	[0][ 2][ 2]  =  DER10_X_2,
	[0][ 3][ 3]  =  DER10_X_3,
	[0][ 4][ 4]  =  DER10_X_4,
	[0][ 5][ 5]  =  DER10_X_5,
	[0][-5][ 5]  = -DER10_X_5,
	[0][-4][ 4]  = -DER10_X_4,
	[0][-3][ 3]  = -DER10_X_3,
	[0][-2][ 2]  = -DER10_X_2,
	[0][-1][ 1]  = -DER10_X_1,
	[0][ 1][-1]  = -DER10_X_1,
	[0][ 2][-2]  = -DER10_X_2,
	[0][ 3][-3]  = -DER10_X_3,
	[0][ 4][-4]  = -DER10_X_4,
	[0][ 5][-5]  = -DER10_X_5
}

Stencil derxz_stencil {
	[-5][0][-5]  =  DER10_X_5,
	[-4][0][-4]  =  DER10_X_4,
	[-3][0][-3]  =  DER10_X_3,
	[-2][0][-2]  =  DER10_X_2,
	[-1][0][-1]  =  DER10_X_1,
	[ 1][0][ 1]  =  DER10_X_1,
	[ 2][0][ 2]  =  DER10_X_2,
	[ 3][0][ 3]  =  DER10_X_3,
	[ 4][0][ 4]  =  DER10_X_4,
	[ 5][0][ 5]  =  DER10_X_5,
	[-5][0][ 5]  = -DER10_X_5,
	[-4][0][ 4]  = -DER10_X_4,
	[-3][0][ 3]  = -DER10_X_3,
	[-2][0][ 2]  = -DER10_X_2,
	[-1][0][ 1]  = -DER10_X_1,
	[ 1][0][-1]  = -DER10_X_1,
	[ 2][0][-2]  = -DER10_X_2,
	[ 3][0][-3]  = -DER10_X_3,
	[ 4][0][-4]  = -DER10_X_4,
	[ 5][0][-5]  = -DER10_X_5
}

Stencil deryz_stencil {
	[-5][-5][0]  =  DER10_X_5,
	[-4][-4][0]  =  DER10_X_4,
	[-3][-3][0]  =  DER10_X_3,
	[-2][-2][0]  =  DER10_X_2,
	[-1][-1][0]  =  DER10_X_1,
	[ 1][ 1][0]  =  DER10_X_1,
	[ 2][ 2][0]  =  DER10_X_2,
	[ 3][ 3][0]  =  DER10_X_3,
	[ 4][ 4][0]  =  DER10_X_4,
	[ 5][ 5][0]  =  DER10_X_5,
	[-5][ 5][0]  = -DER10_X_5,
	[-4][ 4][0]  = -DER10_X_4,
	[-3][ 3][0]  = -DER10_X_3,
	[-2][ 2][0]  = -DER10_X_2,
	[-1][ 1][0]  = -DER10_X_1,
	[ 1][-1][0]  = -DER10_X_1,
	[ 2][-2][0]  = -DER10_X_2,
	[ 3][-3][0]  = -DER10_X_3,
	[ 4][-4][0]  = -DER10_X_4,
	[ 5][-5][0]  = -DER10_X_5
}

derxy_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxy_non_diagonal stencil not implemented with Stencil order 10!\n");
	return 0.0
}

derxz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxz_non_diagonal stencil not implemented with Stencil order 10!\n");
	return 0.0
}

deryz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"deryz_non_diagonal stencil not implemented with Stencil order 10!\n");
	return 0.0
}

der3x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 10!\n");
	return 0.0
}

der3y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3y not implemented with Stencil order 10!\n");
	return 0.0
}

der3z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3z not implemented with Stencil order 10!\n");
	return 0.0
}

der4x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x not implemented with Stencil order 10!\n");
	return 0.0
}

der4y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y not implemented with Stencil order 10!\n");
	return 0.0
}

der4z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z not implemented with Stencil order 10!\n");
	return 0.0
}
der4x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2y not implemented with Stencil order 10!\n");
	return 0.0
}

der2x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2y not implemented with Stencil order 10!\n");
	return 0.0
}

der2x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2z not implemented with Stencil order 10!\n");
	return 0.0
}

der2y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2y2z not implemented with Stencil order 10!\n");
	return 0.0
}

der4x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2z not implemented with Stencil order 10!\n");
	return 0.0
}

der4y2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2x not implemented with Stencil order 10!\n");
	return 0.0
}

der4y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2z not implemented with Stencil order 10!\n");
	return 0.0
}

der4z2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2x not implemented with Stencil order 10!\n");
	return 0.0
}

der4z2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2y not implemented with Stencil order 10!\n");
	return 0.0
}

der5x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x not implemented with Stencil order 10!\n");
	return 0.0
}

der5y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y not implemented with Stencil order 10!\n");
	return 0.0
}

der5z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z not implemented with Stencil order 10!\n");
	return 0.0
}

der5x1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1y not implemented with Stencil order 10!\n");
	return 0.0
}

der5x1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1z not implemented with Stencil order 10!\n");
	return 0.0
}

der5y1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1x not implemented with Stencil order 10!\n");
	return 0.0
}

der5y1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1z not implemented with Stencil order 10!\n");
	return 0.0
}

der5z1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1x not implemented with Stencil order 10!\n");
	return 0.0
}

der5z1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1y not implemented with Stencil order 10!\n");
	return 0.0
}

der6x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x not implemented with Stencil order 10!\n");
	return 0.0
}

der6x_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x_exp not implemented with Stencil order 10!\n");
	return 0.0
}

der6y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y not implemented with Stencil order 10!\n");
	return 0.0
}

der6y_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y_exp not implemented with Stencil order 10!\n");
	return 0.0
}

der6z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z not implemented with Stencil order 10!\n");
	return 0.0
}

der6z_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z_exp not implemented with Stencil order 10!\n");
	return 0.0
}

derx_upwind_left(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_left not implemented with Stencil order 10!\n");
	return 0.0
}

derx_upwind_right(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_right not implemented with Stencil order 10!\n");
	return 0.0
}

dery_upwind_down(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_down not implemented with Stencil order 10!\n");
	return 0.0
}

dery_upwind_up(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_up not implemented with Stencil order 10!\n");
	return 0.0
}

derz_upwind_back(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_back not implemented with Stencil order 10!\n");
	return 0.0
}

derz_upwind_front(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_front not implemented with Stencil order 10!\n");
	return 0.0
}

#else
#if STENCIL_ORDER == 12

// 12th-order central differences (as Pencil Code's deriv_12th.f90)
#define DER12_1_1 (23760.0/27720.0)
#define DER12_1_2 (-7425.0/27720.0)
#define DER12_1_3 (2200.0/27720.0)
#define DER12_1_4 (-495.0/27720.0)
#define DER12_1_5 (72.0/27720.0)
#define DER12_1_6 (-5.0/27720.0)

Stencil derx_stencil {
	[0][0][-6] = -DER12_1_6,
	[0][0][-5] = -DER12_1_5,
	[0][0][-4] = -DER12_1_4,
	[0][0][-3] = -DER12_1_3,
	[0][0][-2] = -DER12_1_2,
	[0][0][-1] = -DER12_1_1,
	[0][0][ 1] =  DER12_1_1,
	[0][0][ 2] =  DER12_1_2,
	[0][0][ 3] =  DER12_1_3,
	[0][0][ 4] =  DER12_1_4,
	[0][0][ 5] =  DER12_1_5,
	[0][0][ 6] =  DER12_1_6
}

Stencil dery_stencil {
	[0][-6][0] = -DER12_1_6,
	[0][-5][0] = -DER12_1_5,
	[0][-4][0] = -DER12_1_4,
	[0][-3][0] = -DER12_1_3,
	[0][-2][0] = -DER12_1_2,
	[0][-1][0] = -DER12_1_1,
	[0][ 1][0] =  DER12_1_1,
	[0][ 2][0] =  DER12_1_2,
	[0][ 3][0] =  DER12_1_3,
	[0][ 4][0] =  DER12_1_4,
	[0][ 5][0] =  DER12_1_5,
	[0][ 6][0] =  DER12_1_6
}

Stencil derz_stencil {
	[-6][0][0] = -DER12_1_6,
	[-5][0][0] = -DER12_1_5,
	[-4][0][0] = -DER12_1_4,
	[-3][0][0] = -DER12_1_3,
	[-2][0][0] = -DER12_1_2,
	[-1][0][0] = -DER12_1_1,
	[ 1][0][0] =  DER12_1_1,
	[ 2][0][0] =  DER12_1_2,
	[ 3][0][0] =  DER12_1_3,
	[ 4][0][0] =  DER12_1_4,
	[ 5][0][0] =  DER12_1_5,
	[ 6][0][0] =  DER12_1_6
}

#define DER12_2_0 (-2480478.0/831600.0)
#define DER12_2_1 (1425600.0/831600.0)
#define DER12_2_2 (-222750.0/831600.0)
#define DER12_2_3 (44000.0/831600.0)
#define DER12_2_4 (-7425.0/831600.0)
#define DER12_2_5 (864.0/831600.0)
#define DER12_2_6 (-50.0/831600.0)

Stencil derxx_stencil {
	[0][0][-6] =  DER12_2_6,
	[0][0][-5] =  DER12_2_5,
	[0][0][-4] =  DER12_2_4,
	[0][0][-3] =  DER12_2_3,
	[0][0][-2] =  DER12_2_2,
	[0][0][-1] =  DER12_2_1,
	[0][0][ 0] =  DER12_2_0,
	[0][0][ 1] =  DER12_2_1,
	[0][0][ 2] =  DER12_2_2,
	[0][0][ 3] =  DER12_2_3,
	[0][0][ 4] =  DER12_2_4,
	[0][0][ 5] =  DER12_2_5,
	[0][0][ 6] =  DER12_2_6
}

Stencil deryy_stencil {
	[0][-6][0] =  DER12_2_6,
	[0][-5][0] =  DER12_2_5,
	[0][-4][0] =  DER12_2_4,
	[0][-3][0] =  DER12_2_3,
	[0][-2][0] =  DER12_2_2,
	[0][-1][0] =  DER12_2_1,
	[0][ 0][0] =  DER12_2_0,
	[0][ 1][0] =  DER12_2_1,
	[0][ 2][0] =  DER12_2_2,
	[0][ 3][0] =  DER12_2_3,
	[0][ 4][0] =  DER12_2_4,
	[0][ 5][0] =  DER12_2_5,
	[0][ 6][0] =  DER12_2_6
}

Stencil derzz_stencil {
	[-6][0][0] =  DER12_2_6,
	[-5][0][0] =  DER12_2_5,
	[-4][0][0] =  DER12_2_4,
	[-3][0][0] =  DER12_2_3,
	[-2][0][0] =  DER12_2_2,
	[-1][0][0] =  DER12_2_1,
	[ 0][0][0] =  DER12_2_0,
	[ 1][0][0] =  DER12_2_1,
	[ 2][0][0] =  DER12_2_2,
	[ 3][0][0] =  DER12_2_3,
	[ 4][0][0] =  DER12_2_4,
	[ 5][0][0] =  DER12_2_5,
	[ 6][0][0] =  DER12_2_6
}

Stencil derxx_neighbours_stencil {
	[0][0][-6] =  DER12_2_6,
	[0][0][-5] =  DER12_2_5,
	[0][0][-4] =  DER12_2_4,
	[0][0][-3] =  DER12_2_3,
	[0][0][-2] =  DER12_2_2,
	[0][0][-1] =  DER12_2_1,
	[0][0][ 1] =  DER12_2_1,
	[0][0][ 2] =  DER12_2_2,
	[0][0][ 3] =  DER12_2_3,
	[0][0][ 4] =  DER12_2_4,
	[0][0][ 5] =  DER12_2_5,
	[0][0][ 6] =  DER12_2_6
}

Stencil deryy_neighbours_stencil {
	[0][-6][0] =  DER12_2_6,
	[0][-5][0] =  DER12_2_5,
	[0][-4][0] =  DER12_2_4,
	[0][-3][0] =  DER12_2_3,
	[0][-2][0] =  DER12_2_2,
	[0][-1][0] =  DER12_2_1,
	[0][ 1][0] =  DER12_2_1,
	[0][ 2][0] =  DER12_2_2,
	[0][ 3][0] =  DER12_2_3,
	[0][ 4][0] =  DER12_2_4,
	[0][ 5][0] =  DER12_2_5,
	[0][ 6][0] =  DER12_2_6
}

Stencil derzz_neighbours_stencil {
	[-6][0][0] =  DER12_2_6,
	[-5][0][0] =  DER12_2_5,
	[-4][0][0] =  DER12_2_4,
	[-3][0][0] =  DER12_2_3,
	[-2][0][0] =  DER12_2_2,
	[-1][0][0] =  DER12_2_1,
	[ 1][0][0] =  DER12_2_1,
	[ 2][0][0] =  DER12_2_2,
	[ 3][0][0] =  DER12_2_3,
	[ 4][0][0] =  DER12_2_4,
	[ 5][0][0] =  DER12_2_5,
	[ 6][0][0] =  DER12_2_6
}

#define DER12_X_1 (DER12_2_1)/4.0
#define DER12_X_2 (DER12_2_2)/4.0
#define DER12_X_3 (DER12_2_3)/4.0
#define DER12_X_4 (DER12_2_4)/4.0
#define DER12_X_5 (DER12_2_5)/4.0
#define DER12_X_6 (DER12_2_6)/4.0

Stencil derxy_stencil {
	[ 0][-6][-6]  =  DER12_X_6,
	[ 0][-5][-5]  =  DER12_X_5,
	[ 0][-4][-4]  =  DER12_X_4,
	[ 0][-3][-3]  =  DER12_X_3,
	[ 0][-2][-2]  =  DER12_X_2,
	[ 0][-1][-1]  =  DER12_X_1,
	[ 0][ 1][ 1]  =  DER12_X_1,
	[ 0][ 2][ 2]  =  DER12_X_2,
	[ 0][ 3][ 3]  =  DER12_X_3,
	[ 0][ 4][ 4]  =  DER12_X_4,
	[ 0][ 5][ 5]  =  DER12_X_5,
	[ 0][ 6][ 6]  =  DER12_X_6,
	[ 0][ 6][-6]  = -DER12_X_6,
	[ 0][ 5][-5]  = -DER12_X_5,
	[ 0][ 4][-4]  = -DER12_X_4,
	[ 0][ 3][-3]  = -DER12_X_3,
	[ 0][ 2][-2]  = -DER12_X_2,
	[ 0][ 1][-1]  = -DER12_X_1,
	[ 0][-1][ 1]  = -DER12_X_1,
	[ 0][-2][ 2]  = -DER12_X_2,
	[ 0][-3][ 3]  = -DER12_X_3,
	[ 0][-4][ 4]  = -DER12_X_4,
	[ 0][-5][ 5]  = -DER12_X_5,
	[ 0][-6][ 6]  = -DER12_X_6
}

Stencil derxz_stencil {
	[-6][ 0][-6]  =  DER12_X_6,
	[-5][ 0][-5]  =  DER12_X_5,
	[-4][ 0][-4]  =  DER12_X_4,
	[-3][ 0][-3]  =  DER12_X_3,
	[-2][ 0][-2]  =  DER12_X_2,
	[-1][ 0][-1]  =  DER12_X_1,
	[ 1][ 0][ 1]  =  DER12_X_1,
	[ 2][ 0][ 2]  =  DER12_X_2,
	[ 3][ 0][ 3]  =  DER12_X_3,
	[ 4][ 0][ 4]  =  DER12_X_4,
	[ 5][ 0][ 5]  =  DER12_X_5,
	[ 6][ 0][ 6]  =  DER12_X_6,
	[ 6][ 0][-6]  = -DER12_X_6,
	[ 5][ 0][-5]  = -DER12_X_5,
	[ 4][ 0][-4]  = -DER12_X_4,
	[ 3][ 0][-3]  = -DER12_X_3,
	[ 2][ 0][-2]  = -DER12_X_2,
	[ 1][ 0][-1]  = -DER12_X_1,
	[-1][ 0][ 1]  = -DER12_X_1,
	[-2][ 0][ 2]  = -DER12_X_2,
	[-3][ 0][ 3]  = -DER12_X_3,
	[-4][ 0][ 4]  = -DER12_X_4,
	[-5][ 0][ 5]  = -DER12_X_5,
	[-6][ 0][ 6]  = -DER12_X_6
}

Stencil deryz_stencil {
	[-6][-6][ 0]  =  DER12_X_6,
	[-5][-5][ 0]  =  DER12_X_5,
	[-4][-4][ 0]  =  DER12_X_4,
	[-3][-3][ 0]  =  DER12_X_3,
	[-2][-2][ 0]  =  DER12_X_2,
	[-1][-1][ 0]  =  DER12_X_1,
	[ 1][ 1][ 0]  =  DER12_X_1,
	[ 2][ 2][ 0]  =  DER12_X_2,
	[ 3][ 3][ 0]  =  DER12_X_3,
	[ 4][ 4][ 0]  =  DER12_X_4,
	[ 5][ 5][ 0]  =  DER12_X_5,
	[ 6][ 6][ 0]  =  DER12_X_6,
	[ 6][-6][ 0]  = -DER12_X_6,
	[ 5][-5][ 0]  = -DER12_X_5,
	[ 4][-4][ 0]  = -DER12_X_4,
	[ 3][-3][ 0]  = -DER12_X_3,
	[ 2][-2][ 0]  = -DER12_X_2,
	[ 1][-1][ 0]  = -DER12_X_1,
	[-1][ 1][ 0]  = -DER12_X_1,
	[-2][ 2][ 0]  = -DER12_X_2,
	[-3][ 3][ 0]  = -DER12_X_3,
	[-4][ 4][ 0]  = -DER12_X_4,
	[-5][ 5][ 0]  = -DER12_X_5,
	[-6][ 6][ 0]  = -DER12_X_6
}

derxy_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxy_non_diagonal stencil not implemented with Stencil order 12!\n");
	return 0.0
}

derxz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derxz_non_diagonal stencil not implemented with Stencil order 12!\n");
	return 0.0
}

deryz_non_diagonal_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"deryz_non_diagonal stencil not implemented with Stencil order 12!\n");
	return 0.0
}

der3x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3x not implemented with Stencil order 12!\n");
	return 0.0
}

der3y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3y not implemented with Stencil order 12!\n");
	return 0.0
}

der3z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der3z not implemented with Stencil order 12!\n");
	return 0.0
}

der4x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x not implemented with Stencil order 12!\n");
	return 0.0
}

der4y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y not implemented with Stencil order 12!\n");
	return 0.0
}

der4z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z not implemented with Stencil order 12!\n");
	return 0.0
}
der4x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2y not implemented with Stencil order 12!\n");
	return 0.0
}

der2x2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2y not implemented with Stencil order 12!\n");
	return 0.0
}

der2x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2x2z not implemented with Stencil order 12!\n");
	return 0.0
}

der2y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der2y2z not implemented with Stencil order 12!\n");
	return 0.0
}

der4x2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4x2z not implemented with Stencil order 12!\n");
	return 0.0
}

der4y2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2x not implemented with Stencil order 12!\n");
	return 0.0
}

der4y2z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4y2z not implemented with Stencil order 12!\n");
	return 0.0
}

der4z2x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2x not implemented with Stencil order 12!\n");
	return 0.0
}

der4z2y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der4z2y not implemented with Stencil order 12!\n");
	return 0.0
}

der5x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x not implemented with Stencil order 12!\n");
	return 0.0
}

der5y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y not implemented with Stencil order 12!\n");
	return 0.0
}

der5z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z not implemented with Stencil order 12!\n");
	return 0.0
}

der5x1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1y not implemented with Stencil order 12!\n");
	return 0.0
}

der5x1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5x1z not implemented with Stencil order 12!\n");
	return 0.0
}

der5y1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1x not implemented with Stencil order 12!\n");
	return 0.0
}

der5y1z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5y1z not implemented with Stencil order 12!\n");
	return 0.0
}

der5z1x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1x not implemented with Stencil order 12!\n");
	return 0.0
}

der5z1y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der5z1y not implemented with Stencil order 12!\n");
	return 0.0
}

der6x_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x not implemented with Stencil order 12!\n");
	return 0.0
}

der6x_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6x_exp not implemented with Stencil order 12!\n");
	return 0.0
}

der6y_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y not implemented with Stencil order 12!\n");
	return 0.0
}

der6y_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6y_exp not implemented with Stencil order 12!\n");
	return 0.0
}

der6z_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z not implemented with Stencil order 12!\n");
	return 0.0
}

der6z_exp_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"der6z_exp not implemented with Stencil order 12!\n");
	return 0.0
}

derx_upwind_left(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_left not implemented with Stencil order 12!\n");
	return 0.0
}

derx_upwind_right(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derx_upwind_right not implemented with Stencil order 12!\n");
	return 0.0
}

dery_upwind_down(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_down not implemented with Stencil order 12!\n");
	return 0.0
}

dery_upwind_up(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"dery_upwind_up not implemented with Stencil order 12!\n");
	return 0.0
}

derz_upwind_back(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_back not implemented with Stencil order 12!\n");
	return 0.0
}

derz_upwind_front(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"derz_upwind_front not implemented with Stencil order 12!\n");
	return 0.0
}

#else

#define DER2_3 (1. / 90.)
#define DER2_2 (-3. / 20.)
#define DER2_1 (3. / 2.)
#define DER2_0 (-49. / 18.)

#define DERX_3 (2. / 720.)
#define DERX_2 (-27. / 720.)
#define DERX_1 (270. / 720.)

Stencil derx_stencil {
    [0][0][-3] = -DER1_3,
    [0][0][-2] = -DER1_2,
    [0][0][-1] = -DER1_1,
    [0][0][1]  = DER1_1,
    [0][0][2]  = DER1_2,
    [0][0][3]  = DER1_3
}

Stencil dery_stencil {
    [0][-3][0] = -DER1_3,
    [0][-2][0] = -DER1_2,
    [0][-1][0] = -DER1_1,
    [0][1][0]  = DER1_1,
    [0][2][0]  = DER1_2,
    [0][3][0]  = DER1_3
}

Stencil derz_stencil {
    [-3][0][0] = -DER1_3,
    [-2][0][0] = -DER1_2,
    [-1][0][0] = -DER1_1,
    [1][0][0]  = DER1_1,
    [2][0][0]  = DER1_2,
    [3][0][0]  = DER1_3
}

Stencil derxx_stencil {
    [0][0][-3] = DER2_3,
    [0][0][-2] = DER2_2,
    [0][0][-1] = DER2_1,
    [0][0][0]  = DER2_0,
    [0][0][1]  = DER2_1,
    [0][0][2]  = DER2_2,
    [0][0][3]  = DER2_3
}


Stencil deryy_stencil {
    [0][-3][0] = DER2_3,
    [0][-2][0] = DER2_2,
    [0][-1][0] = DER2_1,
    [0][0][0]  = DER2_0,
    [0][1][0]  = DER2_1,
    [0][2][0]  = DER2_2,
    [0][3][0]  = DER2_3
}

Stencil derzz_stencil {
    [-3][0][0] = DER2_3,
    [-2][0][0] = DER2_2,
    [-1][0][0] = DER2_1,
    [0][0][0]  = DER2_0,
    [1][0][0]  = DER2_1,
    [2][0][0]  = DER2_2,
    [3][0][0]  = DER2_3
}


Stencil derxx_neighbours_stencil {
    [0][0][-3] = DER2_3,
    [0][0][-2] = DER2_2,
    [0][0][-1] = DER2_1,
    [0][0][1]  = DER2_1,
    [0][0][2]  = DER2_2,
    [0][0][3]  = DER2_3
}

Stencil deryy_neighbours_stencil {
    [0][-3][0] = DER2_3,
    [0][-2][0] = DER2_2,
    [0][-1][0] = DER2_1,
    [0][1][0]  = DER2_1,
    [0][2][0]  = DER2_2,
    [0][3][0]  = DER2_3
}



Stencil derzz_neighbours_stencil {
    [-3][0][0] = DER2_3,
    [-2][0][0] = DER2_2,
    [-1][0][0] = DER2_1,
    [1][0][0]  = DER2_1,
    [2][0][0]  = DER2_2,
    [3][0][0]  = DER2_3
}


Stencil derxy_stencil {
    [0][-3][-3]= DERX_3,
    [0][-2][-2]= DERX_2,
    [0][-1][-1]= DERX_1,
    [0][1][1]  = DERX_1,
    [0][2][2]  = DERX_2,
    [0][3][3]  = DERX_3,
    [0][-3][3] = -DERX_3,
    [0][-2][2] = -DERX_2,
    [0][-1][1] = -DERX_1,
    [0][1][-1] = -DERX_1,
    [0][2][-2] = -DERX_2,
    [0][3][-3] = -DERX_3
}

Stencil derxy_non_diagonal_stencil {
    [0][-3][-3] = (-DER1_3)*(-DER1_3),
    [0][-3][-2] = (-DER1_3)*(-DER1_2),
    [0][-3][-1] = (-DER1_3)*(-DER1_1),
    [0][-3][ 1] = (-DER1_3)*( DER1_1),
    [0][-3][ 2] = (-DER1_3)*( DER1_2),
    [0][-3][ 3] = (-DER1_3)*( DER1_3),

    [0][-2][-3] = (-DER1_2)*(-DER1_3),
    [0][-2][-2] = (-DER1_2)*(-DER1_2),
    [0][-2][-1] = (-DER1_2)*(-DER1_1),
    [0][-2][ 1] = (-DER1_2)*( DER1_1),
    [0][-2][ 2] = (-DER1_2)*( DER1_2),
    [0][-2][ 3] = (-DER1_2)*( DER1_3),

    [0][-1][-3] = (-DER1_1)*(-DER1_3),
    [0][-1][-2] = (-DER1_1)*(-DER1_2),
    [0][-1][-1] = (-DER1_1)*(-DER1_1),
    [0][-1][ 1] = (-DER1_1)*( DER1_1),
    [0][-1][ 2] = (-DER1_1)*( DER1_2),
    [0][-1][ 3] = (-DER1_1)*( DER1_3),

    [0][ 1][-3] = ( DER1_1)*(-DER1_3),
    [0][ 1][-2] = ( DER1_1)*(-DER1_2),
    [0][ 1][-1] = ( DER1_1)*(-DER1_1),
    [0][ 1][ 1] = ( DER1_1)*( DER1_1),
    [0][ 1][ 2] = ( DER1_1)*( DER1_2),
    [0][ 1][ 3] = ( DER1_1)*( DER1_3),

    [0][ 2][-3] = ( DER1_2)*(-DER1_3),
    [0][ 2][-2] = ( DER1_2)*(-DER1_2),
    [0][ 2][-1] = ( DER1_2)*(-DER1_1),
    [0][ 2][ 1] = ( DER1_2)*( DER1_1),
    [0][ 2][ 2] = ( DER1_2)*( DER1_2),
    [0][ 2][ 3] = ( DER1_2)*( DER1_3),
    
    [0][ 3][-3] = ( DER1_3)*(-DER1_3),
    [0][ 3][-2] = ( DER1_3)*(-DER1_2),
    [0][ 3][-1] = ( DER1_3)*(-DER1_1),
    [0][ 3][ 1] = ( DER1_3)*( DER1_1),
    [0][ 3][ 2] = ( DER1_3)*( DER1_2),
    [0][ 3][ 3] = ( DER1_3)*( DER1_3)
}

Stencil derxz_stencil {
    [-3][0][-3]  = DERX_3,
    [-2][0][-2]  = DERX_2,
    [-1][0][-1]  = DERX_1,
    [1][0][1]    = DERX_1,
    [2][0][2]    = DERX_2,
    [3][0][3]    = DERX_3,
    [-3][0][3]   = -DERX_3,
    [-2][0][2]   = -DERX_2,
    [-1][0][1]   = -DERX_1,
    [1][0][-1]   = -DERX_1,
    [2][0][-2]   = -DERX_2,
    [3][0][-3]   = -DERX_3
}

Stencil derxz_non_diagonal_stencil {
    [-3][0][-3] = (-DER1_3)*(-DER1_3),
    [-3][0][-2] = (-DER1_3)*(-DER1_2),
    [-3][0][-1] = (-DER1_3)*(-DER1_1),
    [-3][0][ 1] = (-DER1_3)*( DER1_1),
    [-3][0][ 2] = (-DER1_3)*( DER1_2),
    [-3][0][ 3] = (-DER1_3)*( DER1_3),
        
    [-2][0][-3] = (-DER1_2)*(-DER1_3),
    [-2][0][-2] = (-DER1_2)*(-DER1_2),
    [-2][0][-1] = (-DER1_2)*(-DER1_1),
    [-2][0][ 1] = (-DER1_2)*( DER1_1),
    [-2][0][ 2] = (-DER1_2)*( DER1_2),
    [-2][0][ 3] = (-DER1_2)*( DER1_3),
        
    [-1][0][-3] = (-DER1_1)*(-DER1_3),
    [-1][0][-2] = (-DER1_1)*(-DER1_2),
    [-1][0][-1] = (-DER1_1)*(-DER1_1),
    [-1][0][ 1] = (-DER1_1)*( DER1_1),
    [-1][0][ 2] = (-DER1_1)*( DER1_2),
    [-1][0][ 3] = (-DER1_1)*( DER1_3),
        
    [ 1][0][-3] = ( DER1_1)*(-DER1_3),
    [ 1][0][-2] = ( DER1_1)*(-DER1_2),
    [ 1][0][-1] = ( DER1_1)*(-DER1_1),
    [ 1][0][ 1] = ( DER1_1)*( DER1_1),
    [ 1][0][ 2] = ( DER1_1)*( DER1_2),
    [ 1][0][ 3] = ( DER1_1)*( DER1_3),
        
    [ 2][0][-3] = ( DER1_2)*(-DER1_3),
    [ 2][0][-2] = ( DER1_2)*(-DER1_2),
    [ 2][0][-1] = ( DER1_2)*(-DER1_1),
    [ 2][0][ 1] = ( DER1_2)*( DER1_1),
    [ 2][0][ 2] = ( DER1_2)*( DER1_2),
    [ 2][0][ 3] = ( DER1_2)*( DER1_3),
        
    [ 3][0][-3] = ( DER1_3)*(-DER1_3),
    [ 3][0][-2] = ( DER1_3)*(-DER1_2),
    [ 3][0][-1] = ( DER1_3)*(-DER1_1),
    [ 3][0][ 1] = ( DER1_3)*( DER1_1),
    [ 3][0][ 2] = ( DER1_3)*( DER1_2),
    [ 3][0][ 3] = ( DER1_3)*( DER1_3)
}

Stencil deryz_stencil {
    [-3][-3][0] = DERX_3,
    [-2][-2][0] = DERX_2,
    [-1][-1][0] = DERX_1,
    [1][1][0]   = DERX_1,
    [2][2][0]   = DERX_2,
    [3][3][0]   = DERX_3,
    [-3][3][0]  = -DERX_3,
    [-2][2][0]  = -DERX_2,
    [-1][1][0]  = -DERX_1,
    [1][-1][0]  = -DERX_1,
    [2][-2][0]  = -DERX_2,
    [3][-3][0]  = -DERX_3
}

Stencil deryz_non_diagonal_stencil {
    [-3][-3][0] = (-DER1_3)*(-DER1_3),
    [-3][-2][0] = (-DER1_3)*(-DER1_2),
    [-3][-1][0] = (-DER1_3)*(-DER1_1),
    [-3][ 1][0] = (-DER1_3)*( DER1_1),
    [-3][ 2][0] = (-DER1_3)*( DER1_2),
    [-3][ 3][0] = (-DER1_3)*( DER1_3),
               
    [-2][-3][0] = (-DER1_2)*(-DER1_3),
    [-2][-2][0] = (-DER1_2)*(-DER1_2),
    [-2][-1][0] = (-DER1_2)*(-DER1_1),
    [-2][ 1][0] = (-DER1_2)*( DER1_1),
    [-2][ 2][0] = (-DER1_2)*( DER1_2),
    [-2][ 3][0] = (-DER1_2)*( DER1_3),
               
    [-1][-3][0] = (-DER1_1)*(-DER1_3),
    [-1][-2][0] = (-DER1_1)*(-DER1_2),
    [-1][-1][0] = (-DER1_1)*(-DER1_1),
    [-1][ 1][0] = (-DER1_1)*( DER1_1),
    [-1][ 2][0] = (-DER1_1)*( DER1_2),
    [-1][ 3][0] = (-DER1_1)*( DER1_3),
               
    [ 1][-3][0] = ( DER1_1)*(-DER1_3),
    [ 1][-2][0] = ( DER1_1)*(-DER1_2),
    [ 1][-1][0] = ( DER1_1)*(-DER1_1),
    [ 1][ 1][0] = ( DER1_1)*( DER1_1),
    [ 1][ 2][0] = ( DER1_1)*( DER1_2),
    [ 1][ 3][0] = ( DER1_1)*( DER1_3),
               
    [ 2][-3][0] = ( DER1_2)*(-DER1_3),
    [ 2][-2][0] = ( DER1_2)*(-DER1_2),
    [ 2][-1][0] = ( DER1_2)*(-DER1_1),
    [ 2][ 1][0] = ( DER1_2)*( DER1_1),
    [ 2][ 2][0] = ( DER1_2)*( DER1_2),
    [ 2][ 3][0] = ( DER1_2)*( DER1_3),
               
    [ 3][-3][0] = ( DER1_3)*(-DER1_3),
    [ 3][-2][0] = ( DER1_3)*(-DER1_2),
    [ 3][-1][0] = ( DER1_3)*(-DER1_1),
    [ 3][ 1][0] = ( DER1_3)*( DER1_1),
    [ 3][ 2][0] = ( DER1_3)*( DER1_2),
    [ 3][ 3][0] = ( DER1_3)*( DER1_3)
}

Stencil der3x_stencil {
    [0][0][-3] = - AC_inv_ds_3.x * DER3_3,
    [0][0][-2] = - AC_inv_ds_3.x * DER3_2,
    [0][0][-1] = - AC_inv_ds_3.x * DER3_1,
    [0][0][1]  = AC_inv_ds_3.x * DER3_1,
    [0][0][2]  = AC_inv_ds_3.x * DER3_2,
    [0][0][3]  = AC_inv_ds_3.x * DER3_3
}

Stencil der3y_stencil {
    [0][0][-3] = - AC_inv_ds_3.y * DER3_3,
    [0][0][-2] = - AC_inv_ds_3.y * DER3_2,
    [0][0][-1] = - AC_inv_ds_3.y * DER3_1,
    [0][0][1]  = AC_inv_ds_3.y * DER3_1,
    [0][0][2]  = AC_inv_ds_3.y * DER3_2,
    [0][0][3]  = AC_inv_ds_3.y * DER3_3
}

Stencil der3z_stencil {
    [0][0][-3] = - AC_inv_ds_3.z * DER3_3,
    [0][0][-2] = - AC_inv_ds_3.z * DER3_2,
    [0][0][-1] = - AC_inv_ds_3.z * DER3_1,
    [0][0][1]  = AC_inv_ds_3.z * DER3_1,
    [0][0][2]  = AC_inv_ds_3.z * DER3_2,
    [0][0][3]  = AC_inv_ds_3.z * DER3_3
}

Stencil der2x2y_stencil {
    [0][-3][-3] = DER2_3 * DER2_3,
    [0][-2][-3] = DER2_2 * DER2_3,
    [0][-1][-3] = DER2_1 * DER2_3,
    [0][ 0][-3] = DER2_0 * DER2_3,
    [0][ 1][-3] = DER2_1 * DER2_3,
    [0][ 2][-3] = DER2_2 * DER2_3,
    [0][ 3][-3] = DER2_3 * DER2_3,
    [0][-3][-2] = DER2_3 * DER2_2,
    [0][-2][-2] = DER2_2 * DER2_2,
    [0][-1][-2] = DER2_1 * DER2_2,
    [0][ 0][-2] = DER2_0 * DER2_2,
    [0][ 1][-2] = DER2_1 * DER2_2,
    [0][ 2][-2] = DER2_2 * DER2_2,
    [0][ 3][-2] = DER2_3 * DER2_2,
    [0][-3][-1] = DER2_3 * DER2_1,
    [0][-2][-1] = DER2_2 * DER2_1,
    [0][-1][-1] = DER2_1 * DER2_1,
    [0][ 0][-1] = DER2_0 * DER2_1,
    [0][ 1][-1] = DER2_1 * DER2_1,
    [0][ 2][-1] = DER2_2 * DER2_1,
    [0][ 3][-1] = DER2_3 * DER2_1,
    [0][-3][ 0] = DER2_3 * DER2_0,
    [0][-2][ 0] = DER2_2 * DER2_0,
    [0][-1][ 0] = DER2_1 * DER2_0,
    [0][ 0][ 0] = DER2_0 * DER2_0,
    [0][ 1][ 0] = DER2_1 * DER2_0,
    [0][ 2][ 0] = DER2_2 * DER2_0,
    [0][ 3][ 0] = DER2_3 * DER2_0,
    [0][-3][ 1] = DER2_3 * DER2_1,
    [0][-2][ 1] = DER2_2 * DER2_1,
    [0][-1][ 1] = DER2_1 * DER2_1,
    [0][ 0][ 1] = DER2_0 * DER2_1,
    [0][ 1][ 1] = DER2_1 * DER2_1,
    [0][ 2][ 1] = DER2_2 * DER2_1,
    [0][ 3][ 1] = DER2_3 * DER2_1,
    [0][-3][ 2] = DER2_3 * DER2_2,
    [0][-2][ 2] = DER2_2 * DER2_2,
    [0][-1][ 2] = DER2_1 * DER2_2,
    [0][ 0][ 2] = DER2_0 * DER2_2,
    [0][ 1][ 2] = DER2_1 * DER2_2,
    [0][ 2][ 2] = DER2_2 * DER2_2,
    [0][ 3][ 2] = DER2_3 * DER2_2,
    [0][-3][ 3] = DER2_3 * DER2_3,
    [0][-2][ 3] = DER2_2 * DER2_3,
    [0][-1][ 3] = DER2_1 * DER2_3,
    [0][ 0][ 3] = DER2_0 * DER2_3,
    [0][ 1][ 3] = DER2_1 * DER2_3,
    [0][ 2][ 3] = DER2_2 * DER2_3,
    [0][ 3][ 3] = DER2_3 * DER2_3
}

Stencil der2x2z_stencil {
    [-3][0][-3] = DER2_3 * DER2_3,
    [-2][0][-3] = DER2_2 * DER2_3,
    [-1][0][-3] = DER2_1 * DER2_3,
    [ 0][0][-3] = DER2_0 * DER2_3,
    [ 1][0][-3] = DER2_1 * DER2_3,
    [ 2][0][-3] = DER2_2 * DER2_3,
    [ 3][0][-3] = DER2_3 * DER2_3,
    [-3][0][-2] = DER2_3 * DER2_2,
    [-2][0][-2] = DER2_2 * DER2_2,
    [-1][0][-2] = DER2_1 * DER2_2,
    [ 0][0][-2] = DER2_0 * DER2_2,
    [ 1][0][-2] = DER2_1 * DER2_2,
    [ 2][0][-2] = DER2_2 * DER2_2,
    [ 3][0][-2] = DER2_3 * DER2_2,
    [-3][0][-1] = DER2_3 * DER2_1,
    [-2][0][-1] = DER2_2 * DER2_1,
    [-1][0][-1] = DER2_1 * DER2_1,
    [ 0][0][-1] = DER2_0 * DER2_1,
    [ 1][0][-1] = DER2_1 * DER2_1,
    [ 2][0][-1] = DER2_2 * DER2_1,
    [ 3][0][-1] = DER2_3 * DER2_1,
    [-3][0][ 0] = DER2_3 * DER2_0,
    [-2][0][ 0] = DER2_2 * DER2_0,
    [-1][0][ 0] = DER2_1 * DER2_0,
    [ 0][0][ 0] = DER2_0 * DER2_0,
    [ 1][0][ 0] = DER2_1 * DER2_0,
    [ 2][0][ 0] = DER2_2 * DER2_0,
    [ 3][0][ 0] = DER2_3 * DER2_0,
    [-3][0][ 1] = DER2_3 * DER2_1,
    [-2][0][ 1] = DER2_2 * DER2_1,
    [-1][0][ 1] = DER2_1 * DER2_1,
    [ 0][0][ 1] = DER2_0 * DER2_1,
    [ 1][0][ 1] = DER2_1 * DER2_1,
    [ 2][0][ 1] = DER2_2 * DER2_1,
    [ 3][0][ 1] = DER2_3 * DER2_1,
    [-3][0][ 2] = DER2_3 * DER2_2,
    [-2][0][ 2] = DER2_2 * DER2_2,
    [-1][0][ 2] = DER2_1 * DER2_2,
    [ 0][0][ 2] = DER2_0 * DER2_2,
    [ 1][0][ 2] = DER2_1 * DER2_2,
    [ 2][0][ 2] = DER2_2 * DER2_2,
    [ 3][0][ 2] = DER2_3 * DER2_2,
    [-3][0][ 3] = DER2_3 * DER2_3,
    [-2][0][ 3] = DER2_2 * DER2_3,
    [-1][0][ 3] = DER2_1 * DER2_3,
    [ 0][0][ 3] = DER2_0 * DER2_3,
    [ 1][0][ 3] = DER2_1 * DER2_3,
    [ 2][0][ 3] = DER2_2 * DER2_3,
    [ 3][0][ 3] = DER2_3 * DER2_3
}

Stencil der2y2z_stencil {
    [-3][-3][0] = DER2_3 * DER2_3,
    [-2][-3][0] = DER2_2 * DER2_3,
    [-1][-3][0] = DER2_1 * DER2_3,
    [ 0][-3][0] = DER2_0 * DER2_3,
    [ 1][-3][0] = DER2_1 * DER2_3,
    [ 2][-3][0] = DER2_2 * DER2_3,
    [ 3][-3][0] = DER2_3 * DER2_3,
    [-3][-2][0] = DER2_3 * DER2_2,
    [-2][-2][0] = DER2_2 * DER2_2,
    [-1][-2][0] = DER2_1 * DER2_2,
    [ 0][-2][0] = DER2_0 * DER2_2,
    [ 1][-2][0] = DER2_1 * DER2_2,
    [ 2][-2][0] = DER2_2 * DER2_2,
    [ 3][-2][0] = DER2_3 * DER2_2,
    [-3][-1][0] = DER2_3 * DER2_1,
    [-2][-1][0] = DER2_2 * DER2_1,
    [-1][-1][0] = DER2_1 * DER2_1,
    [ 0][-1][0] = DER2_0 * DER2_1,
    [ 1][-1][0] = DER2_1 * DER2_1,
    [ 2][-1][0] = DER2_2 * DER2_1,
    [ 3][-1][0] = DER2_3 * DER2_1,
    [-3][ 0][0] = DER2_3 * DER2_0,
    [-2][ 0][0] = DER2_2 * DER2_0,
    [-1][ 0][0] = DER2_1 * DER2_0,
    [ 0][ 0][0] = DER2_0 * DER2_0,
    [ 1][ 0][0] = DER2_1 * DER2_0,
    [ 2][ 0][0] = DER2_2 * DER2_0,
    [ 3][ 0][0] = DER2_3 * DER2_0,
    [-3][ 1][0] = DER2_3 * DER2_1,
    [-2][ 1][0] = DER2_2 * DER2_1,
    [-1][ 1][0] = DER2_1 * DER2_1,
    [ 0][ 1][0] = DER2_0 * DER2_1,
    [ 1][ 1][0] = DER2_1 * DER2_1,
    [ 2][ 1][0] = DER2_2 * DER2_1,
    [ 3][ 1][0] = DER2_3 * DER2_1,
    [-3][ 2][0] = DER2_3 * DER2_2,
    [-2][ 2][0] = DER2_2 * DER2_2,
    [-1][ 2][0] = DER2_1 * DER2_2,
    [ 0][ 2][0] = DER2_0 * DER2_2,
    [ 1][ 2][0] = DER2_1 * DER2_2,
    [ 2][ 2][0] = DER2_2 * DER2_2,
    [ 3][ 2][0] = DER2_3 * DER2_2,
    [-3][ 3][0] = DER2_3 * DER2_3,
    [-2][ 3][0] = DER2_2 * DER2_3,
    [-1][ 3][0] = DER2_1 * DER2_3,
    [ 0][ 3][0] = DER2_0 * DER2_3,
    [ 1][ 3][0] = DER2_1 * DER2_3,
    [ 2][ 3][0] = DER2_2 * DER2_3,
    [ 3][ 3][0] = DER2_3 * DER2_3
}




Stencil der4x_stencil {
    [0][0][-3] = DER4_3,
    [0][0][-2] = DER4_2,
    [0][0][-1] = DER4_1,
    [0][0][0]  = DER4_0,
    [0][0][1]  = DER4_1,
    [0][0][2]  = DER4_2,
    [0][0][3]  = DER4_3
}

Stencil der4y_stencil {
    [0][-3][0] = DER4_3,
    [0][-2][0] = DER4_2,
    [0][-1][0] = DER4_1,
    [0][0][0]  = DER4_0,
    [0][1][0]  = DER4_1,
    [0][2][0]  = DER4_2,
    [0][3][0]  = DER4_3
}

Stencil der4z_stencil {
    [-3][0][0] = DER4_3,
    [-2][0][0] = DER4_2,
    [-1][0][0] = DER4_1,
    [0][0][0]  = DER4_0,
    [1][0][0]  = DER4_1,
    [2][0][0]  = DER4_2,
    [3][0][0]  = DER4_3
}

Stencil der4x2y_stencil {
    [0][-3][-3] = (-DER2_3)*(-DER4_3),
    [0][-3][-2] = (-DER2_3)*(-DER4_2),
    [0][-3][-1] = (-DER2_3)*(-DER4_1),
    [0][-3][ 0] = (-DER2_3)*( DER4_0),
    [0][-3][ 1] = (-DER2_3)*( DER4_1),
    [0][-3][ 2] = (-DER2_3)*( DER4_2),
    [0][-3][ 3] = (-DER2_3)*( DER4_3),

    [0][-2][-3] = (-DER2_2)*(-DER4_3),
    [0][-2][-2] = (-DER2_2)*(-DER4_2),
    [0][-2][-1] = (-DER2_2)*(-DER4_1),
    [0][-2][ 0] = (-DER2_2)*( DER4_0),
    [0][-2][ 1] = (-DER2_2)*( DER4_1),
    [0][-2][ 2] = (-DER2_2)*( DER4_2),
    [0][-2][ 3] = (-DER2_2)*( DER4_3),

    [0][-1][-3] = (-DER2_1)*(-DER4_3),
    [0][-1][-2] = (-DER2_1)*(-DER4_2),
    [0][-1][-1] = (-DER2_1)*(-DER4_1),
    [0][-1][ 0] = (-DER2_1)*( DER4_0),
    [0][-1][ 1] = (-DER2_1)*( DER4_1),
    [0][-1][ 2] = (-DER2_1)*( DER4_2),
    [0][-1][ 3] = (-DER2_1)*( DER4_3),

    [0][ 0][-3] = ( DER2_0)*(-DER4_3),
    [0][ 0][-2] = ( DER2_0)*(-DER4_2),
    [0][ 0][-1] = ( DER2_0)*(-DER4_1),
    [0][ 0][ 0] = ( DER2_0)*( DER4_0),
    [0][ 0][ 1] = ( DER2_0)*( DER4_1),
    [0][ 0][ 2] = ( DER2_0)*( DER4_2),
    [0][ 0][ 3] = ( DER2_0)*( DER4_3),

    [0][ 1][-3] = ( DER2_1)*(-DER4_3),
    [0][ 1][-2] = ( DER2_1)*(-DER4_2),
    [0][ 1][-1] = ( DER2_1)*(-DER4_1),
    [0][ 1][ 0] = ( DER2_1)*( DER4_0),
    [0][ 1][ 1] = ( DER2_1)*( DER4_1),
    [0][ 1][ 2] = ( DER2_1)*( DER4_2),
    [0][ 1][ 3] = ( DER2_1)*( DER4_3),

    [0][ 2][-3] = ( DER2_2)*(-DER4_3),
    [0][ 2][-2] = ( DER2_2)*(-DER4_2),
    [0][ 2][-1] = ( DER2_2)*(-DER4_1),
    [0][ 2][ 0] = ( DER2_2)*( DER4_0),
    [0][ 2][ 1] = ( DER2_2)*( DER4_1),
    [0][ 2][ 2] = ( DER2_2)*( DER4_2),
    [0][ 2][ 3] = ( DER2_2)*( DER4_3),
    
    [0][ 3][-3] = ( DER2_3)*(-DER4_3),
    [0][ 3][-2] = ( DER2_3)*(-DER4_2),
    [0][ 3][-1] = ( DER2_3)*(-DER4_1),
    [0][ 3][ 0] = ( DER2_3)*( DER4_0),
    [0][ 3][ 1] = ( DER2_3)*( DER4_1),
    [0][ 3][ 2] = ( DER2_3)*( DER4_2),
    [0][ 3][ 3] = ( DER2_3)*( DER4_3)
}

Stencil der4y2x_stencil {
    [0][-3][-3] = (-DER4_3)*(-DER2_3),
    [0][-3][-2] = (-DER4_3)*(-DER2_2),
    [0][-3][-1] = (-DER4_3)*(-DER2_1),
    [0][-3][ 0] = (-DER4_3)*( DER2_0),
    [0][-3][ 1] = (-DER4_3)*( DER2_1),
    [0][-3][ 2] = (-DER4_3)*( DER2_2),
    [0][-3][ 3] = (-DER4_3)*( DER2_3),

    [0][-2][-3] = (-DER4_2)*(-DER2_3),
    [0][-2][-2] = (-DER4_2)*(-DER2_2),
    [0][-2][-1] = (-DER4_2)*(-DER2_1),
    [0][-2][ 0] = (-DER4_2)*( DER2_0),
    [0][-2][ 1] = (-DER4_2)*( DER2_1),
    [0][-2][ 2] = (-DER4_2)*( DER2_2),
    [0][-2][ 3] = (-DER4_2)*( DER2_3),

    [0][-1][-3] = (-DER4_1)*(-DER2_3),
    [0][-1][-2] = (-DER4_1)*(-DER2_2),
    [0][-1][-1] = (-DER4_1)*(-DER2_1),
    [0][-1][ 0] = (-DER4_1)*( DER2_0),
    [0][-1][ 1] = (-DER4_1)*( DER2_1),
    [0][-1][ 2] = (-DER4_1)*( DER2_2),
    [0][-1][ 3] = (-DER4_1)*( DER2_3),

    [0][ 0][-3] = ( DER4_0)*(-DER2_3),
    [0][ 0][-2] = ( DER4_0)*(-DER2_2),
    [0][ 0][-1] = ( DER4_0)*(-DER2_1),
    [0][ 0][ 0] = ( DER4_0)*( DER2_0),
    [0][ 0][ 1] = ( DER4_0)*( DER2_1),
    [0][ 0][ 2] = ( DER4_0)*( DER2_2),
    [0][ 0][ 3] = ( DER4_0)*( DER2_3),

    [0][ 1][-3] = ( DER4_1)*(-DER2_3),
    [0][ 1][-2] = ( DER4_1)*(-DER2_2),
    [0][ 1][-1] = ( DER4_1)*(-DER2_1),
    [0][ 1][ 0] = ( DER4_1)*( DER2_0),
    [0][ 1][ 1] = ( DER4_1)*( DER2_1),
    [0][ 1][ 2] = ( DER4_1)*( DER2_2),
    [0][ 1][ 3] = ( DER4_1)*( DER2_3),

    [0][ 2][-3] = ( DER4_2)*(-DER2_3),
    [0][ 2][-2] = ( DER4_2)*(-DER2_2),
    [0][ 2][-1] = ( DER4_2)*(-DER2_1),
    [0][ 2][ 0] = ( DER4_2)*( DER2_0),
    [0][ 2][ 1] = ( DER4_2)*( DER2_1),
    [0][ 2][ 2] = ( DER4_2)*( DER2_2),
    [0][ 2][ 3] = ( DER4_2)*( DER2_3),
    
    [0][ 3][-3] = ( DER4_3)*(-DER2_3),
    [0][ 3][-2] = ( DER4_3)*(-DER2_2),
    [0][ 3][-1] = ( DER4_3)*(-DER2_1),
    [0][ 3][ 0] = ( DER4_3)*( DER2_0),
    [0][ 3][ 1] = ( DER4_3)*( DER2_1),
    [0][ 3][ 2] = ( DER4_3)*( DER2_2),
    [0][ 3][ 3] = ( DER4_3)*( DER2_3)
}

Stencil der4x2z_stencil {
    [-3][0][-3] = (-DER2_3)*(-DER4_3),
    [-3][0][-2] = (-DER2_3)*(-DER4_2),
    [-3][0][-1] = (-DER2_3)*(-DER4_1),
    [-3][0][ 0] = (-DER2_3)*( DER4_0),
    [-3][0][ 1] = (-DER2_3)*( DER4_1),
    [-3][0][ 2] = (-DER2_3)*( DER4_2),
    [-3][0][ 3] = (-DER2_3)*( DER4_3),
        
    [-2][0][-3] = (-DER2_2)*(-DER4_3),
    [-2][0][-2] = (-DER2_2)*(-DER4_2),
    [-2][0][-1] = (-DER2_2)*(-DER4_1),
    [-2][0][ 0] = (-DER2_2)*( DER4_0),
    [-2][0][ 1] = (-DER2_2)*( DER4_1),
    [-2][0][ 2] = (-DER2_2)*( DER4_2),
    [-2][0][ 3] = (-DER2_2)*( DER4_3),
        
    [-1][0][-3] = (-DER2_1)*(-DER4_3),
    [-1][0][-2] = (-DER2_1)*(-DER4_2),
    [-1][0][-1] = (-DER2_1)*(-DER4_1),
    [-1][0][ 0] = (-DER2_1)*( DER4_0),
    [-1][0][ 1] = (-DER2_1)*( DER4_1),
    [-1][0][ 2] = (-DER2_1)*( DER4_2),
    [-1][0][ 3] = (-DER2_1)*( DER4_3),
        
    [ 0][0][-3] = ( DER2_0)*(-DER4_3),
    [ 0][0][-2] = ( DER2_0)*(-DER4_2),
    [ 0][0][-1] = ( DER2_0)*(-DER4_1),
    [ 0][0][ 0] = ( DER2_0)*( DER4_0),
    [ 0][0][ 1] = ( DER2_0)*( DER4_1),
    [ 0][0][ 2] = ( DER2_0)*( DER4_2),
    [ 0][0][ 3] = ( DER2_0)*( DER4_3),
        
    [ 1][0][-3] = ( DER2_1)*(-DER4_3),
    [ 1][0][-2] = ( DER2_1)*(-DER4_2),
    [ 1][0][-1] = ( DER2_1)*(-DER4_1),
    [ 1][0][ 0] = ( DER2_1)*( DER4_0),
    [ 1][0][ 1] = ( DER2_1)*( DER4_1),
    [ 1][0][ 2] = ( DER2_1)*( DER4_2),
    [ 1][0][ 3] = ( DER2_1)*( DER4_3),
        
    [ 2][0][-3] = ( DER2_2)*(-DER4_3),
    [ 2][0][-2] = ( DER2_2)*(-DER4_2),
    [ 2][0][-1] = ( DER2_2)*(-DER4_1),
    [ 2][0][ 0] = ( DER2_2)*( DER4_0),
    [ 2][0][ 1] = ( DER2_2)*( DER4_1),
    [ 2][0][ 2] = ( DER2_2)*( DER4_2),
    [ 2][0][ 3] = ( DER2_2)*( DER4_3),
        
    [ 3][0][-3] = ( DER2_3)*(-DER4_3),
    [ 3][0][-2] = ( DER2_3)*(-DER4_2),
    [ 3][0][-1] = ( DER2_3)*(-DER4_1),
    [ 3][0][ 0] = ( DER2_3)*( DER4_0),
    [ 3][0][ 1] = ( DER2_3)*( DER4_1),
    [ 3][0][ 2] = ( DER2_3)*( DER4_2),
    [ 3][0][ 3] = ( DER2_3)*( DER4_3)
}

Stencil der4z2x_stencil {
    [-3][0][-3] = (-DER4_3)*(-DER2_3),
    [-3][0][-2] = (-DER4_3)*(-DER2_2),
    [-3][0][-1] = (-DER4_3)*(-DER2_1),
    [-3][0][ 0] = (-DER4_3)*( DER2_0),
    [-3][0][ 1] = (-DER4_3)*( DER2_1),
    [-3][0][ 2] = (-DER4_3)*( DER2_2),
    [-3][0][ 3] = (-DER4_3)*( DER2_3),
        
    [-2][0][-3] = (-DER4_2)*(-DER2_3),
    [-2][0][-2] = (-DER4_2)*(-DER2_2),
    [-2][0][-1] = (-DER4_2)*(-DER2_1),
    [-2][0][ 0] = (-DER4_2)*( DER2_0),
    [-2][0][ 1] = (-DER4_2)*( DER2_1),
    [-2][0][ 2] = (-DER4_2)*( DER2_2),
    [-2][0][ 3] = (-DER4_2)*( DER2_3),
        
    [-1][0][-3] = (-DER4_1)*(-DER2_3),
    [-1][0][-2] = (-DER4_1)*(-DER2_2),
    [-1][0][-1] = (-DER4_1)*(-DER2_1),
    [-1][0][ 0] = (-DER4_1)*( DER2_0),
    [-1][0][ 1] = (-DER4_1)*( DER2_1),
    [-1][0][ 2] = (-DER4_1)*( DER2_2),
    [-1][0][ 3] = (-DER4_1)*( DER2_3),
        
    [ 0][0][-3] = ( DER4_0)*(-DER2_3),
    [ 0][0][-2] = ( DER4_0)*(-DER2_2),
    [ 0][0][-1] = ( DER4_0)*(-DER2_1),
    [ 0][0][ 0] = ( DER4_0)*( DER2_0),
    [ 0][0][ 1] = ( DER4_0)*( DER2_1),
    [ 0][0][ 2] = ( DER4_0)*( DER2_2),
    [ 0][0][ 3] = ( DER4_0)*( DER2_3),
        
    [ 1][0][-3] = ( DER4_1)*(-DER2_3),
    [ 1][0][-2] = ( DER4_1)*(-DER2_2),
    [ 1][0][-1] = ( DER4_1)*(-DER2_1),
    [ 1][0][ 0] = ( DER4_1)*( DER2_0),
    [ 1][0][ 1] = ( DER4_1)*( DER2_1),
    [ 1][0][ 2] = ( DER4_1)*( DER2_2),
    [ 1][0][ 3] = ( DER4_1)*( DER2_3),
        
    [ 2][0][-3] = ( DER4_2)*(-DER2_3),
    [ 2][0][-2] = ( DER4_2)*(-DER2_2),
    [ 2][0][-1] = ( DER4_2)*(-DER2_1),
    [ 2][0][ 0] = ( DER4_2)*( DER2_0),
    [ 2][0][ 1] = ( DER4_2)*( DER2_1),
    [ 2][0][ 2] = ( DER4_2)*( DER2_2),
    [ 2][0][ 3] = ( DER4_2)*( DER2_3),
        
    [ 3][0][-3] = ( DER4_3)*(-DER2_3),
    [ 3][0][-2] = ( DER4_3)*(-DER2_2),
    [ 3][0][-1] = ( DER4_3)*(-DER2_1),
    [ 3][0][ 0] = ( DER4_3)*( DER2_0),
    [ 3][0][ 1] = ( DER4_3)*( DER2_1),
    [ 3][0][ 2] = ( DER4_3)*( DER2_2),
    [ 3][0][ 3] = ( DER4_3)*( DER2_3)
}

Stencil der4z2y_stencil {
    [-3][-3][0] = (-DER4_3)*(-DER2_3),
    [-3][-2][0] = (-DER4_3)*(-DER2_2),
    [-3][-1][0] = (-DER4_3)*(-DER2_1),
    [-3][ 0][0] = (-DER4_3)*( DER2_0),
    [-3][ 1][0] = (-DER4_3)*( DER2_1),
    [-3][ 2][0] = (-DER4_3)*( DER2_2),
    [-3][ 3][0] = (-DER4_3)*( DER2_3),
            
    [-2][-3][0] = (-DER4_2)*(-DER2_3),
    [-2][-2][0] = (-DER4_2)*(-DER2_2),
    [-2][-1][0] = (-DER4_2)*(-DER2_1),
    [-2][ 0][0] = (-DER4_2)*( DER2_0),
    [-2][ 1][0] = (-DER4_2)*( DER2_1),
    [-2][ 2][0] = (-DER4_2)*( DER2_2),
    [-2][ 3][0] = (-DER4_2)*( DER2_3),
            
    [-1][-3][0] = (-DER4_1)*(-DER2_3),
    [-1][-2][0] = (-DER4_1)*(-DER2_2),
    [-1][-1][0] = (-DER4_1)*(-DER2_1),
    [-1][ 0][0] = (-DER4_1)*( DER2_0),
    [-1][ 1][0] = (-DER4_1)*( DER2_1),
    [-1][ 2][0] = (-DER4_1)*( DER2_2),
    [-1][ 3][0] = (-DER4_1)*( DER2_3),
            
    [ 0][-3][0] = ( DER4_0)*(-DER2_3),
    [ 0][-2][0] = ( DER4_0)*(-DER2_2),
    [ 0][-1][0] = ( DER4_0)*(-DER2_1),
    [ 0][ 0][0] = ( DER4_0)*( DER2_0),
    [ 0][ 1][0] = ( DER4_0)*( DER2_1),
    [ 0][ 2][0] = ( DER4_0)*( DER2_2),
    [ 0][ 3][0] = ( DER4_0)*( DER2_3),
            
    [ 1][-3][0] = ( DER4_1)*(-DER2_3),
    [ 1][-2][0] = ( DER4_1)*(-DER2_2),
    [ 1][-1][0] = ( DER4_1)*(-DER2_1),
    [ 1][ 0][0] = ( DER4_1)*( DER2_0),
    [ 1][ 1][0] = ( DER4_1)*( DER2_1),
    [ 1][ 2][0] = ( DER4_1)*( DER2_2),
    [ 1][ 3][0] = ( DER4_1)*( DER2_3),
            
    [ 2][-3][0] = ( DER4_2)*(-DER2_3),
    [ 2][-2][0] = ( DER4_2)*(-DER2_2),
    [ 2][-1][0] = ( DER4_2)*(-DER2_1),
    [ 2][ 0][0] = ( DER4_2)*( DER2_0),
    [ 2][ 1][0] = ( DER4_2)*( DER2_1),
    [ 2][ 2][0] = ( DER4_2)*( DER2_2),
    [ 2][ 3][0] = ( DER4_2)*( DER2_3),
            
    [ 3][-3][0] = ( DER4_3)*(-DER2_3),
    [ 3][-2][0] = ( DER4_3)*(-DER2_2),
    [ 3][-1][0] = ( DER4_3)*(-DER2_1),
    [ 3][ 0][0] = ( DER4_3)*( DER2_0),
    [ 3][ 1][0] = ( DER4_3)*( DER2_1),
    [ 3][ 2][0] = ( DER4_3)*( DER2_2),
    [ 3][ 3][0] = ( DER4_3)*( DER2_3)
}

Stencil der4y2z_stencil {
    [-3][-3][0] = (-DER2_3)*(-DER4_3),
    [-3][-2][0] = (-DER2_3)*(-DER4_2),
    [-3][-1][0] = (-DER2_3)*(-DER4_1),
    [-3][ 0][0] = (-DER2_3)*( DER4_0),
    [-3][ 1][0] = (-DER2_3)*( DER4_1),
    [-3][ 2][0] = (-DER2_3)*( DER4_2),
    [-3][ 3][0] = (-DER2_3)*( DER4_3),
            
    [-2][-3][0] = (-DER2_2)*(-DER4_3),
    [-2][-2][0] = (-DER2_2)*(-DER4_2),
    [-2][-1][0] = (-DER2_2)*(-DER4_1),
    [-2][ 0][0] = (-DER2_2)*( DER4_0),
    [-2][ 1][0] = (-DER2_2)*( DER4_1),
    [-2][ 2][0] = (-DER2_2)*( DER4_2),
    [-2][ 3][0] = (-DER2_2)*( DER4_3),
            
    [-1][-3][0] = (-DER2_1)*(-DER4_3),
    [-1][-2][0] = (-DER2_1)*(-DER4_2),
    [-1][-1][0] = (-DER2_1)*(-DER4_1),
    [-1][ 0][0] = (-DER2_1)*( DER4_0),
    [-1][ 1][0] = (-DER2_1)*( DER4_1),
    [-1][ 2][0] = (-DER2_1)*( DER4_2),
    [-1][ 3][0] = (-DER2_1)*( DER4_3),
            
    [ 0][-3][0] = ( DER2_0)*(-DER4_3),
    [ 0][-2][0] = ( DER2_0)*(-DER4_2),
    [ 0][-1][0] = ( DER2_0)*(-DER4_1),
    [ 0][ 0][0] = ( DER2_0)*( DER4_0),
    [ 0][ 1][0] = ( DER2_0)*( DER4_1),
    [ 0][ 2][0] = ( DER2_0)*( DER4_2),
    [ 0][ 3][0] = ( DER2_0)*( DER4_3),
            
    [ 1][-3][0] = ( DER2_1)*(-DER4_3),
    [ 1][-2][0] = ( DER2_1)*(-DER4_2),
    [ 1][-1][0] = ( DER2_1)*(-DER4_1),
    [ 1][ 0][0] = ( DER2_1)*( DER4_0),
    [ 1][ 1][0] = ( DER2_1)*( DER4_1),
    [ 1][ 2][0] = ( DER2_1)*( DER4_2),
    [ 1][ 3][0] = ( DER2_1)*( DER4_3),
            
    [ 2][-3][0] = ( DER2_2)*(-DER4_3),
    [ 2][-2][0] = ( DER2_2)*(-DER4_2),
    [ 2][-1][0] = ( DER2_2)*(-DER4_1),
    [ 2][ 0][0] = ( DER2_2)*( DER4_0),
    [ 2][ 1][0] = ( DER2_2)*( DER4_1),
    [ 2][ 2][0] = ( DER2_2)*( DER4_2),
    [ 2][ 3][0] = ( DER2_2)*( DER4_3),
            
    [ 3][-3][0] = ( DER2_3)*(-DER4_3),
    [ 3][-2][0] = ( DER2_3)*(-DER4_2),
    [ 3][-1][0] = ( DER2_3)*(-DER4_1),
    [ 3][ 0][0] = ( DER2_3)*( DER4_0),
    [ 3][ 1][0] = ( DER2_3)*( DER4_1),
    [ 3][ 2][0] = ( DER2_3)*( DER4_2),
    [ 3][ 3][0] = ( DER2_3)*( DER4_3)
}

Stencil der5x_stencil {
    [0][0][-3] = -AC_inv_ds_5.x * DER5_3,
    [0][0][-2] = -AC_inv_ds_5.x * DER5_2,
    [0][0][-1] = -AC_inv_ds_5.x * DER5_1,
    [0][0][1]  = AC_inv_ds_5.x * DER5_1,
    [0][0][2]  = AC_inv_ds_5.x * DER5_2,
    [0][0][3]  = AC_inv_ds_5.x * DER5_3
}

Stencil der5y_stencil {
    [0][-3][0] = -AC_inv_ds_5.y * DER5_3,
    [0][-2][0] = -AC_inv_ds_5.y * DER5_2,
    [0][-1][0] = -AC_inv_ds_5.y * DER5_1,
    [0][1][0]  = AC_inv_ds_5.y * DER5_1,
    [0][2][0]  = AC_inv_ds_5.y * DER5_2,
    [0][3][0]  = AC_inv_ds_5.y * DER5_3
}

Stencil der5z_stencil {
    [-3][0][0] = -AC_inv_ds_5.z * DER5_3,
    [-2][0][0] = -AC_inv_ds_5.z * DER5_2,
    [-1][0][0] = -AC_inv_ds_5.z * DER5_1,
    [1][0][0]  = AC_inv_ds_5.z * DER5_1,
    [2][0][0]  = AC_inv_ds_5.z * DER5_2,
    [3][0][0]  = AC_inv_ds_5.z * DER5_3
}

Stencil der5z1y_stencil {
[1][1][0] =  DER5_1*DER1_1,
[1][-1][0] =  -DER5_1*DER1_1,
[1][2][0] =  DER5_1*DER1_2,
[1][-2][0] =  -DER5_1*DER1_2,
[1][3][0] =  DER5_1*DER1_3,
[1][-3][0] =  -DER5_1*DER1_3,
[-1][1][0] =  -DER5_1*DER1_1,
[-1][-1][0] =  DER5_1*DER1_1,
[-1][2][0] =  -DER5_1*DER1_2,
[-1][-2][0] =  DER5_1*DER1_2,
[-1][3][0] =  -DER5_1*DER1_3,
[-1][-3][0] =  DER5_1*DER1_3,
[2][1][0] =  DER5_2*DER1_1,
[2][-1][0] =  -DER5_2*DER1_1,
[2][2][0] =  DER5_2*DER1_2,
[2][-2][0] =  -DER5_2*DER1_2,
[2][3][0] =  DER5_2*DER1_3,
[2][-3][0] =  -DER5_2*DER1_3,
[-2][1][0] =  -DER5_2*DER1_1,
[-2][-1][0] =  DER5_2*DER1_1,
[-2][2][0] =  -DER5_2*DER1_2,
[-2][-2][0] =  DER5_2*DER1_2,
[-2][3][0] =  -DER5_2*DER1_3,
[-2][-3][0] =  DER5_2*DER1_3,
[3][1][0] =  DER5_3*DER1_1,
[3][-1][0] =  -DER5_3*DER1_1,
[3][2][0] =  DER5_3*DER1_2,
[3][-2][0] =  -DER5_3*DER1_2,
[3][3][0] =  DER5_3*DER1_3,
[3][-3][0] =  -DER5_3*DER1_3,
[-3][1][0] =  -DER5_3*DER1_1,
[-3][-1][0] =  DER5_3*DER1_1,
[-3][2][0] =  -DER5_3*DER1_2,
[-3][-2][0] =  DER5_3*DER1_2,
[-3][3][0] =  -DER5_3*DER1_3,
[-3][-3][0] =  DER5_3*DER1_3,
}
Stencil der5z1x_stencil {
[1][0][1] =  DER5_1*DER1_1,
[1][0][-1] =  -DER5_1*DER1_1,
[1][0][2] =  DER5_1*DER1_2,
[1][0][-2] =  -DER5_1*DER1_2,
[1][0][3] =  DER5_1*DER1_3,
[1][0][-3] =  -DER5_1*DER1_3,
[-1][0][1] =  -DER5_1*DER1_1,
[-1][0][-1] =  DER5_1*DER1_1,
[-1][0][2] =  -DER5_1*DER1_2,
[-1][0][-2] =  DER5_1*DER1_2,
[-1][0][3] =  -DER5_1*DER1_3,
[-1][0][-3] =  DER5_1*DER1_3,
[2][0][1] =  DER5_2*DER1_1,
[2][0][-1] =  -DER5_2*DER1_1,
[2][0][2] =  DER5_2*DER1_2,
[2][0][-2] =  -DER5_2*DER1_2,
[2][0][3] =  DER5_2*DER1_3,
[2][0][-3] =  -DER5_2*DER1_3,
[-2][0][1] =  -DER5_2*DER1_1,
[-2][0][-1] =  DER5_2*DER1_1,
[-2][0][2] =  -DER5_2*DER1_2,
[-2][0][-2] =  DER5_2*DER1_2,
[-2][0][3] =  -DER5_2*DER1_3,
[-2][0][-3] =  DER5_2*DER1_3,
[3][0][1] =  DER5_3*DER1_1,
[3][0][-1] =  -DER5_3*DER1_1,
[3][0][2] =  DER5_3*DER1_2,
[3][0][-2] =  -DER5_3*DER1_2,
[3][0][3] =  DER5_3*DER1_3,
[3][0][-3] =  -DER5_3*DER1_3,
[-3][0][1] =  -DER5_3*DER1_1,
[-3][0][-1] =  DER5_3*DER1_1,
[-3][0][2] =  -DER5_3*DER1_2,
[-3][0][-2] =  DER5_3*DER1_2,
[-3][0][3] =  -DER5_3*DER1_3,
[-3][0][-3] =  DER5_3*DER1_3,
}

Stencil der5y1z_stencil {
[1][1][0] =  DER5_1*DER1_1,
[-1][1][0] =  -DER5_1*DER1_1,
[2][1][0] =  DER5_1*DER1_2,
[-2][1][0] =  -DER5_1*DER1_2,
[3][1][0] =  DER5_1*DER1_3,
[-3][1][0] =  -DER5_1*DER1_3,
[1][-1][0] =  -DER5_1*DER1_1,
[-1][-1][0] =  DER5_1*DER1_1,
[2][-1][0] =  -DER5_1*DER1_2,
[-2][-1][0] =  DER5_1*DER1_2,
[3][-1][0] =  -DER5_1*DER1_3,
[-3][-1][0] =  DER5_1*DER1_3,
[1][2][0] =  DER5_2*DER1_1,
[-1][2][0] =  -DER5_2*DER1_1,
[2][2][0] =  DER5_2*DER1_2,
[-2][2][0] =  -DER5_2*DER1_2,
[3][2][0] =  DER5_2*DER1_3,
[-3][2][0] =  -DER5_2*DER1_3,
[1][-2][0] =  -DER5_2*DER1_1,
[-1][-2][0] =  DER5_2*DER1_1,
[2][-2][0] =  -DER5_2*DER1_2,
[-2][-2][0] =  DER5_2*DER1_2,
[3][-2][0] =  -DER5_2*DER1_3,
[-3][-2][0] =  DER5_2*DER1_3,
[1][3][0] =  DER5_3*DER1_1,
[-1][3][0] =  -DER5_3*DER1_1,
[2][3][0] =  DER5_3*DER1_2,
[-2][3][0] =  -DER5_3*DER1_2,
[3][3][0] =  DER5_3*DER1_3,
[-3][3][0] =  -DER5_3*DER1_3,
[1][-3][0] =  -DER5_3*DER1_1,
[-1][-3][0] =  DER5_3*DER1_1,
[2][-3][0] =  -DER5_3*DER1_2,
[-2][-3][0] =  DER5_3*DER1_2,
[3][-3][0] =  -DER5_3*DER1_3,
[-3][-3][0] =  DER5_3*DER1_3,
}

Stencil der5y1x_stencil {
[0][1][1] =  DER5_1*DER1_1,
[0][1][-1] =  -DER5_1*DER1_1,
[0][1][2] =  DER5_1*DER1_2,
[0][1][-2] =  -DER5_1*DER1_2,
[0][1][3] =  DER5_1*DER1_3,
[0][1][-3] =  -DER5_1*DER1_3,
[0][-1][1] =  -DER5_1*DER1_1,
[0][-1][-1] =  DER5_1*DER1_1,
[0][-1][2] =  -DER5_1*DER1_2,
[0][-1][-2] =  DER5_1*DER1_2,
[0][-1][3] =  -DER5_1*DER1_3,
[0][-1][-3] =  DER5_1*DER1_3,
[0][2][1] =  DER5_2*DER1_1,
[0][2][-1] =  -DER5_2*DER1_1,
[0][2][2] =  DER5_2*DER1_2,
[0][2][-2] =  -DER5_2*DER1_2,
[0][2][3] =  DER5_2*DER1_3,
[0][2][-3] =  -DER5_2*DER1_3,
[0][-2][1] =  -DER5_2*DER1_1,
[0][-2][-1] =  DER5_2*DER1_1,
[0][-2][2] =  -DER5_2*DER1_2,
[0][-2][-2] =  DER5_2*DER1_2,
[0][-2][3] =  -DER5_2*DER1_3,
[0][-2][-3] =  DER5_2*DER1_3,
[0][3][1] =  DER5_3*DER1_1,
[0][3][-1] =  -DER5_3*DER1_1,
[0][3][2] =  DER5_3*DER1_2,
[0][3][-2] =  -DER5_3*DER1_2,
[0][3][3] =  DER5_3*DER1_3,
[0][3][-3] =  -DER5_3*DER1_3,
[0][-3][1] =  -DER5_3*DER1_1,
[0][-3][-1] =  DER5_3*DER1_1,
[0][-3][2] =  -DER5_3*DER1_2,
[0][-3][-2] =  DER5_3*DER1_2,
[0][-3][3] =  -DER5_3*DER1_3,
[0][-3][-3] =  DER5_3*DER1_3,
}

Stencil der5x1z_stencil {
[1][0][1] =  DER5_1*DER1_1,
[-1][0][1] =  -DER5_1*DER1_1,
[2][0][1] =  DER5_1*DER1_2,
[-2][0][1] =  -DER5_1*DER1_2,
[3][0][1] =  DER5_1*DER1_3,
[-3][0][1] =  -DER5_1*DER1_3,
[1][0][-1] =  -DER5_1*DER1_1,
[-1][0][-1] =  DER5_1*DER1_1,
[2][0][-1] =  -DER5_1*DER1_2,
[-2][0][-1] =  DER5_1*DER1_2,
[3][0][-1] =  -DER5_1*DER1_3,
[-3][0][-1] =  DER5_1*DER1_3,
[1][0][2] =  DER5_2*DER1_1,
[-1][0][2] =  -DER5_2*DER1_1,
[2][0][2] =  DER5_2*DER1_2,
[-2][0][2] =  -DER5_2*DER1_2,
[3][0][2] =  DER5_2*DER1_3,
[-3][0][2] =  -DER5_2*DER1_3,
[1][0][-2] =  -DER5_2*DER1_1,
[-1][0][-2] =  DER5_2*DER1_1,
[2][0][-2] =  -DER5_2*DER1_2,
[-2][0][-2] =  DER5_2*DER1_2,
[3][0][-2] =  -DER5_2*DER1_3,
[-3][0][-2] =  DER5_2*DER1_3,
[1][0][3] =  DER5_3*DER1_1,
[-1][0][3] =  -DER5_3*DER1_1,
[2][0][3] =  DER5_3*DER1_2,
[-2][0][3] =  -DER5_3*DER1_2,
[3][0][3] =  DER5_3*DER1_3,
[-3][0][3] =  -DER5_3*DER1_3,
[1][0][-3] =  -DER5_3*DER1_1,
[-1][0][-3] =  DER5_3*DER1_1,
[2][0][-3] =  -DER5_3*DER1_2,
[-2][0][-3] =  DER5_3*DER1_2,
[3][0][-3] =  -DER5_3*DER1_3,
[-3][0][-3] =  DER5_3*DER1_3,
}

Stencil der5x1y_stencil {
[0][1][1] =  DER5_1*DER1_1,
[0][-1][1] =  -DER5_1*DER1_1,
[0][2][1] =  DER5_1*DER1_2,
[0][-2][1] =  -DER5_1*DER1_2,
[0][3][1] =  DER5_1*DER1_3,
[0][-3][1] =  -DER5_1*DER1_3,
[0][1][-1] =  -DER5_1*DER1_1,
[0][-1][-1] =  DER5_1*DER1_1,
[0][2][-1] =  -DER5_1*DER1_2,
[0][-2][-1] =  DER5_1*DER1_2,
[0][3][-1] =  -DER5_1*DER1_3,
[0][-3][-1] =  DER5_1*DER1_3,
[0][1][2] =  DER5_2*DER1_1,
[0][-1][2] =  -DER5_2*DER1_1,
[0][2][2] =  DER5_2*DER1_2,
[0][-2][2] =  -DER5_2*DER1_2,
[0][3][2] =  DER5_2*DER1_3,
[0][-3][2] =  -DER5_2*DER1_3,
[0][1][-2] =  -DER5_2*DER1_1,
[0][-1][-2] =  DER5_2*DER1_1,
[0][2][-2] =  -DER5_2*DER1_2,
[0][-2][-2] =  DER5_2*DER1_2,
[0][3][-2] =  -DER5_2*DER1_3,
[0][-3][-2] =  DER5_2*DER1_3,
[0][1][3] =  DER5_3*DER1_1,
[0][-1][3] =  -DER5_3*DER1_1,
[0][2][3] =  DER5_3*DER1_2,
[0][-2][3] =  -DER5_3*DER1_2,
[0][3][3] =  DER5_3*DER1_3,
[0][-3][3] =  -DER5_3*DER1_3,
[0][1][-3] =  -DER5_3*DER1_1,
[0][-1][-3] =  DER5_3*DER1_1,
[0][2][-3] =  -DER5_3*DER1_2,
[0][-2][-3] =  DER5_3*DER1_2,
[0][3][-3] =  -DER5_3*DER1_3,
[0][-3][-3] =  DER5_3*DER1_3,
}

Stencil der6x_stencil {
    [0][0][-3] = DER6_3,
    [0][0][-2] = DER6_2,
    [0][0][-1] = DER6_1,
    [0][0][0]  = DER6_0,
    [0][0][1]  = DER6_1,
    [0][0][2]  = DER6_2,
    [0][0][3]  = DER6_3
}

ExpSum Stencil der6x_exp_stencil {
    [0][0][-3] = DER6_3,
    [0][0][-2] = DER6_2,
    [0][0][-1] = DER6_1,
    [0][0][0]  = DER6_0,
    [0][0][1]  = DER6_1,
    [0][0][2]  = DER6_2,
    [0][0][3]  = DER6_3
}

Stencil der6y_stencil {
    [0][-3][0] = DER6_3,
    [0][-2][0] = DER6_2,
    [0][-1][0] = DER6_1,
    [0][0][0]  = DER6_0,
    [0][1][0]  = DER6_1,
    [0][2][0]  = DER6_2,
    [0][3][0]  = DER6_3
}

ExpSum Stencil der6y_exp_stencil {
    [0][-3][0] = DER6_3,
    [0][-2][0] = DER6_2,
    [0][-1][0] = DER6_1,
    [0][0][0]  = DER6_0,
    [0][1][0]  = DER6_1,
    [0][2][0]  = DER6_2,
    [0][3][0]  = DER6_3
}

Stencil der6z_stencil {
    [-3][0][0] = DER6_3,
    [-2][0][0] = DER6_2,
    [-1][0][0] = DER6_1,
    [0][0][0]  = DER6_0,
    [1][0][0]  = DER6_1,
    [2][0][0]  = DER6_2,
    [3][0][0]  = DER6_3
}

ExpSum Stencil der6z_exp_stencil {
    [-3][0][0] = DER6_3,
    [-2][0][0] = DER6_2,
    [-1][0][0] = DER6_1,
    [0][0][0]  = DER6_0,
    [1][0][0]  = DER6_1,
    [2][0][0]  = DER6_2,
    [3][0][0]  = DER6_3
}

#define DER_UPWD_3 (+2.0/6.0)
#define DER_UPWD_2 (-9.0/6.0)
#define DER_UPWD_1 (+18.0/6.0)
#define DER_UPWD_0 (+18.0/6.0)

Stencil derx_upwind_left
{
    [0][0][-3] = -DER_UPWD_3,
    [0][0][-2] = -DER_UPWD_2,
    [0][0][-1] = -DER_UPWD_1,
    [0][0][ 0] = -DER_UPWD_0 
}

Stencil derx_upwind_right
{
    [0][0][ 3] = +DER_UPWD_3,
    [0][0][ 2] = +DER_UPWD_2,
    [0][0][ 1] = +DER_UPWD_1,
    [0][0][ 0] = +DER_UPWD_0 
}

Stencil dery_upwind_down
{
    [0][-3][0] = -DER_UPWD_3,
    [0][-2][0] = -DER_UPWD_2,
    [0][-1][0] = -DER_UPWD_1,
    [0][ 0][0] = -DER_UPWD_0 
}

Stencil dery_upwind_up
{
    [0][ 3][0] = +DER_UPWD_3,
    [0][ 2][0] = +DER_UPWD_2,
    [0][ 1][0] = +DER_UPWD_1,
    [0][ 0][0] = +DER_UPWD_0 
}

Stencil derz_upwind_back
{
    [-3][0][0] = -DER_UPWD_3,
    [-2][0][0] = -DER_UPWD_2,
    [-1][0][0] = -DER_UPWD_1,
    [ 0][0][0] = -DER_UPWD_0 
}

Stencil derz_upwind_front
{
    [ 3][0][0] = +DER_UPWD_3,
    [ 2][0][0] = +DER_UPWD_2,
    [ 1][0][0] = +DER_UPWD_1,
    [ 0][0][0] = +DER_UPWD_0 
}

#endif
#endif
#endif
#endif
#endif
#endif

/*
 Hooks for z stencils on a grid coarsened in z (Pencil Code's grid coarsening near
 the poles in spherical coordinates). A client defines before including this file:
   AC_COARSE_Z_POINT   bool expression: the current vertex is a point of a coarsened row
   AC_COARSE_Z_IDX(k)  z index of the k-th (k=-NGHOST..NGHOST) neighbor in z of the current vertex
   AC_COARSE_Z_FAC     dz/dz_coarse (=1/coarsening factor) at the current vertex
 The coarse stencils are 6th-order, 12th-order for STENCIL_ORDER 12 (2nd-order for the _2nd variants),
 as on the CPU.
*/
#ifndef AC_COARSE_Z_POINT
#define AC_COARSE_Z_POINT (false)
#define AC_COARSE_Z_IDX(k) (vertexIdx.z+(k))
#define AC_COARSE_Z_FAC (1.0)
#endif
//The index is computed separately: nested array accesses in a field index are not allowed
coarse_z_val(Field f, int k)
{
	const int coarse_iz = AC_COARSE_Z_IDX(k)
	return f[vertexIdx.x][vertexIdx.y][coarse_iz]
}
#define AC_COARSE_Z_VAL(f,k) coarse_z_val(f,k)

#if defined(STENCIL_ORDER) && STENCIL_ORDER == 12
coarse_derz_stencil(Field f)
{
	return (1./27720.)*( 23760.*(AC_COARSE_Z_VAL(f,1)-AC_COARSE_Z_VAL(f,-1))
	                    - 7425.*(AC_COARSE_Z_VAL(f,2)-AC_COARSE_Z_VAL(f,-2))
	                    + 2200.*(AC_COARSE_Z_VAL(f,3)-AC_COARSE_Z_VAL(f,-3))
	                    -  495.*(AC_COARSE_Z_VAL(f,4)-AC_COARSE_Z_VAL(f,-4))
	                    +   72.*(AC_COARSE_Z_VAL(f,5)-AC_COARSE_Z_VAL(f,-5))
	                    -    5.*(AC_COARSE_Z_VAL(f,6)-AC_COARSE_Z_VAL(f,-6)))
}
#else
coarse_derz_stencil(Field f)
{
	return (1./60.)*(  45.*(AC_COARSE_Z_VAL(f,1)-AC_COARSE_Z_VAL(f,-1))
	                 -  9.*(AC_COARSE_Z_VAL(f,2)-AC_COARSE_Z_VAL(f,-2))
	                 +     (AC_COARSE_Z_VAL(f,3)-AC_COARSE_Z_VAL(f,-3)))
}
#endif
coarse_derz_2nd_stencil(Field f)
{
	return 0.5*(AC_COARSE_Z_VAL(f,1)-AC_COARSE_Z_VAL(f,-1))
}
#if defined(STENCIL_ORDER) && STENCIL_ORDER == 12
coarse_derzz_neighbours_stencil(Field f)
{
	return (1./831600.)*( 1425600.*(AC_COARSE_Z_VAL(f,1)+AC_COARSE_Z_VAL(f,-1))
	                     - 222750.*(AC_COARSE_Z_VAL(f,2)+AC_COARSE_Z_VAL(f,-2))
	                     +  44000.*(AC_COARSE_Z_VAL(f,3)+AC_COARSE_Z_VAL(f,-3))
	                     -   7425.*(AC_COARSE_Z_VAL(f,4)+AC_COARSE_Z_VAL(f,-4))
	                     +    864.*(AC_COARSE_Z_VAL(f,5)+AC_COARSE_Z_VAL(f,-5))
	                     -     50.*(AC_COARSE_Z_VAL(f,6)+AC_COARSE_Z_VAL(f,-6)))
}
coarse_derzz_stencil(Field f)
{
	return coarse_derzz_neighbours_stencil(f) - (2480478./831600.)*AC_COARSE_Z_VAL(f,0)
}
#else
coarse_derzz_neighbours_stencil(Field f)
{
	return (1./180.)*( 270.*(AC_COARSE_Z_VAL(f,1)+AC_COARSE_Z_VAL(f,-1))
	                  - 27.*(AC_COARSE_Z_VAL(f,2)+AC_COARSE_Z_VAL(f,-2))
	                  +  2.*(AC_COARSE_Z_VAL(f,3)+AC_COARSE_Z_VAL(f,-3)))
}
coarse_derzz_stencil(Field f)
{
	return coarse_derzz_neighbours_stencil(f) - (490./180.)*AC_COARSE_Z_VAL(f,0)
}
#endif
coarse_derzz_2nd_neighbours_stencil(Field f)
{
	return AC_COARSE_Z_VAL(f,1)+AC_COARSE_Z_VAL(f,-1)
}
coarse_derzz_2nd_stencil(Field f)
{
	return coarse_derzz_2nd_neighbours_stencil(f) - 2.*AC_COARSE_Z_VAL(f,0)
}
coarse_der6z_stencil(Field f)
{
	return  -20.*AC_COARSE_Z_VAL(f,0)
	        +15.*(AC_COARSE_Z_VAL(f,1)+AC_COARSE_Z_VAL(f,-1))
	        - 6.*(AC_COARSE_Z_VAL(f,2)+AC_COARSE_Z_VAL(f,-2))
	        +    (AC_COARSE_Z_VAL(f,3)+AC_COARSE_Z_VAL(f,-3))
}

/*
 Mixed derivatives on the coarsened grid (as derij in Pencil Code's deriv.f90, deriv_12th.f90).
 A client may define in addition:
   AC_COARSE_Z_CROSS_ROW  bool expression: the current row is coarsened or within NGHOST rows of a coarsened
                          one; then deryz uses the z indices AC_COARSE_Z_IDX(k) of the current row also in
                          the rows y+-j, which hence have to be valid there (for non-coarsened rows the plain
                          z neighbors). The values at these indices in the rows y+-j have to be those at the
                          z positions of the current row's (coarse-)grid points, which holds if the indices
                          refer to the interior (e.g. periodically remapped for a single process in z).
 derxz at the coarse-grid points uses the coarse z stencil of the current row. The coarse variants exist
 for STENCIL_ORDER 6 and 12: in the coarsened rows the product of first-derivative stencils, in the
 neighboring rows the bidiagonal or the product scheme (AC_bidiagonal_derij).
*/
#ifndef AC_COARSE_Z_CROSS_ROW
#define AC_COARSE_Z_CROSS_ROW (false)
#endif
#if defined(STENCIL_ORDER) && (STENCIL_ORDER == 6 || STENCIL_ORDER == 12)
#define AC_HAS_COARSE_CROSS (true)
#if STENCIL_ORDER == 12
const real coarse_cross_d1 = [ 23760.0/27720.0, -7425.0/27720.0, 2200.0/27720.0, -495.0/27720.0, 72.0/27720.0, -5.0/27720.0 ]
const real coarse_cross_bd = [ 0.25*1425600.0/831600.0, -0.25*222750.0/831600.0, 0.25*44000.0/831600.0,
                               -0.25*7425.0/831600.0, 0.25*864.0/831600.0, -0.25*50.0/831600.0 ]
#else
const real coarse_cross_d1 = [ 45.0/60.0, -9.0/60.0, 1.0/60.0 ]
const real coarse_cross_bd = [ 270.0/720.0, -27.0/720.0, 2.0/720.0 ]
#endif
//The index is computed separately: nested array accesses in a field index are not allowed
coarse_yz_val(Field f, int j, int k)
{
	const int coarse_iz = AC_COARSE_Z_IDX(k)
	return f[vertexIdx.x][vertexIdx.y+j][coarse_iz]
}
coarse_xz_val(Field f, int i, int k)
{
	const int coarse_iz = AC_COARSE_Z_IDX(k)
	return f[vertexIdx.x+i][vertexIdx.y][coarse_iz]
}
coarse_deryz_stencil(Field f)
{
	res = 0.0
	if (AC_COARSE_Z_POINT || !AC_bidiagonal_derij)
	{
		for j in 1:NGHOST+1
		{
			for k in 1:NGHOST+1
			{
				res += coarse_cross_d1[j-1]*coarse_cross_d1[k-1]
				       *( coarse_yz_val(f, j, k) - coarse_yz_val(f,-j, k)
				         -coarse_yz_val(f, j,-k) + coarse_yz_val(f,-j,-k))
			}
		}
	}
	else
	{
		for k in 1:NGHOST+1
		{
			res += coarse_cross_bd[k-1]
			       *( coarse_yz_val(f, k, k) - coarse_yz_val(f,-k, k)
			         +coarse_yz_val(f,-k,-k) - coarse_yz_val(f, k,-k))
		}
	}
	return res
}
coarse_derxz_stencil(Field f)
{
	res = 0.0
	for i in 1:NGHOST+1
	{
		for k in 1:NGHOST+1
		{
			res += coarse_cross_d1[i-1]*coarse_cross_d1[k-1]
			       *( coarse_xz_val(f, i, k) - coarse_xz_val(f,-i, k)
			         -coarse_xz_val(f, i,-k) + coarse_xz_val(f,-i,-k))
		}
	}
	return res
}
#else
#define AC_HAS_COARSE_CROSS (false)
coarse_deryz_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"mixed derivatives on the coarsened grid only for STENCIL_ORDER 6 and 12\n");
	return 0.0
}
coarse_derxz_stencil(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"mixed derivatives on the coarsened grid only for STENCIL_ORDER 6 and 12\n");
	return 0.0
}
#endif

#define AC_GEN_DERX_WITH_EXTENSION(NAME,STENCIL_NAME,EXTENSION_NAME) \
	inline elemental NAME##EXTENSION_NAME(Field f) \
	{ \
        	if (AC_dimension_inactive.x) \
		{ \
			suppress_unused_warning(f) \
			return 0.0 \
		} \
		else \
		{ \
			real res = 0.0 \
			if (AC_nonequidistant_grid.x) \
			{ \
				res = STENCIL_NAME(f)*AC_INV_MAPPING_FUNC_DER_X##EXTENSION_NAME \
			} \
			else \
			{ \
				res= STENCIL_NAME(f)*AC_inv_ds.x \
			} \
			return res \
		} \
	} 

#define AC_GEN_DERX(NAME,STENCIL_NAME) \
	AC_GEN_DERX_WITH_EXTENSION(NAME,STENCIL_NAME,) \
	AC_GEN_DERX_WITH_EXTENSION(NAME,STENCIL_NAME,_extended) \

AC_GEN_DERX(derx,derx_stencil)
AC_GEN_DERX(derx_2nd,derx_2nd_stencil)
derx(Profile<X> prof)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(prof)
		return 0.0
	}
	else
	{
		real res = 0.0
		if (AC_nonequidistant_grid.x)
		{
			res = derx_stencil(prof)*AC_INV_MAPPING_FUNC_DER_X
		}
		else
		{
			res  = derx_stencil(prof)*AC_inv_ds.x
		}
		return res
	}
}


#define AC_GEN_DERY_WITH_EXTENSION(NAME,STENCIL_NAME,EXTENSION_NAME) \
	inline elemental NAME##EXTENSION_NAME(Field f) \
	{ \
        	if (AC_dimension_inactive.y) \
		{ \
			suppress_unused_warning(f) \
			return 0.0 \
		} \
		else {\
			coordinate_factor = 1.0 \
			if (AC_coordinate_system == AC_SPHERICAL_COORDINATES) \
			{ \
				coordinate_factor = AC_INV_R##EXTENSION_NAME \
			} \
			if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES) \
			{ \
				coordinate_factor = AC_INV_CYL_R##EXTENSION_NAME \
			} \
			grid_factor = 1.0 \
			if (AC_nonequidistant_grid.y) \
			{ \
				grid_factor = AC_INV_MAPPING_FUNC_DER_Y##EXTENSION_NAME \
			} \
			else \
			{ \
				grid_factor = AC_inv_ds.y \
			} \
			return STENCIL_NAME(f)*coordinate_factor*grid_factor \
		} \
	}

#define AC_GEN_DERY(NAME,STENCIL_NAME) \
	AC_GEN_DERY_WITH_EXTENSION(NAME,STENCIL_NAME,) \
	AC_GEN_DERY_WITH_EXTENSION(NAME,STENCIL_NAME,_extended)

AC_GEN_DERY(dery,dery_stencil)
AC_GEN_DERY(dery_2nd,dery_2nd_stencil)

dery(Profile<Y> prof)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(prof)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_R
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_CYL_R
		}
		grid_factor = 1.0
		if (AC_nonequidistant_grid.y)
		{
			grid_factor = AC_INV_MAPPING_FUNC_DER_Y
		}
		else
		{
			grid_factor = AC_inv_ds.y
		}
		return dery_stencil(prof)*coordinate_factor*grid_factor
	}
}

#define AC_GEN_DERZ_WITH_EXTENSION(NAME,STENCIL,EXTENSION_NAME) \
	inline elemental NAME##EXTENSION_NAME(Field f) \
	{ \
		if (AC_dimension_inactive.z) \
		{ \
			suppress_unused_warning(f) \
			return 0.0 \
		} \
		else {\
			coordinate_factor = 1.0 \
			if (AC_coordinate_system == AC_SPHERICAL_COORDINATES) \
			{ \
				coordinate_factor = AC_INV_R##EXTENSION_NAME*AC_INV_SIN_THETA##EXTENSION_NAME \
			} \
			grid_factor = 1.0 \
			if (AC_nonequidistant_grid.z) \
			{ \
				grid_factor = AC_INV_MAPPING_FUNC_DER_Z##EXTENSION_NAME \
			} \
			else \
			{ \
				grid_factor = AC_inv_ds.z \
			} \
			if (AC_COARSE_Z_POINT) \
			{ \
				return coarse_##STENCIL(f)*coordinate_factor*grid_factor*AC_COARSE_Z_FAC \
			} \
			return STENCIL(f)*coordinate_factor*grid_factor \
		} \
	}

#define AC_GEN_DERZ(NAME,STENCIL_NAME) \
	AC_GEN_DERZ_WITH_EXTENSION(NAME,STENCIL_NAME,) \
	AC_GEN_DERZ_WITH_EXTENSION(NAME,STENCIL_NAME,_extended)

AC_GEN_DERZ(derz,derz_stencil)
AC_GEN_DERZ(derz_2nd,derz_2nd_stencil)

derz(Profile<Z> prof)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(prof)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_R*AC_INV_SIN_THETA
		}
		grid_factor = 1.0
		if (AC_nonequidistant_grid.z)
		{
			grid_factor = AC_INV_MAPPING_FUNC_DER_Z
		}
		else
		{
			grid_factor = AC_inv_ds.z
		}
		return derz_stencil(prof)*coordinate_factor*grid_factor
	}
}

#define AC_GEN_DERXX_WITH_EXTENSION(NAME,STENCIL,DERX,EXTENSION_NAME) \
inline elemental NAME##EXTENSION_NAME(Field f, real inv_spacing_2) \
{ \
	res = 0.0 \
	suppress_unused_warning(f) \
	if (!AC_dimension_inactive.x) \
	{ \
		if (AC_nonequidistant_grid.x) \
		{ \
			res = STENCIL(f)*(AC_INV_MAPPING_FUNC_DER_X##EXTENSION_NAME*AC_INV_MAPPING_FUNC_DER_X##EXTENSION_NAME) + DERX##EXTENSION_NAME(f)*AC_MAPPING_FUNC_TILDE_X##EXTENSION_NAME \
		} \
		else \
		{ \
			res = STENCIL(f)*inv_spacing_2 \
		} \
	} \
	return res \
} \
inline elemental NAME##EXTENSION_NAME(Field f) \
{ \
	return NAME##EXTENSION_NAME(f,AC_inv_ds_2.x) \
}

#define AC_GEN_DERXX(NAME,STENCIL,DERX) \
	AC_GEN_DERXX_WITH_EXTENSION(NAME,STENCIL,DERX,) \
	AC_GEN_DERXX_WITH_EXTENSION(NAME,STENCIL,DERX,_extended) \

AC_GEN_DERXX(derxx,derxx_stencil,derx)
AC_GEN_DERXX(derxx_2nd,derxx_2nd_stencil,derx_2nd)
AC_GEN_DERXX(derxx_neighbours,derxx_neighbours_stencil,derx)
AC_GEN_DERXX(derxx_2nd_neighbours,derxx_2nd_neighbours_stencil,derx_2nd)


derxx_central_coeff_extended()
{
	return derxx_central_coeff_helper(DER2_0,AC_inv_ds_2.x,AC_nonequidistant_grid.x ? AC_INV_MAPPING_FUNC_DER_X_extended : 0.0)
}

derxx_central_coeff_extended(real inv_spacing_2)
{
	return derxx_central_coeff_helper(DER2_0,inv_spacing_2,AC_nonequidistant_grid.x ? AC_INV_MAPPING_FUNC_DER_X_extended : 0.0)
}

derxx_central_coeff()
{
	return derxx_central_coeff_helper(DER2_0,AC_inv_ds_2.x,AC_nonequidistant_grid.x ? AC_INV_MAPPING_FUNC_DER_X : 0.0)
}

derxx_central_coeff(real inv_spacing_2)
{
	return derxx_central_coeff_helper(DER2_0,inv_spacing_2,AC_nonequidistant_grid.x ? AC_INV_MAPPING_FUNC_DER_X : 0.0)
}

derxx(Profile<X> prof)
{
	real res = 0.0
	suppress_unused_warning(prof)
	if (!AC_dimension_inactive.x)
	{
		if (!AC_nonequidistant_grid.x)
		{
			res = derxx_stencil(prof)*AC_inv_ds_2.x
		}
		else
		{
			res = derxx_stencil(prof)*(AC_INV_MAPPING_FUNC_DER_X*AC_INV_MAPPING_FUNC_DER_X) + derx(prof)*AC_MAPPING_FUNC_TILDE_X
		}
	}
	return res
}


#define AC_GEN_DERYY_WITH_EXTENSION(NAME,STENCIL,DERY,EXTENSION_NAME) \
inline elemental NAME##EXTENSION_NAME(Field f, real inv_spacing_2) \
{ \
	if (AC_dimension_inactive.y) \
	{ \
		suppress_unused_warning(f) \
		return 0.0 \
	} \
	else { \
		coordinate_factor = 1.0 \
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES) \
		{ \
			coordinate_factor = (AC_INV_R##EXTENSION_NAME*AC_INV_R##EXTENSION_NAME) \
		} \
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES) \
		{ \
			coordinate_factor = (AC_INV_CYL_R##EXTENSION_NAME*AC_INV_CYL_R##EXTENSION_NAME) \
		} \
		grid_factor = 1.0 \
		if (AC_nonequidistant_grid.y) \
		{ \
			grid_factor = AC_INV_MAPPING_FUNC_DER_Y##EXTENSION_NAME*AC_INV_MAPPING_FUNC_DER_Y##EXTENSION_NAME \
		} \
		else \
		{ \
			grid_factor = inv_spacing_2 \
		} \
		res = STENCIL(f)*coordinate_factor*grid_factor \
		if (AC_nonequidistant_grid.y) \
		{ \
			 res += AC_MAPPING_FUNC_TILDE_Y##EXTENSION_NAME*DERY##EXTENSION_NAME(f) \
		} \
		return res \
	} \
} \
inline elemental NAME##EXTENSION_NAME(Field f) \
{ \
	return NAME##EXTENSION_NAME(f,AC_inv_ds_2.y) \
}


#define AC_GEN_DERYY(NAME,STENCIL,DERY) \
	AC_GEN_DERYY_WITH_EXTENSION(NAME,STENCIL,DERY,) \
	AC_GEN_DERYY_WITH_EXTENSION(NAME,STENCIL,DERY,_extended) 

AC_GEN_DERYY(deryy,deryy_stencil,dery)
AC_GEN_DERYY(deryy_2nd,deryy_2nd_stencil,dery_2nd)
AC_GEN_DERYY(deryy_2nd_neighbours,deryy_2nd_neighbours_stencil,dery_2nd)
AC_GEN_DERYY(deryy_neighbours,deryy_neighbours_stencil,dery)

deryy_central_coeff()
{
	return deryy_central_coeff_helper(AC_inv_ds_2.y,DER2_0)
}

deryy_central_coeff(real inv_spacing2)
{
	return deryy_central_coeff_helper(inv_spacing2,DER2_0)
}

deryy_central_coeff_extended()
{
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = (AC_INV_R_extended*AC_INV_R_extended)
	}
	if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
	{
		coordinate_factor = (AC_INV_CYL_R_extended*AC_INV_CYL_R_extended)
	}
	grid_factor = 1.0
	if (AC_nonequidistant_grid.y)
	{
		grid_factor = AC_INV_MAPPING_FUNC_DER_Y_extended*AC_INV_MAPPING_FUNC_DER_Y_extended
	}
	else
	{
		grid_factor = AC_inv_ds_2.y
	}
	res = coordinate_factor*grid_factor
	//Tilde factor vanishes!
	return DER2_0*res
}
deryy_central_coeff_extended(real inv_spacing_2)
{
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = (AC_INV_R_extended*AC_INV_R_extended)
	}
	if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
	{
		coordinate_factor = (AC_INV_CYL_R_extended*AC_INV_CYL_R_extended)
	}
	grid_factor = 1.0
	if (AC_nonequidistant_grid.y)
	{
		grid_factor = AC_INV_MAPPING_FUNC_DER_Y_extended*AC_INV_MAPPING_FUNC_DER_Y_extended
	}
	else
	{
		grid_factor = inv_spacing_2
	}
	res = coordinate_factor*grid_factor
	//Tilde factor vanishes!
	return DER2_0*res
}

deryy(Profile<Y> prof)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(prof)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = (AC_INV_R*AC_INV_R)
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			coordinate_factor = (AC_INV_CYL_R*AC_INV_CYL_R)
		}
		grid_factor = 1.0
		if (AC_nonequidistant_grid.y)
		{
			grid_factor = AC_INV_MAPPING_FUNC_DER_Y*AC_INV_MAPPING_FUNC_DER_Y
		}
		else
		{
			grid_factor = AC_inv_ds_2.y
		}
		res = deryy_stencil(prof)*coordinate_factor*grid_factor
		if (AC_nonequidistant_grid.y)
		{
			 res += AC_MAPPING_FUNC_TILDE_Y*dery(prof)
		}
		return res
	}
}

#define AC_GEN_DERZZ_WITH_EXTENSION(NAME,STENCIL,DERZ,EXTENSION_NAME) \
inline elemental NAME##EXTENSION_NAME(Field f, real inv_spacing_2) \
{ \
	if (AC_dimension_inactive.z) \
	{ \
		suppress_unused_warning(f) \
		return 0.0 \
	} \
	else {\
		coordinate_factor = 1.0 \
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES) \
		{ \
			coordinate_factor = AC_INV_R##EXTENSION_NAME*AC_INV_SIN_THETA##EXTENSION_NAME; \
			coordinate_factor *= coordinate_factor \
		} \
		grid_factor = 1.0 \
		if (AC_nonequidistant_grid.z) \
		{ \
			grid_factor = AC_INV_MAPPING_FUNC_DER_Z##EXTENSION_NAME*AC_INV_MAPPING_FUNC_DER_Z##EXTENSION_NAME \
		} \
		else \
		{ \
			grid_factor = inv_spacing_2 \
		} \
		res = 0.0 \
		if (AC_COARSE_Z_POINT) \
		{ \
			res = coarse_##STENCIL(f)*coordinate_factor*grid_factor*AC_COARSE_Z_FAC*AC_COARSE_Z_FAC \
		} \
		else \
		{ \
			res = STENCIL(f)*coordinate_factor*grid_factor \
		} \
		if (AC_nonequidistant_grid.z) \
		{ \
			 res += AC_MAPPING_FUNC_TILDE_Z##EXTENSION_NAME*DERZ##EXTENSION_NAME(f) \
		} \
		return res \
	}\
}  \
inline elemental NAME##EXTENSION_NAME(Field f) \
{ \
	return NAME##EXTENSION_NAME(f,AC_inv_ds_2.z) \
} 

#define AC_GEN_DERZZ(NAME,STENCIL,DERZ) \
	AC_GEN_DERZZ_WITH_EXTENSION(NAME,STENCIL,DERZ,) \
	AC_GEN_DERZZ_WITH_EXTENSION(NAME,STENCIL,DERZ,_extended) 

AC_GEN_DERZZ(derzz_2nd_neighbours,derzz_2nd_neighbours_stencil,derz_2nd)
AC_GEN_DERZZ(derzz_neighbours,derzz_neighbours_stencil,derz)
AC_GEN_DERZZ(derzz_2nd,derzz_2nd_stencil,derz_2nd)
AC_GEN_DERZZ(derzz,derzz_stencil,derz)

derzz_central_coeff()
{
	return derzz_central_coeff_helper(DER2_0,AC_inv_ds_2.z)
}

derzz_central_coeff(real inv_spacing2)
{
	return derzz_central_coeff_helper(DER2_0,inv_spacing2)
}

derzz_central_coeff_extended()
{
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = AC_INV_R_extended*AC_INV_SIN_THETA_extended;
		coordinate_factor *= coordinate_factor
	}
	grid_factor = 1.0
	if (AC_nonequidistant_grid.z)
	{
		grid_factor = AC_INV_MAPPING_FUNC_DER_Z_extended*AC_INV_MAPPING_FUNC_DER_Z_extended
	}
	else
	{
		grid_factor = AC_inv_ds_2.z
	}
	res = coordinate_factor*grid_factor
	//Tilde factor conveniently vanishes
	return DER2_0*res
}

derzz_central_coeff_extended(real inv_spacing_2)
{
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = AC_INV_R_extended*AC_INV_SIN_THETA_extended;
		coordinate_factor *= coordinate_factor
	}
	grid_factor = 1.0
	if (AC_nonequidistant_grid.z)
	{
		grid_factor = AC_INV_MAPPING_FUNC_DER_Z_extended*AC_INV_MAPPING_FUNC_DER_Z_extended
	}
	else
	{
		grid_factor =  inv_spacing_2
	}
	res = coordinate_factor*grid_factor
	//Tilde factor conveniently vanishes
	return DER2_0*res
}


derzz(Profile<Z> prof)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(prof)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_R*AC_INV_SIN_THETA;
			coordinate_factor *= coordinate_factor
		}
		grid_factor = 1.0
		if (AC_nonequidistant_grid.z)
		{
			grid_factor = AC_INV_MAPPING_FUNC_DER_Z*AC_INV_MAPPING_FUNC_DER_Z
		}
		else
		{
			grid_factor = AC_inv_ds_2.z
		}
		res = derzz_stencil(prof)*coordinate_factor*grid_factor
		if (AC_nonequidistant_grid.z)
		{
			 res += AC_MAPPING_FUNC_TILDE_Z*derz(prof)
		}
		return res
	}
}


inline derxy(Field f)
{
	if (AC_dimension_inactive.x || AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_R
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_CYL_R
		}
		grid_factor = 1.0
		if (AC_nonequidistant_grid.x)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_X
		}
		else
		{
			grid_factor *= AC_inv_ds.x
		}
		if (AC_nonequidistant_grid.y)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_Y
		}
		else
		{
			grid_factor *= AC_inv_ds.y
		}
		stencil_value = 0.0
		if (AC_bidiagonal_derij)
		{
			stencil_value = derxy_stencil(f)
		}
		else
		{
			stencil_value = derxy_non_diagonal_stencil(f)
		}
		return stencil_value*coordinate_factor*grid_factor
	}
}
#define deryx derxy

inline derxz(Field f)
{
	if (AC_dimension_inactive.x || AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_R*AC_INV_SIN_THETA
		}
		grid_factor = 1.0
		if (AC_nonequidistant_grid.x)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_X
		}
		else
		{
			grid_factor *= AC_inv_ds.x
		}
		if (AC_nonequidistant_grid.z)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_Z
		}
		else
		{
			grid_factor *= AC_inv_ds.z
		}
		if (AC_COARSE_Z_POINT)
		{
			return coarse_derxz_stencil(f)*coordinate_factor*grid_factor*AC_COARSE_Z_FAC
		}
		stencil_value = 0.0
		if (AC_bidiagonal_derij)
		{
			stencil_value = derxz_stencil(f)
		}
		else
		{
			stencil_value = derxz_non_diagonal_stencil(f)
		}
		return stencil_value*coordinate_factor*grid_factor
	}
}

#define derzx derxz

inline deryz(Field f)
{
	if (AC_dimension_inactive.y || AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_R*AC_INV_R*AC_INV_SIN_THETA
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_CYL_R
		}
		grid_factor = 1.0
		if (AC_nonequidistant_grid.y)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_Y
		}
		else
		{
			grid_factor *= AC_inv_ds.y
		}
		if (AC_nonequidistant_grid.z)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_Z
		}
		else
		{
			grid_factor *= AC_inv_ds.z
		}
		if (AC_COARSE_Z_POINT || AC_COARSE_Z_CROSS_ROW)
		{
			return coarse_deryz_stencil(f)*coordinate_factor*grid_factor*AC_COARSE_Z_FAC
		}
		stencil_value = 0.0
		if (AC_bidiagonal_derij)
		{
			stencil_value = deryz_stencil(f)
		}
		else
		{
			stencil_value = deryz_non_diagonal_stencil(f)
		}
		return stencil_value*coordinate_factor*grid_factor
	}
}

#define derzy deryz

inline der3x(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der3x_stencil(f)
	}
}

inline der3y(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor = AC_INV_R*AC_INV_R*AC_INV_R
			return der3y_stencil(f)*(factor)
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			factor = AC_INV_CYL_R*AC_INV_CYL_R*AC_INV_CYL_R
			return der3y_stencil(f)*(factor)
		}
		return der3y_stencil(f)
	}
}

inline der3z(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor = AC_INV_R*AC_INV_SIN_THETA
			factor = factor*factor*factor
			return der3z_stencil(f)*(factor)
		}
		return der3z_stencil(f)
	}
}

inline der4x(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der4x_stencil(f)*AC_inv_ds_4.x
	}
}

inline der4y(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor = AC_INV_R
			factor *= factor
			factor *= factor
			return der4y_stencil(f)*(factor)*AC_inv_ds_4.y
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			factor = AC_INV_CYL_R
			factor *= factor
			factor *= factor
			return der4y_stencil(f)*(factor)*AC_inv_ds_4.y
		}
		return der4y_stencil(f)*AC_inv_ds_4.y
	}
}

inline der4z(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor = AC_INV_R*AC_INV_SIN_THETA
			factor *= factor
			factor *= factor
			return der4z_stencil(f)*(factor)*AC_inv_ds_4.z
		}
		return der4z_stencil(f)*AC_inv_ds_4.z
	}
}

inline der4x2y(Field f)
{
	if (AC_dimension_inactive.x || AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,                          "der4x2y not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der4x2y not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der4x2y not implemented for cylindrical grid")
		return der4x2y_stencil(f)*AC_inv_ds_4.x*AC_inv_ds_2.y
	}
}

inline der4y2x(Field f)
{
	if (AC_dimension_inactive.y || AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.y,                          "der4y2x not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der4y2x not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der4y2x not implemented for cylindrical grid")
		return der4y2x_stencil(f)*AC_inv_ds_4.y*AC_inv_ds_2.x
	}
}

inline der4y2z(Field f)
{
	if (AC_dimension_inactive.y || AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.y,                          "der4y2z not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der4y2z not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der4y2z not implemented for cylindrical grid")
		return der4y2z_stencil(f)*AC_inv_ds_4.y*AC_inv_ds_2.z
	}
}

inline der4z2y(Field f)
{
	if (AC_dimension_inactive.z || AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.z,                          "der4z2y not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der4z2y not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der4z2y not implemented for cylindrical grid")
		return der4z2y_stencil(f)*AC_inv_ds_4.z*AC_inv_ds_2.y
	}
}

inline der4z2x(Field f)
{
	if (AC_dimension_inactive.z || AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.z,                          "der4z2x not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der4z2x not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der4z2x not implemented for cylindrical grid")
		return der4z2x_stencil(f)*AC_inv_ds_4.z*AC_inv_ds_2.x
	}
}

inline der4x2z(Field f)
{
	if (AC_dimension_inactive.x || AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,                          "der4x2z not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der4x2z not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der4x2z not implemented for cylindrical grid")
		return der4x2z_stencil(f)*AC_inv_ds_4.x*AC_inv_ds_2.z
	}
}

inline der2i2j2k(Field f)
{
	suppress_unused_warning(f)
	fatal_error_message(true,"NOT implemented der2i2j2k\n")
	return 0.0
}

inline der5x(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der5x_stencil(f)
	}
}
inline der5y(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor = AC_INV_R
			factor *= factor
			factor *= factor
			factor *= AC_INV_R
			return der5y_stencil(f)*(factor)
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			factor = AC_INV_CYL_R
			factor *= factor
			factor *= factor
			factor *= AC_INV_CYL_R
			return der5y_stencil(f)*(factor)
		}
		return der5y_stencil(f)
	}
}

inline der5z(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor = AC_INV_R*AC_INV_SIN_THETA
			factor *= factor
			factor *= factor
			factor *= AC_INV_R*AC_INV_SIN_THETA
			return der5z_stencil(f)*(factor)
		}
		return der5z_stencil(f)
	}
}

inline der5z1y(Field f)
{
	if (AC_dimension_inactive.z || AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,                          "der5z1y not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der5z1y not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der5z1y not implemented for cylindrical grid")
		return der5z1y_stencil(f)*AC_inv_ds_5.z*AC_inv_ds.y
	}
}

inline der5z1x(Field f)
{
	if (AC_dimension_inactive.z || AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,                          "der5z1x not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der5z1x not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der5z1x not implemented for cylindrical grid")
		return der5z1x_stencil(f)*AC_inv_ds_5.x*AC_inv_ds.x
	}
}

inline der5y1z(Field f)
{
	if (AC_dimension_inactive.y || AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,                          "der5y1z not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der5y1z not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der5y1z not implemented for cylindrical grid")
		return der5y1z_stencil(f)*AC_inv_ds_5.y*AC_inv_ds.z
	}
}

inline der5y1x(Field f)
{
	if (AC_dimension_inactive.y || AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,                          "der5y1x not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der5y1x not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der5y1x not implemented for cylindrical grid")
		return der5y1x_stencil(f)*AC_inv_ds_5.y*AC_inv_ds.x
	}
}

inline der5x1z(Field f)
{
	if (AC_dimension_inactive.x || AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,                          "der5x1z not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,  "der5x1z not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der5x1z not implemented for cylindrical grid")
		return der5x1z_stencil(f)*AC_inv_ds_5.x*AC_inv_ds.z
	}
}

inline der5x1y(Field f)
{
	if (AC_dimension_inactive.x || AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		fatal_error_message(AC_nonequidistant_grid.x,"der5x1y not implemented for non-equidistant grid")
		fatal_error_message(AC_coordinate_system == AC_SPHERICAL_COORDINATES,"der5x1y not implemented for spherical grid")
		fatal_error_message(AC_coordinate_system == AC_CYLINDRICAL_COORDINATES,"der5x1y not implemented for cylindrical grid")
		return der5x1y_stencil(f)*AC_inv_ds_5.x*AC_inv_ds.y
	}
}

//TP: corresponds to der6_main
inline der6x(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der6x_stencil(f)*AC_inv_ds_6.x
	}
}
inline der6x_exp(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der6x_exp_stencil(f)*AC_inv_ds_6.x
	}
}
inline der6y(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor_1 = AC_INV_R
			factor_2 = factor_1*factor_1
			factor_4 = factor_2*factor_2
			coordinate_factor = factor_4*factor_2
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			factor_1 = AC_INV_CYL_R
			factor_2 = factor_1*factor_1
			factor_4 = factor_2*factor_2
			coordinate_factor = factor_4*factor_2
		}
		return der6y_stencil(f)*coordinate_factor*AC_inv_ds_6.y
	}
}
inline der6y_exp(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor_1 = AC_INV_R
			factor_2 = factor_1*factor_1
			factor_4 = factor_2*factor_2
			coordinate_factor = factor_4*factor_2
		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			factor_1 = AC_INV_CYL_R
			factor_2 = factor_1*factor_1
			factor_4 = factor_2*factor_2
			coordinate_factor = factor_4*factor_2
		}
		return der6y_exp_stencil(f)*coordinate_factor*AC_inv_ds_6.y
	}
}

inline der6z(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor_1 = AC_INV_R*AC_INV_SIN_THETA
			factor_2 = factor_1*factor_1
			factor_4 = factor_2*factor_2
			coordinate_factor = factor_4*factor_2

		}
		if (AC_COARSE_Z_POINT)
		{
			coarse_fac_2 = AC_COARSE_Z_FAC*AC_COARSE_Z_FAC
			return coarse_der6z_stencil(f)*coordinate_factor*AC_inv_ds_6.z*coarse_fac_2*coarse_fac_2*coarse_fac_2
		}
		return der6z_stencil(f)*coordinate_factor*AC_inv_ds_6.z
	}
}

inline der6z_exp(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			factor_1 = AC_INV_R*AC_INV_SIN_THETA
			factor_2 = factor_1*factor_1
			factor_4 = factor_2*factor_2
			coordinate_factor = factor_4*factor_2

		}
		return der6z_exp_stencil(f)*coordinate_factor*AC_inv_ds_6.z
	}
}

inline derx_upwd(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		grid_factor = UPWIND_FACTOR
		if (AC_nonequidistant_grid.x)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_X
		}
		else
		{
			grid_factor *= AC_inv_ds.x
		}
#if STENCIL_ORDER == 2
		return derxx_stencil(f)*grid_factor
#else
#if STENCIL_ORDER == 4
		return der4x_stencil(f)*grid_factor
#else
		return der6x_stencil(f)*grid_factor
#endif
#endif
	}
}
inline dery_upwd(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_R

		}
		if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
		{
			coordinate_factor = AC_INV_CYL_R

		}
		grid_factor = UPWIND_FACTOR
		if (AC_nonequidistant_grid.y)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_Y
		}
		else
		{
			grid_factor *= AC_inv_ds.y
		}
#if STENCIL_ORDER == 2
		return deryy_stencil(f)*grid_factor*coordinate_factor
#else
#if STENCIL_ORDER == 4
		return der4y_stencil(f)*grid_factor*coordinate_factor
#else
		return der6y_stencil(f)*grid_factor*coordinate_factor
#endif
#endif
	}
}

inline derz_upwd(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		coordinate_factor = 1.0
		if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
		{
			coordinate_factor *= AC_INV_R*AC_INV_SIN_THETA
		}
		grid_factor = UPWIND_FACTOR
		if (AC_nonequidistant_grid.z)
		{
			grid_factor *= AC_INV_MAPPING_FUNC_DER_Z
		}
		else
		{
			grid_factor *= AC_inv_ds.z
		}
#if STENCIL_ORDER == 2
		return derzz_stencil(f)*grid_factor*coordinate_factor
#else
#if STENCIL_ORDER == 4
		return der4z_stencil(f)*grid_factor*coordinate_factor
#else
		if (AC_COARSE_Z_POINT)
		{
			return coarse_der6z_stencil(f)*grid_factor*coordinate_factor*AC_COARSE_Z_FAC
		}
		return der6z_stencil(f)*grid_factor*coordinate_factor
#endif
#endif
	}
}

inline elemental der4x_ignore_spacing(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der4x_stencil(f)
	}
}
inline elemental der4y_ignore_spacing(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der4y_stencil(f)
	}
}
inline elemental der4z_ignore_spacing(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der4z_stencil(f)
	}
}


inline elemental der6x_ignore_spacing(Field f)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der6x_stencil(f)
	}
}
inline elemental der6y_ignore_spacing(Field f)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der6y_stencil(f)
	}
}
inline elemental der6z_ignore_spacing(Field f)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(f)
		return 0.0
	}
	else
	{
		return der6z_stencil(f)
	}
}

inline derx_upwind(Field f, real vec)
{
	//TP: to get both stencil correctly generated we compute both always
	left = derx_upwind_left(f)
	right = derx_upwind_right(f)
	if (vec.x > 0.0) left
	return right
}

inline dery_upwind(Field f, real vec)
{
	//TP: to get both stencil correctly generated we compute both always
	down = dery_upwind_down(f)
	up   = dery_upwind_up(f)
	if (vec.y > 0.0) down 
	return up
}

inline derz_upwind(Field f, real vec)
{
	//TP: to get both stencil correctly generated we compute both always
	back  = derz_upwind_back(f)
	front = derz_upwind_front(f)
	if (vec.z > 0.0) back
	return front
}

inline der2x2y(Field f)
{
	return der2x2y_stencil(f)*AC_inv_ds_2.x*AC_inv_ds_2.y
}

inline der2x2z(Field f)
{
	return der2x2y_stencil(f)*AC_inv_ds_2.x*AC_inv_ds_2.z
}

inline der2y2z(Field f)
{
	return der2x2y_stencil(f)*AC_inv_ds_2.y*AC_inv_ds_2.z
}

//derx(Field f)
//{
//	res =  DER1_3*-AC_inv_ds.x*f[vertexIdx.x-3][vertexIdx.y][vertexIdx.z];
//	res += DER1_3*+AC_inv_ds.x*f[vertexIdx.x+3][vertexIdx.y][vertexIdx.z];
//	res += DER1_2*-AC_inv_ds.x*f[vertexIdx.x-2][vertexIdx.y][vertexIdx.z];
//	res += DER1_2*+AC_inv_ds.x*f[vertexIdx.x+2][vertexIdx.y][vertexIdx.z];
//	res += DER1_1*-AC_inv_ds.x*f[vertexIdx.x-1][vertexIdx.y][vertexIdx.z];
//	res += DER1_1*+AC_inv_ds.x*f[vertexIdx.x+1][vertexIdx.y][vertexIdx.z];
//	return res;
//}
//
//derxx(Field f)
//{
//	res =  DER2_0*+AC_inv_ds_2.x*f[vertexIdx.x][vertexIdx.y][vertexIdx.z];
//	res += DER2_3*+AC_inv_ds_2.x*f[vertexIdx.x-3][vertexIdx.y][vertexIdx.z];
//	res += DER2_3*+AC_inv_ds_2.x*f[vertexIdx.x+3][vertexIdx.y][vertexIdx.z];
//	res += DER2_2*+AC_inv_ds_2.x*f[vertexIdx.x-2][vertexIdx.y][vertexIdx.z];
//	res += DER2_2*+AC_inv_ds_2.x*f[vertexIdx.x+2][vertexIdx.y][vertexIdx.z];
//	res += DER2_1*+AC_inv_ds_2.x*f[vertexIdx.x-1][vertexIdx.y][vertexIdx.z];
//	res += DER2_1*+AC_inv_ds_2.x*f[vertexIdx.x+1][vertexIdx.y][vertexIdx.z];
//	return res;
//}
//dery(Field f)
//{
//	res =  DER1_3*-AC_inv_ds.y*f[vertexIdx.x][vertexIdx.y-3][vertexIdx.z];
//	res += DER1_3*+AC_inv_ds.y*f[vertexIdx.x][vertexIdx.y+3][vertexIdx.z];
//	res += DER1_2*-AC_inv_ds.y*f[vertexIdx.x][vertexIdx.y-2][vertexIdx.z];
//	res += DER1_2*+AC_inv_ds.y*f[vertexIdx.x][vertexIdx.y+2][vertexIdx.z];
//	res += DER1_1*-AC_inv_ds.y*f[vertexIdx.x][vertexIdx.y-1][vertexIdx.z];
//	res += DER1_1*+AC_inv_ds.y*f[vertexIdx.x][vertexIdx.y+1][vertexIdx.z];
//	return res;
//}
//
//deryy(Field f)
//{
//	res =  DER2_0*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z];
//	res +=  DER2_3*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y-3][vertexIdx.z];
//	res += DER2_3*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y+3][vertexIdx.z];
//	res += DER2_2*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y-2][vertexIdx.z];
//	res += DER2_2*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y+2][vertexIdx.z];
//	res += DER2_1*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y-1][vertexIdx.z];
//	res += DER2_1*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y+1][vertexIdx.z];
//	return res;
//}
//derz(Field f)
//{
//	res =  DER1_3*-AC_inv_ds.z*f[vertexIdx.x][vertexIdx.y][vertexIdx.z-3];
//	res += DER1_3*+AC_inv_ds.z*f[vertexIdx.x][vertexIdx.y][vertexIdx.z+3];
//	res += DER1_2*-AC_inv_ds.z*f[vertexIdx.x][vertexIdx.y][vertexIdx.z-2];
//	res += DER1_2*+AC_inv_ds.z*f[vertexIdx.x][vertexIdx.y][vertexIdx.z+2];
//	res += DER1_1*-AC_inv_ds.z*f[vertexIdx.x][vertexIdx.y][vertexIdx.z-1];
//	res += DER1_1*+AC_inv_ds.z*f[vertexIdx.x][vertexIdx.y][vertexIdx.z+1];
//	return res;
//}
//derzz(Field f)
//{
//	res =  DER2_0*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z];
//	res +=  DER2_3*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z-3];
//	res += DER2_3*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z+3];
//	res += DER2_2*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z-2];
//	res += DER2_2*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z+2];
//	res += DER2_1*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z-1];
//	res += DER2_1*+AC_inv_ds_2.y*f[vertexIdx.x][vertexIdx.y][vertexIdx.z+1];
//	return res;
//}
//

// Staggered (shifted) 4th-order first derivatives of the product of two fields:
//   d/dx (a*b) at x - dx/2 = (9/8 * ((ab)(x) - (ab)(x-dx)) - 1/24 * ((ab)(x+dx) - (ab)(x-2dx))) / dx
// The stencils are unitless, the spacing is applied by the derx_shifted etc. functions.
#define AC_SHIFTED_DER1_1 (9.0/8.0)
#define AC_SHIFTED_DER1_2 (-1.0/24.0)
#if defined(STENCIL_ORDER) && (STENCIL_ORDER == 0 || STENCIL_ORDER == 2)
inline derx_shifted_stencil(Field a, Field b)
{
	suppress_unused_warning(a)
	suppress_unused_warning(b)
	fatal_error_message(true,"derx_shifted requires STENCIL_ORDER >= 4!\n");
	return 0.0
}
inline dery_shifted_stencil(Field a, Field b)
{
	suppress_unused_warning(a)
	suppress_unused_warning(b)
	fatal_error_message(true,"dery_shifted requires STENCIL_ORDER >= 4!\n");
	return 0.0
}
inline derz_shifted_stencil(Field a, Field b)
{
	suppress_unused_warning(a)
	suppress_unused_warning(b)
	fatal_error_message(true,"derz_shifted requires STENCIL_ORDER >= 4!\n");
	return 0.0
}
#else
PairSum Stencil derx_shifted_stencil {
	[0][0][-2] = -AC_SHIFTED_DER1_2,
	[0][0][-1] = -AC_SHIFTED_DER1_1,
	[0][0][ 0] =  AC_SHIFTED_DER1_1,
	[0][0][ 1] =  AC_SHIFTED_DER1_2
}
PairSum Stencil dery_shifted_stencil {
	[0][-2][0] = -AC_SHIFTED_DER1_2,
	[0][-1][0] = -AC_SHIFTED_DER1_1,
	[0][ 0][0] =  AC_SHIFTED_DER1_1,
	[0][ 1][0] =  AC_SHIFTED_DER1_2
}
PairSum Stencil derz_shifted_stencil {
	[-2][0][0] = -AC_SHIFTED_DER1_2,
	[-1][0][0] = -AC_SHIFTED_DER1_1,
	[ 0][0][0] =  AC_SHIFTED_DER1_1,
	[ 1][0][0] =  AC_SHIFTED_DER1_2
}
#endif

/**
 * Calculates d(a*b)/dx at x - dx/2 (4th-order staggered derivative).
 * Not supported on nonequidistant grids since the grid spacing would be needed at the shifted point.
 */
inline derx_shifted(Field a, Field b)
{
	if (AC_dimension_inactive.x)
	{
		suppress_unused_warning(a)
		suppress_unused_warning(b)
		return 0.0
	}
	fatal_error_message(AC_nonequidistant_grid.x,"derx_shifted is not supported on nonequidistant grids!\n");
	return derx_shifted_stencil(a,b)*AC_inv_ds.x
}

/**
 * Calculates d(a*b)/dy at y - dy/2 (4th-order staggered derivative).
 * The coordinate factors do not depend on y so they are the same at the shifted point.
 * Not supported on nonequidistant grids since the grid spacing would be needed at the shifted point.
 */
inline dery_shifted(Field a, Field b)
{
	if (AC_dimension_inactive.y)
	{
		suppress_unused_warning(a)
		suppress_unused_warning(b)
		return 0.0
	}
	fatal_error_message(AC_nonequidistant_grid.y,"dery_shifted is not supported on nonequidistant grids!\n");
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = AC_INV_R
	}
	if (AC_coordinate_system == AC_CYLINDRICAL_COORDINATES)
	{
		coordinate_factor = AC_INV_CYL_R
	}
	return dery_shifted_stencil(a,b)*coordinate_factor*AC_inv_ds.y
}

/**
 * Calculates d(a*b)/dz at z - dz/2 (4th-order staggered derivative).
 * The coordinate factors do not depend on z so they are the same at the shifted point.
 * Not supported on nonequidistant grids since the grid spacing would be needed at the shifted point.
 */
inline derz_shifted(Field a, Field b)
{
	if (AC_dimension_inactive.z)
	{
		suppress_unused_warning(a)
		suppress_unused_warning(b)
		return 0.0
	}
	fatal_error_message(AC_nonequidistant_grid.z,"derz_shifted is not supported on nonequidistant grids!\n");
	coordinate_factor = 1.0
	if (AC_coordinate_system == AC_SPHERICAL_COORDINATES)
	{
		coordinate_factor = AC_INV_R*AC_INV_SIN_THETA
	}
	return derz_shifted_stencil(a,b)*coordinate_factor*AC_inv_ds.z
}
