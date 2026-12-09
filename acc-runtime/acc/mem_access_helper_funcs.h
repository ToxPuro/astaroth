#pragma once

#include "builtin_enums.h"

// clang-format off
#include "user_defines.h"
// clang-format on

static bool
kernel_reduces_profile(const int curr_kernel)
{
	for(int j = 0; j < NUM_ALL_PROFILES; ++j)
		if(reduced_profiles[curr_kernel][j]) return true;
	return false;
}
static bool
kernel_reads_profile(const int curr_kernel)
{
	for(int j = 0; j < NUM_ALL_PROFILES; ++j)
		if(read_profiles[curr_kernel][j]) return true;
	return false;
}
static bool
kernel_reduces_scalar(const int curr_kernel)
{
	for(int j = 0; j < NUM_REAL_OUTPUTS; ++j)
		if(reduced_reals[curr_kernel][j]) return true;
	for(int j = 0; j < NUM_INT_OUTPUTS; ++j)
		if(reduced_ints[curr_kernel][j]) return true;
#if AC_DOUBLE_PRECISION
	for(int j = 0; j < NUM_FLOAT_OUTPUTS; ++j)
		if(reduced_floats[curr_kernel][j]) return true;
#endif
	return false;
}
static bool
kernel_writes_field(const int curr_kernel)
{
	for(int j = 0; j < NUM_ALL_FIELDS; ++j)
		if(write_called[curr_kernel][j]) return true;
	return false;
}
//TP: a kernel that only performs scalar reductions (writes no fields)
static bool
kernel_is_pure_scalar_reduce_kernel(const int curr_kernel)
{
	return kernel_reduces_scalar(curr_kernel) && !kernel_writes_field(curr_kernel);
}
//TP: kernels with block loops use grid-strided loops (vba.block_factor) and accumulate reductions over the loop iterations
//NOTE: has to be kept in sync with has_block_loops in codegen.c
static bool
kernel_has_block_loops(const int curr_kernel)
{
	return has_mem_access_info && (kernel_reduces_profile(curr_kernel) || kernel_is_pure_scalar_reduce_kernel(curr_kernel));
}
/**
static bool
kernel_has_stencil_call(const int curr_kernel)
{
	//Skip one since it is the value stencil
	for(int i = 1; i < NUM_STENCILS; ++i)
		for(int j = 0; j < NUM_ALL_FIELDS; ++j)
			if(stencils_accessed[curr_kernel][j][i]) return true;
	return false;
}
**/

/**
static bool
kernel_is_pure_reduce_kernel(const int curr_kernel)
{
	if(!has_mem_access_info) return false;
	//TP: for the moment only pure reduce kernels, that reduce a profile, have block loops
	if(kernel_has_stencil_call(curr_kernel)) return false;
	if(kernel_reduces_profile(curr_kernel)) return true;
	return false;
}
**/
