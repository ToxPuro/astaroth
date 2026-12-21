#pragma once
//TP: the loop order of the thread block loops of kernels reducing profiles (see gen_kernel_block_loops in stencilgen.c)
//    Shared by stencilgen and the runtime, since the runtime has to know which block factors the generated kernels can handle
//    Needs prof_types (profiles_info.h), profile_remappings and NUM_PROFILES (builtin_enums.h) and reduced_profiles (stencil_accesses.h)

//TP: profiles that keep z and sum over y
static inline bool
profile_type_keeps_z(const AcProfileType type)
{
	return type == PROFILE_XZ || type == PROFILE_ZX || type == PROFILE_Z;
}
//TP: profiles that keep y and sum over z
static inline bool
profile_type_keeps_y(const AcProfileType type)
{
	return type == PROFILE_XY || type == PROFILE_YX || type == PROFILE_Y;
}
static inline int
num_reduced_profiles_keeping(const int curr_kernel, bool (*keeps)(const AcProfileType))
{
	int res = 0;
	for(int i = 0; i < NUM_PROFILES; ++i)
		res += reduced_profiles[curr_kernel][profile_remappings[i]] && keeps(prof_types[i]);
	return res;
}
//TP: the profiles keeping the coordinate of the outer of the y and z block loops accumulate into a scalar,
//    while those keeping the coordinate of the inner loop need a partial sum per inner iteration.
//    The outer loop is chosen to be the one which needs fewer of the latter
static inline bool
z_block_loop_before_y(const int curr_kernel)
{
	return num_reduced_profiles_keeping(curr_kernel,profile_type_keeps_z) > num_reduced_profiles_keeping(curr_kernel,profile_type_keeps_y);
}
//TP: whether the partial sums of the y block loop are kept in an array of AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR elements
static inline bool
profile_reduce_has_y_block_array(const int curr_kernel)
{
	return z_block_loop_before_y(curr_kernel) && num_reduced_profiles_keeping(curr_kernel,profile_type_keeps_y) > 0;
}
//TP: whether the partial sums of the z block loop are kept in an array of AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR elements
static inline bool
profile_reduce_has_z_block_array(const int curr_kernel)
{
	return !z_block_loop_before_y(curr_kernel) && num_reduced_profiles_keeping(curr_kernel,profile_type_keeps_z) > 0;
}
