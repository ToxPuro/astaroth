#pragma once
//TP: the helper lambdas stencilgen declares in the kernel prefixes (e.g. AC_INTERNAL_read_vtxbuf3, write_base, reduce_sum_real, incoming_left_ray)
//    are emitted only for the kernels that reference them, since the compiler has to parse and type check each of them in each kernel
//    even if unused (they were ~12% of the kernel code).
//    codegen (write_kernel_helper_references in codegen.c) writes for each kernel the helper names its body and the device functions emitted
//    into it reference to AC_KERNEL_HELPER_REFERENCES_FILE, one line per kernel in the order of the kernels (the index passed to stencilgen -kernel),
//    and stencilgen reads it (kernel_references in stencilgen.c).
//    The dependencies between the helpers themselves (e.g. AC_INTERNAL_read_vtxbuf3 calls AC_INTERNAL_read_vtxbuf) are handled in stencilgen.
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#define AC_KERNEL_HELPER_REFERENCES_FILE "stencilgen_kernel_helper_references.txt"

static inline bool
ac_has_prefix(const char* name, const size_t len, const char* prefix)
{
	const size_t prefix_len = strlen(prefix);
	return len >= prefix_len && !strncmp(name, prefix, prefix_len);
}
static inline bool
ac_is_name(const char* name, const size_t len, const char* other)
{
	return len == strlen(other) && !strncmp(name, other, len);
}
//TP: whether the identifier name[0:len] can be the name of a helper lambda emitted by stencilgen.
//    Returning true for other identifiers too is harmless (they are written to the file but never asked for)
static inline bool
ac_is_kernel_helper_lambda_name(const char* name, const size_t len)
{
	return ac_has_prefix(name, len, "AC_INTERNAL_read_vtxbuf")
	    || ac_has_prefix(name, len, "AC_INTERNAL_write_vtxbuf")
	    || ac_has_prefix(name, len, "incoming_")
	    || ac_has_prefix(name, len, "outgoing_")
	    || ac_has_prefix(name, len, "reduce_")
	    || ac_has_prefix(name, len, "write_profile_")
	    || ac_is_name(name, len, "write_base")
	    || ac_is_name(name, len, "write_at_point")
	    || ac_is_name(name, len, "previous_base");
}
