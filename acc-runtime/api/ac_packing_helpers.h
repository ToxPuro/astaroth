#pragma once
// Device helpers of the DSL partial halo packing kernels (AC_PACK_PARTIAL etc. in built-in/kernels.h).
// Requires vtxbuf_device_precision (vtxbuf_is_communicated_func.h) to be declared before inclusion.

// Field selection: a 128-bit mask passed as two long long kernel params, lo for the fields 0..63 and hi for the
// fields 64..127. A mask instead of a list of fields keeps the kernel params (and so the union of all kernel params) small.
// The host side builds the mask with ac_make_field_mask in src/core/kernels/packing.cuh.
static inline __device__ bool
ac_field_selected(const long long lo, const long long hi, const int field)
{
    if (field >= 128) return false;
    const unsigned long long word = (unsigned long long)(field < 64 ? lo : hi);
    return (word >> (field % 64)) & 1ULL;
}

// Reduced-precision halo exchanges (AC_halo_exchange_precision, see built-in/variables.h): a field is communicated
// in the lower of its storage precision and the requested communication precision comm_precision (an AcPrecision).
// AC_REAL_PRECISION < AC_SINGLE_PRECISION < AC_HALF_PRECISION
static inline __device__ int
ac_field_comm_precision(const Field field, const int comm_precision)
{
    const int storage = (int)vtxbuf_device_precision[field];
    return storage > comm_precision ? storage : comm_precision;
}
static inline __device__ bool
ac_field_comm_is_single(const Field field, const int comm_precision)
{
    return ac_field_comm_precision(field, comm_precision) == (int)AC_SINGLE_PRECISION;
}
static inline __device__ bool
ac_field_comm_is_half(const Field field, const int comm_precision)
{
    return ac_field_comm_precision(field, comm_precision) == (int)AC_HALF_PRECISION;
}
// Conversions between the field values (read and written as AcReal, the generated field accessors convert from/to the
// storage precision) and the communication buffers. The values of a float/__half field are exactly representable
// in AcReal, so e.g. a __half field communicated in half precision is copied exactly.
static inline __device__ float
ac_real_to_float(const AcReal x)
{
    return (float)x;
}
static inline __device__ __half
ac_real_to_half(const AcReal x)
{
#if AC_CPU_BUILD
    // __half is _Float16 in the CPU build (see astaroth_device_headers.h)
    return (__half)(float)x;
#else
    return __float2half_rn((float)x);
#endif
}
static inline __device__ AcReal
ac_half_to_real(const __half x)
{
#if AC_CPU_BUILD
    return (AcReal)(float)x;
#else
    return (AcReal)__half2float(x);
#endif
}
// The __half buffer of a reduced-precision exchange is passed to the kernels as float* (the kernel params can not
// contain __half: the param typedefs are part of the host API, and e.g. with HIP __half is not known to host compilers).
// idx counts __half elements.
static inline __device__ void
ac_store_half(float* buffer, const int idx, const AcReal value)
{
    ((__half*)buffer)[idx] = ac_real_to_half(value);
}
static inline __device__ AcReal
ac_load_half(const float* buffer, const int idx)
{
    return ac_half_to_real(((const __half*)buffer)[idx]);
}
