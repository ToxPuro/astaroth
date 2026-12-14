Stencil value_stencil
{
	[0][0][0] = 1
}

inline elemental
value(Field s) {
	return value_stencil(s)
}

value(ComplexField s) {
	return value_complex(s)
}
value(Profile<X> profile)
{
	return value_profile_x(profile)
}
value(Profile<Y> profile)
{
	return value_profile_y(profile)
}

value(Profile<Z> profile)
{
	return value_profile_z(profile)
}

value(ProfileZ3 profile)
{
	return
	(real3)
	{
		value(profile.x),
		value(profile.y),
		value(profile.z)
	}
}

value(Profile<XY> profile)
{
	return value_profile_xy(profile)
}

value(Profile<XZ> profile)
{
	return value_profile_xz(profile)
}

value(Profile<YX> profile)
{
	return value_profile_yx(profile)
}

value(Profile<YZ> profile)
{
	return value_profile_yz(profile)
}

value(Profile<ZX> profile)
{
	return value_profile_zx(profile)
}

value(Profile<ZY> profile)
{
	return value_profile_zy(profile)
}


elemental previous(Field s)
{
	return previous_base(s)
}


elemental write(Field dst, real src)
{
	write_base(dst,src)
}

write(ComplexField dst, complex src)
{
	write_complex_base(dst,src)
}

elemental write(Field dst, real src, int x, int y, int z)
{
	write_at_point(dst,src,x,y,z)
}
write(Profile<X> dst, real src)
{
	write_profile_x(dst,src)
}

write(Profile<Y> dst, real src)
{
	write_profile_y(dst,src)
}

write(Profile<Z> dst, real src)
{
	write_profile_z(dst,src)
}

write(Profile<XY> dst, real src)
{
	write_profile_xy(dst,src)
}

write(Profile<XZ> dst, real src)
{
	write_profile_xz(dst,src)
}

write(Profile<YX> dst, real src)
{
	write_profile_yx(dst,src)
}

write(Profile<YZ> dst, real src)
{
	write_profile_yz(dst,src)
}

write(Profile<ZX> dst, real src)
{
	write_profile_zx(dst,src)
}

write(Profile<ZY> dst, real src)
{
	write_profile_zy(dst,src)
}

write(Field[] dst, real[] src)
{
	for i in 0:size(dst)
	{
		write(dst[i],src[i])
	}
}
write(Field3[] dst, real3[] src)
{
	for i in 0:size(dst)
	{
		write(dst[i],src[i])
	}
}

vecwrite(Field3 dst, real3 src)
{
	write(dst.x, src.x)
	write(dst.y, src.y)
	write(dst.z, src.z)
}
real3 intrinsic AC_cross
real intrinsic AC_dot

cross(real[] a, real3 b)
{
	return AC_cross((real3){a[0],a[1],a[2]},b)
}

cross(real3 a, real3 b)
{
	return AC_cross(a,b)
}

dot(real3 a, real3 b)
{
	return AC_dot(a, b)
}

dot(a, b)
{
	return AC_dot(a, b)
}


reduce_min(real val, param)
{
	reduce_min_real(val,param)
}
reduce_sum(real val, param)
{
	reduce_sum_real(val,param)
}
/*
 * An additive version of reduce_sum,
 * where the result will be value(param) + sum(val) instead of sum(val).
 * Works only for launches of size AC_nlocal.x*AC_nlocal.y*AC_nlocal.z
 */
reduce_sum_add(real val, param)
{
	previous_value = output_value(param)
	divisor = ac_is_global(param) ? AC_ngrid_products_inv.xyz : AC_nlocal_products_inv.xyz;
	real new_value = val + divisor*previous_value
	reduce_sum(new_value,param)
}
reduce_rms(real val, param)
{
	reduce_sum(val*val*AC_ds.x*AC_ds.y*AC_ds.z,param)
	postprocess_reduce_result(param,AC_POSTPROCESS_SQRT)
}

reduce_l2_norm(real val, param)
{
	reduce_sum(val*val*AC_ds.x*AC_ds.y*AC_ds.z,param)
	postprocess_reduce_result(param,AC_POSTPROCESS_SQRT)
}

#if AC_DOUBLE_PRECISION
reduce_l2_norm(float val, param)
{
	double_val = (double)val
	res = double_val*double_val*AC_ds.x*AC_ds.y*AC_ds.z
	reduce_sum((float)res,param)
	postprocess_reduce_result(param,AC_POSTPROCESS_SQRT)
}
#endif

reduce_rms(real3 val, param)
{
	reduce_sum(dot(val,val)*AC_ds.x*AC_ds.y*AC_ds.z,param)
	postprocess_reduce_result(param,AC_POSTPROCESS_SQRT)
}
reduce_max(real val, param)
{
	reduce_max_real(val,param)
}

reduce_min(int val, param)
{
	reduce_min_int(val,param)
}
reduce_sum(int val, param)
{
	reduce_sum_int(val,param)
}
reduce_max(int val, param)
{
	reduce_max_int(val,param)
}
#if AC_DOUBLE_PRECISION
reduce_min(float val, param)
{
	reduce_min_float(val,param)
}
reduce_sum(float val, param)
{
	reduce_sum_float(val,param)
}
reduce_max(float val, param)
{
	reduce_max_float(val,param)
}
#endif


reduce_sum(real val, Profile<X> prof)
{
	reduce_sum_real_x(val, prof);
}
reduce_sum(real val, Profile<Y> prof)
{
	reduce_sum_real_y(val, prof);
}
reduce_sum(real val, Profile<Z> prof)
{
	reduce_sum_real_z(val, prof);
}
reduce_sum(real val, Profile<XY> prof)
{
	reduce_sum_real_xy(val, prof);
}
reduce_sum(real val, Profile<XZ> prof)
{
	reduce_sum_real_xz(val, prof);
}
reduce_sum(real val, Profile<YX> prof)
{
	reduce_sum_real_yx(val, prof);
}
reduce_sum(real val, Profile<YZ> prof)
{
	reduce_sum_real_yz(val, prof);
}
reduce_sum(real val, Profile<ZX> prof)
{
	reduce_sum_real_zx(val, prof);
}
reduce_sum(real val, Profile<ZY> prof)
{
	reduce_sum_real_zy(val, prof);
}
reduce_sum(real3 vec, VecZProfile prof)
{
	reduce_sum(vec.x,prof.x)
	reduce_sum(vec.y,prof.y)
	reduce_sum(vec.z,prof.z)
}

reduce_average(real val, param)
{
	reduce_sum(AC_ngrid_products_inv.xyz*val,param)
}

reduce_average(real val, Profile<X> prof)
{
	reduce_sum(AC_ngrid_products_inv.yz*val,prof);
}

reduce_average(real val, Profile<Y> prof)
{
	reduce_sum(AC_ngrid_products_inv.xz*val,prof);
}

reduce_average(real val, Profile<Z> prof)
{
	reduce_sum(AC_ngrid_products_inv.xy*val,prof);
}

reduce_average(real val, Profile<XY> prof)
{
	reduce_sum(AC_ngrid_inv.z*val,prof);
}

reduce_average(real val, Profile<YX> prof)
{
	reduce_sum(AC_ngrid_inv.z*val,prof);
}

reduce_average(real val, Profile<XZ> prof)
{
	reduce_sum(AC_ngrid_inv.y*val,prof);
}

reduce_average(real val, Profile<ZX> prof)
{
	reduce_sum(AC_ngrid_inv.y*val,prof);
}

reduce_average(real val, Profile<YZ> prof)
{
	reduce_sum(AC_ngrid_inv.x*val,prof);
}

reduce_average(real val, Profile<ZY> prof)
{
	reduce_sum(AC_ngrid_inv.x*val,prof);
}


inline add_arr(real[] a, real b)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] + b
	}
	return res;
}

inline add_arr(real[] a, real[] b)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] + b[i]
	}
	return res;
}

inline add_arr(real3[] a, real3[] b)
{
	real3 res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] + b[i]
	}
	return res;
}

inline div_arr(real[] a, real b)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] / b
	}
	return res;
}

inline div_arr(real[] a, real[] b)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] / b[i]
	}
	return res;
}

inline div_arr(real3[] a, real3[] b)
{
	real3 res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] / b[i]
	}
	return res;
}

inline mult_arr(real[] a, real[] b)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] * b[i]
	}
	return res;
}

inline mult_arr(real[] a, real b)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] * b
	}
	return res;
}

inline mult_arr(real3[] a, real3[] b)
{
	real3 res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] * b[i]
	}
	return res;
}

inline sub_arr(real[] a, real[] b)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] - b[i]
	}
	return res;
}

inline sub_arr(real3[] a, real3[] b)
{
	real3 res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i] - b[i]
	}
	return res;
}

inline dup_arr(real[] a)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i]
	}
	return res;
}

inline dup_arr(real3[] a)
{
	real3 res[size(a)]
	for i in 0:size(a)
	{
		res[i] = a[i]
	}
	return res;
}

inline create_neg_arr(real[] a)
{
	real res[size(a)]
	for i in 0:size(a)
	{
		res[i] = -a[i]
	}
	return res;
}

arr_to_matrix(real[] arr)
{
	Matrix res
	res[0][0] = arr[0 + 3*0]
	res[1][0] = arr[1 + 3*0]
	res[2][0] = arr[2 + 3*0]
	res[0][1] = arr[0 + 3*1]
	res[1][1] = arr[1 + 3*1]
	res[2][1] = arr[2 + 3*1]
	res[0][2] = arr[0 + 3*2]
	res[1][2] = arr[1 + 3*2]
	res[2][2] = arr[2 + 3*2]
	return res
}

sum(real3 a)
{
	return a.x + a.y + a.z
}

sum(real2 a)
{
	return a.x + a.y
}

sum(real[] a)
{
	real res = 0.0
        for i in 0:size(a)
	{
		res += a[i]
	}
	return res
}

sum(real3[] a)
{
	real res = 0.0
        for i in 0:size(a)
	{
		res += a[i].x+a[i].y+a[i].z
	}
	return res
}

any_AC(bool[] arr, int arr_len)
{
	bool res = false
	for i in 0:arr_len
	{
		res |= arr[i]
	}
	return res
}
cmplx(real real_component, real imag_component)
{
	return complex(real_component,imag_component)
}
aimag(complex a)
{
	return a.y
}
alog10(real a)
{
	return log10(a)
}

alog(real a)
{
	return log(a)
}

/*
 * Modulo function as defined in the Fortran standard
 */
mod(a,p)
{
	return a - (int(a/p)*p)
}

/*
 * Getting the maximum among the components of symmetric 3x3 tensor
 */
max_tensor(FieldSymmetricTensor T)
{
	return max(max(max(max(max(value(T.xx),value(T.yy)),value(T.zz)),value(T.xy)),value(T.xz)),value(T.yz))

}
/*
 * Function for getting vectors of 3xNxM of tensors along the first dimension
 */
get_first_dim_vector(T, int index1, int index2)
{
        return real3(T[0][index1][index2], T[1][index1][index2], T[2][index1][index2])
}




//inline any(b) {return b.x || b.y || b.z}
//inline all(b) {return b.x && b.y && b.z}

//any(bool3 b) {return b.x || b.y || b.z}
//all(bool3 b) {return b.x && b.y && b.z}

#define any(b) (b.x || b.y || b.z)
#define all(b) (b.x && b.y && b.z)

