/**
 * This file implements low-storage RK integrators from orders from 1 to 3, the 5-stage 4th-order
 * low-storage scheme of Carpenter & Kennedy (AC_rk_order 5), the 13-stage YRK135 of Yan (AC_rk_order 13),
 * and Runge-Kutta-Fehlberg integrator with 4th order accuracy and 5th order error estimate.
 * The difference of this file compared to the normal one is that to use this correctly 
 * kernel monomorphization and runtime-compilation is almost a necessity since we have conditionals depending on the substep number and on the chosen accuracy.
 */
run_const bool AC_rk_cumulative_df = false
const real rk1_alpha = [0.0]
const real rk1_beta  = [1.0]

const real rk2_alpha = [0.0,      -1/2.0]
const real rk2_beta  = [1.0/2.0,   1.0]

const real rk3_alpha =[ 0.,   -5./9.,   -153./128. ]
const real rk3_beta  =[ 1./3., 15./ 16., 8./15.    ]

// AC_rk_order 5: 5-stage, 4th-order low-storage (2N) Runge-Kutta scheme of Carpenter & Kennedy (1994),
// as Pencil Code's itorder=5 (timestep.f90)
const real rk5_alpha =[ 0.,
                        -567301805773./1357537059087.,
                       -2404267990393./2016746695238.,
                       -3550918686646./2091501179385.,
                       -1275806237668./842570457699. ]
const real rk5_beta  =[ 1432997174477./9575080441755.,
                        5161836677717./13612068292357.,
                        1720146321549./2090206949498.,
                        3134564353537./4481467310338.,
                        2277821191437./14882151754819. ]

// AC_rk_order 13: YRK135, 13-stage 2N low-storage scheme of Yan (2017, Chin. J. Chem. Phys. 30, 277),
// 5th order in general, 8th order for linear autonomous problems (Pencil Code's itorder=13)
const real rk13_alpha =[ 0.,
        -0.33672143119427413, -1.2018205782908164, -2.6261919625495068, -1.5418507843260567,
        -0.2845614242371758, -0.1700096844304301, -1.0839412680446804, -11.61787957751822,
        -4.5205208057464192, -35.86177355832474, -0.000021340899996007288, -0.066311516687861348 ]
const real rk13_beta  =[ 0.069632640247059393, 0.088918462778092020, 1.0461490123426779, 0.42761794305080487,
        0.20975844551667144, -0.11457151862012136, -0.01392019988507068, 4.0330655626956709,
        0.35106846752457162, -0.16066651367556576, -0.0058633163225038929, 0.077296133865151863,
        0.054301254676908338 ]

run_const int AC_rk_order = 3

rk3(Field f, real roc, int step_num, real dt) {
    /*
    // This conditional has abysmal performance on AMD for some reason, better performance on NVIDIA than the workaround below
    if AC_step_number > 0 {
        return s1 + rk_beta[AC_step_number] * ((rk_alpha[AC_step_number] / rk_beta[AC_step_number - 1]) * (s1 - s0) + roc * AC_dt)
    } else {
        return s1 + rk_beta[AC_step_number] * roc * AC_dt
    }
    */
    // Workaround
    const real s1 = previous(f)
    const real s0 = value(f)
    return s1 + rk3_beta[step_num + 1] * ((rk3_alpha[step_num] / rk3_beta[step_num]) * (s1 - s0) + roc * dt)
} /*--------------------------------------------------------------------------------------------------------------------------*/
/*--------------------------------------------------------------------------------------------------------------------------*/
rk3(Field3 field, real3 roc, int step_num, real dt) {
	return real3(
			rk3(field.x,roc.x,step_num,dt),
			rk3(field.y,roc.y,step_num,dt),
			rk3(field.z,roc.z,step_num,dt)
		    )
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk1_intermediate(Field f, real roc, int step_num, real dt) {
    //TP: rk1_alpha is always zero
    //return rk1_alpha[step_num] * previous(f) + roc * dt
    suppress_unused_warning(step_num)
    suppress_unused_warning(f)
    return roc*dt;
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk1_intermediate(Field3 f, real3 roc, int step_num, real dt)
{
  return real3( rk1_intermediate(f.x,roc.x,step_num,dt),
                rk1_intermediate(f.y,roc.y,step_num,dt),
                rk1_intermediate(f.z,roc.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk1_final(Field f,int step_num) {
    return previous(f) + rk1_beta[step_num] * value(f)
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk1_final(Field3 f, int step_num){
  return real3( rk1_final(f.x,step_num),
                rk1_final(f.y,step_num),
                rk1_final(f.z,step_num)
              )
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk1_final(real f, real w, int step_num) {
    return f + rk1_beta[step_num] * w
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk1_final(real3 f,real3 w,int step_num){
  return real3( rk1_final(f.x,w.x,step_num),
                rk1_final(f.y,w.y,step_num),
                rk1_final(f.z,w.z,step_num)
              )
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk2_intermediate(Field f, real roc, int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
	    return roc
    }
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk2_alpha[step_num] * previous_value + roc * dt
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk2_intermediate(Field3 f, real3 roc, int step_num, real dt)
{
  return real3( rk2_intermediate(f.x,roc.x,step_num,dt),
                rk2_intermediate(f.y,roc.y,step_num,dt),
                rk2_intermediate(f.z,roc.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk2_final(Field f,int step_num) {
    return previous(f) + rk2_beta[step_num] * value(f)
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk2_final(Field f,int step_num,real dt) {
    if(AC_rk_cumulative_df)
    {
    	return previous(f) + dt*rk2_beta[step_num] * value(f)
    }
    return previous(f) + rk2_beta[step_num] * value(f)
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk2_final(Field3 f, int step_num, real dt){
  return real3( rk2_final(f.x,step_num,dt),
                rk2_final(f.y,step_num,dt),
                rk2_final(f.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk2_final(real f, real w, int step_num,real dt) {
    if(AC_rk_cumulative_df)
    {
    	return f + dt*rk2_beta[step_num] * w
    }
    return f + rk2_beta[step_num] * w
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk2_final(real3 f,real3 w,int step_num, real dt){
  return real3( rk2_final(f.x,w.x,step_num,dt),
                rk2_final(f.y,w.y,step_num,dt),
                rk2_final(f.z,w.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_intermediate(Field f, real roc, int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
	    return roc
    }
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk3_alpha[step_num] * previous_value + roc * dt
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_intermediate(Field3 f, real3 roc, int step_num, real dt)
{
  return real3( rk3_intermediate(f.x,roc.x,step_num,dt),
                rk3_intermediate(f.y,roc.y,step_num,dt),
                rk3_intermediate(f.z,roc.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(Field f,int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
    	return previous(f) + dt*rk3_beta[step_num] * value(f)
    }
    return previous(f) + rk3_beta[step_num] * value(f)
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(Field f,int step_num) {
	return rk3_final(f,step_num,0.0)
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(Field3 f, int step_num,real dt){
  return real3( rk3_final(f.x,step_num,dt),
                rk3_final(f.y,step_num,dt),
                rk3_final(f.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(Field3 f, int step_num){
	return rk3_final(f,step_num,0.0)
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(real f, real w, int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
    	return f + dt*rk3_beta[step_num] * w
    }
    return f + rk3_beta[step_num] * w
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(real f, real w, int step_num) {
	return rk3_final(f,w,step_num,0.0)
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(real3 f,real3 w,int step_num, real dt){
  return real3( rk3_final(f.x,w.x,step_num,dt),
                rk3_final(f.y,w.y,step_num,dt),
                rk3_final(f.z,w.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_final(real3 f,real3 w,int step_num){
	return rk3_final(f,w,step_num,0.0)
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_intermediate(real w, real roc, int step_num, real dt) {
    // return rk_alpha[AC_step_number] * w + roc * AC_dt
    // This conditional has abysmal performance on AMD for some reason, better performance on NVIDIA than the workaround below

    //if step_num > 0 {
    //    return rk_alpha[step_num] * w + roc * AC_dt
    //} else {
    //    return roc * AC_dt
    //}
    if(AC_rk_cumulative_df)
    {
	    return roc*dt
    }
    return rk3_alpha[step_num] * w + roc * dt
}
/*--------------------------------------------------------------------------------------------------------------------------*/
inline rk3_intermediate(real3 w,real3 roc,int step_num,real dt){
  return real3( rk3_intermediate(w.x,roc.x,step_num,dt),
                rk3_intermediate(w.y,roc.y,step_num,dt),
                rk3_intermediate(w.z,roc.z,step_num,dt)
              )
}
/*--------------------------------------------------------------------------------------------------------------------------*/

/*--------------------------------------------------------------------------------------------------------------------------*/
// AC_rk_order 5 (2N scheme, same structure as rk3: w = alpha*w + dt*roc, f = f + beta*w)
inline rk5_intermediate(Field f, real roc, int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
	    return roc
    }
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk5_alpha[step_num] * previous_value + roc * dt
}
inline rk5_intermediate(Field3 f, real3 roc, int step_num, real dt)
{
  return real3( rk5_intermediate(f.x,roc.x,step_num,dt),
                rk5_intermediate(f.y,roc.y,step_num,dt),
                rk5_intermediate(f.z,roc.z,step_num,dt)
              )
}
inline rk5_final(Field f,int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
    	return previous(f) + dt*rk5_beta[step_num] * value(f)
    }
    return previous(f) + rk5_beta[step_num] * value(f)
}
inline rk5_final(Field3 f, int step_num,real dt){
  return real3( rk5_final(f.x,step_num,dt),
                rk5_final(f.y,step_num,dt),
                rk5_final(f.z,step_num,dt)
              )
}
inline rk5_final(real f, real w, int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
    	return f + dt*rk5_beta[step_num] * w
    }
    return f + rk5_beta[step_num] * w
}
inline rk5_final(real3 f,real3 w,int step_num, real dt){
  return real3( rk5_final(f.x,w.x,step_num,dt),
                rk5_final(f.y,w.y,step_num,dt),
                rk5_final(f.z,w.z,step_num,dt)
              )
}
inline rk5_intermediate_split_first(Field f, int step_num)
{
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk5_alpha[step_num] * previous_value
}

/*--------------------------------------------------------------------------------------------------------------------------*/
// AC_rk_order 13 (2N scheme, same structure as rk3: w = alpha*w + dt*roc, f = f + beta*w)
inline rk13_intermediate(Field f, real roc, int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
	    return roc
    }
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk13_alpha[step_num] * previous_value + roc * dt
}
inline rk13_intermediate(Field3 f, real3 roc, int step_num, real dt)
{
  return real3( rk13_intermediate(f.x,roc.x,step_num,dt),
                rk13_intermediate(f.y,roc.y,step_num,dt),
                rk13_intermediate(f.z,roc.z,step_num,dt)
              )
}
inline rk13_final(Field f,int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
    	return previous(f) + dt*rk13_beta[step_num] * value(f)
    }
    return previous(f) + rk13_beta[step_num] * value(f)
}
inline rk13_final(Field3 f, int step_num,real dt){
  return real3( rk13_final(f.x,step_num,dt),
                rk13_final(f.y,step_num,dt),
                rk13_final(f.z,step_num,dt)
              )
}
inline rk13_final(real f, real w, int step_num, real dt) {
    if(AC_rk_cumulative_df)
    {
    	return f + dt*rk13_beta[step_num] * w
    }
    return f + rk13_beta[step_num] * w
}
inline rk13_final(real3 f,real3 w,int step_num, real dt){
  return real3( rk13_final(f.x,w.x,step_num,dt),
                rk13_final(f.y,w.y,step_num,dt),
                rk13_final(f.z,w.z,step_num,dt)
              )
}
inline rk13_intermediate_split_first(Field f, int step_num)
{
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk13_alpha[step_num] * previous_value
}

const real rkf4_beta_coeffs = [1153189308089./22510343858157.,
                1772645290293./4653164025191.,
               -1672844663538./4480602732383.,
                2114624349019./3568978502595.,
                5198255086312./14908931495163.]
const real rkf4_bhat_coeffs = [   1016888040809./7410784769900.,
               11231460423587./58533540763752.,
               -1563879915014./6823010717585.,
                 606302364029./971179775848.,
                1097981568119./3980877426909.]
const real rkf4_alpha_coeffs =[ 970286171893./4311952581923.,
                6584761158862./12103376702013.,
                2251764453980./15575788980749.,
               26877169314380./34165994151039., 0.0]

rkf4_alpha(real f_beta, real roc, int step_num, real dt) {
    // explicit runge-kutta 4th vs 3rd order 3 register 5-step scheme
    fatal_error_message(AC_rk_order != 4, "Used rkf4_alpha but AC_rk_order is not 4!\n");
    return f_beta + rkf4_alpha_coeffs[step_num]*roc*dt
}
/*--------------------------------------------------------------------------------------------------------------------*/
rkf4_beta(real f_beta, real roc, int step_num, real dt) {
    // explicit runge-kutta 4th vs 3rd order 3 register 5-step scheme
    fatal_error_message(AC_rk_order != 4, "Used rkf4_beta but AC_rk_order is not 4!\n");
    return f_beta + rkf4_beta_coeffs[step_num]*roc*dt
}
/*--------------------------------------------------------------------------------------------------------------------*/
rkf4_alpha(real3 f_beta, real3 roc, int step_num, real dt) {
	return real3(
			rkf4_alpha(f_beta.x,roc.x,step_num,dt),
			rkf4_alpha(f_beta.y,roc.y,step_num,dt),
			rkf4_alpha(f_beta.z,roc.z,step_num,dt)
		    )
}
/*--------------------------------------------------------------------------------------------------------------------*/
rkf4_beta(real3 f_beta, real3 roc, int step_num, real dt) {
	return real3(
			rkf4_beta(f_beta.x,roc.x,step_num,dt),
			rkf4_beta(f_beta.y,roc.y,step_num,dt),
			rkf4_beta(f_beta.z,roc.z,step_num,dt)
		    )
}
/*--------------------------------------------------------------------------------------------------------------------*/
rkf4_error(real df, int step_num,real dt)
{
    	fatal_error_message(AC_rk_order != 4, "Used rkf4_error but AC_rk_order is not 4!\n");
	return dt*(rkf4_beta_coeffs[step_num] - rkf4_bhat_coeffs[step_num])*df
}
/*--------------------------------------------------------------------------------------------------------------------*/
rkf4_error(real3 df, int step_num, real dt)
{
	return 
		real3(
				rkf4_error(df.x,step_num,dt),
				rkf4_error(df.y,step_num,dt),
				rkf4_error(df.z,step_num,dt)
		     )
}
/*--------------------------------------------------------------------------------------------------------------------*/
rkf4_update(real df, int step_num, real dt, Field ERROR, Field BETA, Field F, reduce_dst, real maximum_error, real dt_ratio, real dt_epsi)
{
	error = rkf4_error(df,step_num,dt)
	if(step_num != 0)
	{
		error += ERROR
	}
	if(step_num == 0)
        {
        	write(BETA,rkf4_beta(F,df,step_num,dt))
		reduce_max(max(dt_ratio*abs(F),dt_epsi), reduce_dst)
        }
  	else if (step_num != 4)
  	{
  	      write(BETA,rkf4_beta(BETA,df,step_num,dt))
  	}
  	//Until the last step the 'proper' registers holds alpha
  	//Except in the last one we overwrite them with the beta update
  	//No need to write the error out for the last substep
	
	if (step_num  == 0)
	{
  	      write(F,rkf4_alpha(F,df,step_num,dt))
  	      write(ERROR,error)
	}
	else if (step_num != 4)
  	{
  	      write(F,rkf4_alpha(BETA,df,step_num,dt))
  	      write(ERROR,error)
  	}
  	else
  	{
  	      final = rkf4_beta(BETA,df,step_num,dt)
  	      write(F,final)
  	      
  	      real scal = max(abs(final),output_value(reduce_dst))
  	      return max(abs(error/scal),maximum_error)
  	} 
	return 0.0;
}
/*--------------------------------------------------------------------------------------------------------------------*/
rkf4_update(real3 df, int step_num, real dt, Field3 ERROR, Field3 BETA, Field3 F, reduce_dst_x, reduce_dst_y,reduce_dst_z,real maximum_error, real dt_ratio, real dt_epsi)
{
	error = rkf4_error(df,step_num,dt)
	if(step_num != 0)
	{
		error += ERROR
	}
	if(step_num == 0)
        {
        	write(BETA,rkf4_beta(F,df,step_num,dt))
		reduce_max(max(dt_ratio*abs(F.x),dt_epsi), reduce_dst_x)
		reduce_max(max(dt_ratio*abs(F.y),dt_epsi), reduce_dst_y)
		reduce_max(max(dt_ratio*abs(F.z),dt_epsi), reduce_dst_z)
        }
  	else if (step_num != 4)
  	{
  	      write(BETA,rkf4_beta(BETA,df,step_num,dt))
  	}
  	//Until the last step the 'proper' registers holds alpha
  	//Except in the last one we overwrite them with the beta update
  	//No need to write the error out for the last substep
	if (step_num == 0)
	{
  	      write(F,rkf4_alpha(F,df,step_num,dt))
  	      write(ERROR,error)
	}
	else if (step_num != 4)
  	{
  	      write(F,rkf4_alpha(BETA,df,step_num,dt))
  	      write(ERROR,error)
  	}
  	else
  	{
  	      final = rkf4_beta(BETA,df,step_num,dt)
  	      write(F,final)
  	      
  	      real scal = max(abs(final.x),output_value(reduce_dst_x))
  	      real new_maximum_error = max(abs(error.x/scal),maximum_error)
  	      scal = max(abs(final.y),output_value(reduce_dst_y))
  	      new_maximum_error = max(abs(error.y/scal),new_maximum_error)
  	      scal = max(abs(final.z),output_value(reduce_dst_z))
  	      new_maximum_error = max(abs(error.z/scal),new_maximum_error)
	      return new_maximum_error
  	} 
	return 0.0;
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk1_intermediate_split_first(Field f,int step_num)
{
	suppress_unused_warning(f)
	return 0.0
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk2_intermediate_split_first(Field f, int step_num)
{
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk2_alpha[step_num] * previous_value
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk3_intermediate_split_first(Field f, int step_num)
{
    previous_value = step_num > 0 ? previous(f) : 0.0;
    return rk3_alpha[step_num] * previous_value
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_intermediate_split_first(Field f, int step_num)
{
	if(!AC_rk_cumulative_df)
	{
		return 0.0
	}
	if(AC_rk_order == 1)
		return rk1_intermediate_split_first(f,step_num)
	else if(AC_rk_order == 2)
		return rk2_intermediate_split_first(f,step_num)
	else if(AC_rk_order == 3)
		return rk3_intermediate_split_first(f,step_num)
	else if(AC_rk_order == 5)
		return rk5_intermediate_split_first(f,step_num)
	else if(AC_rk_order == 13)
		return rk13_intermediate_split_first(f,step_num)
	else
		return 0.0;
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_intermediate_split_first(Field3 f, int step_num)
{
	if(!AC_rk_cumulative_df)
	{
		return real3(0.,0.,0.)
	}
	return (real3)
	{
		rk_intermediate_split_first(f.x,step_num),
		rk_intermediate_split_first(f.y,step_num),
		rk_intermediate_split_first(f.z,step_num)
	}
}
/*--------------------------------------------------------------------------------------------------------------------*/
/*
 A client can define AC_RK_SKIP_POINT (bool expression for the current vertex) to keep
 vertices unchanged by the time integration, e.g., the points of Pencil Code's coarsened
 rows near the poles which are not part of the coarse grid (they are interpolated).
*/
#ifndef AC_RK_SKIP_POINT
#define AC_RK_SKIP_POINT (false)
#endif
inline rk_intermediate(Field f, real df_in, int step_num, real dt)
{
	df = AC_RK_SKIP_POINT ? 0.0 : df_in
	if(AC_rk_order == 1)
		return rk1_intermediate(f,df,step_num,dt)
	else if(AC_rk_order == 2)
		return rk2_intermediate(f,df,step_num,dt)
	else if(AC_rk_order == 3)
		return rk3_intermediate(f,df,step_num,dt)
	else if(AC_rk_order == 5)
		return rk5_intermediate(f,df,step_num,dt)
	else if(AC_rk_order == 13)
		return rk13_intermediate(f,df,step_num,dt)
	else
	{
		fatal_error_message(true,"rk_intermediate: AC_rk_order not supported (1, 2, 3, 5 or 13)\n");
		return 0.0;
	}
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_intermediate(Field3 f, real3 df, int step_num, real dt)
{
	return real3(
			rk_intermediate(f.x,df.x,step_num,dt),
			rk_intermediate(f.y,df.y,step_num,dt),
			rk_intermediate(f.z,df.z,step_num,dt)
			)
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_final(Field f, int step_num, real dt)
{
	if(AC_rk_order == 1)
		return rk1_final(f,step_num)
	else if(AC_rk_order == 2)
		return rk2_final(f,step_num,dt)
	else if(AC_rk_order == 3)
		return rk3_final(f,step_num,dt)
	else if(AC_rk_order == 5)
		return rk5_final(f,step_num,dt)
	else if(AC_rk_order == 13)
		return rk13_final(f,step_num,dt)
	else 
		return 0.0;
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_final(Field f, real w, int step_num,real dt)
{
	if(AC_rk_order == 1)
		return rk1_final(f,w,step_num)
	else if(AC_rk_order == 2)
		return rk2_final(f,w,step_num,dt)
	else if(AC_rk_order == 3)
		return rk3_final(f,w,step_num,dt)
	else if(AC_rk_order == 5)
		return rk5_final(f,w,step_num,dt)
	else if(AC_rk_order == 13)
		return rk13_final(f,w,step_num,dt)
	else 
		return 0.0;
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_final(Field3 f, int step_num,real dt)
{
	if(AC_rk_order == 1)
		return rk1_final(f,step_num)
	else if(AC_rk_order == 2)
		return rk2_final(f,step_num,dt)
	else if(AC_rk_order == 3)
		return rk3_final(f,step_num,dt)
	else if(AC_rk_order == 5)
		return rk5_final(f,step_num,dt)
	else if(AC_rk_order == 13)
		return rk13_final(f,step_num,dt)
	else 
		return real3(0.0,0.0,0.0);
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_final(Field3 f, real3 w, int step_num,real dt)
{
	if(AC_rk_order == 1)
		return rk1_final(f,w,step_num)
	else if(AC_rk_order == 2)
		return rk2_final(f,w,step_num,dt)
	else if(AC_rk_order == 3)
		return rk3_final(f,w,step_num,dt)
	else if(AC_rk_order == 5)
		return rk5_final(f,w,step_num,dt)
	else if(AC_rk_order == 13)
		return rk13_final(f,w,step_num,dt)
	else 
		return real3(0.0,0.0,0.0);
}
/*--------------------------------------------------------------------------------------------------------------------*/
rk_number_of_substeps()
{
	if(AC_rk_order == 4)
	{
		return 5;
	}
	return AC_rk_order;
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_intermediate_update(Field f, real df, int step_num, real dt)
{
		write(f,rk_intermediate(f,df,step_num,dt))
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_intermediate_update(Field3 f, real3 df, int step_num, real dt)
{
		write(f,rk_intermediate(f,df,step_num,dt))
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_final_update(Field f, int step_num,real dt)
{
	write(f,rk_final(f,step_num,dt))
}
/*--------------------------------------------------------------------------------------------------------------------*/
inline rk_final_update(Field3 f, int step_num,real dt)
{
	write(f,rk_final(f,step_num,dt))
}
/*--------------------------------------------------------------------------------------------------------------------*/
rk_alpha(int substep)
{
	if(AC_rk_order == 1)
	{
	  return rk1_alpha[substep] 
	}
	else if(AC_rk_order == 2)
	{
	  return rk2_alpha[substep] 
	}
	else if(AC_rk_order == 5)
	{
	  return rk5_alpha[substep] 
	}
	else if(AC_rk_order == 13)
	{
	  return rk13_alpha[substep] 
	}
	return rk3_alpha[substep] 
}
/*--------------------------------------------------------------------------------------------------------------------*/
rk_beta(int substep)
{
	if(AC_rk_order == 1)
	{
	  return rk1_beta[substep] 
	}
	else if(AC_rk_order == 2)
	{
	  return rk2_beta[substep] 
	}
	else if(AC_rk_order == 5)
	{
	  return rk5_beta[substep] 
	}
	else if(AC_rk_order == 13)
	{
	  return rk13_beta[substep] 
	}
	return rk3_beta[substep] 
}
/*--------------------------------------------------------------------------------------------------------------------*/
