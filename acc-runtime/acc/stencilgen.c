// clang-format off
/**
  Code generator for unrolling and reordering memory accesses

  Key structures:
    
      stencils

      int stencils_accessed[kernel][field][stencil]: Set if `stencil` accessed for `field` in `kernel`
      char* stencils[stencil][depth][height][width]: contains the expression to compute the stencil coefficient

      char* stencil_unary_ops[stencil]: contains the function name of the unary operation used to process `stencil`
      char* stencil_binary_ops[stencil]: contains the function name of the binary operation used to process `stencil`

      A stencil is defined (formally) as

        f: R -> R       | Map operator
        g: R^{|s|} -> R | Reduce operator
        p: stencil points
        w: stencil element weights (coefficients)

        f(p_i) = ...
        s_i = w_i f(p_i)
        g(s) = ...

        For example for an ordinary stencil
        f(p_i) = p_i
        g(s) = sum_{i=1}^{|s|} s_i = sum s_i

      Alternatively by recursion
        G(p_0) = w_i f(p_0)
        G(p_i) = g(w_i f(p_i), G(p_{i-1}))

      Could also simplify notation by incorporating w into f

      CS view:
        res = f(p[0])
        for i in 1,len(p):
          res = g(f(p[i]), res)
*/
// clang-format on
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "acreal.h"
#include "builtin_enums.h"
#include "implementation.h"
#include "vecs.h"
#include "warp_reduce.h"

// OM: These types are needed because we cannot include "host_datatypes.h" due
// to it requiring API-specific headers which are not made available when
// compiling using ACC.
typedef struct int3
{
	int x,y,z;
} int3;

#define ONE_DIMENSIONAL_PROFILE (1 << 20)
#define TWO_DIMENSIONAL_PROFILE (1 << 21)
typedef enum {
	PROFILE_NONE = 0,
	PROFILE_X  = (1 << 0) | ONE_DIMENSIONAL_PROFILE,
	PROFILE_Y  = (1 << 1) | ONE_DIMENSIONAL_PROFILE,
	PROFILE_Z  = (1 << 2) | ONE_DIMENSIONAL_PROFILE,
	PROFILE_XY = (1 << 3) | TWO_DIMENSIONAL_PROFILE,
	PROFILE_XZ = (1 << 4) | TWO_DIMENSIONAL_PROFILE,
	PROFILE_YX = (1 << 5) | TWO_DIMENSIONAL_PROFILE,
	PROFILE_YZ = (1 << 6) | TWO_DIMENSIONAL_PROFILE,
	PROFILE_ZX = (1 << 7) | TWO_DIMENSIONAL_PROFILE,
	PROFILE_ZY = (1 << 8) | TWO_DIMENSIONAL_PROFILE,
} AcProfileType;
#include "profiles_info.h"
#undef ONE_DIMENSIONAL_PROFILE
#undef TWO_DIMENSIONAL_PROFILE

// clang-format off
#include "user_typedefs.h"
#include "user_defines.h"
// clang-format on

#include "stencilgen.h"

// clang-format off
#include "stencil_accesses.h"
#include "3d_caching_implementations.h"
#include "mem_access_helper_funcs.h"
#include "profile_reduce_block_loops.h"
// clang-format on

#include "kernel_static_info.h"
#include "stencilgen_calling_info.h"
#include "kernel_helper_lambdas.h"

//TP: the helper lambdas referenced by the kernel being generated (see kernel_helper_lambdas.h), NULL if not known
//    (not generating a single kernel or the file is missing), in which case all helpers are emitted as before
static char* kernel_helper_references = NULL;
static void
load_kernel_helper_references(const int curr_kernel)
{
	FILE* fp = fopen(AC_KERNEL_HELPER_REFERENCES_FILE, "r");
	if(!fp) return;
	char* line = NULL;
	size_t capacity = 0;
	int kernel = 0;
	ssize_t len;
	while((len = getline(&line, &capacity, fp)) >= 0)
	{
		if(kernel++ != curr_kernel) continue;
		if(len > 0 && line[len-1] == '\n') line[len-1] = '\0';
		//TP: padded with spaces to find whole names with strstr
		kernel_helper_references = malloc(strlen(line) + 3);
		sprintf(kernel_helper_references, " %s ", line);
		break;
	}
	free(line);
	fclose(fp);
}
//TP: whether the kernel references the helper lambda name directly (not through an other helper)
static bool
kernel_references(const char* name)
{
	if(!kernel_helper_references) return true;
	char padded[256];
	snprintf(padded, sizeof(padded), " %s ", name);
	return strstr(kernel_helper_references, padded) != NULL;
}

static const int AC_STENCIL_CALL = (1 << 2);
//TP: set together with AC_STENCIL_CALL if the stencil is called on the field only in the hoisted iteration-specific calls of long rolled loops (see loop_hoisting.h)
static const int AC_STENCIL_DYNAMIC_CALL = (1 << 3);
//TP: set in previous_accessed if all previous() calls on the field are inside long rolled loops and the field is not written before them,
//    then the previous value is read at the call instead of being preloaded at the start of the kernel (see loop_hoisting.h)
static const int AC_PREVIOUS_DYNAMIC_CALL = (1 << 3);
static bool stencil_reads_use_base_pointer(const int curr_kernel);
bool has_buffered_writes(const char* kernel_name);

//TP: a stencil called on a field only in the hoisted calls of long rolled loops is computed on demand at the call
//    instead of being preloaded at the start of the kernel, so that the working set is that of one iteration.
//    Not done if the stencil is read from shared memory or if it is the value stencil of a written field
//    since the preloaded value doubles as the buffer for buffered writes.
static bool
stencil_computed_on_demand(const int curr_kernel, const int field, const int stencil)
{
	if(field >= NUM_ALL_FIELDS) return false;
	if(!(stencils_accessed[curr_kernel][field][stencil] & AC_STENCIL_DYNAMIC_CALL)) return false;
	if(stencil_is_pair[stencil]) return false;
	if(stencil == 0 && write_called[curr_kernel][field] && has_buffered_writes(kernel_names[curr_kernel])) return false;
	return stencil_reads_use_base_pointer(curr_kernel);
}

void
print_warp_reduce_func(const char* datatype, const char* define_name, const ReduceOp op);

#if AC_USE_HIP
const char* ffs_string = "__ffsll";
#else
const char* ffs_string = "__ffs";
#endif


void
raise_error(const char* str)
{
  // Make sure the error does not go unnoticed
  //
  // It is not clear how the CMake building process
  // could be stopped if a part of code generation
  // fails but an infinite loop is an easy and
  // effective way to inform the user something went wrong
  while (1)
    fprintf(stderr, "FATAL ERROR: %s\n", str);
  exit(EXIT_FAILURE);
}

const char*
get_field_precision(const int field)
{
	if(vtxbuf_precision[field] == AC_SINGLE_PRECISION) return "float";
	if(vtxbuf_precision[field] == AC_HALF_PRECISION) return "__half";
	return "AcReal";
}
const char*
get_ptr_type(const int field)
{
	if(vtxbuf_precision[field] == AC_SINGLE_PRECISION) return "float*";
	if(vtxbuf_precision[field] == AC_HALF_PRECISION) return "__half*";
	return "AcReal*";
}

void
gen_stencil_definitions(bool gen_analysis)
{
  if (!NUM_ALL_FIELDS)
  {
    raise_error("Must declare at least one Field in the DSL code!");
  }

  if (!NUM_STENCILS)
  {
    raise_error("Must declare at least one Stencil in the DSL code!");
  }

  if (gen_analysis) {
    //TP: the analysis kernels are host C++ and the stencils are always initially NaNs (see below)
    //    so fill them at static initialization time instead of spelling out NUM_STENCILS*STENCIL_DEPTH*STENCIL_HEIGHT*STENCIL_WIDTH initializers.
    //    The dense initializer (multiple MBs after the expansion of NAN) was included in every analysis translation unit and made up most of their compilation time
    printf(
        "static __device__ __attribute__((unused)) AcReal "
        "stencils[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH];\n"
        "[[maybe_unused]] static const bool stencils_are_initialized = [](){\n"
        "  AcReal* coeffs = &stencils[0][0][0][0];\n"
        "  for(size_t i = 0; i < sizeof(stencils)/sizeof(AcReal); ++i)\n"
        "    coeffs[i] = AcReal(NAN);\n"
        "  return true;\n"
        "}();\n");
  }
  else {
  printf(
      "__device__ __attribute__((unused)) /*const*/ AcReal /*__restrict__*/ "
      "stencils[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH]={\n");
  for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
    printf("  {\n");
    for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
      printf("    {\n");
      for (int height = 0; height < STENCIL_HEIGHT; ++height) {
        printf("      { ");
        for (int width = 0; width < STENCIL_WIDTH; ++width) {
          // const char* coeff = stencils[stencil][depth][height][width];
          // printf("%s,",coeff && !strstr(coeff,"DCONST") ? coeff :
          // "AcReal(NAN)"); TP: always have initially nans in the stencils to
          // ensure stencils are always loaded at runtime
          printf("AcReal(NAN), ");
        }
        printf("},\n");
      }
      printf("    },\n");
    }
    printf("  },\n");
  }
    printf("};");
  }
  FILE* stencil_coeffs_file= fopen("coeffs.h", "w");
  fprintf(stencil_coeffs_file,
      "AcReal "
      "stencils[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT][STENCIL_WIDTH]={");
  for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
    fprintf(stencil_coeffs_file,"{");
    for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
      fprintf(stencil_coeffs_file,"{");
      for (int height = 0; height < STENCIL_HEIGHT; ++height) {
        fprintf(stencil_coeffs_file,"{");
        for (int width = 0; width < STENCIL_WIDTH; ++width) {
          fprintf(stencil_coeffs_file,"%s,", dynamic_coeffs[stencil][depth][height][width]
                            ? dynamic_coeffs[stencil][depth][height][width]
                            : "0");
        }
        fprintf(stencil_coeffs_file,"},");
      }
      fprintf(stencil_coeffs_file,"},");
    }
    fprintf(stencil_coeffs_file,"},");
  }
  fprintf(stencil_coeffs_file,"};");
  fclose(stencil_coeffs_file);
}

int
get_num_reduced_profiles(const AcProfileType prof_type, const int kernel)
{
	int res = 0;
    	for(int i = 0; i < NUM_PROFILES; ++i)
	    res += (reduced_profiles[kernel][i] && prof_types[i] == prof_type);
	return res;
}

int
get_num_reduced_vars(const int N, const int* arr, const ReduceOp op)
{
	int res = 0;
	for(int i = 0; i < N; ++i) res += ((ReduceOp)arr[i] == op);
	return res;
}

bool is_raytracing_kernel(const int curr_kernel)
{
	for(int ray = 0; ray < NUM_RAYS; ++ray)
	{
		for(int field = 0; field < NUM_ALL_FIELDS; ++field)
		{
			if(incoming_ray_value_accessed[curr_kernel][field][ray]) return true;
			if(outgoing_ray_value_accessed[curr_kernel][field][ray]) return true;
		}
	}
	return false;
}
bool kernel_accesses_ray_direction(const int curr_kernel, const int3 ray_match)
{
	for(int ray = 0; ray < NUM_RAYS; ++ray)
	{
		for(int field = 0; field < NUM_ALL_FIELDS; ++field)
		{
			if(incoming_ray_value_accessed[curr_kernel][field][ray])
			{
				if(ray_match.x != 0 && ray_match.x == ray_directions[ray].x) return true;
				if(ray_match.y != 0 && ray_match.y == ray_directions[ray].y) return true;
				if(ray_match.z != 0 && ray_match.z == ray_directions[ray].z) return true;
			}
		}
	}
	return false;
}

bool
accesses_forward_ray(const int curr_kernel)
{
	return kernel_accesses_ray_direction(curr_kernel,(int3){0,0,1});
}


bool
accesses_backwards_ray(const int curr_kernel)
{
	return kernel_accesses_ray_direction(curr_kernel,(int3){0,0,-1});
}

bool
accesses_z_ray(const int curr_kernel)
{
	return accesses_forward_ray(curr_kernel) || accesses_backwards_ray(curr_kernel);
}

bool
accesses_x_right_ray(const int curr_kernel)
{
	return kernel_accesses_ray_direction(curr_kernel,(int3){1,0,0});
}

bool
accesses_x_left_ray(const int curr_kernel)
{
	return kernel_accesses_ray_direction(curr_kernel,(int3){-1,0,0});
}

bool
accesses_x_ray(const int curr_kernel)
{
	return kernel_accesses_ray_direction(curr_kernel,(int3){1,0,0}) || kernel_accesses_ray_direction(curr_kernel,(int3){-1,0,0});
}

int
n_raytracing_directions(const int curr_kernel)
{
	int n_dir = 0;
	n_dir += accesses_x_ray(curr_kernel);
	n_dir += kernel_accesses_ray_direction(curr_kernel,(int3){0,1,0}) || kernel_accesses_ray_direction(curr_kernel,(int3){0,-1,0});
	n_dir += kernel_accesses_ray_direction(curr_kernel,(int3){0,0,1}) || kernel_accesses_ray_direction(curr_kernel,(int3){0,0,-1});
	return n_dir;
}
bool
is_coop_raytracing_kernel(const int curr_kernel)
{
	return is_raytracing_kernel(curr_kernel) && (n_raytracing_directions(curr_kernel) > 1);
}

const bool SHARED_MEM_Z_RAYS = false;

void
gen_raytracing_step_loop(const int curr_kernel)
{
	  const int n_dir = n_raytracing_directions(curr_kernel);
	  if(kernel_accesses_ray_direction(curr_kernel,(int3){0,0,1}))
	  {
	    if(SHARED_MEM_Z_RAYS) printf("int shared_mem_z_index = VAL(AC_z_ray_shared_mem_block_size)-1;");
	    printf("for(int current_block_idx_z = 0; current_block_idx_z < VAL(AC_nlocal).z; ++current_block_idx_z) {");
	    if(n_dir > 1) printf("if(current_block_idx_z > 0) ac_coop_grid.sync();");
	    if(SHARED_MEM_Z_RAYS) printf("shared_mem_z_index++;");
	  }
	  else if(kernel_accesses_ray_direction(curr_kernel,(int3){0,0,-1}))
	  {
	    if(SHARED_MEM_Z_RAYS) printf("int shared_mem_z_index = VAL(AC_z_ray_shared_mem_block_size)-1;");
	    printf( "for(int current_block_idx_z = VAL(AC_nlocal).z-1; current_block_idx_z >= 0; --current_block_idx_z) {");
	    if(n_dir > 1) printf("if(current_block_idx_z < VAL(AC_nlocal).z-1) ac_coop_grid.sync();");
	    if(SHARED_MEM_Z_RAYS) printf("shared_mem_z_index++;");
	  }

	  else if(kernel_accesses_ray_direction(curr_kernel,(int3){0,1,0}))
	  {
	    printf("for(int current_block_idx_y = 0; current_block_idx_y < VAL(AC_nlocal).y; ++current_block_idx_y) {");
	    if(n_dir > 1) printf(
	  	  "if(current_block_idx_y > 0) ac_coop_grid.sync();"
		  );
	  }
	  else if(kernel_accesses_ray_direction(curr_kernel,(int3){0,-1,0}))
	  {
	    printf("for(int current_block_idx_y = VAL(AC_nlocal).y-1; current_block_idx_y >= 0; --current_block_idx_y) {");
	    if(n_dir > 1) printf("if(current_block_idx_y < VAL(AC_nlocal).y-1) ac_coop_grid.sync();"
		  );
	  }

	  else if(kernel_accesses_ray_direction(curr_kernel,(int3){1,0,0}))
	  {
	    printf("int shared_mem_x_index = VAL(AC_x_ray_shared_mem_block_size)-1;");
	    printf("for(int current_block_idx_x = 0; current_block_idx_x <= VAL(AC_nlocal).x; ++current_block_idx_x) {");
	    if(n_dir > 1) printf("if(current_block_idx_x > 0) ac_coop_grid.sync();");
	    printf("shared_mem_x_index++;");
	  }
	  else if(kernel_accesses_ray_direction(curr_kernel,(int3){-1,0,0}))
	  {
	    printf("int shared_mem_x_index = VAL(AC_x_ray_shared_mem_block_size)-1;");
	    printf("for(int current_block_idx_x = VAL(AC_nlocal).x-1; current_block_idx_x >= -1; --current_block_idx_x) {");
	    if(n_dir > 1) printf("if(current_block_idx_x > 0) ac_coop_grid.sync();");
	    printf("shared_mem_x_index++;");
	  }
}
void
gen_raytracing_sliding_loops(const int curr_kernel)
{
	  const bool kernel_accesses_x_rays = kernel_accesses_ray_direction(curr_kernel,(int3){1,0,0}) || kernel_accesses_ray_direction(curr_kernel,(int3){-1,0,0});
	  const bool kernel_accesses_y_rays = kernel_accesses_ray_direction(curr_kernel,(int3){0,1,0}) || kernel_accesses_ray_direction(curr_kernel,(int3){0,-1,0});
	  const bool kernel_accesses_z_rays = kernel_accesses_ray_direction(curr_kernel,(int3){0,0,1}) || kernel_accesses_ray_direction(curr_kernel,(int3){0,0,-1});
	  const int n_dir = n_raytracing_directions(curr_kernel);

	  if(kernel_accesses_z_rays)
	  {
	    if(n_dir > 1)
	    	printf(
	         "for(int current_block_idx_x = 0; current_block_idx_x < VAL(AC_raytracing_block_factors).x; ++current_block_idx_x){"
	         "for(int current_block_idx_y = 0; current_block_idx_y < VAL(AC_raytracing_block_factors).y; ++current_block_idx_y){"
	  	  );
	    else
		    printf("const int current_block_idx_x = 0; const int current_block_idx_y = 0;\n");

	  }

	  else if(kernel_accesses_y_rays)
	  {
	    if(n_dir > 1)
	    	printf(
	         "for(int current_block_idx_z = 0; current_block_idx_z < VAL(AC_raytracing_block_factors).z; ++current_block_idx_z){"
	         "for(int current_block_idx_x = 0; current_block_idx_x < VAL(AC_raytracing_block_factors).x; ++current_block_idx_x){"
	        );
	    else
		    printf("const int current_block_idx_z = 0; const int current_block_idx_x = 0;\n");
	  }

	  else if(kernel_accesses_x_rays)
	  {
	    if(n_dir > 1)
	     	printf(
	         "for(int current_block_idx_z = 0; current_block_idx_z < VAL(AC_raytracing_block_factors).z; ++current_block_idx_z){"
	         "for(int current_block_idx_y = 0; current_block_idx_y < VAL(AC_raytracing_block_factors).y; ++current_block_idx_y){"
	          );
	    else
	    {
		    printf("const int current_block_idx_z = 0; const int current_block_idx_y = 0;\n");
	    }
	  }
	  if(n_dir <= 1) 
	  {
		  printf("{"
			 "{");
	  }
}

void
gen_warp_id()
{
#if AC_USE_HIP
        	printf("const size_t warp_id = rocprim__warpId();");
#else
		printf("const size_t warp_id = (threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.x*blockDim.y) / warp_size;");
#endif
}
void
gen_lane_id()
{
	printf("const size_t lane_id = (threadIdx.x + threadIdx.y*blockDim.x + threadIdx.z*blockDim.x*blockDim.y) %% warp_size;");
}
void
gen_warp_out_index()
{
	printf("const int warps_per_block = (blockDim.x*blockDim.y*blockDim.z + warp_size -1)/warp_size;");
	printf("const int block_id = blockIdx.x + blockIdx.y*gridDim.x + blockIdx.z*gridDim.x*gridDim.y;");
	printf("[[maybe_unused]] const int warp_out_index =  vba.reduce_offset + warp_id + block_id*warps_per_block;");
}

//TP: the block loops of kernels whose reduced profiles all keep only the outer axis (see x_inner_block_loops_outer_axis):
//      for(outer) { partial sums; for(middle) { for(x) { body } } AC_INTERNAL_after_inner_block_loops(); }
//    The body only accumulates into the partial sums of the thread, which thus sum over both the middle loop and the x loop.
//    The trip counts of the loops are the same for the whole thread block, so all threads of a warp reach AC_INTERNAL_after_inner_block_loops
//    together and the warp reduction there is over full warps. Threads without points in the domain hold zeros.
//    The slot of the thread is its position without the loop offsets of the summed axes, like the y and z slots of the default order
static void
gen_x_inner_block_loops(const int curr_kernel, const char outer_axis)
{
	const char middle_axis = outer_axis == 'z' ? 'y' : 'z';
	const AcProfileType type = outer_axis == 'z' ? PROFILE_Z : PROFILE_Y;
	printf("for(int current_block_idx_%c = 0; current_block_idx_%c < AC_INTERNAL_block_loop_end_%c; ++current_block_idx_%c) {",outer_axis,outer_axis,outer_axis,outer_axis);
	for(int i = 0; i < NUM_PROFILES; ++i)
	{
		if(!reduced_profiles[curr_kernel][i] || prof_types[i] != type) continue;
		printf("AcReal %s_reduce_output{0.0};",profile_names[i]);
	}
	printf("[[maybe_unused]] const auto AC_INTERNAL_after_inner_block_loops = [&](){");
	//TP: the thread position without loop offsets for the summed axes and with the loop offset for the kept axis
	printf("const int3 AC_INTERNAL_slot_pos = (int3){"
	       "static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x),"
	       "static_cast<int>(threadIdx.y + %s * blockDim.y),"
	       "static_cast<int>(threadIdx.z + %s * blockDim.z),"
	       "};",
	       outer_axis == 'y' ? "(blockIdx.y + current_block_idx_y*gridDim.y)" : "blockIdx.y",
	       outer_axis == 'z' ? "(blockIdx.z + current_block_idx_z*gridDim.z)" : "blockIdx.z");
	//TP: in the warp path all lanes have the same y and z (tpb.x is a multiple of the warp size), so it is enough that the leader is in the domain
	printf("const bool AC_INTERNAL_slot_in_domain = "
	       "start.x + AC_INTERNAL_slot_pos.x - (int)(blockDim.x %% warp_size == 0 ? lane_id : 0) < end.x && "
	       "start.y + AC_INTERNAL_slot_pos.y < end.y && start.z + AC_INTERNAL_slot_pos.z < end.z;");
	const char* scratchpad_idx_rest = outer_axis == 'z'
		? "vba.reduction_tile.x*(start.y - NGHOST + AC_INTERNAL_slot_pos.y + vba.reduction_tile.y*(start.z + AC_INTERNAL_slot_pos.z))"
		: "vba.reduction_tile.x*((start.y + AC_INTERNAL_slot_pos.y) + VAL(AC_mlocal).y*(start.z - NGHOST + AC_INTERNAL_slot_pos.z))";
	printf("if(blockDim.x %% warp_size != 0) {");
	printf("if(AC_INTERNAL_slot_in_domain) {");
	for(int i = 0; i < NUM_PROFILES; ++i)
	{
		if(!reduced_profiles[curr_kernel][i] || prof_types[i] != type) continue;
		printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(%s)][start.x - NGHOST + AC_INTERNAL_slot_pos.x + %s] = %s_reduce_output;",
				profile_names[i],scratchpad_idx_rest,profile_names[i]);
	}
	printf("}");
	printf("}");
	printf("else {");
#if AC_USE_HIP
	printf("AC_INTERNAL_active_threads = __ballot(1);");
#else
	printf("AC_INTERNAL_active_threads = __ballot_sync(0xffffffff,1);");
#endif
	printf("AC_INTERNAL_active_threads_are_contiguos = true;");
	printf("AC_INTERNAL_all_threads_active = true;");
	for(int i = 0; i < NUM_PROFILES; ++i)
	{
		if(!reduced_profiles[curr_kernel][i] || prof_types[i] != type) continue;
		printf("{");
		printf("const AcReal reduce_res = warp_reduce_sum_real(%s_reduce_output);",profile_names[i]);
		printf("if(lane_id == warp_leader_id && AC_INTERNAL_slot_in_domain) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(%s)][(start.x - VAL(AC_nmin).x + AC_INTERNAL_slot_pos.x)/warp_size + %s] = reduce_res;",
				profile_names[i],scratchpad_idx_rest);
		printf("}");
	}
	printf("}");
	printf("};");
	printf("for(int current_block_idx_%c = 0; current_block_idx_%c < AC_INTERNAL_block_loop_end_%c; ++current_block_idx_%c) {",middle_axis,middle_axis,middle_axis,middle_axis);
	printf("for(int current_block_idx_x = 0; current_block_idx_x < AC_INTERNAL_block_loop_end_x; ++current_block_idx_x) {");
  	printf("const dim3 current_block_idx = {"
			"blockIdx.x + current_block_idx_x*gridDim.x," 
			"blockIdx.y + current_block_idx_y*gridDim.y," 
			"blockIdx.z + current_block_idx_z*gridDim.z," 
			"};");
}

void
gen_kernel_block_loops(const int curr_kernel)
{
  printf(
	"#include \"kernel_user_non_scalar_constants.h\"\n"
	"#include \"kernel_user_builtin_non_scalar_constants.h\"\n"
	 );
  if (AC_CPU_BUILD)
  {
	  if(is_raytracing_kernel(curr_kernel))
	  {
		if(kernel_accesses_ray_direction(curr_kernel,(int3){0,0,-1}))
		{
		  printf(
			 "for(int threadIdx_z = end.z-start.z-1; threadIdx_z >= 0; --threadIdx_z){"
		         "for(int threadIdx_x = 0; threadIdx_x < end.x-start.x; ++threadIdx_x){"
			 "for(int threadIdx_y = 0; threadIdx_y < end.y-start.y; ++threadIdx_y){"
			);
		}
		else if(kernel_accesses_ray_direction(curr_kernel,(int3){0,0,+1}))
		{
		  printf(
			 "for(int threadIdx_z = 0; threadIdx_z < end.z-start.z; ++threadIdx_z){"
		         "for(int threadIdx_x = 0; threadIdx_x < end.x-start.x; ++threadIdx_x){"
			 "for(int threadIdx_y = 0; threadIdx_y < end.y-start.y; ++threadIdx_y){"
			);
		}
		else if(kernel_accesses_ray_direction(curr_kernel,(int3){0,-1,0}))
		{
		  printf(
			 "for(int threadIdx_y = end.y-start.y-1; threadIdx_y >= 0; --threadIdx_y){"
		         "for(int threadIdx_x = 0; threadIdx_x < end.x-start.x; ++threadIdx_x){"
			 "for(int threadIdx_z = 0; threadIdx_z < end.z-start.z; ++threadIdx_z){"
			);
		}
		else if(kernel_accesses_ray_direction(curr_kernel,(int3){0,+1,0}))
		{
		  printf(
			 "for(int threadIdx_y = 0; threadIdx_y < end.y-start.y; ++threadIdx_y){"
		         "for(int threadIdx_x = 0; threadIdx_x < end.x-start.x; ++threadIdx_x){"
			 "for(int threadIdx_z = 0; threadIdx_z < end.z-start.z; ++threadIdx_z){"
			);
		}
		else if(kernel_accesses_ray_direction(curr_kernel,(int3){-1,0,0}))
		{
		  printf(
		         "for(int threadIdx_x = end.x-start.x-1; threadIdx_x >= 0; --threadIdx_x){"
			 "for(int threadIdx_y = 0; threadIdx_y < end.y-start.y; ++threadIdx_y){"
			 "for(int threadIdx_z = 0; threadIdx_z < end.z-start.z; ++threadIdx_z){"
			);
		}
		else if(kernel_accesses_ray_direction(curr_kernel,(int3){+1,0,0}))
		{
		  printf(
		         "for(int threadIdx_x = 0; threadIdx_x < end.x-start.x; ++threadIdx_x){"
			 "for(int threadIdx_y = 0; threadIdx_y < end.y-start.y; ++threadIdx_y){"
			 "for(int threadIdx_z = 0; threadIdx_z < end.z-start.z; ++threadIdx_z){"
			);
		}
		//TP: no tiling for ray kernels
		printf(
		       "{"
		       "{"
		       "{"
		      );
	  }
	  else
	  {
		  const int BX = XBLOCK_SIZE;
		  const int BY = YBLOCK_SIZE;
		  const int BZ = ZBLOCK_SIZE;
		  printf(
			 "for(int bz = 0; bz < end.z-start.z; bz +=%d){"
			 "for(int by = 0; by < end.y-start.y; by +=%d){"
		         "for(int bx = 0; bx < end.x-start.x; bx +=%d){"
			 ,BZ,BY,BX
			);
		  if(BX == 1 &&  BY == 1 && BZ == 1)
		  {
			  printf(
				 "{"
				 "{"
				 "{"
				 "const int& threadIdx_z = bz;"
				 "const int& threadIdx_y = by;"
				 "const int& threadIdx_x = bx;"
				);
		  }
		  else
		  {
			  printf(
				 "for(int threadIdx_z = bz; threadIdx_z < min(bz+%d,end.z-start.z); ++threadIdx_z){"
				 "for(int threadIdx_y = by; threadIdx_y < min(by+%d,end.y-start.y); ++threadIdx_y){"
			         "for(int threadIdx_x = bx; threadIdx_x < min(bx+%d,end.x-start.x); ++threadIdx_x){"
				 ,BZ,BY,BX
				);
		  }

	  }
	  printf("[[maybe_unused]] const int3 threadIdx = (int3){threadIdx_x,threadIdx_y,threadIdx_z};");
  	  printf("const dim3 current_block_idx = blockIdx;");
	  return;
  }
  if(AC_USE_HIP) printf("[[maybe_unused]] constexpr size_t warp_size = rocprim__warpSize();");
  else           printf("[[maybe_unused]] constexpr size_t warp_size = 32;");
  if(kernel_calls_reduce[curr_kernel] && (kernel_has_block_loops(curr_kernel) || BUFFERED_REDUCTIONS))
  {
		for(int i = 0; i < NUM_REAL_OUTPUTS; ++i)
		{
			if(reduced_reals[curr_kernel][i] == REDUCE_SUM)
				printf("[[maybe_unused]] AcReal %s_reduce_output = 0.0;",real_output_names[i]);
			if(reduced_reals[curr_kernel][i] == REDUCE_MIN)
				printf("[[maybe_unused]] AcReal %s_reduce_output = AC_REAL_MAX;",real_output_names[i]);
			if(reduced_reals[curr_kernel][i] == REDUCE_MAX)
				printf("[[maybe_unused]] AcReal %s_reduce_output = -AC_REAL_MAX;",real_output_names[i]);
		}
		for(int i = 0; i < NUM_INT_OUTPUTS; ++i)
		{
			if(reduced_ints[curr_kernel][i] == REDUCE_SUM)
				printf("[[maybe_unused]] int %s_reduce_output = 0.0;",int_output_names[i]);
			if(reduced_ints[curr_kernel][i] == REDUCE_MIN)
				printf("[[maybe_unused]] int %s_reduce_output = INT_MAX;",int_output_names[i]);
			if(reduced_ints[curr_kernel][i] == REDUCE_MAX)
				printf("[[maybe_unused]] int %s_reduce_output = -INT_MAX;",int_output_names[i]);
		}
#if AC_DOUBLE_PRECISION
		for(int i = 0; i < NUM_FLOAT_OUTPUTS; ++i)
		{
			if(reduced_floats[curr_kernel][i] == REDUCE_SUM)
				printf("[[maybe_unused]] float %s_reduce_output = 0.0;",float_output_names[i]);
			if(reduced_floats[curr_kernel][i] == REDUCE_MIN)
				printf("[[maybe_unused]] float %s_reduce_output = FLT_MAX;",float_output_names[i]);
			if(reduced_floats[curr_kernel][i] == REDUCE_MAX)
				printf("[[maybe_unused]] float %s_reduce_output = -FLT_MAX;",float_output_names[i]);
		}
#endif
	{
		if(kernel_has_block_loops(curr_kernel) && !AC_CPU_BUILD)
	    		printf("[[maybe_unused]] constexpr size_t warp_leader_id  = 0;");
		gen_lane_id();
		//TP: warp_id and warp_out_index only address the scalar reduction scratchpads, profile reductions use their own indexes
		if(kernel_reduces_scalar(curr_kernel))
		{
			gen_warp_id();
			gen_warp_out_index();
		}
       #if AC_USE_HIP
	        printf("[[maybe_unused]] auto AC_INTERNAL_active_threads = __ballot(1);");
       #else
	        printf("[[maybe_unused]] auto AC_INTERNAL_active_threads = __ballot_sync(0xffffffff,1);");
       #endif
    		printf("[[maybe_unused]] bool AC_INTERNAL_active_threads_are_contiguos = !(AC_INTERNAL_active_threads & (AC_INTERNAL_active_threads+1));");
    		//TP: if all threads are active can skip checks checking if target tid is active in reductions
    		printf("[[maybe_unused]] bool AC_INTERNAL_all_threads_active = AC_INTERNAL_active_threads+1 == 0;");
  		print_warp_reduce_func("AcReal", "real", REDUCE_SUM);
		if(get_num_reduced_vars(NUM_REAL_OUTPUTS,reduced_reals[curr_kernel],REDUCE_MIN)) print_warp_reduce_func("AcReal", "real", REDUCE_MIN);
		if(get_num_reduced_vars(NUM_REAL_OUTPUTS,reduced_reals[curr_kernel],REDUCE_MAX)) print_warp_reduce_func("AcReal", "real", REDUCE_MAX);

		if(get_num_reduced_vars(NUM_INT_OUTPUTS,reduced_ints[curr_kernel],REDUCE_SUM))   print_warp_reduce_func("int", "int", REDUCE_SUM);
		if(get_num_reduced_vars(NUM_INT_OUTPUTS,reduced_ints[curr_kernel],REDUCE_MIN))   print_warp_reduce_func("int", "int", REDUCE_MIN);
		if(get_num_reduced_vars(NUM_INT_OUTPUTS,reduced_ints[curr_kernel],REDUCE_MAX))   print_warp_reduce_func("int", "int", REDUCE_MAX);
#if AC_DOUBLE_PRECISION
		if(get_num_reduced_vars(NUM_FLOAT_OUTPUTS,reduced_floats[curr_kernel], REDUCE_SUM)) print_warp_reduce_func("float", "float", REDUCE_SUM);
		if(get_num_reduced_vars(NUM_FLOAT_OUTPUTS,reduced_floats[curr_kernel], REDUCE_MIN)) print_warp_reduce_func("float", "float", REDUCE_MIN);
		if(get_num_reduced_vars(NUM_FLOAT_OUTPUTS,reduced_floats[curr_kernel], REDUCE_MAX)) print_warp_reduce_func("float", "float", REDUCE_MAX);
#endif
	}
  }
  if(kernel_has_block_loops(curr_kernel))
  {

	const bool z_before = z_block_loop_before_y(curr_kernel);




	//TP: AC_INTERNAL_BLOCK_LOOPS is a template parameter of the kernel body (see split_user_kernels in ac.y): with it false
	//    the trip counts are compile-time ones so the block loops fold away. That variant is launched when all of
	//    AC_thread_block_loop_factors are one. Outside the templated body it is the namespace-scope true of user_kernel.h
	printf("const int AC_INTERNAL_block_factor_x = AC_INTERNAL_BLOCK_LOOPS ? vba.block_factor.x : 1;");
	printf("const int AC_INTERNAL_block_factor_y = AC_INTERNAL_BLOCK_LOOPS ? vba.block_factor.y : 1;");
	printf("const int AC_INTERNAL_block_factor_z = AC_INTERNAL_BLOCK_LOOPS ? vba.block_factor.z : 1;");
	printf("const dim3 step_size = {"
			"gridDim.x*blockDim.x,"
			"gridDim.y*blockDim.y,"
			"gridDim.z*blockDim.z"
	       "};");
	printf("const int should_not_be_more_y = end.y-start.y-threadIdx.y-(blockIdx.y*blockDim.y);");
	printf("const int should_not_be_more_z = end.z-start.z-threadIdx.z-(blockIdx.z*blockDim.z);");

	printf("const int calculated_end_y = ((should_not_be_more_y + step_size.y - 1)/(step_size.y));");
	printf("const int calculated_end_z = ((should_not_be_more_z + step_size.z - 1)/(step_size.z));");

	printf("[[maybe_unused]] const int last_block_idx_y = (AC_INTERNAL_block_factor_y < calculated_end_y ? AC_INTERNAL_block_factor_y : calculated_end_y) -1;");
	printf("[[maybe_unused]] const int last_block_idx_z = (AC_INTERNAL_block_factor_z < calculated_end_z ? AC_INTERNAL_block_factor_z : calculated_end_z) -1;");

	//TP: the loops stop once the whole thread block is past the end, so a factor larger than needed costs no fully out-of-bounds iterations.
	//    The bound is that of the first thread of the block, i.e. the same for the whole block, so the warp operations (ballots, shuffles) inside
	//    the loops stay uniform. last_block_idx_y/z on the other hand depend on threadIdx and are at most one smaller than the loop bound
	for(int i = 0; i < 3; ++i)
	{
		const char c = "xyz"[i];
		printf("const int AC_INTERNAL_block_loop_end_%c = AC_INTERNAL_BLOCK_LOOPS ? "
		       "min(AC_INTERNAL_block_factor_%c, (end.%c-start.%c-(int)(blockIdx.%c*blockDim.%c) + (int)step_size.%c - 1)/(int)step_size.%c) : 1;",
		       c,c,c,c,c,c,c,c);
	}

	const char outer_axis = x_inner_block_loops_outer_axis(curr_kernel);
	if(outer_axis)
	{
		gen_x_inner_block_loops(curr_kernel,outer_axis);
		return;
	}
	//TP: called by the code closing the block loops (see gen_kernel_postfixes_recursive in codegen.c) after the inner two loops,
	//    only kernels with x innermost write there
	printf("[[maybe_unused]] const auto AC_INTERNAL_after_inner_block_loops = [&](){};");
  	printf("for(int current_block_idx_x = 0; current_block_idx_x < AC_INTERNAL_block_loop_end_x; ++current_block_idx_x) {");
        if(reduce_sum_real_x_called[curr_kernel])
	{
		for(int i = 0; i < NUM_PROFILES; ++i)
		{
			if(!reduced_profiles[curr_kernel][i]) continue;
			if(prof_types[i] == PROFILE_X)
				printf("AcReal %s_reduce_output = 0.0;",profile_names[i]);
		}
	}

	for(int i = 0; i < NUM_PROFILES; ++i)
	{
		if(!reduced_profiles[curr_kernel][i]) continue;
		if(!z_before && (prof_types[i] == PROFILE_XZ || prof_types[i] == PROFILE_ZX || prof_types[i] == PROFILE_Z))
			printf("AcReal %s_reduce_output[AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR]{};",profile_names[i]);
		if(z_before && (prof_types[i] == PROFILE_XY || prof_types[i] == PROFILE_YX || prof_types[i] == PROFILE_Y))
			printf("AcReal %s_reduce_output[AC_MAX_PROFILE_REDUCE_BLOCK_FACTOR]{};",profile_names[i]);
	}

	if(z_before)
  		printf("for(int current_block_idx_z = 0; current_block_idx_z < AC_INTERNAL_block_loop_end_z; ++current_block_idx_z) {");
	else
  		printf("for(int current_block_idx_y = 0; current_block_idx_y < AC_INTERNAL_block_loop_end_y; ++current_block_idx_y) {");

	for(int i = 0; i < NUM_PROFILES; ++i)
	{
		if(!reduced_profiles[curr_kernel][i]) continue;
		if(z_before && (prof_types[i] == PROFILE_XZ || prof_types[i] == PROFILE_ZX || prof_types[i] == PROFILE_Z))
			printf("AcReal %s_reduce_output{0.0};",profile_names[i]);
		if(!z_before && (prof_types[i] == PROFILE_XY || prof_types[i] == PROFILE_YX || prof_types[i] == PROFILE_Y))
			printf("AcReal %s_reduce_output{0.0};",profile_names[i]);
	}

	if(!z_before)
  		printf("for(int current_block_idx_z = 0; current_block_idx_z < AC_INTERNAL_block_loop_end_z; ++current_block_idx_z) {");
	else
  		printf("for(int current_block_idx_y = 0; current_block_idx_y < AC_INTERNAL_block_loop_end_y; ++current_block_idx_y) {");
  	printf("const dim3 current_block_idx = {"
			"blockIdx.x + current_block_idx_x*gridDim.x," 
			"blockIdx.y + current_block_idx_y*gridDim.y," 
			"blockIdx.z + current_block_idx_z*gridDim.z," 
			"};");
	return;
  }
  else if(is_raytracing_kernel(curr_kernel))
  {
	  gen_raytracing_step_loop(curr_kernel);
	  gen_raytracing_sliding_loops(curr_kernel);

  	  printf("const dim3 current_block_idx = {"
			"blockIdx.x + current_block_idx_x*gridDim.x," 
			"blockIdx.y + current_block_idx_y*gridDim.y," 
			"blockIdx.z + current_block_idx_z*gridDim.z," 
			"};");
	  return;
  }
  else
  {
	  printf("{"
		 "{"
		 "{"
		);
  }
  printf("const dim3 current_block_idx = blockIdx;");
}
void
gen_kernel_common_prefix()
{ 
  printf("const int3 tid = (int3){"
         "static_cast<int>(threadIdx.x + current_block_idx.x * blockDim.x),"
         "static_cast<int>(threadIdx.y + current_block_idx.y * blockDim.y),"
         "static_cast<int>(threadIdx.z + current_block_idx.z * blockDim.z),"
         "};");
  printf("const int3 vertexIdx = (int3){"
         "tid.x + start.x,"
         "tid.y + start.y,"
         "tid.z + start.z,"
         "};");
  printf("const int3 globalVertexIdx __attribute__((unused)) = (int3){"
         "d_multigpu_offset.x + vertexIdx.x,"
         "d_multigpu_offset.y + vertexIdx.y,"
         "d_multigpu_offset.z + vertexIdx.z,"
         "};");
  printf("[[maybe_unused]] const int idx = DEVICE_VTXBUF_IDX(vertexIdx.x, vertexIdx.y, vertexIdx.z);");
  printf("(void)vba;");

    printf(
        "const int3 localCompdomainVertexIdx = (int3){"
        "static_cast<int>(threadIdx.x + current_block_idx.x * blockDim.x + start.x - VAL(AC_nmin).x),"
        "static_cast<int>(threadIdx.y + current_block_idx.y * blockDim.y + start.y - VAL(AC_nmin).y),"
        "static_cast<int>(threadIdx.z + current_block_idx.z * blockDim.z + start.z - VAL(AC_nmin).z),"
        "};");
  printf("const int local_compdomain_idx = "
         "LOCAL_COMPDOMAIN_IDX(localCompdomainVertexIdx);");

  printf("(void)globalVertexIdx;"); // Silence unused warning
  printf("(void)local_compdomain_idx;");     // Silence unused warning
					     //
}
bool
is_x_raytrace_kernel(const int curr_kernel)
{
	const int n_dir = n_raytracing_directions(curr_kernel);
	return n_dir == 1 && accesses_x_ray(curr_kernel);
}

bool
field_ray_accessed(const int curr_kernel,const int field)
{
   for(int ray = 0; ray < NUM_RAYS; ++ray)
   {
     if(
          incoming_ray_value_accessed[curr_kernel][field][ray]
        || outgoing_ray_value_accessed[curr_kernel][field][ray]
      )
      {
	return true;
      }
   }
   return false;
}

bool
field_value_called(const int curr_kernel,const int field)
{
   return stencils_accessed[curr_kernel][field][0];
}

bool
field_needs_input_shmem(const int curr_kernel, const int field)
{
	return field_value_called(curr_kernel,field) || field_ray_accessed(curr_kernel,field);
}

bool
field_needs_shmem(const int curr_kernel,const int field)
{
	return field_needs_input_shmem(curr_kernel,field) || write_called[curr_kernel][field];
}

void
gen_raytracing_prefix(const int curr_kernel)
{
	if(!is_raytracing_kernel(curr_kernel)) return;
	const int n_dir = n_raytracing_directions(curr_kernel);
	if(n_dir > 1) printf("[[maybe_unused]] cooperative_groups::grid_group ac_coop_grid = cooperative_groups::this_grid();");
	const bool kernel_accesses_z_rays = kernel_accesses_ray_direction(curr_kernel,(int3){0,0,1}) || kernel_accesses_ray_direction(curr_kernel,(int3){0,0,-1});
	const bool has_shared_mem = is_x_raytrace_kernel(curr_kernel) || (kernel_accesses_z_rays && SHARED_MEM_Z_RAYS);
	if(!has_shared_mem) return;

	printf("extern __shared__ AcReal shared_mem_for_rays[];");
	if(is_x_raytrace_kernel(curr_kernel))
	{
		printf("const int y_block_portion = 0;");
		//TP: we pad the y dimension by one to make it odd --> avoids bank conflicts
		printf("const int shared_mem_z_stride = (blockDim.y+1);");
		printf("const int shared_mem_x_stride = shared_mem_z_stride*blockDim.z;");
    		printf("[[maybe_unused]] const int dir_index = shared_mem_x_stride*(VAL(AC_x_ray_shared_mem_block_size)+2);");
	}
	if(kernel_accesses_z_rays && SHARED_MEM_Z_RAYS)
	{
		printf("const int shared_mem_z_stride = blockDim.x*blockDim.y;");
    		printf("[[maybe_unused]] const int dir_index = shared_mem_z_stride*(VAL(AC_z_ray_shared_mem_block_size)+2);");
	}

    	int field_counter = 0;
    	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
    	{
    	   if(field_needs_shmem(curr_kernel,field))
    	   {
    	        printf("const int f%s_ray_index = dir_index*%d;",field_names[field],field_counter);
		field_counter++;
    	   }
    	}
}
void 
gen_profile_funcs(const int kernel)
{
  //TP: for now profile reads are not cached since they are usually read in only once and anyways since they are smaller can fit more easily to cache.
  //TP: if in the future a use case uses profiles a lot reconsider this
  if(kernel_reads_profile(kernel))
  {
  	printf("[[maybe_unused]] const auto value_profile_x __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.x];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_y __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.y];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_z __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.z];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_xy __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.y];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_xz __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.z];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_yx __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.x];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_yz __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_zx __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.x];");
  	printf("};");

  	printf("[[maybe_unused]] const auto value_profile_zy __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  	printf("return vba.profiles.in[handle][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.y];");
  	printf("};");
  }
  else
  {
	if(value_profile_x_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_x __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.x];");
  		printf("};");
	}

	if(value_profile_y_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_y __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.y];");
  		printf("};");
	}

	if(value_profile_z_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_z __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.z];");
  		printf("};");
	}

	if(value_profile_xy_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_xy __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.y];");
  		printf("};");
	}

	if(value_profile_xz_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_xz __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.z];");
  		printf("};");
	}

	if(value_profile_yx_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_yx __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.x];");
  		printf("};");
	}

	if(value_profile_yz_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_yz __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z];");
  		printf("};");
	}

	if(value_profile_zx_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_zx __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.x];");
  		printf("};");
	}

	if(value_profile_zy_called[kernel])
	{
  		printf("[[maybe_unused]] const auto value_profile_zy __attribute__((unused)) = [&](const Profile& handle) {if((int)handle >= NUM_PROFILES) return AcReal(0);");
  		printf("return vba.profiles.in[handle][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.y];");
  		printf("};");
	}

  }
  {
    //TP: the partial sums of the y and z block loops accumulate over the iterations into the slot of the thread without the loop offset,
    //    while the x block loop is the outermost one and each of its iterations writes its own partial sums, so x includes the loop offset
    if(kernel_has_block_loops(kernel))
    	printf("[[maybe_unused]] const int3 profileReduceOutputVertexIdx= (int3){"
    	       "static_cast<int>(threadIdx.x + current_block_idx.x * blockDim.x),"
    	       "static_cast<int>(threadIdx.y + blockIdx.y * blockDim.y),"
    	       "static_cast<int>(threadIdx.z + blockIdx.z * blockDim.z),"
    	       "};");    
    else
    	printf("[[maybe_unused]] const int3& profileReduceOutputVertexIdx = vertexIdx;");


    if(!reduce_sum_real_x_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_X,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_x __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_x __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x] += val;");
	printf("};");
    }
    else
    {
    	printf("const auto reduce_sum_real_x __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_X) continue;
    	 	    printf("case %s: { ",profile_names[i]);
    	        	printf("%s_reduce_output += val;",profile_names[i]);
    	    	printf("if(current_block_idx_y == last_block_idx_y && current_block_idx_z == last_block_idx_z) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x + VAL(AC_mlocal).x*(start.y - NGHOST + profileReduceOutputVertexIdx.y + vba.reduction_tile.y*(start.z - NGHOST + profileReduceOutputVertexIdx.z))] = %s_reduce_output;",profile_names[i]);
    	        printf("break;}");
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }

    if(!reduce_sum_real_y_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_Y,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_y __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_y __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.y] += val;");
	printf("};");
    }
    else if(x_inner_block_loops_outer_axis(kernel) == 'y')
    {
    	//TP: only accumulate, the partial sums are written after the inner block loops (see gen_x_inner_block_loops)
    	printf("const auto reduce_sum_real_y __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_Y) continue;
    	 	printf("case %s: { %s_reduce_output += val; break;}",profile_names[i],profile_names[i]);
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }
    else
    {
    	printf("const auto reduce_sum_real_y __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        const char* access = 
    	    	    z_block_loop_before_y(kernel) ? "[current_block_idx_y]"
    	    	    				  : ""
    	    					  ;
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_Y) continue;
    	 	    printf("case %s: { ",profile_names[i]);
    	        	printf("%s_reduce_output%s += val;",profile_names[i],access);
    	    	printf("if(current_block_idx_z == last_block_idx_z) {"); 
    	    	printf("if(blockDim.x %% warp_size != 0) {");
    	    		printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][start.x - NGHOST + profileReduceOutputVertexIdx.x + vba.reduction_tile.x*(vertexIdx.y + VAL(AC_mlocal).y*(start.z - NGHOST + profileReduceOutputVertexIdx.z))] = %s_reduce_output%s;",profile_names[i],access);
    	    	printf("}");
    	    	printf("else {");
    	    	   	printf("const AcReal reduce_res = warp_reduce_sum_real(%s_reduce_output%s);",profile_names[i],access);
    	    		printf("if(lane_id == warp_leader_id) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][localCompdomainVertexIdx.x/warp_size + vba.reduction_tile.x*(vertexIdx.y + VAL(AC_mlocal).y*(start.z - NGHOST + profileReduceOutputVertexIdx.z))] = reduce_res;");
    	    	printf("}");
    	    	printf("}");
    	        printf("break;}");
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }

    
    if(!reduce_sum_real_z_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_Z,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_z __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_z __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.z] += val;");
	printf("};");
    }
    else if(x_inner_block_loops_outer_axis(kernel) == 'z')
    {
    	//TP: only accumulate, the partial sums are written after the inner block loops (see gen_x_inner_block_loops)
    	printf("const auto reduce_sum_real_z __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_Z) continue;
    	 	printf("case %s: { %s_reduce_output += val; break;}",profile_names[i],profile_names[i]);
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }
    else
    {
    	printf("const auto reduce_sum_real_z __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_Z) continue;
    	        const char* access = 
    	    	    z_block_loop_before_y(kernel) ? ""
    	    	    				  : "[current_block_idx_z]"
    	    					  ;
    	 	    printf("case %s: { ",profile_names[i]);
    	        	printf("%s_reduce_output%s += val;",profile_names[i],access);
    	    	printf("if(current_block_idx_y == last_block_idx_y) {"); 
    	    		printf("if(blockDim.x %% warp_size != 0) {");
    	    			printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][start.x - NGHOST + profileReduceOutputVertexIdx.x + vba.reduction_tile.x*(start.y - NGHOST + profileReduceOutputVertexIdx.y + vba.reduction_tile.y*vertexIdx.z)] = %s_reduce_output%s;",profile_names[i],access);
    	    		printf("}");
    	    		printf("else {");
    	    	   		printf("const AcReal reduce_res = warp_reduce_sum_real(%s_reduce_output%s);",profile_names[i],access);
    	    			printf("if(lane_id == warp_leader_id) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][localCompdomainVertexIdx.x/warp_size + vba.reduction_tile.x*(start.y - NGHOST + profileReduceOutputVertexIdx.y + vba.reduction_tile.y*vertexIdx.z)] = reduce_res;");
    	    		printf("}");
    	    	printf("}");
    	        printf("break;}");
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }


    if(!reduce_sum_real_xy_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_XY,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_xy __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_xy __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.y] += val;");
	printf("};");
    }
    else
    {
    	printf("const auto reduce_sum_real_xy __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_XY) continue;
    	        const char* access = 
    	    	    z_block_loop_before_y(kernel) ? "[current_block_idx_y]"
    	    	    				  : ""
    	    					  ;
    	 	    printf("case %s: { ",profile_names[i]);
    	        	printf("%s_reduce_output%s += val;",profile_names[i],access);
    	    	printf("if(current_block_idx_z == last_block_idx_z) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x + VAL(AC_mlocal).x*(vertexIdx.y + VAL(AC_mlocal).y*(start.z - NGHOST + profileReduceOutputVertexIdx.z))] = %s_reduce_output%s;",profile_names[i],access);
    	        printf("break;}");
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }

    if(!reduce_sum_real_yx_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_YX,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_yx __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_yx __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.x] += val;");
	printf("};");
    }
    else
    {
    	printf("const auto reduce_sum_real_yx __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        const char* access = 
    	    	    z_block_loop_before_y(kernel) ? "[current_block_idx_y]"
    	    	    				  : ""
    	    					  ;
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_YX) continue;
    	 	    printf("case %s: { ",profile_names[i]);
    	        	printf("%s_reduce_output%s += val;",profile_names[i],access);
    	    	printf("if(current_block_idx_z == last_block_idx_z) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x + VAL(AC_mlocal).x*(vertexIdx.y + VAL(AC_mlocal).y*(start.z - NGHOST + profileReduceOutputVertexIdx.z))] = %s_reduce_output%s;",profile_names[i],access);
    	        printf("break;}");
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }

    if(!reduce_sum_real_xz_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_XZ,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_xz __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_xz __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.z] += val;");
	printf("};");
    }
    else
    {
    	printf("const auto reduce_sum_real_xz __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_XZ) continue;
    	        const char* access = 
    	    	    z_block_loop_before_y(kernel) ? ""
    	    	    				  : "[current_block_idx_z]"
    	    					  ;
    	 	    printf("case %s: { ",profile_names[i]);
    	        	printf("%s_reduce_output%s += val;",profile_names[i],access);
    	    	printf("if(current_block_idx_y == last_block_idx_y) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x + VAL(AC_mlocal).x*(start.y - NGHOST + profileReduceOutputVertexIdx.y + vba.reduction_tile.y*vertexIdx.z)] = %s_reduce_output%s;",profile_names[i],access);
    	        printf("break;}");
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }

    if(!reduce_sum_real_zx_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_ZX,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_zx __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_zx __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.x] += val;");
	printf("};");
    }
    else
    {
    	printf("const auto reduce_sum_real_zx __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("switch (output) {");
    	for(int i = 0; i < NUM_PROFILES; ++i)
    	{
    	        const char* access = 
    	    	    z_block_loop_before_y(kernel) ? ""
    	    	    				  : "[current_block_idx_z]"
    	    					  ;
    	        if(!reduced_profiles[kernel][i] || prof_types[i] != PROFILE_ZX) continue;
    	 	    printf("case %s: { ",profile_names[i]);
    	        	printf("%s_reduce_output%s += val;",profile_names[i],access);
    	    	printf("if(current_block_idx_y == last_block_idx_y) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.x + VAL(AC_mlocal).x*(start.y - NGHOST + profileReduceOutputVertexIdx.y + vba.reduction_tile.y*vertexIdx.z)] = %s_reduce_output%s;",profile_names[i],access);
    	        printf("break;}");
    	}
    	printf("default: {}");
    	printf("}");
    	printf("};");
    }
    if(!reduce_sum_real_yz_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_YZ,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_yz __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_yz __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z] += val;");
	printf("};");
    }
    else
    {
	    printf("const auto reduce_sum_real_yz __attribute__((unused)) = [&](const AcReal& val, const Profile& output)"
			   "{"
			   "if(blockDim.x %% warp_size != 0) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][start.x - NGHOST + profileReduceOutputVertexIdx.x + vba.reduction_tile.x*(vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z)] = val;" 
			   "else {"
			   "const AcReal reduce_res = warp_reduce_sum_real(val);"
	          	   "if(lane_id == warp_leader_id) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][localCompdomainVertexIdx.x/warp_size + vba.reduction_tile.x*(vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z)] = reduce_res;"
			   "}"
			   "};");
    }

    if(!reduce_sum_real_zy_called[kernel]){}
    else if(!get_num_reduced_profiles(PROFILE_ZY,kernel))
    {
    	printf("[[maybe_unused]] const auto reduce_sum_real_zy __attribute__((unused)) = [&](const AcReal&, const Profile&) {};");
    }
    else if(AC_CPU_BUILD)
    {
    	printf("const auto reduce_sum_real_zy __attribute__((unused)) = [&](const AcReal& val, const Profile& output) {if((int)output >= NUM_PROFILES) return;");
    	printf("d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.y] += val;");
	printf("};");
    }
    else
    {
	    printf("const auto reduce_sum_real_zy __attribute__((unused)) = [&](const AcReal& val, const Profile& output)"
			   "{"
			   "if(blockDim.x %% warp_size != 0) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][start.x - NGHOST + profileReduceOutputVertexIdx.x + vba.reduction_tile.x*(vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z)] = val;" 
			   "else {"
			   "const AcReal reduce_res = warp_reduce_sum_real(val);"
	          	   "if(lane_id == warp_leader_id) d_symbol_reduce_scratchpads_real[PROF_SCRATCHPAD_INDEX(output)][localCompdomainVertexIdx.x/warp_size + vba.reduction_tile.x*(vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z)] = reduce_res;"
			   "}"
			   "};");
    }
  }
}

bool
has_buffered_writes(const char* kernel_name)
{
	return strstr(kernel_name,"FUSED") != NULL;
}

bool
written_fields_disjoint_from_read(const int curr_kernel)
{
	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
	{
		if(write_called[curr_kernel][field] && stencils_accessed[curr_kernel][field][0]) return false;
	}
	return true;
}
void
gen_complex_funcs(const int curr_kernel)
{
    bool written_something = false;
    for(int field = 0; field < NUM_COMPLEX_FIELDS; ++field)
	    written_something |= write_complex_called[curr_kernel][field];
    if(!write_complex_called_statically[curr_kernel]){}
    else if(written_something)
    {
    	printf("const auto write_complex_base __attribute__((unused)) = [&](const ComplexField& field, const AcComplex& val) {"
			"vba.complex_in[field][idx] = val;"
			"};");
    }
    else
    {
    	printf("const auto write_complex_base __attribute__((unused)) = [&](const ComplexField& field, const AcComplex& val) {};");
    }
    bool read_something = false;
    for(int field = 0; field < NUM_COMPLEX_FIELDS; ++field)
	    read_something |= value_complex_called[curr_kernel][field];
     if(!value_complex_called_statically[curr_kernel]){}
     else if(read_something)
     {
    	printf("const auto value_complex __attribute__((unused)) = [&](const ComplexField& field) {"
			"return vba.complex_in[field][idx];"
			"};");
     }
     else
     {
    	printf("const auto value_complex __attribute__((unused)) = [&](const ComplexField& field) {return (AcComplex){0.,0.};};");
     }
}

void
gen_kernel_write_funcs(const int curr_kernel)
{
    //TP: the helpers are emitted only if referenced by the kernel or by an other emitted helper (see kernel_helper_lambdas.h)
    if(kernel_references("AC_INTERNAL_write_vtxbuf_complex"))
    {
    printf("const auto AC_INTERNAL_write_vtxbuf_complex __attribute__((unused)) = [&](const ComplexField& handle, const int& x, const int& y, const int& z, const AcComplex& value){");
    printf("vba.complex_in[handle][DEVICE_VTXBUF_IDX(x,y,z)] = value;");
    printf("};");
    }

    const bool gen_read_vtxbuf3 = kernel_references("AC_INTERNAL_read_vtxbuf3");
    const bool gen_read_vtxbuf4 = kernel_references("AC_INTERNAL_read_vtxbuf4");
    if(kernel_references("AC_INTERNAL_read_vtxbuf") || gen_read_vtxbuf3 || gen_read_vtxbuf4)
    {
    printf("const auto AC_INTERNAL_read_vtxbuf __attribute__((unused)) = [&](const Field& handle, const int& x, const int& y, const int& z) {");
    printf("switch (handle) {");
    if(written_fields_disjoint_from_read(curr_kernel))
    {
    	for(int field = 0; field < NUM_FIELDS; ++field)
    	{
    		if(!stencils_accessed[curr_kernel][field][0]) continue;
		if(vtxbuf_has_variable_dims[field] || vtxbuf_precision[field] != AC_REAL_PRECISION)
		{
    			printf("case %s: { return (AcReal)AC_READ_ONLY_LOAD(((%s)vba.in[handle])[DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(%s))]); break;}"
					,field_names[field],get_ptr_type(field),vtxbuf_dims_str[field]);
		}
    	}
    	printf("default: {return AC_READ_ONLY_LOAD(((AcReal*)vba.in[handle])[DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(AC_mlocal))]);}");
    }
    else
    {
    	for(int field = 0; field < NUM_FIELDS; ++field)
    	{
    		if(!stencils_accessed[curr_kernel][field][0]) continue;
    		if(vtxbuf_has_variable_dims[field] || vtxbuf_precision[field] != AC_REAL_PRECISION)
		{
    			printf("case %s: { return (AcReal)((%s)vba.in[handle])[DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(%s))]; break;}"
					,field_names[field],get_ptr_type(field),vtxbuf_dims_str[field]);
		}
    	}
    	printf("default: {return ((AcReal*)vba.in[handle])[DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(AC_mlocal))];}");
    }
    printf("}");
    printf("};");
    }

    if(kernel_references("AC_INTERNAL_read_vtxbuf_complex"))
    {
    printf("[[maybe_unused]] const auto AC_INTERNAL_read_vtxbuf_complex __attribute__((unused)) = [&](const ComplexField& handle, const int& x, const int& y, const int& z) {");
    printf("return vba.complex_in[handle][DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(AC_mlocal))];");
    printf("};");
    }

    if(gen_read_vtxbuf3)
    {
    printf("[[maybe_unused]] const auto AC_INTERNAL_read_vtxbuf3 __attribute__((unused)) = [&](const Field3& handle, const int& x, const int& y, const int& z) {");
    printf("return (AcReal3){");
    printf("AC_INTERNAL_read_vtxbuf(handle.x,x,y,z),");
    printf("AC_INTERNAL_read_vtxbuf(handle.y,x,y,z),");
    printf("AC_INTERNAL_read_vtxbuf(handle.z,x,y,z),");
    printf("};");
    printf("};");
    }

    if(gen_read_vtxbuf4)
    {
    printf("[[maybe_unused]] const auto AC_INTERNAL_read_vtxbuf4 __attribute__((unused)) = [&](const Field4& handle, const int& x, const int& y, const int& z) {");
    printf("return (AcReal4){");
    printf("AC_INTERNAL_read_vtxbuf(handle.x,x,y,z),");
    printf("AC_INTERNAL_read_vtxbuf(handle.y,x,y,z),");
    printf("AC_INTERNAL_read_vtxbuf(handle.z,x,y,z),");
    printf("AC_INTERNAL_read_vtxbuf(handle.w,x,y,z),");
    printf("};");
    printf("};");
    }

  // Write vba.out
  #if 1
    // Original
    bool written_profile = false;
    //TP: also the dead profiles since e.g. utility kernels can write them (the writes are ignored, see write_profile_x)
    for(int profile = 0; profile < NUM_ALL_PROFILES; ++profile)
	    written_profile |= write_called_profile[curr_kernel][profile];
    if(written_profile)
    {
    if(kernel_references("write_profile_x"))
    {
    	printf("const auto write_profile_x __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.y == NGHOST && vertexIdx.z == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.x] = value;");
    	printf("}");
    	printf("};");
    }
	
    if(kernel_references("write_profile_y"))
    {
    	printf("const auto write_profile_y __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.x == NGHOST && vertexIdx.z == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.y] = value;");
    	printf("}");
    	printf("};");
    }

    if(kernel_references("write_profile_z"))
    {
    	printf("const auto write_profile_z __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.x == NGHOST && vertexIdx.y == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.z] = value;");
    	printf("}");
    	printf("};");
    }

    if(kernel_references("write_profile_xy"))
    {
    	printf("const auto write_profile_xy __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.z == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.y] = value;");
    	printf("}");
    	printf("};");
    }

    if(kernel_references("write_profile_xz"))
    {
    	printf("const auto write_profile_xz __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.y == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.x + VAL(AC_mlocal).x*vertexIdx.z] = value;");
    	printf("}");
    	printf("};");
    }


    if(kernel_references("write_profile_yx"))
    {
    	printf("const auto write_profile_yx __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.z == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.x] = value;");
    	printf("}");
    	printf("};");
    }

    if(kernel_references("write_profile_yz"))
    {
    	printf("const auto write_profile_yz __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.x == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.y + VAL(AC_mlocal).y*vertexIdx.z] = value;");
    	printf("}");
    	printf("};");
    }
	
    if(kernel_references("write_profile_zx"))
    {
    	printf("const auto write_profile_zx __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.y == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.x] = value;");
    	printf("}");
    	printf("};");
    }

    if(kernel_references("write_profile_zy"))
    {
    	printf("const auto write_profile_zy __attribute__((unused)) = [&](const Profile& handle, const AcReal& value) {if((int)handle >= NUM_PROFILES) return;");
	printf("if(vertexIdx.x == NGHOST){");
    	printf("  vba.profiles.out[handle][vertexIdx.z + VAL(AC_mlocal).z*vertexIdx.y] = value;");
    	printf("}");
    	printf("};");
    }

    }

    gen_complex_funcs(curr_kernel);
    bool written_something = false;
    for(int field = 0; field < NUM_ALL_FIELDS; ++field)
	    written_something |= write_called[curr_kernel][field];
    if(!written_something) 
    {
	if(write_base_called_statically[curr_kernel] && kernel_references("write_base"))
	{
    		printf("const auto write_base __attribute__((unused)) = [&](const Field&, const AcReal&) {};");
	}
    	if(kernel_references("AC_INTERNAL_write_vtxbuf"))                  printf("const auto AC_INTERNAL_write_vtxbuf __attribute__((unused)) = [&](const Field&, const int&, const int&, const int&, const AcReal& ){};");
    	if(kernel_references("AC_INTERNAL_write_vtxbuf_at_current_point")) printf("const auto AC_INTERNAL_write_vtxbuf_at_current_point __attribute__((unused)) = [&](const Field&, const AcReal&){};");
    	if(kernel_references("AC_INTERNAL_write_vtxbuf3"))                 printf("const auto AC_INTERNAL_write_vtxbuf3 __attribute__((unused)) = [&](const Field3&, const int&, const int&, const int&, const AcReal3&){};");
    	if(kernel_references("AC_INTERNAL_write_vtxbuf4"))                 printf("const auto AC_INTERNAL_write_vtxbuf4 __attribute__((unused)) = [&](const Field4&, const int&, const int&, const int&, const AcReal4&){};");
	return;
    }
    if(has_buffered_writes(kernel_names[curr_kernel]))
    {
  	    for (int field = 0; field < NUM_ALL_FIELDS; ++field)
  	    {
      	      if ((stencils_accessed[curr_kernel][field][0] & AC_STENCIL_CALL)) continue;
  	      if(!write_called[curr_kernel][field]) continue;
	      //TP: field is buffered written but not read, for now simply set value to 0
	      printf("AcReal f%s_svalue_stencil = 0.0;",field_names[field]);
	    }
	    if(!kernel_references("write_base")) return;
	    printf("const auto write_base __attribute__((unused)) = [&](const Field& handle, const AcReal& value) {");
            printf("switch (handle) {");
  	    for (int field = 0; field < NUM_ALL_FIELDS; ++field)
  	    {
  	      if(!write_called[curr_kernel][field]) continue;
      	      printf("case %s: { f%s_svalue_stencil = value; break;}", field_names[field], field_names[field]);
  	    }
      	    printf("default: { break;}");
	    printf("}};");
	    return;
    }

    const bool AC_NON_TEMPORAL_WRITES = false;
    if(!AC_NON_TEMPORAL_WRITES)
    {
    	if(kernel_references("write_base"))
    	{
    	printf("const auto write_base __attribute__((unused)) = [&](const Field& handle, const AcReal& value) {");
	printf("switch (handle) {");
	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
	{
		if(!write_called[curr_kernel][field]) continue;
		if(vtxbuf_precision[field] != AC_REAL_PRECISION || vtxbuf_has_variable_dims[field] || is_x_raytrace_kernel(curr_kernel) || (accesses_z_ray(curr_kernel) && SHARED_MEM_Z_RAYS))
		{
			printf("case %s: {",field_names[field]);
			if(is_x_raytrace_kernel(curr_kernel) && !AC_CPU_BUILD)
			{
				printf("shared_mem_for_rays[(threadIdx.y) + shared_mem_z_stride*(threadIdx.z) + f%s_ray_index + shared_mem_x_stride + shared_mem_x_offset] = value;",field_names[field]);
			}
			else
			{
				if(accesses_z_ray(curr_kernel) && SHARED_MEM_Z_RAYS)
				{
					printf("shared_mem_for_rays[(threadIdx.x) + blockDim.x*(threadIdx.y) + f%s_ray_index + shared_mem_z_stride + shared_mem_z_offset] = value;",field_names[field]);
				}
				printf("((%s)vba.out[handle])[DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x,vertexIdx.y,vertexIdx.z,VAL(%s))] = (%s)value;"
						,get_ptr_type(field)
						,vtxbuf_dims_str[field]
						,get_field_precision(field)
						);
			}
			printf("break;}");
		}
	}
	if(!is_x_raytrace_kernel(curr_kernel))
	{
    		printf("default: {((AcReal*)vba.out[handle])[idx] = value;}");
	}
	else
	{
    		printf("default: {}");
	}
	printf("}");
    	printf("};");
    	}

    	if(kernel_references("write_at_point"))
    	{
    	printf("const auto write_at_point __attribute__((unused)) = [&](const Field& handle, const AcReal& value, const int& x, const int& y, const int& z) {");
	printf("switch (handle) {");
	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
	{
		if(!write_called[curr_kernel][field]) continue;
		if((vtxbuf_has_variable_dims[field]
		 || vtxbuf_precision[field] != AC_REAL_PRECISION)
		  )
		{
			printf("case %s: { ((%s)vba.out[handle])[DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(%s))] = (%s)value; break;}"
					,field_names[field]
					,get_ptr_type(field)
					,vtxbuf_dims_str[field]
					,get_field_precision(field)
				);
		}
	}
    	printf("default: {((AcReal*)vba.out[handle])[DEVICE_VTXBUF_IDX(x,y,z)] = value;}");
	printf("}");
    	printf("};");
    	}

    	const bool gen_write_vtxbuf_at_current_point = kernel_references("AC_INTERNAL_write_vtxbuf_at_current_point");
    	const bool gen_write_vtxbuf3 = kernel_references("AC_INTERNAL_write_vtxbuf3");
    	const bool gen_write_vtxbuf4 = kernel_references("AC_INTERNAL_write_vtxbuf4");
    	if(kernel_references("AC_INTERNAL_write_vtxbuf") || gen_write_vtxbuf_at_current_point || gen_write_vtxbuf3 || gen_write_vtxbuf4)
    	{
    	printf("const auto AC_INTERNAL_write_vtxbuf __attribute__((unused)) = [&](const Field& handle, const int& x, const int& y, const int& z, const AcReal& value){");
	printf("switch (handle) {");
	for(int field = 0; field < NUM_FIELDS; ++field)
	{
		if(vtxbuf_has_variable_dims[field] || vtxbuf_precision[field] != AC_REAL_PRECISION)
		{
			printf("case %s: { ((%s)vba.in[handle])[DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(%s))] = (%s)value; break;}"
					,field_names[field],get_ptr_type(field),vtxbuf_dims_str[field],get_field_precision(field));
		}
	}
    	printf("default: {((AcReal*)vba.in[handle])[DEVICE_VARIABLE_VTXBUF_IDX(x,y,z,VAL(AC_mlocal))] = value;}");
	printf("}");
    	printf("};");
    	}

    	if(gen_write_vtxbuf_at_current_point)
    	{
    	printf("const auto AC_INTERNAL_write_vtxbuf_at_current_point __attribute__((unused)) = [&](const Field& handle,const AcReal& value){");
	printf("AC_INTERNAL_write_vtxbuf(handle,vertexIdx.x,vertexIdx.y,vertexIdx.z,value);");
    	printf("};");
    	}

    	if(gen_write_vtxbuf3)
    	{
    	printf("const auto AC_INTERNAL_write_vtxbuf3 __attribute__((unused)) = [&](const Field3& handle, const int& x, const int& y, const int& z, const AcReal3& value){");
	printf("AC_INTERNAL_write_vtxbuf(handle.x,x,y,z,value.x);");
	printf("AC_INTERNAL_write_vtxbuf(handle.y,x,y,z,value.y);");
	printf("AC_INTERNAL_write_vtxbuf(handle.z,x,y,z,value.z);");
    	printf("};");
    	}

    	if(gen_write_vtxbuf4)
    	{
    	printf("const auto AC_INTERNAL_write_vtxbuf4 __attribute__((unused)) = [&](const Field4& handle, const int& x, const int& y, const int& z, const AcReal4& value){");
	printf("AC_INTERNAL_write_vtxbuf(handle.x,x,y,z,value.x);");
	printf("AC_INTERNAL_write_vtxbuf(handle.y,x,y,z,value.y);");
	printf("AC_INTERNAL_write_vtxbuf(handle.z,x,y,z,value.z);");
	printf("AC_INTERNAL_write_vtxbuf(handle.w,x,y,z,value.w);");
    	printf("};");
    	}


    }
    else
    {
    //  Non-temporal store intrinsic could reduce L2 pressure on AMD but no effect
    //  in practice (no effect on the first pass, a slight slowdown in the second
    //  pass 4.6 ms vs 4.3 ms)
     printf("const auto write_base __attribute__((unused)) =[&](const Field& field, const AcReal value)"
      "{ __builtin_nontemporal_store(value, &vba.out[field][idx]); };");
    }
  
  #else
    // Buffered, no effect on performance
    // !Remember to emit write insructions in ac.y if this is enabled!
    printf("AcReal out_buffer[NUM_ALL_FIELDS];");
    for (int field = 0; field < NUM_ALL_FIELDS; ++field)
      printf("out_buffer[%d] = (AcReal)NAN;", field);
  
    printf("const auto write=[&](const Field field, const AcReal value)"
           "{ out_buffer[field] = value; };");
  /*
  for (int field = 0; field < NUM_ALL_FIELDS; ++field)
  printf("vba.out[%d][idx] = out_buffer[%d];", field, field);
  */
  #endif
}
int
num_accessed_field_rays(const int curr_kernel)
{
	int res = 0;
        for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        {
          for(int ray = 0; ray < NUM_RAYS; ++ray)
          {
          	if(	incoming_ray_value_accessed[curr_kernel][field][ray]
			|| outgoing_ray_value_accessed[curr_kernel][field][ray]
		  )
		{
			res++;
			continue;
		}
	  }
	}
	return res;
}

void
populate_shared_mem_for_z_rays(const int curr_kernel)
{
	printf("if(shared_mem_z_index == VAL(AC_z_ray_shared_mem_block_size)){");
	printf("shared_mem_z_index = 0;");
	const bool forward_ray = accesses_forward_ray(curr_kernel);
	if(forward_ray) printf("if(current_block_idx_z > 0) {");
	else            printf("if(current_block_idx_z < VAL(AC_nlocal).z-1) {");
	{
		printf("for (int z_block = 0; z_block < 2; ++z_block) {");
		printf("const int tid_index = threadIdx.x + threadIdx.y*blockDim.x;");
        	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        	{
	          if(!field_needs_input_shmem(curr_kernel,field)) continue;
		  printf("shared_mem_for_rays[tid_index + shared_mem_z_stride*z_block + f%s_ray_index] = shared_mem_for_rays[tid_index + shared_mem_z_stride*(z_block+VAL(AC_z_ray_shared_mem_block_size)) + f%s_ray_index];", field_names[field],field_names[field]);
        	}
		printf("}");
	}

	printf("}");

	{
		printf("else {");
		{
			printf("for (int z_block = 0; z_block < 2; ++z_block) {");
			printf("const int tid_index = threadIdx.x + threadIdx.y*blockDim.x;");
        		for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        		{
			  if(!field_needs_input_shmem(curr_kernel,field)) continue;
			  printf("shared_mem_for_rays[tid_index + shared_mem_z_stride*z_block + f%s_ray_index] = ",field_names[field]);
        		  printf("(AcReal)((%s)vba.in[%s])"
        		         "[DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x,vertexIdx.y, "
        		         "vertexIdx.z%s (z_block-1), "
			         "VAL(%s))]",
				 get_ptr_type(field),
        		         field_names[field],
			         forward_ray ? "+" : "-",
        		         vtxbuf_dims_str[field]
        		         );
        		  printf(";");
        		}
			printf("}");
		}
		printf("}");
		{
			printf("for (int z_block = 2; z_block < VAL(AC_z_ray_shared_mem_block_size)+2; ++z_block) {");
			printf("const int tid_index = threadIdx.x + threadIdx.y*blockDim.x;");
        		for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        		{
			  if(!field_needs_input_shmem(curr_kernel,field)) continue;
			  printf("shared_mem_for_rays[tid_index + shared_mem_z_stride*z_block + f%s_ray_index] = ",field_names[field]);
        		  printf("(AcReal)((%s)vba.in[%s])"
        		         "[DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x,vertexIdx.y, "
        		         "vertexIdx.z %s (z_block - 1),VAL(%s))]",
				 get_ptr_type(field),
        		         field_names[field],
			         forward_ray ? "+" : "-",
        		         vtxbuf_dims_str[field]
        		         );
        		  printf(";");
        		}
		}
		printf("}");

	}
	printf("__syncthreads();");
	printf("}");
        printf("[[maybe_unused]] const int shared_mem_z_offset = shared_mem_z_stride*shared_mem_z_index;");
}

void
populate_shared_mem_for_x_rays(const int curr_kernel)
{
	printf("if(shared_mem_x_index == VAL(AC_x_ray_shared_mem_block_size)){");
	printf("shared_mem_x_index = 0;");
	printf("const int y_index_without_tid = vertexIdx.y-threadIdx.y;");
	if(accesses_x_right_ray(curr_kernel)) printf("if(current_block_idx_x > 0) {");
	else                                  printf("if(current_block_idx_x < VAL(AC_nlocal).x-1) {");
	const bool x_ray = accesses_x_right_ray(curr_kernel);
	printf("for (int y_block = y_block_portion; y_block < VAL(AC_x_ray_shared_mem_block_size)+y_block_portion; ++y_block) {");
	{
		printf("const int tid_index = y_block + threadIdx.z*shared_mem_z_stride;");
		printf("const int y_index   = y_block + y_index_without_tid;");
		printf("const int x_block = threadIdx.y;");
        	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        	{
		  if(write_called[curr_kernel][field])
		  {
			printf("((%s)vba.out[%s])[DEVICE_VTXBUF_IDX(vertexIdx.x %s (x_block-VAL(AC_x_ray_shared_mem_block_size)),y_index,vertexIdx.z)] = shared_mem_for_rays[tid_index + shared_mem_x_stride*(x_block+1) + f%s_ray_index];"
			,get_ptr_type(field)
			,field_names[field]
			,x_ray ? "+" : "-"
			,field_names[field]);
		  }
		}
		printf("}");
	}

	
	if(accesses_x_right_ray(curr_kernel)) printf("if(current_block_idx_x == VAL(AC_nlocal).x) return;");
	else                                  printf("if(current_block_idx_x == -1) return;");

		{
			printf("for (int x_block = 0; x_block < 2; ++x_block) {");
			printf("const int tid_index = threadIdx.y + threadIdx.z*shared_mem_z_stride;");
        		for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        		{
			  if(!field_needs_input_shmem(curr_kernel,field)) continue;
			  printf("shared_mem_for_rays[tid_index + shared_mem_x_stride*x_block + f%s_ray_index] = shared_mem_for_rays[tid_index + shared_mem_x_stride*(x_block+VAL(AC_x_ray_shared_mem_block_size)) + f%s_ray_index];", field_names[field],field_names[field]);
        		}
			printf("}");
		}

	printf("}");

	{
		printf("else {");
		{
			printf("for (int x_block = 0; x_block < 2; ++x_block) {");
			printf("const int tid_index = threadIdx.y + threadIdx.z*shared_mem_z_stride;");
        		for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        		{
			  if(!field_needs_input_shmem(curr_kernel,field)) continue;
			  printf("shared_mem_for_rays[tid_index + shared_mem_x_stride*x_block + f%s_ray_index] = ",field_names[field]);
        		  printf("(AcReal)((%s)vba.in[%s])"
        		         "[DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x %s (x_block-1),vertexIdx.y, "
        		         "vertexIdx.z,VAL(%s))]",
				 get_ptr_type(field),
        		         field_names[field],
			         x_ray ? "+" : "-",
        		         vtxbuf_dims_str[field]
        		         );
        		  printf(";");
        		}
			printf("}");
		}
		printf("}");
		{
			printf("for (int y_block = y_block_portion; y_block < VAL(AC_x_ray_shared_mem_block_size)+y_block_portion; ++y_block) {");
			printf("const int tid_index = y_block + threadIdx.z*shared_mem_z_stride;");
			printf("const int y_index = y_index_without_tid + y_block;");
			printf("const int x_block = (threadIdx.y)+2;");
        		for(int field = 0; field < NUM_ALL_FIELDS; ++field)
        		{
			  if(!field_needs_input_shmem(curr_kernel,field)) continue;
			  printf("shared_mem_for_rays[tid_index + shared_mem_x_stride*x_block + f%s_ray_index] = ",field_names[field]);
        		  printf("(AcReal)((%s)vba.in[%s])"
        		         "[DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x %s (x_block-1),y_index, "
        		         "vertexIdx.z,VAL(%s))]",
				 get_ptr_type(field),
        		         field_names[field],
			         x_ray ? "+" : "-",
        		         vtxbuf_dims_str[field]
        		         );
        		  printf(";");
        		}
		}
		printf("}");

	}
	printf("__syncthreads();");
	printf("}");
        printf("[[maybe_unused]] const int shared_mem_x_offset = shared_mem_x_stride*shared_mem_x_index;");
}

void
populate_shared_mem_for_rays(const int curr_kernel)
{
	if(AC_CPU_BUILD) return;
	if(is_x_raytrace_kernel(curr_kernel))
	{
		populate_shared_mem_for_x_rays(curr_kernel);
	}
	if(accesses_z_ray(curr_kernel) && SHARED_MEM_Z_RAYS)
	{
		populate_shared_mem_for_z_rays(curr_kernel);
	}
}

void
gen_kernel_prefix(const int curr_kernel)
{
  if(!AC_CPU_BUILD) gen_raytracing_prefix(curr_kernel);
  gen_kernel_block_loops(curr_kernel);
  gen_kernel_common_prefix();
  gen_profile_funcs(curr_kernel);
}

void
print_butterfly_iteration(FILE* stream, const int iteration, const char* op_instruction, const char* base_shift_type, const char* tid_shift_type, const char* mask_type, const char* smallest_active_type)
{
	//TP: optimization: don't need to calculcate first set bit since only a single bit can be active can do it with simple AND
	if(iteration == 0)
	{
	       	fprintf(stream,"unsigned long target_tid = lane_id ^ 1;"
	       			"auto shuffle_tmp = %s;"
	       			"if((AC_INTERNAL_active_threads >> target_tid) & 1) %s;"
				,shuffle_instruction
				,op_instruction
			);
		return;
	}
	const int base_shift_num                = (1 << iteration);
	const int tid_shift_num                 = (1 << (iteration+1))-1;

	//TP: for some reason produces 0 for shift of 32 without the conditional even though long long should not overflow??
        const unsigned long long mask_num       =
                base_shift_num == 32 ? 4294967295 :
                (1 << base_shift_num)-1;

	fprintf(stream,"%s base_shift = ((lane_id & %d) ? 0 : %d);",base_shift_type,base_shift_num,base_shift_num);
	fprintf(stream,"%s tid_shift  = (lane_id & (~%d));",tid_shift_type,tid_shift_num);
	fprintf(stream,"%s mask       = AC_INTERNAL_active_threads & (%lldULL << (tid_shift + base_shift));",mask_type,mask_num);
	fprintf(stream,"%s smallest_active = %s(mask);",smallest_active_type,ffs_string);
	fprintf(stream,"target_tid = smallest_active-1;");
	fprintf(stream,"shuffle_tmp = %s;",shuffle_instruction);
	fprintf(stream,"if(smallest_active) %s;",op_instruction);
}
void
print_butterfly_warp_reduce(FILE* stream, const int warp_size, const char* op_instruction)
{
	print_butterfly_iteration(stream,0,op_instruction,"int","auto","auto","auto");
	print_butterfly_iteration(stream,1,op_instruction,"int","auto","auto","auto");
	for(int iteration= 2; (1 << iteration) < warp_size; ++iteration)
		print_butterfly_iteration(stream,iteration,op_instruction,"","","","");
}
void
print_reduce_ops(const ReduceOp op, const char* define_name)
{
        const char* op_instruction = get_op_instruction(op);
        if(op == NO_REDUCE || op_instruction == NULL)
                printf("Incorrect reduction for %s\n",define_name);

        //TP: the idea behind the algorithm is that if the target tid is inactive
        //we access the value the target tid was responsible for reducing
        //
        //The target tid should be the smallest **active** thread index between the normal target (lane_id + offset)
        //and those that the target tid is responsible for reducing.
        //since the tid we access is active it has reduced all values it was responsible for

        //The smallest active thread index can be efficiently calculated with bit operations and ctz (Count Trailing Zeroes)
        //Unfortunately CUDA does not support ctz so we calculate ctz with ffs-1 (Find First Set)
        //Could use ctz on HIP but for not use ffs on both

#if AC_USE_HIP
        printf("if constexpr (warp_size == 32) {");
        printf("if (AC_INTERNAL_all_threads_active) {");
        print_warp_reduction(stdout,32,op_instruction,false);
        printf("}");
        printf("else if (AC_INTERNAL_active_threads_are_contiguos ) {");
        print_warp_reduction(stdout,32,op_instruction,true);
        printf("}");
        printf("else {");
        print_butterfly_warp_reduce(stdout, 32,op_instruction);
        printf("}");
        printf("}");
//TP: if we use CUDA we get compiler warnings about too large shifts since active threads is unsigned long instead of unsigned long long
        printf("else if constexpr (warp_size == 64) {");
        printf("if (AC_INTERNAL_all_threads_active) {");
        print_warp_reduction(stdout,64,op_instruction,false);
        printf("}");
        printf("else if (AC_INTERNAL_active_threads_are_contiguos) {");
        print_warp_reduction(stdout,64,op_instruction,true);
        printf("}");
        printf("else {");
        print_butterfly_warp_reduce(stdout,64,op_instruction);
        printf("}");
        printf("}");
#else
        printf("if (AC_INTERNAL_all_threads_active) {");
        print_warp_reduction(stdout,32,op_instruction,false);
        printf("}");
        printf("else if (AC_INTERNAL_active_threads_are_contiguos ) {");
        print_warp_reduction(stdout,32,op_instruction,true);
        printf("}");
        printf("else {");
        print_butterfly_warp_reduce(stdout, 32,op_instruction);
        printf("}");
#endif
}

void
print_output_reduce_res(const char* define_name, const ReduceOp op, const int curr_kernel)
{
	if(AC_CPU_BUILD)
	{
		if(op == REDUCE_SUM)
			printf("d_symbol_reduce_scratchpads_%s[(int)output][0] += val;",define_name);
		if(op == REDUCE_MIN)
			printf("d_symbol_reduce_scratchpads_%s[(int)output][0] = min(val,d_symbol_reduce_scratchpads_%s[(int)output][0]);",define_name,define_name);
		if(op == REDUCE_MAX)
			printf("d_symbol_reduce_scratchpads_%s[(int)output][0] = max(val,d_symbol_reduce_scratchpads_%s[(int)output][0]);",define_name,define_name);
		return;
	}
	if(kernel_has_block_loops(curr_kernel))
	{
		printf("if(lane_id == warp_leader_id) {");
		printf("if(current_block_idx_x == 0 && current_block_idx_y == 0 && current_block_idx_z == 0) d_symbol_reduce_scratchpads_%s[(int)output][warp_out_index] = val;"
			,define_name);
		printf("else ");
		if(op == REDUCE_SUM)
			printf("d_symbol_reduce_scratchpads_%s[(int)output][warp_out_index] += val;"
			,define_name);
		if(op == REDUCE_MIN)
			printf("d_symbol_reduce_scratchpads_%s[(int)output][warp_out_index] = min(val,d_symbol_reduce_scratchpads_%s[(int)output][warp_out_index]);"
			,define_name,define_name);
		if(op == REDUCE_MAX)
			printf("d_symbol_reduce_scratchpads_%s[(int)output][warp_out_index] = max(val,d_symbol_reduce_scratchpads_%s[(int)output][warp_out_index]);"
			,define_name,define_name);
		printf("}");

		return;
	}
	printf(
		  "if(lane_id == warp_leader_id) {d_symbol_reduce_scratchpads_%s[(int)output][warp_out_index] = val;}"
	      ,define_name);
}
void
print_warp_reduce_func(const char* datatype, const char* define_name, const ReduceOp op)
{
	printf("const auto warp_reduce_%s_%s __attribute__((unused)) = [&](%s val) {",reduce_op_to_name(op), define_name, datatype);
	print_reduce_ops(op, define_name);
	printf("return val;");
	printf("};");
}
void
print_reduce_func(const char* datatype, const char* define_name, const char* enum_name, const int curr_kernel, const char** names, const int* is_reduced, const size_t n_elems, const ReduceOp op)
{
	{
		char name[256];
		snprintf(name, sizeof(name), "reduce_%s_%s", reduce_op_to_name(op), define_name);
		if(!kernel_references(name)) return;
	}
    	if(!get_num_reduced_vars(n_elems,is_reduced,op))
	{
        	printf("[[maybe_unused]] const auto reduce_%s_%s __attribute__((unused)) = [&](%s, const %sOutputParam&) {};",reduce_op_to_name(op), define_name, datatype,enum_name);
		return;
	}
        printf("[[maybe_unused]] const auto reduce_%s_%s __attribute__((unused)) = [&](%s val, const %sOutputParam& output) {",reduce_op_to_name(op),define_name,datatype,enum_name);
	if((kernel_has_block_loops(curr_kernel) || BUFFERED_REDUCTIONS) && !AC_CPU_BUILD)
	{
		printf("switch(output) {");
		for(size_t i = 0; i < n_elems; ++i)
		{
			if((ReduceOp)is_reduced[i] != op) continue;
			printf("case %s: {",names[i]);
			if(op == REDUCE_SUM)
				printf("%s_reduce_output += val;",names[i]);
			if(op == REDUCE_MIN)
				printf("%s_reduce_output = min(%s_reduce_output,val);",names[i],names[i]);
			if(op == REDUCE_MAX)
				printf("%s_reduce_output = max(%s_reduce_output,val);",names[i],names[i]);
			printf("break;");
			printf("}");
		}
		printf("default: {}");
		printf("}");
	}
	else
	{
		if(!AC_CPU_BUILD && !BUFFERED_REDUCTIONS)
		{
			gen_warp_id();
			gen_lane_id();
			gen_warp_out_index();
    			printf("[[maybe_unused]] const size_t warp_leader_id  = %s(AC_INTERNAL_active_threads)-1;",ffs_string);
		}
		if(!AC_CPU_BUILD) print_reduce_ops(op, define_name);
		print_output_reduce_res(define_name,op,curr_kernel);
	}
	printf("};");
}
void
printf_reduce_funcs(const char* datatype, const char* define_name, const char* enum_name, const int curr_kernel, const char** names, const int* is_reduced, const size_t n_elems)
{
	print_reduce_func(datatype,define_name,enum_name,curr_kernel,names,is_reduced,n_elems,REDUCE_SUM);
	print_reduce_func(datatype,define_name,enum_name,curr_kernel,names,is_reduced,n_elems,REDUCE_MIN);
	print_reduce_func(datatype,define_name,enum_name,curr_kernel,names,is_reduced,n_elems,REDUCE_MAX);
}

void
gen_kernel_reduce_funcs(const int curr_kernel)
{
  if(kernel_calls_reduce[curr_kernel] )
  {
    //TP: without buffered reductions the indices are needed only by the reduce funcs, so they are computed in them (print_reduce_func):
    //    computed here, at the start of the kernel, they would be live through the whole kernel, increasing register pressure
    if(!kernel_has_block_loops(curr_kernel) && !AC_CPU_BUILD && BUFFERED_REDUCTIONS)
    {
    	printf("%s warp_leader_id  = %s(AC_INTERNAL_active_threads)-1;",false ? "" : "[[maybe_unused]] const size_t" ,ffs_string);
    }
    printf_reduce_funcs("AcReal","real","AcReal",curr_kernel,real_output_names,reduced_reals[curr_kernel],NUM_REAL_OUTPUTS);
    printf_reduce_funcs("int","int","AcInt",curr_kernel,int_output_names,reduced_ints[curr_kernel],NUM_INT_OUTPUTS);
#if AC_DOUBLE_PRECISION
    printf_reduce_funcs("float","float","AcFloat",curr_kernel,float_output_names,reduced_floats[curr_kernel],NUM_FLOAT_OUTPUTS);
#endif
  }
}
static void
gen_return_if_oob(const int curr_kernel)
{

       if(is_boundcond_kernel[curr_kernel])
       {
	       printf("const bool inside_computational_domain = "
			       "vertexIdx.x >= VAL(AC_nmin).x && vertexIdx.x < VAL(AC_nlocal_max).x\n"
			       "&& vertexIdx.y >= VAL(AC_nmin).y && vertexIdx.y < VAL(AC_nlocal_max).y\n"
			       "&& vertexIdx.z >= VAL(AC_nmin).z && vertexIdx.z < VAL(AC_nlocal_max).z;\n"
		     );
	       printf("if(inside_computational_domain) %s;",
			       AC_CPU_BUILD ? "continue" : "return"
			       );
       }
       if(is_raytracing_kernel(curr_kernel))
       {

	       if(kernel_accesses_ray_direction(curr_kernel,(int3){0,0,1}) || kernel_accesses_ray_direction(curr_kernel,(int3){0,0,-1})) 
	       {
       			printf("const bool out_of_bounds = vertexIdx.x >= end.x || vertexIdx.y >= end.y;\n");
	       }
	       else if(kernel_accesses_ray_direction(curr_kernel,(int3){0,1,0}) || kernel_accesses_ray_direction(curr_kernel,(int3){0,-1,0})) 
	       {
       			printf("const bool out_of_bounds = vertexIdx.x >= end.x || vertexIdx.z >= end.z;\n");
	       }
	       else if(kernel_accesses_ray_direction(curr_kernel,(int3){1,0,0}) || kernel_accesses_ray_direction(curr_kernel,(int3){-1,0,0})) 
	       {
       			printf("const bool out_of_bounds = vertexIdx.y >= end.y || vertexIdx.z >= end.z;\n");
	       }
       }
       else
       {
       		printf("const bool out_of_bounds = vertexIdx.x >= end.x || vertexIdx.y >= end.y || vertexIdx.z >= end.z;\n");
       }
       //TP: with x innermost (see gen_x_inner_block_loops) the profiles are not reduced inside the loops so the ballot is only needed for scalar reductions
       const bool needs_in_loop_ballot = !(kernel_has_block_loops(curr_kernel) && x_inner_block_loops_outer_axis(curr_kernel) && !kernel_reduces_scalar(curr_kernel));
       if(kernel_calls_reduce[curr_kernel] && !AC_CPU_BUILD && needs_in_loop_ballot)
       {
		const char* type = kernel_has_block_loops(curr_kernel) || BUFFERED_REDUCTIONS ? "" : "[[maybe_unused]] const auto";
#if AC_USE_HIP
	       printf("%s AC_INTERNAL_active_threads = __ballot(!out_of_bounds);",type);
#else
	       printf("%s AC_INTERNAL_active_threads = __ballot_sync(0xffffffff,!out_of_bounds);",type);
#endif
    	        //TP: if active threads are contigous i.e. not any inactive threads between active threads
    	        //then can perform the reductions without calculating tids
    		printf("%s AC_INTERNAL_active_threads_are_contiguos = !(AC_INTERNAL_active_threads & (AC_INTERNAL_active_threads+1));",type);
    		//TP: if all threads are active can skip checks checking if target tid is active in reductions
    		printf("%s AC_INTERNAL_all_threads_active = AC_INTERNAL_active_threads+1 == 0;",type);

		int num_reduced = get_num_reduced_vars(NUM_REAL_OUTPUTS,reduced_reals[curr_kernel],REDUCE_SUM);
		num_reduced += get_num_reduced_vars(NUM_REAL_OUTPUTS,reduced_reals[curr_kernel],REDUCE_MAX);
		num_reduced += get_num_reduced_vars(NUM_REAL_OUTPUTS,reduced_reals[curr_kernel],REDUCE_MIN);
		if(num_reduced > 0)
		{
			printf("if(AC_INTERNAL_active_threads == 0){\n");
			if(!(kernel_has_block_loops(curr_kernel) || BUFFERED_REDUCTIONS))
			{
				gen_warp_id();
				gen_lane_id();
				gen_warp_out_index();
			}

			for(int i = 0; i < NUM_REAL_OUTPUTS; ++i)
			{
				if(reduced_reals[curr_kernel][i] == REDUCE_SUM)
				{
					const char* name = real_output_names[i];
					printf("if(lane_id == 0) d_symbol_reduce_scratchpads_real[%s][warp_out_index] = 0.0;",name);
				}
				if(reduced_reals[curr_kernel][i] == REDUCE_MIN)
				{
					const char* name = real_output_names[i];
					printf("if(lane_id == 0) d_symbol_reduce_scratchpads_real[%s][warp_out_index] = AC_REAL_MAX;",name);
				}
				if(reduced_reals[curr_kernel][i] == REDUCE_MAX)
				{
					const char* name = real_output_names[i];
					printf("if(lane_id == 0) d_symbol_reduce_scratchpads_real[%s][warp_out_index] = -AC_REAL_MAX;",name);
				}
			}
			printf("}\n");
		}
       }
       printf("if(out_of_bounds) %s;",is_coop_raytracing_kernel(curr_kernel) || kernel_has_block_loops(curr_kernel) ? "continue" : "return");
       printf("{\n");
  // Enable excluding some internal domain
  //TP: AC_ENABLE_EXCLUDE_INNER comes from a DSL hostdefine (user_defines.h, included above), so it is decided here and not in each generated kernel
#if defined(AC_ENABLE_EXCLUDE_INNER)
  printf("if (DCONST(AC_exclude_inner)) {");
  // printf("const int nix_min = (DCONST(AC_nx_min) + (STENCIL_WIDTH-1)/2);");
  // printf("const int nix_max = (DCONST(AC_nx_max) - (STENCIL_WIDTH-1)/2);");
  // printf("const int niy_min = (DCONST(AC_ny_min) + (STENCIL_HEIGHT-1)/2);");
  // printf("const int niy_max = (DCONST(AC_ny_max) - (STENCIL_HEIGHT-1)/2);");
  // printf("const int niz_min = (DCONST(AC_nz_min) + (STENCIL_DEPTH-1)/2);");
  // printf("const int niz_max = (DCONST(AC_nz_max) - (STENCIL_DEPTH-1)/2);");
  printf("const int nix_min = (start.x + (STENCIL_WIDTH-1)/2);");
  printf("const int nix_max = (end.x - (STENCIL_WIDTH-1)/2);");
  printf("const int niy_min = (start.y + (STENCIL_HEIGHT-1)/2);");
  printf("const int niy_max = (end.y - (STENCIL_HEIGHT-1)/2);");
  printf("const int niz_min = (start.z + (STENCIL_DEPTH-1)/2);");
  printf("const int niz_max = (end.z - (STENCIL_DEPTH-1)/2);");
  printf("if (vertexIdx.x >= nix_min && vertexIdx.x < nix_max && ");
  printf("    vertexIdx.y >= niy_min && vertexIdx.y < niy_max && ");
  printf("    vertexIdx.z >= niz_min && vertexIdx.z < niz_max) { return; }");
  printf("}");
#endif
}

static void
prefetch_output_elements_and_gen_prev_function(const bool gen_mem_accesses, const int cur_kernel)
{
  if(gen_mem_accesses) return;
  // Read vba.out
#if 0
  // Original (compute when needed)
  // SINGLEPASS_INTEGRATION=ON, 4.97 ms (full step, 128^3)
  // SINGLEPASS_INTEGRATION=OFF, 6.09 ms (full step, 128^3)
  printf("const auto previous __attribute__((unused)) =[&](const Field& field)"
         "{ return vba.out[field][idx]; };");
#else
  // Prefetch output fields
  // SINGLEPASS_INTEGRATION=ON, 4.18 ms (full step, 128^3)
  // SINGLEPASS_INTEGRATION=OFF, 4.77 ms (full step, 128^3)
  //TP: don't gen previous at all if no fields use it. Done to declutter the resulting code and to speedup compilation
  // Note: previous() not enabled for profiles to avoid overhead.
  // Can reconsider if there would be use for it.
  if(!previous_called_statically[cur_kernel]) return;
  bool gen_previous = false;
  for(int field = 0;  field < NUM_ALL_FIELDS; ++field) gen_previous |= previous_accessed[cur_kernel][field];
  if(!gen_previous) 
  {
  	if(kernel_references("previous_base")) printf("const auto previous_base __attribute__((unused)) = [&](const Field& field) {(void)field; return (AcReal)NAN;};");
	return;
  }
  for (int field = 0; field < NUM_ALL_FIELDS; ++field)
  {
    if(previous_accessed[cur_kernel][field] && !(previous_accessed[cur_kernel][field] & AC_PREVIOUS_DYNAMIC_CALL))
    {
      printf("const auto f%s_prev = (AcReal)((%s)vba.out[%s])[idx];", field_names[field], get_ptr_type(field), field_names[field]);
    }
  }

  printf("const auto previous_base __attribute__((unused)) = [&](const Field& field)"
         "{ switch (field) {");
  for (int field = 0; field < NUM_ALL_FIELDS; ++field)
  {
    if(previous_accessed[cur_kernel][field] && !(previous_accessed[cur_kernel][field] & AC_PREVIOUS_DYNAMIC_CALL))
    {
      printf("case %s: { return f%s_prev; }", field_names[field], field_names[field]);
    }
  }
  //TP: the fields read on demand (previous() in long rolled loops) share one read through vba.out[field] per pointer type
  //    instead of one case per field. The pointer type with the most such fields is served by the default branch.
  const char* default_ptr_type = NULL;
  {
    int best = 0;
    for (int field = 0; field < NUM_ALL_FIELDS; ++field)
    {
      if(!(previous_accessed[cur_kernel][field] & AC_PREVIOUS_DYNAMIC_CALL)) continue;
      const char* type = get_ptr_type(field);
      int count = 0;
      for (int other = 0; other < NUM_ALL_FIELDS; ++other)
        if((previous_accessed[cur_kernel][other] & AC_PREVIOUS_DYNAMIC_CALL) && !strcmp(type,get_ptr_type(other))) ++count;
      if(count > best) { best = count; default_ptr_type = type; }
    }
  }
  {
    const char* types[] = {"AcReal*","float*","__half*"};
    for (size_t t = 0; t < sizeof(types)/sizeof(types[0]); ++t)
    {
      if(default_ptr_type && !strcmp(types[t],default_ptr_type)) continue;
      bool any = false;
      for (int field = 0; field < NUM_ALL_FIELDS; ++field)
      {
        if(!(previous_accessed[cur_kernel][field] & AC_PREVIOUS_DYNAMIC_CALL)) continue;
        if(strcmp(get_ptr_type(field),types[t])) continue;
        printf("case %s:", field_names[field]);
        any = true;
      }
      if(any) printf("{ return (AcReal)((%s)vba.out[field])[idx]; }", types[t]);
    }
  }
  if(default_ptr_type)
    printf("default: return (AcReal)((%s)vba.out[field])[idx];", default_ptr_type);
  else
    printf("default: return (AcReal)NAN;");
  printf("}");
  printf("};");
#endif
}


void
gen_analysis_stencils(FILE* stream)
{
  for (size_t i = 0; i < NUM_STENCILS; ++i)
    fprintf(stream,"const auto %s=[&](const auto& field_in)"
           "{stencils_accessed[field_in][stencil_%s]=1;return AcReal(1.0);};",
           stencil_names[i], stencil_names[i]);
}

void
gen_stencil_accesses()
{
  gen_kernel_block_loops(0);
  gen_return_if_oob(0);
}

/** ct_const_weights: Compile-time constant weights
  If ct_const_weights = false, the stencil coeffs are fetched from constant
  memory at runtime
*/
/*
static void
prefetch_stencil_coeffs(const int curr_kernel, const bool ct_const_weights)
{
  // Prefetch stencil coefficients to local memory
  int coeff_initialized[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT]
                       [STENCIL_WIDTH] = {0};
  for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
    for (int height = 0; height < STENCIL_HEIGHT; ++height) {
      for (int width = 0; width < STENCIL_WIDTH; ++width) {
        for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {

          int stencil_accessed = 0;
          for (int field = 0; field < NUM_ALL_FIELDS; ++field)
            stencil_accessed |= stencils_accessed[curr_kernel][field][stencil];
          if (!stencil_accessed)
            continue;

          if (stencils[stencil][depth][height][width] &&
              !coeff_initialized[stencil][depth][height][width]) {
            printf("const auto s%d_%d_%d_%d = ", //
                   stencil, depth, height, width);

            if (ct_const_weights)
              printf("%s;", stencils[stencil][depth][height][width]);
            else
              printf("stencils[%d][%d][%d][%d];", stencil, depth, height,
                     width);

            coeff_initialized[stencil][depth][height][width] = 1;
          }
        }
      }
    }
  }
}

static void
prefetch_stencil_elements(const int curr_kernel)
{
  // Prefetch stencil elements to local memory
  int cell_initialized[NUM_ALL_FIELDS][STENCIL_DEPTH][STENCIL_HEIGHT]
                      [STENCIL_WIDTH] = {0};
  for (int field = 0; field < NUM_ALL_FIELDS; ++field) {
    for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
      for (int height = 0; height < STENCIL_HEIGHT; ++height) {
        for (int width = 0; width < STENCIL_WIDTH; ++width) {
          for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {

            // Skip if the stencil is not used
            if (!stencils_accessed[curr_kernel][field][stencil])
              continue;

            if (stencils[stencil][depth][height][width] &&
                !cell_initialized[field][depth][height][width]) {
              printf("const auto f%d_%d_%d_%d = ", //
                     field, depth, height, width);
              printf("AC_READ_ONLY_LOAD(");
              printf("vba.in[%d][DEVICE_VTXBUF_IDX(vertexIdx.x+(%d),vertexIdx.y+(%d), "
                     "vertexIdx.z+(%d))]",
                     field, -STENCIL_ORDER / 2 + width,
                     -STENCIL_ORDER / 2 + height, -STENCIL_ORDER / 2 + depth);
              printf(")");
              printf(";");
              cell_initialized[field][depth][height][width] = 1;
            }
          }
        }
      }
    }
  }
}

static void
compute_stencil_ops(const int curr_kernel)
{
  int stencil_initialized[NUM_ALL_FIELDS][NUM_STENCILS] = {0};
  for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
    for (int height = 0; height < STENCIL_HEIGHT; ++height) {
      for (int width = 0; width < STENCIL_WIDTH; ++width) {
        for (int field = 0; field < NUM_ALL_FIELDS; ++field) {
          for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {

            // Skip if the stencil is not used
            if (!stencils_accessed[curr_kernel][field][stencil])
              continue;

            if (stencils[stencil][depth][height][width]) {
              if (!stencil_initialized[field][stencil]) {
                printf("auto f%d_s%d = ", field, stencil);
                printf("s%d_%d_%d_%d * %s(f%d_%d_%d_%d);", //
                       stencil, depth, height, width,
                       stencil_unary_ops[stencil], field, depth, height, width);

                stencil_initialized[field][stencil] = 1;
              }
              else {
                printf("f%d_s%d = ", field, stencil);
                printf("%s(f%d_s%d,"
                       "s%d_%d_%d_%d * %s(f%d_%d_%d_%d)"
                       ");",
                       stencil_binary_ops[stencil], field, stencil, //
                       stencil, depth, height, width,               //
                       stencil_unary_ops[stencil], field, depth, height, width);
              }
            }
          }
        }
      }
    }
  }

  for (int field = 0; field < NUM_ALL_FIELDS; ++field)
    for (int stencil = 0; stencil < NUM_STENCILS; ++stencil)
      if (stencil_initialized[field][stencil] !=
          stencils_accessed[curr_kernel][field][stencil])
        raise_error("stencil_initialized != stencil_accessed, this affects "
                    "gen_stencil_functions (stencil_accessed should be "
                    "replaced with stencil_initialized)");
}
*/
static bool
stencil_accesses_z_ghost_zone(const size_t stencil)
{
  // Check which stencils are invalid for profiles
  // (computed in a new array to avoid side effects).
    bool res = false;
    for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
      for (int height = 0; height < STENCIL_HEIGHT; ++height) {
        for (int width = 0; width < STENCIL_WIDTH; ++width) {
	  const bool dmid = (depth == (STENCIL_DEPTH-1)/2);
          res |= !dmid && stencils[stencil][depth][height][width];
        }
      }
    }
    return res;
}

static bool
stencil_accesses_y_ghost_zone(const size_t stencil)
{
  // Check which stencils are invalid for profiles
  // (computed in a new array to avoid side effects).
    bool res = false;
    for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
      for (int height = 0; height < STENCIL_HEIGHT; ++height) {
        for (int width = 0; width < STENCIL_WIDTH; ++width) {
	  const bool hmid = (height == (STENCIL_HEIGHT-1)/2);
          res |= !hmid && stencils[stencil][depth][height][width];
        }
      }
    }
    return res;
}

static bool
stencil_accesses_x_ghost_zone(const size_t stencil)
{
  // Check which stencils are invalid for profiles
  // (computed in a new array to avoid side effects).
    bool res = false;
    for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
      for (int height = 0; height < STENCIL_HEIGHT; ++height) {
        for (int width = 0; width < STENCIL_WIDTH; ++width) {
	  const bool wmid = (width == (STENCIL_WIDTH-1)/2);
          res |= !wmid && stencils[stencil][depth][height][width];
        }
      }
    }
    return res;
}

static bool
stencil_valid_for_profile(const int stencil, const AcProfileType type)
{
	if(type == PROFILE_X) 
		 return !(stencil_accesses_y_ghost_zone(stencil) || stencil_accesses_z_ghost_zone(stencil));
	if(type == PROFILE_Y) 
		 return !(stencil_accesses_x_ghost_zone(stencil) || stencil_accesses_z_ghost_zone(stencil));
	if(type == PROFILE_Z) 
		 return !(stencil_accesses_y_ghost_zone(stencil) || stencil_accesses_x_ghost_zone(stencil));
	//TP: the formulas below are valid but for now derivatives on 2d profiles are not supported
	//if(type == PROFILE_XY || type == PROFILE_YX) 
	//	 return !(stencil_accesses_z_ghost_zone(stencil));
	//if(type == PROFILE_XZ || type == PROFILE_ZX) 
	//	 return !(stencil_accesses_y_ghost_zone(stencil));
	//if(type == PROFILE_YZ || type == PROFILE_ZY) 
	//	 return !(stencil_accesses_x_ghost_zone(stencil));
	return false;
}

void printf_stencil_point(const int stencil, const int depth, const int height, const int width);

static bool
kernel_calls_pair_stencils(const int curr_kernel)
{
  for (int stencil = 0; stencil < NUM_STENCILS; ++stencil)
    if (stencil_is_pair[stencil] && stencils_called[curr_kernel][stencil]) return true;
  return false;
}

/*
  Pair stencils operate on two fields a,b: sum_i w_i * a(p_i) * b(p_i)
  The pairs are precomputed in gen_kernel_body in the same way as ordinary stencils (see printf_pair_stencil_point)
  and the pair stencil functions return the precomputed values.
  Since the products commute (a,b) and (b,a) are the same pair and are stored once with field_a <= field_b.
*/
typedef struct {
  int stencil;
  int field_a; // Field enum indices (like the indices of stencils_accessed)
  int field_b;
} PairStencilCall;

typedef struct {
  PairStencilCall* data;
  size_t size;
} PairStencilCalls;

static void
push_pair_stencil_call(PairStencilCalls* calls, const PairStencilCall call)
{
  calls->data = (PairStencilCall*)realloc(calls->data, (calls->size + 1) * sizeof(PairStencilCall));
  calls->data[calls->size++] = call;
}

// The pairs the analysis saw curr_kernel call the pair stencils on
static PairStencilCalls
get_pair_stencil_calls(const int curr_kernel)
{
  PairStencilCalls res = {NULL, 0};
  for (int i = 0; i < num_pair_stencil_calls; ++i) {
    if (pair_stencil_calls[i][0] != curr_kernel) continue;
    const int stencil = pair_stencil_calls[i][1];
    if (!stencil_is_pair[stencil] || !stencils_called[curr_kernel][stencil]) continue;
    push_pair_stencil_call(&res, (PairStencilCall){stencil, pair_stencil_calls[i][2], pair_stencil_calls[i][3]});
  }
  return res;
}

static void
gen_pair_stencil_functions(const int curr_kernel)
{
  const PairStencilCalls calls = get_pair_stencil_calls(curr_kernel);
  for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
    if (!stencil_is_pair[stencil] || !stencils_called[curr_kernel][stencil]) continue;
    printf("const auto %s __attribute__((unused)) = [&](const Field& field_a, const Field& field_b) -> AcReal {",
           stencil_names[stencil]);
    for (size_t i = 0; i < calls.size; ++i) {
      if (calls.data[i].stencil != stencil) continue;
      const int field_a = calls.data[i].field_a;
      const int field_b = calls.data[i].field_b;
      if (field_a == field_b)
        printf("if (field_a == %s && field_b == %s) return f%s_f%s_s%s;",
               field_names[field_a], field_names[field_b],
               field_names[field_a], field_names[field_b], stencil_names[stencil]);
      else
        printf("if ((field_a == %s && field_b == %s) || (field_a == %s && field_b == %s)) return f%s_f%s_s%s;",
               field_names[field_a], field_names[field_b], field_names[field_b], field_names[field_a],
               field_names[field_a], field_names[field_b], stencil_names[stencil]);
    }
    printf("(void) field_a; (void) field_b; return (AcReal)NAN;");
    printf("};");
  }
  free(calls.data);
}

void printf_stencil_point(const int stencil, const int depth, const int height, const int width);
//TP: the same sum over the stencil points as the preloads in gen_kernel_body but read through a pointer of its own.
//    The field is the runtime argument of the stencil function (vba.in[field] works for both the default and the
//    contiguous variants), so one body serves all on-demand fields sharing the pointer type and dimensions of field
static void
printf_on_demand_stencil(const int curr_kernel, const int field, const int stencil)
{
  (void)curr_kernel;
  printf("const %s const ac_on_demand_ptr = ((const %s)vba.in[field])"
         " + DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x,vertexIdx.y,vertexIdx.z,VAL(%s));",
         get_ptr_type(field), get_ptr_type(field), vtxbuf_dims_str[field]);
  bool initialized = false;
  for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
    for (int height = 0; height < STENCIL_HEIGHT; ++height) {
      for (int width = 0; width < STENCIL_WIDTH; ++width) {
        if (!stencils[stencil][depth][height][width]) continue;
        if (!initialized) printf("auto ac_on_demand_res = ");
        else              printf("ac_on_demand_res = %s(ac_on_demand_res, ", stencil_binary_ops[stencil]);
        printf_stencil_point(stencil,depth,height,width);
        printf("%s((AcReal)AC_READ_ONLY_LOAD(ac_on_demand_ptr[DEVICE_VARIABLE_VTXBUF_IDX((%d),(%d),(%d),VAL(%s))]))%s;",
               stencil_unary_ops[stencil],
               -STENCIL_ORDER / 2 + width, -STENCIL_ORDER / 2 + height, -STENCIL_ORDER / 2 + depth,
               vtxbuf_dims_str[field], initialized ? ")" : "");
        initialized = true;
      }
    }
  }
  printf("return ac_on_demand_res;");
}
static void
gen_stencil_functions(const int curr_kernel)
{
  gen_pair_stencil_functions(curr_kernel);
  for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
    if(!stencils_called[curr_kernel][stencil]) continue;
    if(stencil_is_pair[stencil]) continue;
    bool gen_stencil = false;
    for (int field = 0; field < NUM_ALL_FIELDS; ++field) gen_stencil |= (stencils_accessed[curr_kernel][field][stencil] & AC_STENCIL_CALL);
    if(!gen_stencil)
    {
	    printf("const auto %s __attribute__((unused)) = [&](const Field& field) { (void) field; return (AcReal)NAN;};",stencil_names[stencil]);
	    continue;
    }
    printf("const auto %s __attribute__((unused)) = [&](const auto& field){",
           stencil_names[stencil]);
    printf("switch (field) {");
    for (int field = 0; field < NUM_ALL_FIELDS; ++field)
    {
      if (stencil_computed_on_demand(curr_kernel,field,stencil)) continue;
      if ((stencils_accessed[curr_kernel][field][stencil] & AC_STENCIL_CALL))
      {
        printf("case %s: return f%s_s%s;", field_names[field], field_names[field], stencil_names[stencil]);
      }
    }
    //TP: the on-demand fields share one body per (pointer type, dimensions) class instead of one per field,
    //    otherwise the stencil functions grow linearly with the number of fields (e.g. per-species dust fields).
    //    The largest class is served by the default branch, the others get their own case labels
    int* on_demand_class = (int*)malloc(NUM_ALL_FIELDS*sizeof(int));
    int* class_size      = (int*)calloc(NUM_ALL_FIELDS, sizeof(int));
    int default_class    = -1;
    for (int field = 0; field < NUM_ALL_FIELDS; ++field)
    {
      on_demand_class[field] = -1;
      if (!stencil_computed_on_demand(curr_kernel,field,stencil)) continue;
      on_demand_class[field] = field;
      for (int other = 0; other < field; ++other)
      {
        if (on_demand_class[other] != other) continue;
        const int other_field = other;
        if (!strcmp(get_ptr_type(other_field), get_ptr_type(field)) && !strcmp(vtxbuf_dims_str[other_field], vtxbuf_dims_str[field]))
        {
          on_demand_class[field] = other;
          break;
        }
      }
      const int c = on_demand_class[field];
      ++class_size[c];
      if (default_class < 0 || class_size[c] > class_size[default_class]) default_class = c;
    }
    for (int c = 0; c < NUM_ALL_FIELDS; ++c)
    {
      if (c == default_class || !class_size[c] || on_demand_class[c] != c) continue;
      for (int field = c; field < NUM_ALL_FIELDS; ++field)
        if (on_demand_class[field] == c)
          printf("case %s:", field_names[field]);
      printf("{");
      printf_on_demand_stencil(curr_kernel,c,stencil);
      printf("}");
    }
    if (default_class >= 0)
    {
      printf("default: {");
      printf_on_demand_stencil(curr_kernel,default_class,stencil);
      printf("}");
    }
    else
      printf("default: return (AcReal)NAN;");
    free(on_demand_class);
    free(class_size);

    printf("}");
    printf("};");
  }
  {
  	for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
    	  if(!stencils_called[curr_kernel][stencil]) continue;
    	  if(stencil_is_pair[stencil]) continue;
  	  bool gen_stencil = false;
  	  for (int profile = 0; profile < NUM_PROFILES; ++profile) gen_stencil |= (stencils_accessed[curr_kernel][NUM_ALL_FIELDS + profile][stencil] & AC_STENCIL_CALL);
  	  if(!gen_stencil)
  	  {
  	          printf("const auto %s_profile __attribute__((unused)) = [&](const Profile& profile) { (void) profile; return (AcReal)NAN;};",stencil_names[stencil]);
  	          continue;
  	  }
  	  printf("const auto %s_profile __attribute__((unused)) = [&](const Profile& profile){",
  	         stencil_names[stencil]);
  	  printf("switch (profile) {");
  	  for (int profile = 0; profile < NUM_PROFILES; ++profile) {
  	    if ((stencils_accessed[curr_kernel][NUM_ALL_FIELDS + profile][stencil] & AC_STENCIL_CALL) && stencil_valid_for_profile(stencil,prof_types[profile]))
	    {
  	      printf("case %s: return p%d_s%d;", profile_names[profile], profile,
  	             stencil);
	    }
  	  }

  	  printf("default: return (AcReal)NAN;");
  	  printf("}");
  	  printf("};");
  	}
  }
  for (int ray = 0; ray < NUM_RAYS; ++ray)
  {
      char incoming_name[256], outgoing_name[256];
      snprintf(incoming_name, sizeof(incoming_name), "incoming_%s", ray_names[ray]);
      snprintf(outgoing_name, sizeof(outgoing_name), "outgoing_%s", ray_names[ray]);
      if(kernel_references(incoming_name))
      {
      printf("const auto incoming_%s __attribute__((unused)) = [&](const Field& field) {"
             "switch (field) {"
      		,ray_names[ray]);
      for (int field = 0; field < NUM_ALL_FIELDS; ++field)
      {
    	if ((incoming_ray_value_accessed[curr_kernel][field][ray]))
	{
      		printf("case %s: return f%s_incoming_r%s;", field_names[field], field_names[field],ray_names[ray]);
	}
      }
      printf("default: return (AcReal)NAN;");
      printf("}"
             "};");
      }

      if(kernel_references(outgoing_name))
      {
      printf("const auto outgoing_%s __attribute__((unused)) = [&](const Field& field) {"
             "switch (field) {"
      		,ray_names[ray]);
      for (int field = 0; field < NUM_ALL_FIELDS; ++field)
      {
    	if ((outgoing_ray_value_accessed[curr_kernel][field][ray]))
	{
      		printf("case %s: return f%s_outgoing_r%s;", field_names[field], field_names[field],ray_names[ray]);
	}
      }
      printf("default: return (AcReal)NAN;");
      printf("}"
             "};");
      }

  }
}

typedef struct {
  uint64_t x, y;
} uint2_64;

typedef struct {
  uint64_t x, y, z;
} uint3_64;

/**
static inline uint64_t
nearest_power_of_to_above(const uint64_t i)
{
  uint64_t power = 1;
  while (power < i)
    power *= 2;
  return power;
}

static inline uint2_64
morton2(const uint64_t pid)
{
  uint64_t i, j;
  i = j = 0;

  for (int bit = 0; bit <= 32; ++bit) {
    const uint64_t mask = 0x1l << 2 * bit;
    i |= ((pid & (mask << 0)) >> 1 * bit) >> 0;
    j |= ((pid & (mask << 1)) >> 1 * bit) >> 1;
  }
  return (uint2_64){i, j};
}

static inline uint3_64
morton3(const uint64_t pid)
{
  uint64_t i, j, k;
  i = j = k = 0;

  for (int bit = 0; bit <= 21; ++bit) {
    const uint64_t mask = 0x1l << 3 * bit;
    i |= ((pid & (mask << 0)) >> 2 * bit) >> 0;
    j |= ((pid & (mask << 1)) >> 2 * bit) >> 1;
    k |= ((pid & (mask << 2)) >> 2 * bit) >> 2;
  }
  return (uint3_64){i, j, k};
}
**/

uint64_t
max(const uint64_t a, const uint64_t b)
{
  return a > b ? a : b;
}
void
printf_stencil_point(const int stencil, const int depth, const int height, const int width)
{
	const bool no_load = false;
	const char* coeff = stencils[stencil][depth][height][width];
	if(!strcmp(coeff,"1")) return;
	if(!strstr(coeff,"DCONST") && no_load)
	    printf("%s *",coeff);
	else
	    printf("stencils[%d][%d][%d][%d] *",stencil,depth,height,width);
}
void
printf_stencil_read(const int curr_kernel, const int field, const int width, const int height, const int depth)
{
   if(is_raytracing_kernel(curr_kernel))
   {
	if(
	      width  != STENCIL_ORDER / 2
	   || height != STENCIL_ORDER / 2
	   || depth  != STENCIL_ORDER / 2
	 )
	{
		fprintf(stderr,"Cannot not use stencils together with raytracing!!\n");
	}
   }
   if(is_x_raytrace_kernel(curr_kernel) && !AC_CPU_BUILD)
   {
	printf("shared_mem_for_rays[threadIdx.y + shared_mem_z_stride*(threadIdx.z) + f%s_ray_index + shared_mem_x_offset + shared_mem_x_stride]",field_names[field]);
   }
   else if(accesses_z_ray(curr_kernel) && SHARED_MEM_Z_RAYS && !AC_CPU_BUILD)
   {
	printf("shared_mem_for_rays[threadIdx.x + blockDim.x*(threadIdx.y) + f%s_ray_index + shared_mem_z_offset + shared_mem_z_stride]",field_names[field]);
   }
   
   else
   {
	// Offset relative to the per-field base pointer (see printf_stencil_base_pointers).
	// Only the offset depends on the stencil point, so with compile-time dims it folds into an immediate
   	printf("(AcReal)AC_READ_ONLY_LOAD(");
   	printf("f%s_base_ptr"
   	       "[DEVICE_VARIABLE_VTXBUF_IDX((%d),(%d),(%d),VAL(%s))])",
   	       field_names[field], -STENCIL_ORDER / 2 + width,
   	       -STENCIL_ORDER / 2 + height,
   	       -STENCIL_ORDER / 2 + depth,
   	       vtxbuf_dims_str[field]
   	       );
   }
}
//TP: stencils_accessed comes from the analysis of the kernels before code elimination, while stencils_called is computed from the final code.
//    The preloaded stencil values are only read by the stencil functions which are generated only for the called stencils (gen_stencil_functions),
//    so the stencils not called anymore, e.g. in kernels emptied as duplicates (dedup_optimized_kernels in codegen.c), need not be preloaded
static bool
stencil_preload_needed(const int curr_kernel, const int field_or_profile, const int stencil)
{
	return (stencils_accessed[curr_kernel][field_or_profile][stencil] & AC_STENCIL_CALL) && stencils_called[curr_kernel][stencil]
		&& !stencil_computed_on_demand(curr_kernel,field_or_profile,stencil);
}
static bool
stencil_reads_use_base_pointer(const int curr_kernel)
{
   if(is_x_raytrace_kernel(curr_kernel) && !AC_CPU_BUILD) return false;
   if(accesses_z_ray(curr_kernel) && SHARED_MEM_Z_RAYS && !AC_CPU_BUILD) return false;
   return true;
}
void
printf_stencil_base_pointers(const int curr_kernel)
{
   if(!stencil_reads_use_base_pointer(curr_kernel)) return;
   for (int field = 0; field < NUM_ALL_FIELDS; ++field) {
	bool accessed = false;
	for (int stencil = 0; stencil < NUM_STENCILS; ++stencil)
		accessed |= stencil_preload_needed(curr_kernel,field,stencil);
	if(!accessed) continue;
	printf("const %s const f%s_base_ptr = ((const %s)vba.in[%s])"
	       " + DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x,vertexIdx.y,vertexIdx.z,VAL(%s));",
	       get_ptr_type(field), field_names[field],
	       get_ptr_type(field), field_names[field],
	       vtxbuf_dims_str[field]);
   }
}

// Accumulates one stencil point of the pair stencils: f<A>_f<B>_s<stencil> = sum_i w_i * A(p_i) * B(p_i)
static void
printf_pair_stencil_point(const int curr_kernel, const PairStencilCalls calls, const int depth, const int height, const int width, int* pair_initialized)
{
  for (size_t i = 0; i < calls.size; ++i) {
    const int stencil = calls.data[i].stencil;
    if (!stencils[stencil][depth][height][width]) continue;
    const int field_a = calls.data[i].field_a;
    const int field_b = calls.data[i].field_b;
    if (!pair_initialized[i])
      printf("auto f%s_f%s_s%s = ", field_names[field_a], field_names[field_b], stencil_names[stencil]);
    else
      printf("f%s_f%s_s%s = %s(f%s_f%s_s%s, ", field_names[field_a], field_names[field_b], stencil_names[stencil],
             stencil_binary_ops[stencil], field_names[field_a], field_names[field_b], stencil_names[stencil]);
    printf_stencil_point(stencil,depth,height,width);
    printf("%s(", stencil_unary_ops[stencil]);
    printf_stencil_read(curr_kernel,field_a,width,height,depth);
    printf("*");
    printf_stencil_read(curr_kernel,field_b,width,height,depth);
    printf(")%s;", pair_initialized[i] ? ")" : "");
    pair_initialized[i] = 1;
  }
}

void
gen_kernel_body(const int curr_kernel)
{
  const bool gen_mem_accesses = false;
  if (IMPLEMENTATION != IMPLICIT_CACHING) {
    if (kernel_calls_pair_stencils(curr_kernel)) {
      fprintf(stderr, "Fatal error: PairSum stencils not supported with other "
                      "than IMPLEMENTATION=IMPLICIT_CACHING\n");
      exit(EXIT_FAILURE);
    }
    if (NUM_PROFILES > 0) {
      fprintf(stderr, "Fatal error: NUM_PROFILES > 0 not supported with other "
                      "than IMPLEMENTATION=IMPLICIT_CACHING\n");
      return;
    }
  }
  switch (IMPLEMENTATION) {
  case IMPLICIT_CACHING: {
    gen_kernel_prefix(curr_kernel);
    gen_return_if_oob(curr_kernel);
    populate_shared_mem_for_rays(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);

    int stencil_initialized[NUM_ALL_FIELDS + NUM_PROFILES][NUM_STENCILS] = {0};
    // const size_t nbx  = nearest_power_of_to_above(STENCIL_WIDTH);
    // const size_t nby  = nearest_power_of_to_above(STENCIL_HEIGHT);
    // const size_t nbz  = nearest_power_of_to_above(STENCIL_DEPTH);
    // const size_t nall = max(nbz, max(nby, nbx));
    // for (size_t i = 0; i < nall * nall * nall; ++i) {
    //   const uint3_64 spatial = morton3(i);
    //   const int width        = spatial.x;
    //   const int height       = spatial.y;
    //   const int depth        = spatial.z;
    //   if (width >= STENCIL_WIDTH)
    //     continue;
    //   if (height >= STENCIL_HEIGHT)
    //     continue;
    //   if (depth >= STENCIL_DEPTH)
    //     continue;

    // for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
    //   const size_t nbx  = nearest_power_of_to_above(STENCIL_WIDTH);
    //   const size_t nby  = nearest_power_of_to_above(STENCIL_HEIGHT);
    //   const size_t nall = max(nbx, nby);
    //   for (size_t i = 0; i < nall * nall; ++i) {
    //     const uint2_64 spatial = morton2(i);
    //     const int width        = spatial.x;
    //     const int height       = spatial.y;
    //     if (width >= STENCIL_WIDTH)
    //       continue;
    //     if (height >= STENCIL_HEIGHT)
    //       continue;

    // BLOCK_SIZE is the number fields processed in sequence
    // f.ex. BLOCK_SIZE = 2 results in the following evaluation order:
    //
    //    f0_s0 += ...
    //    f1_s0 += ...
    //    f0_s1 += ...
    //    f1_s1 += ...
    //
    // BLOCK_SIZE=NUM_ALL_FIELDS by default (the original implementation)
    // tradeoff:
    //  A) larger BLOCK_SIZE
    //    + deeper instruction pipeline (instruction-level parallelism)
    //    - larger working set (can cause cache thrashing)
    //  B) smaller BLOCK_SIZE =
    //    + smaller working set (better cache locality)
    //    - shallower instruction pipeline (more stalling due to data
    //    dependencies)
    const int BLOCK_SIZE = NUM_ALL_FIELDS;
    const int NUM_BLOCKS = (NUM_ALL_FIELDS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (BLOCK_SIZE * NUM_BLOCKS < NUM_ALL_FIELDS)
    {
      raise_error("Invalid BLOCK_SIZE * NUM_BLOCKS, was smaller than "
                  "NUM_ALL_FIELDS in stencilgen.c\n");
    }

      printf_stencil_base_pointers(curr_kernel);
      const PairStencilCalls pair_calls = get_pair_stencil_calls(curr_kernel);
      int* pair_initialized = (int*)calloc(pair_calls.size+1,sizeof(int));
      for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
        for (int height = 0; height < STENCIL_HEIGHT; ++height) {
          for (int width = 0; width < STENCIL_WIDTH; ++width) {
            for (int field_block = 0; field_block < NUM_BLOCKS; ++field_block) {
              for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
                for (int foffset = 0; foffset < BLOCK_SIZE; ++foffset) {
                  const int field = foffset + field_block * BLOCK_SIZE;
                  if (field >= NUM_ALL_FIELDS)
                    break;

                  // Skip if the stencil is not used
                  if (!stencil_preload_needed(curr_kernel,field,stencil))
                    continue;
                  // Pair stencils are computed in gen_stencil_functions
                  if (stencil_is_pair[stencil])
                    continue;
                  if (stencils[stencil][depth][height][width]) {
                    if (!stencil_initialized[field][stencil]) {
                      printf("auto f%s_s%s = ", field_names[field], stencil_names[stencil]);
		    }
		    else
		    {
                      printf("f%s_s%s = ", field_names[field], stencil_names[stencil]);
                      printf("%s(f%s_s%s, ", stencil_binary_ops[stencil], field_names[field],
                             stencil_names[stencil]);
		    }
		    printf_stencil_point(stencil,depth,height,width);
                    printf("%s(", stencil_unary_ops[stencil]);
		    printf_stencil_read(curr_kernel,field,width,height,depth);
		    printf(")"
		           "%s"
		           ";"
			   ,stencil_initialized[field][stencil] ? ")" : ""
		           );
                    stencil_initialized[field][stencil] = 1;
                  }
                }
              }
            }
            printf_pair_stencil_point(curr_kernel,pair_calls,depth,height,width,pair_initialized);
          }
        }
      }
      free(pair_initialized);
      free(pair_calls.data);
      if(is_x_raytrace_kernel(curr_kernel) && !AC_CPU_BUILD)
      {
      	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
      	{
      	  for(int ray = 0; ray < NUM_RAYS; ++ray)
      	  {
      	  	if(incoming_ray_value_accessed[curr_kernel][field][ray])
      	  	{
      	  	   printf("const auto f%s_incoming_r%s = shared_mem_for_rays[(threadIdx.y-(%d)) + shared_mem_z_stride*(threadIdx.z-(%d)) + f%s_ray_index + shared_mem_x_offset];", field_names[field], ray_names[ray],ray_directions[ray].y, ray_directions[ray].z,field_names[field]);
      	  	}
      	  	if(outgoing_ray_value_accessed[curr_kernel][field][ray])
      	  	{

      	  	   printf("const auto f%s_outgoing_r%s = shared_mem_for_rays[(threadIdx.y+(%d)) + blockDim.y*(threadIdx.z+(%d)) + f%s_ray_index + shared_mem_x_offset + 2*shared_mem_x_stride];", field_names[field], ray_names[ray],ray_directions[ray].y, ray_directions[ray].z,field_names[field]);
      	  	}
      	  }
      	}
      }
      else if(accesses_z_ray(curr_kernel) && SHARED_MEM_Z_RAYS)
      {
      	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
      	{
      	  for(int ray = 0; ray < NUM_RAYS; ++ray)
      	  {
      	  	if(incoming_ray_value_accessed[curr_kernel][field][ray])
      	  	{
      	  	   printf("const auto f%s_incoming_r%s = shared_mem_for_rays[(threadIdx.x-(%d)) + blockDim.x*(threadIdx.y-(%d)) + f%s_ray_index + shared_mem_z_offset];", field_names[field], ray_names[ray],ray_directions[ray].x, ray_directions[ray].y,field_names[field]);
      	  	}
      	  	if(outgoing_ray_value_accessed[curr_kernel][field][ray])
      	  	{
      	  	   printf("const auto f%s_outgoing_r%s = shared_mem_for_rays[(threadIdx.x+(%d)) + blockDim.x*(threadIdx.y+(%d)) + f%s_ray_index + shared_mem_z_offset + 2*shared_mem_z_stride];", field_names[field], ray_names[ray],ray_directions[ray].x, ray_directions[ray].y,field_names[field]);
      	  	}
      	  }
      	}
      }
      else
      {
      	for(int field = 0; field < NUM_ALL_FIELDS; ++field)
      	{
      	  for(int ray = 0; ray < NUM_RAYS; ++ray)
      	  {
      	  	if(incoming_ray_value_accessed[curr_kernel][field][ray])
      	  	{
      	  	   printf("const auto f%s_incoming_r%s = ", field_names[field], ray_names[ray]);
      	  	   printf("(");
      	  	   printf("(");
      	  	   printf("(AcReal)((%s)vba.in[%s])"
      	  	          "[DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x-(%d),vertexIdx.y-(%d), "
      	  	          "vertexIdx.z-(%d),VAL(%s))])",
			  get_ptr_type(field),
      	  	          field_names[field],
      	  		  ray_directions[ray].x,
      	  		  ray_directions[ray].y,
      	  		  ray_directions[ray].z,
      	  	          vtxbuf_dims_str[field]
      	  	          );
      	  	   printf(")");
      	  	   printf(";");
      	  	}
      	  	if(outgoing_ray_value_accessed[curr_kernel][field][ray])
      	  	{
      	  	   printf("const auto f%s_outgoing_r%s = ", field_names[field], ray_names[ray]);
      	  	   printf("(");
      	  	   printf("(");
      	  	   printf("(AcReal)((%s)vba.in[%s])"
      	  	          "[DEVICE_VARIABLE_VTXBUF_IDX(vertexIdx.x+(%d),vertexIdx.y+(%d), "
      	  	          "vertexIdx.z+(%d),VAL(%s))])",
			  get_ptr_type(field),
      	  	          field_names[field],
      	  		  ray_directions[ray].x,
      	  		  ray_directions[ray].y,
      	  		  ray_directions[ray].z,
      	  	          vtxbuf_dims_str[field]
      	  	          );
      	  	   printf(")");
      	  	   printf(";");
      	  	}
      	  }
      	}
      }
    // Uncomment to print valid stencils
    // for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
    //   fprintf(stderr, "Stencil %s (%du): %d\n", stencil_names[stencil],
    //   stencil,
    //           stencil_valid_for_profiles[stencil]);
    // }

    // Profiles
    const int PROFILE_BLOCK_SIZE = NUM_PROFILES;
    const int NUM_PROFILE_BLOCKS = NUM_PROFILES ? (NUM_PROFILES +
                                                   PROFILE_BLOCK_SIZE - 1) /
                                                      PROFILE_BLOCK_SIZE
                                                : 0;
    if (PROFILE_BLOCK_SIZE * NUM_PROFILE_BLOCKS < NUM_PROFILES)
      raise_error(
          "Invalid PROFILE_BLOCK_SIZE * NUM_PROFILE_BLOCKS, was smaller than "
          "NUM_PROFILES in stencilgen.c\n");
    for (int depth = 0; depth < STENCIL_DEPTH; ++depth) {
      for (int height = 0; height < STENCIL_HEIGHT; ++height) {
        for (int width = 0; width < STENCIL_WIDTH; ++width) {
          for (int profile_block = 0; profile_block < NUM_PROFILE_BLOCKS;
               ++profile_block) {
            for (int stencil = 0; stencil < NUM_STENCILS; ++stencil) {
              for (int foffset = 0; foffset < PROFILE_BLOCK_SIZE; ++foffset) {
                const int profile = foffset +
                                    profile_block * PROFILE_BLOCK_SIZE;
                if (profile >= NUM_PROFILES)
                  break;

                // Skip if the stencil is not used
                if (!stencil_preload_needed(curr_kernel,NUM_ALL_FIELDS + profile,stencil))
                  continue;

                // Skip if the stencil is invalid for profiles
                if (!stencil_valid_for_profile(stencil,prof_types[profile]))
                  continue;
                // Pair stencils are not supported for profiles
                if (stencil_is_pair[stencil])
                  continue;

		const char* vertex_idx = prof_types[profile] == PROFILE_X ? "vertexIdx.x" :
					 prof_types[profile] == PROFILE_Y ? "vertexIdx.y" :
					 prof_types[profile] == PROFILE_Z ? "vertexIdx.z" :
					 NULL;
		const int   offset     = prof_types[profile] == PROFILE_X ? -STENCIL_ORDER/2 + width :
					 prof_types[profile] == PROFILE_Y ? -STENCIL_ORDER/2 + height:
					 prof_types[profile] == PROFILE_Z ? -STENCIL_ORDER/2 + depth :
					 0;

                if (stencils[stencil][depth][height][width]) {
                  if (!stencil_initialized[NUM_ALL_FIELDS + profile][stencil]) {
                    printf("auto p%d_s%d = ", profile, stencil);
		    printf_stencil_point(stencil,depth,height,width);
                    printf("%s(", stencil_unary_ops[stencil]);
                    printf("AC_READ_ONLY_LOAD(");
                    printf("vba.profiles.in[%d]"
                           "[%s+(%d)])",
                           profile, vertex_idx, offset);
                    printf(")");
                    printf(";");

                    stencil_initialized[NUM_ALL_FIELDS + profile][stencil] = 1;
                  }
                  else {
                    printf("p%d_s%d = ", profile, stencil);
                    printf("%s(p%d_s%d, ", stencil_binary_ops[stencil], profile,
                           stencil);
		    printf_stencil_point(stencil,depth,height,width);
                    printf("%s(", stencil_unary_ops[stencil]);
                    printf("AC_READ_ONLY_LOAD(");
                    printf("vba.profiles.in[%d]"
                           "[%s+(%d)])",
                           profile, vertex_idx,offset);
                    printf(")");
                    printf(");");
                  }
                }
              }
            }
          }
        }
      }
    }

    gen_stencil_functions(curr_kernel);
    /*
    gen_kernel_prefix(gen_mem_accesses);
    gen_return_if_oob();

    prefetch_output_elements_and_gen_prev_function(false,curr_kernel);
    prefetch_stencil_elements(curr_kernel);
    prefetch_stencil_coeffs(curr_kernel, false);

    compute_stencil_ops(curr_kernel);
    gen_stencil_functions(curr_kernel);
    */

    return;
  }
  case EXPLICIT_CACHING: {
    gen_kernel_prefix(curr_kernel); // Note no bounds check

    prefetch_stencil_elems_to_smem_and_compute_stencil_ops(curr_kernel);
    gen_return_if_oob(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);

    gen_stencil_functions(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);
    return;
  }
  case EXPLICIT_CACHING_3D_BLOCKING: {
    gen_kernel_prefix(curr_kernel); // Note no bounds check

    prefetch_stencil_elems_to_smem_3d_and_compute_stencil_ops(curr_kernel);
    gen_return_if_oob(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);

    gen_stencil_functions(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);
    return;
  }
  case EXPLICIT_CACHING_4D_BLOCKING: {
    gen_kernel_prefix(curr_kernel); // Note no bounds check

    prefetch_stencil_elems_to_smem_4d_and_compute_stencil_ops(curr_kernel);
    gen_return_if_oob(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);

    gen_stencil_functions(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);
    return;
  }
  case EXPLICIT_PINGPONG_txw: {
    #if IMPLEMENTATION == EXPLICIT_PINGPONG_txw
    gen_kernel_prefix(curr_kernel); // Note no bounds check

    prefetch_stencil_elems_to_smem_pingpong_txw_and_compute_stencil_ops(
        curr_kernel);
    gen_return_if_oob(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);

    gen_stencil_functions(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);
    #endif
    return;
  }
  case EXPLICIT_PINGPONG_txy: {
    #if IMPLEMENTATION == EXPLICIT_PINGPONG_txy
    gen_kernel_prefix(curr_kernel); // Note no bounds check

    prefetch_stencil_elems_to_smem_pingpong_txy_and_compute_stencil_ops(
        curr_kernel);
    gen_return_if_oob(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);

    gen_stencil_functions(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);
    #endif
    return;
  }
  case EXPLICIT_PINGPONG_txyblocked: {
    gen_kernel_prefix(curr_kernel); // Note no bounds check

    // prefetch_stencil_elems_to_smem_pingpong_txyblocked_and_compute_stencil_ops(
    //     curr_kernel);
    gen_return_if_oob(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);

    gen_stencil_functions(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);
    return;
  }
  case EXPLICIT_ROLLING_PINGPONG: {
    #if IMPLEMENTATION == EXPLICIT_ROLLING_PINGPONG
    gen_kernel_prefix(curr_kernel); // Note no bounds check

    prefetch_stencil_elems_to_smem_rolling_pingpong_and_compute_stencil_ops(
        curr_kernel);
    gen_return_if_oob(curr_kernel);
    gen_kernel_reduce_funcs(curr_kernel);

    gen_stencil_functions(curr_kernel);
    prefetch_output_elements_and_gen_prev_function(gen_mem_accesses,curr_kernel);
    #endif
    return;
  }
  default: {
    fprintf(stderr,
            "Fatal error: invalid IMPLEMENTATION passed to stencilgen.c");
    return;
  }
  }
}

int
main(int argc, char** argv)
{
  (void)vtxbuf_names; // Unused

  // Generate stencil definitions
  if (argc == 2 && !strcmp(argv[1], "-definitions-analysis")) {
    gen_stencil_definitions(true);
  }
  else if (argc == 2 && !strcmp(argv[1], "-definitions-kernels")) {
    gen_stencil_definitions(false);
  }
  // Generate memory accesses for the DSL kernels
  else if (argc == 2 && !strcmp(argv[1], "-mem-accesses")) {
    gen_stencil_accesses();
  }
  else if (argc == 3) {
    const int curr_kernel = atoi(argv[2]);
    load_kernel_helper_references(curr_kernel);
    gen_kernel_body(curr_kernel);
    gen_kernel_write_funcs(curr_kernel);
  }
  else {
    fprintf(stderr, "Fatal error: invalid arguments passed to stencilgen.c");
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}

