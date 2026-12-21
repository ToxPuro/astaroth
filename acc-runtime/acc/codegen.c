/*
    Copyright (C) 2026, Johannes Pekkila, Touko Puro.
    This file is part of Astaroth.

    Astaroth is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Astaroth is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Astaroth.  If not, see <http://www.gnu.org/licenses/>.
*/
#include "codegen.h"


#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <hash.h>
#include <hashtable.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>

#include "ast.h" // Needs to come before tab.h to have the definition of ASTNode.

#include "create_node.h"
#include "expr.h"
#include "source_manager.h"
#include "tab.h"
#include "warp_reduce.h"
#include "kernel_helper_lambdas.h"

static string_vec primitive_datatypes = VEC_INITIALIZER;
#define INT_STR       primitive_datatypes.data[0]
#define REAL_STR      primitive_datatypes.data[1]
#define BOOL_STR      primitive_datatypes.data[2]
#define LONG_STR      primitive_datatypes.data[3]
#define LONG_LONG_STR primitive_datatypes.data[4]
//TP: only one of these should be active at any time since either float or double equals AcReal
#define FLOAT_STR     primitive_datatypes.data[5]
#define DOUBLE_STR    primitive_datatypes.data[5]
#define SIZE_T_STR    primitive_datatypes.data[6]
#define MAX_ARRAY_RANK (10)


#if AC_USE_HIP
const bool HIP_ON = true;
#else
const bool HIP_ON = false;
#endif

static char* KERNEL_NAME_PREFIX = KERNEL_NAME_PREFIX_DEFAULT;

string_vec
get_prof_types()
{
  string_vec prof_types = VEC_INITIALIZER;
  push(&prof_types,intern("Profile<X>"));
  push(&prof_types,intern("Profile<Y>"));
  push(&prof_types,intern("Profile<Z>"));
  push(&prof_types,intern("Profile<XY>"));
  push(&prof_types,intern("Profile<XZ>"));
  push(&prof_types,intern("Profile<YX>"));
  push(&prof_types,intern("Profile<YZ>"));
  push(&prof_types,intern("Profile<ZX>"));
  push(&prof_types,intern("Profile<ZY>"));
  return prof_types;
}

extern const char* ZERO_STR     ;
extern const char* REAL_ARR_STR ;
extern const char* INTRINSIC_STR;
extern const char* CHAR_PTR_STR ;
extern const char* AC_IS_LOADED_STR ;
extern const char* REAL_PTR_STR ;
extern const char* BOOL_PTR_STR ;
extern const char* FALSE_STR;
extern const char* TRUE_STR;
extern const char* REAL3_PTR_STR;
extern const char* FIELD3_PTR_STR;
extern const char* VTXBUF_PTR_STR;
extern const char* FIELD_PTR_STR;
extern const char* STENCIL_STR;
extern const char* MATRIX_STR;
extern const char* TENSOR_STR;
extern const char* REAL2_STR;
extern const char* REAL3_STR;
extern const char* INT3_STR;
extern const char* COMPLEX_STR;
extern const char* NEQ_STR;
extern const char* EQUAL_STR;
extern const char* AND_STR;
extern const char* EQ_STR;
extern const char* DOT_STR;
extern const char* LESS_STR;
extern const char* GREATER_STR ;
extern const char* MULT_STR;
extern const char* MINUS_STR;
extern const char* PLUS_STR;
extern const char* DIV_STR;
extern const char* LEQ_STR;
extern const char* GEQ_STR;
extern const char* MEQ_STR;
extern const char* AEQ_STR;
extern const char* MODEQ_STR;
extern const char* MINUSEQ_STR;
extern const char* DEQ_STR;
extern const char* PERIODIC;
extern const char* VALUE_STR     ;
extern const char* OUTPUT_VALUE_STR     ;
extern const char* DEAD_STR     ;
extern const char* AUXILIARY_STR     ;
extern const char* SINGLE_PRECISION_STR     ;
extern const char* PRECISION_STR     ;
extern const char* HALF_PRECISION_STR     ;
extern const char* HALF_STR     ;
extern const char* COMMUNICATED_STR     ;
extern const char* DEVICE_ONLY_STR      ;
extern const char* DIMS_STR;
extern const char* HALO_STR;
extern const char* FIELD_ORDER_STR;
extern const char* OVERRIDE_STR;
extern const char* CONST_STR;
extern const char* EMPTY_STR ;
extern const char* CONSTEXPR_STR;
extern const char* OUTPUT_STR;
extern const char* INPUT_STR;
extern const char* GLOBAL_STR;
extern const char* GLOBAL_MEM_STR;
extern const char* DYNAMIC_STR;
extern const char* INLINE_STR;
extern const char* UTILITY_STR;
extern const char* ELEMENTAL_STR;
extern const char* BOUNDCOND_STR;
extern const char* NO_SWAP_STR;
extern const char* FIXED_BOUNDARY_STR;
extern const char* RAYTRACE_STR;
extern const char* RUN_CONST_STR;
extern const char* CONST_DIMS_STR;
extern const char* DCONST_STR;
extern const char* FIELD_STR     ;
extern const char* KERNEL_STR     ;
extern const char* FIELD3_STR     ;
extern const char* FIELD4_STR     ;
extern const char* PROFILE_STR;
extern const char* COMPLEX_FIELD_STR;



const char*
type_output(const char* type)
{
	if(strstr(type,PROFILE_STR) && strstr(type,"<"))
		return PROFILE_STR;
	return type;
}

void
get_executed_nodes(const int round);

static int monomorphization_index = 0;

extern string_vec const_ints;
extern string_vec const_int_values;
extern string_vec run_const_ints;
extern string_vec run_const_int_values;
//TP: the build-time run of acc for a library compiled at runtime (see ac.y)
extern bool RUNTIME_COMPILATION;

#define TRAVERSE_PREAMBLE(FUNC_NAME) \
	if(node->lhs) \
		FUNC_NAME(node->lhs); \
	if(node->rhs) \
		FUNC_NAME(node->rhs); 

#define TRAVERSE_PREAMBLE_PARAMS(FUNC_NAME, ...) \
	if(node->lhs) \
		FUNC_NAME(node->lhs,__VA_ARGS__); \
	if(node->rhs) \
		FUNC_NAME(node->rhs,__VA_ARGS__); 

static node_vec    dfunc_nodes      = VEC_INITIALIZER;
static string_vec  dfunc_names      = VEC_INITIALIZER;

//TP: caches of information read from the first tree they are called with, the cached values point to the nodes of that tree
typedef struct
{
	struct hashmap_s map;
	bool populated;
} tree_cache;
static tree_cache array_var_dims_cache       = {0};
static tree_cache var_val_cache              = {0};
static tree_cache const_array_var_dims_cache = {0};
static tree_cache function_params_info_cache = {0};
static bool reset_dfunc_cache = true;

static void
reset_tree_cache(tree_cache* cache)
{
	if(cache->populated) hashmap_destroy(&cache->map);
	cache->populated = false;
}
static const ASTNode*
get_tree_root(const ASTNode* node)
{
	while(node->parent) node = node->parent;
	return node;
}
//TP: the caches pointing to the nodes of a tree have to be reset when the tree is destroyed.
//    dfunc_nodes is reset only if it points to the destroyed tree since the passes of generate use the dfuncs of the tree given to preprocess
static void
reset_tree_caches(const ASTNode* root)
{
	if(dfunc_nodes.size && (get_tree_root(dfunc_nodes.data[0]) == root || dfunc_nodes.data[0]->in_arena))
	{
		free_node_vec(&dfunc_nodes);
		free_str_vec(&dfunc_names);
	}
	reset_tree_cache(&array_var_dims_cache);
	reset_tree_cache(&var_val_cache);
	reset_tree_cache(&const_array_var_dims_cache);
	reset_tree_cache(&function_params_info_cache);
	reset_dfunc_cache = true;
}
static void
destroy_tree(ASTNode* root)
{
	reset_tree_caches(root);
	astnode_destroy(root);
}
//TP: for passes that work on a copy of the tree: all nodes allocated between begin_arena_pass and end_arena_pass are freed at its end
typedef struct
{
	ast_arena arena;
	ast_arena* prev;
} arena_pass;
static void
begin_arena_pass(arena_pass* pass)
{
	memset(&pass->arena,0,sizeof(pass->arena));
	pass->prev = current_ast_arena;
	current_ast_arena = &pass->arena;
}
static void
end_arena_pass(arena_pass* pass, const ASTNode* root)
{
	reset_tree_caches(root);
	current_ast_arena = pass->prev;
	ast_arena_free(&pass->arena);
}

static node_vec    kfunc_nodes      = VEC_INITIALIZER;
static string_vec  kfunc_names      = VEC_INITIALIZER;
typedef struct
{
	string_vec names;
	int_vec    counts;
} overloaded_dfuncs;
static overloaded_dfuncs duplicate_dfuncs = {
						.names = VEC_INITIALIZER,
						.counts = VEC_INITIALIZER
					   };

//node_vec
//get_nodes_in_list_in_reverse_order(const ASTNode* head)
//{
//	node_vec res = VEC_INITIALIZER;
//	while(head -> rhs)
//	{
//		push_node(&res, head->rhs);
//		head = head ->lhs;
//	}
//	push_node(&res, head->lhs);
//	return res;
//}

static inline const char*
strupr(const char* src)
{
	char* res = strdup(src);
	int index = -1;
	while(res[++index] != '\0')
		res[index] = toupper(res[index]);
	return intern(res);
}
static inline const char*
to_upper_case(const char* src)
{
	char* res = strdup(src);
	res[0] = (res[0] == '\0') ? res[0] : toupper(res[0]);
	return intern(res);
}

static int* written_fields           = NULL;
static int* read_fields              = NULL;
static int* read_profiles            = NULL;
static int* reduced_profiles         = NULL;
static int* written_profiles         = NULL;
static int* profile_has_stencil_op   = NULL;
static int* reduced_reals            = NULL;
static int* reduced_ints             = NULL;
static int* reduced_floats           = NULL;
static int* field_has_stencil_op     = NULL;
static int* field_has_ray_op     = NULL;
static int* field_has_previous_call  = NULL;
static size_t num_fields   = 0;
static size_t num_complex_fields = 0;
static size_t num_profiles = 0;
static size_t num_kernels  = 0;
static size_t num_dfuncs   = 0;

//TP: sorted and without duplicates (see get_executed_nodes), so it can be searched with is_executed_id
static int_vec executed_nodes = VEC_INITIALIZER;
static int
compare_ints(const void* a, const void* b)
{
	const int x = *(const int*)a, y = *(const int*)b;
	return (x > y) - (x < y);
}
static bool
is_executed_id(const int id)
{
	return executed_nodes.size && bsearch(&id,executed_nodes.data,executed_nodes.size,sizeof(int),compare_ints) != NULL;
}
bool
is_called(const ASTNode* node)
{
	return is_executed_id(node->id);
}



#define STENCILGEN_HEADER "stencilgen.h"
#define STENCILGEN_SRC ACC_DIR "/stencilgen.c"
#define STENCILGEN_EXEC "stencilgen.out"
#define STENCILACC_SRC AC_BASE_PATH "/src/core/stencil_accesses.cpp"
#define STENCILACC_EXEC "acc_stencil_accesses.o"
//TP: the helper programs above are only used for the analysis during the DSL compilation and their compilation dominates the time taken
//    by acc.
//    Hence always compile them with the fastest compilation options, independent of the defaults of the used compiler (wrapper):
//    e.g. -O1 makes the compilation of stencilgen.c take ~20min instead of ~7s
#define ACC_HELPER_COMPILE_FLAGS "-O0 -g0 -pipe"
#define ACC_RUNTIME_API_DIR ACC_DIR "/../api"
#define INCL_DIR ACC_DIR "/../../include"
//



#define MAX_KERNELS (2000)

bool skip_kernel_in_analysis[MAX_KERNELS] = {};
#define MAX_PARAMS (100)
#define MAX_FUNCS (4000)
#define MAX_COMBINATIONS (1000)
static int MAX_DFUNCS = 0;
// Symbols
#define MAX_ID_LEN (256)
typedef struct {
  NodeType type;
  //We keep this as int_vec since makes comparisons so much faster
  string_vec tqualifiers;
  const char* tspecifier;
  const char* identifier;
  } Symbol;


static string_vec tspecifier_mappings = VEC_INITIALIZER;


#define SYMBOL_TABLE_SIZE (65536)
static Symbol symbol_table[SYMBOL_TABLE_SIZE] = {};
#define MAX_NESTS (32)
static struct hashmap_s symbol_table_hashmap[MAX_NESTS];

static size_t num_symbols[MAX_NESTS] = {};
static int    nest_ids[MAX_NESTS] = {};
static size_t current_nest           = 0;


//arrays symbol table
#define MAX_NUM_ARRAYS (256)

static const Symbol*
symboltable_lookup_range(const char* identifier, const int start_range, const int end_range)
{
  if (!identifier) return NULL;
  for(int i = start_range; i >= end_range; --i)
  {
  	Symbol* sym = (Symbol*)hashmap_get(&symbol_table_hashmap[i], identifier, strlen(identifier));
  	if(sym) return sym;
  }
  return NULL;
}

static const Symbol*
symboltable_lookup(const char* identifier)
{
  return symboltable_lookup_range(identifier,current_nest,0);
}

static const Symbol*
symboltable_lookup_surrounding_scope(const char* identifier)
{
  return symboltable_lookup_range(identifier,current_nest-1,0);
}




static int
get_symbol_index(const NodeType type, const char* symbol, const char* tspecifier)
{

  int counter = 0;
  const char* search = symbol;
  for (size_t i = 0; i < num_symbols[0]; ++i)
  {
    if ((!tspecifier || tspecifier == symbol_table[i].tspecifier) && symbol_table[i].type & type)
    {
	    if(symbol_table[i].identifier == search)
		    return counter;
	    counter++;
    }
  }
  return -1;
}
static const Symbol*
get_symbol_by_index(const NodeType type, const int index, const char* tspecifier)
{
  int counter = 0;
  for (size_t i = 0; i < num_symbols[0]; ++i)
  {
    if ((!tspecifier || symbol_table[i].tspecifier == tspecifier) && symbol_table[i].type & type)
    {
	    if(counter == index)
		    return &symbol_table[i];
	    counter++;
    }
  }
  return NULL;
}

static const Symbol*
get_symbol_by_index_and_qualifier(const NodeType type, const int index, const char* tspecifier, const char* tqual)
{
  int counter = 0;
  for (size_t i = 0; i < num_symbols[0]; ++i)
  {
    if ((!tspecifier || symbol_table[i].tspecifier == tspecifier) && symbol_table[i].type & type && (str_vec_contains(symbol_table[i].tqualifiers,tqual)))
    {
	    if(counter == index)
		    return &symbol_table[i];
	    counter++;
    }
  }
  return NULL;
}

static const Symbol*
get_symbol(const NodeType type, const char* symbol, const char* tspecifier)
{
  const Symbol* sym = (Symbol*)hashmap_get(&symbol_table_hashmap[0], symbol, strlen(symbol));
  if(sym && sym->type & type && (!tspecifier || sym->tspecifier == tspecifier))
	  return sym;
  return NULL;
}

static const Symbol*
get_symbol_token(const NodeType type, const char* symbol, const char* tspecifier)
{
  const Symbol* sym = (Symbol*)hashmap_get(&symbol_table_hashmap[0], symbol, strlen(symbol));
  if(sym && sym->type & type && (!tspecifier || sym->tspecifier == tspecifier))
	  return sym;
  return NULL;
}

#define REAL_SPECIFIER  (1 << 0)
#define INT_SPECIFIER   (1 << 1)
#define BOOL_SPECIFIER  (1 << 2)
#define REAL3_SPECIFIER (1 << 3)
#define REAL4_SPECIFIER (1 << 4)


bool
has_optimization_info()
{
 return written_fields && read_fields && field_has_stencil_op && field_has_ray_op && num_kernels && num_fields && field_has_previous_call && reduced_reals && reduced_ints && reduced_floats && reduced_profiles;
}
string_vec
get_struct_field_types(const char* struct_name);
string_vec
get_struct_field_names(const char* struct_name);
bool
consists_of_types(const string_vec target_types, const char* curr_type)
{
	if(str_vec_contains(target_types,curr_type)) return true;
	string_vec types = get_struct_field_types(curr_type);
	if(types.size == 0)
	{
		free_str_vec(&types);
		return false;
	}
	bool res = true;
	for(size_t i = 0; i < types.size; ++i)
		res &= consists_of_types(target_types,types.data[i]);
	return res;

}
bool is_primitive_datatype(const char* type)
{
	return str_vec_contains(primitive_datatypes,type);
}


bool
all_same_struct(const char* struct_name, const char* type)
{
	if(is_primitive_datatype(struct_name)) return false;
	string_vec target_types = VEC_INITIALIZER;
	push(&target_types,type);
	const bool res = consists_of_types(target_types,struct_name);
	free_str_vec(&target_types);
	return res;
}

typedef struct
{
	string_vec names;
	int_vec* called_funcs;
	int* topological_index;
} funcs_calling_info;

static funcs_calling_info calling_info = {VEC_INITIALIZER, .called_funcs = NULL, .topological_index = NULL};
static node_vec reduce_infos[MAX_FUNCS] = {[0 ... MAX_FUNCS -1] = VEC_INITIALIZER};
//Assignments to gmem arrays in the code: gmem_write_funcs[i] (a kernel or function) assigns to the gmem array gmem_write_arrays[i]
static string_vec gmem_write_funcs  = VEC_INITIALIZER;
static string_vec gmem_write_arrays = VEC_INITIALIZER;

void
generate_error_messages()
{
	if(!has_optimization_info()) return;
	for(size_t kernel = 0; kernel < num_kernels; ++kernel)
	{
		const char* kernel_name = get_symbol_by_index(NODE_FUNCTION_ID, kernel, KERNEL_STR)->identifier;
		//These are empty Kernels by intent
		if(kernel_name == intern("AC_NULL_KERNEL")) continue;
		if(kernel_name == intern("BOUNDCOND_PERIODIC")) continue;
		bool updates_something = false;
		for(size_t j = 0; j < num_fields; ++j)
		{
			updates_something |= written_fields[j + num_fields*kernel];
			updates_something |= reduced_profiles[j + num_profiles*kernel];
		}
      		const size_t index = str_vec_get_index(calling_info.names,kernel_name);
		updates_something |= (reduce_infos[index].size != 0);
		if(!updates_something)
		{
			//TP: suppress not updating warning since not updating might be totally intentional
			//as an example with PC-A you can have some kernels be dummy kernels based on the input flags
			//
			//printf("\n\n");
			//printf("AC WARNING: Kernel %s does not update anything!!!\n",kernel_name);
			//printf("AC WARNING: Kernel %s does not update anything!!!\n",kernel_name);
			//printf("AC WARNING: Kernel %s does not update anything!!!\n",kernel_name);
			//printf("\n\n");
		}
	}
}
string_vec
get_allocating_types()
{
	static string_vec allocating_types = VEC_INITIALIZER;
	if(allocating_types.size == 0)
	{
		push(&allocating_types,intern("Field"));
		push(&allocating_types,intern("Field3"));
		push(&allocating_types,intern("ComplexField"));
		push(&allocating_types,intern("FloatField"));
		push(&allocating_types,intern("Profile<X>"));
		push(&allocating_types,intern("Profile<Y>"));
		push(&allocating_types,intern("Profile<Z>"));
		push(&allocating_types,intern("Profile<XY>"));
		push(&allocating_types,intern("Profile<XZ>"));
		push(&allocating_types,intern("Profile<YX>"));
		push(&allocating_types,intern("Profile<YZ>"));
		push(&allocating_types,intern("Profile<ZX>"));
		push(&allocating_types,intern("Profile<ZY>"));
	}
	return allocating_types;
}
const char*
remove_substring_intern(const char* src, const char* to_remove)
{
	char* tmp = strdup(src);
	remove_substring(tmp,to_remove);
	const char* res = intern(tmp);
	free(tmp);
	return res;
}

bool is_allocating_type(const char* type)
{
	if(strstr(type,"*"))
	{
		return consists_of_types(get_allocating_types(),remove_substring_intern(type,"*"));
	}
	return consists_of_types(get_allocating_types(),type);
}
static int_vec user_remappings = VEC_INITIALIZER; 
static bool analysis_finds_profile_dead(const size_t original_index);
static int 
add_symbol_base(const NodeType type, const char** tqualifiers, size_t n_tqualifiers, const char* tspecifier,
           const char* id, const char* postfix)
{
  if(is_number(id))
  {
	  printf("WRONG: %s\n",id);
	  exit(EXIT_FAILURE);
  }
  const char* dconst_ql[1] = {DCONST_STR};
  assert(num_symbols[current_nest] < SYMBOL_TABLE_SIZE);
  symbol_table[num_symbols[current_nest]].type          = type;
  if(type == NODE_VARIABLE_ID && current_nest == 0 && n_tqualifiers == 0 && tspecifier && tspecifier != RAYTRACE_STR)
  {
	  if(!is_allocating_type(tspecifier))
	  {
		  tqualifiers = dconst_ql;
		  n_tqualifiers = 1;
	  }
  }
  init_str_vec(&symbol_table[num_symbols[current_nest]].tqualifiers);
  for(size_t i = 0; i < n_tqualifiers; ++i)
      	push(&symbol_table[num_symbols[current_nest]].tqualifiers,tqualifiers[i]);


  if(tspecifier)
  	symbol_table[num_symbols[current_nest]].tspecifier =  tspecifier;
  else
	symbol_table[num_symbols[current_nest]].tspecifier = EMPTY_STR;
  symbol_table[num_symbols[current_nest]].identifier = id;
  if(postfix)
  {
	  char* full_name;
	  my_asprintf(&full_name,"%s_%s",id,postfix);
  	  symbol_table[num_symbols[current_nest]].identifier = intern(full_name);
	  free(full_name);
  }
  /**
  if(id != intern(id))
  {
	  printf("WRONG: %s\n",id);
	  char* str = NULL;
	  printf("HMM: %c\n",str[1000]);
  }
  **/
  hashmap_put(&symbol_table_hashmap[current_nest], id, strlen(id),(void*)&symbol_table[num_symbols[current_nest]]);





  ++num_symbols[current_nest];
  const bool is_global_profile = tspecifier && current_nest == 0 && strstr(tspecifier,"Profile<");
  if(is_global_profile)
  {
	//TP: a profile is dead under the same rules as a field (see below), the index of the profile
	//    in the analysis results is its index in declaration order
	if(!has_optimization_info()) return num_symbols[current_nest]-1;
	size_t profile_index = 0;
	for(size_t i = 0; i+1 < num_symbols[current_nest]; ++i)
		profile_index += (symbol_table[i].tspecifier && strstr(symbol_table[i].tspecifier,"Profile<"));
	if(analysis_finds_profile_dead(profile_index) && ALLOW_DEAD_VARIABLES)
		push(&symbol_table[num_symbols[current_nest]-1].tqualifiers, DEAD_STR);
  	return num_symbols[current_nest]-1;
  }
  const bool is_global_field = tspecifier && tspecifier == FIELD_STR && current_nest == 0;
  if(!is_global_field) return num_symbols[current_nest]-1;

  bool no_comm_and_aux_qualifiers = true;
  for(size_t i = 0; i < symbol_table[num_symbols[current_nest]-1].tqualifiers.size; ++i)
	  no_comm_and_aux_qualifiers &= (symbol_table[num_symbols[current_nest]-1].tqualifiers.data[i] != COMMUNICATED_STR) && (symbol_table[num_symbols[current_nest]-1].tqualifiers.data[i] != AUXILIARY_STR);


  if(!has_optimization_info())
  {
	if(no_comm_and_aux_qualifiers)
	{
  	  push(&symbol_table[num_symbols[current_nest]-1].tqualifiers, intern("Communicated"));
	}
  	return num_symbols[current_nest]-1;
  } 


   const int field_index = int_vec_get_index(user_remappings,get_symbol_index(NODE_VARIABLE_ID, id, FIELD_STR));

   bool is_auxiliary = true;
   bool is_communicated = false;
   bool is_dead         = true;
   //TP: a field is dead if its existence does not have any observable effect on the DSL computation
   //For now it means that the field is not read, no stencils called on it and not written out
   for(size_t k = 0; k < num_kernels; ++k)
   {
	   if(skip_kernel_in_analysis[k]) continue;
	   const int written        = written_fields[field_index + num_fields*k];
	   const int previous_call  = field_has_previous_call[field_index + num_fields*k];
	   const int input_accessed = (read_fields[field_index + num_fields*k] || field_has_stencil_op[field_index + num_fields*k]);
	   is_auxiliary    &=  OPTIMIZE_FIELDS && (!written  || !field_has_stencil_op[field_index + num_fields*k]) && !previous_call;
	   is_communicated |=  !OPTIMIZE_FIELDS || field_has_stencil_op[field_index + num_fields*k] || field_has_ray_op[field_index + num_fields*k];
	   const bool should_be_alive = (!OPTIMIZE_FIELDS) || written  || input_accessed;
	   is_dead      &= !should_be_alive;

   }
   if(is_communicated && no_comm_and_aux_qualifiers)
   {
   	push(&symbol_table[num_symbols[current_nest]-1].tqualifiers, COMMUNICATED_STR);
   }
   if(is_auxiliary && no_comm_and_aux_qualifiers)
	push(&symbol_table[num_symbols[current_nest]-1].tqualifiers, AUXILIARY_STR);
   if(is_dead && ALLOW_DEAD_VARIABLES)
   {
	push(&symbol_table[num_symbols[current_nest]-1].tqualifiers, DEAD_STR);
   }


  //return the index of the lastly added symbol
  return num_symbols[current_nest]-1;
}
static int 
add_symbol(const NodeType type, const char** tqualifiers, const size_t n_tqualifiers, const char* tspecifier, const char* id)
{
	return add_symbol_base(type,tqualifiers,n_tqualifiers,tspecifier,id,NULL);
}

typedef struct
{
	string_vec names;
	string_vec options[100];
	string_vec values[100];
} user_enums_info;


static user_enums_info e_info;


typedef struct
{
	string_vec user_structs;
	string_vec* user_struct_field_names;
	string_vec* user_struct_field_types;
	//TP: the array dimensions of the struct members ("[N]" for a member declared as name[N], "" otherwise)
	string_vec* user_struct_field_dims;
} structs_info;

static structs_info s_info;

void
free_structs_info(structs_info* info)
{
	free_str_vec(&info->user_structs);
	for(int i = 0; i < 100; ++i)
	{
		free_str_vec(&info->user_struct_field_names[i]);
		free_str_vec(&info->user_struct_field_types[i]);
		free_str_vec(&info->user_struct_field_dims[i]);
	}
}



//TP: whether the struct has a fixed size array member (e.g. AcFieldMask). Such structs can be sized by constants of the generated headers
//    (e.g. NUM_FIELDS), which differ between the first build and the runtime compiled library when e.g. dead fields are removed.
static bool
struct_has_array_member(const size_t struct_index)
{
  const string_vec dims = s_info.user_struct_field_dims[struct_index];
  for(size_t j = 0; j < dims.size; ++j)
	  if(dims.data[j][0] != '\0') return true;
  return false;
}
//TP: the datatypes that get parameter tables (<type>_params in AcMeshInfo, compile-time params, param enums, AcType, ...).
//    Structs with array members are left out: they would make the size of AcMeshInfo (and AcMesh, AcCompInfo) depend on the build,
//    breaking the compatibility between the interface to the library and the runtime compiled library. They can still be kernel input params.
string_vec
get_all_datatypes()
{
  string_vec datatypes = VEC_INITIALIZER;
  for (size_t i = 0; i < s_info.user_structs.size; ++i)
	  if(!struct_has_array_member(i)) push(&datatypes,s_info.user_structs.data[i]);

  for (size_t i = 0; i < primitive_datatypes.size; ++i)
	  push(&datatypes,primitive_datatypes.data[i]);

  user_enums_info enum_info = e_info;
  for (size_t i = 0; i < enum_info.names.size; ++i)
	  push(&datatypes,enum_info.names.data[i]);
  return datatypes;
}

const char*
convert_to_define_name(const char* name)
{
	if(name == LONG_LONG_STR)
		return intern("long_long");
	char* res = strdup(name);
	if(strlen(res) > 2 && res[0]  == 'A' && res[1] == 'c')
	{
		res = &res[2];
		res[0] = tolower(res[0]);
	}
	return intern(res);
}

static void
symboltable_reset(void)
{
  for(int i = 0; i < MAX_NESTS; ++i)
  {
  	hashmap_destroy(&symbol_table_hashmap[i]);
  	const unsigned initial_size = 2000;
  	hashmap_create(initial_size, &symbol_table_hashmap[i]);
  }
  for(size_t i = 0; i < SYMBOL_TABLE_SIZE ; ++i)
	  free_str_vec(&symbol_table[i].tqualifiers);

  current_nest              = 0;
  num_symbols[current_nest] = 0;

  const char* const_tq[1]  =  {intern("const")};
  const char* dynamic_tq[1] = {intern("dynamic")};

  // Add built-in variables (TODO consider NODE_BUILTIN)
  add_symbol(NODE_VARIABLE_ID, NULL, 0, NULL,  intern("stderr"));           // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("threadIdx"));       // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("blockIdx"));        // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("vertexIdx"));       // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("localCompdomainVertexIdx"));       // TODO REMOVE
  //add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("idx"));       // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("tid"));       // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("start"));       // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("end"));       // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR,  intern("break"));       // TODO REMOVE
  add_symbol(NODE_VARIABLE_ID, dynamic_tq, 1, INT3_STR, intern("globalVertexIdx")); // TODO REMOVE

  //In develop
  //add_symbol(NODE_FUNCTION_ID, NULL, NULL, "read_w");
  //add_symbol(NODE_FUNCTION_ID, NULL, NULL, "write_w");
  add_symbol(NODE_FUNCTION_ID, NULL, 0, FIELD3_STR,intern("MakeField3")); // TODO RECHECK

  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("uint64_t"));   // TODO RECHECK
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, INT_STR, intern("UINT64_MAX")); // TODO RECHECK

  add_symbol(NODE_FUNCTION_ID, NULL, 0, REAL_STR, REAL_STR);


  add_symbol(NODE_VARIABLE_ID, const_tq, 1, REAL_STR, intern("AC_REAL_PI"));
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, REAL_STR, intern("AC_REAL_EPSILON"));
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, REAL_STR, intern("AC_REAL_MIN"));
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, REAL_STR, intern("AC_REAL_MAX"));
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, INT_STR, intern("INT_MAX"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("NUM_FIELDS"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("NUM_PROFILES"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("NUM_ALL_PROFILES"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("NUM_VTXBUF_HANDLES"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("NUM_ALL_FIELDS"));

  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("FIELD_IN"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("FIELD_OUT"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL, intern("IDX"));
  add_symbol(NODE_FUNCTION_ID, NULL, 0, REAL3_STR, REAL3_STR);

  add_symbol(NODE_VARIABLE_ID, const_tq, 1, BOOL_STR, TRUE_STR);
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, BOOL_STR, FALSE_STR);
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, INT_STR,  intern("NGHOST"));

  // Astaroth 2.0 backwards compatibility START
  // (should be actually built-in externs in acc-runtime/api/acc-runtime.h)

  add_symbol(NODE_VARIABLE_ID, const_tq, 1, INT_STR, intern("STENCIL_ORDER"));
  // Astaroth 2.0 backwards compatibility END
  int index = add_symbol(NODE_VARIABLE_ID, NULL, 0 , INT3_STR, intern("blockDim"));
  symbol_table[index].tqualifiers.size = 0;

  add_symbol(NODE_FUNCTION_ID, NULL, 0, NULL,  intern("periodic"));
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, REAL_PTR_STR, intern("AC_INTERNAL_run_const_AcReal_array_here"));
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, BOOL_PTR_STR, intern("AC_INTERNAL_run_const_bool_array_here"));


  add_symbol(NODE_VARIABLE_ID, const_tq, 1, REAL_PTR_STR, intern("AC_INTERNAL_run_const_AcReal_array_here"));
  add_symbol(NODE_VARIABLE_ID, const_tq, 1, BOOL_PTR_STR, intern("AC_INTERNAL_run_const_bool_array_here"));

}

void
print_symbol_table(void)
{
  printf("\n---\n");
  printf("Symbol table:\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
    printf("%lu: ", i);
    printf("%s ", symbol_table[i].identifier);

    if (strlen(symbol_table[i].tspecifier) > 0)
      printf("(tspec: %s) ", symbol_table[i].tspecifier);

    if (symbol_table[i].tqualifiers.size)
    {
	    //char tqual[4096];
	    //tqual[0] = '\0';
	    //for(size_t tqi = 0; tqi < symbol_table[i].tqualifiers.size; ++tqi)
	    //        strcat(tqual,symbol_table[i].tqualifiers.data[tqi]);
      	    //printf("(tquals: %s) ", tqual);
    }
	 

    if (symbol_table[i].type & NODE_FUNCTION_ID)
      printf("(%s function)",
             symbol_table[i].tspecifier == KERNEL_STR ? "kernel" : "device");

    if (str_vec_contains(symbol_table[i].tqualifiers,DCONST_STR))
      printf("(dconst)");

    if (symbol_table[i].tspecifier == STENCIL_STR)
      printf("(stencil)");

    printf("\n");
  }
  printf("---\n");
}



const char*
convert_to_enum_name(const char* name)
{
	static char res[4098];
	if(name == LONG_LONG_STR)
		return "AcLongLong";
	if(strstr(name,"Ac")) return name;
	sprintf(res,"Ac%s",to_upper_case(name));
	return res;
}
node_vec
get_array_accesses(const ASTNode* base)
{
	    node_vec dst = VEC_INITIALIZER;
	    if(!base) return dst;

	    get_array_access_nodes(base,&dst);
	    return dst;
}
void
populate_array_var_dims_info(const ASTNode* node, struct hashmap_s* cache)
{
	TRAVERSE_PREAMBLE_PARAMS(populate_array_var_dims_info,cache)
	if(!(node->type & NODE_DECLARATION)) return;
	const char* var = get_node_by_token(IDENTIFIER,node)->buffer;
	if(!var) return;
	if(hashmap_get(cache, var, strlen(var)) != NULL) return;
	const ASTNode* access_start = get_node(NODE_ARRAY_ACCESS,node);
	if(!access_start) return;
	node_vec res = get_array_accesses(access_start);
	node_vec* res_ptr = (node_vec*)malloc(sizeof(node_vec));
	*res_ptr = res;
	hashmap_put(cache, var, strlen(var),(void*)res_ptr);
}
node_vec
get_array_var_dims(const char* var, const ASTNode* root)
{
	    if(!array_var_dims_cache.populated)
	    {
            	const unsigned initial_size = 2000;
            	hashmap_create(initial_size, &array_var_dims_cache.map);
	    	array_var_dims_cache.populated = true;
		populate_array_var_dims_info(root,&array_var_dims_cache.map);
	    }

	    node_vec* cached_val = (node_vec*)hashmap_get(&array_var_dims_cache.map,var,strlen(var));
	    if(cached_val) return *cached_val;
	    node_vec dummy  = VEC_INITIALIZER;
	    return dummy;

}
void
populate_var_val(const ASTNode* node, struct hashmap_s* cache)
{
	TRAVERSE_PREAMBLE_PARAMS(populate_var_val,cache);
	if(node->type & NODE_ASSIGN_LIST && has_qualifier(node,CONST_STR) && get_node(NODE_TSPEC,node))
	{
		node_vec assignments = get_nodes_in_list(node->rhs);
		for(size_t i = 0; i < assignments.size; ++i)
		{
			const ASTNode* elem = assignments.data[i];
			const ASTNode* assignment = get_node(NODE_ASSIGNMENT,elem);
			const ASTNode* id = get_node_by_token(IDENTIFIER,assignment);
			if(!id) continue;
			const char* name = id->buffer;
			hashmap_put(cache,name,strlen(name),(void*)assignment->rhs);
		}
		free_node_vec(&assignments);
	}
}
const ASTNode*
get_var_val(const char* var, const ASTNode* root)
{
	if(!var_val_cache.populated)
	{
            const unsigned initial_size = 2000;
            hashmap_create(initial_size, &var_val_cache.map);
	    var_val_cache.populated = true;
	    populate_var_val(root,&var_val_cache.map);
	}
	return (ASTNode*)hashmap_get(&var_val_cache.map,var,strlen(var));
}
const char*
get_const_int3_val(const char* name, const ASTNode* root, const char* member_id)
{
	const ASTNode* val = get_var_val(name,root);
	node_vec elems = get_nodes_in_list(get_node(NODE_STRUCT_INITIALIZER,val)->lhs);
	const char* res = NULL;
	if(!strcmp(member_id,"x"))
		res = combine_all_new(elems.data[0]);
	if(!strcmp(member_id,"y"))
		res = combine_all_new(elems.data[1]);
	if(!strcmp(member_id,"z"))
		res = combine_all_new(elems.data[2]);
	free_node_vec(&elems);
	return res;
}
const char*
get_expr_type(ASTNode* node);

bool
all_identifiers_are_constexpr(const ASTNode* node);

void
get_array_var_length(const char* var, const ASTNode* root, char* dst)
{
	    sprintf(dst,"%s","");
	    node_vec tmp = get_array_var_dims(var,root);
	    for(size_t i = 0; i < tmp.size; ++i)
	    {
		const char* all = intern(combine_all_new(tmp.data[i]));
	    	const char* val = NULL;
		if(all_identifiers_are_constexpr(tmp.data[i]) && (strstr(all,".y") || strstr(all,".x") || strstr(all,".z")))
		{
			const char* base   = get_node_by_token(IDENTIFIER,tmp.data[i])->buffer;
			const char* member = get_node(NODE_MEMBER_ID,tmp.data[i])->buffer;
			val = get_const_int3_val(base,root,member);
		}
		else
			val = all;
		strcatprintf(dst,"%s%s",(i) ? MULT_STR : "",val);
	    }
}

int default_accesses[10000] = { [0 ... 10000-1] = 1};
int read_accesses[10000] = { [0 ... 10000-1] = 0};

bool
fread_errchk(int* dst, const size_t bytes, const size_t count, FILE* stream)
{
	return fread(dst,bytes,count,stream) == count;
}

const  int*
get_arr_accesses(const char* datatype_scalar)
{

	char* filename;
	const char* define_name =  convert_to_define_name(datatype_scalar);
	my_asprintf(&filename,"%s_arr_accesses",define_name);
  	if(!file_exists(filename) || !has_optimization_info())
		return default_accesses;

	FILE* fp = fopen(filename,"rb");
	int size = 1;
	bool reading_successful =  fread_errchk(&size, sizeof(int), 1, fp);
	reading_successful      &= fread_errchk(read_accesses, sizeof(int), size, fp);
	fclose(fp);
	if(!reading_successful) fatal("Was not able to read array accesses!\n");
	return read_accesses;
}


typedef struct
{
	bool is_dconst;
	node_vec dims;
	const char* AcArrayDimsStr;
	const char* name;
	bool is_alive;
	bool accessed;
} array_info;
bool
check_symbol(const NodeType type, const char* name, const char* tspecifier, const char* tqualifier)
{
  const Symbol* sym = get_symbol_token(type,name,tspecifier);
  return 
	  !sym ? false :
	  !tqualifier ? true :
	  str_vec_contains(sym->tqualifiers,tqualifier);
}
bool
check_symbol_string(const NodeType type, const char* name, const char* tspecifier, const char* tqualifier)
{
  const Symbol* sym = get_symbol(type,name,tspecifier);
  return 
	  !sym ? false :
	  !tqualifier ? true :
	  str_vec_contains(sym->tqualifiers,tqualifier);
}

bool
check_symbol_index(const NodeType type, const int index, const char* tspecifier, const char* tqualifier)
{
  const Symbol* sym = get_symbol_by_index(type,index,tspecifier);
  return 
	  !sym ? false :
	  !tqualifier ? true :
	  str_vec_contains(sym->tqualifiers,tqualifier);
}

bool
all_identifiers_are_const(const ASTNode* node)
{
	if(node->type & NODE_MEMBER_ID)
		return true;
	bool res = true;
	if(node->lhs)
		res &= all_identifiers_are_const(node->lhs);
	if(node->rhs)
		res &= all_identifiers_are_const(node->rhs);
	if(node->token != IDENTIFIER)
		return res;
	if(!node->buffer)
		return res;
	if(check_symbol(NODE_FUNCTION_ID,node->buffer,0,0)) return true;
	if(check_symbol(NODE_ANY,node->buffer,0,0)) return true;
	return false;
}

bool
all_identifiers_are_constexpr(const ASTNode* node)
{
	if(node->type & NODE_MEMBER_ID)
		return true;
	bool res = true;
	if(node->lhs)
		res &= all_identifiers_are_constexpr(node->lhs);
	if(node->rhs)
		res &= all_identifiers_are_constexpr(node->rhs);
	if(node->token != IDENTIFIER)
		return res;
	if(!node->buffer)
		return res;
	//size of an AcArray that needs to be known at compile time
	if(!strcmp(node->buffer,"size")) return true;
	if(!strcmp(node->buffer,"AC_ITERATION_NUMBER")) return true;
	//TP: this should not happend but for now simply set the constexpr value to the correct value
	//TODO: fix
	if(!node->is_constexpr &&  check_symbol(NODE_ANY,node->buffer,0,CONST_STR)) {
		ASTNode* hack = (ASTNode*)node;
		hack->is_constexpr = true;
	}
	if(!node->is_constexpr)
	{
		if(node->buffer == intern("any_AC"))
		{
			ASTNode* hack = (ASTNode*)node;
			hack->is_constexpr = true;
		}
		for(size_t i = 0; i < e_info.names.size; ++i)
		{
			for(size_t option = 0; option < e_info.options[i].size; ++option)
			{
				if(node->buffer == e_info.options[i].data[option])
				{
					ASTNode* hack = (ASTNode*)node;
					hack->is_constexpr = true;
				}
			}
		}
	}
			
	res &= node->is_constexpr;
	return res;
}
array_info
get_array_info(const Symbol* sym, const bool accessed, const ASTNode* root)
{
	array_info res;
	res.is_dconst = str_vec_contains(sym->tqualifiers,DCONST_STR);


	res.dims = get_array_var_dims(sym->identifier,root);
	res.name = sym->identifier;
	res.accessed = accessed;

	return res;
}
void
propagate_array_info(Symbol* sym, const bool accessed, const ASTNode* root)
{
	const array_info info = get_array_info(sym,accessed,root);
	if (!accessed && ALLOW_DEAD_VARIABLES && OPTIMIZE_ARRAYS) push(&sym->tqualifiers,DEAD_STR);
	bool const_dims = true;
	for(size_t dim = 0; dim < MAX_ARRAY_RANK; ++dim) const_dims &= (dim >= info.dims.size || all_identifiers_are_constexpr(info.dims.data[dim]));
	const bool is_gmem = str_vec_contains(sym->tqualifiers,GLOBAL_MEM_STR);
	//TP: for now suppress the knowledge that some gmems are of known sizes since can run of out memory otherwise
	if (const_dims && !is_gmem) push(&sym->tqualifiers,CONST_DIMS_STR);
}
void
output_array_info(FILE* fp, array_info info, const ASTNode* root)
{
	fprintf(fp,"%s","\n{");
	fprintf(fp,"%s,",info.is_dconst ? "true" : "false");
	fprintf(fp,"%zu,",info.dims.size);
	fprintf(fp,"%s","{{");
	for(size_t dim = 0; dim < MAX_ARRAY_RANK; ++dim)
	{
		const bool integer_dim = (dim >= info.dims.size || all_identifiers_are_constexpr(info.dims.data[dim]));
		const char* from_config = integer_dim ? "false" : "true";
		if(dim >= info.dims.size) 
		{
			fprintf(fp,"{-1,nullptr,%s,false},",from_config);
			continue;
		}
		const ASTNode* base = get_node_by_token(IDENTIFIER,info.dims.data[dim]);
		const bool run_const = base && check_symbol(NODE_VARIABLE_ID,base->buffer,NULL,RUN_CONST_STR);
		const ASTNode* member = get_node(NODE_MEMBER_ID,info.dims.data[dim]);
		if(!base)
		{
			fprintf(fp,"{%s,nullptr,%s,%d},",combine_all_new(info.dims.data[dim]),from_config,run_const);
			continue;
		}
		if(!member)
			fprintf(fp,"{%s,nullptr,%s,%d},",base->buffer,from_config,run_const);
		else
		{
			if(integer_dim)
			{
				const char* res = get_const_int3_val(base->buffer,root,member->buffer);
				fprintf(fp,"{%s,\"%s\",%s,%d},",res,member->buffer,from_config,run_const);
			}
			else
				fprintf(fp,"{%s,\"%s\",%s,%d},",base->buffer,member->buffer,from_config,run_const);
		}
	}

	fprintf(fp,"%s","}},");
        fprintf(fp, "\"%s\",", info.name);
        fprintf(fp, "%s,",(!info.accessed  && ALLOW_DEAD_VARIABLES && OPTIMIZE_ARRAYS) ? "false" : "true");
        fprintf(fp, "%s,",info.accessed ? "true" : "false");
	fprintf(fp,"%s","},");
}
/*
 * gmem arrays accessed outside of any conditional in the code reachable from the kernels.
 * The kernel analysis only records the accesses it executes, and it runs every kernel once with zero kernel parameters
 * and zero array contents: an access in a loop that is empty there (e.g. a loop up to a count read from an array or
 * passed as a kernel parameter) is not seen and the array would be removed as dead. An access that is not inside an if or
 * a ternary is executed whenever its loop runs, so such arrays are kept alive. Accesses inside conditionals are still left
 * to the analysis, which is what allows removing arrays used only in branches that are never taken.
 * When the code is minimized (generate_minimized_code), the accesses are looked for in the code after the elimination of the
 * known conditionals: a branch known to be taken is no longer a conditional there, and a branch known not to be taken is gone.
 * The elimination is done on a copy since the arrays have to be known before the actual elimination later in generate.
 */
void gen_constexpr_info(ASTNode* root, const bool gen_mem_accesses);
bool eliminate_conditionals(ASTNode* node, const bool gen_mem_accesses);
void remove_dead_writes(ASTNode* node);
static bool eliminate_conditionals_before_array_check = false; //set by generate: will the code be minimized
static string_vec unconditional_gmem_accesses = VEC_INITIALIZER;
static string_vec unconditional_visited_functions = VEC_INITIALIZER;

static void
collect_dfunctions(const ASTNode* node, node_vec* dst)
{
	if(!node) return;
	if(node->type & NODE_DFUNCTION)
	{
		push_node(dst,node);
		return;
	}
	collect_dfunctions(node->lhs,dst);
	collect_dfunctions(node->rhs,dst);
}

static void
gather_unconditional_array_accesses(const ASTNode* node, const node_vec* dfuncs)
{
	if(!node) return;
	//Only the condition is evaluated unconditionally
	if(node->type & (NODE_IF | NODE_TERNARY))
	{
		gather_unconditional_array_accesses(node->lhs,dfuncs);
		return;
	}
	if((node->type & NODE_ARRAY_ACCESS) && node->lhs)
	{
		const ASTNode* base = get_node_by_token(IDENTIFIER,node->lhs);
		if(base && base->buffer)
		{
			const char* name = intern(base->buffer);
			if(!str_vec_contains(unconditional_gmem_accesses,name)) push(&unconditional_gmem_accesses,name);
		}
	}
	if((node->type & NODE_FUNCTION_CALL) && node->lhs)
	{
		const ASTNode* callee = get_node_by_token(IDENTIFIER,node->lhs);
		if(callee && callee->buffer)
		{
			const char* name = intern(callee->buffer);
			if(!str_vec_contains(unconditional_visited_functions,name))
			{
				push(&unconditional_visited_functions,name);
				for(size_t i = 0; i < dfuncs->size; ++i)
				{
					const ASTNode* fn_name = get_node_by_token(IDENTIFIER,dfuncs->data[i]->lhs);
					if(fn_name && fn_name->buffer && intern(fn_name->buffer) == name)
						gather_unconditional_array_accesses(dfuncs->data[i]->rhs,dfuncs);
				}
			}
		}
	}
	gather_unconditional_array_accesses(node->lhs,dfuncs);
	gather_unconditional_array_accesses(node->rhs,dfuncs);
}

static void
gather_unconditional_kernel_accesses(const ASTNode* node, const node_vec* dfuncs)
{
	if(!node) return;
	if(node->type & NODE_KFUNCTION)
	{
		gather_unconditional_array_accesses(node->rhs,dfuncs);
		return;
	}
	gather_unconditional_kernel_accesses(node->lhs,dfuncs);
	gather_unconditional_kernel_accesses(node->rhs,dfuncs);
}

static void
gen_unconditional_gmem_accesses(const ASTNode* root)
{
	free_str_vec(&unconditional_gmem_accesses);
	free_str_vec(&unconditional_visited_functions);
	const ASTNode* tree = root;
	if(eliminate_conditionals_before_array_check)
	{
		//The same steps as in generate_minimized_code (the nodes are allocated from the arena of the pass)
		ASTNode* copy = astnode_dup(root,NULL);
		gen_constexpr_info(copy,false);
		bool eliminated_something = true;
		while(eliminated_something)
		{
			eliminated_something = eliminate_conditionals(copy,false);
			remove_dead_writes(copy);
			gen_constexpr_info(copy,false);
		}
		tree = copy;
	}
	node_vec dfuncs = VEC_INITIALIZER;
	collect_dfunctions(tree,&dfuncs);
	gather_unconditional_kernel_accesses(tree,&dfuncs);
	free_node_vec(&dfuncs);
}

//Accessed according to the kernel analysis, or a gmem array accessed outside of conditionals (see above)
static bool
array_is_accessed(const Symbol* sym, const int analysis_accessed)
{
	if(analysis_accessed) return true;
	return str_vec_contains(sym->tqualifiers,GLOBAL_MEM_STR) && str_vec_contains(unconditional_gmem_accesses,sym->identifier);
}

void
gen_array_qualifiers_for_datatype(const char* datatype_scalar, const ASTNode* root)
{
  const int* accesses = get_arr_accesses(datatype_scalar);
  char tmp[1000];
  sprintf(tmp,"%s*",datatype_scalar);
  const char* datatype = intern(tmp);
  int counter = 0;
  for (size_t i = 0; i < num_symbols[0]; ++i)
  {
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype)
    {

  	if(str_vec_contains(symbol_table[i].tqualifiers,CONST_STR, RUN_CONST_STR)) continue;
	propagate_array_info(&symbol_table[i],array_is_accessed(&symbol_table[i],accesses[counter]),root);
	counter++;
    }
  }

  //runtime array lengths come after other arrays
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  {
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype
	&& str_vec_contains(symbol_table[i].tqualifiers,RUN_CONST_STR)
	)
    {

	propagate_array_info(&symbol_table[i],accesses[counter],root);
    }
	   
  }
}
void
gen_array_qualifiers(const ASTNode* root)
{
	gen_unconditional_gmem_accesses(root);
	string_vec datatypes = get_all_datatypes();
	for(size_t i = 0; i < datatypes.size; ++i)
	{
		gen_array_qualifiers_for_datatype(datatypes.data[i],root);
	}
	free_str_vec(&datatypes);
}

void
gen_array_info(FILE* fp, const char* datatype_scalar, const ASTNode* root)
{

 
  const int* accesses = get_arr_accesses(datatype_scalar);
  char tmp[1000];
  sprintf(tmp,"%s*",datatype_scalar);
  const char* datatype = intern(tmp);
  const char* define_name =  convert_to_define_name(datatype_scalar);
  int counter = 0;
  fprintf(fp, "\nstatic const array_info %s_array_info[] __attribute__((unused)) = {", define_name);
  for (size_t i = 0; i < num_symbols[0]; ++i)
  {
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype)
    {

  	if(str_vec_contains(symbol_table[i].tqualifiers,CONST_STR, RUN_CONST_STR)) continue;
	output_array_info(fp,
		get_array_info(&symbol_table[i],array_is_accessed(&symbol_table[i],accesses[counter]),root),root
		);
	counter++;
    }
  }

  //runtime array lengths come after other arrays
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  {
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype
	&& str_vec_contains(symbol_table[i].tqualifiers,RUN_CONST_STR)
	)
    {

    	array_info info = get_array_info(&symbol_table[i],true,root);
    	output_array_info(fp,info,root);
    }
	   
  }
  //pad one extra to silence warnings
  fprintf(fp,"\n{false,-1,{{");
  for(int i = 0; i  < MAX_ARRAY_RANK; ++i)
	  fprintf(fp,"{-1,nullptr,false,false}%s",i < MAX_ARRAY_RANK-1 ? "," : "");
  fprintf(fp,"}},");
  fprintf(fp,"\"AC_EXTRA_PADDING\",true,true}");
  fprintf(fp, "\n};");
}

void
gen_gmem_array_declarations(const char* datatype_scalar, const ASTNode* root)
{
  const char* take_address = AC_CPU_BUILD ? "&" : "";
  const char* define_name  = convert_to_define_name(datatype_scalar);
  const char* enum_name    = convert_to_enum_name(datatype_scalar);

  char tmp[4098];
  sprintf(tmp, "%s*", datatype_scalar);
  const char* datatype = intern(tmp);

  AccSource* memcpy_to_gmem_arrays = acc_sources_manager_get_source(
      acc_sources_manager_singleton(), "memcpy_to_gmem_arrays", ACC_SRC_CPP | ACC_SRC_DEVICE);
  acc_source_add_include(memcpy_to_gmem_arrays, false, false, "acc_runtime.h", NULL);
  acc_source_add_include(memcpy_to_gmem_arrays, false, false, "func_define.h", NULL);
  acc_source_add_include(memcpy_to_gmem_arrays, true, false, "astaroth_cuda_wrappers.h", NULL);
  acc_source_add_include(memcpy_to_gmem_arrays, true, false, "extern_arrays_decl.h", NULL);

  AccSourceFunction* func = acc_source_get_function(memcpy_to_gmem_arrays, 0,
                                                    "acMemcpyToGmemArray");
  acc_source_function_set_qualifiers(func, "void");
  acc_source_function_set_params(func, "(const %sArrayParam param, %s* &ptr)",
                                 enum_name, datatype_scalar);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype &&
        str_vec_contains(symbol_table[i].tqualifiers, GLOBAL_MEM_STR)) {
      if (!str_vec_contains(symbol_table[i].tqualifiers, CONST_DIMS_STR)) {
        if (str_vec_contains(symbol_table[i].tqualifiers, DEAD_STR)) {
          acc_source_function_add_impl(
              func, "if (param == %s) { /* %s is dead */ return; }\n",
              symbol_table[i].identifier, symbol_table[i].identifier);
        }
        else {
          acc_source_function_add_impl(
              func,
              // clang-format off
              "if (param == %s) {\n"
              "  ERRCHK_CUDA_ALWAYS(acMemcpyToSymbol(%sAC_INTERNAL_gmem_%s_arrays_%s,&ptr,sizeof(ptr),0,cudaMemcpyHostToDevice));\n"
              "  return;\n"
              "}\n",
              symbol_table[i].identifier,
              take_address, define_name, symbol_table[i].identifier);
              // clang-format on
        }
      }
    }
  }
  acc_source_function_add_impl(func,
    "fprintf(stderr,\"FATAL AC ERROR from acMemcpyToGmemArray\\n\");\n"
    "(void)param; (void)ptr;\n");

  func = acc_source_get_function(memcpy_to_gmem_arrays, 0, "acMemcpyToConstDimsGmemArray");
  acc_source_function_set_qualifiers(func, "void");
  acc_source_function_set_params(func, "(const %sArrayParam param, %s* &ptr)",
                                 enum_name, datatype_scalar);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype &&
        str_vec_contains(symbol_table[i].tqualifiers, GLOBAL_MEM_STR)) {
      if (str_vec_contains(symbol_table[i].tqualifiers, CONST_DIMS_STR)) {
        if (str_vec_contains(symbol_table[i].tqualifiers, DEAD_STR)) {
          acc_source_function_add_impl(
              func, "if (param == %s) { /* %s is dead */ return; }\n",
              symbol_table[i].identifier, symbol_table[i].identifier);
        }
        else {
          acc_source_function_add_impl(
              func,
              // clang-format off
              "if (param == %s) {\n"
              "  ERRCHK_CUDA_ALWAYS(acMemcpyToSymbol(AC_INTERNAL_gmem_%s_arrays_%s, ptr, sizeof(ptr[0]) * get_const_dims_array_length(param), 0, cudaMemcpyHostToDevice));\n"
              "  return;\n"
              "}\n",
              symbol_table[i].identifier,
              define_name, symbol_table[i].identifier);
              // clang-format on
        }
      }
    }
  acc_source_function_add_impl(func,
    "fprintf(stderr,\"FATAL AC ERROR from acMemcpyToConstDimsGmemArray\\n\");\n"
    "(void)param; (void)ptr;\n");

  AccSource* memcpy_from_gmem_arrays = acc_sources_manager_get_source(
      acc_sources_manager_singleton(), "memcpy_from_gmem_arrays", ACC_SRC_CPP | ACC_SRC_DEVICE);
  acc_source_add_include(memcpy_from_gmem_arrays, false, false, "acc_runtime.h", NULL);
  acc_source_add_include(memcpy_from_gmem_arrays, false, false, "func_define.h", NULL);
  acc_source_add_include(memcpy_from_gmem_arrays, true, false, "astaroth_cuda_wrappers.h", NULL);
  acc_source_add_include(memcpy_from_gmem_arrays, true, false, "extern_arrays_decl.h", NULL);

  func = acc_source_get_function(memcpy_from_gmem_arrays, 0, "acMemcpyFromGmemArray");
  acc_source_function_set_qualifiers(func, "void");
  acc_source_function_set_params(func, "(const %sArrayParam param, %s* &ptr)",
                                 enum_name, datatype_scalar);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype &&
        str_vec_contains(symbol_table[i].tqualifiers, GLOBAL_MEM_STR)) {
      if (str_vec_contains(symbol_table[i].tqualifiers, DEAD_STR)) {
        acc_source_function_add_impl(
            func,
            // clang-format off
            "if (param == %s) {\n"
            "  fprintf(stderr, \"Can not read since %s is dead!\\n\");\n"
            "  exit(EXIT_FAILURE);\n"
            "}\n",
            symbol_table[i].identifier,
            symbol_table[i].identifier);
            // clang-format on
      }
      else if (str_vec_contains(symbol_table[i].tqualifiers, CONST_DIMS_STR)) {
        acc_source_function_add_impl(
            func,
            // clang-format off
            "if (param == %s) {\n"
            "  ERRCHK_CUDA_ALWAYS(acMemcpyFromSymbol(ptr, AC_INTERNAL_gmem_%s_arrays_%s,sizeof(ptr[0]) * get_const_dims_array_length(param), 0, cudaMemcpyDeviceToHost));\n"
            "  return;\n"
            "}\n",
            symbol_table[i].identifier,
            define_name, symbol_table[i].identifier);
            // clang-format on
      }
      else {
        acc_source_function_add_impl(
            func,
            // clang-format off
            "if (param == %s) {\n"
            "  ERRCHK_CUDA_ALWAYS(acMemcpyFromSymbol(&ptr, %sAC_INTERNAL_gmem_%s_arrays_%s, sizeof(ptr), 0, cudaMemcpyDeviceToHost));\n"
            "  return;\n"
            "}\n",
            symbol_table[i].identifier,
            take_address, define_name, symbol_table[i].identifier);
            // clang-format on
      }
    }
  }
  acc_source_function_add_impl(func,
    "fprintf(stderr,\"FATAL AC ERROR from memcpy_from_gmem_array\\n\");\n"
    "(void)param; (void)ptr;");

  for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
    if (symbol_table[i].type & NODE_VARIABLE_ID &&
        symbol_table[i].tspecifier == datatype &&
        str_vec_contains(symbol_table[i].tqualifiers, GLOBAL_MEM_STR) &&
        !str_vec_contains(symbol_table[i].tqualifiers, DEAD_STR)) {
      if (str_vec_contains(symbol_table[i].tqualifiers, CONST_DIMS_STR)) {
        char array_length_str[BUFFER_SIZE];
        get_array_var_length(symbol_table[i].identifier, root,
                             array_length_str);
        if (!strcmp(array_length_str, "0"))
          sprintf(array_length_str, "1");
        fprintf_filename("gmem_arrays_decl.h",
                         "DECLARE_CONST_DIMS_GMEM_ARRAY(%s, %s, %s, %s);\n",
                         datatype_scalar, define_name,
                         symbol_table[i].identifier, array_length_str);
      }
      else {
        fprintf_filename("gmem_arrays_decl.h",
                         "DECLARE_GMEM_ARRAY(%s, %s, %s);\n", datatype_scalar,
                         define_name, symbol_table[i].identifier);
      }
    }
  }
}

void
gen_array_declarations(const char* datatype_scalar, const ASTNode* root)
{
	AccSourcesManager* sources_manager = acc_sources_manager_singleton();
	AccSourceFunction* func = NULL;
	const char* define_name = convert_to_define_name(datatype_scalar);
	const char* uppr_name =       strupr(define_name);
	const char* upper_case_name = to_upper_case(define_name);
	const char* enum_name = convert_to_enum_name(datatype_scalar);
	char tmp[4098];
	sprintf(tmp,"%s*",datatype_scalar);
	const char* datatype = intern(tmp);
	fprintf_filename("info_access_operators.h","%s operator[](const %s param) const {return param;}\n",datatype_scalar,datatype_scalar);
	fprintf_filename("info_access_operators.h","const %s& operator[](const %sParam param) const {return %s_params[param];}\n"
		,datatype_scalar,enum_name,define_name);

	fprintf_filename("info_access_operators.h","const %s& operator[](const %sCompParam param) const {return run_consts.config.%s_params[param];}\n"
		,datatype_scalar,enum_name,define_name);
	fprintf_filename("info_access_operators.h","%s* const& operator[](const %sArrayParam param) const {return %s_arrays[param];}\n",datatype_scalar,enum_name,define_name);

	fprintf_filename("info_access_operators.h","%s& operator[](const %sParam param) {return %s_params[param];}\n",datatype_scalar,enum_name,define_name);

	fprintf_filename("info_access_operators.h","%s* & operator[](const %sArrayParam param) {return %s_arrays[param];}\n",datatype_scalar,enum_name,define_name);

	fprintf_filename("comp_info_access_operators.h","const %s& operator[](const %sCompParam param) const {return %s_params[param];}\n",datatype_scalar,enum_name,define_name);
	fprintf_filename("comp_info_access_operators.h","const %s* const& operator[](const %sCompArrayParam param) const {return %s_arrays[param];}\n",datatype_scalar,enum_name,define_name);
	fprintf_filename("comp_info_access_operators.h","%s& operator[](const %sCompParam param) {return %s_params[param];}\n",datatype_scalar,enum_name,define_name);
	fprintf_filename("comp_info_access_operators.h","const %s* & operator[](const %sCompArrayParam param) {return %s_arrays[param];}\n",datatype_scalar,enum_name,define_name);
	fprintf_filename("comp_info_access_operators.h","%s operator[](const %s param) const {return param;}\n",datatype_scalar,datatype_scalar);

	fprintf_filename("loaded_info_access_operators.h","const bool& operator[](const %sCompParam param) const {return %s_params[param];}\n",enum_name,define_name);
	fprintf_filename("loaded_info_access_operators.h","const bool& operator[](const %sCompArrayParam param) const {return %s_arrays[param];}\n",enum_name,define_name);
	fprintf_filename("loaded_info_access_operators.h","bool& operator[](const %sCompParam param) {return %s_params[param];}\n",enum_name,define_name);
	fprintf_filename("loaded_info_access_operators.h","bool& operator[](const %sCompArrayParam param) {return %s_arrays[param];}\n",enum_name,define_name);
	fprintf_filename("loaded_info_access_operators.h","bool operator[](const %sParam ) const {return false;}\n",enum_name);
	fprintf_filename("loaded_info_access_operators.h","bool operator[](const %sArrayParam ) const {return false;}\n",enum_name);
	fprintf_filename("loaded_info_access_operators.h","bool operator[](const %s) const {return false;}\n",datatype_scalar);


	fprintf_filename("info_loaded_operator_decl.h","const bool& operator[](const %sParam param) const {static bool dummy=false; if constexpr (NUM_%s_PARAMS == 0) return dummy; return %s_params[param];}\n",enum_name,uppr_name,define_name);
	fprintf_filename("info_loaded_operator_decl.h","const bool& operator[](const %sArrayParam param) const {static bool dummy=false; if constexpr (NUM_%s_ARRAYS == 0) return dummy; return %s_arrays[param];}\n",enum_name,uppr_name,define_name);
	fprintf_filename("info_loaded_operator_decl.h","bool& operator[](const %sParam param) {static bool dummy=false; if constexpr (NUM_%s_PARAMS == 0) return dummy; return %s_params[param];}\n",enum_name,uppr_name,define_name);
	fprintf_filename("info_loaded_operator_decl.h","bool& operator[](const %sArrayParam param) {static bool dummy=false; if constexpr (NUM_%s_ARRAYS == 0) return dummy; return %s_arrays[param];}\n",enum_name,uppr_name,define_name);
	fprintf_filename("info_loaded_operator_decl.h","bool operator[](const %sCompParam ) const {return false;}\n",enum_name);
	fprintf_filename("info_loaded_operator_decl.h","bool operator[](const %sCompArrayParam ) const {return false;}\n",enum_name);
	fprintf_filename("info_loaded_operator_decl.h","bool operator[](const %s) const {return false;}\n",datatype_scalar);

	fprintf_filename("array_decl.h","%s* %s_arrays[NUM_%s_ARRAYS+1];\n",datatype_scalar,define_name,uppr_name);

	fprintf_filename("get_default_value.h","if constexpr(std::is_same<P,%sParam>::value) return (%s){};\n",enum_name,datatype_scalar);
	fprintf_filename("get_default_value.h","if constexpr(std::is_same<P,%sArrayParam>::value) return (%s){};\n",enum_name,datatype_scalar);
	fprintf_filename("get_default_value.h","if constexpr(std::is_same<P,%sCompParam>::value) return (%s){};\n",enum_name,datatype_scalar);
	fprintf_filename("get_default_value.h","if constexpr(std::is_same<P,%sCompArrayParam>::value) return (%s){};\n",enum_name,datatype_scalar);


	fprintf_filename("get_empty_pointer.h","if constexpr(std::is_same<P,%sArrayParam>::value) return (%s*){};\n",enum_name,datatype_scalar);



	fprintf_filename("get_param_name.h","if constexpr(std::is_same<P,%sParam>::value) return %sparam_names[(int)param];\n",enum_name,define_name);
	fprintf_filename("get_param_name.h","if constexpr(std::is_same<P,%sCompParam>::value) return %s_comp_param_names[(int)param];\n",enum_name,define_name);


	fprintf_filename("get_num_params.h",
				" (std::is_same<P,%sParam>::value)      ? NUM_%s_PARAMS : \n"
				" (std::is_same<P,%sArrayParam>::value) ? NUM_%s_ARRAYS : \n"
				" (std::is_same<P,%sCompParam>::value)      ? NUM_%s_COMP_PARAMS : \n"
				" (std::is_same<P,%sCompArrayParam>::value) ? NUM_%s_COMP_ARRAYS : \n"
				" (std::is_same<P,%sOutputParam>::value) ? NUM_%s_OUTPUTS: \n"
			,enum_name,uppr_name
			,enum_name,uppr_name
			,enum_name,uppr_name
			,enum_name,uppr_name
			,enum_name,uppr_name
			);
	fprintf_filename("get_array_info.h",
			" if(std::is_same<P,%sArrayParam>::value) return %s_array_info[(int)array]; \n"
			" if(std::is_same<P,%sCompArrayParam>::value) return %s_array_info[(int)array + NUM_%s_ARRAYS]; \n"
			,enum_name,define_name
			,enum_name,define_name, uppr_name
			);
	

        fprintf_filename("ac_push_to_config.h","void acPushToConfig%s(AcMeshInfo* config, %sParam param, %s val)\n"
			"{\n"
			 "acPushToConfig((*config),param,val);\n"
			"}\n"
			,upper_case_name,enum_name,datatype_scalar);

        fprintf_filename("ac_push_to_config.h","void acPushToConfig%sArray(AcMeshInfo* config, %sArrayParam param, const %s* arr)\n"
			"{\n"
			 "acPushToConfig((*config),param,(%s*)arr);\n"
			"}\n"
			,upper_case_name,enum_name,datatype_scalar,datatype_scalar);


        fprintf_filename("ac_push_to_config_decl.h","void acPushToConfig%s(AcMeshInfo* config, %sParam param, const %s arr);\n"
			,upper_case_name,enum_name,datatype_scalar);

        fprintf_filename("ac_push_to_config_decl.h","void acPushToConfig%sArray(AcMeshInfo* config, %sArrayParam param, const %s* arr);\n"
			,upper_case_name,enum_name,datatype_scalar);


        fprintf_filename("device_load_uniform.h","GEN_DEVICE_LOAD_UNIFORM(%sParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);

	fprintf_filename("device_store_uniform.h","GEN_DEVICE_STORE_UNIFORM(%sParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);
	fprintf_filename("device_store_uniform_decl.h","DECL_DEVICE_STORE_UNIFORM(%sParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);
	fprintf_filename("device_store_overloads.h","OVERLOAD_DEVICE_STORE_UNIFORM(%sParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);

	if(is_primitive_datatype(datatype_scalar) || datatype_scalar == COMPLEX_STR)
	{
        	fprintf_filename("device_load_uniform.h","GEN_DEVICE_LOAD_ARRAY(%sArrayParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);
		fprintf_filename("device_load_uniform_decl.h","DEVICE_LOAD_ARRAY_DECL(%sArrayParam, %s)\n",enum_name,upper_case_name);
		fprintf_filename("device_load_uniform_overloads.h","OVERLOAD_DEVICE_LOAD_ARRAY(%sArrayParam, %s)\n",enum_name,upper_case_name);
		fprintf_filename("device_load_uniform_loads.h","LOAD_DSYM(acDeviceLoad%sArray);\n",upper_case_name);
	}
	if(is_primitive_datatype(datatype_scalar))
	{


		fprintf_filename("device_store_uniform.h","GEN_DEVICE_STORE_ARRAY(%sArrayParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);
		fprintf_filename("device_store_uniform_decl.h","DECL_DEVICE_STORE_ARRAY(%sArrayParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);
		fprintf_filename("device_store_overloads.h","OVERLOAD_DEVICE_STORE_ARRAY(%sArrayParam, %s, %s)\n",enum_name,datatype_scalar,upper_case_name);
	}
	fprintf_filename("device_get_output.h", "%s\nacDeviceGet%sOutput(Device device, const %sOutputParam param)\n"
		    "{\n"
		    "\tif constexpr(NUM_%s_OUTPUTS == 0) return (%s){};\n"
		    "\treturn device->output.%s_outputs[param];\n"
		    "}\n"
	,datatype_scalar,upper_case_name, enum_name, uppr_name, datatype_scalar,define_name);


	fprintf_filename("device_set_input.h", "AcResult \nacDeviceSet%sInput(Device device, const %sInputParam param, const %s val)\n"
		    "{\n"
		    "\tif constexpr(NUM_%s_INPUT_PARAMS == 0) return AC_FAILURE;\n"
		    "\tdevice->input.%s_params[param] = val; return AC_SUCCESS;\n"
		    "}\n"
	,upper_case_name, enum_name, datatype_scalar, uppr_name, define_name);


	fprintf_filename("device_get_input.h", "%s\nacDeviceGet%sInput(Device device, const %sInputParam param)\n"
		    "{\n"
		    "\tif constexpr(NUM_%s_INPUT_PARAMS == 0) return (%s){};\n"
		    "\treturn device->input.%s_params[param];\n"
		    "}\n"
	,datatype_scalar,upper_case_name, enum_name, uppr_name, datatype_scalar,define_name);

	fprintf_filename("device_set_input_decls.h","FUNC_DEFINE(AcResult, acDeviceSet%sInput,(Device device, const %sInputParam, const %s val));\n",upper_case_name,enum_name,datatype_scalar);	

	fprintf_filename("device_get_output_decls.h","FUNC_DEFINE(%s, acDeviceGet%sOutput,(Device device, const %sOutputParam));\n",datatype_scalar,upper_case_name,enum_name);	

	fprintf_filename("device_get_input_decls.h","FUNC_DEFINE(%s, acDeviceGet%sInput,(Device device, const %sInputParam));\n",datatype_scalar,upper_case_name,enum_name);	

	fprintf_filename("device_set_input_overloads.h","#ifdef __cplusplus\nstatic inline AcResult acDeviceSetInput(Device device, const %sInputParam& param, const %s& val){ return acDeviceSet%sInput(device,param,val); }\n#endif\n",enum_name, datatype_scalar, upper_case_name);	

	fprintf_filename("device_get_output_overloads.h","#ifdef __cplusplus\nstatic inline %s acDeviceGetOutput(Device device, const %sOutputParam& param){ return acDeviceGet%sOutput(device,param); }\n#endif\n",datatype_scalar,enum_name, upper_case_name);	


	fprintf_filename("device_set_output.h", "AcResult\nacDeviceSet%sOutput(Device device, const %sOutputParam param, const %s val)\n"
		    "{\n"
		    "\tif constexpr(NUM_%s_OUTPUTS == 0) return AC_FAILURE;\n"
		    "\tdevice->output.%s_outputs[param] = val;\n"
		    "\treturn AC_SUCCESS;\n"
		    "}\n"
	,upper_case_name, enum_name, datatype_scalar, uppr_name, define_name);

	fprintf_filename("device_set_output_decl.h", "AcResult\nacDeviceSet%sOutput(Device device, const %sOutputParam param, const %s val);\n"
	,upper_case_name, enum_name, datatype_scalar);

	fprintf_filename("device_set_output_overloads.h","#ifdef __cplusplus\nstatic inline AcResult acDeviceSetOutput(Device device, const %sOutputParam& param, const %s val){ return acDeviceSet%sOutput(device,param,val); }\n#endif\n",enum_name, datatype_scalar, upper_case_name);	

	fprintf_filename("device_get_input_overloads.h","#ifdef __cplusplus\nstatic inline %s acDeviceGetInput(Device device, const %sInputParam& param){ return acDeviceGet%sInput(device,param); }\n#endif\n",datatype_scalar,enum_name, upper_case_name);	
	
	{
		FILE* fp;
		char* func_name;
		fp = fopen("device_set_input_loads.h","a");
		my_asprintf(&func_name,"acDeviceSet%sInput",upper_case_name);
		acc_gen_dlsym(fp,func_name);
		fclose(fp);

		fp = fopen("device_get_input_loads.h","a");
		my_asprintf(&func_name,"acDeviceGet%sInput",upper_case_name);
		acc_gen_dlsym(fp,func_name);
		fclose(fp);

		fp = fopen("device_get_output_loads.h","a");
		my_asprintf(&func_name,"acDeviceGet%sOutput",upper_case_name);
		acc_gen_dlsym(fp,func_name);
		fclose(fp);

		free(func_name);
	}

	if(datatype_scalar == REAL_STR || datatype_scalar == INT_STR || (datatype_scalar == FLOAT_STR && AC_DOUBLE_PRECISION))
	{
		fprintf_filename("device_finalize_reduce.h",
				"AcResult\n"
				"acDeviceFinishReduce%s(Device device, const Stream stream, %s* result, const AcKernel kernel, const AcReduceOp reduce_op, const %sOutputParam output)\n"
				"{\n"
				"if constexpr (NUM_%s_OUTPUTS == 0) return AC_FAILURE;\n"
				"ERRCHK(stream < NUM_STREAMS);\n"
				"acReduce(device->streams[stream],reduce_op,device->vba.reduce_buffer_%s[output],acGetKernelReduceScratchPadSize(kernel));\n"
				"acMemcpyAsync(result,device->vba.reduce_buffer_%s[output].res,sizeof(result[0]),cudaMemcpyDeviceToHost,device->streams[stream]);\n"
				"return AC_SUCCESS;\n"
				"}\n"
				,upper_case_name,datatype_scalar,enum_name,uppr_name,define_name,define_name
				);
		
		fprintf_filename("device_finalize_reduce.h",
				"AcResult\n"
				"acDeviceFinishReduce%sStream(Device device, const cudaStream_t stream, %s* result, const AcKernel kernel, const AcReduceOp reduce_op, const %sOutputParam output)\n"
				"{\n"
				"if constexpr (NUM_%s_OUTPUTS == 0) return AC_FAILURE;\n"
				"acReduce(stream,reduce_op,device->vba.reduce_buffer_%s[output],acGetKernelReduceScratchPadSize(kernel));\n"
				"acMemcpyAsync(result,device->vba.reduce_buffer_%s[output].res,sizeof(result[0]),cudaMemcpyDeviceToHost,stream);\n"
				"return AC_SUCCESS;\n"
				"}\n"
				,upper_case_name,datatype_scalar,enum_name,uppr_name,define_name,define_name
				,define_name
				,upper_case_name
				);

		fprintf_filename("scalar_reduce_buffer_defs.h",
				"typedef struct\n"
				"{\n"
				"%s** src;\n"
				"%s** cub_tmp;\n"
				"size_t* cub_tmp_size;\n"
				"const size_t* buffer_size;\n"
				"%s* res;\n"
				"} Ac%sScalarReduceBuffer;\n\n"
				,datatype_scalar,datatype_scalar,datatype_scalar,upper_case_name
				);
		fprintf_filename("scalar_reduce_buffers_in_vba.h",
				 "Ac%sScalarReduceBuffer reduce_buffer_%s[NUM_%s_OUTPUTS+1];"
				 ,upper_case_name,define_name,uppr_name
				);

                AccSource* reduce_helpers = acc_sources_manager_get_source(
                    sources_manager, "reduce_helpers", ACC_SRC_DEVICE);
                acc_source_add_include(reduce_helpers, false, false, "ac_reduce_helpers.h", NULL);
                acc_source_add_include(reduce_helpers, false, false, "acc_runtime.h", NULL);
                acc_source_add_include(reduce_helpers, false, false, "datatypes.h", NULL);
                acc_source_add_include(reduce_helpers, false, false, "func_define.h", NULL);
                acc_source_add_include(reduce_helpers, true, false, "user_defines.h", NULL);
                acc_source_add_include(reduce_helpers, true, false, "stencil_accesses.h", NULL);

                if (datatype_scalar != REAL_STR) {
                  // clang-format off
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC,
                      "%s* d_reduce_scratchpads_%s[NUM_%s_OUTPUTS+1];",
                      datatype_scalar, define_name, uppr_name);
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC,
                      "size_t d_reduce_scratchpads_size_%s[NUM_%s_OUTPUTS+1];",
                      define_name, uppr_name);
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC,
                      "bool d_reduce_scratchpads_external_%s[NUM_%s_OUTPUTS+1];",
                      define_name, uppr_name);
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC | ACC_SRC_DECL_DEVICE | ACC_SRC_DECL_CONSTANT,
                      "%s d_reduce_%s_res_symbol[NUM_%s_OUTPUTS+1];",
                      datatype_scalar, define_name, uppr_name);
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC | ACC_SRC_DECL_DEVICE | ACC_SRC_DECL_CONSTANT,
                      "%s* d_symbol_reduce_scratchpads_%s[NUM_%s_OUTPUTS+1];",
                      datatype_scalar, define_name, uppr_name);
                  // clang-format on
                }
                else {
                  // clang-format off
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC,
                      "AcReal* d_reduce_scratchpads_%s[NUM_%s_SCRATCHPADS];",
                      define_name, uppr_name);
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC,
                      "size_t d_reduce_scratchpads_size_%s[NUM_%s_SCRATCHPADS];",
                      define_name, uppr_name);
                  //TP: whether the storage of the scratchpad is owned by someone else, see ac_set_scratchpad_external_%s
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC,
                      "bool d_reduce_scratchpads_external_%s[NUM_%s_SCRATCHPADS];",
                      define_name, uppr_name);
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC | ACC_SRC_DECL_DEVICE | ACC_SRC_DECL_CONSTANT,
                      "AcReal d_reduce_%s_res_symbol[NUM_%s_SCRATCHPADS];",
                      define_name, uppr_name);
                  acc_source_add_declaration(
                      reduce_helpers, ACC_SRC_DECL_PUBLIC | ACC_SRC_DECL_DEVICE | ACC_SRC_DECL_CONSTANT,
                      "AcReal* d_symbol_reduce_scratchpads_%s[NUM_%s_SCRATCHPADS];",
                      define_name, uppr_name);
                  // clang-format on
                }

                func = acc_source_get_function(
                    reduce_helpers, 0, "ac_allocate_scratchpad_%s", define_name);
                acc_source_function_set_qualifiers(func, "%s**",
                                                   datatype_scalar);
                acc_source_function_set_params(
                    func,
                    "(const size_t i, const size_t bytes, const AcReduceOp "
                    "state)");
                acc_source_function_add_impl(
                    func,
                    // clang-format off
                    "ERRCHK_CUDA_ALWAYS(acMalloc((void**)&d_reduce_scratchpads_%s[i],bytes));\n"
                    "ERRCHK_CUDA_ALWAYS(acMemcpyToSymbol(d_symbol_reduce_scratchpads_%s,&d_reduce_scratchpads_%s[i],sizeof(%s*), sizeof(%s*)*i,cudaMemcpyHostToDevice));\n"
                    "d_reduce_scratchpads_size_%s[i] = bytes;\n"
                    "d_reduce_scratchpads_external_%s[i] = false;\n"
                    "acKernelFlush(0,d_reduce_scratchpads_%s[i], bytes/sizeof(%s),get_reduce_state_flush_var_%s(state));\n"
                    "return &d_reduce_scratchpads_%s[i];\n",
                    // clang-format on
                    define_name, define_name, define_name, datatype_scalar,
                    datatype_scalar, define_name, define_name, define_name, datatype_scalar,
                    define_name, define_name);

                //TP: makes the scratchpad use storage owned by the caller (e.g. a slice of the pool of the profile reductions, see vba.cc).
                //    The previous own storage is freed, the contents are not flushed and ac_free_scratchpad_%s does not free external storage
                func = acc_source_get_function(
                    reduce_helpers, 0, "ac_set_scratchpad_external_%s", define_name);
                acc_source_function_set_qualifiers(func, "void");
                acc_source_function_set_params(
                    func,
                    "(const size_t i, %s* storage, const size_t bytes)", datatype_scalar);
                acc_source_function_add_impl(
                    func,
                    // clang-format off
                    "if(!d_reduce_scratchpads_external_%s[i] && d_reduce_scratchpads_%s[i]) ERRCHK_CUDA_ALWAYS(acFree(d_reduce_scratchpads_%s[i]));\n"
                    "d_reduce_scratchpads_%s[i] = storage;\n"
                    "d_reduce_scratchpads_size_%s[i] = bytes;\n"
                    "d_reduce_scratchpads_external_%s[i] = true;\n"
                    "ERRCHK_CUDA_ALWAYS(acMemcpyToSymbol(d_symbol_reduce_scratchpads_%s,&d_reduce_scratchpads_%s[i],sizeof(%s*), sizeof(%s*)*i,cudaMemcpyHostToDevice));\n",
                    // clang-format on
                    define_name, define_name, define_name, define_name, define_name, define_name,
                    define_name, define_name, datatype_scalar, datatype_scalar);

                func = acc_source_get_function(reduce_helpers, 0,
                                               "ac_get_scratchpad_size_%s",
                                               define_name);
                acc_source_function_set_qualifiers(func, "const size_t*");
                acc_source_function_set_params(func, "(const size_t i)");
                acc_source_function_add_impl(
                    func, "return &d_reduce_scratchpads_size_%s[i];",
                    define_name);

                func = acc_source_get_function(reduce_helpers, 0,
                                               "ac_free_scratchpad_%s",
                                               define_name);
                acc_source_function_set_qualifiers(func, "void");
                acc_source_function_set_params(func, "(const size_t i)");
                acc_source_function_add_impl(
                    func,
                    // clang-format off
                    "if(!d_reduce_scratchpads_external_%s[i] && d_reduce_scratchpads_%s[i]) ERRCHK_CUDA_ALWAYS(acFree(d_reduce_scratchpads_%s[i]));\n"
                    "d_reduce_scratchpads_%s[i] = NULL;\n"
                    "d_reduce_scratchpads_external_%s[i] = false;\n"
                    "ERRCHK_CUDA_ALWAYS(acMemcpyToSymbol(d_symbol_reduce_scratchpads_%s,&d_reduce_scratchpads_%s[i],sizeof(%s*), sizeof(%s*)*i,cudaMemcpyHostToDevice));\n"
                    "d_reduce_scratchpads_size_%s[i] = 0;\n",
                    // clang-format on
                    define_name, define_name, define_name, define_name, define_name,
                    define_name, define_name, datatype_scalar, datatype_scalar, define_name);

                func = acc_source_get_function(reduce_helpers, 0,
                                               "ac_resize_scratchpad_%s",
                                               define_name);
                acc_source_function_set_qualifiers(func, "void");
                acc_source_function_set_params(
                    func,
                    "(const size_t i, const size_t new_bytes, const AcReduceOp "
                    "state)");
                acc_source_function_add_impl(
                    func,
                    "if(d_reduce_scratchpads_size_%s[i] >= new_bytes) return;\n"
                    "ac_free_scratchpad_%s(i);\n"
                    "ac_allocate_scratchpad_%s(i,new_bytes,state);\n",
                    define_name, define_name, define_name);

                func = acc_source_get_function(reduce_helpers, 0,
                                               "ac_resize_%ss_to_fit",
                                               define_name);
                acc_source_function_set_qualifiers(func, "void");
                acc_source_function_set_params(
                    func,
                    "(const size_t n_elems, VertexBufferArray vba, const "
                    "AcKernel kernel)");
                acc_source_function_add_impl(
                    func,
                    // clang-format off
                    "bool var_reduced = false;\n"
                    "for(int i = 0; i < NUM_%s_OUTPUTS; ++i) var_reduced |= reduced_%ss[kernel][i];\n"
                    "if(var_reduced)\n"
                    "{\n"
                    "	const size_t size = n_elems*sizeof(%s);\n"
                    "	for(int i = 0; i < NUM_%s_OUTPUTS; ++i)\n"
                    "	{\n"
                    "		if(!reduced_%ss[kernel][i]) continue;\n"
                    "		ac_resize_scratchpad_%s(i, size, vba.scratchpad_states->%ss[i]);\n"
                    "	}\n"
                    "}\n",
                    uppr_name, define_name,
                    datatype_scalar,
                    uppr_name,
                    define_name,
                    define_name,
                    define_name, define_name);
                    // clang-format on

                //TP: how many bytes ac_resize_%ss_to_fit would additionally allocate for n_elems.
                //Used by the autotuner to skip configurations whose scratchpads would not fit into memory
                func = acc_source_get_function(reduce_helpers, 0,
                                               "ac_scratchpad_growth_bytes_%s",
                                               define_name);
                acc_source_function_set_qualifiers(func, "size_t");
                acc_source_function_set_params(
                    func,
                    "(const size_t n_elems, const AcKernel kernel)");
                acc_source_function_add_impl(
                    func,
                    // clang-format off
                    "size_t res = 0;\n"
                    "const size_t size = n_elems*sizeof(%s);\n"
                    "for(int i = 0; i < NUM_%s_OUTPUTS; ++i)\n"
                    "{\n"
                    "	if(!reduced_%ss[kernel][i]) continue;\n"
                    "	if(d_reduce_scratchpads_size_%s[i] < size) res += size - d_reduce_scratchpads_size_%s[i];\n"
                    "}\n"
                    "return res;\n",
                    datatype_scalar,
                    uppr_name,
                    define_name,
                    define_name, define_name);
                    // clang-format on

                //TP: shrinks the scratchpads to what the kernels need based on kernel_n_elems (their running reduce offsets).
                //Used after autotuning since trying out configurations can grow the scratchpads more than needed
                func = acc_source_get_function(reduce_helpers, 0,
                                               "ac_shrink_%ss_to_fit",
                                               define_name);
                acc_source_function_set_qualifiers(func, "void");
                acc_source_function_set_params(
                    func,
                    "(const int* kernel_n_elems, const size_t* min_bytes, VertexBufferArray vba)");
                acc_source_function_add_impl(
                    func,
                    // clang-format off
                    "for(int i = 0; i < NUM_%s_OUTPUTS; ++i)\n"
                    "{\n"
                    "	size_t needed = min_bytes[i];\n"
                    "	for(int kernel = 0; kernel < NUM_KERNELS; ++kernel)\n"
                    "	{\n"
                    "		if(!reduced_%ss[kernel][i]) continue;\n"
                    "		const size_t bytes = (size_t)kernel_n_elems[kernel]*sizeof(%s);\n"
                    "		needed = bytes > needed ? bytes : needed;\n"
                    "	}\n"
                    "	if(d_reduce_scratchpads_size_%s[i] <= needed) continue;\n"
                    "	ac_free_scratchpad_%s(i);\n"
                    "	ac_allocate_scratchpad_%s(i,needed,vba.scratchpad_states->%ss[i]);\n"
                    "}\n",
                    uppr_name,
                    define_name,
                    datatype_scalar,
                    define_name,
                    define_name,
                    define_name, define_name);
                    // clang-format on
        }

	fprintf_filename("dconst_decl.h","static UNUSED DEVICE_INLINE %s DCONST(const %sParam& param){return d_mesh_info.%s_params[(int)param];}\n"
			,datatype_scalar, enum_name, define_name);

        // TP: TODO: compare the performance of having this one level of
        // indirection vs. simply loading the value to dconst and using it from
        // there
        if (datatype_scalar == REAL_STR || datatype_scalar == INT_STR ||
            (datatype_scalar == FLOAT_STR && AC_DOUBLE_PRECISION)) {
          AccSource* output_value_decl = acc_sources_manager_get_source(
              sources_manager, "output_value_decl", ACC_SRC_CPP | ACC_SRC_HEADER_ONLY);

          func = acc_source_get_function(output_value_decl, 0, "output_value");
          acc_source_function_set_qualifiers(
              func, "static %s UNUSED DEVICE_INLINE", datatype_scalar);
          acc_source_function_set_params(func, "(const %sOutputParam& param)",
                                         enum_name);
          acc_source_function_add_impl(
              func, "return d_reduce_%s_res_symbol[(int)param];", define_name);
        }

	fprintf_filename("dconst_decl.h","%s static UNUSED DEVICE_INLINE VAL(const %sParam& param){return d_mesh_info.%s_params[(int)param];}\n"
			,datatype_scalar, enum_name, define_name);

	fprintf_filename("dconst_decl.h","%s static UNUSED DEVICE_INLINE  VAL(const %s& val){return val;}\n"
			,datatype_scalar, datatype_scalar, define_name);

	fprintf_filename("rconst_decl.h","%s static UNUSED DEVICE_INLINE RCONST(const %sCompParam&){return d_mesh_info.%s_params[0];}\n"
			,datatype_scalar, enum_name, define_name);

	fprintf_filename("get_address.h","static size_t get_address(const %sParam& param){ return (size_t)&d_mesh_info.%s_params[(int)param];}\n"
			,enum_name, define_name);

	//fprintf_filename("get_address.h","size_t  get_address(const %sOutputParam& param){ return (size_t)&d_output.%s_outputs[(int)param];}\n"
	//		,enum_name, define_name);

        AccSource* load_dconst_arrays = acc_sources_manager_get_source(
            sources_manager, "load_dconst_arrays",
            ACC_SRC_CPP | ACC_SRC_HEADER_ONLY);
	acc_source_add_include(load_dconst_arrays, false, false, "astaroth_cuda_wrappers.h", NULL);

        func = acc_source_get_function(load_dconst_arrays, 0, "load_array");
        acc_source_function_set_qualifiers(func, "static cudaError_t");
        acc_source_function_set_params(
            func,
            "(const %s* values, const size_t bytes, const %sArrayParam arr)",
            datatype_scalar, enum_name);

        for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
          if (symbol_table[i].type & NODE_VARIABLE_ID &&
              symbol_table[i].tspecifier == datatype &&
              str_vec_contains(symbol_table[i].tqualifiers, DCONST_STR)) {
            acc_source_function_add_impl(
                func,
                "if (arr == %s)\n"
                "  return acMemcpyToSymbol(AC_INTERNAL_d_%s_arrays_%s, values, bytes, 0, cudaMemcpyHostToDevice);\n",
                symbol_table[i].identifier,
                define_name, symbol_table[i].identifier);
          }
        }
        acc_source_function_add_impl(
            func,
            "(void)values; (void)bytes; (void)arr;\n"
            "return cudaSuccess;");

        AccSource* store_dconst_arrays = acc_sources_manager_get_source(
            sources_manager, "store_dconst_arrays",
            ACC_SRC_CPP | ACC_SRC_HEADER_ONLY);
	acc_source_add_include(store_dconst_arrays, false, false, "astaroth_cuda_wrappers.h", NULL);

        func = acc_source_get_function(store_dconst_arrays, 0, "store_array");
        acc_source_function_set_qualifiers(func, "static cudaError_t");
        acc_source_function_set_params(
            func,
            "(%s* values, const size_t bytes, const %sArrayParam arr)",
            datatype_scalar, enum_name);
        for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
          if (symbol_table[i].type & NODE_VARIABLE_ID &&
              symbol_table[i].tspecifier == datatype &&
              str_vec_contains(symbol_table[i].tqualifiers, DCONST_STR)) {
            acc_source_function_add_impl(
                func,
                "if (arr == %s)\n"
                "  return acMemcpyFromSymbol(values, AC_INTERNAL_d_%s_arrays_%s, bytes, "
                "0, cudaMemcpyDeviceToHost);\n",
                symbol_table[i].identifier, define_name,
                symbol_table[i].identifier);
          }
        }
        acc_source_function_add_impl(func,
                                     "(void)values; (void)bytes; (void)arr;\n"
                                     "return cudaSuccess;");

        fprintf_filename("load_and_store_uniform_overloads.h",
	        "static AcResult __attribute ((unused)) "
		"acLoadUniform(const cudaStream_t stream, const %sParam param, const %s value) { return acLoad%sUniform(stream,param,value);}\n"
	        "static AcResult __attribute ((unused)) "
		"acLoadUniform(const cudaStream_t stream, const %sArrayParam param, const %s* values, const size_t length) { return acLoad%sArrayUniform(stream,param,values,length);}\n"
		"static AcResult __attribute ((unused))"
	        "acStoreUniform(const cudaStream_t stream, const %sParam param, %s* value) { return acStore%sUniform(stream,param,value);}\n"
		"static AcResult __attribute ((unused))"
	        "acStoreUniform(const %sArrayParam param, %s* values, const size_t length) { return acStore%sArrayUniform(param,values,length);}\n\n"
		,enum_name, datatype_scalar, upper_case_name
		,enum_name, datatype_scalar, upper_case_name
		,enum_name, datatype_scalar, upper_case_name
		,enum_name, datatype_scalar, upper_case_name
		);


	fprintf_filename("load_and_store_uniform_funcs.h",
		"AcResult acLoad%sUniform(const cudaStream_t, const %sParam param, const %s value) { return acLoadUniform(param,value); }\n"
		"AcResult acLoad%sArrayUniform(const cudaStream_t, const %sArrayParam param, const %s* values, const size_t length) { return acLoadArrayUniform(param ,values, length); }\n"
		"AcResult acStore%sUniform(const cudaStream_t, const %sParam param, %s* value) { return acStoreUniform(param,value); }\n"
		"AcResult acStore%sArrayUniform(const %sArrayParam param, %s* values, const size_t length) { return acStoreArrayUniform(param ,values, length); }\n\n"
	        ,upper_case_name, enum_name, datatype_scalar
	        ,upper_case_name, enum_name, datatype_scalar
	        ,upper_case_name, enum_name, datatype_scalar
	        ,upper_case_name, enum_name, datatype_scalar
	     );




	fprintf_filename("load_and_store_uniform_header.h",
		"FUNC_DEFINE(AcResult, acLoad%sUniform,(const cudaStream_t, const %sParam param, const %s value));\n"
		"FUNC_DEFINE(AcResult, acLoad%sArrayUniform, (const cudaStream_t, const %sArrayParam param, const %s* values, const size_t length));\n"
		"FUNC_DEFINE(AcResult, acStore%sUniform,(const cudaStream_t, const %sParam param, %s* value));\n"
		"FUNC_DEFINE(AcResult, acStore%sArrayUniform, (const %sArrayParam param, %s* values, const size_t length));\n\n"
	    	,upper_case_name, enum_name, datatype_scalar
	    	,upper_case_name, enum_name, datatype_scalar
	    	,upper_case_name, enum_name, datatype_scalar
	    	,upper_case_name, enum_name, datatype_scalar
		);


	//we pad with 1 since zero sized arrays are not allowed with some CUDA compilers
        for (size_t i = 0; i < num_symbols[current_nest]; ++i)
        {
          if (symbol_table[i].type & NODE_VARIABLE_ID &&
              symbol_table[i].tspecifier == datatype && str_vec_contains(symbol_table[i].tqualifiers,DCONST_STR))
          {
                  char array_length_str[4098];
                  get_array_var_length(symbol_table[i].identifier,root,array_length_str);
                  //TP: have to pad zero sized arrays since they are not allowed in some CUDA compilers
                  const char* res_dim = array_length_str;
                  if(!strcmp(res_dim,"0")) res_dim = "1";
                  fprintf_filename("dconst_arrays_decl.h",
				   "DECLARE_DCONST_ARRAY(%s, %s, %s, %s);\n"
				   ,datatype_scalar, define_name,symbol_table[i].identifier,res_dim);
          }
        }


	fprintf_filename("arrays_accessed_decl.h","AC_ANALYSIS_SHARED int %s_arrays_accessed[NUM_%s_ARRAYS]{};\n",define_name,uppr_name);
	
	fprintf_filename("arrays_output_accesses.h",
			"{\nFILE* fp_arr_accesses = fopen(\"%s_arr_accesses\", \"wb\");"
			"int tmp = NUM_%s_ARRAYS; fwrite(&tmp,sizeof(int),1,fp_arr_accesses); fwrite(%s_arrays_accessed,sizeof(int),NUM_%s_ARRAYS,fp_arr_accesses);"
			"fclose(fp_arr_accesses);\n}\n"
			,define_name
			,uppr_name,define_name,uppr_name
			);


	fprintf_filename("load_comp_info.h",
		"static AcResult __attribute((unused)) acLoad%sCompInfo(const %sCompParam param, const %s val, AcCompInfo* info)      {\n"
		     "info->is_loaded.%s_params[(int)param] = true;\n"
		     "info->config.%s_params[(int)param] = val;\n"
		     "return AC_SUCCESS;\n"
		     "}\n"
		"static AcResult __attribute((unused)) acLoad%sArrayCompInfo(const %sCompArrayParam param, const %s* val, AcCompInfo* info)      {\n"
				"info->is_loaded.%s_arrays[(int)param] = true;\n"
				"info->config.%s_arrays[(int)param] = val;\n"
				"return AC_SUCCESS;\n"
				"}\n\n"
		,upper_case_name ,enum_name,datatype_scalar,define_name,define_name
		,upper_case_name ,enum_name,datatype_scalar,define_name,define_name
			);

	fprintf_filename("load_comp_info_overloads.h",
			"GEN_LOAD_COMP_INFO(%sCompParam,%s,%s)\n"
			"GEN_LOAD_COMP_INFO(%sCompArrayParam,%s*,%sArray)\n\n"
			, enum_name, datatype_scalar, upper_case_name
			, enum_name, datatype_scalar, upper_case_name
			);

	fprintf_filename("is_output_param.h",
		"constexpr static UNUSED bool IsOutputParam(const %s&)               {return false;}\n"
		"constexpr static UNUSED bool IsOutputParam(const %sParam&)          {return false;}\n"
		"constexpr static UNUSED bool IsOutputParam(const %sOutputParam&)     {return true;}\n\n"
		,datatype_scalar
		,enum_name
		,enum_name
		);

	fprintf_filename("is_comptime_param.h",
		"template <> constexpr bool IsCompParam<%s>()               {return false;}\n"
		"template <> constexpr bool IsCompParam<%sParam>()          {return false;}\n"
		"template <> constexpr bool IsCompParam<%sArrayParam>()     {return false;}\n"
		"template <> constexpr bool IsCompParam<%sCompArrayParam>() {return true;}\n"
		"template <> constexpr bool IsCompParam<%sCompParam>()      {return true;}\n\n"
		,datatype_scalar
		,enum_name
		,enum_name
		,enum_name
		,enum_name
		);

	fprintf_filename("is_comptime_param.h",
		"template <> constexpr bool IsParam<%s>()               {return false;}\n"
		"template <> constexpr bool IsParam<%sParam>()          {return true;}\n"
		"template <> constexpr bool IsParam<%sArrayParam>()     {return true;}\n"
		"template <> constexpr bool IsParam<%sCompArrayParam>() {return true;}\n"
		"template <> constexpr bool IsParam<%sCompParam>()      {return true;}\n\n"
		,datatype_scalar
		,enum_name
		,enum_name
		,enum_name
		,enum_name
		);


	fprintf_filename("is_array_param.h",
		"constexpr static UNUSED bool IsArrayParam(const %s&)               {return false;}\n"
		"constexpr static UNUSED bool IsArrayParam(const %sParam&)          {return false;}\n"
		"constexpr static UNUSED bool IsArrayParam(const %sArrayParam&)     {return true;}\n"
		"constexpr static UNUSED bool IsArrayParam(const %sCompArrayParam&) {return true;}\n"
		"constexpr static UNUSED bool IsArrayParam(const %sCompParam&)      {return false;}\n\n"
		,datatype_scalar
		,enum_name
		,enum_name
		,enum_name
		,enum_name
		);

	if(datatype_scalar != INT_STR)
	{
		fprintf_filename("scalar_types.h","%sParam,\n",enum_name);
		fprintf_filename("scalar_comp_types.h","%sCompParam,\n",enum_name);
		fprintf_filename("array_types.h","%sArrayParam,\n",enum_name);
		fprintf_filename("array_comp_types.h","%sCompArrayParam,\n",enum_name);
	}
}


void
gen_comp_declarations(const char* datatype_scalar)
{
	const char* define_name = convert_to_define_name(datatype_scalar);
	const char* upper = strupr(define_name);
	FILE* fp = fopen("comp_decl.h","a");
	fprintf(fp,"%s %s_params[MAX_NUM_%s_COMP_PARAMS];\n",datatype_scalar,define_name,upper);
	fprintf(fp,"const %s* %s_arrays[MAX_NUM_%s_COMP_ARRAYS];\n",datatype_scalar,define_name,upper);
	fclose(fp);

	fp = fopen("comp_loaded_decl.h","a");
	fprintf(fp,"bool %s_params[MAX_NUM_%s_COMP_PARAMS];\n",define_name,upper);
	fprintf(fp,"bool  %s_arrays[MAX_NUM_%s_COMP_ARRAYS];\n",define_name,upper);
	fclose(fp);

	//Based on naming these should not be here
	//TODO: move them to an appropriately named function
	fp = fopen("info_loaded_decl.h","a");
	fprintf(fp,"bool  %s_params[NUM_%s_PARAMS];\n",define_name,upper);
	fprintf(fp,"bool  %s_arrays[NUM_%s_ARRAYS];\n",define_name,upper);
	fclose(fp);


	fp = fopen("input_decl.h","a");
	fprintf(fp,"%s %s_params[NUM_%s_INPUT_PARAMS+1];\n",datatype_scalar,define_name,strupr(define_name));
	fclose(fp);

	fp = fopen("output_decl.h","a");
	fprintf(fp,"%s %s_outputs[NUM_%s_OUTPUTS+1];\n",datatype_scalar,define_name,strupr(define_name));
	fclose(fp);

}



void
gen_datatype_enums(FILE* fp, const char* datatype_scalar)
{
  char tmp[1000];
  sprintf(tmp,"%s*",datatype_scalar);
  const char* datatype_arr = intern(tmp);

  fprintf(fp, "typedef enum {\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,DCONST_STR))
      fprintf(fp, "  %s,\n", symbol_table[i].identifier);
  fprintf(fp, "  NUM_%s_PARAMS\n} %sParam;\n\n",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));


  fprintf(fp, "typedef enum {\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_arr && str_vec_contains(symbol_table[i].tqualifiers,DCONST_STR,GLOBAL_MEM_STR))
      fprintf(fp, "  %s,\n", symbol_table[i].identifier);
  fprintf(fp, "  NUM_%s_ARRAYS\n} %sArrayParam;\n\n",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));


  fprintf(fp, "typedef enum {\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,OUTPUT_STR))
      fprintf(fp, "  %s,\n", symbol_table[i].identifier);
  fprintf(fp, "  NUM_%s_OUTPUTS\n} %sOutputParam;\n\n",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));

  fprintf(fp, "typedef enum {\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,INPUT_STR))
      fprintf(fp, "  %s,\n", symbol_table[i].identifier);
  fprintf(fp, "  NUM_%s_INPUT_PARAMS\n} %sInputParam;\n\n",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));

  fprintf(fp, "typedef enum {\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_arr && str_vec_contains(symbol_table[i].tqualifiers,OUTPUT_STR))
      fprintf(fp, "  %s,\n", symbol_table[i].identifier);
  fprintf(fp, "  NUM_%s_OUTPUT_ARRAYS\n} %sArrayOutputParam;\n\n",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));

  fprintf(fp, "typedef enum {\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,RUN_CONST_STR))
      fprintf(fp, "  %s,\n", symbol_table[i].identifier);
  fprintf(fp, "  NUM_%s_COMP_PARAMS\n} %sCompParam;\n\n",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));


  fprintf(fp, "typedef enum {\n");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_arr && str_vec_contains(symbol_table[i].tqualifiers,RUN_CONST_STR))
      fprintf(fp, "  %s,\n", symbol_table[i].identifier);
  fprintf(fp, "  NUM_%s_COMP_ARRAYS\n} %sCompArrayParam;\n\n",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));

  int counter = 0;
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  {
     counter  += (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,CONST_STR));
  }
  fprintf(fp, "#define NUM_%s_CONSTS (%d)\n",strupr(convert_to_define_name(datatype_scalar)),counter);


  counter = 0;
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
     counter  += (symbol_table[i].tspecifier == datatype_arr&& str_vec_contains(symbol_table[i].tqualifiers,CONST_STR));
  fprintf(fp, "#define NUM_%s_ARR_CONSTS (%d)\n",strupr(convert_to_define_name(datatype_scalar)),counter);

  const char* uppr = strupr(convert_to_define_name(datatype_scalar));
  counter = 0;
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  {
     counter  += (symbol_table[i].tspecifier == datatype_scalar && symbol_table[i].type == NODE_VARIABLE_ID);
  }
  fprintf(fp,"#define MAX_NUM_%s_COMP_PARAMS (%d)\n",uppr,counter);
  counter = 0;
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
     counter  += (symbol_table[i].tspecifier == datatype_arr && symbol_table[i].type == NODE_VARIABLE_ID);

  fprintf(fp,"#define MAX_NUM_%s_COMP_ARRAYS (%d)\n",uppr,counter);
}
void
gen_param_names(FILE* fp, const char* datatype_scalar, const char* place_attribute)
{
  char tmp[1000];
  sprintf(tmp,"%s*",datatype_scalar);
  const char* datatype_arr = intern(tmp);

  fprintf(fp, "%s static const char* %sparam_names%s[] __attribute__((unused)) = {\n",place_attribute,convert_to_define_name(datatype_scalar),place_attribute);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,DCONST_STR))
      fprintf(fp, "  \"%s\",\n", symbol_table[i].identifier);
  fprintf(fp, "  \"padding\"\n};\n\n");

  fprintf(fp, "%s static const char* %s_output_names%s[] __attribute__((unused)) = {\n",place_attribute,convert_to_define_name(datatype_scalar),place_attribute);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,OUTPUT_STR))
      fprintf(fp, "  \"%s\",\n", symbol_table[i].identifier);
  fprintf(fp, "  \"padding\"\n};\n\n");

  fprintf(fp, "%s static const char* %s_array_names%s[] __attribute__((unused)) = {\n",place_attribute,convert_to_define_name(datatype_scalar),place_attribute);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_arr && (str_vec_contains(symbol_table[i].tqualifiers,DCONST_STR) ||str_vec_contains(symbol_table[i].tqualifiers,GLOBAL_MEM_STR)))
      fprintf(fp, "  \"%s\",\n", symbol_table[i].identifier);
  fprintf(fp, "  \"padding\"\n};\n\n");

  fprintf(fp, "%s static const char* %s_array_output_names%s[] __attribute__((unused)) = {\n",place_attribute,convert_to_define_name(datatype_scalar),place_attribute);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_arr && str_vec_contains(symbol_table[i].tqualifiers,OUTPUT_STR))
      fprintf(fp, "  \"%s\",\n", symbol_table[i].identifier);
  fprintf(fp, "  \"padding\"\n};\n\n");

  fprintf(fp, "%s static const char* %s_comp_param_names%s[] __attribute__((unused)) = {\n",place_attribute,convert_to_define_name(datatype_scalar),place_attribute);
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == datatype_scalar && str_vec_contains(symbol_table[i].tqualifiers,RUN_CONST_STR))
      fprintf(fp, "  \"%s\",\n", symbol_table[i].identifier);
  fprintf(fp, "  \"padding\"\n};\n\n");
}

static ASTNode*
create_primary_expression(const char* identifier)
{
	return astnode_create(NODE_PRIMARY_EXPRESSION,create_identifier_node(identifier),NULL);
}
//TP: the factors can be arbitrary expressions, e.g. 3*2+1, so each of them has to be in parentheses
ASTNode*
build_product_node(const node_vec elems)
{
	node_vec factors = VEC_INITIALIZER;
	for(size_t i = 0; i < elems.size; ++i)
	{
		ASTNode* factor = astnode_create(NODE_UNKNOWN,astnode_dup(elems.data[i],NULL),NULL);
		astnode_set_prefix("(",factor);
		astnode_set_postfix(")",factor);
		push_node(&factors,factor);
	}
	ASTNode* res = build_list_node(factors,MULT_STR);
	//TP: build_list_node duplicates the nodes
	for(size_t i = 0; i < factors.size; ++i) astnode_destroy((ASTNode*)factors.data[i]);
	free_node_vec(&factors);
	return res;
}

ASTNode*
get_index_node(const ASTNode* array_access_start, const node_vec var_dims)
{
    	node_vec array_accesses = VEC_INITIALIZER;
	get_array_access_nodes(array_access_start,&array_accesses);
	
    	if(array_accesses.size != var_dims.size)
    	        return NULL;
	node_vec new_accesses = VEC_INITIALIZER;
    	for(size_t j = 0; j < array_accesses.size; ++j)
	{
		ASTNode* prefix_node = astnode_create(NODE_UNKNOWN,NULL,NULL);
		push_node(&new_accesses,astnode_create(NODE_UNKNOWN,prefix_node,(ASTNode*)array_accesses.data[j]));
	}
    	for(size_t j = 0; j < array_accesses.size; ++j)
    	{
		ASTNode* node = (ASTNode*) new_accesses.data[j];
    		if(j)
    		{
			ASTNode* prefix_node = node->lhs;
    			astnode_sprintf(prefix_node,"%s","");
			astnode_set_prefix("+(",prefix_node);
			node_vec dim_nodes = VEC_INITIALIZER;
    			for(size_t k = 0; k < j; ++k)
				push_node(&dim_nodes,var_dims.data[k]);
			ASTNode* dims_node = build_product_node(dim_nodes);
			free_node_vec(&dim_nodes);
			prefix_node->lhs = dims_node;
			dims_node->parent = prefix_node;
			astnode_set_postfix(")*",prefix_node);
    		}
		astnode_set_prefix("(",node->rhs);
		astnode_set_postfix(")",node->rhs);
    	}
	ASTNode* res = build_list_node(new_accesses,"");
    	free_node_vec(&array_accesses);
    	free_node_vec(&new_accesses);
	return res;

}




void
gen_matrix_reads(ASTNode* node)
{
  TRAVERSE_PREAMBLE(gen_matrix_reads);
  if(!(node->type & NODE_ARRAY_ACCESS)) return;
  const char* base_type = get_expr_type(node->lhs);
  if(base_type != MATRIX_STR && base_type != TENSOR_STR) return;
  const char* lhs = combine_all_new(node->lhs);
  //TP: stupid hack!!
  if(lhs && strstr(lhs,".data")) return;
  if(node->lhs->postfix == intern("]"))
       astnode_sprintf_postfix(node->lhs,"].data");
  else
       astnode_sprintf_postfix(node->lhs,".data");
}

#define max(a,b) (a > b ? a : b)
#define min(a,b) (a < b ? a : b)
static int
count_nest(const ASTNode* node,const NodeType type)
{
	int lhs_res =  (node->lhs) ? count_nest(node->lhs,type) : 0;
	int rhs_res =  (node->rhs) ? count_nest(node->rhs,type) : 0;
	return max(lhs_res,rhs_res) + (node->type == type);
}
void
get_const_array_var_dims_recursive(const ASTNode* node, struct hashmap_s* cache)
{
	if(node->lhs)
		get_const_array_var_dims_recursive(node->lhs,cache);
	if(node->rhs)
		get_const_array_var_dims_recursive(node->rhs,cache);
	node_vec res = VEC_INITIALIZER;
	if(!(node->type & NODE_ASSIGN_LIST)) return;
	if(!has_qualifier(node,CONST_STR)) return;
	const ASTNode* tspec = get_node(NODE_TSPEC,node);
	if(!tspec) return;
	node_vec assignments = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < assignments.size; ++i)
	{
		const ASTNode* def = assignments.data[i];
        	const ASTNode* assignment = def->rhs;
		const char* def_name  = get_node_by_token(IDENTIFIER, def)->buffer;
		const ASTNode* array_initializer  = get_node(NODE_ARRAY_INITIALIZER, assignment);
		if(array_initializer)
		{
			const int num_of_elems = array_initializer ? count_num_of_nodes_in_list(array_initializer->lhs) : 0;
			push_node(&res,create_primary_expression(intern(itoa(num_of_elems))));
			const ASTNode* second_array_initializer = array_initializer->lhs ? get_node(NODE_ARRAY_INITIALIZER, array_initializer->lhs) : NULL;
			if(second_array_initializer)
			{
				const int num_of_elems_in_list = count_num_of_nodes_in_list(second_array_initializer->lhs);
				push_node(&res,create_primary_expression(intern(itoa(num_of_elems_in_list))));
			}
			node_vec* res_ptr = (node_vec*)malloc(sizeof(res));
			*res_ptr = res;
			hashmap_put(cache,def_name,strlen(def_name),(void*)res_ptr);
		}
	}
}
node_vec
get_const_array_var_dims(const char* name, const ASTNode* root)
{
	if(!const_array_var_dims_cache.populated)
	{
        	const unsigned initial_size = 2000;
        	hashmap_create(initial_size, &const_array_var_dims_cache.map);
		const_array_var_dims_cache.populated = true;
		get_const_array_var_dims_recursive(root,&const_array_var_dims_cache.map);
	}

	node_vec* cached_val = (node_vec*)hashmap_get(&const_array_var_dims_cache.map,name,strlen(name));
	if(cached_val) return *cached_val;

	node_vec dummy = VEC_INITIALIZER;
	return dummy;
}

const char*
get_internal_array_name(const Symbol* sym)
{
	const char* datatype_scalar = remove_substring_intern(sym->tspecifier,"*");
    	if(str_vec_contains(sym->tqualifiers,DEAD_STR,RUN_CONST_STR))
    	{
	    return sprintf_intern("AC_INTERNAL_run_const_%s_array_here",datatype_scalar);
	}
        if(str_vec_contains(sym->tqualifiers,CONST_STR)) return sym->identifier;
	return
	    sprintf_intern(
		    "AC_INTERNAL_%s_%s_arrays_%s",
        	    str_vec_contains(sym->tqualifiers,DCONST_STR) ? "d" : "gmem",
        	    convert_to_define_name(datatype_scalar), sym->identifier);
}

ASTNode*
create_struct_tspec(const char* datatype)
{
	ASTNode* struct_type = astnode_create(NODE_UNKNOWN,NULL,NULL); 
	astnode_set_buffer(datatype,struct_type);
	struct_type->token = STRUCT_TYPE;
	return astnode_create(NODE_TSPEC,struct_type,NULL);
}

static int
n_occurances(const char* str, const char test)
{
	int res = 0;
	int i = -1;
	while(str[++i] != '\0') res += str[i] == test;
	return res;
}
const char*
intern_and_free(char* tmp)
{
	const char* res = intern(tmp);
	free(tmp);
	return res;
}

const char*
get_array_elem_type(const char* arr_type_in)
{
	if(!strstr(arr_type_in,"AcArray")) return NULL;
	if(n_occurances(arr_type_in,'<') == 1)
	{
		char* arr_type = strdup(arr_type_in);
		int start = 0;
		while(arr_type[++start] != '<');
		int end = start;
		++start;
		while(arr_type[end] != ',' && arr_type[end] != ' ') ++end;
		arr_type[end] = '\0';
		char* tmp = malloc(sizeof(char)*1000);
		strcpy(tmp, &arr_type[start]);
		free(arr_type);
		return intern_and_free(tmp);
	}
	return intern(arr_type_in);
}
void
preprocess_array_reads_base(ASTNode* node, const ASTNode* root, const string_vec datatype_scalars, const string_vec datatypes, const bool gen_mem_accesses)
{
  if(node->type & (NODE_DEF_BASE | NODE_GLOBAL)) return;
  TRAVERSE_PREAMBLE_PARAMS(preprocess_array_reads_base,root,datatype_scalars,datatypes,gen_mem_accesses);
  if(node->type != NODE_ARRAY_ACCESS)
	  return;
  if(!node->lhs) return;
  if(get_parent_node(NODE_VARIABLE,node)) return;
  const ASTNode* identifier = get_node_by_token(IDENTIFIER,node->lhs);
  if(!identifier) return;
  const char* array_name = identifier->buffer;
  const char* datatype = get_expr_type((ASTNode*)identifier);
  const int index = str_vec_get_index(datatypes,datatype);
  if(index == -1 && datatype != REAL3_STR && datatype != REAL2_STR) return;
  const char* datatype_scalar = index != -1 ? datatype_scalars.data[index]
	  				    : datatype;
  const bool is_global = check_symbol(NODE_VARIABLE_ID,array_name,0,0);
  if((datatype_scalar == REAL3_STR || datatype_scalar == REAL2_STR)
			  && !is_global)
  {
	  const char* expr_type = get_expr_type(node->lhs);
	  if(expr_type == datatype_scalar)
	  {
		if(gen_mem_accesses)
		{
			//TP: on comment for now since causes seg fault for some reason
	    		//node = node->parent;
	    		//node->lhs = NULL;
	    		//node->rhs = NULL;
	    		//astnode_sprintf(node,"(AcReal){}");
			astnode_sprintf_prefix(node->lhs,"reinterpret_cast<AcReal*>(&");
			astnode_sprintf_postfix(node->lhs,")");
		}
		else
		{
			astnode_sprintf_prefix(node->lhs,"reinterpret_cast<AcReal*>(&");
			astnode_sprintf_postfix(node->lhs,")");
		}
	  }
  }
  if(datatype_scalar == REAL_STR && !is_global)
  {
          const char* expr_type = get_expr_type(node->lhs);
	  if(expr_type && strstr(expr_type,"AcArray"))
	  {
		expr_type = get_array_elem_type(expr_type);
	  }
          if(expr_type == datatype_scalar || expr_type == datatype)
          {
        	if(gen_mem_accesses)
        	{
			if(node->rhs)
			{
				//TP: on comment for now since causes seg fault for some reason
	    			//node = node->parent;
	    			//node->lhs = NULL;
	    			//node->rhs = NULL;
	    			//astnode_sprintf(node,"(AcReal){}");
			}
        	}
          }
  }
  const Symbol* sym = get_symbol(NODE_VARIABLE_ID,array_name,datatype);
  if(!sym)
       return;
  {
    
    if(get_parent_node(NODE_ARRAY_ACCESS,node)) return;
    node_vec var_dims =  get_array_var_dims(array_name, root);
    if(var_dims.size == 0) var_dims = get_const_array_var_dims(array_name, root);
    node_vec array_accesses = VEC_INITIALIZER;
    get_array_access_nodes(node,&array_accesses);
    const char* expr_type = get_expr_type(node);
    if(expr_type == REAL_STR && (var_dims.size == 2 || var_dims.size == 4) && var_dims.size == array_accesses.size+1 && !strcmp(combine_all_new(var_dims.data[var_dims.size-1]),"3"))
    {
	    node_vec nodes = VEC_INITIALIZER;
	    const size_t n_initializer = 3;
	    for(size_t i = 0; i < n_initializer; ++i)
	    {
		ASTNode* indexing = astnode_create(NODE_UNKNOWN,NULL,NULL);
		astnode_sprintf(indexing,"%zu",i);
		ASTNode* new_node = astnode_create(NODE_ARRAY_ACCESS,astnode_dup(array_accesses.data[var_dims.size-2]->parent,NULL),indexing);
		astnode_set_infix("[",new_node);
		astnode_set_postfix("]",new_node);
	    	push_node(&nodes,new_node);
	    }

	    ASTNode* expression_list = build_list_node(nodes,",");
	    ASTNode* initializer = astnode_create(NODE_STRUCT_INITIALIZER, expression_list,NULL); 
	    astnode_set_prefix("{",initializer);
	    astnode_set_postfix("}",initializer);
	    free_node_vec(&nodes);


	    ASTNode* tspec = create_struct_tspec(REAL3_STR);
	    ASTNode* res = astnode_create(NODE_UNKNOWN,tspec,initializer);
	    astnode_set_prefix("(",res);
	    astnode_set_infix(")",res);
	    res->token     = CAST;
	    res->lhs->type ^= NODE_TSPEC;
	    replace_node(node,res);
    }
  }
}

void
preprocess_array_reads(ASTNode* node, const ASTNode* root, const string_vec datatypes_scalar, const bool gen_mem_accesses)
{
  	string_vec datatypes = VEC_INITIALIZER;
  	for(size_t i = 0; i < datatypes_scalar.size; ++i)
  	        push(&datatypes,sprintf_intern("%s*",datatypes_scalar.data[i]));
  	preprocess_array_reads_base(node,root,datatypes_scalar,datatypes,gen_mem_accesses);
  	free_str_vec(&datatypes);
}
void
gen_array_reads_base(ASTNode* node, const ASTNode* root, const string_vec datatype_scalars, const string_vec datatypes)
{
  if(node->type & (NODE_DEF_BASE | NODE_GLOBAL)) return;
  TRAVERSE_PREAMBLE_PARAMS(gen_array_reads_base,root,datatype_scalars,datatypes);
  if(node->type != NODE_ARRAY_ACCESS)
	  return;
  if(!node->lhs) return;
  if(get_parent_node(NODE_VARIABLE,node)) return;
  const ASTNode* identifier = get_node_by_token(IDENTIFIER,node->lhs);
  if(!identifier) return;
  const bool is_input = identifier->type & NODE_INPUT;
  const char* datatype = get_expr_type((ASTNode*)identifier);
  const char* array_name = identifier->buffer;
  const int index = str_vec_get_index(datatypes,datatype);
  if(index == -1) return;
  const char* datatype_scalar = datatype_scalars.data[index];
  const Symbol* sym = get_symbol(NODE_VARIABLE_ID,array_name,NULL);
  if(!sym)
       return;

  {
    
    if(get_parent_node(NODE_ARRAY_ACCESS,node)) return;
    //TP: replace dead arr accesses with default initializer values
    //TP: Might not be needed after we have a conditional removal but for now need to care of dead reads to keep compiling the code
    if(str_vec_contains(sym->tqualifiers,DEAD_STR,RUN_CONST_STR))
    {
	    node = node->parent;
	    node->lhs = NULL;
	    node->rhs = NULL;
	    astnode_sprintf(node,"(%s){}",datatype_scalar);
	    return;
    }
    node_vec var_dims =  get_array_var_dims(array_name, root);
    if(var_dims.size == 0) var_dims = get_const_array_var_dims(array_name, root);
	
    ASTNode* elem_index         = get_index_node(node,var_dims);
    if(!elem_index)
    {
          //TP: 1d reads don't need further posprocessing so allow them even for multidimensional arrays
          node_vec array_accesses = VEC_INITIALIZER;
          get_array_access_nodes(node,&array_accesses);
          if(array_accesses.size == 1)
          {
                  free_node_vec(&array_accesses);
                  return;
          }
	  fatal("Incorrect array access: %s,%ld\n",combine_all_new(node),var_dims.size);
    }
    ASTNode* base = node;
    base->lhs=NULL;
    base->rhs=NULL;
    base->prefix=NULL;
    base->postfix=NULL;
    base->infix=NULL;

    const bool check_access_bounds = datatype_scalar == REAL_STR && ACC_ARRAY_BOUND_CHECKS && !is_left_child(NODE_ASSIGNMENT,node) && !is_input;

    ASTNode* identifier_node = create_primary_expression(get_internal_array_name(sym));
    identifier_node->parent = base;
    ASTNode* pointer_access = astnode_create(NODE_UNKNOWN,NULL,NULL);
    ASTNode* elem_access_offset = astnode_create(NODE_UNKNOWN,NULL,NULL);
    ASTNode* elem_access        = astnode_create(NODE_UNKNOWN,elem_access_offset,elem_index); 
    astnode_set_prefix("[",elem_access);
    astnode_set_postfix("]",elem_access);
    if(check_access_bounds) elem_access = NULL;
    ASTNode* access_node        = astnode_create(NODE_UNKNOWN,pointer_access,elem_access);
    if(check_access_bounds)
    {

    	base->lhs =  identifier_node;
	ASTNode* a = build_product_node(var_dims);
	ASTNode* b = astnode_create(NODE_UNKNOWN,astnode_dup(elem_index,NULL), astnode_dup(create_primary_expression(sym->identifier),NULL));
	astnode_sprintf_prefix(a,",");
	astnode_sprintf_prefix(b,",");
	astnode_sprintf_infix(b,",");
        if(str_vec_contains(sym->tqualifiers,DCONST_STR,CONST_STR))
	{
		 astnode_sprintf_prefix(b->rhs,"\"");
		 astnode_sprintf_infix(b->rhs,"\"");
	}
	ASTNode* c = astnode_create(NODE_UNKNOWN,a,b);
	base->rhs = astnode_create(NODE_UNKNOWN,astnode_dup(access_node,NULL),c);
    }
    else
    {
    	base->lhs =  identifier_node;
    	base->rhs = access_node;
    }
    access_node ->parent = base;

    
    if(str_vec_contains(sym->tqualifiers,DCONST_STR,CONST_STR))
    {
		if(check_access_bounds)
		{
			{
				astnode_sprintf_prefix(base,"safe_access(");
				astnode_sprintf_postfix(base,")");
			}
		}
    }
    else if(str_vec_contains(sym->tqualifiers,GLOBAL_MEM_STR))
    {
	if(is_left_child(NODE_ASSIGNMENT,node))
	{
		const ASTNode* func = get_parent_node(NODE_FUNCTION,node);
		const ASTNode* func_id = func ? get_node_by_token(IDENTIFIER,func->lhs) : NULL;
		if(func_id)
		{
			push(&gmem_write_funcs,intern(func_id->buffer));
			push(&gmem_write_arrays,intern(sym->identifier));
		}
	}
    	if(!str_vec_contains(sym->tqualifiers,DYNAMIC_STR) && !is_left_child(NODE_ASSIGNMENT,node))
	{
		if(check_access_bounds)
		{
			{
				astnode_sprintf_prefix(base,"safe_access(");
				astnode_sprintf_postfix(base,")");
			}
		}
		else
		{
			//TP: on cuda bool -> __nv_bool and there is no __ldg for __nv_bool for some reason
			{
				astnode_sprintf_prefix(base,"%s",
					 is_primitive_datatype(datatype_scalar) && datatype_scalar != BOOL_STR ? "AC_READ_ONLY_LOAD(": ""
			       	);
			}
			if(is_primitive_datatype(datatype_scalar) && datatype_scalar != BOOL_STR)
				astnode_set_postfix(")",base);
		}

	}
    }
    else
    {
	    fprintf(stderr,"Fatal error: no case for array read: %s\n",combine_all_new(node));
	    exit(EXIT_FAILURE);
    }
  }
}
void
gen_array_reads(ASTNode* node, const ASTNode* root, const string_vec datatypes_scalar)
{
  string_vec datatypes = VEC_INITIALIZER;
  for(size_t i = 0; i < datatypes_scalar.size; ++i)
	  push(&datatypes,sprintf_intern("%s*",datatypes_scalar.data[i]));
  gen_array_reads_base(node,root,datatypes_scalar,datatypes);
  free_str_vec(&datatypes);
}


bool
is_user_enum_option(const char* identifier)
{
	for(size_t i = 0; i < e_info.names.size; ++i)
		if(str_vec_contains(e_info.options[i],identifier)) return true;
	return false;

}
const char*
get_enum(const char* option)
{
	for(size_t i = 0; i < e_info.names.size; ++i)
		if(str_vec_contains(e_info.options[i],option)) return e_info.names.data[i];
	return false;
}

bool 
is_boundary_param(const char* param)
{
   return (is_user_enum_option(param) && get_enum(param) == intern("AcBoundary"));
}

void
read_user_enums_recursive(const ASTNode* node,string_vec* user_enums, string_vec* user_enum_options, string_vec* user_enum_values)
{
	if(node->type & NODE_FUNCTION) return;
	if(node->type == NODE_ENUM_DEF)
	{
		const int enum_index = push(user_enums,node->lhs->buffer);
		node_vec nodes = get_nodes_in_list(node->rhs);
		for(size_t i = 0; i < nodes.size; ++i)
		{
			const ASTNode* id = get_node_by_token(IDENTIFIER,nodes.data[i]);
			if(id == NULL)
			{
				fatal("Weird option: %s in enum: %s!\n"
						,combine_all_new(nodes.data[i])
						,node->lhs->buffer
						);
			}
			const char* name = id->buffer;
			const ASTNode* assignment = get_node(NODE_ASSIGNMENT,nodes.data[i]);
			push(&user_enum_options[enum_index],name);
			const char* value = assignment ? intern(combine_all_new(assignment->rhs)) : NULL;
			push(&user_enum_values[enum_index],value);
		}
		free_node_vec(&nodes);
	}
	if(node->lhs)
		read_user_enums_recursive(node->lhs,user_enums,user_enum_options,user_enum_values);
	if(node->rhs)
		read_user_enums_recursive(node->rhs,user_enums,user_enum_options,user_enum_values);
}

user_enums_info
read_user_enums(const ASTNode* node)
{
        string_vec user_enum_options[100] = { [0 ... 100-1] = VEC_INITIALIZER};
        string_vec user_enum_values[100] = { [0 ... 100-1] = VEC_INITIALIZER};
	string_vec user_enums = VEC_INITIALIZER;
	read_user_enums_recursive(node,&user_enums,user_enum_options,user_enum_values);
	user_enums_info res;
	res.names = user_enums;
	memcpy(&res.options,&user_enum_options,sizeof(string_vec)*100);
	memcpy(&res.values,&user_enum_values,sizeof(string_vec)*100);
	return res;
}

structs_info 
get_structs_info()
{
	string_vec* names   = malloc(sizeof(string_vec)*100);
	string_vec* types   = malloc(sizeof(string_vec)*100);
	string_vec* dims    = malloc(sizeof(string_vec)*100);
	string_vec  structs = VEC_INITIALIZER;
	for(int i = 0; i < 100; ++i)
	{
		string_vec tmp = VEC_INITIALIZER;
		names[i] = tmp;
		types[i] = tmp;
		dims[i]  = tmp;
	}
	structs_info res = {.user_structs = structs, .user_struct_field_names = names, .user_struct_field_types = types, .user_struct_field_dims = dims};
	return res;
}
static inline void
process_declaration(const ASTNode* field,int struct_index,structs_info* params)
{
	if(!get_node(NODE_TSPEC,field))
	{
		fatal("Was not able to get the type of the struct member: %s\n",combine_all_new(field));
	}
	push(&(params->user_struct_field_types[struct_index]), get_node(NODE_TSPEC,field)->lhs->buffer);
	push(&(params->user_struct_field_names[struct_index]), get_node_by_token(IDENTIFIER,field->rhs)->buffer);
	//TP: fixed size array members, e.g. long long words[N]. The dimensions are emitted as is to the C struct
	//    so they have to be compile-time constants of the generated headers (e.g. NUM_FIELDS)
	const ASTNode* array_access = get_node(NODE_ARRAY_ACCESS,field->rhs);
	const char* dims = "";
	if(array_access)
	{
		const char* declarator = combine_all_new(array_access);
		dims = strchr(declarator,'[');
		if(!dims) fatal("Was not able to get the array dimensions of the struct member: %s\n",declarator);
		if(strchr(dims+1,'[')) fatal("Only one-dimensional arrays are supported as struct members: %s\n",declarator);
	}
	push(&(params->user_struct_field_dims[struct_index]), intern(dims));
}
void
read_user_structs_recursive(const ASTNode* node, structs_info* params)
{
	if(node->type & NODE_FUNCTION) return;
	TRAVERSE_PREAMBLE_PARAMS(read_user_structs_recursive,params);
	if(node->type != NODE_STRUCT_DEF)
		return;
	const char* struct_name = get_node_by_token(IDENTIFIER,node)->buffer;
	const int struct_index = push(&(params->user_structs),struct_name);
	node_vec field_nodes = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < field_nodes.size; ++i)
		process_declaration(field_nodes.data[i], struct_index,params);
	free_node_vec(&field_nodes);
}
structs_info
read_user_structs(const ASTNode* root)
{
	structs_info res = get_structs_info();
	read_user_structs_recursive(root, &res);
	return res;
}
void
mark_as_input(ASTNode* kernel_root, const ASTNode* param)
{
	const char* param_name = param->rhs->buffer;
	add_node_type(NODE_INPUT, kernel_root,param_name);
}

void
mark_kernel_inputs(const ASTNode* node)
{
	TRAVERSE_PREAMBLE(mark_kernel_inputs);
	if(!(node->type & NODE_KFUNCTION))
		return;
	if(!node->rhs->lhs)
		return;
        ASTNode* param_list_head = node->rhs->lhs;
	node_vec params = get_nodes_in_list(param_list_head);
        ASTNode* compound_statement = node->rhs->rhs;
	for(size_t i = 0; i < params.size; ++i)
		mark_as_input(compound_statement,params.data[i]);
	free_node_vec(&params);
}

typedef struct
{
	string_vec types;
	node_vec expr_nodes;
} func_params_info;

#define FUNC_PARAMS_INITIALIZER {.types = VEC_INITIALIZER, .expr_nodes = VEC_INITIALIZER}
void
free_func_params_info(func_params_info* info)
{
	free_str_vec(&info -> types);
	free_node_vec(&info -> expr_nodes);
}

bool
is_returning_function(const ASTNode* node, const char* func)
{
	bool res = false;
	if(node->lhs) 
	{
		res = is_returning_function(node->lhs,func);
	}
	if(node->rhs) 
	{
		res = is_returning_function(node->rhs,func);
	}
	if(!(node->type & NODE_FUNCTION)) return res;
	{

		const ASTNode* fn_identifier = get_node_by_token(IDENTIFIER,node);
		if(!fn_identifier || !fn_identifier->buffer) return res;
		if(fn_identifier->buffer != func) return res;
		return get_node_by_token(RETURN,node) != NULL;
	}
}

void
get_function_params_info_recursive(const ASTNode* node, const char* func_name, func_params_info* dst)
{
	//TP: speed optim to end recursion if the params are already found
	if(dst->types.size > 0) return;
	if(dst->types.size || node->type & (NODE_DEF | NODE_GLOBAL)) return;
	//TP: speed optim no need to traverse into the function itself
	if(!(node->type & NODE_FUNCTION))
	{
		if(node->lhs) get_function_params_info_recursive(node->lhs,func_name,dst);
		if(dst->types.size > 0) return;
		if(node->rhs) 
		{
			if(node->token != PROGRAM || node->rhs->type & NODE_FUNCTION)
				get_function_params_info_recursive(node->rhs,func_name,dst);
		}
		if(dst->types.size > 0) return;
	}
	if(!(node->type & NODE_FUNCTION))
		return;
        const ASTNode* fn_identifier = get_node_by_token(IDENTIFIER,node);
	if(!fn_identifier)
		return;
	if(fn_identifier->buffer != func_name)
		return;
        ASTNode* param_list_head = node->rhs->lhs;
	if(!param_list_head) return;
	//Wrote get nodes_in_list in full to speedup this func
	const ASTNode* head = node->rhs->lhs;
	const int num_of_nodes = count_num_of_nodes_in_list(head);
	int counter = num_of_nodes;
	while(--counter)
		head = head -> lhs;
	{
	  	const ASTNode* param = head->lhs;
		const ASTNode* tspec = get_node(NODE_TSPEC,param->lhs);
	  	push(&dst->types,(tspec) ? tspec->lhs->buffer : NULL);
	  	push_node(&dst->expr_nodes,param->rhs);
	}
	counter = num_of_nodes;
	while(--counter)
	{
		head = head->parent;
		{
		  	const ASTNode* param = head->rhs;
			const ASTNode* tspec = get_node(NODE_TSPEC,param->lhs);
		  	push(&dst->types,(tspec) ? tspec->lhs->buffer : NULL);
		  	push_node(&dst->expr_nodes,param->rhs);
		}
	}
}
func_params_info
copy_func_params_info(const func_params_info src)
{
	func_params_info res = FUNC_PARAMS_INITIALIZER;
	for(size_t i = 0; i < src.types.size; ++i)       push(&res.types,src.types.data[i]);
	for(size_t i = 0; i < src.expr_nodes.size; ++i)  push_node(&res.expr_nodes,src.expr_nodes.data[i]);
	return res;
}

func_params_info
get_function_params_info(const ASTNode* node, const char* func_name)
{
	if(!function_params_info_cache.populated)
	{
        	const unsigned initial_size = 2000;
        	hashmap_create(initial_size, &function_params_info_cache.map);
		function_params_info_cache.populated = true;
	}
	const bool duplicate_func = str_vec_contains(duplicate_dfuncs.names,func_name);
	if(!duplicate_func)
	{
  		func_params_info* info = (func_params_info*)hashmap_get(&function_params_info_cache.map, func_name, strlen(func_name));
		if(info)
		{
			return *info;
		}
	}
	//TP: optimization that we don't need to free and realloc data constantly
	func_params_info res = FUNC_PARAMS_INITIALIZER;
	get_function_params_info_recursive(node,func_name,&res);
	if(!duplicate_func) 
	{
		func_params_info* res_ptr = (func_params_info*)malloc(sizeof(res));
		*res_ptr = res;
		hashmap_put(&function_params_info_cache.map, func_name, strlen(func_name),(void*)res_ptr);
	}
	return res;
}

void
remove_suffix(char *str, const char* suffix_match) {
    char *optimizedPos = strstr(str, suffix_match);
    if (optimizedPos != NULL) {
        *optimizedPos = '\0'; // Replace suffix_match with null character
    }
}

static func_params_info kernel_params_info[MAX_FUNCS];

void
gen_kernel_params_info(const ASTNode* root)
{
  memset(kernel_params_info,0,sizeof(kernel_params_info));
  int kernel_index = 0;
  for(size_t sym = 0; sym< num_symbols[0]; ++sym)
  {
  	if(symbol_table[sym].tspecifier != KERNEL_STR) continue;
  	kernel_params_info[kernel_index] = get_function_params_info(root,symbol_table[sym].identifier);
  	kernel_index++;
  }
}

#define NUM_ALWAYS_PRODUCED (5)

static size_t
count_symbols(const char* type)
{
	size_t res = 0;
  	for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    		if(symbol_table[i].tspecifier == type)
      			++res;
	return res;
}
static size_t
count_symbols_type(const NodeType type)
{
	size_t res = 0;
  	for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    		if(symbol_table[i].type & type)
      			++res;
	return res;
}
static size_t
count_profiles()
{

  string_vec prof_types = get_prof_types();
  size_t res = 0;
  for(size_t i = 0; i < prof_types.size; ++i)
	  res += count_symbols(prof_types.data[i]);
  return res;
}

//TP: a profile is dead if its existence does not have any observable effect on the DSL computation:
//    no kernel reads it, reduces to it, writes to it or calls stencils on it.
//    The same rules as for fields (see add_symbol): utility kernels do not count, their accesses to dead profiles are ignored
//    (see the profile accessors in stencilgen.c). original_index is the index of the profile in declaration order,
//    which is the order of the analysis results.
static bool
analysis_finds_profile_dead(const size_t original_index)
{
	if(!has_optimization_info() || !OPTIMIZE_FIELDS) return false;
	if(!written_profiles || !profile_has_stencil_op) return false;
	for(size_t k = 0; k < num_kernels; ++k)
	{
		if(skip_kernel_in_analysis[k]) continue;
		const size_t i = original_index + num_profiles*k;
		if(read_profiles[i] || reduced_profiles[i] || written_profiles[i] || profile_has_stencil_op[i]) return false;
	}
	return true;
}
//TP: like for fields the deadness is recorded as the dead type qualifier of the profile (in add_symbol)
static bool
profile_is_dead(const size_t original_index)
{
	if(!has_optimization_info()) return false;
	size_t profile_index = 0;
	for (size_t i = 0; i < num_symbols[0]; ++i)
	{
		if(!symbol_table[i].tspecifier || !strstr(symbol_table[i].tspecifier,"Profile<")) continue;
		if(profile_index++ == original_index) return str_vec_contains(symbol_table[i].tqualifiers,DEAD_STR);
	}
	return false;
}

//TP: the symbol table indexes of the profiles in declaration order
static int_vec
get_profile_symbols()
{
	string_vec prof_types = get_prof_types();
	int_vec res = VEC_INITIALIZER;
	for (size_t i = 0; i < num_symbols[0]; ++i)
		if(str_vec_contains(prof_types,symbol_table[i].tspecifier)) push_int(&res,i);
	free_str_vec(&prof_types);
	return res;
}

//TP: the Profile enum order as declaration-order indexes: the alive profiles followed by the dead ones (same as for fields).
//    This way 0:NUM_PROFILES loops over the alive profiles and the dead ones need no storage.
static int_vec
get_profile_order()
{
	const int_vec symbols = get_profile_symbols();
	int_vec res = VEC_INITIALIZER;
	for(size_t i = 0; i < symbols.size; ++i) if(!profile_is_dead(i)) push_int(&res,i);
	for(size_t i = 0; i < symbols.size; ++i) if(profile_is_dead(i))  push_int(&res,i);
	int_vec tmp = symbols;
	free_int_vec(&tmp);
	return res;
}
static size_t
count_alive_profiles()
{
	size_t res = 0;
	for(size_t i = 0; i < count_profiles(); ++i) res += !profile_is_dead(i);
	return res;
}

const char*
remove_suffix_intern(const char* src, const char* suffix)
{
	char* tmp = strdup(src);
	remove_suffix(tmp,suffix);
	const char* res = intern(tmp);
	free(tmp);
	return res;
}
void
gen_kernel_structs(ASTNode* root)
{

  	num_kernels = count_symbols(KERNEL_STR);
  	gen_kernel_params_info(root);
	string_vec names = VEC_INITIALIZER;
  	for(size_t sym = 0; sym< num_symbols[0]; ++sym)
  	{
  		if(symbol_table[sym].tspecifier != KERNEL_STR) continue;
		push(&names,symbol_table[sym].identifier);
  	}
	string_vec unique_input_types[num_kernels];
	const func_params_info* infos = kernel_params_info;
	int num_unique_input_types = 0;
	memset(unique_input_types,0,sizeof(string_vec)*num_kernels);
	for(size_t k = 0; k < num_kernels; ++k)
	{
		string_vec types = infos[k].types;
		if(types.size == 0) continue;
		if(!str_vec_in(unique_input_types,num_unique_input_types,types))
		{
			unique_input_types[num_unique_input_types] = types;
			++num_unique_input_types;
		}
	}
	{
		FILE* fp = fopen("load_ac_kernel_params.h","w");
		for(int i = 0; i < num_unique_input_types; ++i)
		{
			fprintf(fp,"AcResult acLoadKernelParams(acKernelInputParams& params, const AcKernel kernel,");
			const string_vec types = unique_input_types[i];
			for(size_t j = 0; j < types.size; ++j)
				fprintf(fp,"%s p_%ld%s",types.data[j],j,(j < types.size-1) ? "," : "");
			fprintf(fp,"){\n");
			for(size_t k = 0; k < num_kernels; ++k)
			{
				const func_params_info info = infos[k];
				const char* name = names.data[k];
				if(!str_vec_eq(infos[k].types,types)) continue;
				fprintf(fp,"if(kernel == %s){ \n",name);
				for(size_t j = 0; j < types.size; ++j)
				{
					fprintf(fp,"params.%s.%s = p_%ld;\n",
							remove_suffix_intern(name,"___optimized_"),combine_all_new(info.expr_nodes.data[j]),j
							);
				}
				fprintf(fp,"return AC_SUCCESS;}\n");
			}
			fprintf(fp,"return AC_FAILURE;}\n");
		}
		//TP: you have to generate some load types always since the library assumes they exist
		string_vec always_produced_load_types[NUM_ALWAYS_PRODUCED];
		memset(always_produced_load_types,0,sizeof(string_vec)*NUM_ALWAYS_PRODUCED);
		push(&always_produced_load_types[0],FIELD_STR);
		push(&always_produced_load_types[0],REAL_PTR_STR);

		push(&always_produced_load_types[1],FIELD3_STR);
		push(&always_produced_load_types[1],REAL_PTR_STR);

		push(&always_produced_load_types[2],FIELD4_STR);
		push(&always_produced_load_types[2],REAL_PTR_STR);

		push(&always_produced_load_types[3],FIELD_STR);

		push(&always_produced_load_types[4],FIELD_STR);
		push(&always_produced_load_types[4],REAL_STR);
		for(size_t i = 0; i < NUM_ALWAYS_PRODUCED; ++i)
		{
			string_vec types = always_produced_load_types[i];
			if(str_vec_in(unique_input_types,num_unique_input_types,types)) continue;
			fprintf(fp,"AcResult acLoadKernelParams(acKernelInputParams&, const AcKernel,");
			for(size_t j = 0; j < types.size; ++j)
				fprintf(fp,"%s %s",types.data[j],(j < types.size-1) ? "," : "");
			fprintf(fp,"){return AC_FAILURE;}\n");
		}
		fclose(fp);
		fp = fopen("load_ac_kernel_params_def.h","w");
		for(int i = 0; i < num_unique_input_types; ++i)
		{
			fprintf(fp,"AcResult acLoadKernelParams(acKernelInputParams& params, const AcKernel kernel,");
			const string_vec types = unique_input_types[i];
			for(size_t j = 0; j < types.size; ++j)
				fprintf(fp,"%s p_%ld%s",types.data[j],j,(j < types.size-1) ? "," : "");
			fprintf(fp,");");
		}
		for(size_t i = 0; i < NUM_ALWAYS_PRODUCED; ++i)
		{
			string_vec types = always_produced_load_types[i];
			if(str_vec_in(unique_input_types,num_unique_input_types,types)) continue;
			fprintf(fp,"AcResult acLoadKernelParams(acKernelInputParams&, const AcKernel,");
			for(size_t j = 0; j < types.size; ++j)
				fprintf(fp,"%s %s",types.data[j],(j < types.size-1) ? "," : "");
			fprintf(fp,");\n");
			free_str_vec(&types);
		}
		fclose(fp);
	}
	for(size_t k = 0; k < num_kernels; ++k)
	{
		func_params_info info = infos[k];
		const char* name = names.data[k];
		{
			FILE* fp = fopen("user_input_typedefs.h","a");
			fprintf(fp,"\ntypedef struct %sInputParams {", name);
			for(size_t i = 0; i < info.types.size; ++i)
				fprintf(fp,"%s %s;",info.types.data[i],combine_all_new(info.expr_nodes.data[i]));
			fprintf(fp,"} %sInputParams;\n",name);
			fclose(fp);
		}

		{
			//FILE* fp = fopen("safe_vtxbuf_input_params.h","a");
			//fprintf(fp,"if(kernel == %s){ \n",name);
			//for(size_t i = 0; i < info.types.size; ++i)
			//{
			//	const char* param_name = info.expr.data[i];
			//	const char* param_type = info.types.data[i];
			//	if(strstr(param_type,"*"))
			//	{
			//		if(param_type == REAL_PTR_STR)
			//		{
			//			fprintf(fp,"vba.on_device.kernel_input_params.%s.%s = vba.on_device.out[0];\n",name,param_name);
			//		}
			//	}
			//}
			//fprintf(fp,"}\n");
			//fclose(fp);
		}
	}
	{
		FILE* fp = fopen("kernel_input_param_str.h","w");
		fprintf(fp,"const static char* kernel_input_param_strs[] = {");
		for(size_t k = 0; k < num_kernels; ++k)
		{
			fprintf(fp,"\"");
			const string_vec types = infos[k].types;
			for(size_t i = 0; i < types.size; ++i)
				fprintf(fp,"%s%s",types.data[i],i < types.size -1 ? "," : "");
			fprintf(fp,"\",");
		}
		fprintf(fp,"};\n");
		fclose(fp);
	}
	{
		FILE* stream = fopen("user_input_typedefs.h","a");
		fprintf(stream,"\ntypedef union acKernelInputParams {\n\n");
		for(size_t k = 0; k < num_kernels; ++k)
		{
			const char* name = names.data[k];
			fprintf(stream,"%sInputParams %s;\n", name,name);
		}
		fprintf(stream,"} acKernelInputParams;\n\n");
		fclose(stream);
	}

	free_str_vec(&names);
}


static void
create_comp_op(const structs_info info, const int i, FILE* fp)
{
		const char* struct_name = info.user_structs.data[i];
		fprintf(fp,"static HOST_DEVICE_INLINE bool\n"
			   "operator==(const %s& a, const %s& b)\n"
			   "{\n"
			   "return\n"
			,struct_name,struct_name);
		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\ta.%s == b.%s %s\n",info.user_struct_field_names[i].data[j],info.user_struct_field_names[i].data[j], j < info.user_struct_field_names[i].size-1 ? "&&" : "");
		fprintf(fp,";}\n");

		fprintf(fp,"static HOST_DEVICE_INLINE bool\n"
			   "operator!=(const %s& a, const %s& b)\n"
			   "{\n"
			   "return\n"
			,struct_name,struct_name);
		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\ta.%s != b.%s %s\n",info.user_struct_field_names[i].data[j],info.user_struct_field_names[i].data[j], j < info.user_struct_field_names[i].size-1 ? "||" : "");
		fprintf(fp,";}\n");
}

static void
create_binary_op(const structs_info info, const int i, const char* op, FILE* fp)
{
		const char* struct_name = info.user_structs.data[i];
		fprintf(fp,"static HOST_DEVICE_INLINE %s\n"
			   "operator%s(const %s& a, const %s& b)\n"
			   "{\n"
			   "\treturn (%s){\n"
			,struct_name,op,struct_name,struct_name,struct_name);
		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\t\ta.%s %s b.%s,\n",info.user_struct_field_names[i].data[j],op,info.user_struct_field_names[i].data[j]);
		fprintf(fp,"\t};\n}\n");

		fprintf(fp,"static HOST_DEVICE_INLINE void\n"
			   "operator%s=(%s& a, const %s& b)\n"
			   "{\n"
			,op,struct_name,struct_name);
		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\ta.%s %s= b.%s;\n",info.user_struct_field_names[i].data[j],op,info.user_struct_field_names[i].data[j]);
		fprintf(fp,"\n}\n");
}

static void
create_broadcast_op(const structs_info info, const int i, const char* op, FILE* fp)
{
		const char* struct_name = info.user_structs.data[i];
		fprintf(fp,"static HOST_DEVICE_INLINE %s\n"
			   "operator%s(const %s& a, const %s& b)\n"
			   "{\n"
			   "\treturn (%s){\n"
			,struct_name,op,struct_name,REAL_STR,struct_name);
		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\t\ta.%s %s b,\n",info.user_struct_field_names[i].data[j],op);
		fprintf(fp,"\t};\n}\n");


		fprintf(fp,"static HOST_DEVICE_INLINE %s\n"
			   "operator%s(const %s& a, const %s& b)\n"
			   "{\n"
			   "\treturn (%s){\n"
			,struct_name,op,REAL_STR,struct_name,struct_name);

		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\t\ta %s b.%s,\n",op,info.user_struct_field_names[i].data[j]);
		fprintf(fp,"\t};\n}\n");

		fprintf(fp,"static HOST_DEVICE_INLINE void\n"
			   "operator%s=(%s& a, const %s& b)\n"
			   "{\n"
			,op,struct_name,REAL_STR);
		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\ta.%s %s= b;\n",info.user_struct_field_names[i].data[j],op);
		fprintf(fp,"\n}\n");
}
static void
create_unary_op(const structs_info info, const int i, const char* op, FILE* fp)
{
		const char* struct_name = info.user_structs.data[i];
		fprintf(fp,"static HOST_DEVICE_INLINE %s\n"
			   "operator%s(const %s& a)\n"
			   "{\n"
			   "\treturn (%s){\n"
			,struct_name,op,struct_name,struct_name);
		for(size_t j = 0; j < info.user_struct_field_names[i].size; ++j)
			fprintf(fp,"\t\t%sa.%s,\n",op,info.user_struct_field_names[i].data[j]);
		fprintf(fp,"\t};\n}\n");
}
static void
create_comp_ops(FILE* fp, const string_vec elems, const size_t index, const char* op)
{
	if(index == elems.size) return;
	if(index < elems.size-1) fprintf(fp,"__ac__%s(a.%s,",op,elems.data[index]);
	else fprintf(fp,"a.%s",elems.data[index]);
	create_comp_ops(fp,elems,index+1,op);
	if(index < elems.size-1) fprintf(fp,")");
}

static void
create_comp_operator(const structs_info info, const int i, const char* op, FILE* fp)
{
		if(info.user_struct_field_names[i].size < 2) return;
		const char* struct_name = info.user_structs.data[i];
		fprintf(fp,"static HOST_DEVICE_INLINE %s\n"
			   "%s(const %s& a)\n"
			   "{\n"
			,info.user_struct_field_types[i].data[0],op,struct_name);
		fprintf(fp,"return ");
		create_comp_ops(fp,info.user_struct_field_names[i],0,op);
		fprintf(fp,";\n}\n");
}

void
gen_user_enums()
{
  user_enums_info enum_info = e_info;
  for (size_t i = 0; i < enum_info.names.size; ++i)
  {
	  fprintf_filename("user_typedefs.h","%s {\n","typedef enum");
	  for(size_t j = 0; j < enum_info.options[i].size; ++j)
	  {
		  const char* separator = (j < enum_info.options[i].size - 1) ? ",\n" : "";
		  fprintf_filename("user_typedefs.h","%s",enum_info.options[i].data[j]);
		  if(enum_info.values[i].data[j])
		  {
		  	fprintf_filename("user_typedefs.h"," = %s",enum_info.values[i].data[j]);
		  }
		  fprintf_filename("user_typedefs.h","%s",separator);
	  }
	  fprintf_filename("user_typedefs.h","} %s;\n",enum_info.names.data[i]);

	  fprintf_filename("to_str_funcs.h","std::string to_str(const %s value)\n"
		       "{\n"
		       "switch(value)\n"
		       "{\n"
		       ,enum_info.names.data[i]);

	  for(size_t j = 0; j < enum_info.options[i].size; ++j)
		  fprintf_filename("to_str_funcs.h","case %s: return \"%s\";\n",enum_info.options[i].data[j],enum_info.options[i].data[j]);
	  fprintf_filename("to_str_funcs.h","}return \"\";\n}\n");

	  fprintf_filename("to_str_funcs.h","template <>\n std::string\n get_datatype<%s>() {return \"%s\";};\n",enum_info.names.data[i], enum_info.names.data[i]);
  }
}
void
gen_user_structs()
{
	FILE* fp = fopen("user_typedefs.h","a");
	FILE* fp_comp = fopen("generated_comp_funcs.h","w");
	for(size_t i = 0; i < s_info.user_structs.size; ++i)
	{
		const char* struct_name = s_info.user_structs.data[i];
		//TP: we use the struct coming from HIP/CUDA
		if(struct_name != INT3_STR)
		{
			fprintf(fp,"typedef struct %s {",struct_name);
			for(size_t j = 0; j < s_info.user_struct_field_names[i].size; ++j)
			{
				const char* type = s_info.user_struct_field_types[i].data[j];
				const char* name = s_info.user_struct_field_names[i].data[j];
				const char* dims = s_info.user_struct_field_dims[i].data[j];
				fprintf(fp, "%s %s%s;", type_output(type), name, dims);
			}
			fprintf(fp, "} %s;\n", s_info.user_structs.data[i]);
		}

		bool all_reals = true;
		bool all_ints  = true;
		bool all_scalar_types = true;
		bool all_fields = true;
		bool all_boolean_types = true;
		for(size_t j = 0; j < s_info.user_struct_field_types[i].size; ++j)
		{
			all_boolean_types &= s_info.user_struct_field_types[i].data[j] == BOOL_STR;
			all_reals        &=  s_info.user_struct_field_types[i].data[j] == REAL_STR;
			all_ints         &=  s_info.user_struct_field_types[i].data[j] == INT_STR;
			all_fields       &=  s_info.user_struct_field_types[i].data[j] == FIELD_STR;
			all_scalar_types &= s_info.user_struct_field_types[i].data[j] == REAL_STR || s_info.user_struct_field_types[i].data[j] == INT_STR;
		}

		if(all_fields || all_boolean_types)
		{
			fprintf(fp,"#ifdef __cplusplus\n");
			create_comp_op(s_info,i,fp);
			fprintf(fp,"#endif\n");
		}

		if(!all_scalar_types) continue;
		fprintf(fp,"#ifdef __cplusplus\n");



		create_comp_op(s_info,i,fp);
		if(struct_name != INT3_STR)
		{
			create_binary_op(s_info,i,MINUS_STR,fp);
			create_binary_op(s_info,i,PLUS_STR,fp);
			create_unary_op (s_info,i,MINUS_STR,fp);
			create_unary_op (s_info,i,PLUS_STR,fp);
		}
		if(all_reals || all_ints)
		{
			create_comp_operator(s_info,i,"max",fp_comp);
			create_comp_operator(s_info,i,"min",fp_comp);
		}

		
		if(!all_reals)  fprintf(fp,"#endif\n");
		if(!all_reals)  continue;
		create_broadcast_op(s_info,i,MULT_STR,fp);
		if(struct_name == COMPLEX_STR)
		{
			fprintf(fp,"#endif\n");
			continue;
		}
		create_broadcast_op(s_info,i,PLUS_STR,fp);
		create_broadcast_op(s_info,i,MINUS_STR,fp);
		create_broadcast_op(s_info,i,DIV_STR,fp);
		create_binary_op(s_info,i,DIV_STR,fp);
		create_binary_op(s_info,i,MULT_STR,fp);
		

		fprintf(fp,"#endif\n");
	}
	fclose(fp);
	fclose(fp_comp);
}

static bool
is_subtype(const char* a, const char* b)
{
	if(a != PROFILE_STR) return false;
	bool res = false;
	string_vec prof_types = get_prof_types();
	for(size_t i = 0; i < prof_types.size; ++i)
		res |= b == prof_types.data[i];
	free_str_vec(&prof_types);
	return res;
}


bool
is_field_expr(const char* expr)
{
	return expr && (expr == COMPLEX_FIELD_STR || expr == FIELD_STR || expr == FIELD3_STR || !strcmp(expr,FIELD_PTR_STR) || !strcmp(expr,VTXBUF_PTR_STR) || !strcmp(expr,FIELD3_PTR_STR) || all_same_struct(expr,FIELD_STR));
}
bool
is_value_applicable_type(const char* expr)
{
	return is_field_expr(expr) || is_subtype(PROFILE_STR,expr);
}

bool
is_arr_type(const char* var)
{
	const Symbol* sym = get_symbol(NODE_VARIABLE_ID, intern(var), NULL);
	if(!sym) return false;
	if(sym->tspecifier && strstr(sym->tspecifier,"*")) return true;
	return false;
}

bool
is_output_type(const char* var)
{
	const Symbol* sym = get_symbol(NODE_VARIABLE_ID, intern(var), NULL);
	if(!sym) return false;
	if(str_vec_contains(sym->tqualifiers,OUTPUT_STR)) return true;
	if(sym->tspecifier && strstr(sym->tspecifier,"OutputParam")) return true;
	return false;
}
const char*
generate_parameter_recursive(const ASTNode* node, const char* res)
{
        if(node->prefix) res = sprintf_intern("%s%s",res,node->prefix);
	if(node->lhs) res = generate_parameter_recursive(node->lhs,res);
	if(node->token == IDENTIFIER)
	{
		const char* name = node->buffer;
		if(check_symbol(NODE_VARIABLE_ID,name,NULL,DCONST_STR))
		{
			res = sprintf_intern("%sacDeviceGetLocalConfig(acGridGetDevice())[%s]",res,name);
		}
		else if(check_symbol(NODE_VARIABLE_ID,name,NULL,INPUT_STR))
		{
			res = sprintf_intern("%sacDeviceGetInput(acGridGetDevice(),%s)",res,name);
		}
		else if(name == intern("AC_ITERATION_NUMBER"))
		{
			res = sprintf_intern("%sp.step_number",res);
		}
		else if(name)
		{
			res = sprintf_intern("%s%s",res,node->buffer);
		}
	}
	else if(node->buffer)
	{
		res = sprintf_intern("%s%s",res,node->buffer);
	}
        if(node->infix) res = sprintf_intern("%s%s",res,node->infix);
	if(node->rhs) res = generate_parameter_recursive(node->rhs,res);
        if(node->postfix) res = sprintf_intern("%s%s",res,node->postfix);
	return res;
}
const char*
generate_parameter(const ASTNode* node)
{
	const char* res = "";
	return generate_parameter_recursive(node,res);
}
static int
gen_loader_definition(FILE* stream, const func_params_info params_info, const func_params_info call_info, const char* func_name)
{
		static int counter = -1;
		++counter;
		fprintf(stream,"void AC_INTERNAL_loader_%d(ParamLoadingInfo p) {\n",counter);
		const bool is_dfunc = check_symbol(NODE_DFUNCTION_ID,func_name,0,0);
		//TP: user_constants.h is included once into ac_loader_constants in compute_steps.cc; including it in every loader emitted all ~2k constants per loader (tens of thousands of symbols at -O0 -g)
		fprintf(stream,"using namespace ac_loader_constants;\n");
		const int params_offset = 0;
		{
			if(params_info.types.size != call_info.types.size)
			{
				fprintf(stderr,"Number of inputs for %s in ComputeSteps does not match the number of input params\n", func_name);
				exit(EXIT_FAILURE);
			}
		}
		for(int i = 0; i < (int)params_info.types.size-params_offset; ++i)
		{
			if(is_dfunc) continue;
			const char* input_param = generate_parameter(call_info.expr_nodes.data[i]);
			const char* expr = intern(combine_all_new(params_info.expr_nodes.data[i]));
			//replace_substring(input_param,"AC_ITERATION_NUMBER","p.step_number");
			fprintf(stream, "p.params -> %s.%s = %s;\n", func_name, expr, input_param);
			//TP: not used anymore TODO: remove
			//if(!str_vec_contains(*input_symbols,call_info.expr.data[i]))
			//{
			//	if(!is_number(call_info.expr.data[i]) && !is_real(call_info.expr.data[i]))
			//	{
			//		push(input_symbols,call_info.expr.data[i]);
			//		push(input_types,params_info.types.data[i]);
			//	}
			//}
		}
		//TP: disabled for now
		//add predefined input params for boundcond functions
		//if(is_boundcond)
		//{
		//	sprintf(tmp, "p.params -> %s.boundary_normal= p.boundary_normal;\n",func_name);
		//	strcat(loader_str,tmp);
		//	sprintf(tmp, "p.params -> %s.vtxbuf = p.vtxbuf;\n",func_name);
		//	strcat(loader_str,tmp);
		//}
		fprintf(stream,"}\n");
		return counter;
}

func_params_info
get_func_call_params_info(const ASTNode* func_call);
void gen_loader(const ASTNode* func_call, const ASTNode* root)
{
		const char* func_name = get_node_by_token(IDENTIFIER,func_call)->buffer;
		if(func_name == PERIODIC)
			return;
		ASTNode* param_list_head = func_call->rhs;
		FILE* stream = fopen("user_loaders.h","a");
		if(!param_list_head)
		{
			fprintf(stream,"AC_INTERNAL_empty_loader,");
			fclose(stream);
			return;
		}
		FILE* fp = fopen("user_loader_impls.h","a");
		func_params_info params_info = get_function_params_info(root,func_name);
		func_params_info call_info   = get_func_call_params_info(func_call);
		const int index = gen_loader_definition(fp,params_info,call_info,func_name);
		fclose(fp);

		fprintf(stream,"AC_INTERNAL_loader_%d,",index);
		fclose(stream);
		
		fp = fopen("call_all_user_loaders.h","a");
		fprintf(fp,"AC_INTERNAL_loader_%d(p);",index);
		fclose(fp);

		free_func_params_info(&call_info);
}


const char*
get_field_name(const int field)
{
	return get_symbol_by_index(NODE_VARIABLE_ID,field,FIELD_STR)->identifier;
}
	 
void
compute_next_level_set(bool* src, const int_vec kernel_calls, bool* field_written_to, int* call_level_set)
{
	bool* field_consumed = (bool*)malloc(sizeof(bool)*num_fields);
	memset(field_written_to,0,sizeof(bool)*num_fields);
	memset(field_consumed,0,sizeof(bool)*num_fields);
	for(size_t i = 0; i < kernel_calls.size; ++i)
	{
		if(call_level_set[i] == -1)
		{
		  const int kernel_index = kernel_calls.data[i];
		  bool can_compute = true;
		  for(size_t j = 0; j < num_fields; ++j)
		  {
			const int index = j + num_fields*kernel_index;
			const bool field_accessed = read_fields[index] || field_has_stencil_op[index];
		  	can_compute &= !(field_consumed[j] && field_accessed);
		  	field_consumed[j] |= written_fields[index];
		  }
		  for(size_t j = 0; j < num_fields; ++j)
		  	field_written_to[j] |= (can_compute && written_fields[j + num_fields*kernel_index]);
		  src[i] |= can_compute;
		}
	}
	free(field_consumed);
}

typedef struct
{
	bool* in;
	bool* out;
}
bc_fields;

bc_fields 
get_fields_included(const ASTNode* func_call, const char* boundconds_name)
{
	func_params_info call_info = get_func_call_params_info(func_call);
	const char* func_name = get_node_by_token(IDENTIFIER,func_call)->buffer;
	bc_fields res;
	char* full_name = malloc((strlen(boundconds_name) + strlen(func_name) + 500)*sizeof(char));
	sprintf(full_name,"%s__%s",boundconds_name,func_name);
	const int kernel_index = get_symbol_index(NODE_FUNCTION_ID, intern(full_name), KERNEL_STR);
	res.in  = (bool*)malloc(sizeof(bool)*num_fields);
	res.out = (bool*)malloc(sizeof(bool)*num_fields);
	memset(res.in,0,sizeof(bool)*num_fields);
	memset(res.out,0,sizeof(bool)*num_fields);
	if(kernel_index >= 0)
		for(size_t field = 0; field < num_fields; ++field)
		{
			res.out[field] |= written_fields[field + num_fields*kernel_index];
			res.in[field]  |= read_fields[field + num_fields*kernel_index] || field_has_stencil_op[field + num_fields*kernel_index];
		}
	const bool all_included =  func_name == PERIODIC;
	for(size_t field = 0; field < num_fields; ++field)
	{
		res.out[field] |= all_included;
		res.in[field]  |= all_included;
	}
	free(full_name);
	free_func_params_info(&call_info);
	return res;
}

void
remove_ending_symbols(char* str, const char symbol)
{
	int len = strlen(str);
	while(str[--len] == symbol) str[len] = '\0';
}
static string_vec ray_func_names = VEC_INITIALIZER;
void
gen_ray_names()
{
	free_str_vec(&ray_func_names);
	for(size_t i = 0; i < num_symbols[0]; ++i)
	{
		if(symbol_table[i].tspecifier == RAYTRACE_STR)
		{
			push(&ray_func_names,sprintf_intern("incoming_%s",symbol_table[i].identifier));
			push(&ray_func_names,sprintf_intern("outgoing_%s",symbol_table[i].identifier));
		}
	}
}
void
check_for_input_use_in_other_than_computesteps(const ASTNode* node,const ASTNode* enclosing_func)
{
	if(node->type == NODE_TASKGRAPH_DEF) return;
	if(node->type & NODE_FUNCTION) enclosing_func = node;
	TRAVERSE_PREAMBLE_PARAMS(check_for_input_use_in_other_than_computesteps,enclosing_func);
	if(enclosing_func && node->token == IDENTIFIER)
	{
		if(check_symbol(NODE_VARIABLE_ID,node->buffer,NULL,INPUT_STR))
		{
			const char* func_name = get_node_by_token(IDENTIFIER,enclosing_func)->buffer;
			fatal("Can use input variables only in ComputeSteps\n"
			      "Incorrect usage of %s in function %s\n",node->buffer,func_name);
		}
	}

}

void
check_for_undeclared_functions(const ASTNode* node, const ASTNode* root)
{
	TRAVERSE_PREAMBLE_PARAMS(check_for_undeclared_functions,root);
	//TP: check the node type first since get_node searches the whole subtree, which done for every node would be quadratic
	if(!(node->type & NODE_FUNCTION_CALL)) return;
	if(get_node(NODE_MEMBER_ID,node)) return;

	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	if(strstr(func_name,"__AC_INTERNAL_NUMBERING")) return;

	if(check_symbol(NODE_FUNCTION_ID,func_name,NULL,NULL)) return;

	const Symbol* sym = get_symbol(NODE_FUNCTION_ID, func_name, NULL);
	if(sym && str_vec_contains(sym->tqualifiers,intern("intrinsic"))) return;
	if(sym && sym->tspecifier == STENCIL_STR) return;

	if(str_vec_contains(duplicate_dfuncs.names,func_name)) 
	{
		fprintf(stderr,FATAL_ERROR_MESSAGE);
		fprintf(stderr,"Was not able to resolve overloaded function in call:\n%s\n",combine_all_new(node));
		{
			func_params_info info = get_func_call_params_info(node);
                	fprintf(stderr,"Types: ");
                	for(size_t i = 0; i < info.types.size; ++i)
                	  fprintf(stderr,"%s%s",info.types.data[i] ? info.types.data[i] : "unknown"
					  ,i < info.types.size-1 ? "," : "");
		}
                fprintf(stderr,"\n");
                fprintf(stderr,"\n");
		fprintf(stderr,"Possibilities:\n");
		for(size_t i = 0; i < num_symbols[0]; ++i)
		{
			if(!symbol_table[i].identifier || 
			   !strstr(symbol_table[i].identifier,func_name)) continue;

			func_params_info info = get_function_params_info(root, symbol_table[i].identifier);
			fprintf(stderr,"%s(",func_name);
			for(size_t type = 0; type < info.types.size; ++type)
			{
                  		fprintf(stderr,"%s%s",info.types.data[type] ? info.types.data[type] : "auto"
					  ,type < info.types.size-1 ? "," : "");
			}
			fprintf(stderr,")\n");
		}
                fprintf(stderr,"\n");
                fprintf(stderr,"\n");
		exit(EXIT_FAILURE);


	}
	if(str_vec_contains(ray_func_names,func_name)) return;
	fatal("Undeclared function %s in call: %s\n",func_name,combine_all_new(node));
}
void
array_initializers_to_DSL(ASTNode* node)
{
	TRAVERSE_PREAMBLE(array_initializers_to_DSL);
	if(node->type == NODE_ARRAY_INITIALIZER)
	{
		astnode_set_prefix("[",node);
		astnode_set_postfix("]",node);
	}
}

void
write_dfunc_bc_kernel(const char* prefix, const char* func_name,const func_params_info call_info,FILE* fp)
{

	//TP: in bc call params jump over boundary
	const int call_param_offset = 0;
	const char* dfunc_name = remove_suffix_intern(func_name,"__AC_INTERNAL_NUMBERING");
	const size_t num_of_rest_params = call_info.types.size;
	fprintf(fp,"Kernel %s_%s()\n{\n",prefix,func_name);
	fprintf(fp,"\t%s(",dfunc_name);
	for(size_t j = 0; j <num_of_rest_params; ++j)
	{
		array_initializers_to_DSL((ASTNode*)call_info.expr_nodes.data[j+call_param_offset]);
		fprintf(fp,"%s",combine_all_new(call_info.expr_nodes.data[j+call_param_offset]));
		if(j < num_of_rest_params-1) fprintf(fp,",");
	}
	fprintf(fp,"%s\n",")");
	fprintf(fp,"%s\n","}");
}
void
gen_dfunc_bc_kernel(const ASTNode* func_call, FILE* fp, const char* boundconds_name)
{

	const char* func_name = get_node_by_token(IDENTIFIER,func_call)->buffer;
		
	if(!func_call->rhs)
		fatal("need to declare boundary in bc func call: %s\n",combine_all_new(func_call));
	func_params_info call_info = get_func_call_params_info(func_call);

	if(func_name == PERIODIC)
		return;
	char* prefix;
	const bool is_dfunc = check_symbol(NODE_DFUNCTION_ID,func_name,0,0);

	if(is_dfunc) my_asprintf(&prefix,"%s_AC_KERNEL_",boundconds_name);
	else my_asprintf(&prefix,"%s_",boundconds_name);
	write_dfunc_bc_kernel(prefix,func_name,call_info,fp);

	free_func_params_info(&call_info);
}



bool
do_not_rename(const ASTNode* node, const char* str_to_check)
{
	if(!node->buffer)                                            return true;
	if(node->token != IDENTIFIER)                                return true;
	if(strcmp(node->buffer,str_to_check))                        return true;
	if(strstr(node->buffer,"AC_INTERNAL"))                       return true;
	if(strstr(node->buffer,"AC_MANGLED"))                        return true;
	if(node->type & NODE_MEMBER_ID)                              return true;
	if(symboltable_lookup(node->buffer))                         return true;
	return false;
}

void
rename_variables(ASTNode* node, const char* new_name, const char* new_expr, const char* old_name)
{
	TRAVERSE_PREAMBLE_PARAMS(rename_variables,new_name,new_expr,old_name)
	if(do_not_rename(node,old_name)) return;
	astnode_set_buffer(new_name,node);
	node->expr_type = new_expr;
}

void
rename_while(const NodeType type, ASTNode* head, const char* new_name, const char* new_expr, const char* old_name)
{
	while(head->type == type)
	{
		if(head->rhs)
			rename_variables(head->rhs,new_name,new_expr,old_name);
		else
			rename_variables(head->lhs,new_name,new_expr,old_name);
		head = head->parent;
	}
}

void
make_unique_bc_calls(ASTNode* node)
{
	TRAVERSE_PREAMBLE(make_unique_bc_calls);
	if(node->type != NODE_BOUNDCONDS_DEF) return;
	const ASTNode* function_call_list_head = node->rhs;
	node_vec func_calls = get_nodes_in_list(function_call_list_head);
	for(size_t i = 0; i < func_calls.size; ++i)
	{
		ASTNode* identifier = (ASTNode*) get_node_by_token(IDENTIFIER, func_calls.data[i]);
		const char* func_name = identifier->buffer;
		if(func_name == PERIODIC) continue;
		astnode_sprintf(identifier,"%s__AC_INTERNAL_NUMBERING__%zu"
				,remove_suffix_intern(identifier->buffer,"_AC_MANGLED_NAME"),i);
	}
	free_node_vec(&func_calls);
}
void
gen_user_boundcond_calls(const ASTNode* node, const ASTNode* root, string_vec* names)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_user_boundcond_calls,root,names);
	if(node->type != NODE_BOUNDCONDS_DEF) return;
	const char* name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	push(names,name);
	fprintf_filename("taskgraph_bc_handles.h","%s,",name);
	{
		FILE* stream = fopen("taskgraph_kernels.h","a");
		fprintf(stream,"{");
		node_vec calls = get_nodes_in_list(node->rhs);
		for(size_t i = 0; i < calls.size; ++i)
		{
			const char* call_name = get_node_by_token(IDENTIFIER,calls.data[i]->lhs)->buffer;
			if(call_name != PERIODIC)
				fprintf(stream,"%s,",sprintf_intern("%s__%s",name,call_name));
			else
				fprintf(stream,"BOUNDCOND_PERIODIC,");
		}
		fprintf(stream,"},");
		fclose(stream);

		stream = fopen("taskgraph_kernel_bcs.h","a");
		fprintf(stream,"{");

		for(size_t i = 0; i < calls.size; ++i)
		{
			func_params_info info = get_func_call_params_info(calls.data[i]);
			fprintf(stream,"%s,",combine_all_new(info.expr_nodes.data[0]));
			free_func_params_info(&info);
		}
		fprintf(stream,"},");
		fclose(stream);
		fprintf_filename("user_loaders.h","{");
		for(size_t i = 0; i < calls.size; ++i)
		{
			fprintf_filename("user_loaders.h","AC_INTERNAL_empty_loader,");
		}
		fprintf_filename("user_loaders.h","},");

		free_node_vec(&calls);
	}
}
void
gen_user_taskgraphs_recursive(const ASTNode* node, const ASTNode* root, string_vec* names)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_user_taskgraphs_recursive,root,names);
	if(node->type != NODE_TASKGRAPH_DEF)
		return;
	const char* boundconds_name = node->lhs->rhs->buffer;
	fprintf_filename("taskgraph_bc_handles.h","%s,",boundconds_name);

	const char* name = node->lhs->lhs->buffer;
	push(names,name);
	node_vec kernel_call_nodes = get_nodes_in_list(node->rhs);
	int_vec kernel_calls = VEC_INITIALIZER;
	for(size_t i = 0; i < kernel_call_nodes.size; ++i)
	{
		const char* func_name = get_node_by_token(IDENTIFIER,kernel_call_nodes.data[i])->buffer;
		push_int(&kernel_calls,get_symbol_index(NODE_FUNCTION_ID,func_name,KERNEL_STR));
	}

	{
		FILE* stream = fopen("taskgraph_kernels.h","a");
		fprintf(stream,"{");
		for(size_t i = 0; i < kernel_call_nodes.size; ++i)
		{
			const char* func_name = get_node_by_token(IDENTIFIER,kernel_call_nodes.data[i])->buffer;
			fprintf(stream,"%s,",func_name);
		}
		fprintf(stream,"},");
		fclose(stream);
	}
	{

		FILE* stream = fopen("taskgraph_kernel_bcs.h","a");
		fprintf(stream,"{");
		for(size_t i = 0; i < kernel_call_nodes.size; ++i)
			fprintf(stream,"BOUNDARY_NONE,");
		fprintf(stream,"},");
		fclose(stream);
	}
	fprintf_filename("user_loaders.h","{");
	for(size_t i = 0; i < kernel_call_nodes.size; ++i)
		gen_loader(kernel_call_nodes.data[i],root);
	fprintf_filename("user_loaders.h","},");
}


void
gen_input_enums(FILE* fp, string_vec input_symbols, string_vec input_types, const char* datatype)
{
  const char* datatype_scalar = datatype;
  fprintf(fp,"typedef enum {");
  for (size_t i = 0; i < input_types.size; ++i)
  {
	  if(datatype !=input_types.data[i])
		  continue;
	  fprintf(fp,"%s,",input_symbols.data[i]);
  }
  fprintf(fp, "NUM_%s_INPUT_PARAMS} %sInputParam;",strupr(convert_to_define_name(datatype_scalar)),convert_to_enum_name(datatype_scalar));
	
}
void
gen_dfunc_bc_kernels(const ASTNode* node, const ASTNode* root, FILE* fp)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_dfunc_bc_kernels,root,fp);
	if(node->type != NODE_BOUNDCONDS_DEF) return;
	check_for_undeclared_functions(node,root);
	const char* name = node->lhs->buffer;
	node_vec func_calls = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < func_calls.size; ++i)
		gen_dfunc_bc_kernel(func_calls.data[i],fp,name);
	free_node_vec(&func_calls);
}
void
gen_user_taskgraphs(const ASTNode* root)
{
	make_unique_bc_calls((ASTNode*) root);
	string_vec graph_names = VEC_INITIALIZER;
	fprintf_filename_w("taskgraph_bc_handles.h","static const AcDSLTaskGraph DSLTaskGraphBCs[NUM_DSL_TASKGRAPHS+1] = { ");
	fprintf_filename_w("taskgraph_kernels.h","static const std::vector<AcKernel> DSLTaskGraphKernels[NUM_DSL_TASKGRAPHS+1] = { ");
	fprintf_filename_w("taskgraph_kernel_bcs.h","static const std::vector<AcBoundary> DSLTaskGraphKernelBoundaries[NUM_DSL_TASKGRAPHS+1] = { ");
	fprintf_filename_w("user_loaders.h","static const std::vector<void (*)(ParamLoadingInfo step_info)> DSLTaskGraphKernelLoaders[NUM_DSL_TASKGRAPHS+1] = { ");

	gen_user_taskgraphs_recursive(root,root,&graph_names);
	string_vec bc_names = VEC_INITIALIZER;
	gen_user_boundcond_calls(root,root,&bc_names);

	FILE* fp = fopen("taskgraph_enums.h","w");
	fprintf(fp,"typedef enum {");
	for(size_t i = 0; i < graph_names.size; ++i)
		fprintf(fp,"%s,",graph_names.data[i]);
	for(size_t i = 0; i < bc_names.size; ++i)
		fprintf(fp,"%s,",bc_names.data[i]);
	fprintf(fp,"NUM_DSL_TASKGRAPHS} AcDSLTaskGraph;\n");

	fprintf(fp,"static const char* %s_names[] __attribute__((unused)) = {","taskgraph");
	for(size_t i = 0; i < graph_names.size; ++i)
		fprintf(fp,"\"%s\",",graph_names.data[i]);
	for(size_t i = 0; i < bc_names.size; ++i)
		fprintf(fp,"\"%s\",",bc_names.data[i]);
	fprintf(fp,"\"out_of_bounds\"");
	fprintf(fp,"};\n");


	free_str_vec(&graph_names);
	free_str_vec(&bc_names);
	fclose(fp);


	//TP: pad by one to suppress compiler warnings in case of no compute steps
	fprintf_filename("taskgraph_bc_handles.h","{}");
	fprintf_filename("taskgraph_kernels.h"   ,"{}");
	fprintf_filename("taskgraph_kernel_bcs.h","{}");
	fprintf_filename("user_loaders.h","{}");

	fprintf_filename("taskgraph_bc_handles.h","};\n");
	fprintf_filename("taskgraph_kernels.h"   ,"};\n");
	fprintf_filename("taskgraph_kernel_bcs.h","};\n");
	fprintf_filename("user_loaders.h","};\n");
}

typedef struct
{
	int* nums;
	string_vec* vals;
} param_combinations;

typedef struct
{
	string_vec* names;
	string_vec* options;
} combinatorial_params;
typedef struct
{
	const char* type;
	const char* name;
} variable;

bool
is_enum_type(const char* type)
{
	return str_vec_contains(e_info.names,type);
}
string_vec
get_options(const char* type)
{
	static string_vec bool_res = VEC_INITIALIZER;
	if(is_enum_type(type))
	{
		const int enum_index = str_vec_get_index(e_info.names,type);
		return e_info.options[enum_index];
	}
	if(type == BOOL_STR)
	{
		if(bool_res.size == 0)
		{
			push(&bool_res,FALSE_STR);
			push(&bool_res,TRUE_STR);
		}
		return bool_res;
	}
	string_vec empty = VEC_INITIALIZER;
	return empty;
}

void
add_param_combinations(const variable var, const int kernel_index,const char* prefix, combinatorial_params combinatorials)
{
	char full_name[4096];
	sprintf(full_name,"%s%s",prefix,var.name);
	if(str_vec_contains(s_info.user_structs,var.type))
	{
	  const int struct_index = str_vec_get_index(s_info.user_structs,var.type);
	  string_vec struct_field_types = s_info.user_struct_field_types[struct_index];
	  string_vec struct_field_names = s_info.user_struct_field_names[struct_index];
	  for(size_t i=0; i<struct_field_types.size; ++i)
	  {
		  char new_prefix[10000];
		  sprintf(new_prefix, "%s%s.",prefix,var.name);
		  add_param_combinations((variable){struct_field_types.data[i],struct_field_names.data[i]},kernel_index,new_prefix,combinatorials);
	  }
	}
	const string_vec options = get_options(var.type);
	if(options.size == 0) return;
	const int param_index = push(&combinatorials.names[kernel_index],intern(full_name));
	for(size_t i = 0; i < options.size; ++i)
	{
		push(&combinatorials.options[kernel_index+MAX_KERNELS*param_index],options.data[i]);
	}
}



void
gen_all_possibilities(string_vec res, int kernel_index, size_t my_index,param_combinations combinations,combinatorial_params combinatorials)
{
	if(my_index == combinatorials.names[kernel_index].size-1)
	{
		for(size_t i = 0; i<combinatorials.options[kernel_index+MAX_KERNELS*my_index].size; ++i)
		{

			combinations.vals[kernel_index + MAX_KERNELS*combinations.nums[kernel_index]] = str_vec_copy(res);
			push(&combinations.vals[kernel_index + MAX_KERNELS*combinations.nums[kernel_index]], intern(combinatorials.options[kernel_index+MAX_KERNELS*my_index].data[i]));
			++combinations.nums[kernel_index];

		}
		return;
	}
	else
	{
		for(size_t i = 0; i<combinatorials.options[kernel_index+MAX_KERNELS*my_index].size; ++i)
		{
			string_vec copy = str_vec_copy(res);
			push(&copy, intern(combinatorials.options[kernel_index+MAX_KERNELS*my_index].data[i]));
			gen_all_possibilities(copy,kernel_index,my_index+1,combinations,combinatorials);
		}
	}
}
void 
gen_combinations(int kernel_index,param_combinations combinations ,combinatorial_params combinatorials)
{
	string_vec base = VEC_INITIALIZER;
	if(combinatorials.names[kernel_index].size > 0)
		gen_all_possibilities(base, kernel_index,0,combinations,combinatorials);
	free_str_vec(&base);
}
void
add_kernel_bool_dconst_to_combinations(const ASTNode* node, const int kernel_index, combinatorial_params dst)
{
	TRAVERSE_PREAMBLE_PARAMS(add_kernel_bool_dconst_to_combinations,kernel_index,dst);
	if(node->token != IDENTIFIER) return;
  	if(!check_symbol(NODE_VARIABLE_ID, node->buffer, BOOL_STR, DCONST_STR)) return;
	if(str_vec_contains(dst.names[kernel_index], node->buffer)) return;
	add_param_combinations((variable){BOOL_STR,node->buffer}, kernel_index,"", dst);


}
bool
identifier_in_nodes(const ASTNode* node, const char* identifier)
{
	bool res = false;
	if(node->lhs) res |= identifier_in_nodes(node->lhs,identifier);
	if(node->rhs) res |= identifier_in_nodes(node->rhs,identifier);
	if(node->token == IDENTIFIER)
	{
		res |= node->buffer == identifier;
	}
	return res;
}
void
gen_kernel_num_of_combinations_recursive(const ASTNode* node, param_combinations combinations, string_vec* user_kernels_with_input_params,combinatorial_params combinatorials)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_kernel_num_of_combinations_recursive,combinations,user_kernels_with_input_params,combinatorials);
	if(node->type & NODE_KFUNCTION && node->rhs->lhs)
	{
	   const ASTNode* kernel_body = node->rhs->rhs;
	   const char* kernel_name = get_node(NODE_FUNCTION_ID, node)->buffer;
	   const int kernel_index = push(user_kernels_with_input_params,kernel_name);
	   func_params_info info = get_function_params_info(node,kernel_name);
	   for(size_t i = 0; i < info.types.size; ++i)
	   {
		   const char* type = info.types.data[i]; 
		   const char* name = intern(combine_all_new(info.expr_nodes.data[i]));
		   if(!identifier_in_nodes(kernel_body,name)) continue;
	           add_param_combinations((variable){type,name},kernel_index,"",combinatorials);
	   }
	   //add_kernel_bool_dconst_to_combinations(node,kernel_index,combinatorials);
	   gen_combinations(kernel_index,combinations,combinatorials);
	}
}
void
gen_kernel_num_of_combinations(const ASTNode* root, param_combinations combinations, string_vec* user_kernels_with_input_params,string_vec* user_kernel_combinatorial_params)
{

	string_vec user_kernel_combinatorial_params_options[MAX_PARAMS*MAX_KERNELS] = { 0 };
	gen_kernel_num_of_combinations_recursive(root,combinations,user_kernels_with_input_params,(combinatorial_params){user_kernel_combinatorial_params,user_kernel_combinatorial_params_options});
}

int 
get_suffix_int(const char *str, const char* suffix_match) {
    const char *optimizedPos = strstr(str, suffix_match);
    if (optimizedPos == NULL) 
        return -1; 

    optimizedPos += strlen(suffix_match);

    int value;
    sscanf(optimizedPos, "%d", &value);
    return value;
}





void
get_reduce_info_in_func(const ASTNode* node, node_vec* src)
{
	TRAVERSE_PREAMBLE_PARAMS(get_reduce_info_in_func,src);
	if(!(node->type & NODE_FUNCTION_CALL))
		return;
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	if(!func_name || !(
				strstr(func_name,"reduce_sum_AC_MANGLED") 
				|| strstr(func_name,"reduce_min_AC_MANGLED") 
				|| strstr(func_name,"reduce_max_AC_MANGLED") 
				)) return;
	push_node(src,node);
}

void
get_stencil_calling_info_in_func(const ASTNode* node, string_vec* src)
{
	TRAVERSE_PREAMBLE_PARAMS(get_stencil_calling_info_in_func,src);
	if(!(node->type & NODE_FUNCTION_CALL))
		return;
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	if(str_vec_contains(*src,func_name)) return;
	Symbol* sym = (Symbol*)get_symbol(NODE_VARIABLE_ID | NODE_FUNCTION_ID ,func_name,NULL);
	if(sym && sym->tspecifier == STENCIL_STR) 
	{
		push(src,func_name);
	}
}

ReduceOp
get_reduce_type(const ASTNode* node)
{
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	return
			strstr(func_name,"reduce_sum") ? REDUCE_SUM :
			strstr(func_name,"reduce_max") ? REDUCE_MAX :
			REDUCE_MIN;
}
const char*
get_reduce_dst(const ASTNode* node)
{
	return intern(combine_all_new(node->rhs->rhs));
}
const char*
get_reduce_dst_type(const ASTNode* node)
{
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	const char* type = 
		        strstr(func_name,"Profile") ? PROFILE_STR :
			strstr(func_name,"AcReal")  ? REAL_STR :
			strstr(func_name,"int")     ? INT_STR :
			strstr(func_name,"float")     ? FLOAT_STR :
			NULL;
	if(!type) fatal("Was not able to get reduce type: %s\n",combine_all_new(node));
	return type;
}
void
get_reduce_info(const ASTNode* node)
{
	TRAVERSE_PREAMBLE(get_reduce_info);
	if(node->type == NODE_TASKGRAPH_DEF) return;
	if(node->type & NODE_FUNCTION)
	{
		const int index = str_vec_get_index(calling_info.names,get_node_by_token(IDENTIFIER,node->lhs)->buffer);
		if(index == -1) 
		{
			fatal("DID NOT FIND: %s\n",get_node_by_token(IDENTIFIER,node->lhs)->buffer);
		}
		get_reduce_info_in_func(node,&reduce_infos[index]);
	}

}

void
get_stencil_calling_info(const ASTNode* node, string_vec* stencils_called)
{
	TRAVERSE_PREAMBLE_PARAMS(get_stencil_calling_info,stencils_called);
	if(node->type == NODE_TASKGRAPH_DEF) return;
	if(node->type & NODE_FUNCTION)
		get_stencil_calling_info_in_func(node,&stencils_called[str_vec_get_index(calling_info.names,get_node_by_token(IDENTIFIER,node->lhs)->buffer)]);
}
void
gen_reduce_info(const ASTNode* root)
{
	get_reduce_info(root);
	bool updated = true;
	while(updated)
	{
		updated = false;
		for(size_t i = 0; i < calling_info.names.size; ++i)
			for(size_t j = 0; j  < calling_info.names.size; ++j)
			{
				if(!int_vec_contains(calling_info.called_funcs[i], j)) continue;
				for(size_t k = 0; k < reduce_infos[j].size; ++k)
				{
					push_node(&reduce_infos[i],reduce_infos[j].data[k]);
				}
			}
	}
}

string_vec*
gen_stencil_calling_info(const ASTNode* root)
{
	string_vec* stencils_called = (string_vec*)malloc(sizeof(string_vec)*calling_info.names.size);
	for(size_t i = 0; i < calling_info.names.size; ++i) memset(&stencils_called[i],0,sizeof(string_vec));
	get_stencil_calling_info(root,stencils_called);
	bool updated = true;
	while(updated)
	{
		updated = false;
		for(size_t i = 0; i < calling_info.names.size; ++i)
			for(size_t j = 0; j  < calling_info.names.size; ++j)
			{
				if(!int_vec_contains(calling_info.called_funcs[i], j)) continue;
				for(size_t k = 0; k < stencils_called[j].size; ++k)
				{
					if(!str_vec_contains(stencils_called[i],stencils_called[j].data[k]))
					{
						push(&stencils_called[i],stencils_called[j].data[k]);
						updated = true;
					}
				}
			}
	}
	return stencils_called;
}

bool
has_buffered_writes(const char* kernel_name)
{
	return strstr(kernel_name,"FUSED") != NULL;
}
bool
has_profile_reductions(const int kernel)
{
	if(!has_optimization_info()) return false;
	for(size_t profile_index = 0; profile_index < num_profiles; ++profile_index)
		if(reduced_profiles[profile_index + num_profiles*kernel]) return true;
	return false;
}
bool
has_stencil_ops(const int kernel)
{
	if(!has_optimization_info()) return true;
	for(size_t field_index = 0; field_index < num_fields; ++field_index)
		if(field_has_stencil_op[field_index + num_fields*kernel]) return true;
	return false;
}
bool
is_pure_reduce_kernel(const int kernel)
{
	return has_profile_reductions(kernel) && !has_stencil_ops(kernel);
}

static size_t
count_variables(const char* datatype, const char* qual);
static bool
has_scalar_reductions(const int kernel)
{
	if(!has_optimization_info()) return false;
	const size_t n_reals = count_variables(REAL_STR,OUTPUT_STR);
	for(size_t i = 0; i < n_reals; ++i)
		if(reduced_reals[i + n_reals*kernel]) return true;
	const size_t n_ints = count_variables(INT_STR,OUTPUT_STR);
	for(size_t i = 0; i < n_ints; ++i)
		if(reduced_ints[i + n_ints*kernel]) return true;
	if(AC_DOUBLE_PRECISION)
	{
		const size_t n_floats = count_variables(FLOAT_STR,OUTPUT_STR);
		for(size_t i = 0; i < n_floats; ++i)
			if(reduced_floats[i + n_floats*kernel]) return true;
	}
	return false;
}
static bool
writes_fields(const int kernel)
{
	if(!has_optimization_info()) return true;
	for(size_t field_index = 0; field_index < num_fields; ++field_index)
		if(written_fields[field_index + num_fields*kernel]) return true;
	return false;
}
//TP: a kernel that only performs scalar reductions (writes no fields)
static bool
is_pure_scalar_reduce_kernel(const int kernel)
{
	return has_scalar_reductions(kernel) && !writes_fields(kernel);
}
//NOTE: has to be kept in sync with kernel_has_block_loops in mem_access_helper_funcs.h
bool
has_block_loops(const int kernel)
{
	return has_profile_reductions(kernel) || is_pure_scalar_reduce_kernel(kernel);
}

static size_t
count_variables(const char* datatype, const char* qual)
{
	size_t res = 0;
  	for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    		if((!datatype || symbol_table[i].tspecifier == datatype) && str_vec_contains(symbol_table[i].tqualifiers,qual) && (symbol_table[i].type & NODE_VARIABLE_ID))
      			++res;
	return res;
}
void
gen_final_reductions(const char* datatype, const int kernel_index, ASTNode* compound_statement, const int* reduced, const bool prefix)
{
		const size_t n_elems = count_variables(datatype,OUTPUT_STR);
		const char* define_name = convert_to_define_name(datatype);
		if(reduced == NULL) fatal("BUFFERED_REDUCTIONS requires OPTIMIZE_MEM_ACCESSES=ON!\n");
		for(size_t i = 0; i < n_elems; ++i)
		{
			if(!reduced[i + n_elems*kernel_index]) continue;
			const Symbol* sym = get_symbol_by_index_and_qualifier(NODE_VARIABLE_ID, i, datatype ,OUTPUT_STR);
			const ReduceOp op = (ReduceOp)reduced[i + n_elems*kernel_index];
			if(prefix)
			{
				astnode_sprintf_postfix(compound_statement,
						"{"
						"const auto val = warp_reduce_%s_%s(%s_reduce_output);"
					        "if(lane_id == warp_leader_id) d_symbol_reduce_scratchpads_%s[%s][warp_out_index] = val;"
						"}"
						"%s"
				,reduce_op_to_name(op)
				,define_name
				,sym->identifier
				,define_name
				,sym->identifier
				,compound_statement->postfix
				);
			}
			else
			{
				astnode_sprintf_postfix(compound_statement,"%s"
						"{"
						"const auto val = warp_reduce_%s_%s(%s_reduce_output);"
					        "if(lane_id == warp_leader_id) d_symbol_reduce_scratchpads_%s[%s][warp_out_index] = val;"
						"}"
				,compound_statement->postfix
				,reduce_op_to_name(op)
				,define_name
				,sym->identifier
				,define_name
				,sym->identifier
				);
			}
		}

}

//Appends gmem_<type>_array_possibly_written[NUM_KERNELS][NUM_<TYPE>_ARRAYS+1] (C++ only) to kernel_static_info.h:
//true if the kernel or a function it calls contains an assignment to the gmem array.
//From the code since the analysis run executes only the path taken with zero kernel input params and data.
void
gen_gmem_array_possibly_written()
{
  FILE* fp = fopen("kernel_static_info.h","a");
  fprintf(fp,"#ifdef __cplusplus\n"
	     "//gmem_<type>_array_possibly_written[kernel][array]: the kernel (or a function it calls) contains an assignment to the gmem array.\n"
	     "//NOTE: this only tells that the array might be written to, not that it is written to:\n"
	     "//the assignment can be in a branch or loop that is not taken at run time.\n"
	     "//Accessed via gmem_array_possibly_written(kernel,array_param), overloaded by the array param type.\n");
  string_vec datatypes = get_all_datatypes();
  for(size_t t = 0; t < datatypes.size; ++t)
  {
    const char* datatype_scalar = datatypes.data[t];
    const char* datatype_arr    = sprintf_intern("%s*",datatype_scalar);
    const char* define_name     = convert_to_define_name(datatype_scalar);
    const char* uppr_name       = strupr(define_name);
    const char* enum_name       = convert_to_enum_name(datatype_scalar);
    fprintf(fp,"struct AcGmem%sArrayPossiblyWritten {bool table[NUM_KERNELS][NUM_%s_ARRAYS+1];};\n",enum_name,uppr_name);
    fprintf(fp,"static constexpr AcGmem%sArrayPossiblyWritten\ngen_gmem_%s_array_possibly_written()\n{\n\tAcGmem%sArrayPossiblyWritten res{};\n",
	       enum_name,define_name,enum_name);
    for (size_t i = 0; i < num_symbols[0]; ++i)
    {
      if (symbol_table[i].tspecifier != KERNEL_STR) continue;
      const char* kernel = symbol_table[i].identifier;
      //the kernel and the functions it calls (transitively)
      string_vec funcs = VEC_INITIALIZER;
      push(&funcs,intern(kernel));
      for(size_t j = 0; j < funcs.size; ++j)
      {
        const int index = str_vec_get_index(calling_info.names,funcs.data[j]);
        if(index == -1 || !calling_info.called_funcs) continue;
        const int_vec called = calling_info.called_funcs[index];
        for(size_t k = 0; k < called.size; ++k)
        {
          const char* name = intern(calling_info.names.data[called.data[k]]);
          if(!str_vec_contains(funcs,name)) push(&funcs,name);
        }
      }
      string_vec arrays = VEC_INITIALIZER;
      for(size_t j = 0; j < gmem_write_funcs.size; ++j)
      {
        const char* array = gmem_write_arrays.data[j];
        if(!str_vec_contains(funcs,gmem_write_funcs.data[j]) || str_vec_contains(arrays,array)) continue;
        const Symbol* sym = get_symbol(NODE_VARIABLE_ID,array,NULL);
        if(!sym || sym->tspecifier != datatype_arr) continue;
        push(&arrays,array);
        fprintf(fp,"\tres.table[%s][%s] = true;\n",kernel,array);
      }
      free_str_vec(&arrays);
      free_str_vec(&funcs);
    }
    fprintf(fp,"\treturn res;\n}\n"
	       "static constexpr AcGmem%sArrayPossiblyWritten gmem_%s_array_possibly_written = gen_gmem_%s_array_possibly_written();\n"
	       "static inline __attribute__((unused)) const bool*\n"
	       "gmem_array_possibly_written(const AcKernel kernel, const %sArrayParam) {return gmem_%s_array_possibly_written.table[kernel];}\n",
	       enum_name,define_name,define_name,enum_name,define_name);
  }
  free_str_vec(&datatypes);
  fprintf(fp,"#endif\n");
  fclose(fp);
}
void
gen_kernel_reduce_outputs()
{
  //extra padding to help some compilers
  FILE* fp = fopen("kernel_static_info.h","w");
  fprintf(fp, "\nstatic const int kernel_calls_reduce[] = {");

  for (size_t i = 0; i < num_symbols[0]; ++i)
    if (symbol_table[i].tspecifier == KERNEL_STR)
    {
      const size_t index = str_vec_get_index(calling_info.names,symbol_table[i].identifier);
      const char* val = (reduce_infos[index].size == 0) ? "0" : "1";
      fprintf(fp,"%s,",val);
    }

  fprintf(fp, "};\n");
  fclose(fp);
}
void
gen_all_final_reductions(ASTNode* compound_statement, const int kernel_index, const bool prefix)
{
	gen_final_reductions(REAL_STR,kernel_index,compound_statement,reduced_reals,prefix);
	gen_final_reductions(INT_STR,kernel_index,compound_statement,reduced_ints,prefix);
	if(AC_DOUBLE_PRECISION)
	{
		gen_final_reductions(FLOAT_STR,kernel_index,compound_statement,reduced_floats,prefix);
	}
}

static bool
func_calls_func(const char* name, const char* dst_name)
{
    	const int_vec called_dfuncs = calling_info.called_funcs[str_vec_get_index(calling_info.names,name)];
	const int call_index = str_vec_get_index(calling_info.names,dst_name);
	return int_vec_contains(called_dfuncs,call_index);
}
static bool
func_calls_write(const char* name)
{
	return func_calls_func(name,intern("write_AC_MANGLED_NAME__Field_AcReal"));
}
static bool
func_calls_reduce(const char* name)
{
      const int index = str_vec_get_index(calling_info.names,name);
      if(index == -1) fatal("Could not find %s in calling info\n",name);
      return reduce_infos[index].size != 0;
}
static bool
returning_func_is_not_pure(const char* name)
{
	//TP: this means that the func is most likely intrinsic which are either pure or non returning
	if (str_vec_get_index(calling_info.names,name) == -1) return false;
	return func_calls_write(name) || func_calls_reduce(name);
}
static bool
calls_non_pure_returning_func(const ASTNode* node)
{
	bool res = false;
	res |= (node->lhs && calls_non_pure_returning_func(node->lhs));
	res |= (node->rhs && calls_non_pure_returning_func(node->rhs));
	if(!(node->type & NODE_FUNCTION_CALL)) return res;
	res |= returning_func_is_not_pure(get_node_by_token(IDENTIFIER,node->lhs)->buffer);
	return res;
}

void
gen_kernel_postfixes_recursive(ASTNode* node, const bool gen_mem_accesses)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_kernel_postfixes_recursive,gen_mem_accesses);
	if(!(node->type & NODE_KFUNCTION))
		return;
	ASTNode* compound_statement = node->rhs->rhs;
	if(gen_mem_accesses)
	{
	  astnode_sprintf_postfix(compound_statement,"%s; (void)vba; (void)current_block_idx;} } } }",compound_statement->postfix);
	  astnode_sprintf_postfix(compound_statement,"%s} } }",compound_statement->postfix);
	  return;
	}

	const char* fn_name = get_node(NODE_FUNCTION_ID,node)->buffer;
	const int kernel_index = get_symbol_index(NODE_FUNCTION_ID,fn_name,KERNEL_STR);
	if(has_optimization_info() && has_buffered_writes(fn_name))
	{
		for(size_t i = 0; i < num_fields; ++i)
		{
			if(!written_fields[i + num_fields*kernel_index]) continue;
	  		const char* name = get_symbol_by_index(NODE_VARIABLE_ID,i,FIELD_STR)->identifier;
			astnode_sprintf_postfix(compound_statement,"((AcReal*)vba.out[%s])[idx] = f%s_svalue_stencil;\n%s",name,name,compound_statement->postfix);
		}
	}
	if(func_calls_reduce(fn_name) && BUFFERED_REDUCTIONS && !has_block_loops(kernel_index))
	{
		gen_all_final_reductions(compound_statement,kernel_index,true);
	}
	//TP: the three braces close the block loops (or the dummy scopes stencilgen opens instead of them).
	//    Kernels with block loops call AC_INTERNAL_after_inner_block_loops after the inner two loops (see gen_x_inner_block_loops in stencilgen.c)
	if(has_block_loops(kernel_index) && !AC_CPU_BUILD)
		astnode_sprintf_postfix(compound_statement,"%s} } AC_INTERNAL_after_inner_block_loops(); }",compound_statement->postfix);
	else
		astnode_sprintf_postfix(compound_statement,"%s} } }",compound_statement->postfix);
	//TP: have extra loops because we have the loop inside the kernel
	if(AC_CPU_BUILD) astnode_sprintf_postfix(compound_statement,"%s} } }",compound_statement->postfix);
	//TP: the ballot after the block loops is only for the final warp reductions of the scalar reductions,
	//    profile reductions are written inside the loops with the ballot of !out_of_bounds
	if(has_block_loops(kernel_index)  && func_calls_reduce(fn_name) && has_scalar_reductions(kernel_index) && !AC_CPU_BUILD)
	{
#if AC_USE_HIP
	       astnode_sprintf_postfix(compound_statement,"%s AC_INTERNAL_active_threads = __ballot(1);",compound_statement->postfix);
#else
	       astnode_sprintf_postfix(compound_statement,"%s AC_INTERNAL_active_threads = __ballot_sync(0xffffffff,1);",compound_statement->postfix);
#endif
    		astnode_sprintf_postfix(compound_statement,"%s AC_INTERNAL_active_threads_are_contiguos = !(AC_INTERNAL_active_threads & (AC_INTERNAL_active_threads+1));",compound_statement->postfix);
    		//TP: if all threads are active can skip checks checking if target tid is active in reductions
    		astnode_sprintf_postfix(compound_statement,"%s AC_INTERNAL_all_threads_active = AC_INTERNAL_active_threads+1 == 0;",compound_statement->postfix);

		gen_all_final_reductions(compound_statement,kernel_index,false);
	}
	astnode_sprintf_postfix(compound_statement,"%s"
			"}"
	,compound_statement->postfix);
}




void
init_populate_in_func(const ASTNode* node, const string_vec names, int_vec* src)
{
	TRAVERSE_PREAMBLE_PARAMS(init_populate_in_func,names,src);
	if(!(node->type & NODE_FUNCTION_CALL)) return;
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	const int dfunc_index = str_vec_get_index(names,func_name);
	if(dfunc_index < 0) return;
	if(int_vec_contains(*src,dfunc_index))  return;
	push_int(src,dfunc_index);
}
void
init_populate_names(const ASTNode* node, funcs_calling_info* info, const NodeType func_type)
{
	if(node->type == NODE_TASKGRAPH_DEF) return;
	TRAVERSE_PREAMBLE_PARAMS(init_populate_names,info,func_type);
	if(!(node->type & func_type)) return;
	const char* name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	push(&info->names,name);
}

void
init_populate_calls(const ASTNode* node, funcs_calling_info* info, const NodeType func_type)
{
	if(node->type == NODE_TASKGRAPH_DEF) return;
	TRAVERSE_PREAMBLE_PARAMS(init_populate_calls,info,func_type);
	if(!(node->type & func_type)) return;
	const char* name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	const int index = str_vec_get_index(info->names,name);
	init_populate_in_func(node,info->names,&info->called_funcs[index]);
}



void
gen_calling_info(const ASTNode* root)
{
	memset(&calling_info,0,sizeof(calling_info));
	calling_info.called_funcs = malloc(sizeof(string_vec)*MAX_FUNCS);
	for(int i = 0; i < MAX_FUNCS; ++i) 
	{
		calling_info.called_funcs[i].data     = NULL;
		calling_info.called_funcs[i].size     = 0;
		calling_info.called_funcs[i].capacity = 0;
	}
	init_populate_names(root,&calling_info,NODE_DFUNCTION);
	init_populate_names(root,&calling_info,NODE_KFUNCTION);

	init_populate_calls(root,&calling_info,NODE_DFUNCTION);
	init_populate_calls(root,&calling_info,NODE_KFUNCTION);
	
        bool updated_calling_info = true;
        while(updated_calling_info)
        {
                updated_calling_info = false;
                for(size_t i = 0; i < calling_info.names.size; ++i)
                        for(size_t j = 0; j < calling_info.names.size; ++j)
                        {
                                if(!int_vec_contains(calling_info.called_funcs[i], j)) continue;
                                for(size_t k = 0; k < calling_info.called_funcs[j].size; ++k)
                                {
					const int child_index = calling_info.called_funcs[j].data[k];
                                        if(int_vec_contains(calling_info.called_funcs[i],child_index)) continue;
                                        push_int(&calling_info.called_funcs[i],child_index);
                                        updated_calling_info = true;
                                }
                        }
        }
	calling_info.topological_index = (int*)malloc(sizeof(int)*calling_info.names.size);
	memset(calling_info.topological_index,-1,sizeof(int)*calling_info.names.size);
	int topological_index = 0;	
	int last_index = -1;
	while(topological_index < (int)calling_info.names.size)
	{
		if(last_index == topological_index) fatal("Can't make progress in topological sort!\n");
		last_index = topological_index;
		for(size_t i = 0; i < calling_info.names.size; ++i)
		{
			if(calling_info.topological_index[i] != -1) continue;
			bool i_call_someone = false;
			for(size_t j = 0; j < calling_info.names.size; ++j)
			{
				if(i == j) continue;
				if(calling_info.topological_index[j] != -1) continue;
				i_call_someone |= int_vec_contains(calling_info.called_funcs[i],j);
			}
			if(!i_call_someone)
			{
				calling_info.topological_index[i] = topological_index;
				++topological_index;
			}
		}
	}
}

void
gen_kernel_postfixes(ASTNode* root, const bool gen_mem_accesses)
{
	gen_kernel_postfixes_recursive(root,gen_mem_accesses);
}
void
append_to_tail_node(ASTNode* tail_node, ASTNode* new_node)
{
	////printf("HMM: %d\n",tail_node->token == PROGRAM);
	while(tail_node->lhs) tail_node = tail_node->lhs;
	tail_node->lhs = new_node;
}

ASTNode*
get_tail_node(ASTNode* node)
{
	if(node->rhs) return get_tail_node(node->rhs);
	ASTNode* new_node = astnode_create(NODE_UNKNOWN,NULL,NULL);
	node->rhs = new_node;
	new_node->parent = node;
	return new_node;
}

//TP: assume(expr) as a statement in the body of a kernel (not in a conditional or a loop) declares that expr holds for every launch of the kernel.
//    expr is evaluated for each combination of the enum and bool input params of the kernel (see gen_kernel_num_of_combinations),
//    with the values of the enums, bools and const ints (e.g. the overrides of the run_consts in the runtime compilation).
//    The combinations for which expr is known to be false are never launched: their optimized kernels are still declared,
//    to keep the kernel enums the same in all of the builds, but they are left empty and launching one is a fatal error.
//    If expr can not be evaluated (e.g. depends on a run_const that is not overridden or on a real param) nothing is excluded.
//    The calls are removed from the code after this, so assume generates no code.
static string_vec assume_excluded_kernels = VEC_INITIALIZER;
static bool
is_assume_call_name(const char* name)
{
	return name && (!strcmp(name,"assume") || !strncmp(name,"assume_AC_MANGLED_NAME__",strlen("assume_AC_MANGLED_NAME__")));
}
static const char*
assume_call_name(const ASTNode* node)
{
	if(!(node->type & NODE_FUNCTION_CALL) || !node->lhs) return NULL;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
	return id ? id->buffer : NULL;
}
typedef struct
{
	bool known;
	double val;
} assume_value;
typedef struct
{
	const char* s;
	const string_vec* names;
	const string_vec* vals;
	int depth;
	bool error;
} assume_parser;
static assume_value assume_eval_str(const char* str, const string_vec* names, const string_vec* vals, const int depth);
static assume_value
assume_resolve(const char* name, const assume_parser* p)
{
	const assume_value unknown = {false,0};
	if(p->depth > 32) return unknown;
	if(p->names)
	{
		for(size_t i = 0; i < p->names->size; ++i)
			if(!strcmp(p->names->data[i],name)) return assume_eval_str(p->vals->data[i],NULL,NULL,p->depth+1);
	}
	if(!strcmp(name,"true"))  return (assume_value){true,1};
	if(!strcmp(name,"false")) return (assume_value){true,0};
	for(size_t i = 0; i < e_info.names.size; ++i)
	{
		assume_value val = {true,-1};
		for(size_t j = 0; j < e_info.options[i].size; ++j)
		{
			//TP: the values of the options without an explicit value follow the previous one
			if(e_info.values[i].data[j])
				val = assume_eval_str(e_info.values[i].data[j],NULL,NULL,p->depth+1);
			else
				++val.val;
			if(!strcmp(e_info.options[i].data[j],name)) return val;
		}
	}
	//TP: the values of run_consts are placeholders before the runtime compilation, so only const ints
	for(size_t i = 0; i < const_ints.size; ++i)
		if(!strcmp(const_ints.data[i],name)) return assume_eval_str(const_int_values.data[i],NULL,NULL,p->depth+1);
	return unknown;
}
static void
assume_skip_space(assume_parser* p)
{
	while(*p->s == ' ' || *p->s == '\t' || *p->s == '\n') ++p->s;
}
static bool
assume_accept(assume_parser* p, const char* op)
{
	assume_skip_space(p);
	const size_t len = strlen(op);
	if(strncmp(p->s,op,len)) return false;
	//TP: do not take the < of <= etc.
	if(len == 1 && strchr("<>=!&|",op[0]) && (p->s[1] == '=' || (p->s[1] == op[0] && strchr("&|",op[0])))) return false;
	p->s += len;
	return true;
}
static assume_value assume_parse_or(assume_parser* p);
static assume_value
assume_parse_primary(assume_parser* p)
{
	const assume_value unknown = {false,0};
	assume_skip_space(p);
	if(assume_accept(p,"("))
	{
		const assume_value res = assume_parse_or(p);
		if(!assume_accept(p,")")) p->error = true;
		return res;
	}
	if(isdigit((unsigned char)*p->s) || *p->s == '.')
	{
		char* end;
		const double val = strtod(p->s,&end);
		p->s = end;
		//TP: suffixes of literals, e.g. 1.0f
		while(isalpha((unsigned char)*p->s)) ++p->s;
		return (assume_value){true,val};
	}
	if(isalpha((unsigned char)*p->s) || *p->s == '_')
	{
		const char* start = p->s;
		while(isalnum((unsigned char)*p->s) || *p->s == '_' || *p->s == '.') ++p->s;
		char name[4096];
		const size_t len = (size_t)(p->s-start) < sizeof(name)-1 ? (size_t)(p->s-start) : sizeof(name)-1;
		memcpy(name,start,len);
		name[len] = '\0';
		assume_skip_space(p);
		//TP: function calls, array accesses etc. are not evaluated
		if(*p->s == '(' || *p->s == '[')
		{
			p->error = true;
			return unknown;
		}
		return assume_resolve(name,p);
	}
	p->error = true;
	return unknown;
}
static assume_value
assume_parse_unary(assume_parser* p)
{
	if(assume_accept(p,"!"))
	{
		const assume_value v = assume_parse_unary(p);
		return (assume_value){v.known,!v.val};
	}
	if(assume_accept(p,"-"))
	{
		const assume_value v = assume_parse_unary(p);
		return (assume_value){v.known,-v.val};
	}
	if(assume_accept(p,"+")) return assume_parse_unary(p);
	return assume_parse_primary(p);
}
static assume_value
assume_parse_mul(assume_parser* p)
{
	assume_value res = assume_parse_unary(p);
	while(!p->error)
	{
		int op = 0;
		if(assume_accept(p,"*")) op = '*';
		else if(assume_accept(p,"/")) op = '/';
		else if(assume_accept(p,"%")) op = '%';
		else break;
		const assume_value rhs = assume_parse_unary(p);
		res.known = res.known && rhs.known && !(op != '*' && rhs.val == 0);
		if(!res.known) continue;
		if(op == '*') res.val *= rhs.val;
		else if(op == '/') res.val /= rhs.val;
		else res.val = (double)((long long)res.val % (long long)rhs.val);
	}
	return res;
}
static assume_value
assume_parse_add(assume_parser* p)
{
	assume_value res = assume_parse_mul(p);
	while(!p->error)
	{
		int op = 0;
		if(assume_accept(p,"+")) op = '+';
		else if(assume_accept(p,"-")) op = '-';
		else break;
		const assume_value rhs = assume_parse_mul(p);
		res.known = res.known && rhs.known;
		res.val = op == '+' ? res.val + rhs.val : res.val - rhs.val;
	}
	return res;
}
static assume_value
assume_parse_cmp(assume_parser* p)
{
	assume_value res = assume_parse_add(p);
	while(!p->error)
	{
		const char* ops[] = {"<=",">=","==","!=","<",">"};
		int op = -1;
		for(int i = 0; i < 6 && op < 0; ++i)
			if(assume_accept(p,ops[i])) op = i;
		if(op < 0) break;
		const assume_value rhs = assume_parse_add(p);
		const double a = res.val, b = rhs.val;
		const bool vals[] = {a <= b, a >= b, a == b, a != b, a < b, a > b};
		res = (assume_value){res.known && rhs.known, vals[op]};
	}
	return res;
}
static assume_value
assume_parse_and(assume_parser* p)
{
	assume_value res = assume_parse_cmp(p);
	while(!p->error && assume_accept(p,"&&"))
	{
		const assume_value rhs = assume_parse_cmp(p);
		//TP: false && unknown is false
		if((res.known && !res.val) || (rhs.known && !rhs.val)) res = (assume_value){true,0};
		else res = (assume_value){res.known && rhs.known,1};
	}
	return res;
}
static assume_value
assume_parse_or(assume_parser* p)
{
	assume_value res = assume_parse_and(p);
	while(!p->error && assume_accept(p,"||"))
	{
		const assume_value rhs = assume_parse_and(p);
		//TP: true || unknown is true
		if((res.known && res.val) || (rhs.known && rhs.val)) res = (assume_value){true,1};
		else res = (assume_value){res.known && rhs.known,0};
	}
	return res;
}
static assume_value
assume_eval_str(const char* str, const string_vec* names, const string_vec* vals, const int depth)
{
	assume_parser p = {str,names,vals,depth,false};
	const assume_value res = assume_parse_or(&p);
	assume_skip_space(&p);
	if(p.error || *p.s != '\0') return (assume_value){false,0};
	return res;
}
static bool
in_conditional_or_loop(const ASTNode* node, const ASTNode* kernel)
{
	for(const ASTNode* parent = node->parent; parent && parent != kernel; parent = parent->parent)
	{
		if(parent->type & NODE_IF) return true;
		const ASTNode* head = parent->lhs && parent->lhs->lhs ? parent->lhs->lhs : NULL;
		if(head && head->buffer && (!strcmp(head->buffer,"for") || !strcmp(head->buffer,"while"))) return true;
	}
	return false;
}
static void
get_kernel_assumes(const ASTNode* node, const ASTNode* kernel, node_vec* dst)
{
	if(node->lhs) get_kernel_assumes(node->lhs,kernel,dst);
	if(node->rhs) get_kernel_assumes(node->rhs,kernel,dst);
	if(!is_assume_call_name(assume_call_name(node))) return;
	if(in_conditional_or_loop(node,kernel))
		fatal("assume can only be used as a statement in the body of a kernel, not in a conditional or a loop: %s\n",combine_all_new(node));
	push_node(dst,node);
}
//TP: the kernels and the expressions of their assumes, collected before the calls are removed.
//    The calls have to be removed before the combinations are generated since the input params used only in assume
//    should not become combinatorial params of the kernel
static string_vec assume_kernels = VEC_INITIALIZER;
static string_vec assume_exprs   = VEC_INITIALIZER;
static void
collect_assumes(const ASTNode* node)
{
	if(node->lhs) collect_assumes(node->lhs);
	if(node->rhs) collect_assumes(node->rhs);
	if(!(node->type & NODE_KFUNCTION)) return;
	const char* kernel_name = get_node(NODE_FUNCTION_ID,node)->buffer;
	if(strstr(kernel_name,"___optimized_") || strstr(kernel_name,"MONOMORPHIZED")) return;
	node_vec assumes = VEC_INITIALIZER;
	get_kernel_assumes(node,node,&assumes);
	for(size_t i = 0; i < assumes.size; ++i)
	{
		const ASTNode* call = assumes.data[i];
		if(!call->rhs) fatal("assume needs an argument in %s\n",kernel_name);
		push(&assume_kernels,kernel_name);
		push(&assume_exprs,intern(combine_all_new(call->rhs)));
	}
	free_node_vec(&assumes);
}
static void
gen_assume_exclusions(const param_combinations combinations, const string_vec user_kernels_with_input_params, string_vec* const user_kernel_combinatorial_params)
{
	for(size_t kernel_index = 0; kernel_index < user_kernels_with_input_params.size; ++kernel_index)
	{
	const char* kernel_name = user_kernels_with_input_params.data[kernel_index];
	if(str_vec_get_index(assume_kernels,kernel_name) < 0 || user_kernel_combinatorial_params[kernel_index].size == 0) continue;
	const string_vec names = user_kernel_combinatorial_params[kernel_index];
	int num_excluded = 0;
	for(int i = 0; i < combinations.nums[kernel_index]; ++i)
	{
		const string_vec vals = combinations.vals[kernel_index + MAX_KERNELS*i];
		for(size_t j = 0; j < assume_kernels.size; ++j)
		{
			if(assume_kernels.data[j] != kernel_name) continue;
			const assume_value res = assume_eval_str(assume_exprs.data[j],&names,&vals,0);
			if(res.known && !res.val)
			{
				push(&assume_excluded_kernels,sprintf_intern("%s___optimized_%d",kernel_name,i));
				++num_excluded;
				break;
			}
		}
	}
	if(num_excluded == combinations.nums[kernel_index])
		fatal("assume excludes all of the %d input param combinations of %s\n",num_excluded,kernel_name);
	if(num_excluded > 0)
		printf("assume: %s: %d of %d input param combinations excluded\n",kernel_name,num_excluded,combinations.nums[kernel_index]);
	}
}
static bool
is_assume_excluded(const char* optimized_kernel_name)
{
	return str_vec_contains(assume_excluded_kernels,intern(optimized_kernel_name));
}
static void
remove_assume_calls(ASTNode* node)
{
	if(node->lhs) remove_assume_calls(node->lhs);
	if(node->rhs) remove_assume_calls(node->rhs);
	if(!is_assume_call_name(assume_call_name(node))) return;
	//TP: remove the whole statement (also the ;)
	while(node->parent && !(node->parent->type & (NODE_STATEMENT_LIST_HEAD | NODE_BEGIN_SCOPE | NODE_FUNCTION))
	      && ((node->parent->lhs == node && !node->parent->rhs) || (node->parent->rhs == node && !node->parent->lhs)))
		node = node->parent;
	set_buffers_empty(node);
	node->lhs = NULL;
	node->rhs = NULL;
	node->type = NODE_UNKNOWN;
	node->token = 0;
}
void
gen_optimized_kernel_decls(ASTNode* node, const param_combinations combinations, const string_vec user_kernels_with_input_params,string_vec* const user_kernel_combinatorial_params, ASTNode* tail_node)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_optimized_kernel_decls,combinations,user_kernels_with_input_params,user_kernel_combinatorial_params,tail_node);
	if(!(node->type & NODE_KFUNCTION))
		return;
	const int kernel_index = str_vec_get_index(user_kernels_with_input_params,get_node(NODE_FUNCTION_ID,node)->buffer);
	if(kernel_index == -1)
		return;
	string_vec combination_params = user_kernel_combinatorial_params[kernel_index];
	if(combination_params.size == 0)
		return;
	ASTNode* head = astnode_create(NODE_UNKNOWN,NULL,NULL);
	node_vec optimized_decls = VEC_INITIALIZER;
	//TP: in the build-time run for runtime compilation (RUNTIME_COMPILATION) the kernels are never launched:
	//    at startup the library is compiled again with the actual parameters and that one is loaded (acCompile, acLoadLibrary).
	//    So the optimized kernels are only declared there (the headers stay the same) without copying the body of the kernel
	//    for each combination, which for large kernels with many combinations takes gigabytes in all the passes after this
	//    The same for the combinations excluded by assume (see gen_assume_exclusions_base)
	const char* kernel_name = get_node(NODE_FUNCTION_ID,node)->buffer;
	ASTNode* compound_statement = node->rhs ? node->rhs->rhs : NULL;
	ASTNode* body = compound_statement ? compound_statement->lhs : NULL;
	for(int i = 0; i < combinations.nums[kernel_index]; ++i)
	{
		const bool empty = RUNTIME_COMPILATION || is_assume_excluded(sprintf_intern("%s___optimized_%d",kernel_name,i));
		if(compound_statement) compound_statement->lhs = empty ? NULL : body;
		ASTNode* new_node = astnode_dup(node,NULL);
		make_ids_unique(new_node);
		ASTNode* function_id = (ASTNode*) get_node(NODE_FUNCTION_ID,new_node->lhs);
		astnode_sprintf(function_id,"%s___optimized_%d",get_node(NODE_FUNCTION_ID,node)->buffer,i);
		push_node(&optimized_decls,new_node);
	}
	if(compound_statement) compound_statement->lhs = body;
	ASTNode* declarations = build_list_node(optimized_decls,"");
	//TP: build_list_node duplicates the nodes
	for(size_t i = 0; i < optimized_decls.size; ++i) astnode_destroy((ASTNode*)optimized_decls.data[i]);
	free_node_vec(&optimized_decls);
	head->rhs = declarations;
	append_to_tail_node(tail_node,head);
}
//TP: representatives maps the combination i of a kernel to the index of the optimized kernel launched for it (see dedup_optimized_kernels).
//    If NULL every combination is launched with its own optimized kernel
void
gen_kernel_ifs_base(ASTNode* node, const param_combinations combinations, const string_vec user_kernels_with_input_params,string_vec* const user_kernel_combinatorial_params, const int* representatives)
{
	if(node->lhs)
		gen_kernel_ifs_base(node->lhs,combinations,user_kernels_with_input_params,user_kernel_combinatorial_params,representatives);
	if(node->rhs)
		gen_kernel_ifs_base(node->rhs,combinations,user_kernels_with_input_params,user_kernel_combinatorial_params,representatives);
	if(!(node->type & NODE_KFUNCTION))
		return;
	const char* kernel_name = get_node(NODE_FUNCTION_ID,node)->buffer;
	//TP: in generate the optimized and monomorphized kernels exist, they are not dispatched to further
	if(strstr(kernel_name,"___optimized_") || strstr(kernel_name,"MONOMORPHIZED")) return;
	const int kernel_index = str_vec_get_index(user_kernels_with_input_params,kernel_name);
	if(kernel_index == -1)
		return;
	string_vec combination_params = user_kernel_combinatorial_params[kernel_index];
	if(combination_params.size == 0)
		return;
	FILE* fp = fopen("user_kernels_ifs.h","a");
	FILE* fp_defs = representatives ? NULL : fopen("user_defines.h","a");
	for(int i = 0; i < combinations.nums[kernel_index]; ++i)
	{
		string_vec combination_vals = combinations.vals[kernel_index + MAX_KERNELS*i];
		fprintf(fp,"if(kernel_enum == %s ",kernel_name);
		for(size_t j = 0; j < combination_vals.size; ++j)
		{
			fprintf(fp, " && kernel_input_params.%s.%s ==  %s ",kernel_name,combination_params.data[j],combination_vals.data[j]);
		}
		if(fp_defs) fprintf(fp_defs,"%s___optimized_%d,",kernel_name,i);
		if(is_assume_excluded(sprintf_intern("%s___optimized_%d",kernel_name,i)))
		{
			fprintf(fp,
				")\n{\n"
				"\tfprintf(stderr,\"Astaroth DSL fatal error: %s was launched with input params excluded by assume in it\\n\");\n"
				"\tfflush(stderr);\n"
				"\texit(EXIT_FAILURE);\n}\n"
			,kernel_name);
			continue;
		}

		fprintf(fp,
				")\n{\n"
				"\treturn %s___optimized_%d;\n}\n"
		,kernel_name,representatives ? representatives[kernel_index + MAX_KERNELS*i] : i);
	}
	
	fclose(fp);
	if(fp_defs)
	{
		fprintf(fp_defs,"}\n");
		fclose(fp_defs);
	}
}

typedef struct
{
	string_vec* kernel_combinatorial_params;
	string_vec kernels_with_input_params;
	param_combinations params;
} combinatorial_params_info;

combinatorial_params_info
get_combinatorial_params_info(const ASTNode* root)
{
  string_vec* user_kernel_combinatorial_params = malloc(sizeof(string_vec)*MAX_KERNELS);
  memset(user_kernel_combinatorial_params,0,MAX_KERNELS*sizeof(string_vec));
  string_vec user_kernels_with_input_params = VEC_INITIALIZER;
  int* nums = malloc(sizeof(int)*MAX_KERNELS);
  memset(nums,0,sizeof(int)*MAX_KERNELS);
  string_vec* vals = malloc(sizeof(string_vec)*MAX_KERNELS*MAX_COMBINATIONS);
  param_combinations param_in = {nums, vals};
  gen_kernel_num_of_combinations(root,param_in,&user_kernels_with_input_params,user_kernel_combinatorial_params);
  return (combinatorial_params_info){user_kernel_combinatorial_params, user_kernels_with_input_params, param_in};
}

void
free_combinatorial_params_info(combinatorial_params_info* info)
{
  free_str_vec(&info->kernels_with_input_params);
  free(info->params.vals);
  for(int i = 0; i < MAX_KERNELS; ++i)
	  free_str_vec(&info->kernel_combinatorial_params[i]);
}
void
gen_kernel_ifs(ASTNode* root, const bool optimize_input_params)
{
	FILE* fp = fopen("user_kernels_ifs.h","w");
	fclose(fp);
	assume_excluded_kernels.size = 0;
	assume_kernels.size = 0;
	assume_exprs.size = 0;
	collect_assumes(root);
	remove_assume_calls(root);
	if(!optimize_input_params) return;
	//TP: should be in reset_all_files but does not work for some reason
        combinatorial_params_info info = get_combinatorial_params_info(root);
	gen_assume_exclusions(info.params,info.kernels_with_input_params,info.kernel_combinatorial_params);
 	gen_kernel_ifs_base(root,info.params,info.kernels_with_input_params,info.kernel_combinatorial_params,NULL);
        free_combinatorial_params_info(&info);
}

void
replace_boolean_dconsts_in_optimized(ASTNode* node, const string_vec* vals, string_vec user_kernels_with_input_params, string_vec* user_kernel_combinatorial_params)
{
	if(node->lhs)
		replace_boolean_dconsts_in_optimized(node->lhs,vals,user_kernels_with_input_params,user_kernel_combinatorial_params);
	if(node->rhs)
		replace_boolean_dconsts_in_optimized(node->rhs,vals,user_kernels_with_input_params,user_kernel_combinatorial_params);
	if(node->token != IDENTIFIER || !node->buffer) return;
  	if(!check_symbol(NODE_VARIABLE_ID, node->buffer, BOOL_STR, DCONST_STR)) return;
	const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
	if(!function) return;
	const ASTNode* fn_identifier = get_node_by_token(IDENTIFIER,function->lhs);
	const int combinations_index = get_suffix_int(fn_identifier->buffer,"___optimized_");
	const char* kernel_name = remove_suffix_intern(fn_identifier->buffer,"___optimized_");
	const int kernel_index = str_vec_get_index(user_kernels_with_input_params,kernel_name);
	if(combinations_index == -1)
		return;
	const string_vec combinations = vals[kernel_index + MAX_KERNELS*combinations_index];
	const int param_index = str_vec_get_index(user_kernel_combinatorial_params[kernel_index],node->buffer);
	if(param_index < 0) return;
	astnode_sprintf(node,"%s",combinations.data[param_index]);
	node->lhs = NULL;
	node->rhs = NULL;
}
void
gen_kernel_input_params(ASTNode* node, const string_vec* vals, string_vec user_kernels_with_input_params, string_vec* user_kernel_combinatorial_params, const bool gen_mem_accesses)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_kernel_input_params,vals,user_kernels_with_input_params,user_kernel_combinatorial_params,gen_mem_accesses);
	if(!(node->type & NODE_INPUT && node->buffer))
		return;
	const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
	if(!function) return;
	const ASTNode* fn_identifier = get_node_by_token(IDENTIFIER,function->lhs);
	const int combinations_index = get_suffix_int(fn_identifier->buffer,"___optimized_");
	const char* kernel_name = remove_suffix_intern(fn_identifier->buffer,"___optimized_");
	if(strstr(kernel_name,"MONOMORPHIZED")) return;
	const int kernel_index = str_vec_get_index(user_kernels_with_input_params,intern(kernel_name));
	const char* type = get_expr_type(node);
	if(combinations_index == -1)
	{
		if(type && strstr(type,"*") && gen_mem_accesses)
		{
			const char* datatype_scalar = remove_substring_intern(type,MULT_STR);
			astnode_sprintf(node,"AC_INTERNAL_run_const_%s_array_here",datatype_scalar);
			return;
		}
		{
			if(node->prefix != NULL) fatal("Need prefix to be NULL!\n");
			astnode_sprintf_prefix(node,"vba.kernel_input_params.%s.",kernel_name);
		}
		return;
	}
	if(kernel_index == -1)
	{
		if(node->prefix != NULL) fatal("Need prefix to be NULL!\n");
		astnode_sprintf(node,"vba.kernel_input_params.%s.",kernel_name);
		return;
	}
	const string_vec combinations = vals[kernel_index + MAX_KERNELS*combinations_index];
	const int param_index = str_vec_get_index(user_kernel_combinatorial_params[kernel_index],node->buffer);
	if(param_index < 0)
	{
		//TP: same as for the non-optimized kernels: in the analysis the pointer params are NULL so read the stand-in array instead
		if(type && strstr(type,"*") && gen_mem_accesses)
		{
			const char* datatype_scalar = remove_substring_intern(type,MULT_STR);
			astnode_sprintf(node,"AC_INTERNAL_run_const_%s_array_here",datatype_scalar);
			return;
		}
		if(node->prefix != NULL) fatal("Need prefix to be NULL!\n");
		astnode_sprintf_prefix(node,"vba.kernel_input_params.%s.",kernel_name);
		return;
	}
	astnode_sprintf(node->parent->parent->parent,"%s",combinations.data[param_index]);
	node->parent->parent->parent->infix= NULL;
	node->parent->parent->parent->lhs = NULL;
	node->parent->parent->parent->rhs = NULL;
}
static void
check_for_undeclared_use_in_range(const ASTNode* node)
{
	  const ASTNode* range_node = get_parent_node_by_token(RANGE,node);
	  if(range_node)
	  {
		const ASTNode* func = get_parent_node(NODE_FUNCTION,node);
		if(func)
		{
			fatal("Undeclared variable or function used on a range expression\n"
					"Range: %s\n"
					"Var: %s\n"
					"In function: %s\n"
					"\n"
					,combine_all_new(range_node),node->buffer
					,get_node_by_token(IDENTIFIER,func)->buffer);
		}
		else
		{
			fatal("Undeclared variable or function used on a range expression\n"
					"Range: %s\n"
					"Var: %s\n"
					"\n"
					,combine_all_new(range_node),node->buffer);
		}
	  }
}	
static void
check_for_undeclared_use_in_assignment(const ASTNode* node)
{
	
	  const bool used_in_assignment = is_right_child(NODE_ASSIGNMENT,node);
	  if(used_in_assignment)
	  {
		  const ASTNode* func = get_parent_node(NODE_FUNCTION,node);
		  const char* assignment = combine_all_new(get_parent_node(NODE_ASSIGNMENT,node));
		  if(func)
		  {
		  	fatal(
				"Undeclared variable or function used on the right hand side of an assignment\n"
				"Assignment: %s\n"
				"Var: %s\n"
				"In function: %s\n"
				"\n"
					  ,assignment
					  ,node->buffer
					  ,get_node_by_token(IDENTIFIER,func)->buffer
				);
		  }
		  else
		  {
		  	fatal(
				"Undeclared variable or function used on the right hand side of an assignment\n"
				"Assignment: %s\n"
				"Var: %s\n"
				"\n"
					  ,assignment
					  ,node->buffer
				);
		  }
	  }
}
bool
add_auto(const ASTNode* node)
{
	return !get_parent_node_exclusive(NODE_STENCIL, node) &&
                 !(node->type & NODE_MEMBER_ID) &&
                 !(node->type & NODE_INPUT) &&
		 !(node->no_auto) &&
		 !(is_user_enum_option(node->buffer)) &&
		 !(strstr(node->buffer,"AC_INTERNAL_d_")) &&
		 !(strstr(node->buffer,"AC_INTERNAL_gmem_"));
}
static void
check_for_undeclared_conditional(const ASTNode* node)
{

         const bool used_in_conditional = is_left_child(NODE_IF,node);
         if(used_in_conditional)
                 fatal(
                       "Undeclared variable or function used on in a conditional\n"
                       "Conditional: %s\n"
                       "Var: %s\n"
                       "\n"
                                 ,combine_all_new(get_parent_node(NODE_IF,node)->lhs),node->buffer
                       );
}
static void
check_for_undeclared(const ASTNode* node)
{
	if(add_auto(node))
	{
	 check_for_undeclared_use_in_range(node);
	 check_for_undeclared_use_in_assignment(node);
	 check_for_undeclared_conditional(node);
	}

}

static void
set_kernel_prefix(const bool mem_accesses)
{
	if(mem_accesses)
	{
		KERNEL_NAME_PREFIX = KERNEL_NAME_PREFIX_ANALYSIS;
	}
	else
	{
		KERNEL_NAME_PREFIX = KERNEL_NAME_PREFIX_DEFAULT;
	}
}

static void
translate_buffer_body(FILE* stream, const ASTNode* node, const bool to_DSL)
{
  if (stream && node->buffer) {
    const Symbol* symbol = symboltable_lookup(node->buffer);
    if (symbol && symbol->type & NODE_VARIABLE_ID && str_vec_contains(symbol->tqualifiers,DCONST_STR))
    {
      if(!strstr(symbol->tspecifier,"*") && !strstr(symbol->tspecifier,"AcArray"))
      {
	if(to_DSL) fprintf(stream, "%s", node->buffer);
	else       fprintf(stream, "DCONST(%s)", node->buffer);
      }
      else
      {
	if(to_DSL) fprintf(stream, "%s", node->buffer);
	else       fprintf(stream, "(%s)", node->buffer);
      }
    }
    else if (symbol && symbol->type & NODE_VARIABLE_ID && str_vec_contains(symbol->tqualifiers,RUN_CONST_STR))
    {
      if(to_DSL) fprintf(stream, "%s", node->buffer);
      else       fprintf(stream, "RCONST(%s)", node->buffer);
    }
    else if(symbol && symbol->tspecifier == KERNEL_STR)
    {
	   if(to_DSL) fprintf(stream,"%s",node->buffer);
	   else       
	   {
             fprintf(stream,"%s_%s", KERNEL_NAME_PREFIX, node->buffer);
	   }
    }
    else
    {
      if(to_DSL) 
      {
      	fprintf(stream, "%s", remove_suffix_intern(node->buffer,"_AC_MANGLED"));
      }
      else
      {
	//TP: type specifiers of casts are not translated elsewhere, f.ex. Profile<Z>(i) --> Profile (i) since Profile<Z> is not a valid C++ type
	//(the cast rule in ac.y unsets NODE_TSPEC so check for the CAST token instead)
	const ASTNode* tspec = node->parent;
	const bool is_cast_type = tspec && tspec->parent && tspec->parent->token == CAST && tspec->parent->lhs == tspec;
      	fprintf(stream, "%s", is_cast_type ? type_output(node->buffer) : node->buffer);
      }
    }
  }
}
static void
output_qualifiers(FILE* stream, const ASTNode* node, const char** tqualifiers, const size_t n_tqualifiers)
{
        const ASTNode* is_dconst = get_parent_node_exclusive(NODE_DCONST, node);
        if (is_dconst)
          fprintf(stream, "__device__ ");

        if (n_tqualifiers)
	  for(size_t i=0; i<n_tqualifiers;++i)
	  {
		if(tqualifiers[i] != NO_SWAP_STR && tqualifiers[i] != BOUNDCOND_STR && tqualifiers[i] != FIXED_BOUNDARY_STR && tqualifiers[i] != ELEMENTAL_STR && tqualifiers[i] != UTILITY_STR)
          		fprintf(stream, "%s ", tqualifiers[i]);
	  }
}
typedef struct
{
	const char* id;
	int token;
} tspecifier;

string_vec
get_array_elem_size(const char* arr_type_in)
{
	string_vec res = VEC_INITIALIZER;
	if(n_occurances(arr_type_in,'<') != 1)
	{
		push(&res,intern(arr_type_in));
		return res;
	}
	//TP: AcArray<elem,d0,d1,...,dN>: skip the element type, collect every dimension
	const char* p = strchr(arr_type_in,'<') + 1;
	int depth = 0;
	while(*p && !(depth == 0 && (*p == ',' || *p == '>')))
	{
		if(*p == '(') ++depth;
		else if(*p == ')') --depth;
		++p;
	}
	while(*p == ',')
	{
		++p;
		while(*p == ' ') ++p;
		const char* start = p;
		depth = 0;
		while(*p && !(depth == 0 && (*p == ',' || *p == '>')))
		{
			if(*p == '(') ++depth;
			else if(*p == ')') --depth;
			++p;
		}
		const char* end = p;
		while(end > start && end[-1] == ' ') --end;
		char* tmp = strndup(start, end-start);
		push(&res,intern(tmp));
		free(tmp);
	}
	return res;
}


const char*
output_specifier(FILE* stream, const tspecifier tspec, const ASTNode* node)
{
	const char* res = NULL;
	const char* tspecifier_out = NULL;
        if (tspec.id)
	{
	  tspecifier_out = tspec.id;
        }
        else if (add_auto(node))
	{
	  const bool is_reference = tspecifier_out && tspecifier_out[strlen(tspecifier_out)-1] == '&';
	  if(node->expr_type)
	  {
		tspecifier_out = node->expr_type;
	  }
	  if(!is_reference && node->is_constexpr && !(node->type & NODE_FUNCTION_ID)) 
	  {
		if(tspecifier_out == HALF_STR)
		  fprintf(stream, " const ");
	        else
		  fprintf(stream, " constexpr ");
	  }
	  if(!node->expr_type) fprintf(stream, "auto ");
	}
	if(tspecifier_out)
	{
	  const bool is_reference = tspecifier_out[strlen(tspecifier_out)-1] == '&';
          //TP: the pointer view is only internally used to mark arrays. for now simple lower to auto
	  if(tspecifier_out[strlen(tspecifier_out)-1] == '*' || tspecifier_out[strlen(tspecifier_out)-2] == '*')
            fprintf(stream, "%s%s ", "auto", is_reference ? "&" : "");
	  //TP: Hacks
	  else if(strstr(tspecifier_out,"WITH_INLINE"))
            fprintf(stream, "%s%s ", "auto", is_reference ? "&" : "");
	  else if(strstr(tspecifier_out,"AcArray"))
	  {
		  if(is_reference)
		  {
			  fprintf(stream, "auto& ");
		  }
		  else
		  {
		  	fprintf(stream, "%s ", get_array_elem_type(tspecifier_out));
		  	string_vec sizes = get_array_elem_size(tspecifier_out);
			//TP: all dims are emitted here; the declarator's array accesses are stripped
			//    in transform_arrays_to_std_arrays_in_func
			//TP: pad zero-length dims to 1: zero-sized arrays are not valid C++
			//    (template deduction on T(&)[N1][N2] fails) and some CUDA compilers reject them
			res = "";
			for(size_t i = 0; i < sizes.size; ++i)
			{
				if(!strcmp(sizes.data[i],"0"))
				{
				  res = sprintf_intern("%s[1]",res);
				}	
				else
				{
				  res = sprintf_intern("%s[%s]",res,sizes.data[i]);
				}
			}
			free_str_vec(&sizes);
		  }
	  }
	  else if(tspecifier_out != KERNEL_STR)
	  {
            fprintf(stream, "%s ", type_output(tspecifier_out));
	  }
	}
	return res;
}

tspecifier
get_tspec(const ASTNode* decl)
{
      if(!decl) return (tspecifier){NULL, 0};
      const ASTNode* tspec_node = get_node(NODE_TSPEC, decl);
      if(!tspec_node || !tspec_node->lhs) return (tspecifier){NULL,0};
      return 
	     (tspecifier)
	      {
		      tspec_node->lhs->buffer,
		      tspec_node->lhs->token
	      };
}
size_t
get_qualifiers(const ASTNode* decl, const char** tqualifiers)
{
      if(!decl) return 0;
      const ASTNode* tqual_node = get_node(NODE_TQUAL, decl);
      if(!tqual_node || !tqual_node->lhs) return 0;
      const ASTNode* tqual_list_node = tqual_node->parent;
      while(tqual_list_node->parent->rhs && tqual_list_node->parent->rhs->type & NODE_TQUAL) tqual_list_node = tqual_list_node->parent;
      node_vec tquals = get_nodes_in_list(tqual_list_node);
      size_t n_tqualifiers = 0;
      for(size_t i = 0; i < tquals.size; ++i)
      {
              tqualifiers[n_tqualifiers] = tquals.data[i]->lhs->buffer;
              ++n_tqualifiers;
      }
      free_node_vec(&tquals);
      return n_tqualifiers;
}
static void
check_for_shadowing(const ASTNode* node)
{
    if(symboltable_lookup_surrounding_scope(node->buffer)  && is_right_child(NODE_DECLARATION,node) && get_node(NODE_TSPEC,get_parent_node(NODE_DECLARATION,node)->lhs))
    {
      // Do not allow shadowing.
      //
      // Note that if we want to allow shadowing, then the symbol table must
      // be searched in reverse order
      fprintf(stderr,
              "Error! Symbol '%s' already present in symbol table. Shadowing "
              "is not allowed.\n",
	       node->buffer
              );
      exit(EXIT_FAILURE);
      assert(0);
    }
}

bool
is_enum_option(const char* var)
{
	for(size_t i = 0; i < e_info.names.size; ++i)
		if (str_vec_contains(e_info.options[i],var)) return true;
	return false;
}

void
refresh_current_hashmap()
{
    hashmap_destroy(&symbol_table_hashmap[current_nest]);
    //TP: this is called for every scope that is entered and most scopes have only few symbols,
    //    so start small since allocating and zeroing a large hashmap each time is costly. The hashmap grows if needed
    const unsigned initial_size = 32;
    hashmap_create(initial_size, &symbol_table_hashmap[current_nest]);
}
const char* 
add_to_symbol_table(const ASTNode* node, const NodeType exclude, FILE* stream, bool do_checks, const ASTNode* decl, const char* postfix, const bool skip_global_dup_check, const bool skip_shadowing_check)
{
  const char* res = NULL;
  if (node->buffer && node->token == IDENTIFIER && !(node->type & exclude)) {
    if (do_checks && !skip_shadowing_check) check_for_shadowing(node);
    if (!symboltable_lookup(node->buffer)) {
      const char* tqualifiers[MAX_ID_LEN];
      size_t n_tqualifiers = get_qualifiers(decl,tqualifiers);
      tspecifier tspec = get_tspec(decl);


      if (stream) {
	output_qualifiers(stream,node,tqualifiers,n_tqualifiers);
	res = output_specifier(stream,tspec,node);
      }
      if (!(node->type & NODE_MEMBER_ID))
      {
	if(!is_enum_option(node->buffer))
        	add_symbol_base(node->type, tqualifiers, n_tqualifiers, tspec.id,  node->buffer, postfix);
        if(!tspec.id && do_checks) check_for_undeclared(node);
      }
    }
   else if(do_checks && !skip_global_dup_check && current_nest == 0)
   {
         if(node->type & NODE_FUNCTION_ID)
         {
                 if(symboltable_lookup(node->buffer)->tspecifier == STENCIL_STR)
                      fatal("Multiple declarations of '%s'\n",node->buffer);
                 else if(get_tspec(decl).id == STENCIL_STR)
                      fatal("Multiple declarations of '%s'\n",node->buffer);
         }
         else
              fatal("Multiple declarations of '%s'\n",node->buffer);

   }
  }
  return res;
}
//static bool
//is_left_child_of(const ASTNode* parent, const ASTNode* node_to_search)
//{
//	if(!parent) return false;
//	if(!parent->lhs) return false;
//	return get_node_by_id(node_to_search->id,parent->lhs) != NULL;
//}
void
rename_scoped_variables_base(ASTNode* node, const ASTNode* decl, const ASTNode* func_body, const bool lhs_of_func_body, const bool lhs_of_func_call, bool child_of_enum, bool skip_shadowing_check, bool skip_dup_check)
{
  FILE* stream = NULL;
  const bool do_checks = true;
  const NodeType exclude = 0;
  if(node->type == NODE_STRUCT_DEF) return;
  if(node->type == NODE_TASKGRAPH_DEF) return;
  if(node->type & NODE_DECLARATION) decl = node;
  if(node->parent && node->parent->type & NODE_FUNCTION && node->parent->rhs->id == node->id) func_body = node;
  child_of_enum |= (node->type & NODE_ENUM_DEF);
  if(node->type & NODE_ARRAY_ACCESS) skip_shadowing_check = true;
  // Do not translate tqualifiers or tspecifiers immediately
  if (node->parent &&
      (node->parent->type & NODE_TQUAL || node->parent->type & NODE_TSPEC))
    	return;

  // Prefix logic
  if (node->type & NODE_BEGIN_SCOPE) {
    assert(current_nest < MAX_NESTS);

    ++current_nest;
    num_symbols[current_nest] = num_symbols[current_nest - 1];
    refresh_current_hashmap();
    nest_ids[current_nest]++;
  }

  // Traverse LHS
  //TP: skip the lhs of func_body since that is input params
  if (node->lhs)
  {  
    rename_scoped_variables_base(node->lhs, decl, func_body, lhs_of_func_body || func_body != NULL, lhs_of_func_call || node->type & NODE_FUNCTION_CALL, child_of_enum,skip_shadowing_check,skip_dup_check);
  }

  //TP: do not rename func params since it is not really needed and does not gel well together with kernel params
  //TP: also skip func calls since they should anyways always be in the symbol table except because of hacks
  //TP: skip also enums since they are anyways unique
  char* postfix = (lhs_of_func_call || child_of_enum) ? NULL : itoa(nest_ids[current_nest]);

  if(!lhs_of_func_call)
  	add_to_symbol_table(node,exclude,stream,do_checks,decl,postfix,true,skip_shadowing_check);
  free(postfix);
  if(node->buffer) 
  {
	  const Symbol* sym= symboltable_lookup_range(node->buffer,current_nest,1);
	  if(sym)
		  node->buffer = sym->identifier;
  }

  // Traverse RHS
  if (node->rhs)
  {
    if(node->type & NODE_ASSIGNMENT) skip_dup_check = true;
    rename_scoped_variables_base(node->rhs, decl, func_body,lhs_of_func_body,lhs_of_func_call,child_of_enum,skip_shadowing_check,skip_dup_check);
  }

  // Postfix logic
  if (node->type & NODE_BEGIN_SCOPE) {
    assert(current_nest > 0);
    --current_nest;
  }
}
void
rename_scoped_variables(ASTNode* node, const ASTNode* decl, const ASTNode* func_body)
{
	rename_scoped_variables_base(node,decl,func_body,false,false,false,false,false);
}
typedef struct
{
	bool do_checks;
	const ASTNode* decl;
	bool skip_global_dup_check;
	bool skip_shadowing_check;
	const ASTNode* func_call;
	bool do_not_add_to_symbol_table;
	bool to_DSL;
	NodeType return_on;
} traverse_base_params;
void
traverse_base(const ASTNode* node, const NodeType exclude, FILE* stream, traverse_base_params params)
{
  if(node->type == NODE_ENUM_DEF)   return;
  if(node->type == NODE_STRUCT_DEF) return;
  if(node->type & NODE_DECLARATION)   params.decl       = node;
  if(node->type & NODE_FUNCTION_CALL) params.func_call = node;
  //TP: Hack to not output DCONST and RCONST in ac_is_loaded
  if(params.func_call && params.func_call->lhs && params.func_call->lhs->lhs && params.func_call->lhs->lhs->buffer == AC_IS_LOADED_STR)
  {
	  params.to_DSL = true;
  }
  if (node->type & exclude)
	  stream = NULL;
  if(params.return_on != NODE_UNKNOWN && (node->type == params.return_on))
	  return;
  // Do not translate tqualifiers or tspecifiers immediately
  if (node->parent &&
      (node->parent->type & NODE_TQUAL || (params.decl && node->parent->type & NODE_TSPEC)))
    return;

  params.skip_shadowing_check |= (node->type & NODE_ARRAY_ACCESS);
  // Prefix translation
  if (stream && node->prefix)
  {
	if(!params.to_DSL || !strstr(node->prefix,"vba.kernel_input_params"))
	{
		if(params.to_DSL && !strcmp(node->prefix,KERNEL_PREFIX))
		{
      			fprintf(stream, "%s", "\nKernel ");
		}
 		else if(params.to_DSL && strstr(node->prefix,"AC_INTERNAL_ARRAY_LOOP_INDEX"))
                {
                }

		else
		{
      			fprintf(stream, "%s", node->prefix);
		}
	}
  }

  // Prefix logic
  if (node->type & NODE_BEGIN_SCOPE) {
    assert(current_nest < MAX_NESTS);

    ++current_nest;
    num_symbols[current_nest] = num_symbols[current_nest - 1];
    refresh_current_hashmap();
  }

  // Traverse LHS
  if (node->lhs)
    traverse_base(node->lhs, exclude, stream, params);

  const char* size = !params.func_call && !params.do_not_add_to_symbol_table ?
		  add_to_symbol_table(node,exclude,stream,params.do_checks,params.decl,NULL,params.skip_global_dup_check,params.skip_shadowing_check)
		: NULL;
  // Infix translation
  if (stream && node->infix) 
    fprintf(stream, "%s", node->infix);
  translate_buffer_body(stream, node, params.to_DSL);
  if(size)
	  fprintf(stream, "%s ",size);

  // Traverse RHS
  if (node->rhs)
  {
    params.skip_global_dup_check |= (node->type & NODE_ASSIGNMENT);
    params.skip_global_dup_check |= (node->type & NODE_ARRAY_ACCESS);
    params.do_not_add_to_symbol_table |= (node->type & NODE_ASSIGNMENT);
    traverse_base(node->rhs, exclude, stream,params);
  }

  // Postfix logic
  if (node->type & NODE_BEGIN_SCOPE) {
    assert(current_nest > 0);
    --current_nest;
  }

  // Postfix translation
  if (stream && node->postfix) 
  {
    if(params.to_DSL && strstr(node->postfix,"AC_INTERNAL_ARRAY_LOOP_INDEX"))
    {
    }
    else if(params.to_DSL && node->prefix && strstr(node->prefix,"AC_INTERNAL_ARRAY_LOOP_INDEX"))
    {
    }
    else
    {
       fprintf(stream, "%s", node->postfix);
    }
  }
}
static inline void
traverse(const ASTNode* node, const NodeType exclude, FILE* stream)
{
	traverse_base_params params;
	memset(&params,0,sizeof(params));
	traverse_base(node,exclude,stream,params);
}

func_params_info
get_func_call_params_info(const ASTNode* func_call)
{
		func_params_info res = FUNC_PARAMS_INITIALIZER;
		if(!func_call->rhs) return res;
		node_vec params = get_nodes_in_list(func_call->rhs);
		for(size_t i = 0; i < params.size; ++i)
		{
			push(&res.types,intern(get_expr_type((ASTNode*) params.data[i])));
	        }	
		res.expr_nodes = params;
		return res;
}
string_vec
get_struct_field_types(const char* struct_name)
{
		const structs_info info = s_info;
		string_vec res = VEC_INITIALIZER;
		for(size_t i = 0; i < info.user_structs.size; ++i)
			if(info.user_structs.data[i] == struct_name) res = str_vec_copy(info.user_struct_field_types[i]);
		return res;
}
string_vec
get_struct_field_names(const char* struct_name)
{
		const structs_info info = s_info;
		string_vec res = VEC_INITIALIZER;
		for(size_t i = 0; i < info.user_structs.size; ++i)
			if(info.user_structs.data[i] == struct_name) res = str_vec_copy(info.user_struct_field_names[i]);
		return res;
}

size_t
get_number_of_members(const char* struct_name)
{
	string_vec types = get_struct_field_types(struct_name);
	size_t res = types.size;
	free_str_vec(&types);
	return res;
}

const char*
get_user_struct_member_expr(const ASTNode* node)
{
		const char* struct_type = get_expr_type(node->lhs);
		const char* field_name = get_node(NODE_MEMBER_ID,node->rhs)->buffer;
		if(!field_name) return NULL;
		const structs_info info = s_info;
		int index = -1;
		for(size_t i = 0; i < info.user_structs.size; ++i)
			if(info.user_structs.data[i] == struct_type) index = i;
		if(index == -1)
			return NULL;
		int field_index = -1;
		for(size_t i = 0; i < info.user_struct_field_names[index].size; ++i)
			if(info.user_struct_field_names[index].data[i] == field_name) field_index = i;
		if(field_index == -1)
		{
			fatal("NO %s member in %s: %s\n",field_name,struct_type,combine_all_new(node));
			return NULL;
		}
		const char* res = info.user_struct_field_types[index].data[field_index];
		//TP: an array member is typed as a pointer, the same as array params, so that indexing it gives the element type
		if(info.user_struct_field_dims[index].data[field_index][0] != '\0')
			return sprintf_intern("%s*",res);
		return res;
}
void
get_dfunc_identifiers_recursive(const ASTNode* node, string_vec* res)
{
	if(node->lhs)
		get_dfunc_identifiers_recursive(node->lhs,res);
	if(node->rhs)
		get_dfunc_identifiers_recursive(node->rhs,res);
	if(node->type & NODE_DFUNCTION_ID)
		push(res,node->buffer);
}
string_vec
get_dfunc_identifiers(const ASTNode* node)
{
	string_vec res = VEC_INITIALIZER;
	get_dfunc_identifiers_recursive(node,&res);
	return res;
}


overloaded_dfuncs
get_duplicate_dfuncs(const ASTNode* node)
{
  string_vec dfuncs = get_dfunc_identifiers(node);
  int n_entries[dfuncs.size];
  memset(n_entries,0,sizeof(int)*dfuncs.size);
  for(size_t i = 0; i < dfuncs.size; ++i)
	  n_entries[get_symbol_index(NODE_DFUNCTION_ID,dfuncs.data[i],0)]++;
  string_vec res = VEC_INITIALIZER;
  int_vec    count_res = VEC_INITIALIZER;
  for(size_t i = 0; i < dfuncs.size; ++i)
  {
	  const int index = get_symbol_index(NODE_DFUNCTION_ID,dfuncs.data[i],0);
	  if(index == -1) continue;
	  const Symbol* sym = get_symbol_by_index(NODE_DFUNCTION_ID,index,0);
	  if(n_entries[index] > 1 || str_vec_contains(sym->tqualifiers,ELEMENTAL_STR)) push(&res,sym->identifier);
	  if(n_entries[index] > 1) push_int(&count_res,n_entries[index]);
  }
  free_str_vec(&dfuncs);
  return (overloaded_dfuncs){res,count_res};
}
void
set_primary_expression_types(ASTNode* node, const char* type, const char* identifier)
{
	if(!node)
		return;
	if(node->lhs)
		set_primary_expression_types(node->lhs,type,identifier);
	if(node->rhs)
		set_primary_expression_types(node->rhs,type,identifier);
	if(node->type != NODE_PRIMARY_EXPRESSION)
		return;
	ASTNode* identifier_node = get_node_by_token(IDENTIFIER,node);
	if(!identifier_node || identifier_node->buffer != identifier) return;
	node->expr_type = type;
	identifier_node->expr_type = type;
}
static int
strcmp_null_ok(const char* a, const char* b)

{
	if(a == NULL) return -1;
	if(b == NULL) return -1;
	return strcmp(a,b);
}
//static bool
//node_is_function_param(const ASTNode* node)
//{
//	return (node->type & NODE_DECLARATION) && is_left_child(NODE_FUNCTION,node);
//}
static bool
node_is_binary_expr(const ASTNode* node)
{
	return node->type == NODE_BINARY_EXPRESSION;
}

static bool
node_is_unary_expr(const ASTNode* node)
{
	return node->type == NODE_EXPRESSION && node->lhs && node->lhs->token == UNARY_OP;
}

//static bool
//node_is_struct_access_expr(const ASTNode* node)
//{
//	return node->type == NODE_STRUCT_EXPRESSION && node->rhs && get_node(NODE_MEMBER_ID, node->rhs);
//}

bool
test_type(ASTNode* node, const char* type);

const char* get_func_call_expr_type(ASTNode* node);
const char* get_primary_expr_type_base(const ASTNode* node);
//TP: returns the function call if the primary expression only wraps one, e.g. when apply_value_to_output_types
//    has replaced the identifier x with output_value(x)
static ASTNode*
get_wrapped_func_call(const ASTNode* node)
{
	ASTNode* child = node->lhs;
	while(child && !child->rhs && !child->buffer && !(child->type & NODE_FUNCTION_CALL))
		child = child->lhs;
	return (child && (child->type & NODE_FUNCTION_CALL)) ? child : NULL;
}
const char*
get_primary_expr_type(const ASTNode* node)
{
	const char* res = get_primary_expr_type_base(node);
	//TP: if the primary expression only wraps a call, the rule above gives the declared type of the function name,
	//    which is "" for untyped intrinsics like output_value. In that case use the type the call returns.
	//    Known types are kept as they are, e.g. Field for constructor-like calls Field(0)
	if(!res || !strlen(res))
	{
		ASTNode* func_call = get_wrapped_func_call(node);
		if(func_call)
		{
			const char* call_res = get_func_call_expr_type(func_call);
			if(call_res && strlen(call_res)) return call_res;
		}
	}
	return res;
}
const char*
get_primary_expr_type_base(const ASTNode* node)
{
	const ASTNode* identifier = get_node_by_token(IDENTIFIER,node);
  	if (identifier &&  identifier->buffer && is_user_enum_option(identifier->buffer))
    		return get_enum(identifier->buffer);
	const Symbol* sym = (!identifier || !identifier->buffer) ? NULL :
	        (Symbol*)get_symbol(NODE_ANY, identifier->buffer,NULL);
	return
		(get_node_by_token(REALNUMBER,node)) ? REAL_STR:
		(get_node_by_token(DOUBLENUMBER,node)) ? REAL_STR:
		(get_node_by_token(NUMBER,node)) ? INT_STR :
		(get_node_by_token(STRING,node)) ? CHAR_PTR_STR :
	  (!sym) ? NULL :
	  sym->tspecifier;
}
const char*
get_array_access_type(const ASTNode* node)
{
	int counter = 1;
	ASTNode* array_access_base = node->lhs;
	while(array_access_base->type == NODE_ARRAY_ACCESS)
	{
		array_access_base = array_access_base->lhs;
		++counter;
	}
	const char* base_type = get_expr_type(array_access_base);
	return (!base_type)   ? NULL : 
		counter == 2 && base_type == MATRIX_STR ? REAL_STR :
		base_type == MATRIX_STR ? REAL_PTR_STR:
		strstr(base_type,MULT_STR) ? remove_substring_intern(base_type,MULT_STR) :
		strstr(base_type,"AcArray") ? get_array_elem_type(base_type) :
		base_type == FIELD_STR  ? REAL_STR :
		base_type == REAL3_STR ? REAL_STR :
		NULL;
}

const char*
get_struct_expr_type(const ASTNode* node)
{
	const char* base_type = get_expr_type(node->lhs);
	return
		!base_type ? NULL :
		get_user_struct_member_expr(node);

}
const char*
get_binary_expr_type(const ASTNode* node)
{
	const char* op = get_node_by_token(BINARY_OP,node->rhs->lhs)->buffer;
	if(op && !strcmps(op,"==",GREATER_STR,LESS_STR,GEQ_STR,LEQ_STR))
		return BOOL_STR;
	ASTNode* lhs_node = node->lhs;
	const char* lhs_res = get_expr_type(lhs_node);
	const char* rhs_res = get_expr_type(node->rhs);
	if(!lhs_res || !rhs_res) return NULL;
	const bool lhs_real = lhs_res == REAL_STR;
	const bool rhs_real = rhs_res == REAL_STR;
	//TP: in arithmetic expressions bools behave the same as ints
	const bool lhs_int   = lhs_res == INT_STR || lhs_res == BOOL_STR;
	const bool rhs_int   = rhs_res == INT_STR || rhs_res == BOOL_STR;
	const char* res = 	
		op && !strcmps(op,PLUS_STR,MINUS_STR,MULT_STR,DIV_STR) && (!strcmp(lhs_res,COMPLEX_FIELD_STR) || !strcmp(rhs_res,COMPLEX_FIELD_STR))   ? COMPLEX_STR  :
		op && !strcmps(op,PLUS_STR,MINUS_STR,MULT_STR,DIV_STR) && (!strcmp(lhs_res,FIELD_STR) || !strcmp(rhs_res,FIELD_STR))   ? REAL_STR  :
		op && !strcmps(op,PLUS_STR,MINUS_STR,MULT_STR,DIV_STR) && (!strcmp(lhs_res,FIELD3_STR) || !strcmp(rhs_res,FIELD3_STR)) ? REAL3_STR :
		op && rhs_real && !strcmp(lhs_res,REAL3_STR) ? REAL3_STR :
                (lhs_real || rhs_real) && (lhs_int || rhs_int) ? REAL_STR :
                !strcmp_null_ok(op,MULT_STR) && !strcmp(lhs_res,MATRIX_STR) &&  !strcmp(rhs_res,REAL3_STR) ? REAL3_STR :
		!strcmp(lhs_res,COMPLEX_STR) || !strcmp(rhs_res,COMPLEX_STR)   ? COMPLEX_STR  :
		lhs_real && !strcmps(rhs_res,INT_STR,BOOL_STR,LONG_STR,LONG_LONG_STR,DOUBLE_STR,FLOAT_STR)    ?  REAL_STR  :
		op && !strcmps(op,MULT_STR,DIV_STR,PLUS_STR,MINUS_STR)     && lhs_real && !rhs_int  ?  rhs_res   :
		op && !strcmps(op,MULT_STR,DIV_STR,PLUS_STR,MINUS_STR)  && rhs_real && !lhs_int  ?  lhs_res   :
		!strcmp(lhs_res,rhs_res) ? lhs_res :
		//TP: we lose size information but it's not that crucial for now
		strstr(lhs_res,"AcArray") && strstr(rhs_res,"*") ? rhs_res :
		strstr(rhs_res,"AcArray") && strstr(lhs_res,"*") ? lhs_res:
		strstr(lhs_res,"AcArray") && strstr(rhs_res,"AcArray") ? rhs_res :
		NULL;

	//TP: prints for debugging
	/**
	if(res == COMPLEX_FIELD_STR)
	{
		printf("HI: %s\n",combine_all_new_with_whitespace(node));
		printf("LHS: %s %s\n",lhs_res,combine_all_new(node->lhs));
		printf("RHS: %s %s\n",rhs_res,combine_all_new(node->rhs));
		printf("RES: %s\n",res);
	}
	**/
	return res;
}
const char*
get_ternary_expr_type(const ASTNode* node)
{

	const char* first_expr  = get_expr_type(node->rhs->lhs);
	const char* second_expr = get_expr_type(node->rhs->rhs);
	return 
		!first_expr ? NULL :
		!second_expr ? NULL :
		strcmp(first_expr,second_expr) ? NULL :
		first_expr;
}
const ASTNode*
get_node_decl(const ASTNode* node, const char* var_name)
{
	const ASTNode* identifier = (node->type & NODE_DECLARATION && node->rhs)
				    ?  get_node_by_token(IDENTIFIER,node->rhs)
				    :  NULL;
	if(identifier && !strcmp(identifier->buffer,var_name)) return node;
	const ASTNode* lhs_res = node->lhs ? get_node_decl(node->lhs,var_name) : NULL;
	if(lhs_res) return lhs_res;
	const ASTNode* rhs_res = node->rhs ? get_node_decl(node->rhs,var_name) : NULL;
	if(rhs_res) return rhs_res;
	return NULL;
}

bool is_first_decl(const ASTNode* node)
{
	return node->type & NODE_DECLARATION && node->token == FIRST;
}
const char*
get_assignment_expr_type(ASTNode* node)
{
	ASTNode* func_base = (ASTNode*) get_parent_node(NODE_FUNCTION,node);
	ASTNode* decl = (ASTNode*)get_node(NODE_DECLARATION,node->lhs);
	const ASTNode* tspec = get_node(NODE_TSPEC,decl);
	if(tspec)
	{
		
		if(test_type(node->rhs,tspec->lhs->buffer))
		{
			node->expr_type = tspec->lhs->buffer;
			decl->expr_type = tspec->lhs->buffer;
		}
	}
	else if(get_expr_type(node->rhs))
	{
		const char* rhs_type = get_expr_type(node->rhs);
		const int n_lhs = count_num_of_nodes_in_list(node->lhs->rhs);
		if(n_lhs > 1)
		{
			string_vec types = get_struct_field_types(rhs_type);
			node_vec decls = get_nodes_in_list(node->lhs->rhs);
			if(decls.size != types.size) fatal("Cannot destructure %ld elements to %ld elements in %s\n",types.size,decls.size,combine_all_new(node));
			for(size_t i = 0; i < decls.size; ++i)
				set_primary_expression_types(func_base, types.data[i], get_node_by_token(IDENTIFIER,decls.data[i])->buffer);
			free_str_vec(&types);
			free_node_vec(&decls);
		}
		else
		{
			//TP should only consider the first declaration since that sets the type
			if(is_first_decl(decl))
			{
		      		node->expr_type = get_expr_type(node->rhs);
		      		decl->expr_type = node->expr_type;
			}
		}
	}
	return node->expr_type;

}
const char*
get_type_declaration_type(ASTNode* node)
{
	node->expr_type = get_node(NODE_TSPEC,node)->lhs->buffer;
	return node->expr_type;
}
void
get_nodes(const ASTNode* node, node_vec* nodes, string_vec* names, const NodeType type)
{
	if(node->lhs)
		get_nodes(node->lhs,nodes,names,type);
	if(node->rhs)
		get_nodes(node->rhs,nodes,names,type);
	if(!(node->type & type)) return;

	push_node(nodes,node);
	push(names,get_node_by_token(IDENTIFIER,node)->buffer);
}
static inline bool
primary_expression_or_func_call_has_type(const ASTNode* node)
{
	if(node->type != NODE_PRIMARY_EXPRESSION && !(node->type & NODE_FUNCTION_CALL))
		return true;
	return node->expr_type != NULL;
}
bool
all_primary_expressions_and_func_calls_have_type(const ASTNode* node)
{
	//TP: stops at the first node without a type
	if(!primary_expression_or_func_call_has_type(node)) return false;
	if(node->lhs && !all_primary_expressions_and_func_calls_have_type(node->lhs)) return false;
	if(node->rhs && !all_primary_expressions_and_func_calls_have_type(node->rhs)) return false;
	return true;
}


bool
gen_local_type_info(ASTNode* node);
bool
gen_declared_type_info(ASTNode* node);

bool
know_all_types(const string_vec types)
{
	for(size_t i = 0; i < types.size; ++i)
		if(types.data[i] == NULL) return false;
	return true;
}
const char*
get_func_call_expr_type(ASTNode* node)
{
	//TP: hack for Matrix member function calls
	if(node->lhs->type == NODE_STRUCT_EXPRESSION)
	{
	       const ASTNode* struct_expr   = node->lhs;
               const char* struct_func_name = get_node(NODE_MEMBER_ID,struct_expr->rhs)->buffer;
               const char* base_type        = get_expr_type(struct_expr->lhs);
               if(!strcmp_null_ok(base_type,MATRIX_STR) && !strcmps(struct_func_name,"col","row"))
                       return REAL3_STR;
	}
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	Symbol* sym = (Symbol*)get_symbol(NODE_VARIABLE_ID | NODE_FUNCTION_ID ,func_name,NULL);
	if(sym && sym->tspecifier == STENCIL_STR)
		return REAL_STR;
	if(sym && sym->type & NODE_FUNCTION_ID)
	{
		const ASTNode* func = NULL;
		for(size_t i = 0; i < dfunc_nodes.size; ++i)
			if(dfunc_names.data[i] == func_name) func = dfunc_nodes.data[i];

		if(strlen(sym->tspecifier))
			return sym->tspecifier;
		else if(func && func->expr_type)
			return func->expr_type;
		if(!node->expr_type)
		{
			func_params_info call_info = get_func_call_params_info(node);
			//TP: this does not scale: TODO think about how to generalize
			if((func_name == intern("min") || func_name == intern("max")) && know_all_types(call_info.types))
			{
				if(call_info.types.data[0] == FIELD_STR)
				{
					node->expr_type = REAL_STR;
				}
				else
				{
					node->expr_type = call_info.types.data[0];
				}
			}
			//TP: output_value(x) returns the value stored in the output x (apply_value_to_output_types wraps
			//    every read of an output in it), so its type is the (element) type of x.
			//    Without this e.g. abs(output_value(AC_x)) could not be resolved among the overloads of abs.
			else if(func_name == OUTPUT_VALUE_STR && call_info.types.size == 1 && know_all_types(call_info.types)
				&& !strstr(call_info.types.data[0],"OutputParam") && !strstr(call_info.types.data[0],"*"))
			{
				node->expr_type = call_info.types.data[0];
			}
			else if(func)
			{
				if(know_all_types(call_info.types))
				{
					if(!str_vec_contains(duplicate_dfuncs.names,func_name))
					{
						func_params_info info = get_function_params_info(func,func_name);
						if(call_info.types.size == info.types.size)
						{
							ASTNode* func_copy = astnode_dup(func,NULL);
							for(size_t i = 0; i < info.types.size; ++i)
								set_primary_expression_types(func_copy, call_info.types.data[i], intern(combine_all_new(info.expr_nodes.data[i])));
							gen_local_type_info(func_copy);
							if(func_copy->expr_type) 
								node->expr_type = func_copy -> expr_type;
							astnode_destroy(func_copy);
						}
					}
				}
			}
			free_func_params_info(&call_info);
		}

	}
	return node->expr_type;
	
}
const char*
get_array_initializer_type(ASTNode* node)
{
	//TP: do not consider more than 1d arrays for the moment
	if(get_node(NODE_ARRAY_INITIALIZER,node->lhs)) return NULL;
	node_vec elems = get_nodes_in_list(node->lhs);
	const char* expr = get_expr_type((ASTNode*) elems.data[0]);
	if(!expr) return NULL;
        const char* res = sprintf_new("AcArray<%s,%lu>",expr,elems.size);
	free_node_vec(&elems);
	return intern(res);
}
const char*
get_struct_initializer_type(ASTNode* node)
{
	if(all_primary_expressions_and_func_calls_have_type(node->lhs))
	{
		node_vec nodes = get_nodes_in_list(node->lhs);
		string_vec types = VEC_INITIALIZER;
		for(size_t i = 0; i < nodes.size; ++i)
			push(&types,get_expr_type((ASTNode*)nodes.data[i]));
		const structs_info info = s_info;
		int n_structs_having_types = 0;
		int index = -1;
		for(size_t i = 0; i < info.user_structs.size; ++i)
		{
			bool has_same_types = info.user_struct_field_types[i].size == types.size;
			if(!has_same_types) continue;
			for(size_t j = 0; j < info.user_struct_field_types[i].size; ++j)
				has_same_types &= !strcmp(info.user_struct_field_types[i].data[j],types.data[j]);
			n_structs_having_types += has_same_types;
			//if there is only a single struct having the correct types index will be the index of that struct
			if(has_same_types) index = i;
		}
		const char* res = (n_structs_having_types== 1 && index >= 0) ? info.user_structs.data[index] : NULL;
		free_str_vec(&types);
		free_node_vec(&nodes);
		if(res) astnode_sprintf_prefix(node->parent,"(%s)",res);
		return res;
	}
	return node->expr_type;
}
const char*
get_cast_expr_type(ASTNode* node)
{
	const char* res = intern(combine_all_new(node->lhs));
	test_type(node->rhs,res);
	return res;
}
const char*
get_declared_expr_type(ASTNode* node)
{

	if(node->expr_type) return node->expr_type;
	const char* res = node->expr_type;
	if(node->type & NODE_DECLARATION && get_node(NODE_TSPEC,node))
		get_type_declaration_type(node);
	else if(node->type & NODE_ASSIGNMENT && get_parent_node(NODE_FUNCTION,node) &&  !get_node(NODE_MEMBER_ID,node->lhs) && !get_node(NODE_ARRAY_ACCESS,node->lhs))
		res = get_assignment_expr_type(node);
	else
	{
		if(node->lhs && !res)
			res = get_declared_expr_type(node->lhs);
		if(node->rhs && !res)
			res = get_declared_expr_type(node->rhs);
	}
	return res;
}
const char*
get_in_range_expr_type(ASTNode* node)
{
	const char* base_type = get_expr_type(node->rhs);
	const char* res = (!base_type)   ? NULL : 
		strstr(base_type,MULT_STR) ? remove_substring_intern(base_type,MULT_STR) :
		strstr(base_type,"AcArray") ? get_array_elem_type(base_type) :
		NULL;
	if(!node->lhs->expr_type)
		node->lhs->expr_type = res;
	return res;
}
const char*
get_identifier_expr_type(ASTNode* node)
{
  	const Symbol* sym = get_symbol_token(NODE_VARIABLE_ID,node->buffer,NULL);
	if(sym)
		node->expr_type = sym->tspecifier;
	return node->expr_type;
}
const char*
get_expr_type(ASTNode* node)
{

	//TP: Cast is special since it overwrites other rules
	if(node->token == CAST)
	{
		node->expr_type = get_cast_expr_type(node);
		return node->expr_type;
	}
	if(node->expr_type) return node->expr_type;
	const char* res = node->expr_type;
	if(node->token == IN_RANGE)
		res = get_in_range_expr_type(node);
	else if(node->type & NODE_ARRAY_INITIALIZER)
		res = get_array_initializer_type(node);
	else if(node->type == NODE_PRIMARY_EXPRESSION)
		res = get_primary_expr_type(node);
	else if(node->type & NODE_STRUCT_INITIALIZER)
		res = get_struct_initializer_type(node);
	else if(node->type & NODE_ARRAY_ACCESS)
		res = get_array_access_type(node);
	else if(node_is_binary_expr(node))
		res = get_binary_expr_type(node);
	else if(node->type == NODE_STRUCT_EXPRESSION)
		res = get_struct_expr_type(node);
	else if(node->type == NODE_TERNARY_EXPRESSION)
		res = get_ternary_expr_type(node);
	else if(node->type == NODE_FUNCTION_CALL)
		res = get_func_call_expr_type(node);
	else if(node->type & NODE_DECLARATION && get_node(NODE_TSPEC,node))
		get_type_declaration_type(node);
	else if(node->type & NODE_ASSIGNMENT && get_parent_node(NODE_FUNCTION,node) &&  !get_node(NODE_MEMBER_ID,node->lhs) && !get_node(NODE_ARRAY_ACCESS,node->lhs))
		res = get_assignment_expr_type(node);
	else if(node->token == IDENTIFIER)
		res = get_identifier_expr_type(node);
	else
	{
		if(node->lhs && !res)
			res = get_expr_type(node->lhs);
		if(node->rhs && !res)
			res = get_expr_type(node->rhs);
	}
	return res;
}

bool
test_type(ASTNode* node, const char* type)
{
	if(node->type == NODE_PRIMARY_EXPRESSION)
		return !strcmp_null_ok(node->expr_type,type);
	else if(node->type & NODE_STRUCT_INITIALIZER)
	{
		const structs_info info = s_info;
		if(!str_vec_contains(info.user_structs,type)) return false;
		const string_vec types = info.user_struct_field_types[str_vec_get_index(info.user_structs,type)];
		node_vec nodes = get_nodes_in_list(node->lhs);
		if(types.size != nodes.size)
		{
			if(nodes.size == 1)
				fprintf(stderr,FATAL_ERROR_MESSAGE"Incorrect number of initializers\n%s expects %lu members but there was only one initializer\n",type,types.size);
			else
				fprintf(stderr,FATAL_ERROR_MESSAGE"Incorrect number of initializers\n%s expects %lu members but there were %lu initializers\n",type,types.size,nodes.size);
			fprintf(stderr,"%s\n\n",combine_all_new(node));
			exit(EXIT_FAILURE);
		}
		bool res = true;
		if(nodes.size != types.size) return false;
		for(size_t i = 0; i < nodes.size; ++i)
			res &= test_type((ASTNode*)nodes.data[i], types.data[i]);
		free_node_vec(&nodes);
		return res;
	}
	return node->lhs && test_type(node->lhs,type) ? true :
	       node->rhs && test_type(node->rhs,type) ? true : 
	       false;
}
void
gen_profile_reads(ASTNode* node, const bool gen_mem_accesses)
{
	if(!(node->type & NODE_ARRAY_ACCESS))
	{
		TRAVERSE_PREAMBLE_PARAMS(gen_profile_reads,gen_mem_accesses)
	}
	if(!(node->type & NODE_ARRAY_ACCESS)) return;
	const char* type = get_expr_type(node->lhs);
	if(!type)
	{
		ASTNode* id = get_node_by_token(IDENTIFIER, node);
		if(id)
		{
			type = get_expr_type(id);
		}
	}
	if(!type || !strstr(type,"Profile"))
		return;
	node_vec nodes = VEC_INITIALIZER;
	get_array_access_nodes(node,&nodes);
	if(!strcmps(type,"Profile<X>","Profile<Y>","Profile<Z>") && nodes.size != 1)	
	{
		fatal("Fatal error: only 1-dimensional reads are allowed for 1d Profiles: %s\n",combine_all_new(node));
	}
	if(!strcmps(type,"Profile<XY>","Profile<YX>",
			"Profile<YZ>","Profile<ZY>",
			"Profile<XZ>","Profile<ZX>"
			) 
			&& nodes.size != 2)	
	{
		fatal("Fatal error: only 2-dimensional reads are allowed for 2d Profiles: %s\n",combine_all_new(node));
	}
	if(is_left_child(NODE_ASSIGNMENT,node))
	{
		fatal("Explicit writes to Profiles not allowed!\n");
	}

	ASTNode* idx_node = astnode_create(NODE_UNKNOWN,NULL,NULL);
	if(!gen_mem_accesses)
	{
		if(!strcmps(type,"Profile<XY>","Profile<XZ>"))
		{
			astnode_set_prefix("PROFILE_X_Y_OR_Z_INDEX(",idx_node);
		}
		else if(!strcmps(type,"Profile<YX>","Profile<YZ>"))
		{
			astnode_set_prefix("PROFILE_Y_X_OR_Z_INDEX(",idx_node);
		}
		else if(!strcmps(type,"Profile<ZX>","Profile<ZY>"))
		{
			astnode_set_prefix("PROFILE_Z_X_OR_Y_INDEX(",idx_node);
		}
		else
			astnode_set_prefix("(",idx_node);
		astnode_set_postfix(")",idx_node);
	}
	ASTNode* rhs = astnode_create(NODE_UNKNOWN, idx_node, NULL);
	ASTNode* indexes = build_list_node(nodes,",");
	idx_node->lhs = indexes;
	indexes->parent = idx_node;

	free_node_vec(&nodes);
	ASTNode* before_lhs = NULL;
	ASTNode* lhs = astnode_create(NODE_UNKNOWN, before_lhs, astnode_dup(node->lhs,NULL));
	astnode_free(node);

        node->rhs = rhs;
	node->lhs = lhs;
	if(gen_mem_accesses && !is_left_child(NODE_ASSIGNMENT,node))
	{
		astnode_set_postfix(")",rhs);

		astnode_set_infix("AC_INTERNAL_read_profile(",lhs);
		astnode_set_postfix(",",lhs);
		ASTNode* lhs_arr_access = (ASTNode*) get_node(NODE_ARRAY_ACCESS,lhs);
		if(lhs_arr_access)
		{
			lhs_arr_access->rhs = NULL;
			lhs_arr_access->prefix  = NULL;
			lhs_arr_access->postfix = NULL;
			lhs_arr_access->infix   = NULL;
		}
	}
	else
	{
		astnode_set_prefix("[",rhs);
		astnode_set_postfix("]",rhs);

		astnode_set_infix("vba.profiles.in[",lhs);
		astnode_set_postfix("]",lhs);

		ASTNode* lhs_arr_access = (ASTNode*) get_node(NODE_ARRAY_ACCESS,lhs);
		if(lhs_arr_access)
		{
			lhs_arr_access->rhs = NULL;
			lhs_arr_access->prefix  = NULL;
			lhs_arr_access->postfix = NULL;
			lhs_arr_access->infix   = NULL;
		}
	}
	lhs->parent = node;
}

void
turn_assignment_to_comma(ASTNode* node)
{
	ASTNode* assignment = (ASTNode*)get_parent_node(NODE_ASSIGNMENT,node);
	astnode_set_buffer(",",assignment->rhs->lhs);
}

//TP: inside_global tells whether some ancestor of node is NODE_GLOBAL, passed down to avoid walking up to the root for each identifier
static void
gen_multidimensional_field_accesses_base(ASTNode* node, const bool gen_mem_accesses, const string_vec field_dims, const bool inside_global)
{
	const bool children_inside_global = inside_global || (node->type & NODE_GLOBAL);
	if(!(node->type & NODE_STRUCT_EXPRESSION) && node->lhs)
	{
		gen_multidimensional_field_accesses_base(node->lhs,gen_mem_accesses,field_dims,children_inside_global);
	}
	if(node->rhs)
	{
		gen_multidimensional_field_accesses_base(node->rhs,gen_mem_accesses,field_dims,children_inside_global);
	}
	
	if(node->token != IDENTIFIER)
		return;
	if(!node->buffer)
		return;
	if(!node->parent)
		return;
	//discard global const declarations
	if(inside_global)
		return;
	const char* type = get_expr_type(node->parent);
	if(!type || strcmps(type,COMPLEX_FIELD_STR,FIELD_STR,FIELD3_STR,FIELD4_STR,"VertexBufferHandle"))
		return;
	ASTNode* array_access = (ASTNode*)get_parent_node(NODE_ARRAY_ACCESS,node);
	if(!array_access || !is_left_child(NODE_ARRAY_ACCESS,node))	return;
	while(get_parent_node(NODE_ARRAY_ACCESS,array_access)) array_access = (ASTNode*) get_parent_node(NODE_ARRAY_ACCESS,array_access);

	if(node->type & NODE_MEMBER_ID)
	{
		node = (ASTNode*)get_parent_node(NODE_STRUCT_EXPRESSION,node);
		while(node->parent->type & NODE_STRUCT_EXPRESSION) node = node->parent;
	}


	node_vec nodes = VEC_INITIALIZER;
	get_array_access_nodes(array_access,&nodes);
	if(nodes.size != 1 && nodes.size != 3)	
	{
		fprintf(stderr,"Fatal error: only 1 and 3 -dimensional reads/writes are allowed for VertexBuffers\n");
	}


	ASTNode* idx_node = astnode_create(NODE_UNKNOWN,NULL,NULL);
	ASTNode* rhs = astnode_create(NODE_UNKNOWN, idx_node, NULL);
	ASTNode* indexes = build_list_node(nodes,",");
	idx_node->lhs = indexes;
	indexes->parent = idx_node;

	ASTNode* before_lhs = NULL;
	if(gen_mem_accesses && is_left_child(NODE_ASSIGNMENT,node))
	{
		before_lhs = astnode_create(NODE_UNKNOWN,astnode_dup(node,NULL),astnode_dup(idx_node,NULL));
		astnode_set_prefix("mark_as_written(",before_lhs);
		astnode_set_infix(",",before_lhs);
		astnode_set_postfix(");",before_lhs);

	}

	free_node_vec(&nodes);
	astnode_free(array_access);
        array_access->rhs = rhs;
	ASTNode* lhs = astnode_create(NODE_UNKNOWN, before_lhs, astnode_dup(node,NULL));
	array_access->lhs = lhs;
	{

		if(is_left_child(NODE_ASSIGNMENT,node))
		{
			const char* func =  		
						type == FIELD4_STR ? "AC_INTERNAL_write_vtxbuf4(" :
						type == FIELD3_STR ? "AC_INTERNAL_write_vtxbuf3(" : 
						type == COMPLEX_FIELD_STR ? "AC_INTERNAL_write_vtxbuf_complex(" : 
						"AC_INTERNAL_write_vtxbuf(";
			astnode_set_infix(func,lhs);
			ASTNode* assignment = (ASTNode*)get_parent_node(NODE_ASSIGNMENT,node);
			//TP: has to be the most rhs since code elimination leaves a trailing ) otherwise
			ASTNode* most_rhs = assignment->rhs;
                        while(most_rhs->rhs) most_rhs = most_rhs->rhs;
                        astnode_set_postfix(")",most_rhs);
			turn_assignment_to_comma(node);
		}
		else
		{
			const char* func =
						type == FIELD4_STR ? "AC_INTERNAL_read_vtxbuf4(" :
						type == FIELD3_STR ? "AC_INTERNAL_read_vtxbuf3(" :
						type == COMPLEX_FIELD_STR ? "AC_INTERNAL_read_vtxbuf_complex(" :
						"AC_INTERNAL_read_vtxbuf(";
			astnode_set_infix(func,lhs);
			astnode_set_postfix(")",rhs);
		}
		astnode_set_postfix(",",lhs);
	}
	lhs->parent = array_access;
}
void
gen_multidimensional_field_accesses_recursive(ASTNode* node, const bool gen_mem_accesses, const string_vec field_dims)
{
	gen_multidimensional_field_accesses_base(node,gen_mem_accesses,field_dims,get_parent_node(NODE_GLOBAL,node) != NULL);
}

void
gen_dconsts(const ASTNode* root, FILE* stream)
{
  symboltable_reset();
  traverse(root, NODE_FUNCTION | NODE_VARIABLE | NODE_STENCIL | NODE_HOSTDEFINE | NODE_NO_OUT,
           stream);

  /*
  symboltable_reset();
  traverse(root, 0, NULL);

  // Device constants
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (!(symbol_table[i].type & NODE_FUNCTION_ID) &&
        !(symbol_table[i].type & NODE_FIELD_ID) &&
        !(symbol_table[i].type & NODE_STENCIL_ID)) {
      fprintf(stream, "__device__ %s %s;", symbol_table[i].tspecifier,
              symbol_table[i].identifier);
    }
    */
}



bool
is_builtin_constant(const char* name)
{
	return strlen(name) > 2 && name[0] == 'A' && name[1] == 'C';
}
void
print_const_array(FILE* fp, const char* datatype_scalar, const char* name, int num_of_elems, const char* assignment_val, const char* static_str)
{
	//TP: zero-sized arrays not supported by all GPU compilers
	if(num_of_elems == 0) num_of_elems = 1;
	if(datatype_scalar == intern("floatOutputParam"))
	{
		datatype_scalar = "AcFloatOutputParam";
	}
	fprintf(fp, "\n#ifdef __cplusplus\n[[maybe_unused]] %s const constexpr %s %s[%d] = %s;\n#endif\n",static_str,datatype_scalar, name, num_of_elems, assignment_val);
}

void
gen_const_def(const ASTNode* def, const ASTNode* tspec, FILE* fp, FILE* fp_builtin, FILE* fp_non_scalar_constants, FILE* fp_non_scalar_builtin, const bool static_definitions)
{
		const char* static_str = static_definitions ? "static" : "";
		const ASTNode* name_node = get_node_by_token(IDENTIFIER,def);
		if(!name_node)
		{
			fatal("Could not find name for const declaration: %s\n",combine_all_new(def));
		}
		const char* name  = get_node_by_token(IDENTIFIER, def)->buffer;
		if(!name) return;
        	const ASTNode* assignment = def->rhs;
		if(!assignment) return;
		const ASTNode* struct_initializer = get_node(NODE_STRUCT_INITIALIZER,assignment);
		const ASTNode* array_initializer  = get_node(NODE_ARRAY_INITIALIZER, assignment);
		const ASTNode* array_access       = get_node(NODE_ARRAY_ACCESS, def->lhs);
		const char* datatype = tspec->lhs->buffer;
		const char* datatype_scalar = remove_substring_intern(datatype,MULT_STR);
		//TP: the C++ compiler is not always able to use the structs if you don't have the conversion from the initializer list
		//TP: e.g. multiplying a matrix with a scalar won't work without the conversion
		if(struct_initializer && !array_initializer)
			if(!struct_initializer->parent->postfix)
				astnode_sprintf_prefix(struct_initializer->parent,"(%s)",datatype_scalar);
		const char* assignment_val = intern(combine_all_new_with_whitespace(assignment));
		const int array_dim = array_initializer ? count_nest(array_initializer,NODE_ARRAY_INITIALIZER) : 0;
		if(array_initializer)
		{
			const int num_of_elems = array_initializer ? count_num_of_nodes_in_list(array_initializer->lhs) : 0;
			if(array_dim == 1)
			{
				if(is_builtin_constant(name))
					print_const_array(fp_non_scalar_builtin,datatype_scalar,name,num_of_elems,assignment_val,static_str);
				else
				{
					print_const_array(fp,datatype_scalar,name,num_of_elems,assignment_val,static_str);
					print_const_array(fp_non_scalar_constants,datatype_scalar,name,num_of_elems,assignment_val,static_str);
				}
			}
			else if(array_dim == 2)
			{
				const ASTNode* second_array_initializer = get_node(NODE_ARRAY_INITIALIZER, array_initializer->lhs);
				const int num_of_elems_in_list = count_num_of_nodes_in_list(second_array_initializer->lhs);
				if(is_builtin_constant(name))
					print_const_array(fp_non_scalar_builtin,datatype_scalar,name,num_of_elems_in_list*num_of_elems,assignment_val,static_str);
				else
				{
					print_const_array(fp,datatype_scalar,name,num_of_elems_in_list*num_of_elems,assignment_val,static_str);
					print_const_array(fp_non_scalar_constants,datatype_scalar,name,num_of_elems_in_list*num_of_elems,assignment_val,static_str);
				}

			}
			else
				fatal("todo add 3d const arrays\n");
		}
		else if(array_access)
		{
			const char* num_of_elems = combine_all_new(array_access->rhs);
				fprintf(fp_non_scalar_constants, "\n#ifdef __cplusplus\n[[maybe_unused]] %s const %s %s[%s] = %s;\n#endif\n",static_str,datatype_scalar, name, num_of_elems, assignment_val);
				fprintf(fp, "\n#ifdef __cplusplus\n[[maybe_unused]] %s const %s %s[%s] = %s;\n#endif\n",static_str,datatype_scalar, name, num_of_elems, assignment_val);
		}
		else
		{
		        //TP: define macros have greater portability then global constants, since they do not work on some CUDA compilers
			//TP: actually can not make macros since if the user e.g. writes const nx = 3 then that define would conflict with variables in hip
                        if(is_primitive_datatype(datatype_scalar))
			{
                                if(is_builtin_constant(name)) fprintf(fp_builtin, "#define %s ((%s)%s)\n",name, datatype_scalar, assignment_val);
				if(!is_builtin_constant(name))
				{
                                	fprintf(fp, "[[maybe_unused]] %s const constexpr %s %s = (%s)(%s);\n",static_str,datatype_scalar, name, datatype_scalar,assignment_val);
                                	fprintf(fp_non_scalar_constants, "[[maybe_unused]] %s const constexpr %s %s = (%s)(%s);\n",static_str,datatype_scalar, name, datatype_scalar,assignment_val);
				}
			}
                        else
			{
                               fprintf(
						is_builtin_constant(name) ? fp_non_scalar_builtin : fp_non_scalar_constants,  
						"\n#ifdef __cplusplus\n #define %s (%s)\n#endif\n", name, assignment_val
				);
			        if(!is_builtin_constant(name))
                               		fprintf(fp, "\n#ifdef __cplusplus\n[[maybe_unused]] %s const constexpr %s %s = %s;\n#endif\n",static_str,datatype_scalar, name, assignment_val);
			}
		}
}
void
gen_var_loader(const ASTNode* assignment, FILE* fp)
{
	const char* id = get_node_by_token(IDENTIFIER, assignment->lhs)->buffer;
        if(!check_symbol(NODE_VARIABLE_ID,id,0,DCONST_STR)  && !check_symbol(NODE_VARIABLE_ID,id,0,RUN_CONST_STR)) return;
	size_t size = 0;
	char* rhs = NULL;
	FILE* stream = open_memstream(&rhs,&size);

  	traverse_base_params params;
  	memset(&params,0,sizeof(params));
  	params.do_checks = true;
	params.skip_global_dup_check = true;
	params.skip_shadowing_check = true;
  	traverse_base(assignment->rhs, 0, stream, params);
	fclose(stream);
	fprintf(fp,"push_val(%s,%s);\n",id,rhs);
	free(rhs);
}
void
gen_config_loaders(const ASTNode* node, FILE* fp)
{
	if(node->type & NODE_FUNCTION) return;
	TRAVERSE_PREAMBLE_PARAMS(gen_config_loaders,fp);
	if(!(node->type & NODE_ASSIGN_LIST)) return;
	const ASTNode* tspec = get_node(NODE_TSPEC,node);
	if(!tspec) return;
	node_vec assignments = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < assignments.size; ++i)
	{
		const ASTNode* assignment = get_node(NODE_ASSIGNMENT,assignments.data[i]);
		if(assignment) gen_var_loader(assignment,fp);
	}
	free_node_vec(&assignments);
}

void
gen_const_variables(const ASTNode* node, FILE* fp, FILE* fp_bi,FILE* fp_non_scalars,FILE* fp_bi_non_scalars, const bool static_definitions)
{
	TRAVERSE_PREAMBLE_PARAMS(gen_const_variables,fp,fp_bi,fp_non_scalars,fp_bi_non_scalars,static_definitions);
	if(!(node->type & NODE_ASSIGN_LIST)) return;
	if(!has_qualifier(node,CONST_STR)) return;
	const ASTNode* tspec = get_node(NODE_TSPEC,node);
	if(!tspec) return;
	node_vec assignments = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < assignments.size; ++i)
		gen_const_def(assignments.data[i],tspec,fp,fp_bi,fp_non_scalars,fp_bi_non_scalars,static_definitions);
	free_node_vec(&assignments);
}


int_vec
dfuncs_in_topological_order(void)
{
	//TP: the topological indexes are a permutation of 0..n-1, so invert it instead of searching for each index
	const size_t n = calling_info.names.size;
	int* func_at_index = (int*)malloc(sizeof(int)*n);
	for(size_t i = 0; i < n; ++i) func_at_index[i] = -1;
	for(size_t j = 0; j < n; ++j)
	{
		const int index = calling_info.topological_index[j];
		if(index >= 0 && index < (int)n) func_at_index[index] = j;
	}
	int_vec res = VEC_INITIALIZER;
	for(size_t i = 0; i < n; ++i)
	{
		const int j = func_at_index[i];
		if(j == -1) continue;
		const bool is_dfunc = check_symbol(NODE_DFUNCTION_ID,calling_info.names.data[j],NULL,NULL);
		if(!is_dfunc) continue;
		push_int(&res, get_symbol_index(NODE_DFUNCTION_ID,calling_info.names.data[j],0));
	}
	free(func_at_index);
	return res;
}
static void
write_calling_info(FILE* fp, const char* func, const char* arr_name)
{
    for(size_t index = 0; index < num_dfuncs; ++index)
    {
	    const Symbol* dfunc_symbol = get_symbol_by_index(NODE_DFUNCTION_ID,index,0);
	    if(!dfunc_symbol) continue;
	    const char* dfunc_name = dfunc_symbol->identifier;
	    if(dfunc_name == func)
	    {
		    fprintf(fp,"const bool %s[] = {",arr_name);
		    for(size_t kernel = 0; kernel < num_kernels; ++kernel)
		    {
			    	const char* name = get_symbol_by_index(NODE_FUNCTION_ID,kernel,KERNEL_STR)->identifier;
    				const int_vec called_dfuncs = calling_info.called_funcs[str_vec_get_index(calling_info.names,name)];
	    			const int call_index = str_vec_get_index(calling_info.names,dfunc_name);
		            	fprintf(fp,"%d,",int_vec_contains(called_dfuncs,call_index));
		    }
		    fprintf(fp,"};\n");
	    }
    }
}

static bool
func_called_statically(const char* func)
{
    for(size_t index = 0; index < num_dfuncs; ++index)
    {
	    const Symbol* dfunc_symbol = get_symbol_by_index(NODE_DFUNCTION_ID,index,0);
	    if(!dfunc_symbol) continue;
	    const char* dfunc_name = dfunc_symbol->identifier;
	    if(dfunc_name == func)
	    {
		    for(size_t kernel = 0; kernel < num_kernels; ++kernel)
		    {
			    	const char* name = get_symbol_by_index(NODE_FUNCTION_ID,kernel,KERNEL_STR)->identifier;
    				const int_vec called_dfuncs = calling_info.called_funcs[str_vec_get_index(calling_info.names,name)];
	    			const int call_index = str_vec_get_index(calling_info.names,dfunc_name);
				if(int_vec_contains(called_dfuncs,call_index)) return true;
		    }
	    }
    }
    return false;
}


static void
write_calling_info_for_stencilgen(const string_vec* stencils_called)
{
    FILE* fp = fopen("stencilgen_calling_info.h","w");
    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_X_"),"reduce_sum_real_x_called");
    write_calling_info(fp,intern("value_AC_MANGLED_NAME__ComplexField"),"value_complex_called_statically");
    write_calling_info(fp,intern("write_AC_MANGLED_NAME__ComplexField_AcComplex"),"write_complex_called_statically");
    write_calling_info(fp,intern("value_AC_MANGLED_NAME__FloatField"),"value_float_called_statically");
    write_calling_info(fp,intern("write_AC_MANGLED_NAME__FloatField_AcReal"),"write_float_called_statically");
    write_calling_info(fp,intern("write_AC_MANGLED_NAME__Field_AcReal"),"write_base_called_statically");
    write_calling_info(fp,intern("previous_AC_MANGLED_NAME__Field"),"previous_called_statically");
    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_Y_"),"reduce_sum_real_y_called");
    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_Z_"),"reduce_sum_real_z_called");

    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_XY_"),"reduce_sum_real_xy_called");
    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_XZ_"),"reduce_sum_real_xz_called");

    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_YX_"),"reduce_sum_real_yx_called");
    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_YZ_"),"reduce_sum_real_yz_called");

    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_ZX_"),"reduce_sum_real_zx_called");
    write_calling_info(fp,intern("reduce_sum_AC_MANGLED_NAME__AcReal_Profile_ZY_"),"reduce_sum_real_zy_called");

    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_X_"),"value_profile_x_called");
    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_Y_"),"value_profile_y_called");
    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_Z_"),"value_profile_z_called");

    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_XY_"),"value_profile_xy_called");
    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_XZ_"),"value_profile_xz_called");

    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_YX_"),"value_profile_yx_called");
    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_YZ_"),"value_profile_yz_called");

    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_ZX_"),"value_profile_zx_called");
    write_calling_info(fp,intern("value_AC_MANGLED_NAME__Profile_ZY_"),"value_profile_zy_called");
    fprintf(fp,"const bool stencils_called[NUM_KERNELS][NUM_STENCILS] = {");
    for(size_t k = 0; k < num_kernels; ++k)
    {
	    fprintf(fp,"{");
	    const char* name = get_symbol_by_index(NODE_FUNCTION_ID,k,KERNEL_STR)->identifier;
	    const int call_index = str_vec_get_index(calling_info.names,name);
  	    const size_t num_stencils = count_symbols(STENCIL_STR);
	    for(size_t s = 0; s < num_stencils; ++s)
	    {
			const Symbol* sym = get_symbol_by_index(NODE_FUNCTION_ID, s, STENCIL_STR);
			fprintf(fp,"%d,",str_vec_contains(stencils_called[call_index],sym->identifier));
	    }
	    fprintf(fp,"},");
    }
    fprintf(fp,"};\n");
    fclose(fp);
}
static char* mem_accesses_sdefinitions = NULL;
//TP: info about the dfuncs that does not depend on the kernel, computed once per gen_kernels instead of once per kernel
typedef struct
{
	int*  dfunc_index; //dfunc indexes in topological order, inline dfuncs excluded
	int*  call_index;  //corresponding indexes in calling_info
	size_t n;
	bool* called;      //scratch: called[call_index] is true if called by the current kernel
} gen_kernels_dfunc_info;

static gen_kernels_dfunc_info
get_gen_kernels_dfunc_info(void)
{
	gen_kernels_dfunc_info res = {.n = 0};
	//TP: get_symbol_by_index is linear in the number of symbols so collect all dfunc symbols in one pass
	const Symbol** dfunc_symbols = (const Symbol**)calloc(num_symbols[0]+1,sizeof(Symbol*));
	size_t num_dfunc_symbols = 0;
	for (size_t i = 0; i < num_symbols[0]; ++i)
		if (symbol_table[i].type & NODE_DFUNCTION_ID) dfunc_symbols[num_dfunc_symbols++] = &symbol_table[i];

	int_vec topological_order = dfuncs_in_topological_order();
	const size_t n = topological_order.size < num_dfuncs ? topological_order.size : num_dfuncs;
	res.dfunc_index = (int*)malloc(sizeof(int)*(n+1));
	res.call_index  = (int*)malloc(sizeof(int)*(n+1));
	for(size_t index = 0; index < n; ++index)
	{
		const int i = topological_order.data[index];
		const Symbol* dfunc_symbol = (i >= 0 && (size_t)i < num_dfunc_symbols) ? dfunc_symbols[i] : NULL;
		if(!dfunc_symbol) continue;
		//TP: inline dfuncs are included as well: calls which are not inlined (e.g. in the conditions of if statements)
		//    need the function. Unused ones are not emitted since they are not called after inlining
		res.dfunc_index[res.n] = i;
		res.call_index[res.n]  = str_vec_get_index(calling_info.names,dfunc_symbol->identifier);
		++res.n;
	}
	free_int_vec(&topological_order);
	free(dfunc_symbols);
	res.called = (bool*)calloc(calling_info.names.size+1,sizeof(bool));
	return res;
}

static void
free_gen_kernels_dfunc_info(gen_kernels_dfunc_info* info)
{
	free(info->dfunc_index);
	free(info->call_index);
	free(info->called);
}

static void
append_to_prefix(char* prefix, size_t* len, const size_t capacity, const char* str)
{
	const size_t str_len = strlen(str);
	if(*len + str_len + 1 > capacity) fatal("Kernel prefix does not fit into %zu bytes\n",capacity);
	memcpy(prefix + *len, str, str_len+1);
	*len += str_len;
}

#define STENCILGEN_KERNEL_OUTPUT_FMT "stencilgen_kernel_%d.out"
static int
count_kernel_functions(const ASTNode* node)
{
	int res = (node->type & NODE_KFUNCTION) ? 1 : 0;
	if(node->lhs) res += count_kernel_functions(node->lhs);
	if(node->rhs) res += count_kernel_functions(node->rhs);
	return res;
}

static int
get_num_available_cpus(void)
{
	const long n = sysconf(_SC_NPROCESSORS_ONLN);
	return n > 0 ? (int)n : 1;
}

extern char** environ;
//TP: the stencil generator invocations for different kernels are independent of each other,
//    and of anything acc does in between, so run them all in parallel up front instead of one at a time.
//    The output of each is written to STENCILGEN_KERNEL_OUTPUT_FMT and read back by gen_kernels_recursive.
//    posix_spawn instead of fork since copying the page tables of the large acc process for each kernel is costly
static void
gen_kernel_stencils_in_parallel(const int n_kernels)
{
	const int max_running = get_num_available_cpus();
	int running = 0;
	fflush(stdout);
	fflush(stderr);
	for(int kernel = 0; kernel < n_kernels; ++kernel)
	{
		if(running >= max_running)
		{
			if(wait(NULL) > 0) --running;
		}
		char output[256];
		char kernel_str[64];
		sprintf(output, STENCILGEN_KERNEL_OUTPUT_FMT, kernel);
		sprintf(kernel_str, "%d", kernel);
		char* const argv[] = {(char*)STENCILGEN_EXEC, (char*)"-kernel", kernel_str, NULL};
		posix_spawn_file_actions_t file_actions;
		posix_spawn_file_actions_init(&file_actions);
		posix_spawn_file_actions_addopen(&file_actions, STDOUT_FILENO, output, O_WRONLY | O_CREAT | O_TRUNC, 0644);
		pid_t pid;
		const int err = posix_spawn(&pid, "./" STENCILGEN_EXEC, &file_actions, NULL, argv, environ);
		posix_spawn_file_actions_destroy(&file_actions);
		if(err) fatal("Was not able to launch ./" STENCILGEN_EXEC " -kernel %d: %s\n", kernel, strerror(err));
		++running;
	}
	while(running > 0 && wait(NULL) > 0) --running;
}

static char*
read_kernel_stencils(const int kernel, const size_t max_size)
{
	char filename[256];
	sprintf(filename, STENCILGEN_KERNEL_OUTPUT_FMT, kernel);
	FILE* fp = fopen(filename, "r");
	if(!fp) fatal("Was not able to open %s\n", filename);
	char* res = malloc(max_size);
	assert(res);
	const size_t read_len = fread(res, 1, max_size - 1, fp);
	res[read_len] = '\0';
	if (!feof(fp)) fatal("Output of ./" STENCILGEN_EXEC " -kernel %d does not fit into %zu bytes\n", kernel, max_size);
	fclose(fp);
	remove(filename);
	return res;
}

//TP: replacing stencil calls on fields known at compile time with the preloaded stencil values of the kernel
//    e.g. derx_stencil(F_UX) -> fF_UX_sderx_stencil if F_UX is preloaded for derx_stencil in the kernel.
//    The preloaded pairs are read from the stencil definitions stencilgen generated for the kernel: "case F: return fF_sS;"
//    Calls whose field is only known at runtime (e.g. inside rolled species loops) stay as calls to the stencil function.
static const ASTNode* preloaded_replacement_root = NULL;
static void collect_stencil_cse_identifiers(const ASTNode* node, string_vec* dst);
//TP: compile-time evaluation of field expressions e.g. F_DUST_VELOCITY[(k-1)].y, Field(AC_iuud__mod__cdata[k-1]+2-1-1), F_UVEC.x
//    to the index of the field in the Field enum. Optionally one loop variable is bound to a value.
//    Used to recognize different spellings of the same field in stencil calls.
typedef struct
{
	int kind; //0: not evaluable, 1: int, 2: Field, 3: Field3
	int v[3];
} ac_field_eval_value;
typedef struct
{
	const char* var;
	int value;
} ac_field_eval_env;
static string_vec ac_field_enum_names = VEC_INITIALIZER;
static string_vec
get_field_enum_names(void)
{
	//TP: the same order as the Field enum generated by gen_field_info
	if(ac_field_enum_names.size) return ac_field_enum_names;
	string_vec original_names = VEC_INITIALIZER;
	for (size_t i = 0; i < num_symbols[0]; ++i)
		if(symbol_table[i].tspecifier == FIELD_STR && !str_vec_contains(symbol_table[i].tqualifiers,CONST_STR))
			push(&original_names,symbol_table[i].identifier);
	for (size_t i = 0; i < original_names.size; ++i)
	{
		const char* name = (i < user_remappings.size && user_remappings.data[i] != -1) ? original_names.data[user_remappings.data[i]] : original_names.data[i];
		const Symbol* sym = get_symbol(NODE_VARIABLE_ID,name,NULL);
		if(has_optimization_info() && sym && str_vec_contains(sym->tqualifiers,DEAD_STR)) continue;
		push(&ac_field_enum_names,name);
	}
	free_str_vec(&original_names);
	return ac_field_enum_names;
}
static int
field_enum_index(const char* name)
{
	return str_vec_get_index(get_field_enum_names(),intern(name));
}
static const ac_field_eval_value ac_field_eval_error = {0,{0,0,0}};
static ac_field_eval_value eval_field_expr_n(const char* s, size_t n, const ac_field_eval_env env, const int depth);
static ac_field_eval_value
eval_field_expr_str(const char* str, const ac_field_eval_env env, const int depth)
{
	char* s = strdup(str);
	size_t n = 0;
	for(const char* c = str; *c; ++c) if(!isspace((unsigned char)*c)) s[n++] = *c;
	s[n] = '\0';
	const ac_field_eval_value res = eval_field_expr_n(s,n,env,depth+1);
	free(s);
	return res;
}
static size_t
matching_bracket(const char* s, size_t n, size_t open)
{
	const char o = s[open];
	const char c = o == '(' ? ')' : o == '[' ? ']' : '}';
	int level = 0;
	for(size_t i = open; i < n; ++i)
	{
		if(s[i] == o) ++level;
		if(s[i] == c && --level == 0) return i;
	}
	return n;
}
static bool
is_ident_char(const char c)
{
	return isalnum((unsigned char)c) || c == '_';
}
static ac_field_eval_value
field3_by_name(const char* name, const ac_field_eval_env env, const int depth)
{
	//TP: const Field3 with an initializer, or the components generated for an element of a Field3 array e.g. F_DUST_VELOCITY_0_X
	const ASTNode* val = get_var_val(intern(name),preloaded_replacement_root);
	const ASTNode* init = val ? get_node(NODE_STRUCT_INITIALIZER,val) : NULL;
	if(init && init->lhs)
	{
		node_vec elems = get_nodes_in_list(init->lhs);
		ac_field_eval_value res = {3,{0,0,0}};
		if(elems.size != 3) res = ac_field_eval_error;
		for(size_t i = 0; i < elems.size && res.kind; ++i)
		{
			const ac_field_eval_value elem = eval_field_expr_str(combine_all_new(elems.data[i]),env,depth);
			if(elem.kind != 2) res = ac_field_eval_error;
			else res.v[i] = elem.v[0];
		}
		free_node_vec(&elems);
		if(res.kind) return res;
	}
	const char* suffixes[] = {"_X","_Y","_Z"};
	ac_field_eval_value res = {3,{0,0,0}};
	for(int i = 0; i < 3; ++i)
	{
		res.v[i] = field_enum_index(sprintf_intern("%s%s",name,suffixes[i]));
		if(res.v[i] < 0) return ac_field_eval_error;
	}
	return res;
}
static ac_field_eval_value
eval_identifier(const char* name, const ac_field_eval_env env, const int depth)
{
	if(env.var && !strcmp(name,env.var)) return (ac_field_eval_value){1,{env.value,0,0}};
	int index = field_enum_index(name);
	if(index >= 0) return (ac_field_eval_value){2,{index,0,0}};
	index = str_vec_get_index(const_ints,intern(name));
	if(index >= 0) return (ac_field_eval_value){1,{atoi(const_int_values.data[index]),0,0}};
	index = str_vec_get_index(run_const_ints,intern(name));
	if(index >= 0) return (ac_field_eval_value){1,{atoi(run_const_int_values.data[index]),0,0}};
	const Symbol* sym = get_symbol(NODE_VARIABLE_ID,intern(name),NULL);
	if(sym && sym->tspecifier == FIELD3_STR) return field3_by_name(name,env,depth);
	return ac_field_eval_error;
}
static ac_field_eval_value
eval_array_access(const char* name, const int index, const ac_field_eval_env env, const int depth)
{
	const int elem = str_vec_get_index(const_int_array_elems,sprintf_intern("%s[%d]",name,index));
	if(elem >= 0) return (ac_field_eval_value){1,{atoi(const_int_array_elem_values.data[elem]),0,0}};
	//TP: the elements of field arrays are generated as name_index
	const char* elem_name = sprintf_intern("%s_%d",name,index);
	const int field = field_enum_index(elem_name);
	if(field >= 0) return (ac_field_eval_value){2,{field,0,0}};
	const ac_field_eval_value res = field3_by_name(elem_name,env,depth);
	if(res.kind) return res;
	const ASTNode* val = get_var_val(intern(name),preloaded_replacement_root);
	const ASTNode* init = val ? get_node(NODE_ARRAY_INITIALIZER,val) : NULL;
	if(init && init->lhs)
	{
		node_vec elems = get_nodes_in_list(init->lhs);
		ac_field_eval_value elem_res = ac_field_eval_error;
		if(index >= 0 && (size_t)index < elems.size) elem_res = eval_field_expr_str(combine_all_new(elems.data[index]),env,depth);
		free_node_vec(&elems);
		return elem_res;
	}
	return ac_field_eval_error;
}
static ac_field_eval_value
eval_field_expr_n(const char* s, size_t n, const ac_field_eval_env env, const int depth)
{
	if(n == 0 || depth > 32) return ac_field_eval_error;
	//TP: outer parentheses
	if(s[0] == '(' && matching_bracket(s,n,0) == n-1) return eval_field_expr_n(s+1,n-2,env,depth+1);
	//TP: member access of a Field3
	if(n > 2 && s[n-2] == '.' && (s[n-1] == 'x' || s[n-1] == 'y' || s[n-1] == 'z'))
	{
		const ac_field_eval_value base = eval_field_expr_n(s,n-2,env,depth+1);
		if(base.kind == 3) return (ac_field_eval_value){2,{base.v[s[n-1]-'x'],0,0}};
		return ac_field_eval_error;
	}
	//TP: identifier, call Field(...) or array access name[...]
	size_t id_len = 0;
	while(id_len < n && is_ident_char(s[id_len])) ++id_len;
	if(id_len > 0 && !isdigit((unsigned char)s[0]))
	{
		char* name = strndup(s,id_len);
		ac_field_eval_value res = ac_field_eval_error;
		bool handled = false;
		if(id_len == n)
		{
			res = eval_identifier(name,env,depth);
			handled = true;
		}
		else if(s[id_len] == '(' && matching_bracket(s,n,id_len) == n-1)
		{
			handled = true;
			if(!strcmp(name,"Field"))
			{
				const ac_field_eval_value arg = eval_field_expr_n(s+id_len+1,n-id_len-2,env,depth+1);
				if(arg.kind == 2) res = arg;
				if(arg.kind == 1 && arg.v[0] >= 0 && (size_t)arg.v[0] < get_field_enum_names().size) res = (ac_field_eval_value){2,{arg.v[0],0,0}};
			}
		}
		else if(s[id_len] == '[' && matching_bracket(s,n,id_len) == n-1)
		{
			handled = true;
			const ac_field_eval_value index = eval_field_expr_n(s+id_len+1,n-id_len-2,env,depth+1);
			if(index.kind == 1) res = eval_array_access(name,index.v[0],env,depth);
		}
		free(name);
		if(handled) return res;
	}
	//TP: integer arithmetic: evaluate the operands and give the rest to tinyexpr
	char* buf = malloc(n*24+16);
	size_t len = 0;
	for(size_t i = 0; i < n;)
	{
		if(isdigit((unsigned char)s[i]))
		{
			while(i < n && (is_ident_char(s[i]) || s[i] == '.')) buf[len++] = s[i++];
			continue;
		}
		if(is_ident_char(s[i]))
		{
			size_t j = i;
			while(j < n && is_ident_char(s[j])) ++j;
			if(j < n && (s[j] == '[' || s[j] == '(')) j = matching_bracket(s,n,j) + 1;
			if(j > n)
			{
				free(buf);
				return ac_field_eval_error;
			}
			const ac_field_eval_value operand = eval_field_expr_n(s+i,j-i,env,depth+1);
			if(operand.kind != 1)
			{
				free(buf);
				return ac_field_eval_error;
			}
			len += sprintf(buf+len,"(%d)",operand.v[0]);
			i = j;
			continue;
		}
		if(strchr("+-*()",s[i]) == NULL)
		{
			free(buf);
			return ac_field_eval_error;
		}
		buf[len++] = s[i++];
	}
	buf[len] = '\0';
	int err = 0;
	const double val = te_interp(buf,&err);
	free(buf);
	if(err || val != val || val != (double)(long)val) return ac_field_eval_error;
	return (ac_field_eval_value){1,{(int)val,0,0}};
}
//TP: the range of the innermost enclosing for loop over var, written as for(var=start;var<end;++var)
static bool
get_enclosing_loop_range(const ASTNode* node, const char* var, int* start, int* end)
{
	for(const ASTNode* n = node->parent; n; n = n->parent)
	{
		const ASTNode* for_statement = n->lhs;
		if(!for_statement || !for_statement->lhs || !for_statement->lhs->buffer || strcmp(for_statement->lhs->buffer,"for")) continue;
		const char* str = combine_all_new(for_statement);
		char* s = strdup(str);
		size_t len = 0;
		for(const char* c = str; *c; ++c) if(!isspace((unsigned char)*c)) s[len++] = *c;
		s[len] = '\0';
		//TP: also for(auto var=start;...) and for(int var=start;...) (whitespace is removed above)
		const char* prefix = sprintf_intern("for(%s=",var);
		if(strncmp(s,prefix,strlen(prefix))) prefix = sprintf_intern("for(auto%s=",var);
		if(strncmp(s,prefix,strlen(prefix))) prefix = sprintf_intern("for(int%s=",var);
		bool res = false;
		if(!strncmp(s,prefix,strlen(prefix)))
		{
			const char* start_str = s + strlen(prefix);
			const char* cond = sprintf_intern(";%s<",var);
			const char* start_end = strstr(start_str,cond);
			const char* inc = sprintf_intern(";++%s)",var);
			const char* end_end = start_end ? strstr(start_end,inc) : NULL;
			if(start_end && end_end && start_end[strlen(cond)] != '=')
			{
				const ac_field_eval_env no_env = {NULL,0};
				const ac_field_eval_value a = eval_field_expr_n(start_str,start_end-start_str,no_env,0);
				const char* end_str = start_end + strlen(cond);
				const ac_field_eval_value b = eval_field_expr_n(end_str,end_end-end_str,no_env,0);
				if(a.kind == 1 && b.kind == 1)
				{
					*start = a.v[0];
					*end   = b.v[0];
					res = true;
				}
			}
		}
		free(s);
		return res;
	}
	return false;
}
//TP: a key that is equal for field expressions that evaluate to the same field(s) for all values of the enclosing loop variable,
//    NULL if the expression can not be evaluated
static const char*
canonical_field_key(const ASTNode* arg)
{
	//TP: combine_all_new returns a static buffer that the evaluation overwrites
	const char* str = intern(combine_all_new(arg));
	const ac_field_eval_env no_env = {NULL,0};
	ac_field_eval_value val = eval_field_expr_str(str,no_env,0);
	if(val.kind == 2) return sprintf_intern("F%d",val.v[0]);
	if(val.kind == 3) return sprintf_intern("F3_%d_%d_%d",val.v[0],val.v[1],val.v[2]);
	//TP: try to bind exactly one identifier to the range of its enclosing loop
	string_vec ids = VEC_INITIALIZER;
	collect_stencil_cse_identifiers(arg,&ids);
	const char* res = NULL;
	for(size_t i = 0; i < ids.size && !res; ++i)
	{
		int start = 0, end = 0;
		if(!get_enclosing_loop_range(arg,ids.data[i],&start,&end)) continue;
		if(end - start <= 0 || end - start > 4096) continue;
		char* key = NULL;
		size_t key_size = 0;
		FILE* fp = open_memstream(&key,&key_size);
		fprintf(fp,"L%s",ids.data[i]);
		bool ok = true;
		for(int k = start; k < end && ok; ++k)
		{
			const ac_field_eval_env env = {ids.data[i],k};
			val = eval_field_expr_str(str,env,0);
			if(val.kind == 2) fprintf(fp,",%d",val.v[0]);
			else if(val.kind == 3) fprintf(fp,",%d_%d_%d",val.v[0],val.v[1],val.v[2]);
			else ok = false;
		}
		fclose(fp);
		if(ok) res = intern(key);
		free(key);
	}
	free_str_vec(&ids);
	return res;
}
static const char*
resolve_compile_time_field(const char* expr)
{
	const ac_field_eval_env no_env = {NULL,0};
	const ac_field_eval_value val = eval_field_expr_str(expr,no_env,0);
	if(val.kind != 2) return NULL;
	return get_field_enum_names().data[val.v[0]];
}
static bool
is_previous_call_name(const char* name)
{
	return !strcmp(name,"previous_AC_MANGLED_NAME__Field") || !strcmp(name,"previous_base");
}
static int
replace_preloaded_stencil_calls(ASTNode* node, const char* sdefinitions)
{
	int res = 0;
	if(node->lhs) res += replace_preloaded_stencil_calls(node->lhs,sdefinitions);
	if(node->rhs) res += replace_preloaded_stencil_calls(node->rhs,sdefinitions);
	if(!(node->type & NODE_FUNCTION_CALL) || !node->lhs || !node->rhs) return res;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
	if(!id || !id->buffer) return res;
	//TP: previous(f) of a field preloaded by stencilgen (fF_prev, a case of previous_base) is replaced in the same way as stencil calls
	const bool is_previous = is_previous_call_name(id->buffer);
	if(!is_previous)
	{
		const Symbol* sym = get_symbol(NODE_VARIABLE_ID | NODE_FUNCTION_ID,id->buffer,NULL);
		if(!sym || sym->tspecifier != STENCIL_STR) return res;
	}
	node_vec args = get_nodes_in_list(node->rhs);
	const char* field = args.size == 1 ? resolve_compile_time_field(combine_all_new(args.data[0])) : NULL;
	free_node_vec(&args);
	if(!field) return res;
	const char* preloaded = is_previous ? sprintf_intern("f%s_prev",field) : sprintf_intern("f%s_s%s",field,id->buffer);
	const char* case_str  = is_previous ? sprintf_intern("case %s: { return %s; }",field,preloaded) : sprintf_intern("case %s: return %s;",field,preloaded);
	if(!strstr(sdefinitions,case_str)) return res;
	replace_node(node,create_primary_expression(preloaded));
	return res+1;
}

//TP: common subexpression elimination of stencil calls: identical calls (same stencil, same field expression) in the same scope
//    are computed once into a const variable declared before the statement of the first call.
//    Only calls directly in the scope (not in nested scopes) are considered, so the declaration is visible for all of them,
//    and an assignment to an identifier of the field expression in between ends the reuse.
//    Typical source: the same derivative on the same species in different inlined operators of one rolled loop iteration.
typedef struct
{
	const char* key;
	ASTNode* statement;
	const char* call_str;
	string_vec ids;
	node_vec calls;
} stencil_cse_entry;
static int stencil_cse_counter = 0;
static const char*
stencil_call_key(const ASTNode* node)
{
	if(!(node->type & NODE_FUNCTION_CALL) || !node->lhs || !node->rhs) return NULL;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
	if(!id || !id->buffer) return NULL;
	const Symbol* sym = get_symbol(NODE_VARIABLE_ID | NODE_FUNCTION_ID,id->buffer,NULL);
	if(!sym || sym->tspecifier != STENCIL_STR) return NULL;
	//TP: different spellings of the same field e.g. F_DUST_DENSITY[k-1] and Field(AC_ind__mod__cdata[k-1]-1) get the same key
	node_vec args = get_nodes_in_list(node->rhs);
	const char* field_key = args.size == 1 ? canonical_field_key(args.data[0]) : NULL;
	free_node_vec(&args);
	if(field_key) return sprintf_intern("%s#%s",id->buffer,field_key);
	const char* str = combine_all_new(node);
	char* s = strdup(str);
	size_t n = 0;
	for(const char* c = str; *c; ++c) if(!isspace((unsigned char)*c)) s[n++] = *c;
	s[n] = '\0';
	const char* res = intern(s);
	free(s);
	return res;
}
static void
collect_stencil_cse_identifiers(const ASTNode* node, string_vec* dst)
{
	if(node->lhs) collect_stencil_cse_identifiers(node->lhs,dst);
	if(node->rhs) collect_stencil_cse_identifiers(node->rhs,dst);
	if(node->token == IDENTIFIER && node->buffer && !str_vec_contains(*dst,node->buffer)) push(dst,node->buffer);
}
static void
finalize_stencil_cse_entry(stencil_cse_entry* entry, int* n_replaced)
{
	if(entry->calls.size >= 2)
	{
		const char* name = sprintf_intern("ac_stencil_cse_%d",stencil_cse_counter++);
		astnode_sprintf_prefix(entry->statement,"const auto %s = %s;\n%s",name,entry->call_str,entry->statement->prefix ? entry->statement->prefix : "");
		for(size_t i = 0; i < entry->calls.size; ++i)
			replace_node((ASTNode*)entry->calls.data[i],create_primary_expression(name));
		*n_replaced += entry->calls.size-1;
	}
	free_node_vec(&entry->calls);
	free_str_vec(&entry->ids);
}
static ASTNode*
statement_in_scope(ASTNode* node, const ASTNode* scope)
{
	//TP: the outermost statement containing node that is directly in scope, NULL if node is in a nested scope
	ASTNode* res = NULL;
	for(ASTNode* n = node; n && n != scope; n = n->parent)
	{
		if((n->type & NODE_BEGIN_SCOPE) && n != node) return NULL;
		if(n->token == STATEMENT) res = n;
	}
	return res;
}
static void
stencil_cse_scan(ASTNode* node, const ASTNode* scope, stencil_cse_entry** entries, size_t* n_entries, int* n_replaced)
{
	//TP: in textual order
	if(node->type & NODE_ASSIGNMENT && node->lhs)
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
		if(id && id->buffer)
		{
			for(size_t i = 0; i < *n_entries;)
			{
				if(str_vec_contains((*entries)[i].ids,id->buffer))
				{
					finalize_stencil_cse_entry(&(*entries)[i],n_replaced);
					(*entries)[i] = (*entries)[--(*n_entries)];
				}
				else ++i;
			}
		}
	}
	if(node->lhs) stencil_cse_scan(node->lhs,scope,entries,n_entries,n_replaced);
	if(node->rhs) stencil_cse_scan(node->rhs,scope,entries,n_entries,n_replaced);
	if(!(node->type & NODE_FUNCTION_CALL)) return;
	ASTNode* statement = statement_in_scope(node,scope);
	if(!statement) return;
	const char* key = stencil_call_key(node);
	if(!key) return;
	for(size_t i = 0; i < *n_entries; ++i)
		if((*entries)[i].key == key)
		{
			push_node(&(*entries)[i].calls,node);
			return;
		}
	*entries = realloc(*entries,sizeof(stencil_cse_entry)*(*n_entries+1));
	stencil_cse_entry entry = {.key = key, .statement = statement, .call_str = intern(combine_all_new_with_whitespace(node)), .ids = VEC_INITIALIZER, .calls = VEC_INITIALIZER};
	collect_stencil_cse_identifiers(node->rhs,&entry.ids);
	push_node(&entry.calls,node);
	(*entries)[(*n_entries)++] = entry;
}
static int
eliminate_duplicate_stencil_calls(ASTNode* node)
{
	int res = 0;
	if(node->lhs) res += eliminate_duplicate_stencil_calls(node->lhs);
	if(node->rhs) res += eliminate_duplicate_stencil_calls(node->rhs);
	if(!(node->type & NODE_BEGIN_SCOPE)) return res;
	stencil_cse_entry* entries = NULL;
	size_t n_entries = 0;
	if(node->lhs) stencil_cse_scan(node->lhs,node,&entries,&n_entries,&res);
	if(node->rhs) stencil_cse_scan(node->rhs,node,&entries,&n_entries,&res);
	for(size_t i = 0; i < n_entries; ++i) finalize_stencil_cse_entry(&entries[i],&res);
	free(entries);
	return res;
}

//TP: removes the definitions of stencil lambdas that are not called in the kernel anymore, e.g. after all calls were replaced with preloaded values
static bool
called_as_function(const char* text, const char* name, const char* skip_begin, const char* skip_end)
{
	const size_t len = strlen(name);
	for(const char* p = strstr(text,name); p; p = strstr(p+1,name))
	{
		if(skip_begin && p >= skip_begin && p < skip_end) continue;
		if(p > text && (isalnum((unsigned char)p[-1]) || p[-1] == '_')) continue;
		const char* q = p + len;
		while(*q == ' ') ++q;
		if(*q == '(') return true;
	}
	return false;
}
//TP: the text of node without a length limit (combine_all_new uses a fixed size static buffer)
static void
print_node_text(FILE* fp, const ASTNode* node)
{
	if(node->prefix)  fputs(node->prefix,fp);
	if(node->lhs)     print_node_text(fp,node->lhs);
	if(node->buffer)  fputs(node->buffer,fp);
	if(node->infix)   fputs(node->infix,fp);
	if(node->rhs)     print_node_text(fp,node->rhs);
	if(node->postfix) fputs(node->postfix,fp);
}
static int
remove_unreferenced_stencil_lambdas(char* sdefinitions, const char* body)
{
	int res = 0;
	bool changed = true;
	while(changed)
	{
		changed = false;
		//TP: each stencil has also a version for profiles (stencilgen emits a stub returning NAN if it is not called on profiles)
		for(size_t i = 0; i < 2*num_symbols[0]; ++i)
		{
			if(symbol_table[i/2].tspecifier != STENCIL_STR) continue;
			const char* name = (i % 2) ? sprintf_intern("%s_profile",symbol_table[i/2].identifier) : symbol_table[i/2].identifier;
			char* start = strstr(sdefinitions,sprintf_intern("const auto %s __attribute__((unused)) = [&](",name));
			if(!start) continue;
			char* open = strchr(start,'{');
			if(!open) continue;
			int level = 0;
			char* end = open;
			for(; *end; ++end)
			{
				if(*end == '{') ++level;
				if(*end == '}' && --level == 0) break;
			}
			if(!*end || end[1] != ';') continue;
			end += 2;
			if(called_as_function(body,name,NULL,NULL) || called_as_function(sdefinitions,name,start,end)) continue;
			memmove(start,end,strlen(end)+1);
			++res;
			changed = true;
		}
	}
	return res;
}

//TP: removes the cases of the switch of a stencil lambda that return preloaded values of fields the remaining calls of the stencil
//    in the kernel can not be called with, e.g. derxy_stencil(F_UX) was replaced with fF_UX_sderxy_stencil so case F_UX is dead
//    if the only remaining call is derxy_stencil(Field(AC_iuud__mod__cdata[k-1]+...)) in a loop whose fields are the dust velocities.
//    The fields of a call are known if the argument is known at compile time, or for all values of the enclosing loop variable
//    (as in canonical_field_key). Conservative: nothing is removed if some use of the stencil is not such a call
static int
count_identifier_occurrences(const char* text, const char* name, const char* skip_begin, const char* skip_end)
{
	int res = 0;
	const size_t len = strlen(name);
	for(const char* p = strstr(text,name); p; p = strstr(p+1,name))
	{
		if(skip_begin && p >= skip_begin && p < skip_end) continue;
		if(p > text && (isalnum((unsigned char)p[-1]) || p[-1] == '_')) continue;
		if(isalnum((unsigned char)p[len]) || p[len] == '_') continue;
		++res;
	}
	return res;
}
static bool
add_possible_stencil_call_fields(const ASTNode* arg, bool* fields, const size_t n_fields)
{
	//TP: combine_all_new returns a static buffer that the evaluation overwrites
	const char* str = intern(combine_all_new(arg));
	bool* tmp = calloc(n_fields+1,sizeof(bool));
	bool res = false;
	const ac_field_eval_env no_env = {NULL,0};
	ac_field_eval_value val = eval_field_expr_str(str,no_env,0);
	if(val.kind == 2 || val.kind == 3)
	{
		res = true;
		for(int c = 0; c < (val.kind == 2 ? 1 : 3); ++c)
		{
			if(val.v[c] < 0 || (size_t)val.v[c] >= n_fields) res = false;
			else tmp[val.v[c]] = true;
		}
	}
	else
	{
		string_vec ids = VEC_INITIALIZER;
		collect_stencil_cse_identifiers(arg,&ids);
		for(size_t i = 0; i < ids.size && !res; ++i)
		{
			int start = 0, end = 0;
			if(!get_enclosing_loop_range(arg,ids.data[i],&start,&end)) continue;
			if(end - start <= 0 || end - start > 4096) continue;
			memset(tmp,0,sizeof(bool)*n_fields);
			bool ok = true;
			for(int k = start; k < end && ok; ++k)
			{
				const ac_field_eval_env env = {ids.data[i],k};
				val = eval_field_expr_str(str,env,0);
				if(val.kind != 2 && val.kind != 3) { ok = false; break; }
				for(int c = 0; c < (val.kind == 2 ? 1 : 3); ++c)
				{
					if(val.v[c] < 0 || (size_t)val.v[c] >= n_fields) ok = false;
					else tmp[val.v[c]] = true;
				}
			}
			res = ok;
		}
		free_str_vec(&ids);
	}
	if(res) for(size_t i = 0; i < n_fields; ++i) fields[i] |= tmp[i];
	free(tmp);
	return res;
}
static bool
collect_stencil_call_fields(const ASTNode* node, const char* name, bool* fields, const size_t n_fields, int* n_calls)
{
	bool res = true;
	if(node->lhs) res &= collect_stencil_call_fields(node->lhs,name,fields,n_fields,n_calls);
	if(node->rhs) res &= collect_stencil_call_fields(node->rhs,name,fields,n_fields,n_calls);
	if(!(node->type & NODE_FUNCTION_CALL) || !node->lhs || !node->rhs) return res;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
	//TP: name "previous_base" stands for all the previous calls: previous_base directly and through the previous wrapper
	if(!id || !id->buffer) return res;
	if(!strcmp(name,"previous_base") ? !is_previous_call_name(id->buffer) : strcmp(id->buffer,name) != 0) return res;
	++(*n_calls);
	node_vec args = get_nodes_in_list(node->rhs);
	if(args.size != 1) res = false;
	else res &= add_possible_stencil_call_fields(args.data[0],fields,n_fields);
	free_node_vec(&args);
	return res;
}
//TP: whether node is inside a loop: there a read would be repeated in every iteration
static bool
is_inside_loop(const ASTNode* node)
{
	for(const ASTNode* n = node->parent; n; n = n->parent)
	{
		const ASTNode* head = n->lhs;
		if(head && head->lhs && head->lhs->buffer &&
		   (!strcmp(head->lhs->buffer,"for") || !strcmp(head->lhs->buffer,"while") || !strcmp(head->lhs->buffer,"do"))) return true;
		if(n->type & NODE_KFUNCTION) return false;
		if(n->type & NODE_DFUNCTION) return true; //TP: a lambda can be called many times
	}
	return false;
}
static int
count_identifier_nodes_inside_loops(const ASTNode* node, const char* name)
{
	int res = 0;
	if(node->lhs) res += count_identifier_nodes_inside_loops(node->lhs,name);
	if(node->rhs) res += count_identifier_nodes_inside_loops(node->rhs,name);
	if(node->token == IDENTIFIER && node->buffer && !strcmp(node->buffer,name) && is_inside_loop(node)) ++res;
	return res;
}
static int
replace_identifier_nodes(ASTNode* node, const char* name, const char* replacement)
{
	int res = 0;
	if(node->lhs) res += replace_identifier_nodes(node->lhs,name,replacement);
	if(node->rhs) res += replace_identifier_nodes(node->rhs,name,replacement);
	if(node->token == IDENTIFIER && node->buffer && !strcmp(node->buffer,name) && !node->lhs && !node->rhs)
	{
		replace_node(node,create_primary_expression(replacement));
		++res;
	}
	return res;
}
//TP: a previous value preloaded by stencilgen (const auto fF_prev = <read>;) that is used once in the kernel after the cases of
//    previous_base returning it were pruned is read at its use instead: the same number of reads, but the value is not live from the
//    start of the kernel, so the statements using it can be moved to where the value is needed (sink_accumulators).
//    An unused one is removed
static int
inline_single_use_previous_preloads(char* sdefinitions, ASTNode* kernel_body, const char* kernel_text, const char* dfuncs_text)
{
	int res = 0;
	const char* decl_prefix = "const auto f";
	for(char* decl = strstr(sdefinitions,decl_prefix); decl; )
	{
		char* name_begin = decl + strlen("const auto ");
		char* eq = strstr(name_begin," = ");
		char* semi = eq ? strchr(eq,';') : NULL;
		if(!eq || !semi) break;
		const char* name = sprintf_intern("%.*s",(int)(eq-name_begin),name_begin);
		const size_t name_len = strlen(name);
		const bool is_prev = name_len > 5 && !strcmp(name+name_len-5,"_prev") && !strchr(name,' ');
		char* decl_end = semi+1;
		if(!is_prev || count_identifier_occurrences(sdefinitions,name,decl,decl_end))
		{
			decl = strstr(decl_end,decl_prefix);
			continue;
		}
		const int uses = count_identifier_occurrences(kernel_text,name,NULL,NULL);
		const int dfunc_uses = count_identifier_occurrences(dfuncs_text,name,NULL,NULL);
		bool remove = false;
		if(uses == 0 && dfunc_uses == 0) remove = true;
		//TP: one use in the text is one read only if it is not repeated by a loop
		else if(uses == 1 && dfunc_uses == 0 && kernel_body && !count_identifier_nodes_inside_loops(kernel_body,name))
		{
			const char* read = sprintf_intern("(%.*s)",(int)(semi-(eq+3)),eq+3);
			remove = replace_identifier_nodes(kernel_body,name,read) == 1;
			if(!remove) fatal("inline_single_use_previous_preloads: %s occurs once in the kernel text but not once as an identifier\n",name);
		}
		if(remove)
		{
			if(*decl_end == '\n') ++decl_end;
			memmove(decl,decl_end,strlen(decl_end)+1);
			++res;
			decl = strstr(decl,decl_prefix);
		}
		else decl = strstr(decl_end,decl_prefix);
	}
	return res;
}
//TP: the definition in text that equals def ignoring whitespace, as [*begin,*end). Both NULL if there is none
static void
find_dfunc_definition(const char* text, const char* def, const char** begin, const char** end)
{
	*begin = *end = NULL;
	//TP: the definition starts with "auto <name> "
	const char* name_end = strchr(def+strlen("auto "),' ');
	if(strncmp(def,"auto ",5) || !name_end) return;
	const char* head = sprintf_intern("%.*s",(int)(name_end-def),def);
	for(const char* p = strstr(text,head); p; p = strstr(p+1,head))
	{
		const char* d = def;
		const char* t = p;
		while(*d && *t)
		{
			if(isspace((unsigned char)*d)) { ++d; continue; }
			if(isspace((unsigned char)*t)) { ++t; continue; }
			if(*d != *t) break;
			++d; ++t;
		}
		while(*d && isspace((unsigned char)*d)) ++d;
		if(!*d) { *begin = p; *end = t; return; }
	}
}
//TP: removes the cases of the lambda name (in sdefinitions) whose field the remaining calls can not be called with.
//    case_fmt: the case of a field, with the field name twice. allowed_dfunc: the one definition in dfuncs_text that may refer to the lambda
//    (the previous wrapper), NULL if none
static int
prune_unreachable_lambda_cases(char* sdefinitions, const char* name, const char* case_fmt, const char* allowed_dfunc,
			       const ASTNode* kernel_body, const char* kernel_text, const char* dfuncs_text)
{
	int res = 0;
	const string_vec field_names = get_field_enum_names();
	char* start = strstr(sdefinitions,sprintf_intern("const auto %s __attribute__((unused)) = [&](",name));
	if(!start) return res;
	char* open = strchr(start,'{');
	if(!open) return res;
	int level = 0;
	char* end = open;
	for(; *end; ++end)
	{
		if(*end == '{') ++level;
		if(*end == '}' && --level == 0) break;
	}
	if(!*end) return res;
	const bool is_previous = !strcmp(name,"previous_base");
	const char* wrapper = is_previous ? "previous_AC_MANGLED_NAME__Field" : NULL;
	//TP: the lambda itself contains the name once. Any other use outside the kernel body is not analyzed, so nothing is removed then
	const char* allowed_begin = NULL;
	const char* allowed_end   = NULL;
	if(allowed_dfunc) find_dfunc_definition(dfuncs_text,allowed_dfunc,&allowed_begin,&allowed_end);
	if(allowed_dfunc && !allowed_begin && count_identifier_occurrences(dfuncs_text,name,NULL,NULL)) return res;
	if(count_identifier_occurrences(dfuncs_text,name,allowed_begin,allowed_end) || count_identifier_occurrences(sdefinitions,name,start,end)) return res;
	if(wrapper && (count_identifier_occurrences(dfuncs_text,wrapper,allowed_begin,allowed_end) || count_identifier_occurrences(sdefinitions,wrapper,NULL,NULL))) return res;
	bool* fields = calloc(field_names.size+1,sizeof(bool));
	int n_calls = 0;
	const bool known = kernel_body && collect_stencil_call_fields(kernel_body,name,fields,field_names.size,&n_calls);
	const int n_uses = count_identifier_occurrences(kernel_text,name,NULL,NULL) + (wrapper ? count_identifier_occurrences(kernel_text,wrapper,NULL,NULL) : 0);
	if(known && n_calls == n_uses)
	{
		for(size_t f = 0; f < field_names.size; ++f)
		{
			if(fields[f]) continue;
			const char* field = field_names.data[f];
			const char* pattern = sprintf_intern(case_fmt,field,field);
			char* p = strstr(open,pattern);
			if(!p || p >= end) continue;
			size_t n = strlen(pattern);
			if(p[n] == '\n') ++n;
			memmove(p,p+n,strlen(p+n)+1);
			end -= n;
			++res;
		}
	}
	free(fields);
	return res;
}
static int
prune_unreachable_stencil_cases(char* sdefinitions, const ASTNode* kernel_body, const char* kernel_text, const char* dfuncs_text)
{
	int res = 0;
	for(size_t i = 0; i < num_symbols[0]; ++i)
	{
		if(symbol_table[i].tspecifier != STENCIL_STR) continue;
		const char* name = symbol_table[i].identifier;
		res += prune_unreachable_lambda_cases(sdefinitions,name,sprintf_intern("case %%s: return f%%s_s%s;",name),NULL,kernel_body,kernel_text,dfuncs_text);
	}
	//TP: the cases of previous_base returning the preloaded previous values, e.g. fF_UX_prev that previous(F_DUST_VELOCITY[k].x) in a loop
	//    can not return
	res += prune_unreachable_lambda_cases(sdefinitions,"previous_base","case %s: { return f%s_prev; }",
					      "auto previous_AC_MANGLED_NAME__Field __attribute__((unused)) =[&](const Field &s){ return previous_base(s); };",
					      kernel_body,kernel_text,dfuncs_text);
	return res;
}

//TP: folding of always-zero local variables in kernels, e.g. maxdiffus2*cdtv21 -> maxdiffus2 and dt1 = a + maxdiffus2 -> dt1 = a
//    A local scalar is zero if every assignment to it in the kernel is a plain "=" of a zero literal or of another zero variable,
//    and it is never written otherwise (compound assignment, address taken, member/element writes, passed as such to a call).
//    zero*x is folded only if x is a literal, a zero variable or a real run-time parameter:
//    such parameters (dconst, run_const, or with values overridden at compile time) are assumed to be finite:
//    0*inf or 0*NaN would make the result NaN, also on the CPU.
//    The sign of zero is not preserved (a + 0 -> a).
static const char*
zero_fold_core_text(const ASTNode* node)
{
	//TP: the text of the expression without whitespace, outer parentheses, unary signs and AcReal(...) casts
	const char* str = combine_all_new(node);
	char* s = strdup(str);
	size_t n = 0;
	for(const char* p = str; *p; ++p) if(!isspace((unsigned char)*p)) s[n++] = *p;
	s[n] = '\0';
	char* b = s;
	bool changed = true;
	while(changed)
	{
		changed = false;
		size_t len = strlen(b);
		if(*b == '-' || *b == '+') { ++b; changed = true; continue; }
		const char* casts[] = {"AcReal(","real(","(AcReal)","(real)"};
		for(size_t i = 0; i < sizeof(casts)/sizeof(casts[0]) && !changed; ++i)
		{
			const size_t cl = strlen(casts[i]);
			if(strncmp(b,casts[i],cl)) continue;
			if(casts[i][0] == '(') { b += cl; changed = true; }
			else if(len > cl && b[len-1] == ')') { b[len-1] = '\0'; b += cl; changed = true; }
		}
		if(changed) continue;
		if(len >= 2 && b[0] == '(' && b[len-1] == ')')
		{
			//TP: only if the parentheses match each other
			int level = 0;
			bool outer = true;
			for(size_t i = 0; i < len-1; ++i)
			{
				if(b[i] == '(') ++level;
				if(b[i] == ')') --level;
				if(level == 0) { outer = false; break; }
			}
			if(outer) { b[len-1] = '\0'; ++b; changed = true; }
		}
	}
	const char* res = intern(b);
	free(s);
	return res;
}
static bool
is_zero_literal_text(const char* s)
{
	if(!*s || !(isdigit((unsigned char)*s) || *s == '.')) return false;
	char* end = NULL;
	const double val = strtod(s,&end);
	if(end == s) return false;
	while(*end == 'f' || *end == 'F' || *end == 'l' || *end == 'L') ++end;
	return *end == '\0' && val == 0.0;
}
static bool
zero_fold_is_zero(const ASTNode* node, const string_vec* zero_vars)
{
	const char* s = zero_fold_core_text(node);
	return is_zero_literal_text(s) || str_vec_contains(*zero_vars,s);
}
static bool
zero_fold_is_finite(const ASTNode* node, const string_vec* zero_vars)
{
	const char* s = zero_fold_core_text(node);
	if(is_zero_literal_text(s) || str_vec_contains(*zero_vars,s)) return true;
	char* end = NULL;
	strtod(s,&end);
	if(end != s && *end == '\0') return true;
	const Symbol* sym = get_symbol(NODE_VARIABLE_ID,s,NULL);
	return sym && (sym->tspecifier == REAL_STR || sym->tspecifier == INT_STR || sym->tspecifier == FLOAT_STR)
		   && (str_vec_contains(sym->tqualifiers,DCONST_STR) || str_vec_contains(sym->tqualifiers,RUN_CONST_STR)
		       || str_vec_contains(sym->tqualifiers,OVERRIDE_STR));
}
static bool
zero_fold_simple_lhs(const ASTNode* lhs, const char** name)
{
	if(get_node(NODE_STRUCT_EXPRESSION | NODE_ARRAY_ACCESS,lhs)) return false;
	const ASTNode* id = get_node_by_token(IDENTIFIER,lhs);
	if(!id || !id->buffer) return false;
	const ASTNode* tspec = get_node(NODE_TSPEC,lhs);
	if(tspec)
	{
		const char* t = zero_fold_core_text(tspec);
		if(strcmp(t,"real") && strcmp(t,"AcReal") && strcmp(t,"int") && strcmp(t,"float") && strcmp(t,"auto") && strcmp(t,"constAcReal") && strcmp(t,"constreal")) return false;
	}
	*name = intern(id->buffer);
	return true;
}
static void
zero_fold_collect(const ASTNode* node, const string_vec* zero_vars, string_vec* assigned, string_vec* bad)
{
	if(node->lhs) zero_fold_collect(node->lhs,zero_vars,assigned,bad);
	if(node->rhs) zero_fold_collect(node->rhs,zero_vars,assigned,bad);
	if((node->type & NODE_ASSIGNMENT) && node->lhs)
	{
		const char* name = NULL;
		const bool simple = zero_fold_simple_lhs(node->lhs,&name);
		const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
		if(!simple)
		{
			if(id && id->buffer) push(bad,intern(id->buffer));
			//TP: the base of a member/element write
			const ASTNode* base = node->lhs;
			while(base->lhs) base = base->lhs;
			if(base->token == IDENTIFIER && base->buffer) push(bad,intern(base->buffer));
			return;
		}
		const ASTNode* body = node->rhs;
		const char* op = (body && body->lhs && body->lhs->buffer) ? body->lhs->buffer : NULL;
		node_vec values = (body && body->rhs) ? get_nodes_in_list(body->rhs) : (node_vec)VEC_INITIALIZER;
		const bool zero = op && !strcmp(op,"=") && values.size == 1 && zero_fold_is_zero(values.data[0],zero_vars);
		free_node_vec(&values);
		if(zero) push(assigned,name);
		else push(bad,name);
		return;
	}
	if(node->token == UNARY_OP && node->buffer && !strcmp(node->buffer,"&") && node->parent && node->parent->rhs)
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,node->parent->rhs);
		if(id && id->buffer) push(bad,intern(id->buffer));
	}
	if((node->type & NODE_FUNCTION_CALL) && node->lhs && node->rhs)
	{
		//TP: a bare variable as an argument of a call that might write to it
		const ASTNode* callee = get_node_by_token(IDENTIFIER,node->lhs);
		const char* pure[] = {"max","min","sqrt","abs","fabs","exp","log","pow","sin","cos","tan","real","AcReal","float","int","sum","fmax","fmin","tanh","sign"};
		bool is_pure = false;
		for(size_t i = 0; callee && callee->buffer && i < sizeof(pure)/sizeof(pure[0]); ++i) is_pure |= !strcmp(callee->buffer,pure[i]);
		if(!is_pure)
		{
			node_vec args = get_nodes_in_list(node->rhs);
			for(size_t i = 0; i < args.size; ++i)
			{
				const ASTNode* id = get_node_by_token(IDENTIFIER,args.data[i]);
				if(id && id->buffer && zero_fold_core_text(args.data[i]) == intern(id->buffer)) push(bad,intern(id->buffer));
			}
			free_node_vec(&args);
		}
	}
}
static bool
zero_fold_is_global(const char* name)
{
	const Symbol* sym = get_symbol(NODE_VARIABLE_ID,name,NULL);
	return sym && (str_vec_contains(sym->tqualifiers,DCONST_STR) || str_vec_contains(sym->tqualifiers,RUN_CONST_STR)
		       || str_vec_contains(sym->tqualifiers,OUTPUT_STR) || str_vec_contains(sym->tqualifiers,GLOBAL_MEM_STR)
		       || str_vec_contains(sym->tqualifiers,CONST_STR) || sym->tspecifier == FIELD_STR);
}
static int
zero_fold_expressions(ASTNode* node, const string_vec* zero_vars)
{
	int res = 0;
	if(node->lhs) res += zero_fold_expressions(node->lhs,zero_vars);
	if(node->rhs) res += zero_fold_expressions(node->rhs,zero_vars);
	if(!(node->type & NODE_BINARY_EXPRESSION) || !node->lhs || !node->rhs || !node->rhs->lhs || !node->rhs->rhs) return res;
	if(node->prefix || node->postfix || node->infix || !node->parent) return res;
	const char* op = node->rhs->lhs->buffer;
	if(!op) return res;
	ASTNode* a = node->lhs;
	ASTNode* b = node->rhs->rhs;
	ASTNode* replacement = NULL;
	if(!strcmp(op,"*"))
	{
		if(zero_fold_is_zero(a,zero_vars) && zero_fold_is_finite(b,zero_vars)) replacement = a;
		else if(zero_fold_is_zero(b,zero_vars) && zero_fold_is_finite(a,zero_vars)) replacement = b;
	}
	else if(!strcmp(op,"+"))
	{
		if(zero_fold_is_zero(b,zero_vars)) replacement = a;
		else if(zero_fold_is_zero(a,zero_vars)) replacement = b;
	}
	else if(!strcmp(op,"-"))
	{
		if(zero_fold_is_zero(b,zero_vars)) replacement = a;
	}
	if(!replacement) return res;
	replace_node(node,replacement);
	return res+1;
}
static int
fold_zero_locals_in_kernel(ASTNode* kernel_body)
{
	int res = 0;
	string_vec zero_vars = VEC_INITIALIZER;
	while(true)
	{
		string_vec assigned = VEC_INITIALIZER;
		string_vec bad = VEC_INITIALIZER;
		zero_fold_collect(kernel_body,&zero_vars,&assigned,&bad);
		string_vec new_zero_vars = VEC_INITIALIZER;
		for(size_t i = 0; i < assigned.size; ++i)
			if(!str_vec_contains(bad,assigned.data[i]) && !str_vec_contains(new_zero_vars,assigned.data[i]) && !zero_fold_is_global(assigned.data[i]))
				push(&new_zero_vars,assigned.data[i]);
		free_str_vec(&assigned);
		free_str_vec(&bad);
		const int folded = zero_fold_expressions(kernel_body,&new_zero_vars);
		const bool same = new_zero_vars.size == zero_vars.size;
		free_str_vec(&zero_vars);
		zero_vars = new_zero_vars;
		res += folded;
		if(!folded && same) break;
	}
	free_str_vec(&zero_vars);
	return res;
}
static int
fold_zero_locals(ASTNode* node)
{
	if(node->type & NODE_KFUNCTION) return node->rhs ? fold_zero_locals_in_kernel(node->rhs) : 0;
	int res = 0;
	if(node->lhs) res += fold_zero_locals(node->lhs);
	if(node->rhs) res += fold_zero_locals(node->rhs);
	return res;
}

//TP: sinking of accumulators towards their use to shorten their lifetimes (register pressure), e.g. the CFL accumulators
//    maxadvec, maxdiffus, ... which are initialized at the start of the RHS kernel, updated as the physics goes along
//    and used only at the end to compute dt1_max.
//    Works on the top-level statements of each kernel: the initialization and the top-level updates of an accumulator,
//    together with temporaries used only by them, are moved as a block (in their original order, so the result is bitwise the same)
//    to just before the first statement that uses the accumulator and can not be moved (e.g. a loop that also updates it, or its final use).
//    A move is legal if no statement moved over writes something the block reads or reads/writes something the block writes.
//    A move is done only if it is proven to be beneficial at the granularity of top-level statements:
//    the live register units (sum over live local variables of the size of their type) are not higher at any statement
//    and lower at some. Variables of unknown type whose lifetimes would get longer block the move.
typedef struct
{
	ASTNode* node;
	string_vec reads;
	string_vec writes;
	const char* kill;    //variable defined (fully overwritten before being read) by the statement, NULL if none
	bool movable;        //a plain assignment to a local scalar variable without side effects
	const char* target;  //the variable assigned by a movable statement
	int_vec read_locals; //indices of the locals read, in sink_locals
	int kill_local;      //index of kill in sink_locals, -1 if none or not a local
} sink_stmt;
typedef struct
{
	string_vec names;
	int_vec    units; //-1 if unknown
} sink_locals;

static void
sink_collect_identifiers(const char* text, string_vec* dst)
{
	const char* p = text;
	while(*p)
	{
		if(*p == '"')
		{
			++p;
			while(*p && *p != '"') { if(*p == '\\' && p[1]) ++p; ++p; }
			if(*p) ++p;
			continue;
		}
		if(isalpha((unsigned char)*p) || *p == '_')
		{
			const char* start = p;
			while(isalnum((unsigned char)*p) || *p == '_') ++p;
			const char* prev = start;
			while(prev > text && isspace((unsigned char)prev[-1])) --prev;
			const bool member = prev > text && (prev[-1] == '.' || (prev[-1] == '>' && prev-1 > text && prev[-2] == '-'));
			if(!member)
			{
				char* tmp = strndup(start,p-start);
				const char* id = intern(tmp);
				free(tmp);
				if(!str_vec_contains(*dst,id)) push(dst,id);
			}
			continue;
		}
		if(isdigit((unsigned char)*p))
		{
			while(isalnum((unsigned char)*p) || *p == '.' || *p == '_') ++p;
			continue;
		}
		++p;
	}
}
static char*
sink_node_text(const ASTNode* node)
{
	char* text = NULL;
	size_t size = 0;
	FILE* fp = open_memstream(&text,&size);
	print_node_text(fp,node);
	fclose(fp);
	return text;
}
static bool
sink_text_has_code(const char* s)
{
	//TP: a statement separator or an assignment outside comments, e.g. code that another pass put into a prefix as text.
	//    Decorations like casts, member access, AC_READ_ONLY_LOAD( and comments are not code in this sense
	if(!s) return false;
	bool has_identifier = false;
	bool has_separator  = false;
	for(const char* p = s; *p; ++p)
	{
		if(isalnum((unsigned char)*p) || *p == '_') has_identifier = true;
		if(p[0] == '/' && p[1] == '*')
		{
			const char* end = strstr(p+2,"*/");
			if(!end) return true;
			p = end+1;
			continue;
		}
		if(p[0] == '/' && p[1] == '/')
		{
			while(*p && *p != '\n') ++p;
			if(!*p) break;
			continue;
		}
		if(*p == ';') has_separator = true;
		if(*p == '=')
		{
			const bool comparison = (p > s && strchr("=!<>",p[-1])) || p[1] == '=';
			if(!comparison) has_separator = true;
			if(p[1] == '=') ++p;
		}
	}
	//TP: a lone statement terminator ";" or the "=" of a declaration initializer are not code
	return has_identifier && has_separator;
}
static bool
sink_has_text_outside_ast(const ASTNode* node)
{
	//TP: code that other passes put into prefixes/postfixes as text: the statements in it are not visible in the AST
	if(sink_text_has_code(node->prefix))  return true;
	if(sink_text_has_code(node->postfix)) return true;
	if(sink_text_has_code(node->infix)) return true;
	if(node->lhs && sink_has_text_outside_ast(node->lhs)) return true;
	if(node->rhs && sink_has_text_outside_ast(node->rhs)) return true;
	return false;
}
static void
sink_collect_writes(const ASTNode* node, string_vec* dst)
{
	if(node->lhs) sink_collect_writes(node->lhs,dst);
	if(node->rhs) sink_collect_writes(node->rhs,dst);
	if((node->type & NODE_ASSIGNMENT) && node->lhs)
	{
		const ASTNode* base = node->lhs;
		const ASTNode* id = get_node_by_token(IDENTIFIER,base);
		if(id && id->buffer && !str_vec_contains(*dst,intern(id->buffer))) push(dst,intern(id->buffer));
		while(base->lhs) base = base->lhs;
		if(base->token == IDENTIFIER && base->buffer && !str_vec_contains(*dst,intern(base->buffer))) push(dst,intern(base->buffer));
	}
	if(node->token == UNARY_OP && node->buffer && !strcmp(node->buffer,"&") && node->parent && node->parent->rhs)
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,node->parent->rhs);
		if(id && id->buffer && !str_vec_contains(*dst,intern(id->buffer))) push(dst,intern(id->buffer));
	}
	//TP: declarations can carry their initializer as text
	if(node->type & NODE_DECLARATION)
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,node);
		if(id && id->buffer && !str_vec_contains(*dst,intern(id->buffer))) push(dst,intern(id->buffer));
	}
}
static int sink_type_units(const char* type);
static bool
sink_is_pure_call_name(const char* name)
{
	//TP: previous() is pure: it is the value at the start of the kernel regardless of the writes in it
	//    (acAnalysisCheckForDSLErrors in stencil_accesses.cpp checks that it is never called after a write to the field)
	const char* pure[] = {"max","min","sqrt","abs","fabs","exp","log","pow","sin","cos","tan","tanh","real","AcReal","float","int",
			      "sum","fmax","fmin","sign","dot","cross","norm","len","sqr","square","fabsf","sqrtf","previous","previous_base"};
	char* base = strdup(name);
	char* mangled = strstr(base,"_AC_MANGLED_NAME_");
	if(mangled) *mangled = '\0';
	bool res = false;
	for(size_t i = 0; i < sizeof(pure)/sizeof(pure[0]); ++i) res |= !strcmp(base,pure[i]);
	free(base);
	return res;
}
static bool
sink_calls_are_pure(const ASTNode* node)
{
	if((node->type & NODE_FUNCTION_CALL) && node->lhs && node->token != CAST)
	{
		const ASTNode* callee = get_node_by_token(IDENTIFIER,node->lhs);
		//TP: casts e.g. AcReal(0.) have a type as the callee
		const bool cast = !callee && sink_type_units(combine_all_new(node->lhs)) > 0;
		if(!cast && (!callee || !callee->buffer || !sink_is_pure_call_name(callee->buffer))) return false;
	}
	if(node->lhs && !sink_calls_are_pure(node->lhs)) return false;
	if(node->rhs && !sink_calls_are_pure(node->rhs)) return false;
	return true;
}
static int
sink_count_nodes(const ASTNode* node, const NodeType type)
{
	int res = (node->type & type) ? 1 : 0;
	if(node->lhs) res += sink_count_nodes(node->lhs,type);
	if(node->rhs) res += sink_count_nodes(node->rhs,type);
	return res;
}
//TP: a whole local variable, possibly declared here with a type of known size (vectors and const references included)
static bool
sink_simple_lhs(const ASTNode* lhs, const char** name)
{
	if(get_node(NODE_STRUCT_EXPRESSION | NODE_ARRAY_ACCESS,lhs)) return false;
	const ASTNode* id = get_node_by_token(IDENTIFIER,lhs);
	if(!id || !id->buffer) return false;
	const ASTNode* tspec = get_node(NODE_TSPEC,lhs);
	if(tspec && sink_type_units(combine_all_new(tspec)) <= 0) return false;
	*name = intern(id->buffer);
	return true;
}
static sink_stmt
sink_analyze_statement(ASTNode* stmt)
{
	sink_stmt res = {.node = stmt, .reads = VEC_INITIALIZER, .writes = VEC_INITIALIZER, .kill = NULL, .movable = false, .target = NULL, .read_locals = VEC_INITIALIZER, .kill_local = -1};
	char* text = sink_node_text(stmt);
	const bool hidden_code = sink_has_text_outside_ast(stmt);
	sink_collect_writes(stmt,&res.writes);
	const ASTNode* assignment = get_node(NODE_ASSIGNMENT,stmt);
	string_vec all_ids = VEC_INITIALIZER;
	sink_collect_identifiers(text,&all_ids);
	const bool control = str_vec_contains(all_ids,intern("return")) || str_vec_contains(all_ids,intern("for")) || str_vec_contains(all_ids,intern("while"))
			  || str_vec_contains(all_ids,intern("break")) || str_vec_contains(all_ids,intern("continue")) || str_vec_contains(all_ids,intern("goto"));
	free_str_vec(&all_ids);
	const bool single_assignment = assignment && sink_count_nodes(stmt,NODE_ASSIGNMENT) == 1
				       && !get_node(NODE_BEGIN_SCOPE | NODE_IF | NODE_FUNCTION,stmt) && !control;
	const char* simple_lhs = NULL;
	if(single_assignment && !hidden_code && sink_simple_lhs(assignment->lhs,&simple_lhs) && assignment->rhs && assignment->rhs->rhs)
	{
		const ASTNode* body = assignment->rhs;
		const char* op = body->lhs && body->lhs->buffer ? body->lhs->buffer : NULL;
		node_vec values = get_nodes_in_list(body->rhs);
		const bool pure = values.size == 1 && sink_calls_are_pure(body->rhs) && !get_node(NODE_ARRAY_INITIALIZER,body->rhs);
		free_node_vec(&values);
		if(op && pure && (!strcmp(op,"=") || !strcmp(op,"+=") || !strcmp(op,"-=") || !strcmp(op,"*=")))
		{
			char* rhs_text = sink_node_text(body->rhs);
			sink_collect_identifiers(rhs_text,&res.reads);
			free(rhs_text);
			if(strcmp(op,"=")) push(&res.reads,simple_lhs);
			else if(!str_vec_contains(res.reads,simple_lhs)) res.kill = simple_lhs;
			res.movable = true;
			res.target  = simple_lhs;
			free(text);
			return res;
		}
	}
	sink_collect_identifiers(text,&res.reads);
	if(hidden_code)
	{
		//TP: treat everything in it as both read and written
		for(size_t i = 0; i < res.reads.size; ++i) if(!str_vec_contains(res.writes,res.reads.data[i])) push(&res.writes,res.reads.data[i]);
	}
	//TP: a declaration without initialization: the value before it is dead
	if(!assignment && get_node(NODE_DECLARATION,stmt) && get_node(NODE_TSPEC,stmt) && !get_node(NODE_FUNCTION_CALL | NODE_BEGIN_SCOPE,stmt))
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,get_node(NODE_DECLARATION,stmt));
		if(id && id->buffer)
		{
			//TP: neither a read nor a write: statements are only moved later, never before their declaration
			const char* name = intern(id->buffer);
			res.kill = name;
			string_vec reads = VEC_INITIALIZER, writes = VEC_INITIALIZER;
			for(size_t i = 0; i < res.reads.size; ++i)  if(res.reads.data[i]  != name) push(&reads,res.reads.data[i]);
			for(size_t i = 0; i < res.writes.size; ++i) if(res.writes.data[i] != name) push(&writes,res.writes.data[i]);
			free_str_vec(&res.reads); free_str_vec(&res.writes);
			res.reads = reads; res.writes = writes;
		}
	}
	free(text);
	return res;
}
static int
sink_type_units(const char* type)
{
	const int r = AC_DOUBLE_PRECISION ? 2 : 1;
	if(!type) return -1;
	if(strstr(type,"Matrix")) return 9*r;
	if(strstr(type,"AcReal3") || strstr(type,"real3")) return 3*r;
	if(strstr(type,"AcReal4") || strstr(type,"real4")) return 4*r;
	if(strstr(type,"AcReal2") || strstr(type,"real2")) return 2*r;
	if(strstr(type,"int3")) return 3;
	if(strstr(type,"AcReal") || strstr(type,"real")) return r;
	if(strstr(type,"float")) return 1;
	if(strstr(type,"double")) return 2;
	if(strstr(type,"int") || strstr(type,"bool") || strstr(type,"size_t")) return 1;
	return -1;
}
static void
sink_collect_declarations(const ASTNode* node, sink_locals* locals)
{
	if(node->lhs) sink_collect_declarations(node->lhs,locals);
	if(node->rhs) sink_collect_declarations(node->rhs,locals);
	//TP: also the declarations with initialization whose left side is not a declaration node (e.g. the ones of inlined functions)
	const bool typed_assignment = (node->type & NODE_ASSIGNMENT) && node->lhs && !(node->lhs->type & NODE_DECLARATION) && get_node(NODE_TSPEC,node->lhs);
	if(!(node->type & NODE_DECLARATION) && !typed_assignment) return;
	if(typed_assignment) node = node->lhs;
	const ASTNode* tspec = get_node(NODE_TSPEC,node);
	const ASTNode* id = get_node_by_token(IDENTIFIER,node);
	//TP: implicit declarations (x = expr in the DSL) have no type specifier, but the inferred type of the declaration
	const char* type = tspec ? combine_all_new(tspec) : node->expr_type;
	if(!type || !id || !id->buffer) return;
	const char* name = intern(id->buffer);
	const int units = sink_type_units(type);
	const int index = str_vec_get_index(locals->names,name);
	if(index >= 0)
	{
		//TP: same name declared with different types in different scopes
		if(locals->units.data[index] != units) locals->units.data[index] = -1;
		return;
	}
	push(&locals->names,name);
	push_int(&locals->units,units);
}
static bool
sink_reads(const sink_stmt* s, const char* v)  { return str_vec_contains(s->reads,v); }
static bool
sink_touches(const sink_stmt* s, const char* v){ return str_vec_contains(s->reads,v) || str_vec_contains(s->writes,v); }
//TP: live_in[i] for v over the statements in the order given by order[0..n)
static void
sink_liveness(const sink_stmt* stmts, const int* order, const int n, const char* v, bool* live_in)
{
	bool live = false;
	for(int i = n-1; i >= 0; --i)
	{
		const sink_stmt* s = &stmts[order[i]];
		if(sink_reads(s,v)) live = true;
		else if(s->kill == v) live = false;
		live_in[i] = live;
	}
}
//TP: whether moving the statements in group (sorted, original indices) to just before position t of the current order is legal and beneficial
//TP: old_total[p]: the live register units before statement p of the current order (p == n: end), old_max: their maximum
static bool
sink_try_move(sink_stmt* stmts, const int n, const bool* in_group, const int t, const sink_locals* locals, const string_vec* assigned_vars, int* new_order,
	      const long* old_total, const long old_max)
{
	//legality
	for(int i = 0; i < t; ++i)
	{
		if(!in_group[i]) continue;
		const sink_stmt* g = &stmts[i];
		for(int j = i+1; j < t; ++j)
		{
			if(in_group[j]) continue;
			const sink_stmt* x = &stmts[j];
			for(size_t k = 0; k < g->reads.size; ++k)  if(str_vec_contains(x->writes,g->reads.data[k])) return false;
			for(size_t k = 0; k < g->writes.size; ++k) if(sink_touches(x,g->writes.data[k])) return false;
		}
	}
	//new order: group members moved to just before t
	int m = 0;
	for(int i = 0; i < t; ++i) if(!in_group[i]) new_order[m++] = i;
	const int block_start = m;
	for(int i = 0; i < t; ++i) if(in_group[i]) new_order[m++] = i;
	const int block_end = m;
	for(int i = t; i < n; ++i) new_order[m++] = i;
	int* old_order = malloc(sizeof(int)*(n+1));
	for(int i = 0; i < n; ++i) old_order[i] = i;
	int* new_pos = malloc(sizeof(int)*(n+1));
	for(int i = 0; i < n; ++i) new_pos[new_order[i]] = i;
	//affected local variables: those touched by the group
	string_vec affected = VEC_INITIALIZER;
	for(int i = 0; i < t; ++i)
	{
		if(!in_group[i]) continue;
		const sink_stmt* g = &stmts[i];
		for(size_t k = 0; k < g->reads.size; ++k)  if(str_vec_contains(*assigned_vars,g->reads.data[k]) && !str_vec_contains(affected,g->reads.data[k])) push(&affected,g->reads.data[k]);
		for(size_t k = 0; k < g->writes.size; ++k) if(str_vec_contains(*assigned_vars,g->writes.data[k]) && !str_vec_contains(affected,g->writes.data[k])) push(&affected,g->writes.data[k]);
	}
	//delta[p] for the points of the new order: before each statement (p < n) and the end (p == n)
	long* delta = calloc(n+1,sizeof(long));
	bool* old_live = malloc(sizeof(bool)*(n+1));
	bool* new_live = malloc(sizeof(bool)*(n+1));
	bool ok = true;
	for(size_t a = 0; a < affected.size && ok; ++a)
	{
		const char* v = affected.data[a];
		const int index = str_vec_get_index(locals->names,v);
		const int units = index >= 0 ? locals->units.data[index] : -1;
		sink_liveness(stmts,old_order,n,v,old_live);
		sink_liveness(stmts,new_order,n,v,new_live);
		old_live[n] = new_live[n] = false;
		for(int p = 0; p < n; ++p)
		{
			//TP: the corresponding point of the old order: before the same statement, or before t for the points inside the moved block
			const int old_p = (p >= block_start && p < block_end) ? t : new_order[p];
			const int diff = (int)new_live[p] - (int)(old_p < n ? old_live[old_p] : false);
			if(diff > 0 && units < 0) { ok = false; break; }
			if(units > 0) delta[p] += diff*units;
		}
	}
	//TP: outside the moved block the pressure must not increase anywhere; inside it (temporaries of the block are live there)
	//    it must not exceed the old maximum, so the peak does not increase. And it has to decrease somewhere
	bool better = false;
	for(int p = 0; p < n && ok; ++p)
	{
		const bool in_block = p >= block_start && p < block_end;
		if(in_block)
		{
			const long total = (t < n ? old_total[t] : 0) + delta[p];
			if(total > old_max) ok = false;
			continue;
		}
		if(delta[p] > 0) ok = false;
		if(delta[p] < 0) better = true;
	}
	free(delta); free(old_live); free(new_live); free(old_order); free(new_pos);
	free_str_vec(&affected);
	return ok && better;
}
//TP: the statement list a statement only wraps (e.g. the statements of an inlined function), NULL if it is not such a wrapper:
//    a chain of single-child nodes without scopes or code in their texts (comments are fine) ending at a statement list
static ASTNode*
sink_wrapped_list(ASTNode* stmt)
{
	for(ASTNode* n = stmt; n; n = n->lhs ? n->lhs : n->rhs)
	{
		if(n->type & NODE_STATEMENT_LIST_HEAD) return n == stmt ? NULL : n;
		if(n->type != NODE_UNKNOWN) return NULL;
		if(n->lhs && n->rhs) return NULL;
		if(sink_text_has_code(n->prefix) || sink_text_has_code(n->postfix) || sink_text_has_code(n->infix)) return NULL;
	}
	return NULL;
}
static void
sink_collect_slots(ASTNode* list, node_vec* parents, int_vec* sides)
{
	if(list->lhs)
	{
		ASTNode* wrapped = (list->lhs->type & NODE_STATEMENT_LIST_HEAD) ? list->lhs : sink_wrapped_list(list->lhs);
		if(wrapped) sink_collect_slots(wrapped,parents,sides);
		else { push_node(parents,list); push_int(sides,0); }
	}
	if(list->rhs)
	{
		ASTNode* wrapped = (list->rhs->type & NODE_STATEMENT_LIST_HEAD) ? list->rhs : sink_wrapped_list(list->rhs);
		if(wrapped) sink_collect_slots(wrapped,parents,sides);
		else { push_node(parents,list); push_int(sides,1); }
	}
}
static ASTNode*
sink_slot_statement(const node_vec* parents, const int_vec* sides, const size_t i)
{
	ASTNode* p = (ASTNode*)parents->data[i];
	return sides->data[i] ? p->rhs : p->lhs;
}
//TP: the group for target t: the statements touching a before t, and the definitions of temporaries used only by the group
static void
sink_build_group(const sink_stmt* stmts, const int n, const char* a, const int t, const string_vec* assigned_vars, bool* in_group)
{
	for(int i = 0; i < n; ++i) in_group[i] = (i < t) && sink_touches(&stmts[i],a);
	bool changed = true;
	while(changed)
	{
		changed = false;
		string_vec operands = VEC_INITIALIZER;
		for(int i = 0; i < t; ++i)
		{
			if(!in_group[i]) continue;
			for(size_t k = 0; k < stmts[i].reads.size; ++k)
			{
				const char* v = stmts[i].reads.data[k];
				if(v != a && str_vec_contains(*assigned_vars,v) && !str_vec_contains(operands,v)) push(&operands,v);
			}
		}
		for(size_t k = 0; k < operands.size; ++k)
		{
			const char* v = operands.data[k];
			bool all_ok = true;
			bool any_def = false;
			for(int j = 0; j < n && all_ok; ++j)
			{
				if(!sink_touches(&stmts[j],v) || in_group[j]) continue;
				if(j < t && stmts[j].movable && stmts[j].target == v) { any_def = true; continue; }
				all_ok = false;
			}
			if(!all_ok || !any_def) continue;
			for(int j = 0; j < t; ++j)
				if(!in_group[j] && sink_touches(&stmts[j],v)) { in_group[j] = true; changed = true; }
		}
		free_str_vec(&operands);
	}
}
static int
sink_accumulators_in_statement_list(ASTNode* list_head, const sink_locals* locals, const string_vec* assigned_vars)
{
	int moves = 0;
	string_vec done = VEC_INITIALIZER;
	//TP: the analysis of a statement does not depend on its position, so it is done once and permuted along with the statements
	node_vec parents = VEC_INITIALIZER;
	int_vec  sides   = VEC_INITIALIZER;
	sink_collect_slots(list_head,&parents,&sides);
	const int n = parents.size;
	sink_stmt* stmts = malloc(sizeof(sink_stmt)*(n+1));
	for(int i = 0; i < n; ++i) stmts[i] = sink_analyze_statement(sink_slot_statement(&parents,&sides,i));
	{
		struct hashmap_s index_map;
		hashmap_create(4096,&index_map);
		int* indices = malloc(sizeof(int)*(locals->names.size+1));
		for(size_t v = 0; v < locals->names.size; ++v)
		{
			indices[v] = v;
			hashmap_put(&index_map,locals->names.data[v],strlen(locals->names.data[v]),&indices[v]);
		}
		for(int i = 0; i < n; ++i)
		{
			for(size_t k = 0; k < stmts[i].reads.size; ++k)
			{
				const int* v = hashmap_get(&index_map,stmts[i].reads.data[k],strlen(stmts[i].reads.data[k]));
				if(v) push_int(&stmts[i].read_locals,*v);
			}
			if(stmts[i].kill)
			{
				const int* v = hashmap_get(&index_map,stmts[i].kill,strlen(stmts[i].kill));
				if(v) stmts[i].kill_local = *v;
			}
		}
		hashmap_destroy(&index_map);
		free(indices);
	}
	//TP: only variables updated by a movable statement reading them can be accumulators
	string_vec updated = VEC_INITIALIZER;
	for(int i = 0; i < n; ++i)
		if(stmts[i].movable && sink_reads(&stmts[i],stmts[i].target) && !str_vec_contains(updated,stmts[i].target)) push(&updated,stmts[i].target);
	bool* in_group = malloc(sizeof(bool)*(n+1));
	int*  new_order = malloc(sizeof(int)*(n+1));
	for(int round = 0; round < 64; ++round)
	{
		bool moved = false;
		//TP: live register units of all locals of known type before each statement
		long* old_total = calloc(n+1,sizeof(long));
		long old_max = 0;
		{
			const size_t nv = locals->names.size;
			bool* live = calloc(nv+1,sizeof(bool));
			long total = 0;
			for(int i = n-1; i >= 0; --i)
			{
				const sink_stmt* s = &stmts[i];
				if(s->kill_local >= 0)
				{
					const int v = s->kill_local;
					if(live[v] && !sink_reads(s,s->kill)) { live[v] = false; if(locals->units.data[v] > 0) total -= locals->units.data[v]; }
				}
				for(size_t k = 0; k < s->read_locals.size; ++k)
				{
					const int v = s->read_locals.data[k];
					if(!live[v]) { live[v] = true; if(locals->units.data[v] > 0) total += locals->units.data[v]; }
				}
				old_total[i] = total;
				if(total > old_max) old_max = total;
			}
			free(live);
		}
		for(int i = 0; i < n && !moved; ++i)
		{
			//TP: candidate accumulator a: initialized by statement i and updated later by a movable statement reading it
			const sink_stmt* init = &stmts[i];
			if(!init->movable || !init->kill || init->kill != init->target) continue;
			const char* a = init->target;
			if(!str_vec_contains(updated,a) || str_vec_contains(done,a)) continue;
			const int a_index = str_vec_get_index(locals->names,a);
			if(a_index < 0 || locals->units.data[a_index] <= 0) continue;
			bool touched_before = false;
			for(int j = 0; j < i; ++j) touched_before |= sink_touches(&stmts[j],a);
			if(touched_before) continue;
			int T = -1;
			bool has_update = false;
			for(int j = i+1; j < n; ++j)
			{
				if(!sink_touches(&stmts[j],a)) continue;
				if(stmts[j].movable && stmts[j].target == a) { has_update |= sink_reads(&stmts[j],a); continue; }
				T = j;
				break;
			}
			push(&done,a);
			if(T < 0 || !has_update) continue;
			//TP: candidate targets: T, and the last uses of the operands that would otherwise live longer
			int_vec targets = VEC_INITIALIZER;
			push_int(&targets,T);
			sink_build_group(stmts,n,a,T,assigned_vars,in_group);
			for(int j = 0; j < T; ++j)
			{
				if(!in_group[j]) continue;
				for(size_t k = 0; k < stmts[j].reads.size; ++k)
				{
					const char* v = stmts[j].reads.data[k];
					if(!str_vec_contains(*assigned_vars,v) || v == a) continue;
					int last_use = -1;
					for(int x = 0; x < n; ++x) if(!in_group[x] && sink_touches(&stmts[x],v)) last_use = x;
					if(last_use > i && last_use < T && !int_vec_contains(targets,last_use)) push_int(&targets,last_use);
				}
			}
			//latest first
			for(size_t x = 0; x < targets.size; ++x)
				for(size_t y = x+1; y < targets.size; ++y)
					if(targets.data[y] > targets.data[x]) { const int tmp = targets.data[x]; targets.data[x] = targets.data[y]; targets.data[y] = tmp; }
			for(size_t x = 0; x < targets.size && !moved; ++x)
			{
				const int t = targets.data[x];
				sink_build_group(stmts,n,a,t,assigned_vars,in_group);
				bool any = false;
				for(int j = 0; j < t; ++j)
				{
					//TP: a member that is already right before t (or before other members only) does not move
					if(!in_group[j]) continue;
					for(int k = j+1; k < t; ++k) if(!in_group[k]) { any = true; break; }
				}
				if(!any) continue;
				if(!sink_try_move(stmts,n,in_group,t,locals,assigned_vars,new_order,old_total,old_max)) continue;
				if(getenv("ACC_SINK_DEBUG"))
				{
					int count = 0;
					for(int j = 0; j < t; ++j) count += in_group[j];
					fprintf(stderr,"ACC_SINK: %s: moved %d statements to before statement %d/%d\n",a,count,t,n);
				}
				sink_stmt* permuted = malloc(sizeof(sink_stmt)*(n+1));
				for(int k = 0; k < n; ++k) permuted[k] = stmts[new_order[k]];
				for(int k = 0; k < n; ++k)
				{
					stmts[k] = permuted[k];
					ASTNode* p = (ASTNode*)parents.data[k];
					if(sides.data[k]) p->rhs = stmts[k].node;
					else              p->lhs = stmts[k].node;
					stmts[k].node->parent = p;
				}
				free(permuted);
				moved = true;
				++moves;
			}
			free_int_vec(&targets);
		}
		free(old_total);
		if(!moved) break;
	}
	free_str_vec(&updated);
	for(int i = 0; i < n; ++i) { free_str_vec(&stmts[i].reads); free_str_vec(&stmts[i].writes); free_int_vec(&stmts[i].read_locals); }
	free(stmts); free(in_group); free(new_order);
	free_node_vec(&parents);
	free_int_vec(&sides);
	free_str_vec(&done);
	return moves;
}
static void
sink_collect_assigned(const ASTNode* node, string_vec* dst)
{
	sink_collect_writes(node,dst);
}
static int
sink_accumulators(ASTNode* node)
{
	if(node->type & NODE_KFUNCTION)
	{
		if(!node->rhs || !node->rhs->rhs) return 0;
		ASTNode* compound_statement = node->rhs->rhs;
		if(!compound_statement->lhs || !(compound_statement->lhs->type & NODE_STATEMENT_LIST_HEAD)) return 0;
		sink_locals locals = {VEC_INITIALIZER,VEC_INITIALIZER};
		sink_collect_declarations(compound_statement,&locals);
		string_vec assigned = VEC_INITIALIZER;
		sink_collect_assigned(compound_statement,&assigned);
		//TP: declared variables are locals even if never assigned (e.g. assigned via hidden text)
		for(size_t i = 0; i < locals.names.size; ++i) if(!str_vec_contains(assigned,locals.names.data[i])) push(&assigned,locals.names.data[i]);
		const int res = sink_accumulators_in_statement_list(compound_statement->lhs,&locals,&assigned);
		free_str_vec(&locals.names);
		free_int_vec(&locals.units);
		free_str_vec(&assigned);
		return res;
	}
	int res = 0;
	if(node->lhs) res += sink_accumulators(node->lhs);
	if(node->rhs) res += sink_accumulators(node->rhs);
	return res;
}

//TP: the kernels (by DSL name) whose bodies are empty after all optimizations of the last code generation pass (see gen_kernels_recursive).
//    They are not generated (split_user_kernels) and their entries in the kernel tables are NULL, which tells the runtime to skip their launches
static string_vec ac_empty_kernels = VEC_INITIALIZER;
//TP: the kernels in the order of the AcKernel enum
static string_vec ac_kernel_table_names = VEC_INITIALIZER;
#define AC_KERNEL_TABLES_FILE "user_kernel_tables.h"
//TP: the body of a kernel is empty if it has no statements (besides empty ones) and nothing was appended after it (e.g. by gen_kernel_postfixes).
//    The code stencilgen puts before the body (the computation of the indices, the preloads of the stencils, the helper lambdas)
//    has no effect without a body that uses it, so then launching the kernel does nothing
static bool
kernel_body_is_empty(const ASTNode* compound_statement)
{
  char* text = NULL;
  size_t text_size = 0;
  FILE* fp = open_memstream(&text, &text_size);
  if (compound_statement->lhs) print_node_text(fp, compound_statement->lhs);
  if (compound_statement->postfix) fprintf(fp, "%s", compound_statement->postfix);
  fclose(fp);
  bool empty = true;
  for (const char* c = text; *c && empty; ++c)
    empty = isspace((unsigned char)*c) || *c == '{' || *c == '}' || *c == ';';
  free(text);
  return empty;
}
static void
gen_kernels_recursive(const ASTNode* node, char** dfunctions,
            const bool gen_mem_accesses, int* curr_kernel, gen_kernels_dfunc_info* dfunc_info)
{
  assert(node);

  if (node->lhs)
    gen_kernels_recursive(node->lhs, dfunctions, gen_mem_accesses,curr_kernel,dfunc_info);
  if (node->type & NODE_KFUNCTION) {

    const size_t len = 64 * 1024 * 1024;
    char* prefix     = malloc(len);
    assert(prefix);
    prefix[0] = '\0';
    //TP: keep track of the length since repeated strcat calls are quadratic in the length of the prefix
    size_t prefix_len = 0;

    const char* name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
    const int_vec called_dfuncs = calling_info.called_funcs[str_vec_get_index(calling_info.names,name)];

    assert(node->rhs);
    assert(node->rhs->rhs);
    ASTNode* compound_statement = node->rhs->rhs;
    if (!gen_mem_accesses && kernel_body_is_empty(compound_statement)) push(&ac_empty_kernels, strdup(name));

    append_to_prefix(prefix, &prefix_len, len, compound_statement->prefix ? compound_statement->prefix : "");

    // Generate stencil FMADs
    //TP: the output of -mem-accesses does not depend on the kernel so it is generated only once per gen_kernels
    const size_t sdefinitions_size = 10 * 1024 * 1024;
    if (!gen_mem_accesses) {
      //TP: generated in parallel by gen_kernel_stencils_in_parallel
      char* sdefinitions = read_kernel_stencils(*curr_kernel, sdefinitions_size);
      ++(*curr_kernel);
      if(compound_statement->lhs)
      {
        replace_preloaded_stencil_calls(compound_statement->lhs, sdefinitions);
      }
      //TP: the kernel body and the called device functions decide which stencil lambdas and which of their cases are still needed
      {
        char* dfuncs_text = NULL;
        size_t dfuncs_text_size = 0;
        FILE* dfuncs_fp = open_memstream(&dfuncs_text, &dfuncs_text_size);
        for(size_t j = 0; j < called_dfuncs.size; ++j)
          if(called_dfuncs.data[j] >= 0 && (size_t)called_dfuncs.data[j] < calling_info.names.size) dfunc_info->called[called_dfuncs.data[j]] = true;
        for(size_t index = 0; index < dfunc_info->n; ++index)
        {
          const int call_index = dfunc_info->call_index[index];
          if(call_index >= 0 && dfunc_info->called[call_index]) fprintf(dfuncs_fp, "%s\n", dfunctions[dfunc_info->dfunc_index[index]]);
        }
        for(size_t j = 0; j < called_dfuncs.size; ++j)
          if(called_dfuncs.data[j] >= 0 && (size_t)called_dfuncs.data[j] < calling_info.names.size) dfunc_info->called[called_dfuncs.data[j]] = false;
        fclose(dfuncs_fp);
        //TP: before the elimination of duplicate calls, which moves calls into the prefixes of statements
        {
          char* kernel_text = NULL;
          size_t kernel_text_size = 0;
          FILE* kernel_fp = open_memstream(&kernel_text, &kernel_text_size);
          if(compound_statement->lhs) print_node_text(kernel_fp, compound_statement->lhs);
          fclose(kernel_fp);
          prune_unreachable_stencil_cases(sdefinitions, compound_statement->lhs, kernel_text, dfuncs_text);
          inline_single_use_previous_preloads(sdefinitions, compound_statement->lhs, kernel_text, dfuncs_text);
          free(kernel_text);
        }
        if(compound_statement->lhs) eliminate_duplicate_stencil_calls(compound_statement);
        char* body = NULL;
        size_t body_size = 0;
        FILE* body_fp = open_memstream(&body, &body_size);
        if(compound_statement->lhs) print_node_text(body_fp, compound_statement->lhs);
        fprintf(body_fp, "\n%s", dfuncs_text);
        fclose(body_fp);
        remove_unreferenced_stencil_lambdas(sdefinitions, body);
        free(body);
        free(dfuncs_text);
      }
      append_to_prefix(prefix, &prefix_len, len, sdefinitions);
      free(sdefinitions);
    }
    else if (!mem_accesses_sdefinitions) {
      const char* cmdoptions = "./" STENCILGEN_EXEC " -mem-accesses";
      FILE* proc = popen(cmdoptions, "r");
      assert(proc);

      char* sdefinitions = malloc(sdefinitions_size);
      assert(sdefinitions);
      const size_t read_len = fread(sdefinitions, 1, sdefinitions_size - 1, proc);
      sdefinitions[read_len] = '\0';
      if (!feof(proc)) fatal("Output of %s does not fit into %zu bytes\n", cmdoptions, sdefinitions_size);

      pclose(proc);
      mem_accesses_sdefinitions = sdefinitions;
    }
    if (gen_mem_accesses) append_to_prefix(prefix, &prefix_len, len, mem_accesses_sdefinitions);
    for(size_t j = 0; j < called_dfuncs.size; ++j)
	    if(called_dfuncs.data[j] >= 0 && (size_t)called_dfuncs.data[j] < calling_info.names.size) dfunc_info->called[called_dfuncs.data[j]] = true;
    for(size_t index = 0; index < dfunc_info->n; ++index)
    {
            const int call_index = dfunc_info->call_index[index];
            if(call_index >= 0 && dfunc_info->called[call_index])
                    append_to_prefix(prefix, &prefix_len, len, dfunctions[dfunc_info->dfunc_index[index]]);
    }
    for(size_t j = 0; j < called_dfuncs.size; ++j)
	    if(called_dfuncs.data[j] >= 0 && (size_t)called_dfuncs.data[j] < calling_info.names.size) dfunc_info->called[called_dfuncs.data[j]] = false;

    astnode_set_prefix(prefix, compound_statement);
    free(prefix);
  }


  if (node->rhs)
    gen_kernels_recursive(node->rhs, dfunctions, gen_mem_accesses,curr_kernel,dfunc_info);
}

//TP: writes the names of the helper lambdas of stencilgen each kernel references (see kernel_helper_lambdas.h).
//    The kernel text is the one at the start of gen_kernels: the later replacements of stencil and previous() calls with preloaded values
//    only remove references, so at worst a helper is emitted without being used.
//    The device functions are the ones gen_kernels_recursive emits into the kernel.
static void
write_kernel_helper_references_recursive(const ASTNode* node, char** dfunctions, gen_kernels_dfunc_info* dfunc_info, FILE* dst)
{
  if (node->lhs) write_kernel_helper_references_recursive(node->lhs, dfunctions, dfunc_info, dst);
  if (node->type & NODE_KFUNCTION) {
    const char* name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
    const int_vec called_dfuncs = calling_info.called_funcs[str_vec_get_index(calling_info.names,name)];
    char* text = NULL;
    size_t text_size = 0;
    FILE* fp = open_memstream(&text, &text_size);
    print_node_text(fp, node->rhs->rhs);
    for(size_t j = 0; j < called_dfuncs.size; ++j)
      if(called_dfuncs.data[j] >= 0 && (size_t)called_dfuncs.data[j] < calling_info.names.size) dfunc_info->called[called_dfuncs.data[j]] = true;
    for(size_t index = 0; index < dfunc_info->n; ++index)
    {
      const int call_index = dfunc_info->call_index[index];
      if(call_index >= 0 && dfunc_info->called[call_index]) fprintf(fp, "\n%s", dfunctions[dfunc_info->dfunc_index[index]]);
    }
    for(size_t j = 0; j < called_dfuncs.size; ++j)
      if(called_dfuncs.data[j] >= 0 && (size_t)called_dfuncs.data[j] < calling_info.names.size) dfunc_info->called[called_dfuncs.data[j]] = false;
    fclose(fp);
    //TP: each name once
    string_vec found = VEC_INITIALIZER;
    for(const char* c = text; *c;)
    {
      if(isalpha((unsigned char)*c) || *c == '_')
      {
        const char* ident = c;
        while(isalnum((unsigned char)*c) || *c == '_') ++c;
        const size_t len = c - ident;
        if(ac_is_kernel_helper_lambda_name(ident, len))
        {
          bool seen = false;
          for(size_t i = 0; i < found.size && !seen; ++i) seen = strlen(found.data[i]) == len && !strncmp(found.data[i], ident, len);
          if(!seen)
          {
            push(&found, strndup(ident, len));
            fprintf(dst, "%s%.*s", found.size == 1 ? "" : " ", (int)len, ident);
          }
        }
      }
      else if(isdigit((unsigned char)*c))
        while(isalnum((unsigned char)*c) || *c == '_' || *c == '.') ++c;
      else
        ++c;
    }
    fprintf(dst, "\n");
    for(size_t i = 0; i < found.size; ++i) free((char*)found.data[i]);
    free_str_vec(&found);
    free(text);
  }
  if (node->rhs) write_kernel_helper_references_recursive(node->rhs, dfunctions, dfunc_info, dst);
}

static void
gen_kernels(const ASTNode* node, char** dfunctions,
            const bool gen_mem_accesses)
{
  	traverse(node, NODE_DCONST | NODE_VARIABLE | NODE_FUNCTION | NODE_STENCIL | NODE_NO_OUT, NULL);
	int curr_kernel = 0;
	//TP: the selection of the emitted dfuncs assumes the calling info reflects the tree after inlining (inlined functions are not emitted).
	//    It is redone in generate_minimized_code only if that runs, and never in the analysis pass: otherwise e.g. the functions returning arrays,
	//    which are always inlined since they can not be lambdas, are emitted and fail to compile (auto res; without an initializer).
	//    Only redone for the emission: the static information (e.g. func_calls_write) stays the one it was
	const funcs_calling_info saved_calling_info = calling_info;
	gen_calling_info(node);
	gen_kernels_dfunc_info dfunc_info = get_gen_kernels_dfunc_info();
	//TP: after the calling info is updated since the references of the emitted device functions are included
	if(!gen_mem_accesses)
	{
		FILE* fp = fopen(AC_KERNEL_HELPER_REFERENCES_FILE, "w");
		if(!fp) fatal("Was not able to open %s\n", AC_KERNEL_HELPER_REFERENCES_FILE);
		write_kernel_helper_references_recursive(node, dfunctions, &dfunc_info, fp);
		fclose(fp);
		gen_kernel_stencils_in_parallel(count_kernel_functions(node));
	}
	else remove(AC_KERNEL_HELPER_REFERENCES_FILE);
	preloaded_replacement_root = node;
	gen_kernels_recursive(node,dfunctions,gen_mem_accesses,&curr_kernel,&dfunc_info);
	free_gen_kernels_dfunc_info(&dfunc_info);
	for(int i = 0; i < MAX_FUNCS; ++i) free_int_vec(&calling_info.called_funcs[i]);
	free(calling_info.called_funcs);
	free(calling_info.topological_index);
	free_str_vec(&calling_info.names);
	calling_info = saved_calling_info;
	free(mem_accesses_sdefinitions);
	mem_accesses_sdefinitions = NULL;
  	symboltable_reset();
}

string_vec
get_names(const char* type)
{
	string_vec res = VEC_INITIALIZER;
	for(size_t i = 0; i < num_symbols[0]; ++i)
		if(symbol_table[i].tspecifier == type)
			push(&res, symbol_table[i].identifier);
	return res;
}
string_vec
get_names_variadic(const string_vec types)
{
	string_vec res = VEC_INITIALIZER;
	for(size_t i = 0; i < num_symbols[0]; ++i)
		if(str_vec_contains(types,symbol_table[i].tspecifier))
			push(&res, symbol_table[i].identifier);
	return res;
}


void
gen_names(const char* datatype, const char* type, FILE* fp)
{
	string_vec names = get_names(type); 
	fprintf(fp,"static const char* %s_names[] __attribute__((unused)) = {",datatype);
	for(size_t i = 0; i < names.size; ++i)
  		fprintf(fp, "\"%s\",", names.data[i]);
	//TP: add padding that in case there are 0 instances of the datatype to not get constant compiler warnings
	fprintf(fp,"\"padding\",");
	fprintf(fp,"};\n");
	free_str_vec(&names);
}
void
gen_names_variadic(const char* datatype, const string_vec types, FILE* fp)
{
	string_vec names = get_names_variadic(types); 
	fprintf(fp,"static const char* %s_names[] __attribute__((unused)) = {",datatype);
	for(size_t i = 0; i < names.size; ++i)
  		fprintf(fp, "\"%s\",", names.data[i]);
	//TP: add padding that in case there are 0 instances of the datatype to not get constant compiler warnings
	fprintf(fp,"\"padding\",");
	fprintf(fp,"};\n");
	free_str_vec(&names);
}

void
gen_enums(FILE* fp, const char* type, const char* prefix, const char* num_name, const char* name)
{
  fprintf(fp, "typedef enum{");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if(symbol_table[i].tspecifier == type)

      fprintf(fp, "%s%s,",prefix, symbol_table[i].identifier);
  fprintf(fp, "%s} %s;",num_name,name);
}

void
gen_enums_variadic(FILE* fp, const string_vec  types, const char* prefix, const char* num_name, const char* name)
{
  fprintf(fp, "typedef enum{");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if(str_vec_contains(types,symbol_table[i].tspecifier))
      fprintf(fp, "%s%s,",prefix, symbol_table[i].identifier);
  fprintf(fp, "%s} %s;",num_name,name);
}

static void
get_field_qualifier_recursive(const ASTNode* node,string_vec* dst, const char* qualifier)
{
	if(node->type & NODE_FUNCTION) return;
	TRAVERSE_PREAMBLE_PARAMS(get_field_qualifier_recursive,dst,qualifier);
        if(node->type  != (NODE_DECLARATION | NODE_GLOBAL)) return;
        const ASTNode* type_node = get_node(NODE_TSPEC,node);
        if(!type_node) return;
        const char* type = intern(combine_all_new(type_node));
	if(type != FIELD_STR) return;
	const int n_fields = count_num_of_nodes_in_list(node->rhs);
        const ASTNode* tquals = node->lhs->rhs ? node->lhs->lhs : NULL;
	bool found = false;
	if(tquals)
	{
		node_vec tquals_vec = get_nodes_in_list(tquals);
		for(size_t i = 0; i < tquals_vec.size; ++i)
		{
			const ASTNode* tqual = get_node(NODE_TQUAL,tquals_vec.data[i]);
			if(tqual->lhs && tqual->lhs->buffer && tqual->lhs->buffer == qualifier)
			{
				for(int j = 0; j < n_fields; ++j)
					push(dst,intern(combine_all_new(tqual->rhs)));
				found = true;
			}
		}
		free_node_vec(&tquals_vec);
	}
	for(int j = 0; j < n_fields; ++j)
	{
		if(!found && qualifier == DIMS_STR) push(dst,intern("AC_mlocal"));
		if(!found && qualifier == HALO_STR) push(dst,intern("AC_nmin"));
		if(!found && qualifier == FIELD_ORDER_STR) push(dst,sprintf_intern("%d",-1));
	}
}

static  string_vec
get_field_dims(const ASTNode* node)
{
	string_vec res = VEC_INITIALIZER;
	get_field_qualifier_recursive(node,&res,DIMS_STR);
	return res;
}

static  string_vec
get_field_halos(const ASTNode* node)
{
	string_vec res = VEC_INITIALIZER;
	get_field_qualifier_recursive(node,&res,HALO_STR);
	return res;
}
//TP: whether any field has the field_order qualifier. Then the fields are kept in the vertex buffers in Field order
//    (apart from the grouping by precision) and the auxiliary fields are not moved to the end (see AC_AUX_FIELDS_AT_END)
static bool field_order_used = false;
static void
get_field_order(const ASTNode* node)
{
	string_vec tmp = VEC_INITIALIZER;
	int_vec tmp2 = VEC_INITIALIZER;
	get_field_qualifier_recursive(node,&tmp,FIELD_ORDER_STR);
	for(size_t i = 0; i < tmp.size; ++i)
		push_int(&tmp2,atoi(tmp.data[i]));
	field_order_used = false;
	for(size_t i = 0; i < tmp2.size; ++i) field_order_used |= tmp2.data[i] != -1;
        free_int_vec(&user_remappings);
	if(tmp.size != tmp2.size) fatal("Should be the same size!\n");
	int_vec tmp3 = VEC_INITIALIZER;
	for (size_t i = 0; i < tmp2.size; ++i)
	{
		const int index = tmp2.data[i];
		if(index == -1) continue;
		if(int_vec_contains(tmp3,index))
		{
			fatal("Field_order index %d appears more than once in field ordering!\n",index);
		}
		if(index < -1)
		{
			fatal("Negative %d (other than -1) appears in field ordering!\n",index);
		}
		if(index >= (int)tmp2.size)
		{
			fatal("Field order index %d out of range %zu!\n",index,user_remappings.size);
		}
		push_int(&tmp3,index);
	}
	for(size_t i = 0; i < tmp.size; ++i)
	{
		int next = -1;
		for(size_t j = 0; j < tmp2.size; ++j)
		{
			if(tmp2.data[j] == (int)i)
			{
				next = (int)j;
			}
		}
		if(next < 0)
		{
			for(size_t j = 0; j < tmp2.size; ++j)
			{
				if(tmp2.data[j] == -1 && next == -1 && !int_vec_contains(user_remappings,(int)j))
				{
					next = (int)j;
				}
			}
		}
		if(next == -1)
		{
			fatal("Did not find which field should be %zuth!\n",i);
		}
		push_int(&user_remappings,next);
	}
	free_str_vec(&tmp);
	free_int_vec(&tmp2);
	for (size_t i = 0; i < user_remappings.size; ++i)
	{
		const int index = user_remappings.data[i];
		if(int_vec_contains(tmp2,index))
		{
			fatal("Index %d appears more than once in field ordering!\n",index);
		}
		push_int(&tmp2,index);
	}
	free_int_vec(&tmp2);
}

static void
get_ray_directions_recursive(const ASTNode* node,string_vec* dst)
{
	TRAVERSE_PREAMBLE_PARAMS(get_ray_directions_recursive,dst);
        if(node->type  != (NODE_DECLARATION | NODE_GLOBAL)) return;
        const ASTNode* type_node = get_node(NODE_TSPEC,node);
        if(!type_node) return;
        //const ASTNode* qualifier = get_node(NODE_TQUAL,node);
        ////TP: do this only for no qualifier declarations
        //if(qualifier) return;
        const char* type = type_node->lhs->buffer;
	if(type != RAYTRACE_STR) return;
	push(dst,intern(combine_all_new(type_node->rhs)));
}


static string_vec
get_ray_directions(const ASTNode* node)
{
	string_vec res = VEC_INITIALIZER;
	get_ray_directions_recursive(node,&res);
	return res;
}

#define MAX_FIELDS (10000)

//TP: Communicated_fields[i] is the i'th field (in Field enum order) for which vtxbuf_is_communicated is true.
static string_vec communicated_fields_generated = VEC_INITIALIZER;
static const char* COMMUNICATED_FIELDS_NAME = "Communicated_fields";

static void
replace_communicated_field_accesses(ASTNode* node)
{
  if(node->lhs) replace_communicated_field_accesses(node->lhs);
  if(node->rhs) replace_communicated_field_accesses(node->rhs);
  if(node->type != NODE_ARRAY_ACCESS || !node->lhs || !node->rhs) return;
  if(node->lhs->type != NODE_PRIMARY_EXPRESSION) return;
  const ASTNode* identifier = get_node_by_token(IDENTIFIER,node->lhs);
  if(!identifier || !identifier->buffer || strcmp(identifier->buffer,COMMUNICATED_FIELDS_NAME)) return;
  if(!has_optimization_info()) return;
  const char* index_str = combine_all_new(node->rhs);
  char* end = NULL;
  const long index = strtol(index_str,&end,10);
  while(end && isspace((unsigned char)*end)) ++end;
  if(end == index_str || (end && *end != '\0'))
	  fatal("%s has to be indexed with an integer literal, got: %s\n",COMMUNICATED_FIELDS_NAME,index_str);
  const string_vec fields = communicated_fields_generated;
  if(index < 0 || index >= (long)fields.size)
	  fatal("%s[%ld] used but there are only %zu communicated fields!\n",COMMUNICATED_FIELDS_NAME,index,fields.size);
  ASTNode* new_identifier = create_identifier_node(fields.data[index]);
  new_identifier->type = identifier->type;
  replace_node(node,astnode_create(NODE_PRIMARY_EXPRESSION,new_identifier,NULL));
}
//TP: writes contiguous_field_layout.h: the byte offsets per grid point of the fields in the buffers allocated by acVBACreate
//    (vba.cc), used by the contiguous kernel variants (ac_contiguous_field_address in user_kernel.h) and checked by
//    get_contiguous_field_pointers in acc_runtime.cu. acVBACreate places the non-auxiliary fields as AcReal fields first,
//    then the single and then the half precision ones, each in Field order, at the same offsets in the input and the output
//    buffer, and the auxiliary fields in the same way in a region of their own (at d_ac_contiguous_aux_base).
//    So for fields of the default dimensions the field f starts at base + AC_mlocal_products.xyz*ac_contiguous_coeff[f],
//    where base is the in/out base for non-auxiliary fields and the auxiliary base for auxiliary ones, and ac_contiguous_coeff[f]
//    is the sum of the element sizes of the fields before f in its region. The offsets are written in terms of
//    sizeof(AcReal) etc. since the precision of AcReal is not known here.
//    If field_order is used (AC_AUX_FIELDS_AT_END is 0) the auxiliary fields stay in their place in the input buffer and
//    are not in the output buffer, so the region of the auxiliary fields is the whole input buffer (d_ac_contiguous_aux_base
//    is its start) and the offsets are the ones in the input buffer. The non-auxiliary fields after an auxiliary one are then
//    at different offsets in the output buffer, which get_contiguous_field_pointers detects (the non-contiguous variant is used).
//    AC_CONTIGUOUS_TRIVIAL_LAYOUT is 1 if there are no auxiliary fields and every offset is f*sizeof(AcReal),
//    in which case the kernels use that. AC_CONTIGUOUS_HAS_AUX tells whether any field is auxiliary.
static void
gen_contiguous_field_layout(const size_t num_of_fields, const size_t num_of_alive_fields, const bool* is_aux,
                            const bool* is_single, const bool* is_half)
{
  FILE* fp = fopen("contiguous_field_layout.h","w");
  bool trivial = true;
  bool has_aux = false;
  fprintf(fp, "//TP: see gen_contiguous_field_layout in codegen.c\n");
  // [auxiliary]: the number of AcReal and single precision fields in the region
  int num_real[2] = {0,0}, num_single[2] = {0,0};
  // The region of the field: with field_order the auxiliary fields are in their place among the other fields
  #define AC_FIELD_REGION(i) (field_order_used ? 0 : is_aux[i])
  for (size_t i = 0; i < num_of_alive_fields; ++i)
  {
    num_real[AC_FIELD_REGION(i)]   += !is_single[i] && !is_half[i];
    num_single[AC_FIELD_REGION(i)] += is_single[i];
    has_aux |= is_aux[i];
  }
  char* expr[MAX_FIELDS];
  int rank_real[2] = {0,0}, rank_single[2] = {0,0}, rank_half[2] = {0,0};
  for (size_t i = 0; i < num_of_fields; ++i)
  {
    if (i >= num_of_alive_fields)
    {
      expr[i] = strdup("0");
      continue;
    }
    const int r = AC_FIELD_REGION(i);
    long a = 0, b = 0, c = 0;
    if (is_single[i])     { a = num_real[r]; b = rank_single[r]++; }
    else if (is_half[i])  { a = num_real[r]; b = num_single[r]; c = rank_half[r]++; }
    else                  { a = rank_real[r]++; }
    trivial &= !is_aux[i] && a == (long)i && b == 0 && c == 0;
    my_asprintf(&expr[i], "%ld*(long long)sizeof(AcReal)+%ld*(long long)sizeof(float)+%ld*(long long)sizeof(__half)", a, b, c);
  }
  for (int device = 0; device < 2; ++device)
  {
    const char* qual = device ? "__device__ " : "";
    const char* suffix = device ? "_device" : "";
    fprintf(fp, "static %sconst long long ac_contiguous_coeff%s[] __attribute__((unused)) = {", qual, suffix);
    for (size_t i = 0; i < num_of_fields; ++i) fprintf(fp, "%s,", expr[i]);
    fprintf(fp, "0};\n");
    fprintf(fp, "static %sconst bool ac_contiguous_is_aux%s[] __attribute__((unused)) = {", qual, suffix);
    for (size_t i = 0; i < num_of_fields; ++i) fprintf(fp, "%s,", i < num_of_alive_fields && is_aux[i] ? "true" : "false");
    fprintf(fp, "false};\n");
  }
  #undef AC_FIELD_REGION
  for (size_t i = 0; i < num_of_fields; ++i) free(expr[i]);
  fprintf(fp, "#define AC_CONTIGUOUS_TRIVIAL_LAYOUT (%d)\n", trivial);
  fprintf(fp, "#define AC_CONTIGUOUS_HAS_AUX (%d)\n", has_aux);
  fclose(fp);
}

static void
gen_field_info(FILE* fp)
{
  num_fields   = count_symbols(FIELD_STR);
  num_complex_fields   = count_symbols(COMPLEX_FIELD_STR);

  // Enums
  int num_of_communicated_fields=0;
  int num_of_single_precision_fields=0;
  int num_of_half_precision_fields=0;
  size_t num_of_fields=0;
  bool field_is_auxiliary[MAX_FIELDS];
  bool field_is_communicated[MAX_FIELDS];
  bool field_is_device_only[MAX_FIELDS];
  bool field_is_single_precision[MAX_FIELDS];
  bool field_is_half_precision[MAX_FIELDS];
  bool field_is_dead[MAX_FIELDS];
  bool field_has_variable_dims[MAX_FIELDS];
  size_t num_of_alive_fields=0;
  string_vec field_names = VEC_INITIALIZER;
  string_vec original_names = VEC_INITIALIZER;
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if(symbol_table[i].tspecifier == FIELD_STR && !str_vec_contains(symbol_table[i].tqualifiers,CONST_STR))
    {
	    push(&original_names,symbol_table[i].identifier);
    }
  string_vec names = VEC_INITIALIZER;
  for (size_t i = 0; i < original_names.size; ++i)
  {
	if(user_remappings.data[i] >= (int)original_names.size)
	{
		fatal("AC INTERNAL ERROR: field remappings out of bounds!, %zu, %d, %zu\n",original_names.size, user_remappings.data[i],user_remappings.size);
	}
	push(&names,(user_remappings.data[i] == -1) ? original_names.data[i] : original_names.data[user_remappings.data[i]]);
  }

  for (size_t i = 0; i < names.size; ++i)
  {
    const Symbol* sym = (Symbol*)get_symbol(NODE_VARIABLE_ID,names.data[i],NULL);
    const bool is_dead = has_optimization_info() && str_vec_contains(sym->tqualifiers,DEAD_STR);
    if(is_dead) continue;
    push(&field_names,sym->identifier);
    const bool is_aux  = str_vec_contains(sym->tqualifiers,AUXILIARY_STR);
    const bool is_single_precision = str_vec_contains(sym->tqualifiers,SINGLE_PRECISION_STR) && !is_dead; 
    const bool is_half_precision = str_vec_contains(sym->tqualifiers,HALF_PRECISION_STR) && !is_dead; 
    const bool is_comm = str_vec_contains(sym->tqualifiers,COMMUNICATED_STR);
    const bool has_variable_dims = str_vec_contains(sym->tqualifiers,DIMS_STR);
    const bool is_device_only = str_vec_contains(sym->tqualifiers,DEVICE_ONLY_STR) || is_single_precision || is_half_precision;
    field_is_auxiliary[num_of_fields]    = is_aux;
    field_is_communicated[num_of_fields] = is_comm;
    field_is_single_precision[num_of_fields] = is_single_precision;
    field_is_half_precision[num_of_fields] = is_half_precision;
    field_has_variable_dims[num_of_fields] = has_variable_dims;
    num_of_communicated_fields           += is_comm;
    num_of_single_precision_fields           += is_single_precision;
    num_of_half_precision_fields           += is_half_precision;
    num_of_alive_fields                  += (!is_dead);
    field_is_dead[num_of_fields]         = is_dead;
    field_is_device_only[num_of_fields] = is_device_only;
    ++num_of_fields;
  }

  for (size_t i = 0; i < names.size; ++i)
  {
    const Symbol* sym = (Symbol*)get_symbol(NODE_VARIABLE_ID,names.data[i],NULL);
    const bool is_dead = has_optimization_info() && str_vec_contains(sym->tqualifiers,DEAD_STR);
    if(!is_dead) continue;
    push(&field_names,sym->identifier);
    const bool is_aux  = str_vec_contains(sym->tqualifiers,AUXILIARY_STR);
    const bool is_comm = str_vec_contains(sym->tqualifiers,COMMUNICATED_STR);
    const bool is_single_precision = str_vec_contains(sym->tqualifiers,SINGLE_PRECISION_STR) && !is_dead;
    const bool is_half_precision = str_vec_contains(sym->tqualifiers,HALF_PRECISION_STR) && !is_dead;
    const bool has_variable_dims = str_vec_contains(sym->tqualifiers,DIMS_STR);
    const bool is_device_only = str_vec_contains(sym->tqualifiers,DEVICE_ONLY_STR) || is_single_precision || is_half_precision;
    field_is_auxiliary[num_of_fields]    = is_aux;
    field_is_communicated[num_of_fields] = is_comm;
    field_is_single_precision[num_of_fields] = is_single_precision;
    field_is_half_precision[num_of_fields] = is_half_precision;
    field_has_variable_dims[num_of_fields] = has_variable_dims;
    num_of_communicated_fields           += is_comm;
    num_of_single_precision_fields           += is_single_precision;
    num_of_half_precision_fields           += is_half_precision;
    num_of_alive_fields                  += (!is_dead);
    field_is_dead[num_of_fields]         = is_dead;
    field_is_device_only[num_of_fields] = is_device_only;
    ++num_of_fields;
  }

  if(!has_optimization_info()) num_of_alive_fields = num_of_fields;
  string_vec complex_field_names = VEC_INITIALIZER;
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  {
    	if(symbol_table[i].tspecifier == COMPLEX_FIELD_STR){
	  push(&complex_field_names,symbol_table[i].identifier);
	}
  }
  fprintf(fp,"static const int field_remappings[] = {");
  for(size_t field = 0; field < num_of_fields; ++field)
  {
          const int old_index  = str_vec_get_index(names,field_names.data[field]);
  	  fprintf(fp,"%d,",old_index);
  }
  fprintf(fp,"};");
  //TP: IMPORTANT!! if there are dead fields NUM_VTXBUF_HANDLES is equal to alive fields not all fields.  
  //TP: the compiler is allowed to move dead field declarations till the end
  //TP: this way the user can easily loop all alive fields with the old 0:NUM_VTXBUF_HANDLES and same for the Astaroth library dead fields are skiped over automatically
  {
        //string_vec prof_types = get_prof_types();
	FILE* fp_enums = fopen("builtin_enums.h","w");
  	fprintf(fp_enums,"#pragma once\n");
  	gen_enums(fp_enums,STENCIL_STR,"stencil_","NUM_STENCILS","Stencil");
  	// PairSum stencils get also an index among the pair stencils (used e.g. by KernelAnalysisInfo)
  	{
  		fprintf(fp_enums, "typedef enum{");
  		for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  			if(symbol_table[i].tspecifier == STENCIL_STR && str_vec_contains(symbol_table[i].tqualifiers,intern("pair_sum")))
  				fprintf(fp_enums, "pair_stencil_%s,",symbol_table[i].identifier);
  		fprintf(fp_enums, "NUM_PAIR_STENCILS} PairStencil;\n");

  		int n_pair_stencils = 0;
  		fprintf(fp_enums, "static const int stencil_to_pair_stencil[NUM_STENCILS+1] __attribute__((unused)) = {");
  		for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  			if(symbol_table[i].tspecifier == STENCIL_STR)
  				fprintf(fp_enums, "%d,",str_vec_contains(symbol_table[i].tqualifiers,intern("pair_sum")) ? n_pair_stencils++ : -1);
  		fprintf(fp_enums, "-1};\n");

  		fprintf(fp_enums, "static const int pair_stencil_to_stencil[NUM_PAIR_STENCILS+1] __attribute__((unused)) = {");
  		for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  			if(symbol_table[i].tspecifier == STENCIL_STR && str_vec_contains(symbol_table[i].tqualifiers,intern("pair_sum")))
  				fprintf(fp_enums, "stencil_%s,",symbol_table[i].identifier);
  		fprintf(fp_enums, "-1};\n");
  	}
  	gen_enums(fp_enums,RAYTRACE_STR,"ray_","NUM_RAYS","AcRay");
  	gen_enums(fp_enums,KERNEL_STR,"","NUM_KERNELS","AcKernel");
  	//TP: dead profiles are moved to the end like dead fields: NUM_PROFILES is the number of alive profiles
  	//    profile_remappings[i] is the declaration-order index of the i'th profile (the index in the analysis results)
  	{
  		const int_vec profile_symbols = get_profile_symbols();
  		const int_vec profile_order   = get_profile_order();
  		fprintf(fp_enums, "typedef enum{");
  		for(size_t i = 0; i < profile_order.size; ++i)
  			fprintf(fp_enums, "%s,",symbol_table[profile_symbols.data[profile_order.data[i]]].identifier);
  		fprintf(fp_enums, "NUM_ALL_PROFILES} Profile;\n");
  		fprintf(fp_enums, "#define NUM_PROFILES (%zu)\n",count_alive_profiles());
  		fprintf(fp_enums, "#define NUM_DEAD_PROFILES (%zu)\n",profile_order.size-count_alive_profiles());
  		fprintf(fp_enums, "static const int profile_remappings[NUM_ALL_PROFILES+1] __attribute__((unused)) = {");
  		for(size_t i = 0; i < profile_order.size; ++i)
  			fprintf(fp_enums, "%d,",profile_order.data[i]);
  		fprintf(fp_enums, "-1};\n");
  		int_vec tmp = profile_symbols; free_int_vec(&tmp);
  		tmp = profile_order; free_int_vec(&tmp);
  	}
  	fprintf(fp_enums, "typedef enum {");
  	for(size_t i = 0; i < num_of_fields; ++i)
  	        fprintf(fp_enums,"%s,",field_names.data[i]);

  	fprintf(fp_enums, "} Field;\n");
  	fprintf(fp_enums, "#define NUM_FIELDS (%ld)\n", num_of_alive_fields);
  	fprintf(fp_enums, "#define NUM_SINGLE_PRECISION_FIELDS (%d)\n", num_of_single_precision_fields);
  	fprintf(fp_enums, "#define NUM_HALF_PRECISION_FIELDS (%d)\n", num_of_half_precision_fields);
  	fprintf(fp_enums, "#define NUM_REAL_FIELDS (%ld)\n", num_of_alive_fields-num_of_single_precision_fields-num_of_half_precision_fields);
	fprintf(fp_enums, "#define NUM_ALL_FIELDS (%ld)\n",num_of_fields);
  	fprintf(fp_enums, "#define NUM_DEAD_FIELDS (%ld)\n", num_of_fields-num_of_alive_fields);
  	//TP: see acVBACreate in vba.cc and gen_contiguous_field_layout
  	fprintf(fp_enums, "#define AC_AUX_FIELDS_AT_END (%d)\n", !field_order_used);
  	fprintf(fp_enums, "#define NUM_COMMUNICATED_FIELDS (%d)\n", num_of_communicated_fields);
  	//Communicated_fields[i] is the i'th field (in Field enum order) for which vtxbuf_is_communicated is true
  	//Before the analysis the communicated fields are not known yet: list all fields so that the accesses
  	//in the analysis kernels (see replace_communicated_field_accesses) stay in bounds
  	fprintf(fp_enums, "static const Field Communicated_fields[] __attribute__((unused)) = {");
  	for(size_t i = 0; i < num_of_fields; ++i)
  	        if(field_is_communicated[i] || !has_optimization_info()) fprintf(fp_enums,"%s,",field_names.data[i]);
  	fprintf(fp_enums, "(Field)-1};\n");
  	free_str_vec(&communicated_fields_generated);
  	for(size_t i = 0; i < num_of_fields; ++i)
  	        if(field_is_communicated[i]) push(&communicated_fields_generated,field_names.data[i]);

  	fprintf(fp_enums, "typedef enum {");
  	for(size_t i = 0; i < num_complex_fields; ++i)
  	        fprintf(fp_enums,"%s,",complex_field_names.data[i]);
  	fprintf(fp_enums, "NUM_COMPLEX_FIELDS} ComplexField;\n");
	fclose(fp_enums);

  }
  fprintf(fp, "static const bool vtxbuf_is_auxiliary[] = {");

  for(size_t i = 0; i < num_of_fields; ++i)
    if(field_is_auxiliary[i])
        fprintf(fp, "%s,", "true");
    else
        fprintf(fp, "%s,", "false");
  fprintf(fp, "};");

  fprintf(fp, "static const bool vtxbuf_is_communicated[] = {");
  for(size_t i = 0; i < num_of_fields; ++i)
    if(field_is_communicated[i])
        fprintf(fp, "%s,", "true");
    else
        fprintf(fp, "%s,", "false");

  fprintf(fp, "};");

  fprintf(fp, "static const bool vtxbuf_has_variable_dims[] = {");
  for(size_t i = 0; i < num_of_fields; ++i)
    if(field_has_variable_dims[i])
        fprintf(fp, "%s,", "true");
    else
        fprintf(fp, "%s,", "false");

  fprintf(fp, "};");


  fprintf(fp, "static const bool vtxbuf_is_alive[] = {");

  for(size_t i = 0; i < num_of_fields; ++i)
    if(!field_is_dead[i])
        fprintf(fp, "%s,", "true");
    else
        fprintf(fp, "%s,", "false");
  fprintf(fp, "};");

  fprintf(fp, "static const bool vtxbuf_is_device_only[] = {");

  for(size_t i = 0; i < num_of_fields; ++i)
    if(field_is_device_only[i])
        fprintf(fp, "%s,", "true");
    else
        fprintf(fp, "%s,", "false");
  fprintf(fp, "};");

  fprintf(fp, "static const AcPrecision vtxbuf_precision[] = {");

  for(size_t i = 0; i < num_of_fields; ++i)
  {
    if(field_is_single_precision[i])
    {
        fprintf(fp, "%s,", "AC_SINGLE_PRECISION");
    }
    else if(field_is_half_precision[i])
    {
        fprintf(fp, "%s,", "AC_HALF_PRECISION");
    }
    else
    {
        fprintf(fp, "%s,", "AC_REAL_PRECISION");
    }
  }
  fprintf(fp, "};");

  gen_contiguous_field_layout(num_of_fields, num_of_alive_fields, field_is_auxiliary, field_is_single_precision, field_is_half_precision);

  FILE* fp_vtxbuf_is_comm_func = fopen("vtxbuf_is_communicated_func.h","w");
  fprintf(fp_vtxbuf_is_comm_func ,"static __device__ constexpr __forceinline__ bool is_communicated(Field field) {\n"
             "switch(field)"
             "{");
  for(size_t i=0;i<num_of_alive_fields;++i)
    fprintf(fp_vtxbuf_is_comm_func,"case(%s): return %s;\n", field_names.data[i], (field_is_communicated[i]) ? "true" : "false");

  fprintf(fp_vtxbuf_is_comm_func,"default: return false;\n");
  fprintf(fp_vtxbuf_is_comm_func, "}\n}\n");

  fprintf(fp_vtxbuf_is_comm_func, "static __device__ const AcPrecision vtxbuf_device_precision[] = {");
  for(size_t i = 0; i < num_of_fields; ++i)
  {
    if(field_is_single_precision[i])
    {
        fprintf(fp_vtxbuf_is_comm_func, "%s,", "AC_SINGLE_PRECISION");
    }
    else if(field_is_half_precision[i])
    {
        fprintf(fp_vtxbuf_is_comm_func, "%s,", "AC_HALF_PRECISION");
    }
    else
    {
        fprintf(fp_vtxbuf_is_comm_func, "%s,", "AC_REAL_PRECISION");
    }
  }
  fprintf(fp_vtxbuf_is_comm_func, "};");

  fprintf(fp_vtxbuf_is_comm_func, "static __device__ const bool vtxbuf_device_is_half_precision[] = {");
  for(size_t i = 0; i < num_of_fields; ++i)
    if(field_is_half_precision[i])
        fprintf(fp_vtxbuf_is_comm_func, "%s,", "true");
    else
        fprintf(fp_vtxbuf_is_comm_func, "%s,", "false");
  fprintf(fp_vtxbuf_is_comm_func, "};");

  fclose(fp_vtxbuf_is_comm_func);

  fp = fopen("field_names.h","w");
  fprintf(fp,"static const char* field_names[] __attribute__((unused)) = {");
  for(size_t i=0;i<num_of_fields;++i)
	  fprintf(fp,"\"%s\",",field_names.data[i]);
  fprintf(fp,"};\n");
  fclose(fp);

  fp = fopen("get_vtxbufs_funcs.h","w");
  for(size_t i = 0; i < num_of_fields; ++i)
  	fprintf(fp,"VertexBufferHandle acGet%s() {return %s;}\n", field_names.data[i], field_names.data[i]);
  fclose(fp);
  fp = fopen("get_vtxbufs_declares.h","w");
  for(size_t i = 0; i < num_of_fields; ++i)
	fprintf(fp,"FUNC_DEFINE(VertexBufferHandle, acGet%s,());\n",field_names.data[i]);	
  fclose(fp);
  fp = fopen("get_vtxbufs_loads.h","w");
  for(size_t i = 0; i < num_of_fields; ++i)
  {
	char* func_name;
	my_asprintf(&func_name,"acGet%s",field_names.data[i]);
	acc_gen_dlsym(fp,func_name);
	free(func_name);
  }
}
// Generate User Defines
const char*
to_dsl_type(const char* type)
{
	if(!strcmp(type,"AcReal2")) return "real2";
	if(!strcmp(type,"AcReal3")) return "real3";
	if(!strcmp(type,"AcReal4")) return "real4";
	if(!strcmp(type,COMPLEX_STR)) return "complex";
	if(!strcmp(type,"AcBool3")) return "bool3";
	return NULL;
}

void
remove_extra_braces_in_arr_initializers(ASTNode* node)
{
	TRAVERSE_PREAMBLE(remove_extra_braces_in_arr_initializers);
	if(!(node->type & NODE_ARRAY_INITIALIZER)) return;
	if(!get_parent_node(NODE_ARRAY_INITIALIZER,node)) return;
	astnode_set_postfix("",node);
	astnode_set_prefix("",node);
}

static void
gen_user_defines(const ASTNode* root_in, const char* out)
{
  arena_pass pass;
  begin_arena_pass(&pass);
  ASTNode* root = astnode_dup(root_in,NULL);
  remove_extra_braces_in_arr_initializers(root);
  FILE* fp = fopen(out, "w");
  fprintf(fp, "#pragma once\n");
  assert(fp);


  traverse(root, NODE_DCONST | NODE_VARIABLE | NODE_FUNCTION | NODE_STENCIL | NODE_NO_OUT, fp);

  num_fields  = count_symbols(FIELD_STR);
  num_kernels = count_symbols(KERNEL_STR);
  num_dfuncs  = count_symbols_type(NODE_DFUNCTION_ID);

  

  //TP: fields info is generated separately since it is different between 
  //analysis generation and normal generation
  // Enums
  //
  //string_vec prof_types = get_prof_types();
  {
  	fprintf(fp, "static const bool skip_kernel_in_analysis[NUM_KERNELS] = {");
  	int k_counter = 0;
  	for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  	  if (symbol_table[i].tspecifier == KERNEL_STR)
  	  {
  	    if (str_vec_contains(symbol_table[i].tqualifiers,UTILITY_STR))
  	    {
  	            skip_kernel_in_analysis[k_counter] = 1;
  	            fprintf(fp,"true,");
  	    }
  	    else
  	    {
  	            skip_kernel_in_analysis[k_counter] = 0;
  	            fprintf(fp,"false,");
  	    }
  	    k_counter++;
  	  }
  	fprintf(fp, "};");
  }

  {
  	fprintf(fp, "static const AcKernel kernel_enums[NUM_KERNELS] = {");
  	for (size_t i = 0; i < num_symbols[current_nest]; ++i)
  	  if (symbol_table[i].tspecifier == KERNEL_STR)
  	  {
	    fprintf(fp,"%s,",symbol_table[i].identifier);
  	  }
  	fprintf(fp, "};");
  }


  fprintf(fp, "static const bool is_boundcond_kernel[NUM_KERNELS] = {");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == KERNEL_STR)
    {
      if (str_vec_contains(symbol_table[i].tqualifiers,BOUNDCOND_STR))
              fprintf(fp,"true,");
      else
              fprintf(fp,"false,");
    }
  fprintf(fp, "};");

  fprintf(fp, "static const bool no_swap_after_kernel[NUM_KERNELS] = {");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == KERNEL_STR)
    {
      if (str_vec_contains(symbol_table[i].tqualifiers,NO_SWAP_STR))
              fprintf(fp,"true,");
      else
              fprintf(fp,"false,");
    }
  fprintf(fp, "};");


  fprintf(fp, "static const bool kernel_has_fixed_boundary[NUM_KERNELS] = {");
  for (size_t i = 0; i < num_symbols[current_nest]; ++i)
    if (symbol_table[i].tspecifier == KERNEL_STR)
    {
      if (str_vec_contains(symbol_table[i].tqualifiers,FIXED_BOUNDARY_STR))
	      fprintf(fp,"true,");
      else
	      fprintf(fp,"false,");
    }
  fprintf(fp, "};");

  // ASTAROTH 2.0 BACKWARDS COMPATIBILITY BLOCK
  // START---------------------------


  // Enum strings (convenience)
  gen_names("stencil",STENCIL_STR,fp);
  gen_names("ray",RAYTRACE_STR,fp);
  gen_names("kernel",KERNEL_STR,fp);

  //TP: field names have to be generated differently since they might get reorder because of dead fields
  fprintf(fp,"\n#include \"field_names.h\"\n");


  for (size_t i = 0; i < s_info.user_structs.size; ++i)
  {
	  fprintf_filename("to_str_funcs.h","static std::string to_str(const %s value)\n"
		       "{\n"
		       "std::string res = \"{\";"
		       "std::string tmp;\n"
		       ,s_info.user_structs.data[i]);

	  for(size_t j = 0; j < s_info.user_struct_field_names[i].size; ++j)
	  {
		const char* middle = (j < s_info.user_struct_field_names[i].size -1) ? "res += \",\";\n" : "";
		const char* member = s_info.user_struct_field_names[i].data[j];
		if(s_info.user_struct_field_dims[i].data[j][0] != '\0')
			fprintf_filename("to_str_funcs.h","res += \"[\";\n"
					"for(size_t k = 0; k < sizeof(value.%s)/sizeof(value.%s[0]); ++k) {if(k) res += \",\"; res += to_str(value.%s[k]);}\n"
					"res += \"]\";\n"
					"%s"
			,member,member,member,middle);
		else
			fprintf_filename("to_str_funcs.h","res += to_str(value.%s);\n"
					"%s"
			,member,middle);
	  }
	  fprintf_filename("to_str_funcs.h",
			  "res += \"}\";\n"
			  "return res;\n"
			  "}\n"
	  );
	  const char* dsl_type = to_dsl_type(s_info.user_structs.data[i]);
	  const char* res = dsl_type ? dsl_type : s_info.user_structs.data[i];
	  fprintf_filename("to_str_funcs.h","template <>\n inline std::string\n get_datatype<%s>() {return \"%s\";};\n", s_info.user_structs.data[i], res);
  }


  string_vec datatypes = get_all_datatypes();


  fprintf_filename("is_comptime_param.h","%s","#pragma once\n");
  fprintf_filename("is_comptime_param.h",
  	"template <typename P> constexpr bool IsCompParam()               {return false;}\n"       
  	"template <typename P> constexpr bool IsParam()                   {return false;}\n"       
  );
  {
	FILE* fp_runtime = fopen("user_defines_runtime_lib.h","w");
  	for (size_t i = 0; i < datatypes.size; ++i)
	{
		gen_param_names(fp_runtime,datatypes.data[i],"__device__");
	}
	fclose(fp_runtime);
  }
  FILE* fp_device = fopen("device_output_info.h","w");
  for (size_t i = 0; i < datatypes.size; ++i)
  {
	  const char* datatype = datatypes.data[i];
	  gen_param_names(fp,datatype,"");
	  gen_datatype_enums(fp,datatype);

	  fprintf_filename("device_mesh_info_decl.h","%s %s_params[NUM_%s_PARAMS+1];\n",datatype,convert_to_define_name(datatype),strupr(convert_to_define_name(datatype)));
	  gen_array_declarations(datatype,root);
	  gen_comp_declarations(datatype);

	  fprintf(fp,"static bool %s_output_is_global [NUM_%s_OUTPUTS+1] __attribute__((unused)) = {",convert_to_define_name(datatype), strupr(convert_to_define_name(datatype)));
	  for(size_t symbol  = 0; symbol < num_symbols[0]; ++symbol)
	  {
	  	if(symbol_table[symbol].tspecifier == datatype && str_vec_contains(symbol_table[symbol].tqualifiers,OUTPUT_STR))
	  		fprintf(fp,"%s,\n",str_vec_contains(symbol_table[symbol].tqualifiers,GLOBAL_STR) ? "true" : "false");
	  }
	  fprintf(fp,"false};");

	  fprintf(fp_device,"static const __device__ bool %s_output_is_global_device [NUM_%s_OUTPUTS+1] __attribute__((unused)) = {",convert_to_define_name(datatype), strupr(convert_to_define_name(datatype)));
	  for(size_t symbol  = 0; symbol < num_symbols[0]; ++symbol)
	  {
	  	if(symbol_table[symbol].tspecifier == datatype && str_vec_contains(symbol_table[symbol].tqualifiers,OUTPUT_STR))
	  		fprintf(fp_device,"%s,\n",str_vec_contains(symbol_table[symbol].tqualifiers,GLOBAL_STR) ? "true" : "false");
	  }
          fprintf(fp_device,"false};");
  }
  fclose(fp_device);


#if AC_DOUBLE_PRECISION
  fprintf(fp,"\n#define  NUM_OUTPUTS (NUM_REAL_OUTPUTS+NUM_INT_OUTPUTS+NUM_FLOAT_OUTPUTS+NUM_PROFILES)\n");
#else
  fprintf(fp,"\n#define  NUM_OUTPUTS (NUM_REAL_OUTPUTS+NUM_INT_OUTPUTS+NUM_PROFILES)\n");
#endif
  fprintf(fp,"\n#define  PROF_SCRATCHPAD_INDEX(PROF) (NUM_REAL_OUTPUTS+PROF)\n");
 
  const size_t num_dconsts = count_variables(NULL,DCONST_STR);
  fprintf(fp,"\n#define NUM_DCONSTS (%zu)\n",num_dconsts);

  fprintf(fp,"\n#include \"array_info.h\"\n");
  fprintf(fp,"\n#include \"taskgraph_enums.h\"\n");
  fprintf(fp,"\n#include \"fields_info.h\"\n");

  free_str_vec(&datatypes);
  free_structs_info(&s_info);

  fprintf(fp,"static const int3 ray_directions[] = {");
  string_vec ray_directions = get_ray_directions(root_in);
  for(size_t ray = 0; ray < ray_directions.size; ++ray)
	  fprintf(fp,"{%s},",ray_directions.data[ray]);
  fprintf(fp,"{0,0,0}};");



  // ASTAROTH 2.0 BACKWARDS COMPATIBILITY BLOCK
  fprintf(fp,
  	"\n// Redefined for backwards compatibility START\n"
  	"#define NUM_VTXBUF_HANDLES (NUM_FIELDS)\n"
  	"#define NUM_REAL_VTXBUF_HANDLES (NUM_REAL_FIELDS)\n"
  	"#define NUM_SINGLE_PRECISION_VTXBUF_HANDLES (NUM_SINGLE_PRECISION_FIELDS)\n"
  	"#define NUM_HALF_PRECISION_VTXBUF_HANDLES (NUM_HALF_PRECISION_FIELDS)\n"
  	"typedef Field VertexBufferHandle;\n"
	 );
  fprintf(fp, "static const char** vtxbuf_names __attribute__((unused)) = "
              "field_names;\n");
  // ASTAROTH 2.0 BACKWARDS COMPATIBILITY BLOCK
  // END-----------------------------

  // Device constants
  // Would be cleaner to declare dconsts as extern and refer to the symbols
  // directly instead of using handles like above, but for backwards
  // compatibility and user convenience commented out for now
  /**
  for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
    if (!(symbol_table[i].type & NODE_FUNCTION_ID) &&
        !(symbol_table[i].type & NODE_FIELD_ID) &&
        !(symbol_table[i].type & NODE_PROFILE_ID) &&
        !(symbol_table[i].type & NODE_STENCIL_ID)) {
      fprintf(fp, "// extern __device__ %s %s;\n", symbol_table[i].tspecifier,
              symbol_table[i].identifier);
    }
  }
  **/

  // Stencil order
  fprintf(fp,
  	"#ifndef STENCIL_ORDER\n"
  	"#define STENCIL_ORDER (6)\n"
  	"#endif\n"
  	"#define STENCIL_HEIGHT (STENCIL_ORDER+1)\n"
  	"#define STENCIL_WIDTH  (STENCIL_ORDER+1)\n"
  	"#define STENCIL_DEPTH  (STENCIL_ORDER+1)\n"
  	"#define NGHOST (STENCIL_ORDER/2)\n"
	 );

  char cwd[9000];
  cwd[0] = '\0';
  const char* err = getcwd(cwd, sizeof(cwd));
  if(err == NULL) fatal("Was not able to get current working directory\n");
  char autotune_path[10004];
  sprintf(autotune_path,"%s/autotune.csv",cwd);
  fprintf(fp,
  	"__attribute__((unused)) static const char* autotune_csv_path= \"%s\";\n"
  	"__attribute__((unused)) static const char* astaroth_binary_path = \"%s\";\n"
  	"__attribute__((unused)) static const char* astaroth_base_path = \"%s\";\n"
	,autotune_path
	,AC_BINARY_PATH
	,AC_BASE_PATH
	);

  fclose(fp);

  //Done to refresh the autotune file when recompiling DSL code
  fp = fopen(autotune_path,"w");
  fprintf(fp,"### Implementation,Enum,Dims.x,Dims.y,Dims.z,Tpb.x,Tpb.y,Tpb.z,Time,Kernel,BlockFactor.x,BlockFactor.y,BlockFactor.z,RayTracingFactor.x,RayTracingFactor.y,RayTracingFactor.z,Sparse,BlockFactorsAutotuned,LaunchBound ###\n");
  fclose(fp);

  fp = fopen("user_constants.h","w");
  FILE* fp_built_in  = fopen("user_built-in_constants.h","w");
  FILE* fp_non_scalar_constants = fopen("user_non_scalar_constants.h","w");
  FILE* fp_bi_non_scalar_constants = fopen("user_builtin_non_scalar_constants.h","w");

  //fprintf(fp,"#pragma once\n");
  //fprintf(fp_non_scalar_constants,"#pragma once\n");
  fprintf(fp_bi_non_scalar_constants,"#pragma once\n");
  fprintf(fp_built_in,"#pragma once\n");

  gen_const_variables(root,fp,fp_built_in,fp_non_scalar_constants,fp_bi_non_scalar_constants,true);

  fclose(fp);
  fclose(fp_built_in);
  fclose(fp_non_scalar_constants);
  fclose(fp_bi_non_scalar_constants);

  fp = fopen("kernel_user_constants.h","w");
  fp_built_in  = fopen("kernel_user_built-in_constants.h","w");
  fp_non_scalar_constants = fopen("kernel_user_non_scalar_constants.h","w");
  fp_bi_non_scalar_constants = fopen("kernel_user_builtin_non_scalar_constants.h","w");

  gen_const_variables(root,fp,fp_built_in,fp_non_scalar_constants,fp_bi_non_scalar_constants,false);

  fclose(fp);
  fclose(fp_built_in);
  fclose(fp_non_scalar_constants);
  fclose(fp_bi_non_scalar_constants);

  fp = fopen("user_config_loader.h","w");
  gen_config_loaders(root,fp);
  fclose(fp);
  end_arena_pass(&pass,root);
}

bool
acc_kernel_is_empty(const char* name)
{
  for (size_t i = 0; i < ac_empty_kernels.size; ++i)
    if (!strcmp(ac_empty_kernels.data[i], name)) return true;
  return false;
}
static void
reset_empty_kernels(void)
{
  for (size_t i = 0; i < ac_empty_kernels.size; ++i) free((char*)ac_empty_kernels.data[i]);
  free_str_vec(&ac_empty_kernels);
}
//TP: writes the tables of the kernel function pointers: kernels[], kernels_contiguous[] and the launch bound variants.
//    The entries of the kernels for which is_empty returns true are NULL and their variants are not declared
static void
write_kernel_tables_to(FILE* fp, const string_vec* names, const char* kernel_name_prefix, const bool analysis_kernels, bool (*is_empty)(const char*))
{
  //TP: with AC_CONTIGUOUS_KERNELS_ONLY the default variants are not compiled (see split_user_kernels)
  //    so there is no kernels[] array, only kernels_contiguous[]
  fprintf(fp, "%sstatic const Kernel kernels[] = {\n", analysis_kernels ? "" : "#if !AC_CONTIGUOUS_KERNELS_ONLY\n");
  for (size_t i = 0; i < names->size; ++i) {
    if (is_empty && is_empty(names->data[i])) fprintf(fp, "  NULL,\n");
    else fprintf(fp, "  %s_%s,\n", kernel_name_prefix, names->data[i]);
  }
  fprintf(fp, "};%s", analysis_kernels ? "" : "\n#endif");
  if (analysis_kernels) return;

  // Contiguous variants: same kernel bodies but take DeviceVertexBufferArrayContiguous,
  // i.e. the field pointers are passed as a common base + stride.
  // The definitions are generated by split_user_kernels (ac.y).
  fprintf(fp, "\n#if AC_CONTIGUOUS_KERNELS\n"
              "typedef void (*KernelContiguous)(const int3, const int3, DeviceVertexBufferArrayContiguous vba);\n");
  for (size_t i = 0; i < names->size; ++i) {
    if (is_empty && is_empty(names->data[i])) continue;
    fprintf(fp, "void __global__ %s_%s" CONTIGUOUS_KERNEL_SUFFIX "(const int3 start, const int3 end, DeviceVertexBufferArrayContiguous vba);\n",
            kernel_name_prefix, names->data[i]);
  }
  fprintf(fp, "static const KernelContiguous kernels_contiguous[] = {\n");
  for (size_t i = 0; i < names->size; ++i) {
    if (is_empty && is_empty(names->data[i])) fprintf(fp, "  NULL,\n");
    else fprintf(fp, "  %s_%s" CONTIGUOUS_KERNEL_SUFFIX ",\n", kernel_name_prefix, names->data[i]);
  }
  fprintf(fp, "};\n#endif");

  //TP: the launch bound variants (see split_user_kernels): kernels_launch_bounded[b][kernel] is the kernel with
  //    __launch_bounds__(ac_launch_bounds[b]). The one with B == MAX_THREADS_PER_BLOCK is the default kernel.
  const int launch_bounds[] = AC_LAUNCH_BOUNDS_INITIALIZER;
  const int num_launch_bounds = sizeof(launch_bounds)/sizeof(launch_bounds[0]);
  fprintf(fp, "\n#if AC_LAUNCH_BOUND_VARIANTS\n#define AC_NUM_LAUNCH_BOUND_VARIANTS %d\n"
              "static const int ac_launch_bounds[AC_NUM_LAUNCH_BOUND_VARIANTS] = {", num_launch_bounds);
  for (int b = 0; b < num_launch_bounds; ++b)
    fprintf(fp, "%d%s", launch_bounds[b], b + 1 < num_launch_bounds ? "," : "};\n");
  for (int b = 0; b < num_launch_bounds; ++b)
    fprintf(fp, "#if MAX_THREADS_PER_BLOCK == %d\n#define AC_LB_NAME_%d(name) name\n#else\n"
                "#define AC_LB_NAME_%d(name) name##" LAUNCH_BOUND_KERNEL_SUFFIX "%d\n#endif\n",
                launch_bounds[b], launch_bounds[b], launch_bounds[b], launch_bounds[b]);
  for (int contiguous = 0; contiguous < 2; ++contiguous) {
    const char* suffix = contiguous ? CONTIGUOUS_KERNEL_SUFFIX : "";
    fprintf(fp, "%s", contiguous ? "#if AC_CONTIGUOUS_KERNELS\n" : "#if !AC_CONTIGUOUS_KERNELS_ONLY\n");
    for (int b = 0; b < num_launch_bounds; ++b)
      for (size_t i = 0; i < names->size; ++i) {
        if (is_empty && is_empty(names->data[i])) continue;
        fprintf(fp, "void __global__ AC_LB_NAME_%d(%s_%s%s)(const int3 start, const int3 end, %s vba);\n",
                launch_bounds[b], kernel_name_prefix, names->data[i], suffix,
                contiguous ? "DeviceVertexBufferArrayContiguous" : "DeviceVertexBufferArray");
      }
    fprintf(fp, "static const %s kernels%s_launch_bounded[AC_NUM_LAUNCH_BOUND_VARIANTS][NUM_KERNELS] = {\n",
            contiguous ? "KernelContiguous" : "Kernel", suffix);
    for (int b = 0; b < num_launch_bounds; ++b) {
      fprintf(fp, "{\n");
      for (size_t i = 0; i < names->size; ++i) {
        if (is_empty && is_empty(names->data[i])) fprintf(fp, "  NULL,\n");
        else fprintf(fp, "  AC_LB_NAME_%d(%s_%s%s),\n", launch_bounds[b], kernel_name_prefix, names->data[i], suffix);
      }
      fprintf(fp, "},\n");
    }
    fprintf(fp, "};\n#endif\n");
  }
  fprintf(fp, "#endif\n");
}
//TP: (re)writes AC_KERNEL_TABLES_FILE, with the empty kernels as NULL if skip_empty
void
write_kernel_tables(const bool skip_empty)
{
  FILE* fp = fopen(AC_KERNEL_TABLES_FILE, "w");
  if (!fp) fatal("Was not able to open %s\n", AC_KERNEL_TABLES_FILE);
  fprintf(fp, "#pragma once\n");
  write_kernel_tables_to(fp, &ac_kernel_table_names, KERNEL_NAME_PREFIX_DEFAULT, false, skip_empty ? acc_kernel_is_empty : NULL);
  fprintf(fp, "\n");
  fclose(fp);
}

static void
gen_user_kernels(const bool analysis_kernels)
{
  // Astaroth 2.0 backwards compatibility START
  // Handles are now used to get optimized kernels for specific input param combinations
  const char* default_param_list = "(const int3 start, const int3 end, DeviceVertexBufferArray vba)";
  const char* kernel_name_prefix = analysis_kernels
                                       ? KERNEL_NAME_PREFIX_ANALYSIS
                                       : KERNEL_NAME_PREFIX_DEFAULT;
  const char* kernels_filename   = analysis_kernels
                                       ? "user_analysis_kernel_declarations"
                                       : "user_kernel_declarations";

  AccSource* user_kernel_declarations = acc_sources_manager_get_source(
      acc_sources_manager_singleton(), kernels_filename,
      ACC_SRC_CPP | ACC_SRC_HEADER_ONLY);

  for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
    if (symbol_table[i].tspecifier != KERNEL_STR)
      continue;

    AccSourceFunction* func = acc_source_get_function(
        user_kernel_declarations, 0, "%s_%s", kernel_name_prefix,
        symbol_table[i].identifier);
    acc_source_function_set_qualifiers(func, "void __global__");
    acc_source_function_set_params(func, default_param_list);
  }

  if (analysis_kernels)
  {
    string_vec names = VEC_INITIALIZER;
    for (size_t i = 0; i < num_symbols[current_nest]; ++i)
      if (symbol_table[i].tspecifier == KERNEL_STR) push(&names, symbol_table[i].identifier);
    char* tables = NULL;
    size_t tables_size = 0;
    FILE* fp = open_memstream(&tables, &tables_size);
    write_kernel_tables_to(fp, &names, kernel_name_prefix, true, NULL);
    fclose(fp);
    acc_source_add_declaration(user_kernel_declarations,
                               ACC_SRC_DECL_UNMANAGED | ACC_SRC_DECL_PUBLIC |
                                   ACC_SRC_DECL_EPILOGUE,
                               tables);
    free(tables);
    free_str_vec(&names);
  }
  else
  {
    //TP: the tables of the kernel function pointers are in a header of their own since the kernels whose bodies turn out to be empty
    //    are known only after the last code generation pass: then split_user_kernels rewrites it (see write_kernel_tables).
    //    Written already here with all kernels since acc compiles code including the declarations in between
    free_str_vec(&ac_kernel_table_names);
    for (size_t i = 0; i < num_symbols[current_nest]; ++i)
      if (symbol_table[i].tspecifier == KERNEL_STR) push(&ac_kernel_table_names, symbol_table[i].identifier);
    write_kernel_tables(false);
    acc_source_add_declaration(user_kernel_declarations,
                               ACC_SRC_DECL_UNMANAGED | ACC_SRC_DECL_PUBLIC |
                                   ACC_SRC_DECL_EPILOGUE,
                               "#include \"" AC_KERNEL_TABLES_FILE "\"\n");
  }

  acc_source_flush(user_kernel_declarations);
  // Astaroth 2.0 backwards compatibility END
}

//void
//rename_identifiers(const char* new_name, ASTNode* node, const char* str_to_check)
//{
//	if(node->lhs)
//		rename_identifiers(new_name,node->lhs,str_to_check);
//	if(node->rhs)
//		rename_identifiers(new_name,node->rhs,str_to_check);
//	if(!node->buffer)                    return;
//	if(node->token != IDENTIFIER)        return;
//	if(node->type & NODE_FUNCTION_CALL)  return;
//	if(check_symbol(NODE_ANY, node->buffer, "Stencil", NULL))    return;
//	if(check_symbol(NODE_FUNCTION_ID, node->buffer, NULL, NULL)) return;
//	if(strcmp(node->buffer,str_to_check))  return;
//	if(strstr(node->buffer,"AC_INTERNAL")) return;
//	free(node->buffer);
//	node->buffer = strdup(new_name);
//}
//void
//rename_local_vars(const char* str_to_append, ASTNode* node, ASTNode* root)
//{
//	if(node->lhs)
//		rename_local_vars(str_to_append,node->lhs,root);
//	if(node->rhs)
//		rename_local_vars(str_to_append,node->rhs,root);
//	if(!(node->type & NODE_DECLARATION)) return;
//	const ASTNode* func = get_parent_node(NODE_FUNCTION,node);
//	if(!func) return;
//	const char* func_name = get_node_by_token(IDENTIFIER,func->lhs)->buffer;
//	const char* name = get_node_by_token(IDENTIFIER,node)->buffer;
//	char* new_name = malloc(10000*sizeof(char));
//	sprintf(new_name,"%s__AC_INTERNAL_%s",name,func_name);
//	rename_identifiers(new_name,root,name);
//	free(new_name);
//}

void
rename_identifiers(ASTNode* node, const char* old_name, const char* new_name)
{
	if(node->lhs)
		rename_identifiers(node->lhs,old_name,new_name);
	if(node->rhs)
		rename_identifiers(node->rhs,old_name,new_name);
	if(node->token != IDENTIFIER) return;
	if(node->type & NODE_MEMBER_ID) return;
	if(strcmp(node->buffer,old_name)) return;
	if(check_symbol(NODE_FUNCTION_ID,node->buffer,0,0)) return;
	astnode_set_buffer(new_name,node);
}
void
append_to_identifiers(const char* str_to_append, ASTNode* node, const char* str_to_check)
{
	if(node->lhs)
		append_to_identifiers(str_to_append,node->lhs,str_to_check);
	if(node->rhs)
		append_to_identifiers(str_to_append,node->rhs,str_to_check);
	if(do_not_rename(node,str_to_check)) return;
	astnode_sprintf(node,"%s___AC_INTERNAL_%s",node->buffer,str_to_append);
}

void
rename_local_vars(const char* str_to_append, ASTNode* node, ASTNode* dfunc_start)
{
	if(node->lhs)
		rename_local_vars(str_to_append,node->lhs,dfunc_start);
	if(node->type & NODE_DECLARATION)
	{
		const char* name = get_node_by_token(IDENTIFIER,node)->buffer;
		if(!(node->parent->type & NODE_FUNCTION_CALL))
		append_to_identifiers(str_to_append,dfunc_start,name);
	}
	if(node->rhs)
		rename_local_vars(str_to_append,node->rhs,dfunc_start);
}
void
gen_dfunc_internal_names(ASTNode* node)
{

	if(node->lhs)
		gen_dfunc_internal_names(node->lhs);
	if(node->rhs)
		gen_dfunc_internal_names(node->rhs);
	if(!(node->type & NODE_DFUNCTION))
		return;
	const char* func_name = get_node_by_token(IDENTIFIER,node)->buffer;
	if(!func_name || !check_symbol(NODE_DFUNCTION_ID,func_name,0,INLINE_STR)) return;
	//to exclude input params
	//rename_local_vars(fn_identifier->buffer,node->rhs->rhs,node->rhs->rhs);
	char* prefix = NULL;
	my_asprintf(&prefix,"%s_REPLACE_WITH_INLINE_COUNTER",func_name);
	rename_local_vars(prefix,node->rhs,node);
	free(prefix);
}
const ASTNode*
get_dfunc(const char* name)
{
		for(size_t i = 0; i < dfunc_names.size; ++i)
			if(name == dfunc_names.data[i]) return dfunc_nodes.data[i];
		return NULL;
}

const ASTNode*
get_kfunc(const char* name)
{
		for(size_t i = 0; i < kfunc_names.size; ++i)
			if(name == kfunc_names.data[i]) return kfunc_nodes.data[i];
		return NULL;
}
void
add_to_node_list(ASTNode* head, const ASTNode* new_node)
{
	while(head->rhs) head = head->lhs;
	ASTNode* last_elem = head->lhs;
	ASTNode* new_last = astnode_create(NODE_UNKNOWN,astnode_dup(new_node,NULL),NULL);
	new_last->type  = head->type;
	new_last->token = head->token;
	head->lhs = new_last;
	head->rhs = last_elem;
}
//TP: only strings containing to_replace are copied, and the temporary copy is freed (intern makes its own copy)
static const char*
replace_substring_interned(const char* str, const char* to_replace, const char* replacement)
{
	if(!str || !strstr(str,to_replace)) return str;
	char* tmp = strdup(str);
	replace_substring(tmp,to_replace,replacement);
	const char* res = intern(tmp);
	free(tmp);
	return res;
}
void
replace_substrings(ASTNode* node, const char* to_replace, const char* replacement)
{
	if(node->lhs)
		replace_substrings(node->lhs,to_replace,replacement);
	if(node->rhs)
		replace_substrings(node->rhs,to_replace,replacement);
	node->expr_type = replace_substring_interned(node->expr_type,to_replace,replacement);
	node->prefix    = replace_substring_interned(node->prefix,to_replace,replacement);
	node->infix     = replace_substring_interned(node->infix,to_replace,replacement);
	node->buffer    = replace_substring_interned(node->buffer,to_replace,replacement);
	node->postfix   = replace_substring_interned(node->postfix,to_replace,replacement);
}
static
bool is_return_node(const ASTNode* node)
{
	const bool res = 
		!node->lhs ? false :
		node->lhs->token == RETURN;
	return res;
}


void replace_return_nodes(ASTNode* node, const ASTNode* decl_node)
{
	TRAVERSE_PREAMBLE_PARAMS(replace_return_nodes,decl_node);
	if(!is_return_node(node)) return;
	//TP: the returned expression is moved into the assignment, not copied
	replace_node(node,create_assignment_moving(astnode_dup(decl_node,NULL),node->rhs,EQ_STR));
}
bool
should_be_reference(const ASTNode* node)
{
	const bool is_constexpr = all_identifiers_are_constexpr(node);
	const char* param_type  = get_expr_type((ASTNode*)node);
	const bool param_is_arr = param_type && (strstr(param_type,"*") || strstr(param_type,"AcArray"));
	const bool is_reference = !is_constexpr || param_is_arr;
	return is_reference;
}

static void
collect_buffer_nodes(ASTNode* node, const char* name, node_vec* dst)
{
	if(node->lhs) collect_buffer_nodes(node->lhs,name,dst);
	if(node->rhs) collect_buffer_nodes(node->rhs,name,dst);
	if(node->buffer && node->buffer == name) push_node(dst,node);
}
static void
replace_variable_in_tspecs(ASTNode* node, const char* old, const char* new_str)
{
	if(node->lhs) replace_variable_in_tspecs(node->lhs,old,new_str);
	if(node->rhs) replace_variable_in_tspecs(node->rhs,old,new_str);
	if(node->type == NODE_TSPEC && node->lhs && node->lhs->buffer && strstr(node->lhs->buffer,old))
	{
		char* tmp = strdup(node->lhs->buffer);
		replace_substring(tmp,old,new_str);
		astnode_set_buffer(tmp,node->lhs);
		free(tmp);
	}
}
//TP: replace_variable_with for the parameters of inlined functions: the argument is not used anymore in the call,
//    so it is moved to its last use and copied only for the others
static void
substitute_inline_parameter(ASTNode* body, const char* old, ASTNode* arg)
{
	//TP: the text is needed for parameter names in types, taken before the argument is moved
	const char* arg_str = intern(combine_all_new(arg));
	replace_variable_in_tspecs(body,old,arg_str);
	node_vec uses = VEC_INITIALIZER;
	collect_buffer_nodes(body,old,&uses);
	for(size_t i = 0; i < uses.size; ++i)
		replace_node((ASTNode*)uses.data[i], i+1 == uses.size ? arg : astnode_dup(arg,NULL));
	free_node_vec(&uses);
}
void
replace_variable_with(ASTNode* node,const char* old, const ASTNode* new, const char* new_str)
{
	TRAVERSE_PREAMBLE_PARAMS(replace_variable_with,old,new,new_str);
	if(node->buffer && node->buffer == old) 
	{
		replace_node(node,astnode_dup(new,NULL));
	}
	if(node->type == NODE_TSPEC && strstr(node->lhs->buffer,old))
	{
		char* tmp = strdup(node->lhs->buffer);
                replace_substring(tmp,old,new_str);
		astnode_set_buffer(tmp,node->lhs);
		free(tmp);
	}
}

//TP: rewriting early returns of inline functions to if/else such that all returns are the last statement executed:
//      if(c) { ...; return a } rest  --->  if(c) { ...; return a } else { rest }
static void
flatten_statement_list(ASTNode* head, node_vec* dst)
{
	ASTNode* children[] = {head->lhs, head->rhs};
	for(int i = 0; i < 2; ++i)
	{
		if(!children[i]) continue;
		if(children[i]->type & NODE_STATEMENT_LIST_HEAD) flatten_statement_list(children[i],dst);
		else push_node(dst,children[i]);
	}
}
static ASTNode*
build_statement_list(const node_vec statements, const size_t begin, const size_t end)
{
	ASTNode* head = NULL;
	for(size_t i = begin; i < end; ++i)
		head = head ? astnode_create(NODE_STATEMENT_LIST_HEAD,head,(ASTNode*)statements.data[i])
		            : astnode_create(NODE_STATEMENT_LIST_HEAD,(ASTNode*)statements.data[i],NULL);
	return head;
}
static const ASTNode*
unwrap_statement(const ASTNode* node)
{
	while(node && node->token != STATEMENT && node->lhs && !node->rhs) node = node->lhs;
	return node && node->token == STATEMENT ? node : NULL;
}
//TP: the if_root of an if statement without else/elif, NULL otherwise
static ASTNode*
if_root_without_else(const ASTNode* statement)
{
	const ASTNode* s = unwrap_statement(statement);
	if(!s || !s->lhs || s->lhs->token != SELECTION_STATEMENT) return NULL;
	const ASTNode* if_node = s->lhs->rhs;
	if(!if_node || !(if_node->type & NODE_IF) || !if_node->rhs) return NULL;
	ASTNode* if_root = if_node->rhs;
	if(if_root->rhs || !if_root->lhs || !(if_root->lhs->type & NODE_BEGIN_SCOPE)) return NULL;
	return if_root;
}
static bool always_returns_compound(const ASTNode* compound);
static bool
always_returns_statement(const ASTNode* statement)
{
	const ASTNode* s = unwrap_statement(statement);
	if(!s || !s->lhs) return false;
	if(s->lhs->token == BASIC_STATEMENT) return s->lhs->lhs && is_return_node(s->lhs->lhs);
	if(s->lhs->token != SELECTION_STATEMENT) return false;
	const ASTNode* if_node = s->lhs->rhs;
	if(!if_node || !(if_node->type & NODE_IF) || !if_node->rhs) return false;
	const ASTNode* if_root = if_node->rhs;
	//TP: only if/else, not elif
	if(!if_root->rhs || !if_root->rhs->lhs || if_root->rhs->lhs->token != ELSE) return false;
	return always_returns_compound(if_root->lhs) && always_returns_compound(if_root->rhs->rhs);
}
static bool
always_returns_compound(const ASTNode* compound)
{
	if(!compound || !(compound->type & NODE_BEGIN_SCOPE) || !compound->lhs) return false;
	node_vec statements = VEC_INITIALIZER;
	flatten_statement_list(compound->lhs,&statements);
	const bool res = statements.size > 0 && always_returns_statement(statements.data[statements.size-1]);
	free_node_vec(&statements);
	return res;
}
//TP: pruning of branches of inline functions whose condition is known from compile-time constants
//    (e.g. AC_dimension_inactive.x, AC_coordinate_system == AC_SPHERICAL_COORDINATES with overrides),
//    done on the definitions before inlining such that the inlined copies are smaller.
//    Done identically in the analysis and the final pass: a pruned branch can never be executed and the remaining
//    conditionals keep their node ids, so the analysis results do not change.
typedef struct
{
	int kind; //0: unknown, 1: bool, 2: int, 3: enumerator
	long long value;
	const char* name;
} ac_cond_value;
static const ac_cond_value ac_cond_unknown = {0,0,NULL};
bool primary_expr_is_true(const ASTNode* node);
bool primary_expr_is_false(const ASTNode* node);
static ac_cond_value ac_cond_eval_or(const char** p, const int depth);
static ac_cond_value ac_cond_eval_text(const char* text, const int depth);
static bool
ac_cond_is_const_variable(const char* name)
{
	return check_symbol(NODE_VARIABLE_ID,intern(name),0,CONST_STR);
}
//TP: enum_type is set to NULL if the enum has explicit values, since then different enumerators can have the same value
static bool
ac_cond_is_enumerator(const char* name, const char** enum_type)
{
	for(size_t i = 0; i < e_info.names.size; ++i)
	{
		if(!str_vec_contains(e_info.options[i],intern(name))) continue;
		*enum_type = e_info.names.data[i];
		for(size_t j = 0; j < e_info.values[i].size; ++j)
			if(e_info.values[i].data[j]) *enum_type = NULL;
		return true;
	}
	return false;
}
static ac_cond_value
ac_cond_eval_atom(const char* atom, const int depth)
{
	if(depth > 16) return ac_cond_unknown;
	if(!strcmp(atom,"true"))  return (ac_cond_value){1,1,NULL};
	if(!strcmp(atom,"false")) return (ac_cond_value){1,0,NULL};
	if(isdigit((unsigned char)atom[0]))
	{
		char* end = NULL;
		const long long v = strtoll(atom,&end,10);
		return end && *end == '\0' ? (ac_cond_value){2,v,NULL} : ac_cond_unknown;
	}
	const char* dot = strchr(atom,'.');
	if(dot)
	{
		if(strchr(dot+1,'.') || strlen(dot+1) != 1 || dot[1] < 'x' || dot[1] > 'z') return ac_cond_unknown;
		char* base = strndup(atom,dot-atom);
		ac_cond_value res = ac_cond_unknown;
		if(ac_cond_is_const_variable(base))
		{
			const ASTNode* val = get_var_val(intern(base),preloaded_replacement_root);
			const ASTNode* init = val ? get_node(NODE_STRUCT_INITIALIZER,val) : NULL;
			if(init && init->lhs)
			{
				node_vec elems = get_nodes_in_list(init->lhs);
				if(elems.size == 3) res = ac_cond_eval_text(intern(combine_all_new(elems.data[dot[1]-'x'])),depth+1);
				free_node_vec(&elems);
			}
		}
		free(base);
		return res;
	}
	const char* enum_type = NULL;
	if(ac_cond_is_enumerator(atom,&enum_type)) return (ac_cond_value){3,0,intern(atom)};
	if(!ac_cond_is_const_variable(atom)) return ac_cond_unknown;
	const int index = str_vec_get_index(const_ints,intern(atom));
	if(index >= 0) return (ac_cond_value){2,atoll(const_int_values.data[index]),NULL};
	const ASTNode* val = get_var_val(intern(atom),preloaded_replacement_root);
	if(!val || get_node(NODE_STRUCT_INITIALIZER,val) || get_node(NODE_ARRAY_INITIALIZER,val)) return ac_cond_unknown;
	return ac_cond_eval_text(intern(combine_all_new(val)),depth+1);
}
//TP: skips a balanced () or [] group starting at *p
static bool
ac_cond_skip_group(const char** p)
{
	const char open = **p;
	const char close = open == '(' ? ')' : ']';
	int level = 0;
	for(; **p; ++(*p))
	{
		if(**p == '(' || **p == '[') ++level;
		if(**p == ')' || **p == ']') --level;
		if(level == 0)
		{
			if(**p != close) return false;
			++(*p);
			return true;
		}
	}
	return false;
}
//TP: the value of a call of a function without parameters whose body is a single return e.g. pc_coarse_z_point()
static ac_cond_value
ac_cond_eval_call(const char* name, const int depth)
{
	const ASTNode* dfunc = get_dfunc(intern(name));
	if(!dfunc || !dfunc->rhs || !dfunc->rhs->rhs || !dfunc->rhs->rhs->lhs) return ac_cond_unknown;
	if(dfunc->rhs->lhs && get_node_by_token(IDENTIFIER,dfunc->rhs->lhs)) return ac_cond_unknown;
	node_vec statements = VEC_INITIALIZER;
	flatten_statement_list(dfunc->rhs->rhs->lhs,&statements);
	ac_cond_value res = ac_cond_unknown;
	if(statements.size == 1)
	{
		const ASTNode* s = unwrap_statement(statements.data[0]);
		if(s && s->lhs && s->lhs->token == BASIC_STATEMENT && s->lhs->lhs && is_return_node(s->lhs->lhs) && s->lhs->lhs->rhs)
			res = ac_cond_eval_text(intern(combine_all_new(s->lhs->lhs->rhs)),depth+1);
	}
	free_node_vec(&statements);
	return res;
}
static ac_cond_value
ac_cond_eval_primary(const char** p, const int depth)
{
	if(**p == '(')
	{
		++(*p);
		const ac_cond_value res = ac_cond_eval_or(p,depth);
		if(**p != ')') return ac_cond_unknown;
		++(*p);
		return res;
	}
	const char* start = *p;
	while(isalnum((unsigned char)**p) || **p == '_' || **p == '.') ++(*p);
	if(*p == start) return ac_cond_unknown;
	char* atom = strndup(start,*p-start);
	ac_cond_value res = ac_cond_unknown;
	if(**p == '(')
	{
		const bool no_args = (*p)[1] == ')';
		if(!ac_cond_skip_group(p)) res = ac_cond_unknown;
		else if(no_args) res = ac_cond_eval_call(atom,depth);
	}
	else if(**p == '[')
	{
		//TP: array accesses are not evaluated, but parsed over such that the rest of the condition can be
		while(**p == '[' && ac_cond_skip_group(p)) {}
		while(isalnum((unsigned char)**p) || **p == '_' || **p == '.') ++(*p);
	}
	else
		res = ac_cond_eval_atom(atom,depth);
	free(atom);
	return res;
}
//TP: integer arithmetic of the operands of comparisons
static ac_cond_value
ac_cond_eval_factor(const char** p, const int depth)
{
	if(**p == '-' && (*p)[1] != '-')
	{
		++(*p);
		const ac_cond_value v = ac_cond_eval_factor(p,depth);
		return v.kind == 2 ? (ac_cond_value){2,-v.value,NULL} : ac_cond_unknown;
	}
	return ac_cond_eval_primary(p,depth);
}
static ac_cond_value
ac_cond_eval_term(const char** p, const int depth)
{
	ac_cond_value res = ac_cond_eval_factor(p,depth);
	while(**p == '*')
	{
		++(*p);
		const ac_cond_value rhs = ac_cond_eval_factor(p,depth);
		res = res.kind == 2 && rhs.kind == 2 ? (ac_cond_value){2,res.value*rhs.value,NULL} : ac_cond_unknown;
	}
	return res;
}
static ac_cond_value
ac_cond_eval_sum(const char** p, const int depth)
{
	ac_cond_value res = ac_cond_eval_term(p,depth);
	while((**p == '+' || **p == '-') && (*p)[1] != **p && (*p)[1] != '=')
	{
		const char op = **p;
		++(*p);
		const ac_cond_value rhs = ac_cond_eval_term(p,depth);
		res = res.kind == 2 && rhs.kind == 2 ? (ac_cond_value){2,op == '+' ? res.value+rhs.value : res.value-rhs.value,NULL} : ac_cond_unknown;
	}
	return res;
}
static ac_cond_value
ac_cond_eval_comparison(const char** p, const int depth)
{
	const ac_cond_value lhs = ac_cond_eval_sum(p,depth);
	const char* ops[] = {"==","!=","<=",">=","<",">"};
	int op = -1;
	for(int i = 0; i < 6 && op < 0; ++i)
		if(!strncmp(*p,ops[i],strlen(ops[i]))) op = i;
	if(op < 0) return lhs;
	*p += strlen(ops[op]);
	const ac_cond_value rhs = ac_cond_eval_sum(p,depth);
	if(!lhs.kind || !rhs.kind || lhs.kind != rhs.kind) return ac_cond_unknown;
	if(lhs.kind == 3)
	{
		if(op > 1) return ac_cond_unknown;
		//TP: different enumerators are only known to differ if they belong to the same enum without explicit values
		const char* lhs_type = NULL;
		const char* rhs_type = NULL;
		ac_cond_is_enumerator(lhs.name,&lhs_type);
		ac_cond_is_enumerator(rhs.name,&rhs_type);
		if(lhs.name != rhs.name && (!lhs_type || lhs_type != rhs_type)) return ac_cond_unknown;
		const bool equal = lhs.name == rhs.name;
		return (ac_cond_value){1,op == 0 ? equal : !equal,NULL};
	}
	const long long a = lhs.value, b = rhs.value;
	const bool res = op == 0 ? a == b : op == 1 ? a != b : op == 2 ? a <= b : op == 3 ? a >= b : op == 4 ? a < b : a > b;
	return (ac_cond_value){1,res,NULL};
}
static ac_cond_value
ac_cond_eval_unary(const char** p, const int depth)
{
	if(**p == '!' && (*p)[1] != '=')
	{
		++(*p);
		const ac_cond_value v = ac_cond_eval_unary(p,depth);
		return v.kind == 1 ? (ac_cond_value){1,!v.value,NULL} : ac_cond_unknown;
	}
	return ac_cond_eval_comparison(p,depth);
}
static ac_cond_value
ac_cond_eval_and(const char** p, const int depth)
{
	ac_cond_value res = ac_cond_eval_unary(p,depth);
	while(!strncmp(*p,"&&",2))
	{
		*p += 2;
		const ac_cond_value rhs = ac_cond_eval_unary(p,depth);
		const bool lhs_false = res.kind == 1 && !res.value;
		const bool rhs_false = rhs.kind == 1 && !rhs.value;
		if(lhs_false || rhs_false) res = (ac_cond_value){1,0,NULL};
		else if(res.kind == 1 && rhs.kind == 1) res = (ac_cond_value){1,1,NULL};
		else res = ac_cond_unknown;
	}
	return res;
}
static ac_cond_value
ac_cond_eval_or(const char** p, const int depth)
{
	ac_cond_value res = ac_cond_eval_and(p,depth);
	while(!strncmp(*p,"||",2))
	{
		*p += 2;
		const ac_cond_value rhs = ac_cond_eval_and(p,depth);
		const bool lhs_true = res.kind == 1 && res.value;
		const bool rhs_true = rhs.kind == 1 && rhs.value;
		if(lhs_true || rhs_true) res = (ac_cond_value){1,1,NULL};
		else if(res.kind == 1 && rhs.kind == 1) res = (ac_cond_value){1,0,NULL};
		else res = ac_cond_unknown;
	}
	return res;
}
//TP: text without whitespace, the whole text has to be consumed
static ac_cond_value
ac_cond_eval_text(const char* text, const int depth)
{
	if(depth > 16) return ac_cond_unknown;
	char* s = strip_whitespace_new(text);
	const char* p = s;
	ac_cond_value res = ac_cond_eval_or(&p,depth);
	if(*p != '\0') res = ac_cond_unknown;
	free(s);
	return res;
}
//TP: -1 unknown, 0 false, 1 true
static int
eval_constant_condition(const ASTNode* condition)
{
	const ac_cond_value v = ac_cond_eval_text(intern(combine_all_new(condition)),0);
	return v.kind == 1 ? (v.value != 0) : -1;
}
static void
prune_constant_conditionals(ASTNode* node)
{
	if(node->lhs) prune_constant_conditionals(node->lhs);
	if(node->rhs) prune_constant_conditionals(node->rhs);
	if(!(node->type & NODE_IF) || !node->lhs || !node->rhs) return;
	if(primary_expr_is_true(node->lhs) || primary_expr_is_false(node->lhs)) return;
	const int known = eval_constant_condition(node->lhs);
	if(known < 0) return;
	ASTNode* if_root = node->rhs;
	if(!if_root->lhs || !(if_root->lhs->type & NODE_BEGIN_SCOPE)) return;
	if(known)
	{
		//TP: the else/elif branches are never taken
		if_root->rhs = NULL;
		replace_node(node->lhs,create_primary_expression(TRUE_STR));
	}
	else if(if_root->rhs && if_root->rhs->lhs && if_root->rhs->lhs->token == ELSE && if_root->rhs->rhs && (if_root->rhs->rhs->type & NODE_BEGIN_SCOPE))
	{
		//TP: always the else branch
		ASTNode* else_compound = if_root->rhs->rhs;
		if_root->lhs = else_compound;
		else_compound->parent = if_root;
		if_root->rhs = NULL;
		replace_node(node->lhs,create_primary_expression(TRUE_STR));
	}
	else if(!if_root->rhs)
	{
		//TP: the branch is never taken
		if_root->lhs->lhs = NULL;
		replace_node(node->lhs,create_primary_expression(FALSE_STR));
	}
	//TP: elif chains are left to the elimination after inlining
}
//TP: removal of the if(true) {...} and if(false) {} shells left by prune_constant_conditionals:
//    if(false) {} without else is dropped and the statements of if(true) {...} without else are moved into the enclosing scope.
//    Moving is only done if it can not change which variable a name refers to: every variable assigned in the block has to be
//    either only used in the block or declared before it in a scope enclosing the block (then the block only reassigns it).
static void
collect_identifier_nodes(const ASTNode* node, const char* name, node_vec* dst)
{
	if(node->lhs) collect_identifier_nodes(node->lhs,name,dst);
	if(node->rhs) collect_identifier_nodes(node->rhs,name,dst);
	if(node->token == IDENTIFIER && node->buffer == name) push_node(dst,node);
}
static void
collect_assigned_names(const ASTNode* node, string_vec* dst)
{
	if(node->lhs) collect_assigned_names(node->lhs,dst);
	if(node->rhs) collect_assigned_names(node->rhs,dst);
	if(!(node->type & NODE_ASSIGNMENT) || !node->lhs) return;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
	if(id && id->buffer && !str_vec_contains(*dst,id->buffer)) push(dst,id->buffer);
}
static int
min_node_id(const ASTNode* node)
{
	int res = node->id;
	if(node->lhs) {const int l = min_node_id(node->lhs); if(l < res) res = l;}
	if(node->rhs) {const int r = min_node_id(node->rhs); if(r < res) res = r;}
	return res;
}
static bool
is_ancestor_or_self(const ASTNode* ancestor, const ASTNode* node)
{
	for(; node; node = node->parent) if(node == ancestor) return true;
	return false;
}
static const ASTNode*
enclosing_scope(const ASTNode* node, const ASTNode* function)
{
	for(node = node->parent; node && node != function; node = node->parent)
		if(node->type & NODE_BEGIN_SCOPE) return node;
	return NULL;
}
static bool
can_splice_block(const ASTNode* block, const ASTNode* scope, const ASTNode* function)
{
	string_vec names = VEC_INITIALIZER;
	collect_assigned_names(block,&names);
	const int block_begin = min_node_id(block);
	bool res = true;
	for(size_t i = 0; i < names.size && res; ++i)
	{
		node_vec uses = VEC_INITIALIZER;
		collect_identifier_nodes(function,names.data[i],&uses);
		bool outside = false;
		bool declared_before = false;
		for(size_t j = 0; j < uses.size; ++j)
		{
			const ASTNode* use = uses.data[j];
			if(is_ancestor_or_self(block,use)) continue;
			outside = true;
			//TP: parameters have no enclosing scope inside the function
			const ASTNode* use_scope = enclosing_scope(use,function);
			if(use->id < block_begin && (!use_scope || is_ancestor_or_self(use_scope,scope))) declared_before = true;
		}
		res = !outside || declared_before;
		free_node_vec(&uses);
	}
	free_str_vec(&names);
	return res;
}
static const ASTNode*
constant_if_condition(const ASTNode* statement)
{
	ASTNode* if_root = if_root_without_else(statement);
	if(!if_root) return NULL;
	return if_root->parent->lhs;
}
static bool
has_return_of_statement(const ASTNode* node, const ASTNode* statement)
{
	if(is_return_node(node))
	{
		const ASTNode* s = node;
		while(s && s->token != STATEMENT) s = s->parent;
		if(s == statement) return true;
	}
	return (node->lhs && has_return_of_statement(node->lhs,statement)) || (node->rhs && has_return_of_statement(node->rhs,statement));
}
//TP: true if the statement itself is a return (not one nested in an if of the statement)
static bool
statement_returns(const ASTNode* statement)
{
	const ASTNode* s = unwrap_statement(statement);
	return s && has_return_of_statement(s,s);
}
static void
splice_constant_if_shells(ASTNode* node, const ASTNode* function)
{
	if(node->lhs) splice_constant_if_shells(node->lhs,function);
	if(node->rhs) splice_constant_if_shells(node->rhs,function);
	if(!(node->type & NODE_BEGIN_SCOPE) || !node->lhs || !(node->lhs->type & NODE_STATEMENT_LIST_HEAD)) return;
	node_vec statements = VEC_INITIALIZER;
	flatten_statement_list(node->lhs,&statements);
	node_vec res = VEC_INITIALIZER;
	bool changed = false;
	for(size_t i = 0; i < statements.size; ++i)
	{
		const ASTNode* condition = constant_if_condition(statements.data[i]);
		ASTNode* then_compound = condition ? if_root_without_else(statements.data[i])->lhs : NULL;
		if(condition && primary_expr_is_false(condition))
		{
			changed = true;
			continue;
		}
		if(condition && primary_expr_is_true(condition) && can_splice_block(then_compound,node,function))
		{
			changed = true;
			if(then_compound->lhs)
			{
				if(then_compound->lhs->type & NODE_STATEMENT_LIST_HEAD)
					flatten_statement_list(then_compound->lhs,&res);
				else
					push_node(&res,then_compound->lhs);
			}
			continue;
		}
		push_node(&res,statements.data[i]);
	}
	//TP: a spliced block can end in a return, after which the rest of the list is never executed (e.g. the default return after
	//    if(spherical){... return} once that if is known to be taken). Dropped since inlining needs the returns to be last
	if(changed)
	{
		for(size_t i = 0; i+1 < res.size; ++i)
			if(statement_returns(res.data[i])) { res.size = i+1; break; }
	}
	if(changed)
	{
		ASTNode* head = res.size ? build_statement_list(res,0,res.size) : NULL;
		node->lhs = head;
		if(head) head->parent = node;
	}
	free_node_vec(&res);
	free_node_vec(&statements);
}
//TP: the definitions of the inline functions in the tree being inlined. get_dfunc can not be used since in generate it gives
//    the definitions of the tree given to preprocess, and the inliner modifies the definitions (pruning, moving early returns):
//    that would put nodes of the arena of the pass into the tree that outlives the pass
static struct hashmap_s inline_dfunc_map;
static bool             inline_dfunc_map_created = false;
static node_vec         inline_pruned_dfuncs = VEC_INITIALIZER;
static void
populate_inline_dfunc_map(const ASTNode* node)
{
	if(node->type & NODE_DFUNCTION)
	{
		const ASTNode* id = get_node(NODE_DFUNCTION_ID,node);
		if(id && id->buffer) hashmap_put(&inline_dfunc_map,id->buffer,strlen(id->buffer),(void*)node);
		return;
	}
	if(node->lhs) populate_inline_dfunc_map(node->lhs);
	if(node->rhs) populate_inline_dfunc_map(node->rhs);
}
static void
reset_inline_dfunc_map(const ASTNode* root)
{
	if(inline_dfunc_map_created) hashmap_destroy(&inline_dfunc_map);
	hashmap_create(2000,&inline_dfunc_map);
	inline_dfunc_map_created = true;
	populate_inline_dfunc_map(root);
}
static const ASTNode*
get_inline_dfunc(const char* name)
{
	return inline_dfunc_map_created ? (const ASTNode*)hashmap_get(&inline_dfunc_map,name,strlen(name)) : NULL;
}
static void
prune_inline_dfunc_definition(ASTNode* dfunc)
{
	//TP: once per definition: inline_pruned_dfuncs is reset for each pass since the definitions are those of the tree of the pass
	for(size_t i = 0; i < inline_pruned_dfuncs.size; ++i) if(inline_pruned_dfuncs.data[i] == dfunc) return;
	push_node(&inline_pruned_dfuncs,dfunc);
	if(dfunc->rhs && dfunc->rhs->rhs)
	{
		prune_constant_conditionals(dfunc->rhs->rhs);
		splice_constant_if_shells(dfunc->rhs->rhs,dfunc);
	}
}
static void
prune_inline_dfunc_definitions_recursive(ASTNode* node)
{
	if(node->type & NODE_DFUNCTION)
	{
		const ASTNode* id = node->lhs ? get_node_by_token(IDENTIFIER,node->lhs) : NULL;
		if(id && id->buffer && check_symbol(NODE_DFUNCTION_ID,id->buffer,0,INLINE_STR)) prune_inline_dfunc_definition(node);
		return;
	}
	if(node->lhs) prune_inline_dfunc_definitions_recursive(node->lhs);
	if(node->rhs) prune_inline_dfunc_definitions_recursive(node->rhs);
}
//TP: done at the same point in both passes, before the elimination of conditionals of the final pass:
//    the pruned conditionals are not in the analysis kernels so they are not in the executed nodes,
//    and the elimination would take them as never executed
static void
prune_inline_dfunc_definitions(ASTNode* root)
{
	free_node_vec(&inline_pruned_dfuncs);
	preloaded_replacement_root = root;
	prune_inline_dfunc_definitions_recursive(root);
}
static void
move_early_return_tails_to_else(ASTNode* node)
{
	if(node->lhs) move_early_return_tails_to_else(node->lhs);
	if(node->rhs) move_early_return_tails_to_else(node->rhs);
	if(!(node->type & NODE_BEGIN_SCOPE) || !node->lhs || !(node->lhs->type & NODE_STATEMENT_LIST_HEAD)) return;
	node_vec statements = VEC_INITIALIZER;
	flatten_statement_list(node->lhs,&statements);
	for(size_t i = 0; i+1 < statements.size; ++i)
	{
		ASTNode* if_root = if_root_without_else(statements.data[i]);
		if(!if_root || !always_returns_compound(if_root->lhs)) continue;
		ASTNode* else_compound = astnode_create(NODE_BEGIN_SCOPE,build_statement_list(statements,i+1,statements.size),NULL);
		astnode_set_prefix("{",else_compound);
		astnode_set_postfix("}",else_compound);
		ASTNode* else_keyword = astnode_create(NODE_UNKNOWN,NULL,NULL);
		astnode_set_buffer("else",else_keyword);
		astnode_set_postfix(" ",else_keyword);
		else_keyword->token = ELSE;
		if_root->rhs = astnode_create(NODE_UNKNOWN,else_keyword,else_compound);
		if_root->rhs->parent = if_root;
		ASTNode* head = build_statement_list(statements,0,i+1);
		node->lhs = head;
		head->parent = node;
		//TP: the moved statements can have early returns as well
		move_early_return_tails_to_else(else_compound);
		break;
	}
	free_node_vec(&statements);
}
const ASTNode* push_to_statement_list(ASTNode* head, ASTNode* res);
static void
collect_return_nodes(const ASTNode* node, node_vec* dst)
{
	if(node->lhs) collect_return_nodes(node->lhs,dst);
	if(node->rhs) collect_return_nodes(node->rhs,dst);
	if(is_return_node(node)) push_node(dst,node);
}
//TP: true if nothing in the function body is executed after the return: it is the last statement of its statement list
//    and that list is the function body or a branch of an if statement that is itself in tail position.
//    Needed since an inlined return is only an assignment to the result and does not leave the inlined body
static bool
inline_return_in_tail_position(const ASTNode* ret, const ASTNode* body_compound)
{
	const ASTNode* s = ret;
	while(s && s->token != STATEMENT) s = s->parent;
	while(s)
	{
		const ASTNode* head = s->parent;
		if(!head || !(head->type & NODE_STATEMENT_LIST_HEAD)) return false;
		if(head->parent && (head->parent->type & NODE_STATEMENT_LIST_HEAD)) return false;
		if(!(head->rhs == s || (!head->rhs && head->lhs == s))) return false;
		const ASTNode* scope = head->parent;
		if(scope == body_compound) return true;
		bool through_selection = false;
		//TP: the elimination of conditionals splices the body of a taken branch as a statement list wrapped in a statement
		bool only_wrappers = true;
		const ASTNode* n = scope;
		while(n && n->token != STATEMENT)
		{
			if(n->token == SELECTION_STATEMENT) through_selection = true;
			if(n->rhs || (n->type & NODE_BEGIN_SCOPE)) only_wrappers = false;
			n = n->parent;
		}
		if(!through_selection && !only_wrappers) return false;
		s = n;
	}
	return false;
}
//TP: (Field3){a,b,c}.z ---> c for the arguments of inlined functions, such that the substituted copies are small.
//    Purely syntactic, the result is the element as written.
static const ASTNode*
fold_struct_initializer_member(const ASTNode* arg)
{
	//TP: interned since combine_all_new reuses its buffer
	const char* text = intern(combine_all_new(arg));
	const size_t len = strlen(text);
	if(len < 4 || text[len-2] != '.' || text[len-1] < 'x' || text[len-1] > 'z') return arg;
	const int member = text[len-1]-'x';
	const ASTNode* init = get_node(NODE_STRUCT_INITIALIZER,arg);
	if(!init || !init->lhs) return arg;
	//TP: the text has to be exactly (Field3)<init>.c, optionally in parentheses
	const char* init_text = intern(combine_all_new(init));
	const char* forms[] = {"(Field3)%s.%c","((Field3)%s).%c"};
	bool matches = false;
	for(int i = 0; i < 2 && !matches; ++i)
		matches = text == sprintf_intern(forms[i],init_text,text[len-1]);
	if(!matches) return arg;
	node_vec elems = get_nodes_in_list(init->lhs);
	const ASTNode* res = elems.size == 3 ? elems.data[member] : arg;
	free_node_vec(&elems);
	return res;
}
ASTNode*
inline_returning_function(const ASTNode* node, int counter)
{
	ASTNode* func_node = (ASTNode*) get_node(NODE_FUNCTION_CALL,node);
	ASTNode* decl_node = (ASTNode*) get_node(NODE_DECLARATION,node);
	if(!func_node || !func_node->lhs) return NULL;
	const char* func_name = get_node_by_token(IDENTIFIER,func_node->lhs)->buffer;
	if(!func_name || !check_symbol(NODE_DFUNCTION_ID,func_name,0,INLINE_STR)) return NULL;


	const ASTNode* dfunc = get_inline_dfunc(func_name);
	if(!dfunc) return NULL;
	if(!dfunc->rhs->rhs->lhs) return NULL;
	//TP: check on the original if the function can be inlined before making a copy of it
	prune_inline_dfunc_definition((ASTNode*)dfunc);
	move_early_return_tails_to_else((ASTNode*)dfunc->rhs->rhs);
	{
		node_vec original_returns = VEC_INITIALIZER;
		collect_return_nodes(dfunc->rhs->rhs->lhs,&original_returns);
		bool inlinable = true;
		for(size_t i = 0; i < original_returns.size; ++i)
			inlinable &= inline_return_in_tail_position(original_returns.data[i],dfunc->rhs->rhs);
		if(original_returns.size > 1 || (original_returns.size == 1 && get_parent_node(NODE_BEGIN_SCOPE,original_returns.data[0]) != dfunc->rhs->rhs))
			inlinable &= decl_node && get_node_by_token(IDENTIFIER,decl_node);
		free_node_vec(&original_returns);
		//TP: inline functions are not generated as functions so a call that can not be inlined would be left undefined
		if(!inlinable) fatal("Can not inline %s in %s: all returns have to be the last statement executed in the function, "
		                     "and the result has to be assigned to a variable\n",func_name,combine_all_new(node));
	}
	//TP: only the body is copied, the head and parameters of the definition are not needed
	ASTNode* body_compound    = astnode_dup(dfunc->rhs->rhs,NULL);
	ASTNode* dfunc_statements = body_compound->lhs;

	//TP: a function with several returns (e.g. in the branches of an if) is inlined by declaring the result before the body
	//    and assigning it at the returns. Only if all returns are in tail position, otherwise the call is not inlined
	node_vec returns = VEC_INITIALIZER;
	collect_return_nodes(dfunc_statements,&returns);
	const bool single_tail_return = returns.size == 1 && returns.data[0]->parent && returns.data[0]->parent->parent
	                                && inline_return_in_tail_position(returns.data[0],body_compound)
	                                && get_parent_node(NODE_BEGIN_SCOPE,returns.data[0]) == body_compound;
	ASTNode* predeclaration = NULL;
	if(!single_tail_return)
	{
		for(size_t i = 0; i < returns.size; ++i)
			if(!inline_return_in_tail_position(returns.data[i],body_compound))
			{
				free_node_vec(&returns);
				return NULL;
			}
		const ASTNode* id = decl_node ? get_node_by_token(IDENTIFIER,decl_node) : NULL;
		if(!id || !id->buffer)
		{
			free_node_vec(&returns);
			return NULL;
		}
		const bool new_declaration = decl_node->lhs && (decl_node->lhs->lhs || decl_node->lhs->rhs);
		if(new_declaration)
		{
			const ASTNode* tspec = get_node(NODE_TSPEC,decl_node);
			const char* type = tspec && tspec->lhs ? tspec->lhs->buffer : get_expr_type((ASTNode*)func_node);
			if(!type)
			{
				free_node_vec(&returns);
				return NULL;
			}
			char* type_str = strdup(type);
			for(char* c = type_str; *c; ++c) if(*c == '&') *c = ' ';
			ASTNode* var_def = create_variable_definition(create_declaration(id->buffer,intern(type_str),NULL));
			var_def->token = VARIABLE_DECLARATION;
			predeclaration = create_basic_statement(var_def);
			free(type_str);
		}
		//TP: the lhs of an assignment is a declaration node, without a type for an assignment to an existing variable
		const ASTNode* target = create_declaration(id->buffer,NULL,NULL);
		for(size_t i = 0; i < returns.size; ++i)
			replace_node((ASTNode*)returns.data[i],create_assignment_moving(astnode_dup(target,NULL),returns.data[i]->rhs,EQ_STR));
	}
	else
		replace_return_nodes(dfunc_statements,decl_node);
	free_node_vec(&returns);

	node_vec params = VEC_INITIALIZER;
	if(func_node->rhs) params = get_nodes_in_list(func_node->rhs);
	func_params_info params_info = get_function_params_info(dfunc,func_name);
	for(size_t i = 0; i < params.size; ++i)
	{

		const char* identifier = get_node_by_token(IDENTIFIER,params_info.expr_nodes.data[i])->buffer;
		if(!strstr(identifier,"AC_INTERNAL"))
		{
			identifier = sprintf_intern("%s___AC_INTERNAL_%s_REPLACE_WITH_INLINE_COUNTER",identifier,func_name);
		}

		params.data[i] = (ASTNode*)fold_struct_initializer_member(params.data[i]);
		substitute_inline_parameter(body_compound,identifier,(ASTNode*)params.data[i]);
	}
	char* replacement = itoa(counter);
	replace_substrings(body_compound,"REPLACE_WITH_INLINE_COUNTER",replacement);
	free(replacement);
	free_node_vec(&params);
	if(predeclaration)
	{
		//TP: put the declaration of the result before the first statement of the body
		ASTNode* head = body_compound->lhs;
		while(head->lhs && (head->lhs->type & NODE_STATEMENT_LIST_HEAD)) head = head->lhs;
		ASTNode* first = head->lhs;
		ASTNode* new_head = astnode_create(NODE_STATEMENT_LIST_HEAD,predeclaration,first);
		head->lhs = new_head;
		new_head->parent = head;
	}
	return body_compound->lhs;
}
const ASTNode* get_return_node(const ASTNode* node)
{
	const ASTNode* res = NULL;
	if(node->lhs) res = get_return_node(node->lhs);
	if(is_return_node(node)) return node;
	if(!res && node->rhs) return get_return_node(node->rhs);
	return res;
}
ASTNode*
inline_non_returning_function(const ASTNode* node, int counter)
{
	ASTNode* func_node = (ASTNode*) get_node(NODE_FUNCTION_CALL,node);
	if(!func_node || !func_node->lhs) return NULL;
	const char* func_name = get_node_by_token(IDENTIFIER,func_node->lhs)->buffer;
	const ASTNode* dfunc = get_inline_dfunc(func_name);
	if(!dfunc) return NULL;
	if(!dfunc->rhs->rhs->lhs) return NULL;
	prune_inline_dfunc_definition((ASTNode*)dfunc);
	if(get_return_node(dfunc->rhs))
		fatal("Not capturing return value of inlined value not allowed\n");
	//TP: only the body is copied
	ASTNode* body_compound = astnode_dup(dfunc->rhs->rhs,NULL);
	node_vec params = VEC_INITIALIZER;
	if(func_node->rhs) params = get_nodes_in_list(func_node->rhs);
	func_params_info params_info = get_function_params_info(dfunc,func_name);
	for(size_t i = 0; i < params.size; ++i)
	{
		const char* identifier = get_node_by_token(IDENTIFIER,params_info.expr_nodes.data[i])->buffer;
		if(!strstr(identifier,"AC_INTERNAL"))
		{
			identifier = sprintf_intern("%s___AC_INTERNAL_%s_REPLACE_WITH_INLINE_COUNTER",identifier,func_name);
		}
		substitute_inline_parameter(body_compound,identifier,(ASTNode*)params.data[i]);
	}
	free_node_vec(&params);
	char* replacement = itoa(counter);
	replace_substrings(body_compound,"REPLACE_WITH_INLINE_COUNTER",replacement);
	free(replacement);
	return body_compound->lhs;
}
//TP: the subtrees made by the inlining of the current round, which are the only places where the next round can find calls to inline
static node_vec* inline_new_subtrees = NULL;
//TP: in the analysis pass only the calls that have to be inlined are inlined, the rest are called as lambdas:
//    the stencil accesses and executed conditionals are recorded when the analysis kernels are run, and the inlined copies
//    keep the node ids of the definitions, so the result is the same, but the analysis kernels are much smaller and faster to compile
static bool      inline_only_required = false;
//TP: the loops of the array assignments and binary ops (transform_array_assignments) are only text in the prefix and postfix of the assignment,
//    so the statements made by the hoisting and inlining of a call in them would end up outside of the loop, where the loop index is not declared
static bool
in_textual_array_loop(const ASTNode* node)
{
	for(const ASTNode* n = node; n && !(n->type & (NODE_STATEMENT_LIST_HEAD | NODE_FUNCTION)); n = n->parent)
		if(n->prefix && strstr(n->prefix,"AC_INTERNAL_ARRAY_LOOP_INDEX")) return true;
	return false;
}
static bool
inline_call_wanted(ASTNode* call)
{
	if(in_textual_array_loop(call)) return false;
	if(!inline_only_required) return true;
	//TP: functions returning arrays can not be called as lambdas. If the type is not known inline to be safe
	const char* type = get_expr_type(call);
	return !type || strstr(type,"*") || strstr(type,"AcArray");
}
//TP: for the inlining of what is outside of functions after the functions were inlined
static bool      inline_skip_functions = false;
bool
inline_dfuncs_recursive(ASTNode* node, int* counter)
{
	if(inline_skip_functions && (node->type & (NODE_KFUNCTION | NODE_DFUNCTION))) return false;

	bool res = false;
	if(node->type == NODE_BOUNDCONDS_DEF) return res;
	//TP: do not inline inside the definitions of inline functions: they are expanded where they are used.
	//    Expanding them also in their definitions copies the already expanded bodies into the callers,
	//    which multiplies the size of the AST at each level of nesting (gradient_tensor -> derx -> ...)
	if(node->type & NODE_DFUNCTION)
	{
		const ASTNode* id = node->lhs ? get_node_by_token(IDENTIFIER,node->lhs) : NULL;
		if(id && id->buffer && check_symbol(NODE_DFUNCTION_ID,id->buffer,0,INLINE_STR)) return res;
	}
	if(node->lhs)
		res |= inline_dfuncs_recursive(node->lhs,counter);
	if(node->rhs)
		res |= inline_dfuncs_recursive(node->rhs,counter);

	if(!(node->type & NODE_ASSIGNMENT) && node->token != NON_RETURNING_FUNC_CALL) return res;
	ASTNode* func_node = (ASTNode*) get_node(NODE_FUNCTION_CALL,node);
	if(!func_node || !func_node->lhs) return res;
	const char* func_name = get_node_by_token(IDENTIFIER,func_node)->buffer;
	if(!func_name || !check_symbol(NODE_DFUNCTION_ID,func_name,0,INLINE_STR)) return res;
	if(!inline_call_wanted(func_node)) return res;
	//TP: the result replaces the whole right-hand side, so the call has to be all of it (e.g. not x = f(a)-b, which is left as a call)
	if(node->type & NODE_ASSIGNMENT)
	{
		const ASTNode* rhs = node->rhs ? node->rhs->rhs : NULL;
		if(!rhs) return res;
		const char* call_text = intern(combine_all_new(func_node));
		if(intern(combine_all_new(rhs)) != call_text) return res;
	}
	ASTNode* res_node = node->type & NODE_ASSIGNMENT
			    ? inline_returning_function(node,*counter)
			    : inline_non_returning_function(node,*counter);
	if(!res_node) return res;
	(*counter)++;

	{
		//TP: a block comment since format_source puts a newline after each { and ; also inside comments,
		//    which breaks a // comment if the call contains a struct initializer. */ can not be in the comment
		char* call = strdup(combine_all_new(func_node));
		for(char* ch = call; *ch; ++ch) if(ch[0] == '*' && ch[1] == '/') ch[1] = ' ';
		astnode_sprintf_prefix (res_node,"/*start of inlined %s*/\n",call);
		astnode_sprintf_postfix(res_node,"/*endof inlined %s*/\n",call);
		free(call);
	}
	replace_node(node,res_node);
	if(inline_new_subtrees) push_node(inline_new_subtrees,res_node);

	return true;
}
const ASTNode* 
push_to_statement_list(ASTNode* head, ASTNode* res)
{

	if(!(head->type & NODE_STATEMENT_LIST_HEAD)) fatal("WRONG\n");
	if(!head->rhs)
	{
		head->rhs = head->lhs;
		head->type = NODE_STATEMENT_LIST_HEAD;
		ASTNode* statement = astnode_create(NODE_UNKNOWN, res, NULL);
		head->lhs=  statement;
		statement->parent = head;
	}
	else
	{
		ASTNode* new_lhs = astnode_create(NODE_STATEMENT_LIST_HEAD,head->lhs, res);
		head->lhs = new_lhs;
		new_lhs->parent = head;
	}
	return head;
}
//TP: canonalizes inline func calls to always assign their return value i.e.  var = f() e.g. h(f()) ---> var = f(); h(var);
bool
turn_inline_function_calls_to_assignments_in_statement(ASTNode* node, ASTNode* base_statement, int* counter)
{
	bool res = false;
	if(node->lhs)
		res |= turn_inline_function_calls_to_assignments_in_statement(node->lhs,base_statement,counter);
	if(node->rhs)
		res |= turn_inline_function_calls_to_assignments_in_statement(node->rhs,base_statement,counter);
	if(!(node->type & NODE_FUNCTION_CALL) || !node->lhs ) return res;
	if(node->parent->token == NON_RETURNING_FUNC_CALL) return res;
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	if(!func_name || !check_symbol(NODE_DFUNCTION_ID,func_name,0,INLINE_STR)) return res;
	if(!inline_call_wanted(node)) return res;
	const ASTNode* unary_op = get_parent_node_by_token(UNARY,node);
	const bool in_unary_op = unary_op && unary_op->rhs;
	//TP: every call which is not the whole right-hand side of its assignment is hoisted, since inlining replaces
	//    the whole right-hand side by the result. Binary expressions are NODE_BINARY_EXPRESSION nodes, no node has the BINARY token
	bool whole_rhs = false;
	{
		const ASTNode* assignment = get_parent_node(NODE_ASSIGNMENT,node);
		const ASTNode* rhs = assignment && assignment->rhs ? assignment->rhs->rhs : NULL;
		if(rhs)
		{
			const char* call_text = intern(combine_all_new(node));
			whole_rhs = intern(combine_all_new(rhs)) == call_text;
		}
	}
	if(whole_rhs && !(in_unary_op || get_parent_node(NODE_FUNCTION_CALL,node) || get_parent_node(NODE_BINARY_EXPRESSION,node) || get_parent_node_by_token(CAST,node))) return res;
	char* inline_var_name;
	my_asprintf(&inline_var_name,"inlined_var_return_value_%d",*counter);
	const char* type = get_expr_type(node) ? sprintf_intern("%s%s",
			get_expr_type(node), should_be_reference(node) ? "&" : "")
		: NULL;
	ASTNode* decl  = create_declaration(inline_var_name,type,CONST_STR);
	//TP: the call is moved into the assignment, not copied
	replace_node(node,create_primary_expression(inline_var_name));
	ASTNode* node_res = create_assignment_moving(decl,node,"=");
	ASTNode* head = (ASTNode*)get_parent_node_inclusive(NODE_STATEMENT_LIST_HEAD,base_statement);
	//if(!head) fatal("NO HEAD!: %s\n",combine_all_new(node));
	push_to_statement_list(head,node_res);
	(*counter)++;
	free(inline_var_name);
	return true;
}
bool
turn_inline_function_calls_to_assignments(ASTNode* node, int* counter)
{
	bool res = false;
	if(inline_skip_functions && (node->type & (NODE_KFUNCTION | NODE_DFUNCTION))) return res;
	//TP: same as in inline_dfuncs_recursive: the definitions of inline functions are left as they are since they are copied to the call sites,
	//    where the calls in the copies are hoisted with names unique to the copy
	if(node->type & NODE_DFUNCTION)
	{
		const ASTNode* id = node->lhs ? get_node_by_token(IDENTIFIER,node->lhs) : NULL;
		if(id && id->buffer && check_symbol(NODE_DFUNCTION_ID,id->buffer,0,INLINE_STR)) return res;
	}
	if(node->lhs)
		res |= turn_inline_function_calls_to_assignments(node->lhs,counter);
	if(node->rhs)
		res |= turn_inline_function_calls_to_assignments(node->rhs,counter);

	if(node->token != STATEMENT)
		return res;
	//ASTNode* head = (ASTNode*)get_parent_node_inclusive(NODE_STATEMENT_LIST_HEAD,node);
	//if(!head) fatal("NO HEAD!: %s\n",combine_all_new(node));
	//TP: statements can be empty after the elimination of conditionals before inlining
	if(!node->lhs || node->lhs->token != BASIC_STATEMENT) return res;
	res |= turn_inline_function_calls_to_assignments_in_statement(node,node,counter);
	return res;
}
static void
normalize_inline_dfunc_returns(ASTNode* node)
{
	if(node->type & NODE_DFUNCTION)
	{
		const ASTNode* id = node->lhs ? get_node_by_token(IDENTIFIER,node->lhs) : NULL;
		if(id && id->buffer && check_symbol(NODE_DFUNCTION_ID,id->buffer,0,INLINE_STR) && node->rhs && node->rhs->rhs)
			move_early_return_tails_to_else(node->rhs->rhs);
		return;
	}
	if(node->lhs) normalize_inline_dfunc_returns(node->lhs);
	if(node->rhs) normalize_inline_dfunc_returns(node->rhs);
}
//TP: inlines function by function with counters starting from zero for each function: the names only have to be unique in a function,
//    and this way the ___optimized_N variants of a kernel that are the same after the elimination of conditionals are also textually the same,
//    which dedup_optimized_kernels needs. Also each round only traverses the functions that still have calls to inline.
static void
inline_dfuncs_per_function(ASTNode* node)
{
	if(node->type & (NODE_KFUNCTION | NODE_DFUNCTION))
	{
		//TP: the hoisting handles all calls of a statement in one go, so after a round the only calls left to hoist and inline
		//    are in the copies inlined in that round: the next round only traverses those
		int var_counter = 0;
		int counter = 0;
		node_vec work = VEC_INITIALIZER;
		push_node(&work,node);
		while(work.size)
		{
			node_vec next = VEC_INITIALIZER;
			for(size_t i = 0; i < work.size; ++i) turn_inline_function_calls_to_assignments((ASTNode*)work.data[i],&var_counter);
			inline_new_subtrees = &next;
			for(size_t i = 0; i < work.size; ++i) inline_dfuncs_recursive((ASTNode*)work.data[i],&counter);
			inline_new_subtrees = NULL;
			free_node_vec(&work);
			work = next;
		}
		return;
	}
	if(node->lhs) inline_dfuncs_per_function(node->lhs);
	if(node->rhs) inline_dfuncs_per_function(node->rhs);
}
void
inline_dfuncs(ASTNode* node)
{
  traverse(node,NODE_NO_OUT,NULL);
  //TP: the constant evaluation of the pruning of inline functions looks up the values of constants from the tree
  preloaded_replacement_root = node;
  reset_inline_dfunc_map(node);
  normalize_inline_dfunc_returns(node);
  inline_dfuncs_per_function(node);
  //TP: anything outside of functions, with counters that do not clash with the ones used in the functions
  inline_skip_functions = true;
  bool inlined_something = true;
  int var_counter = 1 << 24;
  int counter = 1 << 24;
  while(inlined_something)
  {
  	inlined_something  = turn_inline_function_calls_to_assignments(node,&var_counter);
  	inlined_something |= inline_dfuncs_recursive(node, &counter);
  }
  inline_skip_functions = false;

}
void
transform_arrays_to_std_arrays_in_func(ASTNode* node)
{
        TRAVERSE_PREAMBLE(transform_arrays_to_std_arrays_in_func)
	if(!(node->type & NODE_DECLARATION)) return;
        if(!node->rhs) return;
        if(!node->rhs->lhs) return;
        if(!node->rhs->lhs->rhs) return;
        const ASTNode* tspec = get_node(NODE_TSPEC,node->lhs);
        if(!tspec) return;
        const ASTNode* access_start = get_node(NODE_ARRAY_ACCESS,node);
	if(!access_start) return;

        node_vec dims = get_array_accesses(access_start);
	const ASTNode* num = dims.size == 1 ? get_node_by_token(NUMBER,dims.data[0]) : NULL;
        //TP: at least some CUDA compilers do not allow zero-sized objects in device code so have to pad the array length
        astnode_sprintf(tspec->lhs,"AcArray<%s",tspec->lhs->buffer);
        if(dims.size == 1 && num && num->buffer == ZERO_STR)
        {
                astnode_sprintf(tspec->lhs,"%s,(1)>",tspec->lhs->buffer);
        }
	else
	{
	  for(size_t dim = 0; dim < dims.size; ++dim)
	  {
		  astnode_sprintf(tspec->lhs,"%s,%s",tspec->lhs->buffer,combine_all_new(dims.data[dim]));
	  }
	  astnode_sprintf(tspec->lhs,"%s>",tspec->lhs->buffer);
	}
        free_node_vec(&dims);
        //TP: strip every dimension from the declarator, not only the outermost one.
        //    All sizes are now emitted by output_specifier from the AcArray type.
        ASTNode* acc = node->rhs->lhs;
        acc->infix   = NULL;
        acc->postfix = NULL;
        acc->rhs     = NULL;
        acc = acc->lhs;
        while(acc && (acc->type & NODE_ARRAY_ACCESS))
        {
                acc->infix   = NULL;
                acc->postfix = NULL;
                acc->rhs     = NULL;
                acc = acc->lhs;
        }
        //remove unneeded braces if assignment
        if(node->parent->type & NODE_ASSIGNMENT && node->parent->rhs)
                node->parent->rhs->prefix = NULL;
}

void
transform_arrays_to_std_arrays(ASTNode* node)
{
        if(node->type & NODE_GLOBAL_DECLARATION) return;
	if(node->type & NODE_FUNCTION)
	{
		transform_arrays_to_std_arrays_in_func(node);
	}
	else
	{
		TRAVERSE_PREAMBLE(transform_arrays_to_std_arrays);
	}
}
void
gen_kernel_combinatorial_optimizations_and_input(ASTNode* root, const bool optimize_input_params)
{
  combinatorial_params_info info = get_combinatorial_params_info(root);
  if(optimize_input_params)
  {
	gen_optimized_kernel_decls(root,info.params,info.kernels_with_input_params,info.kernel_combinatorial_params, get_tail_node(root));
  }
  free_combinatorial_params_info(&info);
}
bool
primary_expr_is_val(const ASTNode* node, const char* val)
{
	if(get_node(NODE_BINARY | NODE_TERNARY | NODE_FUNCTION_CALL,node)) return false;
	if(get_node_by_token(UNARY_OP,node)) return false;
	const ASTNode* primary_expr = get_node(NODE_PRIMARY_EXPRESSION,node);
	if(!primary_expr) return false;
	const ASTNode* identifier = get_node_by_token(IDENTIFIER,primary_expr);
	if(!identifier) return false;
	return identifier->buffer == val;
}
bool
primary_expr_is_false(const ASTNode* node)
{
	return primary_expr_is_val(node,FALSE_STR);
}

bool
primary_expr_is_true(const ASTNode* node)
{
	return primary_expr_is_val(node,TRUE_STR);
}
void
eval_ands(ASTNode* node)
{
	if(node->lhs && primary_expr_is_false(node->lhs))
	{
		replace_node(node,create_primary_expression(FALSE_STR));
		return;
	}
	if(node->rhs && node->rhs->rhs && primary_expr_is_false(node->rhs->rhs))
	{
		replace_node(node,create_primary_expression(FALSE_STR));
		return;
	}
}
void
eval_int_comparisons(ASTNode* node, const ASTNode* root, const char* op)
{
	(void)root;
	if(!node->lhs->lhs) return;
	if(!node->lhs->lhs->lhs) return;
	if(!node->lhs->lhs->lhs->lhs) return;
	if(!(node->lhs->lhs->lhs->lhs->type & NODE_PRIMARY_EXPRESSION)) return;
	ASTNode* primary_expr = node->lhs->lhs->lhs->lhs;
	if(primary_expr->lhs->token != NUMBER) return;
	if(get_expr_type(primary_expr) == REAL_STR) return;
	if(!node->rhs->rhs->lhs) return;
	if(!node->rhs->rhs->lhs->lhs) return;
	if(!node->rhs->rhs->lhs->lhs->lhs) return;
	if(!(node->rhs->rhs->lhs->lhs->lhs->type & NODE_PRIMARY_EXPRESSION)) return;
	if(node->rhs->rhs->lhs->lhs->lhs->lhs->token != NUMBER) return;
	const char* number = node->rhs->rhs->lhs->lhs->lhs->lhs->buffer;
	const char* lhs_number = primary_expr->lhs->buffer;
	double lhs_int = atoi(lhs_number);
	double rhs_int = atoi(number);
	const bool success = 
			op == NEQ_STR      ? lhs_int != rhs_int :
			op == LESS_STR     ? lhs_int <  rhs_int :
			op == GREATER_STR  ? lhs_int >  rhs_int : 
			op == EQUAL_STR    ? lhs_int == rhs_int : 
			false;

	replace_node(node,create_primary_expression(success ? "true" : "false"));
}
void
eval_real_comparisons(ASTNode* node, const ASTNode* root, const char* op)
{
	(void)root;
	if(!node->lhs->lhs) return;
	if(!node->lhs->lhs->lhs) return;
	if(!node->lhs->lhs->lhs->lhs) return;
	if(!(node->lhs->lhs->lhs->lhs->type & NODE_PRIMARY_EXPRESSION)) return;
	ASTNode* primary_expr = node->lhs->lhs->lhs->lhs;
	if(primary_expr->lhs->token != IDENTIFIER) return;
	if(get_expr_type(primary_expr) != REAL_STR) return;
	if(!check_symbol(NODE_VARIABLE_ID,primary_expr->lhs->buffer,REAL_STR,CONST_STR)) return;
	if(!node->rhs->rhs->lhs) return;
	if(!node->rhs->rhs->lhs->lhs) return;
	if(!node->rhs->rhs->lhs->lhs->lhs) return;
	if(!(node->rhs->rhs->lhs->lhs->lhs->type & NODE_PRIMARY_EXPRESSION)) return;
	if(node->rhs->rhs->lhs->lhs->lhs->lhs->token != REALNUMBER) return;
	const char* real_number = node->rhs->rhs->lhs->lhs->lhs->lhs->buffer;
	const char* lhs_number = combine_all_new(get_var_val(primary_expr->lhs->buffer,root));
	double lhs_real = atof(lhs_number);
	double rhs_real = atof(real_number);
	const bool success = 
			op == NEQ_STR      ? lhs_real != rhs_real :
			op == LESS_STR     ? lhs_real <  rhs_real :
			op == GREATER_STR  ? lhs_real >  rhs_real : 
			op == EQUAL_STR    ? lhs_real == rhs_real : 
			false;

	replace_node(node,create_primary_expression(success ? "true" : "false"));
}
void
eval_comparisons(ASTNode* node, const ASTNode* root, const char* op)
{
	eval_int_comparisons(node,root,op);
	eval_real_comparisons(node,root,op);
}
void
eval_conditionals_in_func(ASTNode* node, const ASTNode* root)
{
	TRAVERSE_PREAMBLE_PARAMS(eval_conditionals_in_func,root);
	if(node->token == IDENTIFIER && node->buffer && !get_parent_node(NODE_DECLARATION,node))
	{
		if(node->buffer != FALSE_STR && node->buffer != TRUE_STR)
		{
			const char* id = node->buffer;
			if(check_symbol_string(NODE_VARIABLE_ID,id,BOOL_STR,CONST_STR))
			{
				const ASTNode* val = get_var_val(id,root);
				if(val && (primary_expr_is_false(val) || primary_expr_is_true(val)))
				{
					replace_node(node,
						astnode_dup(val,NULL)
						);
					return;
				}
			}
		}
	}
	if(!node_is_binary_expr(node)) return;
	const ASTNode* op_node = get_node_by_token(BINARY_OP,node->rhs->lhs);
	if(!op_node) return;
	const char* op = op_node->buffer;
	if(!op) return;
	if(op == NEQ_STR || op == LESS_STR ||op == GREATER_STR || op == EQUAL_STR) eval_comparisons(node,root,op);
	if(op == AND_STR) eval_ands(node);
}
void
eval_conditionals(ASTNode* node, const ASTNode* root)
{
	if(node->type & NODE_GLOBAL_DECLARATION) return;
	if(node->type & NODE_FUNCTION)
	{
		eval_conditionals_in_func(node,root);
	}
	else
	{
		TRAVERSE_PREAMBLE_PARAMS(eval_conditionals,root);
	}
}
void
get_primary_expression_and_func_call_types_recursive(const ASTNode* node, string_vec* res)
{
	if(node->lhs)
		get_primary_expression_and_func_call_types_recursive(node->lhs,res);
	if(node->rhs)
		get_primary_expression_and_func_call_types_recursive(node->rhs,res);
	if(!(node->type == NODE_PRIMARY_EXPRESSION))
		return;
	if(node->expr_type) push(res,node->expr_type);
}
string_vec
get_primary_expression_and_func_call_types(const ASTNode* node)
{
	string_vec res = VEC_INITIALIZER; 
	get_primary_expression_and_func_call_types_recursive(node,&res);
	return res;
}

void
set_identifiers_constexpr(ASTNode* node, const string_vec identifiers)
{
	if(!node)
		return;
	if(node->lhs)
		set_identifiers_constexpr(node->lhs,identifiers);
	if(node->rhs)
		set_identifiers_constexpr(node->rhs,identifiers);
	if(node->token != IDENTIFIER)
		return;
	if(!node->buffer)
		return;
	if(!str_vec_contains(identifiers,node->buffer))
		return;
	node->is_constexpr |= true;
}
void
add_assignment(struct hashmap_s* assignments, const char* lhs)
{
	  int* cached_val = (int*)hashmap_get(assignments,lhs,strlen(lhs));
	  if(cached_val == NULL)
	  {
		  int* res_ptr = (int*)malloc(sizeof(int));
		  *res_ptr = 1;
		  hashmap_put(assignments,lhs,strlen(lhs),(void*)res_ptr);
	  }
	  else
	  {
		  *cached_val = *cached_val + 1;
	  }
}

void
count_num_of_assignments(const ASTNode* node, struct hashmap_s* assignments)
{
	if(node->lhs)
		count_num_of_assignments(node->lhs,assignments);
	if(node->rhs)
		count_num_of_assignments(node->rhs,assignments);
	if(node->type == NODE_ASSIGNMENT && node->rhs)
	{
	  const ASTNode* identifier = get_node_by_token(IDENTIFIER,node->lhs);
	  if(!identifier) return;
	  const char* lhs = identifier->buffer;
	  const ASTNode* struct_expr = get_node(NODE_STRUCT_EXPRESSION,node->lhs);
	  if(struct_expr)
	  {
		  lhs = intern(combine_all_new(struct_expr));
		  const ASTNode* base = struct_expr;
		  while(base->lhs && base->type == NODE_STRUCT_EXPRESSION) base = base->lhs;
		  const char* base_identifier = get_node_by_token(IDENTIFIER,base)->buffer;
	  	  add_assignment(assignments,base_identifier);
	  }
	  add_assignment(assignments,lhs);
	}

}
bool
inside_conditional_scope(const ASTNode* node)
{
                const ASTNode* begin_scope = get_parent_node(NODE_BEGIN_SCOPE,node);
		while(!(begin_scope->parent->parent->type & NODE_FUNCTION))
		{
			//Else node	
			if(begin_scope->parent->parent->lhs && begin_scope->parent->parent->lhs->token == ELSE) return true;
			//If and Elif node
			if(begin_scope->parent->parent->type & NODE_IF) return true;
                	begin_scope = get_parent_node(NODE_BEGIN_SCOPE,begin_scope);
		}
		return false;
}
//TP: an elif is reached only if all previous conditions in its chain were false.
//    If some of them are not constexpr the elif might have not been reached during the analysis even though it can be taken,
//    so it can be considered known only if all previous conditions are constexpr
static bool
previous_conditions_are_constexpr(const ASTNode* node)
{
	while(get_node_by_token(ELIF,node->parent->lhs))
	{
		//TP: if_statement <- if_root <- elif_statement <- elif's if_statement
		const ASTNode* prev = node->parent->parent->parent;
		if(!(prev->type & NODE_IF)) return false;
		if(!all_identifiers_are_constexpr(prev->lhs)) return false;
		node = prev;
	}
	return true;
}
typedef struct
{
	bool in_array_access;
	ASTNode* func_base;
} gen_constexpr_params;
//TP: counts the functions found to return constexpr values: the only way the constexpr info of one function affects others
static size_t num_constexpr_dfunc_events = 0;

bool
gen_constexpr_in_func(ASTNode* node, const bool gen_mem_accesses, const struct hashmap_s* assignments, gen_constexpr_params params, string_vec* vars_to_constexpr)
{
	bool res = false;
	params.in_array_access |= (node->type & NODE_ARRAY_ACCESS);
	if(node->type & NODE_FUNCTION) params.func_base = node;
	if(node->lhs)
		res |= gen_constexpr_in_func(node->lhs,gen_mem_accesses,assignments,params,vars_to_constexpr);
	if(node->rhs)
		res |= gen_constexpr_in_func(node->rhs,gen_mem_accesses,assignments,params,vars_to_constexpr);
	if(node->is_constexpr) return res;
	if(node->token == IDENTIFIER && node->buffer)
	{
		node->is_constexpr |= check_symbol(NODE_ANY,node->buffer,0,CONST_STR);
		//if array access that means we are accessing the vtxbuffer which obviously is not constexpr
 		if(!params.in_array_access)
			node->is_constexpr |= check_symbol(NODE_VARIABLE_ID,node->buffer,FIELD_STR,0);
		node->is_constexpr |= check_symbol(NODE_DFUNCTION_ID,node->buffer,FIELD_STR,CONSTEXPR_STR);
		if(node->postfix == intern("[AC_INTERNAL_ARRAY_LOOP_INDEX]"))
		{
			node->is_constexpr = false;
		}
		//TP: this means we are writing to an input ptr
		if(
			strstr(node->buffer,"AC_INTERNAL")
			&& strstr(node->buffer,"array_here")
		  )
		{
			node->is_constexpr = false;
		}
		res |= node->is_constexpr;
	}

	if(node->type & NODE_IF && primary_expr_is_false(node->lhs))
	{
		node->is_constexpr = true;
		res = true;
	}
	if(node->type & NODE_IF && all_identifiers_are_constexpr(node->lhs))
	{
		//TP: we only consider conditionals that are not inside other conditionals
		if(!inside_conditional_scope(node) && previous_conditions_are_constexpr(node))
		{
			node->is_constexpr = true;
			res = true;
		}
	}
	//TP: below sets the constexpr value of lhs the same as rhs for: lhs = rhs
	//TP: we restrict to the case that lhs is assigned only once in the function since full generality becomes too hard 
	//TP: However we get sufficiently far with this approach since we turn many easy cases to SSA form which this check covers
	if((node->type & NODE_ASSIGNMENT) && node->rhs)
	{
	  bool is_constexpr = all_identifiers_are_constexpr(node->rhs);
	  ASTNode* lhs_identifier = get_node_by_token(IDENTIFIER,node->lhs);
	  if(lhs_identifier)
	  {
	  	const char* lhs = lhs_identifier->buffer;
	  	const ASTNode* struct_expr = get_node(NODE_STRUCT_EXPRESSION,node->lhs);
	  	if(struct_expr)
	  	{
	  	        lhs = intern(combine_all_new(struct_expr));
	  		  lhs_identifier = get_node_by_token(IDENTIFIER,struct_expr->lhs);
	  	}
	  	const int* n_assignments = hashmap_get(assignments,lhs,strlen(lhs));
	  	if(n_assignments != NULL && *n_assignments > 1)
	  	{
	  	        lhs_identifier->is_constexpr = false;
	  	        return res;
	  	}
	  	if(lhs_identifier->is_constexpr == is_constexpr)
	  	        return res;
	  	res |= is_constexpr;
	  	node->is_constexpr |= is_constexpr;
	  	lhs_identifier->is_constexpr |= is_constexpr;
	  	if(is_constexpr) 
	  	{
	  	        if(!str_vec_contains(*vars_to_constexpr,lhs_identifier->buffer))
	  	        {
	  	      	  push(vars_to_constexpr,lhs_identifier->buffer);
	  	        }
	  	}
	  	if(is_constexpr && get_node(NODE_TSPEC,node->lhs))
	  	{
	  	        ASTNode* tspec = (ASTNode*) get_node(NODE_TSPEC,node->lhs);
			if(tspec->lhs->buffer == HALF_STR)
			{
	  	        	astnode_sprintf(tspec->lhs," const %s",tspec->lhs->buffer);
			}
			else
			{
				//TP: a constexpr reference can not bind to a temporary (e.g. the reference the inliner declares for a return value
				//    that turned out to be constant): a constexpr value is what is wanted anyways
				const char* type = tspec->lhs->buffer;
				const size_t len = strlen(type);
				if(len && type[len-1] == '&')
	  	        		astnode_sprintf(tspec->lhs," constexpr %.*s",(int)(len-1),type);
				else
	  	        		astnode_sprintf(tspec->lhs," constexpr %s",type);
			}
	  	}
	  }
	}
	if(is_return_node(node))
	{
		if(all_identifiers_are_constexpr(node->rhs))
		{
			const ASTNode* dfunc_start = get_parent_node(NODE_DFUNCTION,node);
			const char* func_name = get_node(NODE_DFUNCTION_ID,dfunc_start)->buffer;
			Symbol* func_sym = (Symbol*)get_symbol(NODE_DFUNCTION_ID,func_name,NULL);
			if(func_sym)
			{
				push(&func_sym->tqualifiers,CONSTEXPR_STR);
				++num_constexpr_dfunc_events;
				node->is_constexpr = true;
				res |= node->is_constexpr;
			}
		}
	}
	return res;
}
static void
get_constexpr_info_funcs(ASTNode* node, node_vec* dst)
{
	if(node->type & NODE_GLOBAL) return;
	if(node->type & NODE_FUNCTION)
	{
		push_node(dst,node);
		return;
	}
	if(node->lhs) get_constexpr_info_funcs(node->lhs,dst);
	if(node->rhs) get_constexpr_info_funcs(node->rhs,dst);
}

void
gen_constexpr_info(ASTNode* root, const bool gen_mem_accesses)
{
	//TP: same as calling gen_constexpr_info_base until nothing changes but the functions and their assignment counts
	//    are collected only once, since the iterations only change the constexpr info and not the assignments
	node_vec funcs = VEC_INITIALIZER;
	get_constexpr_info_funcs(root,&funcs);
	struct hashmap_s* assignments = (struct hashmap_s*)malloc(sizeof(struct hashmap_s)*(funcs.size+1));
	for(size_t i = 0; i < funcs.size; ++i)
	{
  		const unsigned initial_size = 2000;
  		hashmap_create(initial_size, &assignments[i]);
		count_num_of_assignments(funcs.data[i],&assignments[i]);
	}
	//TP: a function has to be processed again only if it changed in the previous round, or if some function was found to return
	//    a constexpr value (which can make calls to it constexpr in any function): gives the same fixpoint as processing all every round
	bool* changed = malloc(sizeof(bool)*(funcs.size+1));
	for(size_t i = 0; i < funcs.size; ++i) changed[i] = true;
	bool has_changed = true;
	bool global_change = true;
	while(has_changed) 
	{
		has_changed = false;
		const size_t events_before = num_constexpr_dfunc_events;
		for(size_t i = 0; i < funcs.size; ++i)
		{
			if(!changed[i] && !global_change) continue;
			ASTNode* func = (ASTNode*)funcs.data[i];
			string_vec tmp = VEC_INITIALIZER;
			changed[i] = gen_constexpr_in_func(func,gen_mem_accesses,&assignments[i],(gen_constexpr_params){false,NULL},&tmp);
			has_changed |= changed[i];
			//TP: nothing to do if no new constexpr variables, skips walking the whole function
			if(tmp.size) set_identifiers_constexpr(func,tmp);
			free_str_vec(&tmp);
		}
		global_change = num_constexpr_dfunc_events != events_before;
	}
	free(changed);
	for(size_t i = 0; i < funcs.size; ++i)
  		hashmap_destroy(&assignments[i]);
	free(assignments);
	free_node_vec(&funcs);
}

bool
gen_declared_type_info(ASTNode* node)
{
	bool res = false;
	if(node->type & NODE_GLOBAL)
		return res;
	if(node->lhs)
		res |= gen_declared_type_info(node->lhs);
	if(node->rhs)
		res |= gen_declared_type_info(node->rhs);
	if(node->expr_type) return res;
	if(is_return_node(node))
		return res;
	if(node->type & NODE_DECLARATION && get_node(NODE_TSPEC,node))
		get_expr_type(node);
	res |=  node -> expr_type != NULL;
	return res;
}
//TP: all_typed returns whether all primary expressions and function calls in the subtree had a type at the end of processing it.
//    Types are not removed during the pass so a subtree that was fully typed stays fully typed,
//    which avoids rechecking the whole subtree for every expression node (quadratic in the depth of the tree).
//    If the subtree was not fully typed it is rechecked since processing the rest of the tree can give types to it.
static bool
gen_local_type_info_base(ASTNode* node, bool* all_typed)
{
	bool res = false;
	if(node->type & NODE_GLOBAL)
	{
		*all_typed = all_primary_expressions_and_func_calls_have_type(node);
		return res;
	}
	bool lhs_typed = true;
	bool rhs_typed = true;
	if(node->lhs)
		res |= gen_local_type_info_base(node->lhs,&lhs_typed);
	if(node->rhs)
		res |= gen_local_type_info_base(node->rhs,&rhs_typed);
	if(node->expr_type)
	{
		*all_typed = lhs_typed && rhs_typed;
		return res;
	}
	if(is_return_node(node))
	{
		const char* expr_type = get_expr_type(node->rhs);
		if(expr_type)
		{
			node->expr_type = expr_type;
			ASTNode* dfunc_start = (ASTNode*) get_parent_node(NODE_DFUNCTION,node);
			if(!dfunc_start)
			{
				ASTNode* kernel_start = (ASTNode*) get_parent_node(NODE_FUNCTION,node);
				if(kernel_start)
				{
					fatal("Can not have return statements inside Kernels; In %s: %s\n",get_node_by_token(IDENTIFIER,kernel_start)->buffer,combine_all_new(node));
				}
			}
			dfunc_start -> expr_type = expr_type;
		}
	}
	if(node->type & (NODE_PRIMARY_EXPRESSION | NODE_FUNCTION_CALL) ||
		(node->type & NODE_DECLARATION && get_node(NODE_TSPEC,node)) ||
		(node->type & NODE_EXPRESSION && primary_expression_or_func_call_has_type(node)
		 && (lhs_typed || all_primary_expressions_and_func_calls_have_type(node->lhs))
		 && (rhs_typed || all_primary_expressions_and_func_calls_have_type(node->rhs))) ||
		(node->type & NODE_ASSIGNMENT && node->rhs && get_parent_node(NODE_FUNCTION,node) &&  !get_node(NODE_MEMBER_ID,node->lhs))
		|| (node->token == IN_RANGE)
		|| (node->token == CAST)
	)
		get_expr_type(node);
	res |=  node -> expr_type != NULL;
	*all_typed = lhs_typed && rhs_typed && primary_expression_or_func_call_has_type(node);
	return res;
}
bool
gen_local_type_info(ASTNode* node)
{
	bool all_typed;
	return gen_local_type_info_base(node,&all_typed);
}
bool
flow_type_info_in_func(ASTNode* node, struct hashmap_s* types, const struct hashmap_s* func_return_types, const char* in_func_name, const char** ptr_table, int* index)
{
	if(node == NULL) return false;
	bool res = false;
	res |= flow_type_info_in_func(node->lhs,types,func_return_types,in_func_name,ptr_table,index);
	if(node->type & NODE_DECLARATION)
	{
		if(node->expr_type)
		{
			const char* var_name = get_node_by_token(IDENTIFIER,node)->buffer;
			const char* type = hashmap_get(types, &var_name, sizeof(var_name));
			if(!type)
			{

				ptr_table[*index] = var_name;
				hashmap_put(types,&ptr_table[*index],sizeof(var_name),(void*)node->expr_type);
				(*index)++;
			}
			else
			{
				if(node->expr_type != type)
				{
					/**
					printf("WRONG DOES NOT MATCH\n");
					printf("%s %s\n",node->expr_type,type);
					printf("VAR: %s\n",var_name);
					printf("In: %s\n",in_func_name);
					exit(EXIT_FAILURE);
					**/
				}
			}
		}
	}
	else if(node->type == NODE_PRIMARY_EXPRESSION && !node->expr_type)
	{
		ASTNode* identifier = (ASTNode*)get_node_by_token(IDENTIFIER,node);
		if(identifier)
		{
			const char* type = hashmap_get(types, &identifier->buffer, sizeof(identifier->buffer));
			if(type)
			{
				res = true;
				node->expr_type = type;
				identifier->expr_type = type;
			}
		}
	}
	else if(node->type == NODE_ASSIGNMENT && !node->expr_type)
	{

		const int n_lhs = count_num_of_nodes_in_list(node->lhs->rhs);
		if(n_lhs == 1)
		{
			ASTNode* decl = (ASTNode*)get_node(NODE_DECLARATION,node->lhs);
			const char* var_name = get_node_by_token(IDENTIFIER,decl)->buffer;
			const char* type = hashmap_get(types, &var_name, sizeof(var_name));
			if(type)
			{
				node->expr_type = type;
			}
		}
	}
	else if(node->type & NODE_FUNCTION_CALL && !node->expr_type)
	{
		const char* func_name = get_node_by_token(IDENTIFIER,node)->buffer;
		const char* type = hashmap_get(func_return_types,&func_name,sizeof(func_name));
		if(type) 
		{
			node->expr_type = type;
		}
	}
	res |= flow_type_info_in_func(node->rhs,types,func_return_types,in_func_name,ptr_table,index);
	return res;
}
bool
flow_type_info_base(ASTNode* node, const struct hashmap_s func_return_types, const char** ptr_table, int index)
{
	if(node == NULL) return false;
	bool res = false;
        if(node->type & NODE_GLOBAL_DECLARATION) return res;
	if(node->type & NODE_FUNCTION)
	{
		//Created for every function on every call so start small, the hashmap grows if a function has more variables
  		const unsigned initial_size = 64;
		struct hashmap_s types;
  		hashmap_create(initial_size, &types);
		int new_index = index;
		const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
		res |= flow_type_info_in_func(node,&types,&func_return_types,func_name,ptr_table,&new_index);
  		hashmap_destroy(&types);
	}
	else
	{
		res |= flow_type_info_base(node->lhs,func_return_types,ptr_table,index);
		res |= flow_type_info_base(node->rhs,func_return_types,ptr_table,index);
	}
	return res;
}
void
gather_dfunc_return_types(ASTNode* node, struct hashmap_s* func_return_types, const char** ptr_table, int* index)
{
	if(node->type & NODE_FUNCTION)
	{
		if(node->type & NODE_DFUNCTION)
		{
			if(node->expr_type == NULL) return;
			const char* name = get_node_by_token(IDENTIFIER,node)->buffer;
			if(hashmap_get(func_return_types, &name, sizeof(name))) return;
			ptr_table[*index] = name;
			hashmap_put(func_return_types,&ptr_table[*index],sizeof(name),(void*)node->expr_type);
			(*index)++;
		}
		return;
	}
	TRAVERSE_PREAMBLE_PARAMS(gather_dfunc_return_types,func_return_types,ptr_table,index);
}

bool
flow_type_info(ASTNode* node)
{
	struct hashmap_s func_return_types;
  	const unsigned initial_size = 2000;
  	hashmap_create(initial_size, &func_return_types);
	static const char* ptr_table[20000];
	int index = 0;
	gather_dfunc_return_types(node,&func_return_types,ptr_table,&index);
	const bool res = flow_type_info_base(node,func_return_types,ptr_table,index);
	hashmap_destroy(&func_return_types);
	return res;
}

static ASTNode* 
create_func_call(const char* func_name, const node_vec params)
{

	ASTNode* postfix_expression = astnode_create(NODE_UNKNOWN,
			     create_primary_expression(func_name),
			     NULL);
	ASTNode* expression_list = build_list_node(params,",");
	//ASTNode* expression_list = astnode_create(NODE_UNKNOWN,astnode_dup(param,NULL), NULL);
	ASTNode* func_call = astnode_create(NODE_FUNCTION_CALL,postfix_expression,expression_list);
	astnode_set_infix("(",func_call); 
	astnode_set_postfix(")",func_call); 
	return func_call;
}

static ASTNode* 
create_func_call_expr_variadic(const char* func_name, const node_vec params)
{
	ASTNode* func_call = create_func_call(func_name,params);
	ASTNode* unary_expression   = astnode_create(NODE_EXPRESSION,func_call,NULL);
	ASTNode* expression         = astnode_create(NODE_EXPRESSION,unary_expression,NULL);
	return expression;
}
static ASTNode* 
create_func_call_expr(const char* func_name, const ASTNode* param)
{
	node_vec params = VEC_INITIALIZER;
	push_node(&params,param);
	ASTNode* func_call = create_func_call(func_name,params);
	free_node_vec(&params);
	ASTNode* unary_expression   = astnode_create(NODE_EXPRESSION,func_call,NULL);
	ASTNode* expression         = astnode_create(NODE_EXPRESSION,unary_expression,NULL);
	return expression;
}

bool
func_params_conversion(ASTNode* node, const ASTNode* root)
{
	bool res = false;
	if(node->lhs)
		res |= func_params_conversion(node->lhs,root);
	if(node->rhs)
		res |= func_params_conversion(node->rhs,root);
	if(!(node->type & NODE_FUNCTION_CALL)) return res;
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	if(!check_symbol(NODE_FUNCTION_ID,func_name,0,0)) return res;
	if(str_vec_contains(duplicate_dfuncs.names,func_name)) return res;
	const Symbol* sym = get_symbol(NODE_FUNCTION_ID, func_name, NULL);
	if(!sym) return res;
        if(sym->tspecifier == STENCIL_STR) return res;
	const bool is_intrinsic = str_vec_contains(sym->tqualifiers,INTRINSIC_STR);
	if(!is_intrinsic && !(sym->type & NODE_DFUNCTION_ID)) return res;
	if(is_intrinsic && func_name != intern("min") && func_name != intern("max")) return res;

	func_params_info call_info = get_func_call_params_info(node);
	if(call_info.types.size == 0) return res;
	func_params_info params_info = get_function_params_info(root,func_name);
	if(!is_intrinsic && params_info.types.size != call_info.types.size)
		fatal("number of parameters does not match, expected %zu but got %zu in %s\n",params_info.types.size, call_info.types.size, combine_all_new(node));
	for(size_t i = 0; i < call_info.types.size; ++i)
	{
		if(!call_info.types.data[i]) continue;
		if(!is_intrinsic && !params_info.types.data[i]) continue;
		const char* param_expr = intern(combine_all_new(call_info.expr_nodes.data[i]));
		if(
		      ((is_intrinsic || params_info.types.data[i] == REAL3_STR     ) && call_info.types.data[i] == FIELD3_STR)
		   || ((is_intrinsic || params_info.types.data[i] == REAL_STR      ) && call_info.types.data[i] == FIELD_STR)
		   || ((is_intrinsic || params_info.types.data[i] == REAL_PTR_STR  ) && call_info.types.data[i] == VTXBUF_PTR_STR)
		   || ((is_intrinsic || params_info.types.data[i] == REAL_PTR_STR  ) && call_info.types.data[i] == FIELD_PTR_STR)
		   || ((is_intrinsic || params_info.types.data[i] == REAL3_PTR_STR ) && call_info.types.data[i] == FIELD3_PTR_STR)
		   || ((is_intrinsic || params_info.types.data[i] == REAL_STR      ) && strstr(call_info.types.data[i],"Profile"))
		   || ((is_intrinsic || params_info.types.data[i] == call_info.types.data[i]) && is_output_type(param_expr))
		   || ((is_intrinsic && all_same_struct(call_info.types.data[i],FIELD_STR)))
		  )
		{
			ASTNode* expr = (ASTNode*)call_info.expr_nodes.data[i];
			if(is_output_type(param_expr) && is_arr_type(param_expr))
			{
				expr = (ASTNode*)get_parent_node(NODE_ARRAY_ACCESS,expr);
			}
			//expr->expr_type = params_info.types.data[i-offset];
			replace_node(
					expr,
					create_func_call_expr(
						is_output_type(param_expr) ? OUTPUT_VALUE_STR : VALUE_STR
						,expr)
				     );
		}
		//TP: This translates e.g. any_AC(arr,3) --> any_AC(AC_INTERNAL_d_bool_arrays_arr,3)
		//TP: i.e. translates enums to the appropriate pointers when the function expects to take a pointer
		//TP: This is probably not the best place to place this but works for now
		if((is_intrinsic || strstr(params_info.types.data[i],"*")) && strstr(call_info.types.data[i],"*"))
		{
  			const Symbol* var_sym = get_symbol(NODE_VARIABLE_ID,param_expr,NULL);
			if(var_sym)
			{
				ASTNode* identifier = get_node_by_token(IDENTIFIER,call_info.expr_nodes.data[i]);
				if(identifier)
				{

					astnode_sprintf(identifier,"%s",get_internal_array_name(var_sym));
				}
			}
		}
	}
	free_func_params_info(&call_info);
	return res;
}


void
gen_type_info(ASTNode* root)
{
  	transform_arrays_to_std_arrays(root);
  	if(dfunc_nodes.size == 0)
  		get_nodes(root,&dfunc_nodes,&dfunc_names,NODE_DFUNCTION);
	bool has_changed = true;
	//TP: this is done first so that e.g. real3 = real broadcast assignment won't be understood incorrectly
	gen_declared_type_info(root);
	flow_type_info(root);
	while(has_changed)
	{
		has_changed = gen_local_type_info(root);
		has_changed |= flow_type_info(root);
	}
	func_params_conversion(root,root);
}
void
populate_dfunc_cache(const ASTNode* node, struct hashmap_s* cache)
{
	TRAVERSE_PREAMBLE_PARAMS(populate_dfunc_cache,cache)
	if(node->type & NODE_DFUNCTION && get_node(NODE_DFUNCTION_ID,node) && get_node(NODE_DFUNCTION_ID,node)->buffer)
	{
		const char* func_name = get_node(NODE_DFUNCTION_ID,node)->buffer;
		hashmap_put(cache,func_name,strlen(func_name),(void*)node);
	}
}
const ASTNode*
find_dfunc_start(const ASTNode* root, const char* dfunc_name)
{
	static struct hashmap_s cache;
	static bool cache_created = false;
	if(reset_dfunc_cache)
	{
	    if(cache_created)
	    {
  		hashmap_destroy(&cache);
	    }
            const unsigned initial_size = 2000;
            hashmap_create(initial_size, &cache);
	    reset_dfunc_cache = false;
	    populate_dfunc_cache(root,&cache);
	    cache_created = true;
	}
	return (const ASTNode*)hashmap_get(&cache,dfunc_name,strlen(dfunc_name));
}

char*
get_mangled_name(const char* dfunc_name, const string_vec types)
{
		char tmp[40000];
                sprintf(tmp,"%s_AC_MANGLED_NAME_",dfunc_name);
                for(size_t i = 0; i < types.size; ++i)
                {
                        strcatprintf(tmp,"_%s",types.data[i] ? types.data[i] : "Auto");
                }
                if(types.size == 0) strcatprintf(tmp,"_%s",tmp,"Empty");
                replace_substring(tmp,MULT_STR,"ARRAY");
                replace_substring(tmp,"<","_");
                replace_substring(tmp,">","_");
                char* res = strdup(tmp);
                return res;
}

void
mangle_dfunc_names_base(ASTNode* node, string_vec* dst_types, const char** dst_names,int* counters)
{
	if(node->type == NODE_BOUNDCONDS_DEF) return;
	TRAVERSE_PREAMBLE_PARAMS(mangle_dfunc_names_base,dst_types,dst_names,counters);
	if(!(node->type & NODE_DFUNCTION))
		return;
	const int dfunc_index = str_vec_get_index(duplicate_dfuncs.names,get_node_by_token(IDENTIFIER,node)->buffer);
	if(dfunc_index == -1)
		return;
	const char* dfunc_name = duplicate_dfuncs.names.data[dfunc_index];
	const int overload_index = counters[dfunc_index];
	func_params_info params_info = FUNC_PARAMS_INITIALIZER;
	get_function_params_info_recursive(node,dfunc_name,&params_info);
	counters[dfunc_index]++;
	for(size_t i = 0; i < params_info.types.size; ++i)
		push(&dst_types[overload_index + MAX_DFUNCS*dfunc_index], params_info.types.data[i]);
	dst_names[overload_index + MAX_DFUNCS*dfunc_index]  = dfunc_name;
	ASTNode* identifier = get_node_by_token(IDENTIFIER,node->lhs);
	astnode_set_buffer(get_mangled_name(dfunc_name,params_info.types),identifier);
}
static bool
compatible_types(const char* a, const char* b)
{
	if(is_subtype(a,b)) return true;
	if(b && strstr(b,"AcArray") && a && strstr(a,"*"))
	{
		const char* scalar_type = get_array_elem_type(b);
		const char* ptr_scalar_type = remove_suffix_intern(a,"*");
		if(scalar_type == ptr_scalar_type) return true;
	}
	const bool res = !strcmp(a,b) 
	       || 
                  (!strcmp(a,FIELD_STR) && !strcmp(b,"VertexBufferHandle"))  ||
		  (!strcmp(b,FIELD_STR) && !strcmp(a,"VertexBufferHandle"))  ||
                  (!strcmp(a,"Field*") && !strcmp(b,VTXBUF_PTR_STR))  ||
		  (!strcmp(b,"Field*") && !strcmp(a,VTXBUF_PTR_STR))
		  || (a == REAL_STR && b == FIELD_STR)
		  || (a == REAL3_STR && b == FIELD3_STR)
		  || (a == REAL_PTR_STR && b == VTXBUF_PTR_STR)
		  || (a == REAL_PTR_STR && b == FIELD_PTR_STR)
		  || (a == REAL3_PTR_STR && b == FIELD3_PTR_STR)
		  || (a == INT_STR && is_enum_type(b))
		  || (is_enum_type(a) && b == INT_STR)
		  || (is_enum_type(b) && a == INT_STR)
		;
	if(!res)
	{
		if(a == REAL_PTR_STR && get_array_elem_type(b) == REAL_STR)
		{
			return true;
		}
		if(a == REAL3_PTR_STR && get_array_elem_type(b) == REAL3_STR)
		{
			return true;
		}
	}
	return res;
}
typedef struct 
{
	const string_vec* types;
	const char*const * names;
} dfunc_possibilities;
static int_vec
get_possible_dfuncs(const func_params_info call_info, const dfunc_possibilities possibilities, const int dfunc_index, const bool strict, const bool use_auto, const bool allow_unknowns, const char* func_name)
{
	int overload_index = MAX_DFUNCS*dfunc_index-1;
	int_vec possible_indexes = VEC_INITIALIZER;
    	//TP: ugly hack to resolve calls in BoundConds
	while(possibilities.names[++overload_index] == func_name)
	{
		bool possible = true;
		if(call_info.types.size != possibilities.types[overload_index].size) continue;
		bool all_types_specified = true;
		for(size_t i = 0; i < call_info.types.size; ++i)
			all_types_specified &= (possibilities.types[overload_index].data[i] != NULL);
		if(use_auto && all_types_specified) continue;
		for(size_t i = 0; i < call_info.types.size; ++i)
		{
			const char* func_type = possibilities.types[overload_index].data[i];
			const char* call_type = call_info.types.data[i];
			if(strict)
				possible &= !call_type || !func_type || !strcmp(func_type,call_type);
			else
				possible &= !call_type || !func_type || compatible_types(func_type,call_type);
			if(!use_auto) possible &= func_type != NULL;
			if(!allow_unknowns) possible &= call_type != NULL;

		}
		if(possible)
		{
			push_int(&possible_indexes,overload_index);
		}
	}
	return possible_indexes;
}
bool
resolve_overloaded_calls_base(ASTNode* node, const dfunc_possibilities possibilities)
{
	bool res = false;
	if(node->lhs)
		res |= resolve_overloaded_calls_base(node->lhs,possibilities);
	if(node->rhs)
		res |= resolve_overloaded_calls_base(node->rhs,possibilities);
	if(!(node->type & NODE_FUNCTION_CALL))
		return res;
	if(!get_node_by_token(IDENTIFIER,node->lhs))
		return res;
	const int dfunc_index = str_vec_get_index(duplicate_dfuncs.names,get_node_by_token(IDENTIFIER,node->lhs)->buffer);
	if(dfunc_index == -1)
		return res;
	const char* dfunc_name = duplicate_dfuncs.names.data[dfunc_index];
	func_params_info call_info = get_func_call_params_info(node);
	int_vec possible_indexes_strict_no_auto          = get_possible_dfuncs(call_info,possibilities,dfunc_index,true,false ,false,dfunc_name);
	int_vec possible_indexes_conversion_no_auto      = get_possible_dfuncs(call_info,possibilities,dfunc_index,false,false,false,dfunc_name);

	int_vec possible_indexes_strict_unknowns     = get_possible_dfuncs(call_info,possibilities,dfunc_index,true,false, true,dfunc_name);
	int_vec possible_indexes_conversion_unknowns = get_possible_dfuncs(call_info,possibilities,dfunc_index,false,false,true,dfunc_name);

	int_vec possible_indexes_strict                  = get_possible_dfuncs(call_info,possibilities,dfunc_index,true,true, true,dfunc_name);
	int_vec possible_indexes_conversion              = get_possible_dfuncs(call_info,possibilities,dfunc_index,false,true,true,dfunc_name);
	//TP: by default use the strict rules but if there no suitable ones use conversion rules
	//TP: if there are multiple possibilities pick the one with all specified parameters
	const int_vec possible_indexes = 
					possible_indexes_strict_unknowns.size     == 1 ? possible_indexes_strict_unknowns  :
					possible_indexes_conversion_unknowns.size     == 1 ? possible_indexes_conversion_unknowns  :
					possible_indexes_strict_no_auto.size      > 0 ? possible_indexes_strict_no_auto :
					possible_indexes_conversion_no_auto.size  > 0 ? possible_indexes_conversion_no_auto :
					possible_indexes_strict.size              > 0 ? possible_indexes_strict :
					possible_indexes_conversion;
	bool able_to_resolve = possible_indexes.size == 1;
	//if(able_to_resolve) printf("Able to resolve: %s, %s\n",dfunc_name,combine_all_new(node->rhs));
	if(!able_to_resolve) { 
		//if(!strcmp(dfunc_name,"rk3_intermediate"))
		//{
		//	//printf("Not able to resolve: %s\n",combine_all_new(node->rhs)); 
		//	//printf("Not able to resolve: %s,%s,%s,%s\n",call_info.types.data[0],call_info.types.data[1],call_info.types.data[2],call_info.types.data[3]); 
		//	//int overload_index = MAX_DFUNCS*dfunc_index-1;
    		//	////TP: ugly hack to resolve calls in BoundConds
		//	//const int param_offset = (call_info.expr.size > 0 && is_boundary_param(call_info.expr.data[0])) ? 1 : 0;
		//	//while(possibilities.names[++overload_index] == dfunc_name)
		//	//{
		//	//	for(size_t i = 0; i < possibilities.types[overload_index].size; ++i)
		//	//		printf("%s,",possibilities.types[overload_index].data[i]);
		//	//	printf("\n");
		//	//}
		//	//printf("Not able to resolve: %zu\n",possible_indexes.size); 
		//}
		return res;
	}
	{
		const string_vec types = possibilities.types[possible_indexes.data[0]];
		astnode_set_buffer(get_mangled_name(dfunc_name,types), get_node_by_token(IDENTIFIER,node->lhs));

	}

	free_str_vec(&call_info.types);
	free_int_vec(&possible_indexes_strict);
	free_int_vec(&possible_indexes_conversion);
	free_int_vec(&possible_indexes_strict_no_auto);
	free_int_vec(&possible_indexes_conversion_no_auto);
	free_int_vec(&possible_indexes_strict_unknowns);
	free_int_vec(&possible_indexes_conversion_unknowns);
	return true;
}

bool
resolve_overloaded_calls(ASTNode* node, const dfunc_possibilities possibilities)
{
	bool res = false;
	if(node->rhs && node->rhs->type & NODE_FUNCTION) res |= resolve_overloaded_calls_base(node->rhs,possibilities);
	if(node->lhs) res |= resolve_overloaded_calls(node->lhs,possibilities);
	return res;
}
void
transform_array_unary_ops(ASTNode* node)
{
	TRAVERSE_PREAMBLE(transform_array_unary_ops);
	if(!node_is_unary_expr(node)) return;
	const char* base_type= get_expr_type(node->rhs);
	const char* unary_op = get_node_by_token(UNARY_OP,node->lhs)->buffer;
	if(strcmps(unary_op,PLUS_STR,MINUS_STR)) return;
	if(!base_type) return;
	const bool is_array = strstr(base_type,"*") || strstr(base_type,"AcArray");
	if(!is_array) return;
	if(unary_op == PLUS_STR) return;
	node->lhs = NULL;
	node->rhs = create_func_call_expr(intern("create_neg_arr"),node->rhs);
}
void
transform_array_binary_ops(ASTNode* node)
{
        if(node->lhs)
                transform_array_binary_ops(node->lhs);
        if(node->rhs)
                transform_array_binary_ops(node->rhs);
        if(!node_is_binary_expr(node)) return;

        const char* lhs_expr = get_expr_type(node->lhs);
        const char* rhs_expr = get_expr_type(node->rhs);
        if(!lhs_expr || !rhs_expr) return;
        const char* op = node->rhs->lhs->buffer;
        if(!op) return;
        if(strcmps(op,PLUS_STR,MINUS_STR,DIV_STR,MULT_STR)) return;

        const bool lhs_is_array = strstr(lhs_expr,"*") || strstr(lhs_expr,"AcArray");
        //const bool rhs_is_array = strstr(rhs_expr,"*") || strstr(rhs_expr,"AcArray");
        const bool rhs_is_vec   = rhs_expr == REAL3_STR;

        //TP: these work but generate CUDA code that is quite hard to read
        //instead prefer to add indexes to assignments i.e.
        //arr_c = arr_a + arr_b --> for(i = 0; i < arr_c_dims; ++i) arr_c[i] = arr_a[i] + arr_b[i]
        //Since that is more readable and also generates quite straightforward code that the CUDA/HIP compiler should have an easier time to handle
        //if(lhs_is_array && rhs_is_array)
        //{
        //      node_vec params = VEC_INITIALIZER;
        //      push_node(&params,node->lhs);
        //      push_node(&params,node->rhs->rhs);
        //      const char* func_name =
        //              op == PLUS_STR  ? intern("add_arr") :
        //              op == MINUS_STR ? intern("sub_arr") :
        //              op == MULT_STR  ? intern("mult_arr") :
        //              op == DIV_STR   ? intern("div_arr") :
        //              NULL;
        //      replace_node(node, create_func_call_expr_variadic(func_name,params));
        //      free_node_vec(&params);
        //}
        //if(lhs_is_array && rhs_expr == REAL_STR)
        //{
        //      node_vec params = VEC_INITIALIZER;
        //      push_node(&params,node->lhs);
        //      push_node(&params,node->rhs->rhs);
        //      const char* func_name =
        //              op == PLUS_STR  ? intern("add_arr") :
        //              op == MINUS_STR ? intern("sub_arr") :
        //              op == MULT_STR  ? intern("mult_arr") :
        //              op == DIV_STR   ? intern("div_arr") :
        //              NULL;
        //      replace_node(node, create_func_call_expr_variadic(func_name,params));
        //      free_node_vec(&params);
        //}
        //if(rhs_is_array && lhs_expr == REAL_STR)
        //{
        //      node_vec params = VEC_INITIALIZER;
        //      push_node(&params,node->rhs->rhs);
        //      push_node(&params,node->lhs);
        //      const char* func_name =
        //              op == PLUS_STR  ? intern("add_arr") :
        //              op == MINUS_STR ? intern("sub_arr") :
        //              op == MULT_STR  ? intern("mult_arr") :
        //              op == DIV_STR   ? intern("div_arr") :
        //              NULL;
        //      replace_node(node, create_func_call_expr_variadic(func_name,params));
        //      free_node_vec(&params);
        //}

        ASTNode* identifier = get_node_by_token(IDENTIFIER,node->lhs);
        if(!identifier) return;
        if(lhs_is_array && rhs_is_vec)
        {
                if(op != MULT_STR)
		{
                        fatal("Only mat mul supported for array*vec!: %s,%s,%s\n",lhs_expr,rhs_expr,combine_all_new_with_whitespace(node));
		}
                if(check_symbol(NODE_VARIABLE_ID,identifier->buffer,0,DCONST_STR))
                {
                        astnode_sprintf(identifier,"AC_INTERNAL_d_real_arrays_%s",identifier->buffer);
                }
                else if(check_symbol(NODE_VARIABLE_ID,identifier->buffer,0,RUN_CONST_STR))
                {
                        astnode_sprintf(identifier,"AC_INTERNAL_run_const_array_here",identifier->buffer);
                }
		else
		{
                        astnode_sprintf(identifier,"AC_INTERNAL_gmem_real_arrays_%s",identifier->buffer);
		}
                node_vec params = VEC_INITIALIZER;
                push_node(&params,node->lhs);
                push_node(&params,node->rhs->rhs);
                const char* func_name = intern("matmul_arr");
                replace_node(node, create_func_call_expr_variadic(func_name,params));
                free_node_vec(&params);
        }
}

void
make_into_reference(ASTNode* node)
{
	TRAVERSE_PREAMBLE(make_into_reference);
	if(!node->expr_type) return;
	node->expr_type = sprintf_intern("%s&",node->expr_type);
}
bool
is_defining_expression(const ASTNode* node)
{
	if(!node) return false;
	return is_first_decl(node) || is_defining_expression(node->lhs) || is_defining_expression(node->rhs);
}
void
turn_array_type_to_scalar_type(ASTNode* node)
{
        const char* type = get_expr_type(node);
	if(strstr(type,"AcArray"))
		 type = get_array_elem_type(type);
	else
	{
		type = remove_suffix_intern(type,"*");
	}
	node->expr_type = type;
	while(node->parent && !(node->type & NODE_EXPRESSION))
	{
		node = node->parent;
		node->expr_type = type;
	}
}

void
transform_array_calls_to_scalar_calls(ASTNode* node)
{
	TRAVERSE_PREAMBLE(transform_array_calls_to_scalar_calls);
	if(!(node->type & NODE_FUNCTION_CALL)) return;
	ASTNode* id = (ASTNode*)get_node_by_token(IDENTIFIER,node);
	if(id->buffer == intern("value_AC_MANGLED_NAME__FieldARRAY"))
	{
		astnode_set_buffer("value_AC_MANGLED_NAME__Field",id);
		turn_array_type_to_scalar_type(node);
	}
	if(id->buffer == intern("value_AC_MANGLED_NAME__Field3ARRAY"))
	{
		astnode_set_buffer("value_AC_MANGLED_NAME__Field3",id);
		turn_array_type_to_scalar_type(node);
	}
}
void
remove_implicit_loop(ASTNode* node)
{
	TRAVERSE_PREAMBLE(remove_implicit_loop)
	if(node->postfix == intern("[AC_INTERNAL_ARRAY_LOOP_INDEX]")) node->postfix = NULL;
}
void
add_index_to_arrays(ASTNode* node, const size_t rank)
{
	if(node->type & NODE_FUNCTION_CALL)
	{
		if(node->expr_type != NULL)
		{
			//TP: if on the rhs one has a function call that returns an array but the loop iterator after the function call and do not add
			//    it to potential parameters of the function call
			if(strstr(node->expr_type,"AcArray") || node->expr_type[strlen(node->expr_type)-1] == '*')
			{
				astnode_sprintf_postfix(node,"%s[AC_INTERNAL_ARRAY_LOOP_INDEX]",node->postfix);
				return;
			}
		}
	}
        TRAVERSE_PREAMBLE_PARAMS(add_index_to_arrays,rank);
        const char* type = get_expr_type(node);
        if(!type) return;
        const bool is_arr = (strstr(type,"*") || strstr(type,"AcArray"));
        if(is_arr && node->token == IDENTIFIER)
        {
                if(rank == 1)
		{
                        astnode_sprintf_postfix(node,"[AC_INTERNAL_ARRAY_LOOP_INDEX]");
		}
                else if(rank == 2)
		{
                        astnode_sprintf_postfix(node,"[AC_INTERNAL_ARRAY_LOOP_INDEX_1][AC_INTERNAL_ARRAY_LOOP_INDEX_2]");
		}
		turn_array_type_to_scalar_type(node);
        }
}

void
transform_array_assignments(ASTNode* node)
{
        if(node->type & (NODE_DECLARATION | NODE_GLOBAL)) return;
        TRAVERSE_PREAMBLE(transform_array_assignments);
        if(!(node->type & NODE_ASSIGNMENT)) return;
        const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
        if(!function) return;
        const char* op = node->rhs->lhs->buffer;
        if(op != EQ_STR) return;
        const char* rhs_type = get_expr_type(node->rhs);
        if(!rhs_type) return;
        const bool rhs_is_arr = rhs_type && rhs_type != intern("char*") && (strstr(rhs_type,"*") || strstr(rhs_type,"AcArray"));
        const char* lhs_type = get_expr_type(node->lhs);
        if(!lhs_type) return;
        const bool lhs_is_arr = lhs_type && lhs_type != intern("char*") && (strstr(lhs_type,"*") || strstr(lhs_type,"AcArray"));
	bool loop_assignment = rhs_is_arr && !get_node(NODE_ARRAY_INITIALIZER,node->rhs->rhs);
	loop_assignment |= lhs_is_arr && !get_node(NODE_ARRAY_ACCESS,node->lhs);
	loop_assignment &= !get_node(NODE_ARRAY_INITIALIZER,node->rhs);
        if(lhs_is_arr && (rhs_type == REAL_STR || rhs_type == INT_STR))
        {
                node_vec params = VEC_INITIALIZER;
                push_node(&params,node->lhs);
                push_node(&params,node->rhs->rhs);
                const char* array_elem_type = get_array_elem_type(lhs_type);
                if(array_elem_type && array_elem_type == REAL3_STR && rhs_type == REAL_STR)
                {
                        replace_node(
                                        node,
                                        create_func_call_expr_variadic(intern("broadcast_scalar_to_vec"),params)
                                );
                }
                else
                {
                        string_vec sizes = get_array_elem_size(lhs_type);
                        const char* func_name =
                                sizes.size == 1 ? "broadcast_scalar" :
                                sizes.size == 2 ? "broadcast_scalar_2d" :
                                sizes.size == 3 ? "broadcast_scalar_3d" :
                               "broadcast_scalar_4d";
                        replace_node(
                                        node,
                                        create_func_call_expr_variadic(intern(func_name),params)
                                );
                }
        }
	else if(loop_assignment)
        {
                if(is_defining_expression(node->lhs))
                {
                      fatal("NOT ALLOWED! %s,%s\n",combine_all_new(node),rhs_type);
                      replace_node(
                                node->rhs->rhs,
                                create_func_call_expr(intern("dup_arr"),node->rhs->rhs)
                        );
                      make_into_reference(node->lhs);
                }
                else
                {
	  		const bool is_reference = lhs_type[strlen(lhs_type)-1] == '&';
			if(is_reference) 
			{
			}
			else if(strstr(lhs_type,"AcArray"))
                        {
                                string_vec sizes = get_array_elem_size(lhs_type);
                                if(sizes.size == 1)
                                {
                                        astnode_sprintf_prefix(node,"for (int AC_INTERNAL_ARRAY_LOOP_INDEX = 0; AC_INTERNAL_ARRAY_LOOP_INDEX < %s; ++AC_INTERNAL_ARRAY_LOOP_INDEX){",sizes.data[0]);
                                        astnode_sprintf_postfix(node,";}");
                                        add_index_to_arrays(node,sizes.size);
					//transform_array_calls_to_scalar_calls(node);
                                }
                                else if(sizes.size == 2)
                                {
                                        astnode_sprintf_prefix(node,
                                                                "for (int AC_INTERNAL_ARRAY_LOOP_INDEX_1 = 0; AC_INTERNAL_ARRAY_LOOP_INDEX_1 < %s; ++AC_INTERNAL_ARRAY_LOOP_INDEX_1){\n"
                                                                "for (int AC_INTERNAL_ARRAY_LOOP_INDEX_2 = 0; AC_INTERNAL_ARRAY_LOOP_INDEX_2 < %s; ++AC_INTERNAL_ARRAY_LOOP_INDEX_2){\n"
                                                                ,sizes.data[0],sizes.data[1]);
                                        astnode_sprintf_postfix(node,";}\n;}");
                                        add_index_to_arrays(node,sizes.size);
                                }
                        }
			else if(lhs_type == FIELD_PTR_STR)
			{
			    if(!node->prefix || !strstr(node->prefix,"AC_INTERNAL_ARRAY_LOOP"))
			    {
			    	const char* arr = intern(strdup(combine_all_new(node->lhs)));
                            	astnode_sprintf_prefix(node,
                            	                        "for (size_t AC_INTERNAL_ARRAY_LOOP_INDEX = 0; AC_INTERNAL_ARRAY_LOOP_INDEX < AC_get_array_len(%s); ++AC_INTERNAL_ARRAY_LOOP_INDEX){\n"
                            	                        ,arr);
				astnode_sprintf_prefix(node->lhs,"AC_INTERNAL_write_vtxbuf_at_current_point(");
				astnode_set_buffer(",",node->rhs->lhs);
                            	astnode_sprintf_postfix(node,");}\n");
                            	add_index_to_arrays(node,1);
			    }
			}
			else if(lhs_type == MATRIX_STR)
			{
				remove_implicit_loop(node->lhs);
                      		replace_node(
                      		          node->rhs->rhs,
                      		          create_func_call_expr(intern("arr_to_matrix"),node->rhs->rhs)
                      		  );
			}
                        else
                        {
                                node_vec params = VEC_INITIALIZER;
				remove_implicit_loop(node->lhs);
                                push_node(&params,node->lhs);
                                push_node(&params,node->rhs->rhs);
                                replace_node(
                                                node,
                                                create_func_call_expr_variadic(intern("copy_arr"),params)
                                        );
                        }
                }
        }
}

void
apply_value_to_output_types(ASTNode* node)
{
	if(node->type & NODE_FUNCTION_CALL)
	{
		const char* func_name = get_node_by_token(IDENTIFIER,node)->buffer;
		if(func_name == OUTPUT_VALUE_STR) return;
	}
	TRAVERSE_PREAMBLE(apply_value_to_output_types);
	if(node->token != IDENTIFIER || !node->buffer) return;
	if(!is_output_type(node->buffer)) return;
	if(is_arr_type(node->buffer))
	{
		ASTNode* base = (ASTNode*)get_parent_node(NODE_ARRAY_ACCESS,node);
		replace_node(base,create_func_call_expr(OUTPUT_VALUE_STR,base));
	}
	else
	{
		replace_node(node,create_func_call_expr(OUTPUT_VALUE_STR,node));
	}
}

void
transform_intrinsic_func_calls_recursive(ASTNode* node, const ASTNode* root)
{ 
        if(node->lhs)
                transform_intrinsic_func_calls_recursive(node->lhs,root);
        if(node->rhs)
                transform_intrinsic_func_calls_recursive(node->rhs,root);
        if(node->type != NODE_FUNCTION_CALL) return;
        const ASTNode* identifier_node = get_node_by_token(IDENTIFIER,node->lhs);
        if(!identifier_node) return;
        const char* func_name = identifier_node->buffer;
        const Symbol* sym = get_symbol(NODE_FUNCTION_ID, func_name, NULL);
        if(!sym) return;
        if(!str_vec_contains(sym -> tqualifiers,REAL_STR)) return;
	if(!str_vec_contains(sym -> tqualifiers,intern("intrinsic"))) return;
	if(func_name == intern("previous_base")) return;
	if(func_name == intern("ac_get_field_halos")) return;
        func_params_info param_info = get_func_call_params_info(node);
        if(param_info.types.size == 1)
	{
	      apply_value_to_output_types(node);
              if(param_info.types.data[0] == FIELD_STR)
              {
                      ASTNode* expression         = create_func_call_expr(VALUE_STR,node->rhs);
                      ASTNode* expression_list = astnode_create(NODE_UNKNOWN,expression,NULL);
                      node->rhs = expression_list;
              }
	}
        free_func_params_info(&param_info);
} 

void
reset_expr_types(ASTNode* node)
{
	TRAVERSE_PREAMBLE(reset_expr_types);
	node->expr_type = NULL;
}



void
transform_field_unary_ops(ASTNode* node)
{
	TRAVERSE_PREAMBLE(transform_field_unary_ops);
	if(!node_is_unary_expr(node)) return;
	const char* base_type= get_expr_type(node->rhs);
	const char* unary_op = get_node_by_token(UNARY_OP,node->lhs)->buffer;
	if(!unary_op)
	{
		fatal("WRONG: %s\n",combine_all_new(node));
	}
	if(strcmps(unary_op,PLUS_STR,MINUS_STR)) return;
	if(base_type && is_value_applicable_type(base_type))
	{
		node->rhs = create_func_call_expr(VALUE_STR,node->rhs);
	}
	apply_value_to_output_types(node);

}
void
transform_field_binary_ops(ASTNode* node)
{
	if(node->lhs)
		transform_field_binary_ops(node->lhs);
	if(node->rhs)
		transform_field_binary_ops(node->rhs);
	if(!node_is_binary_expr(node)) return;

	const char* lhs_expr = get_expr_type(node->lhs);
	const char* rhs_expr = get_expr_type(node->rhs);
	const char* op = node->rhs->lhs->buffer;
        if(!op) return;
	//TP: comparing a field handle to a real is meaningless so the comparison must be of the value of the field.
	//    Without this e.g. Field > 0.0 compared the handle, which in addition was considered constexpr by the conditional elimination.
	//    Comparisons against other types, e.g. Field == HEAT_INIT, can be comparisons of the handles so they are left as is
	if(!strcmps(op,LESS_STR,GREATER_STR,LEQ_STR,GEQ_STR,EQUAL_STR,NEQ_STR))
	{
		if(is_value_applicable_type(lhs_expr) && rhs_expr == REAL_STR)
			node->lhs = create_func_call_expr(VALUE_STR,node->lhs);
		if(is_value_applicable_type(rhs_expr) && lhs_expr == REAL_STR)
			node->rhs->rhs = create_func_call_expr(VALUE_STR,node->rhs->rhs);
		return;
	}
        if(strcmps(op,PLUS_STR,MINUS_STR,DIV_STR,MULT_STR)) return;

	if(is_value_applicable_type(lhs_expr))
	{
		node->lhs = create_func_call_expr(VALUE_STR,node->lhs);
	}
	if(is_value_applicable_type(rhs_expr))
	{
		node->rhs->rhs = create_func_call_expr(VALUE_STR,node->rhs->rhs);
	}

	apply_value_to_output_types(node);
}

void
transform_field_intrinsic_func_calls_and_ops(ASTNode* root)
{
	transform_field_unary_ops(root);
	transform_intrinsic_func_calls_recursive(root,root);
	transform_field_binary_ops(root);
}
void
resolve_profile_stencils(ASTNode* node)
{
	TRAVERSE_PREAMBLE(resolve_profile_stencils);
	if(!(node->type & NODE_FUNCTION_CALL)) return;
	ASTNode* func_identifier = get_node_by_token(IDENTIFIER,node->lhs);
	const char* func_name = func_identifier->buffer;
	const Symbol* sym = symboltable_lookup(func_name);
	if(!sym) return;
        if(sym->tspecifier != STENCIL_STR) return;
	func_params_info call_info  = get_func_call_params_info(node);
	if(call_info.types.size == 1 && call_info.types.data[0] && strstr(call_info.types.data[0],"Profile")) 
	{
		const char* new_name = sprintf_intern("%s_profile",func_name);
		astnode_set_buffer(new_name, func_identifier);
	}
	free_func_params_info(&call_info);

}

static string_vec dfunc_possible_types [MAX_FUNCS  * MAX_FUNCS];
static const char* dfunc_possible_names[MAX_FUNCS * MAX_FUNCS];

void
mangle_dfunc_names(ASTNode* root)
{
  memset(dfunc_possible_types,0,sizeof(string_vec)*MAX_DFUNCS*duplicate_dfuncs.names.size);
  memset(dfunc_possible_names,0,sizeof(char*)*MAX_DFUNCS*duplicate_dfuncs.names.size);
  int counters[duplicate_dfuncs.names.size];
  memset(counters,0,sizeof(int)*duplicate_dfuncs.names.size);
  mangle_dfunc_names_base(root,dfunc_possible_types,dfunc_possible_names,counters);
  //TP: refresh the symbol table with the mangled names
  symboltable_reset();
  traverse(root, 0, NULL);
  //TP we have to create the internal names here since it has to be done after name mangling but before transformation to AcArray
  gen_dfunc_internal_names(root);
}

void
gen_overloads(ASTNode* root)
{
  bool overloaded_something = true;
  const dfunc_possibilities overload_possibilities = {dfunc_possible_types,dfunc_possible_names}; 

  gen_type_info(root);
  transform_array_assignments(root);
  transform_array_binary_ops(root);
  while(overloaded_something)
  {
	overloaded_something = false;
  	transform_field_intrinsic_func_calls_and_ops(root);
  	gen_type_info(root);
  	transform_array_assignments(root);
  	transform_array_binary_ops(root);

	overloaded_something |= resolve_overloaded_calls(root,overload_possibilities);
  	//for(size_t i = 0; i < duplicate_dfuncs.size; ++i)
  	        //overloaded_something |= resolve_overloaded_calls(root,duplicate_dfuncs.data[i],dfunc_possible_types,i);
  }
}



int_vec
get_all_acreal_structs()
{
	int_vec res = VEC_INITIALIZER;
	for(size_t j = 0; j < s_info.user_structs.size; ++j)
	{
		const char* name  = s_info.user_structs.data[j];
		if(all_same_struct(name,REAL_STR) && strstr(name,"AcReal"))
		{
			push_int(&res,j);
		}
	}
	return res;
}

int_vec
get_all_field_structs()
{
	int_vec res = VEC_INITIALIZER;
	for(int j = 0; j < (int)s_info.user_structs.size; ++j)
	{
 		const char* name  = s_info.user_structs.data[j];
 		if(all_same_struct(name,FIELD_STR))
 		{
			push_int(&res,j);
		}
	}
	return res;
}

int_vec
get_all_same_structs(const char* type)
{
	int_vec res = VEC_INITIALIZER;
	for(size_t j = 0; j < s_info.user_structs.size; ++j)
	{
		const char* name  = s_info.user_structs.data[j];
		if(all_same_struct(name,type))
		{
			push_int(&res,j);
		}
	}
	return res;
}
void
gen_array_elemental(const char* dfunc_name, const string_vec names, const int array_index, FILE* stream)
{

	const char* position_names[] = {"first","second","third","fourth","fifth","sixth","seventh","eight","ninth","tenth"};
	fprintf(stream,"%s(",dfunc_name);
	for(size_t i = 0; i < names.size; ++i)
	{
		fprintf(stream,"%s",names.data[i]);
		if((int)i == array_index)
		{
			fprintf(stream,"[]");
		}
		fprintf(stream," ");
		fprintf(stream,"%s_param%s",position_names[i],i < names.size-1 ? "," : "");
	}
	fprintf(stream,") {\n");
	fprintf(stream,"for i in 0:size(%s_param) {\n",position_names[array_index]);
	fprintf(stream,"%s(",dfunc_name);
	for(size_t i = 0; i < names.size; ++i)
	{
		fprintf(stream,"%s_param",position_names[i]);
		if((int)i == array_index)
		{
			fprintf(stream,"[i]");
		}
		fprintf(stream,"%s",i < names.size-1 ? "," : "");
	}
	fprintf(stream,")");
	
	fprintf(stream,"}\n");
	fprintf(stream,"}\n");

}



void
gen_three_combinations_scalar_struct_scalar(const char* dfunc_name, const char* first_type, const int_vec second, const char* third_type, FILE* stream)
{
  for(size_t second_index = 0; second_index < second.size; ++second_index)
  {
  		const int f = second.data[second_index];
  		const char* second_name  = s_info.user_structs.data[f];
  		const string_vec second_members = s_info.user_struct_field_names[f];
  		fprintf(stream, "%s(%s s, %s f_s, %s t){ \n",dfunc_name,first_type,second_name,third_type);
  		for(size_t j = 0; j < second_members.size; ++j)
  		{
  			fprintf(stream,"  %s(s,f_s.%s,t)\n",dfunc_name,second_members.data[j]);
  		}
  		fprintf(stream,"}\n");
  }
}

void
gen_two_combinations_scalar_struct(const char* dfunc_name, const char* first_type, const int_vec second, FILE* stream)
{
  for(size_t second_index = 0; second_index < second.size; ++second_index)
  {
  		const int f = second.data[second_index];
  		const char* second_name  = s_info.user_structs.data[f];
  		const string_vec second_members = s_info.user_struct_field_names[f];
  		fprintf(stream, "%s(%s s, %s f_s){ \n",dfunc_name,first_type,second_name);
  		for(size_t j = 0; j < second_members.size; ++j)
  		{
  			fprintf(stream,"  %s(s,f_s.%s)\n",dfunc_name,second_members.data[j]);
  		}
  		fprintf(stream,"}\n");
  }
}

void
gen_two_combinations_struct_scalar(const char* dfunc_name, const int_vec first, const char* second_type, FILE* stream)
{
  for(size_t first_index = 0; first_index < first.size; ++first_index)
  {
  		const int f = first.data[first_index];
  		const char* first_name  = s_info.user_structs.data[f];
  		const string_vec first_members = s_info.user_struct_field_names[f];
  		fprintf(stream, "%s(%s f_s, %s s){ \n",dfunc_name,first_name,second_type);
  		for(size_t j = 0; j < first_members.size; ++j)
  		{
  			fprintf(stream,"  %s(f_s.%s,s)\n",dfunc_name,first_members.data[j]);
  		}
  		fprintf(stream,"}\n");
		string_vec types = VEC_INITIALIZER;
		push(&types,first_name);
		push(&types,second_type);
		gen_array_elemental(dfunc_name,types,0,stream);
		free_str_vec(&types);
			
  }
}

void
gen_two_combinations_elementals(const char* dfunc_name, const int_vec first, const int_vec second, FILE* stream)
{
  for(size_t first_index = 0; first_index < first.size; ++first_index)
  {
  	for(size_t second_index = 0; second_index < second.size; ++second_index)
  	{
  		const int f = first.data[first_index];
  		const int r = second.data[second_index];
  		const char* first_name  = s_info.user_structs.data[f];
  		const char* second_name = s_info.user_structs.data[r];
  		const string_vec first_members = s_info.user_struct_field_names[f];
  		const string_vec second_members = s_info.user_struct_field_names[r];
  		if(first_members.size != second_members.size) continue;
  		fprintf(stream, "%s(%s f_s, %s s_s){ \n",dfunc_name,first_name,second_name);
  		for(size_t j = 0; j < first_members.size; ++j)
  		{
  			fprintf(stream,"  %s(f_s.%s,s_s.%s)\n",dfunc_name,first_members.data[j],second_members.data[j]);
  		}
  		fprintf(stream,"}\n");

		string_vec types = VEC_INITIALIZER;
		push(&types,first_name);
		push(&types,second_name);
		gen_array_elemental(dfunc_name,types,0,stream);
		free_str_vec(&types);

  	}
  }
}

void
gen_extra_func_definitions_recursive(const ASTNode* node, const ASTNode* root, FILE* stream)
{
	if(node->lhs)
		gen_extra_func_definitions_recursive(node->lhs,root,stream);
	if(node->rhs)
		gen_extra_func_definitions_recursive(node->rhs,root,stream);
	if(node->type != NODE_DFUNCTION) return;
	const char* dfunc_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	func_params_info info = get_function_params_info(node,dfunc_name);
	if(!has_qualifier(node,ELEMENTAL_STR)) return;
	const bool is_returning = is_returning_function(node,dfunc_name);
	if(info.types.size == 1 && info.types.data[0] == REAL_STR)
	{
		if(!is_returning) fatal("Only returning real functions covered!\n");
	        int_vec all_real_structs = get_all_acreal_structs();
		for(size_t l = 0; l < all_real_structs.size; ++l)
		{
			const int j = all_real_structs.data[l];
			const char* name  = s_info.user_structs.data[j];
			const size_t num_members = s_info.user_struct_field_names[j].size;
			fprintf(stream, "%s(%s s){ return %s(\n",dfunc_name,name,name);
			for(size_t f = 0; f < num_members; ++f)
			{
				fprintf(stream,"  %s(s.%s)%s\n",dfunc_name,s_info.user_struct_field_names[j].data[f],f < num_members-1 ? "," : "");
			}
			fprintf(stream,"  )\n}\n");
		}
		fprintf(stream,"inline %s(real[] arr){\nreal res[size(arr)]\n for i in 0:size(arr)\n  res[i] = %s(arr[i])\nreturn res\n}\n",dfunc_name,dfunc_name);
		fprintf(stream,"inline %s(real3[] arr){\nreal3 res[size(arr)]\n for i in 0:size(arr)\n  res[i] = %s(arr[i])\nreturn res\n}\n",dfunc_name,dfunc_name);
		free_int_vec(&all_real_structs);
	}
	if(info.types.size == 1 && info.types.data[0] == INT_STR)
	{
		if(!is_returning) fatal("Only returning real functions covered!\n");
	        int_vec all_int_structs = get_all_same_structs(INT_STR);
		for(size_t l = 0; l < all_int_structs.size; ++l)
		{
			const int j = all_int_structs.data[l];
			const char* name  = s_info.user_structs.data[j];
			const size_t num_members = s_info.user_struct_field_names[j].size;
			fprintf(stream, "%s(%s s){ return %s(\n",dfunc_name,name,name);
			for(size_t f = 0; f < num_members; ++f)
			{
				fprintf(stream,"  %s(s.%s)%s\n",dfunc_name,s_info.user_struct_field_names[j].data[f],f < num_members-1 ? "," : "");
			}
			fprintf(stream,"  )\n}\n");
		}
		free_int_vec(&all_int_structs);
	}

	else if(info.types.size == 1 && info.types.data[0] == FIELD_STR)
	{
		if(intern(node->expr_type) == REAL_STR)
		{
			if(!is_returning) fatal("Only returning Field functions covered!\n");
			fprintf(stream,"inline %s(Field[] arr){\nreal res[size(arr)]\n for i in 0:size(arr)\n   res[i] = %s(arr[i])\nreturn res\n}\n",dfunc_name,dfunc_name);
			int_vec all_field_structs = get_all_field_structs();
			for(size_t l = 0; l < all_field_structs.size; ++l)
			{
				const int j = all_field_structs.data[l];
				const char* name = s_info.user_structs.data[j];
				const size_t num_members = s_info.user_struct_field_names[j].size;
				char real_name[500];
				sprintf(real_name,"real%zu",num_members);
				if(!strcmp(name,"FieldSymmetricTensor"))
				{
					sprintf(real_name,"real_symmetric_tensor");
				}
				//TP: the struct overloads of an inline elemental function are inline as well, e.g. derx(Field3)
				fprintf(stream, "%s%s(%s s){ return %s(\n",has_qualifier(node,INLINE_STR) ? "inline " : "",dfunc_name,name,real_name);
				for(size_t f = 0; f < num_members; ++f)
				{
					fprintf(stream,"  %s(s.%s)%s\n",dfunc_name,s_info.user_struct_field_names[j].data[f],f < num_members-1 ? "," : "");
				}
				fprintf(stream,"  )\n}\n");
			}
			fprintf(stream,"inline %s(Field3[] arr){\nreal3 res[size(arr)]\n for i in 0:size(arr)\n  res[i] = %s(arr[i])\nreturn res\n}\n",dfunc_name,dfunc_name);
			free_int_vec(&all_field_structs);
		}
		else if(intern(node->expr_type) == REAL3_STR)
		{
			fprintf(stream,"%s (Field3 v){return Matrix(%s(v.x), %s(v.y), %s(v.z))}\n",dfunc_name,dfunc_name,dfunc_name,dfunc_name);
		}
		else if(!is_returning)
		{
			fprintf(stream,"%s(Field[] arr){for i in 0:size(arr)\n %s(arr[i])\n}\n",dfunc_name,dfunc_name);
			int_vec all_field_structs = get_all_field_structs();
			for(size_t l = 0; l < all_field_structs.size; ++l)
			{
				const int j = all_field_structs.data[l];
				const char* name = s_info.user_structs.data[j];
				const size_t num_members = s_info.user_struct_field_names[j].size;
				fprintf(stream, "%s(%s s){\n",dfunc_name,name);
				for(size_t f = 0; f < num_members; ++f)
				{
					fprintf(stream,"  %s(s.%s)\n",dfunc_name,s_info.user_struct_field_names[j].data[f]);
				}
				fprintf(stream,"}\n");
			}
			fprintf(stream,"%s(Field3[] arr){for i in 0:size(arr)\n  %s(arr[i])\n}\n",dfunc_name,dfunc_name);
			free_int_vec(&all_field_structs);
		}
		else
			fatal("Missing elemental case for func: %s\nReturn type: %s\n",dfunc_name,node->expr_type);
	}
	else if(!is_returning && info.types.size == 2 && info.types.data[0] == FIELD_STR)
	{
		int_vec all_field_structs = get_all_field_structs();
		int_vec all_structs  = get_all_same_structs(info.types.data[1]);
		gen_two_combinations_elementals(dfunc_name,all_field_structs, all_structs, stream);
		gen_two_combinations_struct_scalar(dfunc_name,all_field_structs,info.types.data[1],stream);
		gen_array_elemental(dfunc_name,info.types,0,stream);
		free_int_vec(&all_field_structs);
		free_int_vec(&all_structs);

	}
	else if(!is_returning && info.types.size == 2 && info.types.data[1] == FIELD_STR)
	{
		int_vec all_field_structs = get_all_field_structs();
		gen_two_combinations_scalar_struct(dfunc_name,info.types.data[0],all_field_structs,stream);
		gen_array_elemental(dfunc_name,info.types,1,stream);
		free_int_vec(&all_field_structs);
		free_int_vec(&all_field_structs);
	}

	else if(!is_returning && info.types.size == 3 && info.types.data[1] == FIELD_STR)
	{
		int_vec all_field_structs = get_all_field_structs();
		gen_three_combinations_scalar_struct_scalar(dfunc_name,info.types.data[0],all_field_structs,info.types.data[2],stream);
		free_int_vec(&all_field_structs);
		gen_array_elemental(dfunc_name,info.types,1,stream);
		free_int_vec(&all_field_structs);
	}
}

void
mark_first_declarations_in_funcs(ASTNode* node, string_vec* names)
{
	if(node->lhs)
		mark_first_declarations_in_funcs(node->lhs,names);
	if(node->type & NODE_DECLARATION)
	{
		const char* var_name = get_node_by_token(IDENTIFIER,node)->buffer;
		if(!check_symbol(NODE_ANY,var_name,0,0) && !str_vec_contains(*names,var_name))
		{
			push(names,var_name);
			node->token = FIRST;
		}
	}
	if(node->rhs)
		mark_first_declarations_in_funcs(node->rhs,names);

}
void
mark_first_declarations(ASTNode* node)
{
	if(node->lhs)
		mark_first_declarations(node->lhs);
	if(node->type & NODE_FUNCTION)
	{
		string_vec names = VEC_INITIALIZER;
		mark_first_declarations_in_funcs(node,&names);
		free_str_vec(&names);
	}
	if(node->rhs)
		mark_first_declarations(node->rhs);
}
void
gen_global_strings()
{
	push(&primitive_datatypes,intern("int"));
	push(&primitive_datatypes,intern("AcReal"));
	push(&primitive_datatypes,intern("bool"));
	push(&primitive_datatypes,intern("long"));
	push(&primitive_datatypes,intern("long long"));

	if(AC_DOUBLE_PRECISION)
		push(&primitive_datatypes,intern("float"));
	else
		push(&primitive_datatypes,intern("double"));

	push(&primitive_datatypes,intern("size_t"));


}
static void
set_identifier_type(const NodeType type, ASTNode* curr)
{
    assert(curr);
    if (curr->token == IDENTIFIER) {
        curr->type |= type;
        return;
    }

    if (curr->rhs)
        set_identifier_type(type, curr->rhs);
    if (curr->lhs)
        set_identifier_type(type, curr->lhs);
}
bool
expand_allocating_types_base(ASTNode* node)
{
        bool res = false;
        if(node->lhs)
                res |= expand_allocating_types_base(node->lhs);
        if(node->rhs)
                res |= expand_allocating_types_base(node->rhs);
        if(node->type  != (NODE_DECLARATION | NODE_GLOBAL)) return res;
        const ASTNode* type_node = get_node(NODE_TSPEC,node);
        if(!type_node) return res;
        //const ASTNode* qualifier = get_node(NODE_TQUAL,node);
        ////TP: do this only for no qualifier declarations
        //if(qualifier) return;
        const char* type = intern(combine_all_new(type_node));
        const ASTNode* tquals = node->lhs->rhs ? node->lhs->lhs : NULL;
	bool is_output = false;
	if(tquals)
	{
		node_vec tquals_vec = get_nodes_in_list(tquals);
		for(size_t i = 0; i < tquals_vec.size; ++i)
		{
			const ASTNode* tqual = get_node(NODE_TQUAL,tquals_vec.data[i]);
			if(tqual->lhs && tqual->lhs->buffer && tqual->lhs->buffer == intern("output"))
				is_output = true;
		}
		free_node_vec(&tquals_vec);
	}
        if(!is_allocating_type(type) && !is_output) 
	{
		return res;
	}
        const bool array_decl = get_node(NODE_ARRAY_ACCESS,node);
        ASTNode* declaration_list_head = node->rhs;
        if(array_decl)
        {
                const int num_elems = eval_int(
                    declaration_list_head->lhs->rhs, const_int_values, const_ints,
                    run_const_int_values, run_const_ints, true, NULL);
                ASTNode* field_name = declaration_list_head->lhs->lhs->lhs;
                const char* field_name_str = strdup(field_name->buffer);
                node_vec id_nodes = VEC_INITIALIZER;
                for(int i=0; i<num_elems;++i)
                {
                        ASTNode* identifier = astnode_create(NODE_UNKNOWN,NULL,NULL);
                        identifier->token = IDENTIFIER;
                        astnode_sprintf(identifier,"%s_%d",field_name_str,i);
                        ASTNode* primary_expression = astnode_create(NODE_PRIMARY_EXPRESSION,identifier,NULL);
                        ASTNode* res_node = astnode_create(NODE_UNKNOWN,primary_expression,NULL);
                        set_identifier_type(NODE_VARIABLE_ID,res_node);
                        push_node(&id_nodes,res_node);
                }
                node_vec decl_nodes = VEC_INITIALIZER;
                for(int i=0; i<num_elems;++i)
                {
                        ASTNode* decl = astnode_create((NODE_DECLARATION | NODE_GLOBAL),
                                        create_type_declaration_with_qualifiers(tquals,
						remove_substring_intern(type,"*")),
                                        astnode_dup(id_nodes.data[i],NULL)
                                        );
                        ASTNode* res_node = astnode_create(NODE_UNKNOWN,decl,NULL);
                        push_node(&decl_nodes,res_node);
                }


                ASTNode* elems = build_list_node(id_nodes,",");
                ASTNode* decls = build_list_node(decl_nodes,"");
                free_node_vec(&id_nodes);
                free_node_vec(&decl_nodes);

                //TP: create the equivalent of const Field CHEMISTRY = [CHEMISTRY_0, CHEMISTRY_1,...,CHEMISTRY_N]
                ASTNode* arr_initializer = create_arr_initializer(elems);

		if(type == FIELD_STR) type = FIELD_PTR_STR;
                ASTNode* type_declaration = create_type_declaration("const",
			is_output ? sprintf_intern("%sOutputParam*", remove_substring_intern(type,"*")) : sprintf_intern("%s",type)
		);

                ASTNode* const_declaration = create_const_declaration(arr_initializer,field_name_str,type_declaration);

                //TP: replace the original field identifier e.g. CHEMISTRY with the generated list of handles
                //node->lhs = astnode_dup(elems,NULL);
                //node->rhs = var_definitions;
                //node->rhs = astnode_dup(elems,NULL);
                node->type = NODE_UNKNOWN;
                node->lhs  = decls;
                node->rhs  = const_declaration;
                //ASTNode* res_node = astnode_create(NODE_UNKNOWN,astnode_dup(node,NULL), const_declaration);
                //if(node->parent->rhs && node->parent->rhs->id)
                //      node->parent->rhs = res_node;
                //else
                //      node->parent->lhs = res_node;
                return true;
        }
        string_vec types = get_struct_field_types(type);
        string_vec names = get_struct_field_names(type);
        if(types.size > 0)
        {
                const char* var_name = get_node_by_token(IDENTIFIER,node->rhs)->buffer;
                node_vec id_nodes = VEC_INITIALIZER;
                for(size_t i = 0; i < types.size; ++i)
                {
                        ASTNode* identifier = astnode_create(NODE_UNKNOWN,NULL,NULL);
                        identifier->token = IDENTIFIER;
                        astnode_sprintf(identifier,"%s_%s",var_name,to_upper_case(names.data[i]));
                        ASTNode* primary_expression = astnode_create(NODE_PRIMARY_EXPRESSION,identifier,NULL);
                        ASTNode* id_node = astnode_create(NODE_UNKNOWN,primary_expression,NULL);
                        set_identifier_type(NODE_VARIABLE_ID,id_node);
                        push_node(&id_nodes,id_node);
                }
                node_vec decl_nodes = VEC_INITIALIZER;
                for(size_t i = 0; i < types.size; ++i)
                {
                        ASTNode* decl = astnode_create((NODE_DECLARATION | NODE_GLOBAL),
                                        create_type_declaration_with_qualifiers(tquals,types.data[i]),
                                        astnode_dup(id_nodes.data[i],NULL)
                                        );
                        ASTNode* res_node = astnode_create(NODE_UNKNOWN,decl,NULL);
                        push_node(&decl_nodes,res_node);
                }
                ASTNode* elems = build_list_node(id_nodes,",");
                ASTNode* decls = build_list_node(decl_nodes,"");
                ASTNode* struct_initializer = create_struct_initializer(elems);
                ASTNode* type_declaration = create_type_declaration("const",type);
                ASTNode* const_declaration = create_const_declaration(struct_initializer,var_name,type_declaration);
                //new lhs
                astnode_create(NODE_DECLARATION | NODE_GLOBAL, astnode_dup(node->lhs,NULL),astnode_dup(elems,NULL));
                node->type = NODE_UNKNOWN;
                node->lhs = decls;
                node->rhs = const_declaration;
                free_node_vec(&id_nodes);
                free_node_vec(&decl_nodes);
                free_str_vec(&types);
                free_str_vec(&names);
                return true;
        }
        return res;
}
void
expand_allocating_types(ASTNode* root)
{
        bool expand = true;
        while(expand)
        {
                expand = expand_allocating_types_base(root);
                //printf("Expanded: %d\n",expand);
        }

}
void gen_boundcond_kernels(const ASTNode* root_in, FILE* stream)
{
    arena_pass pass;
    begin_arena_pass(&pass);
    ASTNode* root = astnode_dup(root_in,NULL);
    symboltable_reset();
    traverse(root, 0, NULL);
    make_unique_bc_calls(root);
    gen_dfunc_bc_kernels(root,root,stream);
    end_arena_pass(&pass,root);
}
void
canonalize_assignments(ASTNode* node)
{
	TRAVERSE_PREAMBLE(canonalize_assignments);
	if(!(node->type & NODE_ASSIGNMENT)) return;
	const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
	if(!function) return;
	const char* op = node->rhs->lhs->buffer;
	if(strcmps(op,MEQ_STR,MINUSEQ_STR,AEQ_STR,DEQ_STR,MODEQ_STR))   return;
	if(count_num_of_nodes_in_list(node->rhs->rhs) != 1)   return;
	ASTNode* assign_expression = node->rhs->rhs->lhs;
	const char* op_modified = remove_substring_intern(op,EQ_STR);
	ASTNode* binary_expression = create_binary_expression(node->lhs, assign_expression, op_modified);
	ASTNode* assignment        = create_assignment(node->lhs, binary_expression, EQ_STR); 
	assignment->parent = node->parent;
	node->parent->lhs = assignment;
}
ASTNode*
create_broadcast_initializer(const ASTNode* expr, const char* datatype)
{
	node_vec nodes = VEC_INITIALIZER;


	const size_t n_initializer= get_number_of_members(datatype);
	for(size_t i = 0; i < n_initializer; ++i)
		push_node(&nodes,expr);

	ASTNode* expression_list = build_list_node(nodes,",");
	ASTNode* initializer = astnode_create(NODE_STRUCT_INITIALIZER, expression_list,NULL); 
	astnode_set_prefix("{",initializer);
	astnode_set_postfix("}",initializer);
	free_node_vec(&nodes);


	ASTNode* tspec = create_struct_tspec(datatype);
	ASTNode* res = astnode_create(NODE_UNKNOWN,tspec,initializer);
	astnode_set_prefix("(",res);
	astnode_set_infix(")",res);
	res->token     = CAST;
	res->lhs->type ^= NODE_TSPEC;
	return res;
}
void
transform_broadcast_assignments(ASTNode* node)
{
	TRAVERSE_PREAMBLE(transform_broadcast_assignments);
	if(!(node->type & NODE_ASSIGNMENT)) return;
	const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
	if(!function) return;
	const char* op = node->rhs->lhs->buffer;
	if(op != EQ_STR) return;
	if(count_num_of_nodes_in_list(node->rhs->rhs) != 1)   return;
	const char* lhs_type = get_expr_type(node->lhs);
	const char* rhs_type = get_expr_type(node->rhs);
	if(!lhs_type || !rhs_type) return;
	//TP: expression like complex c = 1.0 means the real component is 1.0 and the imaginary component is 0.0
	if(lhs_type == COMPLEX_STR) return;
	if(all_same_struct(lhs_type,REAL_STR) && rhs_type == REAL_STR)
	{
		const ASTNode* expr = node->rhs->rhs->lhs;
		node->rhs->rhs->lhs = create_broadcast_initializer(expr,lhs_type);
	}
}
bool
remove_unnecessary_assignments(ASTNode* node)
{
	if(!(node->type & NODE_ASSIGNMENT)) return false;
	const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
	if(!function) return false;
	const ASTNode* if_node = get_parent_node(NODE_IF,node);
	if(!if_node) return false;
	if(count_num_of_nodes_in_list(node->rhs->rhs) != 1)   return false;
	if(node->rhs->lhs->buffer == EQ_STR)   return false;
	if(!(if_node->rhs->lhs->type & NODE_BEGIN_SCOPE) && is_first_decl(node->lhs))
	{
		//remove the if node
		if(!if_node->rhs->rhs)
		{
			if_node->parent->parent->lhs = NULL;
			if_node->parent->parent->rhs = NULL;
		}
		else
		{
				if_node->parent->parent->rhs = if_node->rhs->rhs;
				if_node->rhs->rhs ->parent = if_node->parent->parent;
		}
		return true;
	}
	return false;
}

void
convert_to_ternary(ASTNode* node)
{
	if(!(node->type & NODE_ASSIGNMENT)) return;
	const char* var_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
	if(!function) return;
	const ASTNode* if_node     = get_parent_node(NODE_IF,node);
	if(!if_node) return;
	if(!if_node->rhs->lhs) return;
	if(if_node->rhs->lhs->type & NODE_BEGIN_SCOPE) return;
	if(!get_node_by_id(node->id,if_node->rhs->lhs)) return;
	const ASTNode* begin_scope = get_parent_node(NODE_BEGIN_SCOPE,node);
	if(!begin_scope) return;
	if(count_num_of_nodes_in_list(node->rhs->rhs) != 1)   return;
	if(node->rhs->lhs->buffer ==EQ_STR)   return;
	if(get_node_by_token(ELIF,if_node)) return;
	if(if_node->parent->lhs->token == ELIF) return;

	ASTNode* assign_expression = node->rhs->rhs->lhs;
	ASTNode* conditional       = if_node->lhs;
	if(get_node_by_token(ELSE,if_node))
	{
		if(if_node->rhs->rhs->lhs->token != ELSE) return;
		const ASTNode* else_node = if_node->rhs->rhs;
		if(else_node->rhs->type & NODE_BEGIN_SCOPE) return;
		const ASTNode* second_assign = get_node(NODE_ASSIGNMENT,else_node);
		if(!second_assign) return;
		const char* second_var_name = get_node_by_token(IDENTIFIER,second_assign->lhs)->buffer;
		if(second_var_name == var_name) return;
		if(count_num_of_nodes_in_list(second_assign->rhs->rhs) != 1)   return;
		if(second_assign->rhs->lhs->buffer == EQ_STR)   return;
		ASTNode* second_assign_expr = second_assign->rhs->rhs->lhs;
		//same as below except now : condition is the else condition
		//ASTNode* ternary_expr = create_ternary_expr(conditional, assign_expression ,second_assign_expr);
		ASTNode* ternary_expr = create_ternary_expr(conditional, assign_expression,second_assign_expr);
		ASTNode* assignment =   create_assignment(node->lhs,ternary_expr,EQ_STR);
		assignment->parent = if_node->parent->parent;
		if_node->parent->parent->lhs = assignment;

		return;
	}


	ASTNode* ternary_expr = create_ternary_expr(conditional, assign_expression ,create_primary_expression(var_name));
	ASTNode* assignment =   create_assignment(node->lhs,ternary_expr,EQ_STR);
	assignment->parent = if_node->parent->parent;
	if_node->parent->parent->lhs = assignment;
}
	

void
canonalize_if_assignments(ASTNode* node)
{
	//TP: we check for code like if [else] (cond){ y = x } where y is not declared in the surrounding scope
	//Then the assignment can not have an effect can the assignment can be removed
	//We also check for assignments like if (cond) {y = x} with no other cases. This can be translated to:
	//y = (cond) ? x : y;
	//This makes analyses like constexpr inference easier since it is clear which values y can be assigned to
	//And this is always safe to do for performance since x can be evaluated only if cond so the compiler has to generate IR that looks like the following:
	//if(cond)
	//  y = x
	//else
	//  y = y
	//And then of course it sees the second write as a no-op and we get back to the code we started with. 
	//Now we also convert if(cond) {y = x} else {y = z} ---> y = (cond) ? x : z;
	TRAVERSE_PREAMBLE(canonalize_if_assignments);
	const bool removed = remove_unnecessary_assignments(node);
	if(!removed)
		convert_to_ternary(node);

}
void
add_all_variables(const ASTNode* node, string_vec* dst)
{
	if(node->lhs && !(node->type & NODE_FUNCTION_CALL))
	{
		add_all_variables(node->lhs,dst);
	}
	if(node->rhs)
	{
		add_all_variables(node->rhs,dst);
	}
	if(node->token == IDENTIFIER) push(dst,node->buffer);
}
void
get_used_vars_base(const ASTNode* node, string_vec* dst, bool skip, const char* assigned_var)
{
        if(node->token == VARIABLE_DECLARATION) return;
        if(node->type & NODE_ASSIGNMENT)
        {
		if(!node->lhs)
		{
			fatal("No lhs: %s\n",combine_all_new(node));
		}
                const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
		if(!id)
		{
			fatal("No id: %s\n",combine_all_new(node));
		}
                const char* var = id->buffer;
                assigned_var = var;
        }
	if(node->type & NODE_IF)
	{
		add_all_variables(node->lhs,dst);
	}
        if(node->lhs)
        {
                get_used_vars_base(node->lhs,dst,skip | (node->type & NODE_ASSIGNMENT),assigned_var);
        }
        if(node->rhs)
        {
                get_used_vars_base(node->rhs,dst,skip && !(node->type & NODE_ARRAY_ACCESS),assigned_var);
        }
        if(skip) return;
        if(node->token != IDENTIFIER) return;
        if(node->buffer == assigned_var) return;
        push(dst,node->buffer);
}
void
get_used_vars(const ASTNode* node, string_vec* dst)
{
        get_used_vars_base(node,dst,false,NULL);
}

//TP: set of (interned) string pointers, used instead of linear str_vec_contains searches in hot loops
typedef struct
{
	const char** slots;
	size_t capacity; //power of two
	size_t size;
} ptr_set;

static inline size_t
ptr_set_slot(const ptr_set* set, const char* ptr)
{
	return (size_t)(((uintptr_t)ptr >> 3) * 11400714819323198485ull) & (set->capacity-1);
}

static bool
ptr_set_contains(const ptr_set* set, const char* ptr)
{
	if(!set->capacity) return false;
	for(size_t i = ptr_set_slot(set,ptr);; i = (i+1) & (set->capacity-1))
	{
		if(set->slots[i] == ptr) return true;
		if(!set->slots[i]) return false;
	}
}

static void
ptr_set_add(ptr_set* set, const char* ptr)
{
	if(!ptr || ptr_set_contains(set,ptr)) return;
	if(2*(set->size+1) > set->capacity)
	{
		ptr_set old = *set;
		set->capacity = old.capacity ? 2*old.capacity : 64;
		set->slots = (const char**)calloc(set->capacity,sizeof(char*));
		set->size = 0;
		for(size_t i = 0; i < old.capacity; ++i)
			if(old.slots[i]) ptr_set_add(set,old.slots[i]);
		free(old.slots);
	}
	size_t i = ptr_set_slot(set,ptr);
	while(set->slots[i]) i = (i+1) & (set->capacity-1);
	set->slots[i] = ptr;
	++set->size;
}

static void
ptr_set_free(ptr_set* set)
{
	free(set->slots);
	*set = (ptr_set){NULL,0,0};
}

bool
remove_dead_assignments(ASTNode* node, const ptr_set* vars_used)
{
	bool res = false;
	if(node->lhs)
	{
		res |= remove_dead_assignments(node->lhs,vars_used);
	}
	if(node->rhs)
	{
		res |= remove_dead_assignments(node->rhs,vars_used);
	}
	if(!(node->type & NODE_ASSIGNMENT)) return res;
	const char* expr_type = get_expr_type(node);
	if(!expr_type) return res;
	if(expr_type == FIELD_STR) return res;
	if(expr_type == FIELD3_STR) return res;
	const char* var = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	if(check_symbol(NODE_ANY,var,0,DYNAMIC_STR)) return res;
	if(check_symbol(NODE_ANY,var,0,GLOBAL_MEM_STR)) return res;
	if(check_symbol(NODE_ANY,var,FIELD_STR,0)) return res;
	if(check_symbol(NODE_ANY,var,FIELD3_STR,0)) return res;
	//if(strstr(expr_type,"*")) return;
	if(strstr(var,"AC_INTERNAL_gmem_")) return res;
	if(calls_non_pure_returning_func(node->rhs)) return res;
	if(!ptr_set_contains(vars_used,var))
	{
		node->lhs = NULL;
		node->rhs = NULL;
		node->parent->postfix = NULL;
		node->type = NODE_UNKNOWN;
		return true;
	}
	return res;
}
bool
remove_dead_declarations(ASTNode* node, const ptr_set* vars_used)
{
	bool res = false;
	if(node->lhs)
	{
		res |= remove_dead_declarations(node->lhs,vars_used);
	}
	if(node->rhs)
	{
		res |= remove_dead_declarations(node->rhs,vars_used);
	}
	if(!(node->type & NODE_DECLARATION)) return res;
	if(node->parent->token != VARIABLE_DECLARATION) return res;
	const char* var = get_node_by_token(IDENTIFIER,node)->buffer;
	if(!ptr_set_contains(vars_used,var))
	{
		node->lhs = NULL;
		node->rhs = NULL;
		node->parent->postfix = NULL;
		node->type = NODE_UNKNOWN;
		return true;
	}
	return res;
}
static bool remove_dead_writes_in_func(ASTNode* node);
bool
remove_dead_writes_base(ASTNode* node)
{
	bool res = false;
	if(node->lhs)
	{
		res |= remove_dead_writes_base(node->lhs);
	}
	if(node->rhs)
	{
		res |= remove_dead_writes_base(node->rhs);
	}
	if(!(node->type & NODE_FUNCTION)) return res;
	if((node->type & NODE_DFUNCTION)) return res;
	//TP: the functions are independent of each other so iterate each function to a fixed point on its own
	//    instead of re-processing all functions until none of them changes
	while(remove_dead_writes_in_func(node)) res = true;
	return res;
}
static bool
remove_dead_writes_in_func(ASTNode* node)
{
	bool res = false;
	const ASTNode* statements_node = node->rhs->rhs->lhs;
	if(!statements_node) return res;
	node_vec statements = get_nodes_in_list(statements_node);
	string_vec vars_used = VEC_INITIALIZER;

        //Adds the input parameters as used vars.
        //This is to avoid writes to ptrs getting incorrectely eliminated
        if(node->rhs->lhs)
        {
          add_all_variables(node->rhs->lhs,&vars_used);
        }

	ptr_set vars_used_set = {NULL,0,0};
	size_t num_added = 0;
	for(int i = (int)statements.size-1; i >= 0; --i)
	{
		get_used_vars(statements.data[i],&vars_used);
		for(; num_added < vars_used.size; ++num_added) ptr_set_add(&vars_used_set,vars_used.data[num_added]);
		res |= remove_dead_assignments((ASTNode*)statements.data[i],&vars_used_set);
	}
	for(; num_added < vars_used.size; ++num_added) ptr_set_add(&vars_used_set,vars_used.data[num_added]);
	res |= remove_dead_declarations(node,&vars_used_set);
	ptr_set_free(&vars_used_set);
	free_str_vec(&vars_used);
	free_node_vec(&statements);
	return res;
}

void
remove_dead_writes(ASTNode* node)
{
	remove_dead_writes_base(node);
}
void
gen_ssa_in_basic_blocks(ASTNode* node)
{
	TRAVERSE_PREAMBLE(gen_ssa_in_basic_blocks);
	if(!(node->type & NODE_ASSIGNMENT)) return;
	const ASTNode* function = get_parent_node(NODE_FUNCTION,node);
	if(!function) return;
	ASTNode* head = (ASTNode*) get_parent_node(NODE_STATEMENT_LIST_HEAD,node);
	if(!head) return;
	const ASTNode* decl = get_node(NODE_DECLARATION,node->lhs);
	const int n_variables_declared = count_num_of_nodes_in_list(decl->rhs);
	if(n_variables_declared != 1) return;
	if(get_node(NODE_MEMBER_ID,decl->rhs)) return;
	if(get_node(NODE_ARRAY_ACCESS,decl->rhs)) return;
	const char* var_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;

	//TP: checks is the var declared before this scope
	const ASTNode* first_decl = get_node_decl(function,var_name);
	const ASTNode* begin_scope = get_parent_node(NODE_BEGIN_SCOPE,node);
	if(!get_node_by_id(first_decl->id,begin_scope)) return;
	
	char* new_name = malloc((strlen(var_name)+1)*sizeof(char));
	sprintf(new_name,"%s_",var_name);
	const bool final_node = is_left_child(NODE_STATEMENT_LIST_HEAD,node);
	rename_while(
					NODE_STATEMENT_LIST_HEAD,
					final_node ? head : head->parent,
					new_name,node->expr_type, var_name
				      );
	astnode_set_buffer(new_name,get_node_by_token(IDENTIFIER,node->lhs));
	free(new_name);
}
void
canonalize(ASTNode* node)
{
	canonalize_assignments(node);
	//canonalize_if_assignments(node);
}
void
get_overrided_vars(ASTNode* node, string_vec* overrided_vars)
{
	TRAVERSE_PREAMBLE_PARAMS(get_overrided_vars,overrided_vars);
	if(!(node->type & NODE_DECLARATION)) return;
	if(!has_qualifier(node,OVERRIDE_STR) || !has_qualifier(node,CONST_STR)) return;
	node_vec assignments = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < assignments.size; ++i)
	{
		const char* name  = get_node_by_token(IDENTIFIER, assignments.data[i])->buffer;
		if(!str_vec_contains(*overrided_vars,name))
			push(overrided_vars,name);
	}
	free_node_vec(&assignments);

}
void
check_for_illegal_writes_in_func(const ASTNode* node)
{
	TRAVERSE_PREAMBLE(check_for_illegal_writes_in_func);
	if(!(node->type & NODE_ASSIGNMENT)) return;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node);
	if(!id) return;
	if(check_symbol(NODE_ANY,id->buffer,0,DCONST_STR))
		fatal("Write to dconst variable: %s\n",combine_all_new(node));
	if(check_symbol(NODE_ANY,id->buffer,0,CONST_STR))
	{
		if(check_symbol(NODE_ANY,id->buffer,FIELD_STR,CONST_STR)) return;
		if(check_symbol(NODE_ANY,id->buffer,FIELD3_STR,CONST_STR)) return;
		if(check_symbol(NODE_ANY,id->buffer,FIELD4_STR,CONST_STR)) return;
		if(check_symbol(NODE_ANY,id->buffer,FIELD_PTR_STR,CONST_STR)) return;
		fatal("Write to const variable: %s\n",combine_all_new(node));
	}
	if(check_symbol(NODE_ANY,id->buffer,0,RUN_CONST_STR))
		fatal("Write to run_const variable: %s\n",combine_all_new(node));
	if(check_symbol(NODE_FUNCTION_ID,id->buffer,0,NULL))
		fatal("Write to function: %s\n",combine_all_new(node));
}

void
check_for_illegal_writes(const ASTNode* node)
{
	TRAVERSE_PREAMBLE(check_for_illegal_writes);
	if(!(node->type & NODE_FUNCTION)) return;
	check_for_illegal_writes_in_func(node);
}
void
check_for_illegal_func_calls_in_func(const ASTNode* node, const char* name)
{
	TRAVERSE_PREAMBLE_PARAMS(check_for_illegal_func_calls_in_func,name);
	if(!(node->type & NODE_FUNCTION_CALL)) return;
	const char* func_name = get_node_by_token(IDENTIFIER,node)->buffer;
        if(check_symbol(NODE_FUNCTION_ID,func_name,KERNEL_STR,0))
	{
		fatal("Can not call Kernel in DSL; Incorrect call in %s: %s\n",name,combine_all_new(node));
	}
}
void
check_for_illegal_func_calls(const ASTNode* node)
{
	if(node->type & NODE_TASKGRAPH_DEF) return;
	if(node->type & NODE_BOUNDCONDS_DEF) return;
	TRAVERSE_PREAMBLE(check_for_illegal_func_calls);
	if(!(node->type & NODE_FUNCTION)) return;
	check_for_illegal_func_calls_in_func(node,get_node_by_token(IDENTIFIER,node)->buffer);
}
void
process_overrides_recursive(ASTNode* node, const string_vec overrided_vars)
{
	TRAVERSE_PREAMBLE_PARAMS(process_overrides_recursive,overrided_vars);
	if(!((node->type & NODE_DECLARATION))) return;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node->rhs);
	if(!id) return;
	if(str_vec_contains(overrided_vars,id->buffer) && !has_qualifier(node,OVERRIDE_STR))
	{
		if(!(node->type & NODE_GLOBAL))
				fatal("WRONG: %s\n",combine_all_new(node));
		if(node->parent->lhs->id == node->id)
			node->parent->lhs = NULL;
		else
			node->parent->rhs = NULL;
	}
}
void
process_overrides(ASTNode* root)
{
	string_vec overrided_vars = VEC_INITIALIZER;
	get_overrided_vars(root,&overrided_vars);
	process_overrides_recursive(root,overrided_vars);
	free_str_vec(&overrided_vars);
}

const char*
get_monomorphized_name(const char* base_name, const int index)
{
	return sprintf_intern("%s_MONOMORPHIZED_%d",base_name,index);
}
int
gen_monomorphized_kernel(const char* func_name, const node_vec input_params, ASTNode* tail_node)
{
	const int index = str_vec_get_index(kfunc_names,func_name);
	if(index == -1) fatal("No such kernel: %s\n",func_name);
	ASTNode* node = (ASTNode*)kfunc_nodes.data[index];

	func_params_info params_info = get_function_params_info(node, func_name);
	//TP: could but no need to monomorphize kernels with no input params, would simply slow things down
	if(params_info.expr_nodes.size == 0) return -1;

	ASTNode* new_node = astnode_dup(node,NULL);
	make_ids_unique(new_node);
	ASTNode* function_id = (ASTNode*) get_node(NODE_FUNCTION_ID,new_node->lhs);
	astnode_sprintf(function_id,get_monomorphized_name(function_id->buffer,monomorphization_index));

	if(input_params.size != params_info.types.size)
		fatal("Number of inputs (%zu) for %s does not match the number of input params (%zu)\n",input_params.size,func_name,params_info.types.size);
	for(size_t i = 0; i < params_info.types.size; ++i)
		rename_variables(new_node,intern(combine_all_new(input_params.data[i])),params_info.types.data[i],intern(combine_all_new(params_info.expr_nodes.data[i])));

	//TP: atm monomorphized kernels don't have input parameters
	new_node->rhs->lhs = NULL;

	ASTNode* head = astnode_create(NODE_UNKNOWN,NULL,new_node);
	append_to_tail_node(tail_node, head);
	//replace_node((ASTNode*)node,head);
	++monomorphization_index;
	//TP: returns the index that was used for the current monomorphization
	return monomorphization_index-1;
}

void
monomorphize_kernel_calls(ASTNode* node, ASTNode* tail_node)
{
	TRAVERSE_PREAMBLE_PARAMS(monomorphize_kernel_calls,tail_node);
	if(node->type != NODE_TASKGRAPH_DEF)
		return;
	node_vec kernel_call_nodes = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < kernel_call_nodes.size; ++i)
	{
		ASTNode* func_call = (ASTNode*)kernel_call_nodes.data[i];
		const char* func_name = get_node_by_token(IDENTIFIER,func_call)->buffer;
		func_params_info params_info =  get_func_call_params_info(func_call);
		bool can_monomorphize = true;
		for(size_t j = 0; j < params_info.types.size; ++j)
		{
			const char* type = get_expr_type((ASTNode*)params_info.expr_nodes.data[j]);
			can_monomorphize &= all_identifiers_are_constexpr(params_info.expr_nodes.data[j]) || type == FIELD_STR;
		}
		if(can_monomorphize)
		{
			const int res_index = gen_monomorphized_kernel(func_name,params_info.expr_nodes,tail_node);
			if(res_index == -1) continue;
			ASTNode* fn_identifier = (ASTNode*)get_node_by_token(IDENTIFIER,func_call);
			astnode_sprintf(fn_identifier,get_monomorphized_name(fn_identifier->buffer, res_index));
			//TP: all input params are monomorphized, so don't pass anything
			func_call->rhs = NULL;
		}
		free_func_params_info(&params_info);
	}
	free_node_vec(&kernel_call_nodes);
}
const char*
get_fused_res_name(const node_vec kernels)
{
	const char* res = get_node_by_token(IDENTIFIER,kernels.data[0])->buffer;
	for(size_t i = 1; i < kernels.size; ++i)
	{
		const char* name = get_node_by_token(IDENTIFIER,kernels.data[i])->buffer;
		res = sprintf_intern("%s_FUSED_%s",res,name);
	}
	return res;
}
bool can_fuse_kernels(const node_vec kernels)
{
	bool updated_fields[num_fields];
	bool stencil_used[num_fields];
	bool updated_profiles[num_profiles];
	memset(updated_fields,false,num_fields*sizeof(bool));
	memset(updated_profiles,false,num_profiles*sizeof(bool));
	memset(stencil_used,false,num_fields*sizeof(bool));

	for(size_t i = 0; i < kernels.size; ++i)
	{
		const char* func_name = get_node_by_token(IDENTIFIER,kernels.data[i])->buffer;
		const int kernel_index = get_symbol_index(NODE_FUNCTION_ID, func_name, KERNEL_STR);
		if(kernel_index == -1) fatal("Did not find kernel: %s\n",func_name);

		//TP: can't fuse if Field F is updated before and then used in a succeeding stencil call
		for(size_t field_index = 0; field_index < num_fields; ++field_index)
			if(field_has_stencil_op[field_index + num_fields*kernel_index] && updated_fields[field_index]) return false;

		//TP: For now skip fusing kernels with previous called, since this in general quite unsafe
		for(size_t field_index = 0; field_index < num_fields; ++field_index)
			if(field_has_previous_call[field_index + num_fields*kernel_index]) return false;

		//TP: can't fuse if Profile P is updated before and then used in succeeding call
		for(size_t profile_index = 0; profile_index < num_profiles; ++profile_index)
			if(read_profiles[profile_index + num_profiles*kernel_index] && updated_profiles[profile_index]) return false;

		for(size_t field_index = 0; field_index < num_fields; ++field_index)
			updated_fields[field_index] |= written_fields[field_index + num_fields*kernel_index];

		for(size_t field_index = 0; field_index < num_fields; ++field_index)
			stencil_used[field_index] |= field_has_stencil_op[field_index + num_fields*kernel_index];

		for(size_t profile_index = 0; profile_index < num_profiles; ++profile_index)
			updated_profiles[profile_index] |= reduced_profiles[profile_index + num_profiles*kernel_index];
	}
	return true;
}
bool should_fuse_kernels(const node_vec kernels)
{
	bool fields_in_working_memory[num_fields];
	bool fields_written[num_fields];
	bool stencil_computed[num_fields];

	memset(fields_in_working_memory,false,num_fields*sizeof(bool));
	memset(fields_written,false,num_fields*sizeof(bool));
	memset(stencil_computed,false,num_fields*sizeof(bool));

	for(size_t i = 0; i < kernels.size; ++i)
	{
		const char* func_name = get_node_by_token(IDENTIFIER,kernels.data[i])->buffer;
		const int kernel_index = get_symbol_index(NODE_FUNCTION_ID, func_name, KERNEL_STR);
		if(kernel_index == -1) fatal("Did not find kernel: %s\n",func_name);

		for(size_t field_index = 0; field_index < num_fields; ++field_index)
		{
			//TP: we save gmem accesses since can skip reading the field from gmem
			if(fields_in_working_memory[field_index] && read_fields[field_index + num_fields*kernel_index]) return true;
			//TP: we save gmem accesses since can combine some output writes together
			if(fields_written[field_index] && written_fields[field_index + num_fields*kernel_index]) return true;
		}

		for(size_t field_index = 0; field_index < num_fields; ++field_index)
		{
			fields_in_working_memory[field_index] |= written_fields[field_index + num_fields*kernel_index];
			fields_in_working_memory[field_index] |= read_fields[field_index + num_fields*kernel_index];
			//TP: it is not required to check the stencil offsets since even if for example is reading one to the left
			//and later reads at the current point there is reuse since the current point of the left vertex is the left of the current vertex thus is likely to be in the cache
			fields_in_working_memory[field_index] |= field_has_stencil_op[field_index + num_fields*kernel_index];

			fields_written[field_index] |= written_fields[field_index + num_fields*kernel_index];
		}
	}
	return true;
}

ASTNode*
fuse_kernels(const node_vec kernels)
{
	if(!has_optimization_info()) return NULL;
	node_vec bodies = VEC_INITIALIZER;
	//TP: have to be in reverse order that bodies before come before
	for(int i = kernels.size-1; i >= 0; --i)
		push_node(&bodies,kernels.data[i]->rhs->rhs->lhs);

	ASTNode* combined_body = build_list_node(bodies,"");

	ASTNode* compound_statement = astnode_create(NODE_BEGIN_SCOPE,combined_body,NULL);
	astnode_set_prefix("{",compound_statement);
	astnode_set_postfix("}",compound_statement);

	const char* res_name = get_fused_res_name(kernels);
	ASTNode* decl = create_declaration(res_name,KERNEL_STR,NULL);
        set_identifier_type(NODE_FUNCTION_ID, decl);

	ASTNode* function_body = astnode_create(NODE_BEGIN_SCOPE,NULL,compound_statement);
	astnode_set_prefix("(",function_body);
	astnode_set_infix(")",function_body);
	ASTNode* func_def = astnode_create(NODE_KFUNCTION,decl,function_body);
	func_def->type |= NODE_KFUNCTION;
        const char* default_param_list=  "(const int3 start, const int3 end, DeviceVertexBufferArray vba";
        astnode_set_prefix(default_param_list, func_def->rhs);
	astnode_set_prefix("__global__ void \n#if MAX_THREADS_PER_BLOCK\n__launch_bounds__(MAX_THREADS_PER_BLOCK)\n#endif\n",func_def);
	return func_def;
}
void
fuse_kernel_calls(const node_vec calls, ASTNode* tail_node, string_vec* generated_names)
{
	if(calls.size <= 1) return;
	node_vec kernels = VEC_INITIALIZER;
	for(size_t i = 0; i< calls.size; ++i)
	{
		const ASTNode* call = calls.data[i];
		const char* func_name = get_node_by_token(IDENTIFIER,call)->buffer;
		const int index = str_vec_get_index(kfunc_names,func_name);
		push_node(&kernels,kfunc_nodes.data[index]);
		
	}
	//TP: it can be possible that in different combination branches the same kernel is trying to be generated, simply skip if already generated
	const char* res_name = get_fused_res_name(kernels);
	if(str_vec_contains(*generated_names,res_name)) return;
	push(generated_names,res_name);

	const bool fuse = can_fuse_kernels(kernels) && should_fuse_kernels(kernels);
	if(!fuse)
	{
		free_node_vec(&kernels);
		return;
	}
	ASTNode* fused_kernel = fuse_kernels(kernels);

	ASTNode* new_node = astnode_create(NODE_UNKNOWN,NULL,fused_kernel);
	append_to_tail_node(tail_node,new_node);

	free_node_vec(&kernels);
}
void
gen_all_fused_combinations(const node_vec input, const int index, const node_vec prev, ASTNode* tail_node, string_vec* generated_names)
{
	if(index == (int)input.size)
	{
		fuse_kernel_calls(prev,tail_node,generated_names);
		return;
	}
	node_vec lhs = VEC_INITIALIZER;
	node_vec rhs = VEC_INITIALIZER;
	for(size_t i = 0; i < prev.size; ++i)
	{
		push_node(&lhs,prev.data[i]);
		push_node(&rhs,prev.data[i]);
	}	
	push_node(&rhs,input.data[index]);

	gen_all_fused_combinations(input,index+1,lhs,tail_node,generated_names);
	gen_all_fused_combinations(input,index+1,rhs,tail_node,generated_names);

	free_node_vec(&lhs);
	free_node_vec(&rhs);
}
void
fuse_computesteps_calls(ASTNode* node, ASTNode* tail_node)
{
	TRAVERSE_PREAMBLE_PARAMS(fuse_computesteps_calls,tail_node);
	if(node->type != NODE_TASKGRAPH_DEF) return;
	node_vec kernel_call_nodes = get_nodes_in_list(node->rhs);
	node_vec no_param_calls = VEC_INITIALIZER;
	for(size_t i= 0; i < kernel_call_nodes.size; ++i)
	{
		func_params_info params_info =  get_func_call_params_info(kernel_call_nodes.data[i]);
		free_func_params_info(&params_info);
		if(params_info.types.size == 0) push_node(&no_param_calls,kernel_call_nodes.data[i]);
	}
	free_node_vec(&kernel_call_nodes);
	node_vec empty_node = VEC_INITIALIZER;
	string_vec generated_names = VEC_INITIALIZER;
	gen_all_fused_combinations(no_param_calls,0,empty_node,tail_node,&generated_names);
}
void
gen_fused_kernels(ASTNode* root)
{
	if(!has_optimization_info() && kfunc_nodes.size == 0) return;
	fuse_computesteps_calls(root, get_tail_node(root));
}
void
add_casts(ASTNode* node)
{
	if(node->type == NODE_ASSIGNMENT) return;
	TRAVERSE_PREAMBLE(add_casts);
	if(node->type == NODE_ARRAY_INITIALIZER)
	{
		if(!node->prefix || !strstr(node->prefix,"AcArray"))
		{
			const char* expr = get_expr_type(node);
			if(strstr(expr,"AcArray"))
			{
				astnode_sprintf_prefix(node,"%s %s",expr,node->prefix);
			}
		}
	}
}
void
process_precision(ASTNode* node, const ASTNode* root)
{
  TRAVERSE_PREAMBLE_PARAMS(process_precision,root);
  if(node->token == PRECISION)
  {
	node = node->parent;
	const char* id = get_node_by_token(IDENTIFIER,node->rhs)->buffer;
	const ASTNode* val = get_var_val(id, root);
	if(val == NULL) return;
	const char* precision = intern(combine_all_new(val));
	if(precision == intern("AC_SINGLE_PRECISION"))
	{
		node->lhs->buffer  = intern("single_precision");
		node->rhs = NULL;
	}
	else if(precision == intern("AC_HALF_PRECISION"))
	{
		node->lhs->buffer  = intern("half_precision");
		node->rhs = NULL;
	}
	else if(precision == intern("AC_REAL_PRECISION"))
	{
		node->lhs->buffer  = intern("real_precision");
		node->rhs = NULL;
	}
	else
	{
		fatal("Unknown precision given: %s!\n",precision);
	}
  }
}

void check_uniquenes(const ASTNode* root, const NodeType type, const char* message_name);
void
preprocess(ASTNode* root, const bool optimize_input_params)
{
  process_overrides(root);
  process_precision(root,root);

  if(duplicate_dfuncs.names.size == 0) duplicate_dfuncs = get_duplicate_dfuncs(root);
  replace_const_ints(root,const_int_values,const_ints);
  memset(&kfunc_nodes,0,sizeof(kfunc_nodes));
  memset(&kfunc_names,0,sizeof(kfunc_names));
  get_nodes(root,&kfunc_nodes,&kfunc_names,NODE_KFUNCTION);

  s_info = read_user_structs(root);
  e_info = read_user_enums(root);
  expand_allocating_types(root);
  mangle_dfunc_names(root);

  remove_extra_braces_in_arr_initializers(root);
  symboltable_reset();
  rename_scoped_variables(root,NULL,NULL);
  symboltable_reset();
  free_node_vec(&dfunc_nodes);
  free_str_vec(&dfunc_names);
  canonalize(root);


  mark_kernel_inputs(root);

  traverse_base_params params;
  memset(&params,0,sizeof(params));
  params.do_checks = true;
  traverse_base(root, 0, NULL, params);

  check_for_illegal_writes(root);
  check_for_illegal_func_calls(root);
  //We use duplicate dfuncs from gen_boundcond_kernels
  //duplicate_dfuncs = get_duplicate_dfuncs(root);
  mark_first_declarations(root);

  gen_overloads(root);
  add_casts(root);
  transform_broadcast_assignments(root);
  free_structs_info(&s_info);
  symboltable_reset();

  traverse_base(root, 0, NULL, params);

  num_fields   = count_symbols(FIELD_STR);
  gen_kernel_ifs(root,optimize_input_params);
  if(monomorphization_index == 0)
  {
  	traverse(root, 0, NULL);
  	gen_kernel_combinatorial_optimizations_and_input(root,optimize_input_params);
  	monomorphize_kernel_calls(root,get_tail_node(root));
	memset(&kfunc_nodes,0,sizeof(kfunc_nodes));
	memset(&kfunc_names,0,sizeof(kfunc_names));
  	get_nodes(root,&kfunc_nodes,&kfunc_names,NODE_KFUNCTION);
	symboltable_reset();
  	traverse(root, 0, NULL);
  }

  gen_calling_info(root);

  get_field_order(root);
  check_uniquenes(root,NODE_DFUNCTION,"function");
  check_uniquenes(root,NODE_KFUNCTION,"kernel");
  check_uniquenes(root,NODE_STENCIL,"stencil");
}

void
destroy_ast(ASTNode* root)
{
	destroy_tree(root);
}
void
gen_kfunc_info(const ASTNode* root)
{
  memset(&kfunc_nodes,0,sizeof(kfunc_nodes));
  memset(&kfunc_names,0,sizeof(kfunc_names));
  get_nodes(root,&kfunc_nodes,&kfunc_names,NODE_KFUNCTION);
  gen_calling_info(root);
}


void
gen_extra_funcs(const ASTNode* root_in, FILE* stream)
{

  	for(int i = 0; i < MAX_NESTS; ++i)
  	{
  		const unsigned initial_size = 2000;
  		hashmap_create(initial_size, &symbol_table_hashmap[i]);
  	}

	gen_global_strings();


	push(&tspecifier_mappings,INT_STR);
	push(&tspecifier_mappings,REAL_STR);
	push(&tspecifier_mappings,BOOL_STR);
	arena_pass pass;
	begin_arena_pass(&pass);
  	ASTNode* root = astnode_dup(root_in,NULL);
  	process_overrides(root);
  	s_info = read_user_structs(root);
	e_info = read_user_enums(root);
	expand_allocating_types(root);

	symboltable_reset();
	rename_scoped_variables(root,NULL,NULL);
	symboltable_reset();
	{
  		traverse_base_params params;
  		memset(&params,0,sizeof(params));
  		params.do_checks = true;
  		traverse_base(root, 0, NULL, params);
		gen_ray_names();
	}
	MAX_DFUNCS = count_symbols_type(NODE_DFUNCTION_ID);
        duplicate_dfuncs = get_duplicate_dfuncs(root);

	mark_first_declarations(root);

  	assert(root);
	gen_type_info(root);
	gen_extra_func_definitions_recursive(root,root,stream);
	free_str_vec(&duplicate_dfuncs.names);
	free_int_vec(&duplicate_dfuncs.counts);
  	free_structs_info(&s_info);
	end_arena_pass(&pass,root);

}


void
stencilgen(ASTNode* root)
{
  //const size_t num_profiles = count_symbols(PROFILE);

  // Device constants
  // gen_dconsts(root, stream);

  // Stencils

  // Stencil generator
  FILE* stencilgen = fopen(STENCILGEN_HEADER, "w");
  assert(stencilgen);

  fprintf(stencilgen,
          "#pragma once\n\n"
          // System includes
          "#include <stdbool.h>\n"
          "#include <stddef.h>\n\n"
          // Project includes
          "#include \"acreal.h\"\n"
          "#include \"builtin_enums.h\"\n"
          // Non self-contained includes
          "#include \"user_defines.h\"\n\n");

  // Stencil ops

  { // Unary 
    fprintf(stencilgen, "static const char* "
                        "stencil_unary_ops[NUM_STENCILS] = {");
    for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
      const Symbol symbol = symbol_table[i];
       if(symbol.tspecifier == STENCIL_STR) {
	      if(symbol.tqualifiers.size == 1 && symbol.tqualifiers.data[0] == intern("exp_sum"))
	      {
        	fprintf(stencilgen, "\"exp\",");
	      }
	      else
        	fprintf(stencilgen, "\"val\",");
      }
    }
    fprintf(stencilgen, "};");
  }

  { // Binary
    fprintf(stencilgen, "static const char* "
                        "stencil_binary_ops[NUM_STENCILS] = {");
    for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
      const Symbol symbol = symbol_table[i];
       if(symbol.tspecifier == STENCIL_STR) {
	      if(symbol.tqualifiers.size)
	      {
		if(symbol.tqualifiers.size > 1)
		{
			fprintf(stderr,"Stencils are supported only with a single type qualifier\n");
			exit(EXIT_FAILURE);
		}
		if(symbol.tqualifiers.data[0] == intern("exp_sum") || symbol.tqualifiers.data[0] == intern("pair_sum"))
		{
        		fprintf(stencilgen, "\"sum\",");
		}
		else
		{
        		fprintf(stencilgen, "\"%s\",",symbol.tqualifiers.data[0]);
		}
	      }
	      else
        	fprintf(stencilgen, "\"sum\",");
      }
    }
    fprintf(stencilgen, "};");
  }

  { // Pair stencils: operate on two fields, sum_i w_i * a(p_i) * b(p_i)
    fprintf(stencilgen, "static const bool "
                        "stencil_is_pair[NUM_STENCILS] = {");
    for (size_t i = 0; i < num_symbols[current_nest]; ++i) {
      const Symbol symbol = symbol_table[i];
      if(symbol.tspecifier == STENCIL_STR)
        fprintf(stencilgen, "%s,", str_vec_contains(symbol.tqualifiers,intern("pair_sum")) ? "true" : "false");
    }
    fprintf(stencilgen, "};");
  }

  // Stencil coefficients
  char* stencil_coeffs;
  size_t file_size;
  FILE* stencil_coeffs_fp = open_memstream(&stencil_coeffs, &file_size);
  //Fill symbol table
  traverse(root,
           NODE_VARIABLE_ID | NODE_DCONST | NODE_VARIABLE | NODE_FUNCTION |
               NODE_HOSTDEFINE | NODE_NO_OUT | NODE_FUNCTION_ID,
           stencil_coeffs_fp);
  fflush(stencil_coeffs_fp);

  	fprintf(stencilgen, "static char* "
                      "dynamic_coeffs[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT]["
                      "STENCIL_WIDTH] = { %s };\n", stencil_coeffs);
  	fprintf(stencilgen, "static char* "
                      "stencils[NUM_STENCILS][STENCIL_DEPTH][STENCIL_HEIGHT]["
                      "STENCIL_WIDTH] = {");
  traverse(root,
           NODE_VARIABLE_ID | NODE_DCONST | NODE_VARIABLE | NODE_FUNCTION |
               NODE_HOSTDEFINE | NODE_NO_OUT | NODE_FUNCTION_ID,
           stencilgen);
  fprintf(stencilgen, "};");
  fclose(stencilgen);
}

void
gen_analysis_stencils(FILE* stream)
{
  string_vec stencil_names = get_names(STENCIL_STR);
  for (size_t i = 0; i < stencil_names.size; ++i)
  {
    const Symbol* sym = get_symbol(NODE_FUNCTION_ID, stencil_names.data[i], STENCIL_STR);
    if(sym && str_vec_contains(sym->tqualifiers,intern("pair_sum")))
    {
      // For the analysis a pair stencil looks like the stencil was called on both fields (see mark_pair_stencil_call)
      fprintf(stream,"AC_ANALYSIS_SHARED AcReal %s(const Field& field_a, const Field& field_b)"
             "{mark_pair_stencil_call(stencil_%s,field_a,field_b);return AcReal(1.0);};\n",
             stencil_names.data[i], stencil_names.data[i]);
      continue;
    }
    fprintf(stream,"AC_ANALYSIS_SHARED AcReal %s(const Field& field_in)"
           "{if((int)field_in < 0 || (int)field_in >= NUM_ALL_FIELDS) return AcReal(1.0); ac_mark_stencil_call(stencils_accessed[field_in][stencil_%s]);return AcReal(1.0);};\n",
           stencil_names.data[i], stencil_names.data[i]);
    fprintf(stream,"AC_ANALYSIS_SHARED AcReal %s_profile(const Profile& profile_in)"
           "{stencils_accessed[NUM_ALL_FIELDS+profile_in][stencil_%s] |= (1 | AC_STENCIL_CALL);return AcReal(1.0);};\n",
           stencil_names.data[i], stencil_names.data[i]);
  }
  free_str_vec(&stencil_names);

  string_vec ray_names = get_names(RAYTRACE_STR);
  for (size_t i = 0; i < ray_names.size; ++i)
  {
    fprintf(stream,"AC_ANALYSIS_SHARED AcReal incoming_%s(const Field& field_in)"
           "{incoming_ray_value_accessed[field_in][ray_%s] |= 1;return AcReal(1.0);};\n",
           ray_names.data[i], ray_names.data[i]);
    fprintf(stream,"AC_ANALYSIS_SHARED AcReal outgoing_%s(const Field& field_in)"
           "{outgoing_ray_value_accessed[field_in][ray_%s] |= 1;return AcReal(1.0);};\n",
           ray_names.data[i], ray_names.data[i]);
  }
  free_str_vec(&ray_names);
}

//These are the same for mem_accesses pass and normal pass
void
gen_output_files(ASTNode* root)
{
  process_overrides(root);
  //TP: Get number of run_const variable by skipping overrides
  {
  	traverse_base_params params;
  	memset(&params,0,sizeof(traverse_base_params));
  	params.return_on  = NODE_ASSIGN_LIST;
  	traverse_base(root, NODE_ASSIGN_LIST, NULL, params);
  }
  num_profiles = count_profiles();
  s_info = read_user_structs(root);
  e_info = read_user_enums(root);
  symboltable_reset();


  traverse(root, 0, NULL);

  {
  	FILE* fp = fopen("user_typedefs.h","w");
	fprintf(fp,"#include \"func_attributes.h\"\n");
	fclose(fp);
  }
  gen_user_enums();
  gen_user_structs();
  gen_user_defines(root, "user_defines.h");
  gen_kernel_structs(root);
  stencilgen(root);
  gen_user_kernels(false);
  gen_user_kernels(true);
  FILE *fp = fopen("user_typedefs.h","a");
  fprintf(fp,"typedef enum{\n");
  string_vec datatypes = get_all_datatypes();
  for (size_t i = 0; i < datatypes.size; ++i)
  {
	const char* define_name = convert_to_define_name(datatypes.data[i]);
	const char* uppr_name =       strupr(define_name);
	fprintf(fp,"  AC_%s_TYPE,\n",uppr_name);
  }
  free_str_vec(&datatypes);
  fprintf(fp,"  AC_PROF_TYPE\n");
  fprintf(fp,"} AcType;\n\n");
  fclose(fp);

  FILE* analysis_stencils = fopen("analysis_stencils.h", "w");
  gen_analysis_stencils(analysis_stencils);
  fclose(analysis_stencils);


}
bool
eliminate_conditionals_base(ASTNode* node, const bool gen_mem_accesses, int if_counter)
{
	if(node == NULL) return false;
	bool res = false;
	if(node->token == SELECTION_STATEMENT) if_counter = 0;
	if(node->lhs)
		res |= eliminate_conditionals_base(node->lhs,gen_mem_accesses,if_counter);
	if(node->type & NODE_IF)
	{
		++if_counter;
		const bool head_always_taken = primary_expr_is_true(node->lhs) && if_counter == 1;
		const bool is_known = node->is_constexpr || head_always_taken;
		if(is_known)
		{
			const bool is_executed = is_executed_id(node->id);
			const bool is_elif = get_node_by_token(ELIF,node->parent->lhs)  != NULL;
			const ASTNode* selection_statement = get_parent_node_by_token(SELECTION_STATEMENT,node);
			if(is_executed || head_always_taken)
			{
				//TP: now we know that this constexpr conditional is taken
				//TP: this means that its condition has to be always true given its constexpr nature, thus if the previous conditionals were not taken this is always taken
				//TP: since we iterate the conditionals in order we can remove the conditionals on the right that can not be taken
				node->rhs->rhs = NULL;
				//TP: if is not elif this is the base case and there is only a single redundant check left
				if(!is_elif)
				{
					node->rhs->lhs->parent = node->parent->parent;
					ASTNode* statement = selection_statement->parent;
					statement->lhs = node->rhs->lhs;
				}
				node->type ^= NODE_IF;
				if(!gen_mem_accesses)
				{
					ASTNode* if_scope = (ASTNode*)get_node(NODE_BEGIN_SCOPE,node);
					if(!if_scope)
					{
						fatal("No if scope: %s!\n",combine_all_new(node));
					}
					if_scope->prefix = NULL;
					if_scope->postfix= NULL;
					if_scope->type = NODE_UNKNOWN;
				}
				return true;
			}
			else
			{
				const bool has_more_cases = node->rhs && node->rhs->rhs && node->rhs->rhs->lhs->token == ELIF;
				if(has_more_cases)
				{
					ASTNode* elif = node->rhs->rhs;
					ASTNode* elif_if_statement = elif->rhs;
					elif_if_statement->parent = node->parent;
					node->parent->rhs = elif_if_statement;
				}
				//Else is the only possibility take it
				else if(if_counter == 1 && node->rhs && node->rhs->rhs && node->rhs->rhs->lhs->token == ELSE)
				{
					ASTNode* else_node = node->rhs->rhs;
					ASTNode* statement = node->parent->parent;
					//TP: take out potential else ifs
					statement->rhs = NULL;
					statement->lhs = else_node->rhs;
					if(!else_node->rhs)
					{
						fatal("No rhs for else: %s\n",combine_all_new(else_node));
					}
					if(!gen_mem_accesses)
					{
						ASTNode* else_scope = (ASTNode*)get_node(NODE_BEGIN_SCOPE,else_node->rhs);
						if(!else_scope)
						{
							fatal("No scope for else: %s\n",combine_all_new(else_node));
						}
						if(else_scope)
						{
							else_scope->prefix= NULL;
							else_scope->postfix = NULL;
							else_scope->type = NODE_UNKNOWN;
						}
					}
					else_node->rhs->parent = statement;
				}
				//Conditional with only a single case that is not taken, simply remove the whole conditional
				else if(if_counter == 1)
				{
					ASTNode* statement = selection_statement->parent;
					if(!selection_statement->parent)
					{
						fatal("No statement when removing leftover conditional!\n");
					}
					statement->lhs = NULL;
				}
				else
				{
					return res;
				}
				//node->type ^= NODE_IF;
				return true;
			}
		}
	}
	if(node->rhs)
		res |= eliminate_conditionals_base(node->rhs,gen_mem_accesses,if_counter);
	return res;

}
bool
eliminate_conditionals(ASTNode* node, const bool gen_mem_accesses)
{
	bool process = true;
	bool eliminated_something = false;
	while(process)
	{
		const bool eliminated_something_this_round = eliminate_conditionals_base(node,gen_mem_accesses,0);
		process = eliminated_something_this_round;
		eliminated_something = eliminated_something || eliminated_something_this_round;
	}
	return eliminated_something;
}


void
clean_stream(FILE* stream)
{
	if(freopen(NULL,"w",stream) == NULL) fatal("Was not able to clean stream!\n");
}



void
check_array_dim_identifiers(const char* id, const ASTNode* node)
{
	if(node->lhs) check_array_dim_identifiers(id,node->lhs);
	if(node->rhs) check_array_dim_identifiers(id,node->rhs);

	if(node->type & NODE_BINARY_EXPRESSION && node->rhs && node->rhs->lhs && get_node_by_token(IDENTIFIER,node))
		fatal(
				"Only arithmetic expressions consisting of const integers allowed in global array dimensions\n"
				"Wrong expression (%s) in dimension of variable: %s\n\n"
				,combine_all_new(node),id
		);
	if(node->token != IDENTIFIER)     return;
	if(node->type  & NODE_MEMBER_ID) return;
	if(!node->buffer) return;
	const bool is_int_var = check_symbol(NODE_VARIABLE_ID,node->buffer,INT_STR,0) || check_symbol(NODE_VARIABLE_ID,node->buffer,INT3_STR,0);
	if(!is_int_var)
		fatal(
			"Only dconst and const integer variables allowed in array dimensions\n"
			"Wrong dimension (%s) for variable: %s\n\n"
			,node->buffer,id
		);

}
void
check_array_dimensions(const char* id, const ASTNode* node)
{
	if(node->lhs) check_array_dimensions(id,node->lhs);
	if(node->rhs) check_array_dimensions(id,node->rhs);

	if(!(node->type & NODE_ARRAY_ACCESS)) return;
	check_array_dim_identifiers(id,node->rhs);
}
void
check_global_array_dimensions(const ASTNode* node)
{
	TRAVERSE_PREAMBLE(check_global_array_dimensions);
	if(!(node->type & NODE_DECLARATION)) return;
	if(!(node->type & NODE_GLOBAL)) return;
	node_vec vars = get_nodes_in_list(node->rhs);
	for(size_t i = 0; i < vars.size; ++i)
	{
		const ASTNode* first_access = get_node(NODE_ARRAY_ACCESS,vars.data[i]);
		if(!first_access) continue;
		check_array_dimensions(get_node_by_token(IDENTIFIER,first_access->lhs)->buffer, first_access);
	}
	free_node_vec(&vars);
}

void
debug_prints(const ASTNode* node)
{
	(void) node;
	/**
	TRAVERSE_PREAMBLE(debug_prints);
	if(node->type == NODE_ASSIGNMENT)
	{
		if(strstr(combine_all_new(node), "uu_addition"))
			printf("HMM: %s\n",combine_all_new(node));
	}
	**/
}
void
print_nested_ints(FILE* fp, size_t x, size_t y, size_t z, size_t dims, const int val)
{
    for (size_t i = 0; i < x; ++i)
    {
      if(dims >= 3) fprintf(fp,"{");
      for (size_t j = 0; j < y; ++j)
      {
        if(dims >= 2) fprintf(fp,"{");
        for (size_t k = 0; k < z; ++k)
          fprintf(fp, "%d,",val);
      	if(dims >= 2) fprintf(fp,"}%s",j+1 != y ? "," : "");
      }
      if(dims >= 3) fprintf(fp,"}%s",i+1 != x ? "," : "");
    }
}

void
print_nested_ones(FILE* fp, size_t x, size_t y, size_t z, size_t dims)
{
	print_nested_ints(fp,x,y,z,dims,1);
}

//TP: declares the 3d array name[x][y][z] = val for all entries without spelling out every entry as an initializer.
//    The dense initializers (e.g. ~17MB of text for stencils_accessed) made the compilation of the files including stencil_accesses.h
//    (stencilgen.c in the analysis phase) take more time.
//    Zero is the default value of a static array so it needs no initializer at all and other values are written by a constructor.
//    Works both in C and C++.
static void
print_uniform_3d_int_array(FILE* fp, const char* name, const char* dims, size_t x, size_t y, size_t z, const int val)
{
	fprintf(fp, "static int %s %s __attribute__((unused));\n", name, dims);
	if(val == 0) return;
	fprintf(fp,
		"__attribute__((constructor)) __attribute__((unused)) static void ac_init_%s(void) {\n"
		"  for(size_t i = 0; i < sizeof(%s)/sizeof(int); ++i) ((int*)%s)[i] = %d;\n"
		"}\n\n",
		name, name, name, val);
}

static const char*
get_compiler(const bool cxx_compiler)
{
  static bool compilers_checked = false;

  static bool gcc_not_available = false;
  static bool cc_not_available = false;

  if (!compilers_checked) {
    gcc_not_available = system("gcc --version > /dev/null");
    cc_not_available  = system("cc --version > /dev/null");
    compilers_checked = true;
  }

  if (!gcc_not_available) {
    if (cxx_compiler)
      return "g++";
    return "gcc";
  }

  if (!cc_not_available) {
    if (cxx_compiler)
      return "CC";
    return "cc";
  }
  fatal("%s", "Unable to find a C/C++ compiler to preprocess and compile!!\n");
  return NULL;
}

void
gen_stencils(const bool gen_mem_accesses, const bool optimize_mem_accesses, FILE* stream)
{
  const int AC_STENCIL_CALL = (1 << 2);
  const size_t num_stencils = count_symbols(STENCIL_STR);
  const size_t num_rays     = count_symbols(RAYTRACE_STR);
  if (gen_mem_accesses || !optimize_mem_accesses) {
    FILE* tmp = fopen("stencil_accesses.h", "w+");
    assert(tmp);

    fprintf(tmp, "#pragma once\n\n");
    fprintf(tmp, "#include <string.h>\n\n");

    fprintf(tmp,
            "static int "
            "previous_accessed [NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,num_fields+num_profiles,2);
    fprintf(tmp, "};\n");

    print_uniform_3d_int_array(tmp,"incoming_ray_value_accessed","[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1]",
		    num_kernels,num_fields+num_profiles,num_rays+1,0);

    print_uniform_3d_int_array(tmp,"outgoing_ray_value_accessed","[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_RAYS+1]",
		    num_kernels,num_fields+num_profiles,num_rays+1,0);

    print_uniform_3d_int_array(tmp,"stencils_accessed","[NUM_KERNELS][NUM_ALL_FIELDS+NUM_ALL_PROFILES][NUM_STENCILS]",
		    num_kernels,num_fields+num_profiles,num_stencils,AC_STENCIL_CALL);

    // No info about which fields the PairSum stencils are called on (OPTIMIZE_MEM_ACCESSES is required for them)
    fprintf(tmp,"static const int pair_stencil_calls[][4] __attribute__((unused)) = {{-1,-1,-1,-1}};\n");
    fprintf(tmp,"static const int num_pair_stencil_calls __attribute__((unused)) = 0;\n");

    fprintf(tmp,
            "static int "
            "write_called [NUM_KERNELS][NUM_ALL_FIELDS] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,num_fields,2);
    fprintf(tmp, "};\n");

    fprintf(tmp,
            "static int "
            "write_complex_called [NUM_KERNELS][NUM_COMPLEX_FIELDS+1] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,num_complex_fields+1,2);
    fprintf(tmp, "};\n");

    fprintf(tmp,
            "static int "
            "value_complex_called [NUM_KERNELS][NUM_COMPLEX_FIELDS+1] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,num_complex_fields+1,2);
    fprintf(tmp, "};\n");

    fprintf(tmp,
            "static int "
            "write_called_profile [NUM_KERNELS][NUM_ALL_PROFILES+1] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,num_profiles+1,2);
    fprintf(tmp, "};\n");

    fprintf(tmp,
            "static int "
            "reduced_profiles [NUM_KERNELS][NUM_ALL_PROFILES+1] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,num_profiles+1,2);
    fprintf(tmp, "};\n");

    fprintf(tmp,
            "static int "
            "read_profiles [NUM_KERNELS][NUM_ALL_PROFILES+1] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,num_profiles+1,2);
    fprintf(tmp, "};\n");

    fprintf(tmp,
	    "static int "
	    "reduced_reals [NUM_KERNELS][NUM_REAL_OUTPUTS+1] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,count_variables(REAL_STR,OUTPUT_STR)+1,2);
    fprintf(tmp, "};\n");

    fprintf(tmp,
	    "static int "
	    "reduced_ints [NUM_KERNELS][NUM_INT_OUTPUTS+1] __attribute__((unused)) = {");
    print_nested_ones(tmp,1,num_kernels,count_variables(INT_STR,OUTPUT_STR)+1,2);
    fprintf(tmp, "};\n");
    if(AC_DOUBLE_PRECISION)
    {
    	fprintf(tmp,
    	        "static int "
    	        "reduced_floats[NUM_KERNELS][NUM_FLOAT_OUTPUTS+1] __attribute__((unused)) = {");
    	print_nested_ones(tmp,1,num_kernels,count_variables(FLOAT_STR,OUTPUT_STR)+1,2);
    	fprintf(tmp, "};\n");
    }

    fprintf(tmp, "const bool has_mem_access_info __attribute__((unused)) = false;\n");
    fclose(tmp);
  }
  /*
  else {
    FILE* tmp = fopen("stencil_accesses.h", "r");
    if (!tmp) {
      tmp = fopen("stencil_accesses.h", "w+");
      assert(tmp);
      fprintf(tmp,
              "static int "
              "stencils_accessed[NUM_KERNELS][NUM_ALL_FIELDS][NUM_STENCILS] = {");
      for (size_t i = 0; i < num_kernels; ++i)
        for (size_t j = 0; j < num_fields; ++j)
          for (size_t k = 0; k < num_stencils; ++k)
            fprintf(tmp, "[%lu][%lu][%lu] = 1,", i, j, k);
      fprintf(tmp, "};");
    }
    fclose(tmp);
  }
  */

  char build_cmd[4096];
  const int block_size = gen_mem_accesses ? 1 : 4;
  snprintf(build_cmd, 4096,
           "%s " ACC_HELPER_COMPILE_FLAGS " -Wfatal-errors -Wall -Wextra -Wdouble-promotion "
           "-DIMPLEMENTATION=%d "
           "-DMAX_THREADS_PER_BLOCK=%d "
           "-Wfloat-conversion -Wshadow -I. -I %s %s -lm "
	   "-DAC_USE_HIP=%d "
	   "-DAC_DOUBLE_PRECISION=%d "
	   "-DBUFFERED_REDUCTIONS=%d "
	   "-DAC_CPU_BUILD=%d "
	   "-DXBLOCK_SIZE=%d "
	   "-DYBLOCK_SIZE=%d "
	   "-DZBLOCK_SIZE=%d "
           "-o %s",
           get_compiler(false),IMPLEMENTATION, MAX_THREADS_PER_BLOCK, 
	   ACC_RUNTIME_API_DIR,
	   STENCILGEN_SRC,HIP_ON,AC_DOUBLE_PRECISION,
	   BUFFERED_REDUCTIONS,
	   AC_CPU_BUILD | gen_mem_accesses,
	   block_size,block_size,block_size,
           STENCILGEN_EXEC);

  const int retval = system(build_cmd);

  if (retval == -1) {
    while (1)
      fprintf(stderr,
              "Catastrophic error: could not compile the stencil generator.\n");
    assert(retval != -1);
    exit(EXIT_FAILURE);
  }

  // Generate stencil definitions
  char stencilgen_cmd[BUFSIZ] = {0};
  snprintf(stencilgen_cmd, BUFSIZ, "./%s %s", STENCILGEN_EXEC, gen_mem_accesses ? "-definitions-analysis": "-definitions-kernels");
  FILE* proc = popen(stencilgen_cmd, "r");
  assert(proc);

  opendir("ac_kernels");
  if (errno == ENOENT) {
    mkdir("ac_kernels", S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH);
  }
  FILE *tmp = gen_mem_accesses ? NULL : fopen("./ac_kernels/stencils.cu", "w");
if (!gen_mem_accesses) {
		assert(tmp != NULL);
	fprintf(tmp, "#include \"user_kernel.h\"\n\n");
	}
  char buf[4096] = {0};
  while (fgets(buf, sizeof(buf), proc))
    fprintf(gen_mem_accesses ? stream : tmp, "%s", buf);
  if (!gen_mem_accesses)
    fclose(tmp);

  pclose(proc);
}

char**
get_dfunc_strs(const ASTNode* root, const traverse_base_params params)
{
  char** dfunc_strs = malloc(sizeof(char*)*num_dfuncs);
  FILE* dfunc_fps[num_dfuncs];
  const ASTNode* dfunc_heads[num_dfuncs];
  size_t sizeloc;
  for(size_t i = 0; i < num_dfuncs; ++i)
  {

	const Symbol* dfunc_symbol = get_symbol_by_index(NODE_DFUNCTION_ID,i,0);
	dfunc_heads[i] = (dfunc_symbol) ? find_dfunc_start(root,dfunc_symbol->identifier) : NULL;
  }
  symboltable_reset();
  traverse(root, NODE_DCONST | NODE_VARIABLE | NODE_FUNCTION | NODE_DFUNCTION_ID | NODE_STENCIL | NODE_NO_OUT, NULL);
  for(size_t i = 0; i < num_dfuncs; ++i)
  {
  	dfunc_fps[i] =  open_memstream(&dfunc_strs[i], &sizeloc);
	if(dfunc_heads[i])
  		traverse_base(dfunc_heads[i],
  	           NODE_DCONST | NODE_VARIABLE | NODE_STENCIL | NODE_KFUNCTION |
  	               NODE_HOSTDEFINE | NODE_NO_OUT,
  	           dfunc_fps[i],params);
	else
		fprintf(dfunc_fps[i],"%s","");
  	fflush(dfunc_fps[i]);
	fclose(dfunc_fps[i]);
	//TP: the inline qualifier is printed in place of the auto of the lambda (glued to the name)
	const char* s = dfunc_strs[i];
	while(isspace((unsigned char)*s)) ++s;
	if(dfunc_heads[i] && has_qualifier(dfunc_heads[i],INLINE_STR) && !strncmp(s,"inline",6))
	{
		s += 6;
		while(*s == ' ') ++s;
		char* fixed = NULL;
		const bool has_auto = !strncmp(s,"auto",4) && !(isalnum((unsigned char)s[4]) || s[4] == '_');
		my_asprintf(&fixed,"%s%s",has_auto ? "" : "auto ",s);
		free(dfunc_strs[i]);
		dfunc_strs[i] = fixed;
	}
  }
  return dfunc_strs;
}

const char*
get_cached_var_name(const int cache_index)
{
	return sprintf_intern("cached_value_%d",cache_index);
}

void
cache_func_calls_in_function(ASTNode* node, string_vec* cached_calls_expr, node_vec* cached_calls)
{
	if(node->lhs)
		cache_func_calls_in_function(node->lhs,cached_calls_expr,cached_calls);

	if(node->type & NODE_FUNCTION_CALL && node->lhs && get_node_by_token(IDENTIFIER,node->lhs) && node->rhs)
	{
		const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
		if(!strcmp(func_name,"value_AC_MANGLED_NAME__FieldARRAY") || !strcmp(func_name,"value_AC_MANGLED_NAME__Field3ARRAY"))
		{
			if(all_identifiers_are_const(node->rhs))
			{
				const char* call = intern(combine_all_new(node));
				int cache_index = str_vec_get_index(*cached_calls_expr,call);
				if(cache_index == -1)
				{
					push(cached_calls_expr,call);	
					push_node(cached_calls,node);	
					cache_index = cached_calls->size-1;
				}
				replace_node(node,create_primary_expression(get_cached_var_name(cache_index)));

			}
		}
	}
	if(node->rhs)
		cache_func_calls_in_function(node->rhs,cached_calls_expr,cached_calls);
}
//TP: for now only cache func calls of value(arr) where arr is an array of Field3 or Field.
//TP: the motivation is that since you can have arbitrary amount of (field_arr + arr_2 ...) where you always call value(field_arr) seems wasteful to create the array each time even though it is exactly the same
void
cache_func_calls(ASTNode* node)
{
	TRAVERSE_PREAMBLE(cache_func_calls);
	if(!node->rhs) return;
	if(!node->rhs->rhs) return;
	if(!node->rhs->rhs->lhs) return;
	if(node->type & NODE_FUNCTION && node->rhs->rhs->lhs)
	{
		string_vec cached_calls_expr = VEC_INITIALIZER;
		node_vec   cached_calls      = VEC_INITIALIZER;
		ASTNode* head = node->rhs->rhs->lhs;
		while(head->lhs && head->lhs->type & NODE_STATEMENT_LIST_HEAD) head = head->lhs;
		cache_func_calls_in_function(node, &cached_calls_expr, &cached_calls);
		for(size_t i = 0; i < cached_calls.size; ++i)
		{
			const char* type = get_expr_type((ASTNode*)cached_calls.data[i]) ? sprintf_intern("%s%s",
					get_expr_type((ASTNode*)cached_calls.data[i]), should_be_reference(cached_calls.data[i]) ? "&" : "")
				: NULL;
			ASTNode* res = create_assignment(
								create_declaration(get_cached_var_name(i),type,CONST_STR),
								cached_calls.data[i],
								"="
							);
			push_to_statement_list(head,res);
		}
		free_str_vec(&cached_calls_expr);
		free_node_vec(&cached_calls);
	}
}
void
rename_kernels(ASTNode* node)
{
	TRAVERSE_PREAMBLE(rename_kernels);
	if(node->type & NODE_KFUNCTION || node->type & NODE_FUNCTION_CALL)
	{
		ASTNode* id_node = get_node_by_token(IDENTIFIER,node->lhs);
		if(!id_node) return;
		if(!check_symbol(NODE_FUNCTION_ID,id_node->buffer,KERNEL_STR,0)) return;
		astnode_sprintf(id_node,"AC_ANALYSIS_%s",id_node->buffer);
		printf("RENAMED\n");
	}
}
void replace_write_calls(ASTNode* node, const ASTNode* decl_node)
{
	TRAVERSE_PREAMBLE_PARAMS(replace_return_nodes,decl_node);
	if(!is_return_node(node)) return;
	replace_node(node,create_assignment(decl_node,node->rhs,EQ_STR));
}


void
check_uniquenes(const ASTNode* root, const NodeType type, const char* message_name)
{
	node_vec nodes = VEC_INITIALIZER;
	string_vec names = VEC_INITIALIZER;
	get_nodes(root,&nodes,&names,type);
	for(size_t i = 0; i < names.size; ++i)
	{
		for(size_t j = 0; j < names.size; ++j)
		{
			if(i == j) continue;
			if(names.data[i] == names.data[j])
				fatal("multiple definitions of %s: %s\n",message_name,names.data[i]);

		}
	}


}

void
add_tracing_to_conditionals(ASTNode* node)
{
	TRAVERSE_PREAMBLE(add_tracing_to_conditionals);
	if(!(node->type & NODE_IF)) return;
	if(!node->rhs) return;
	if(!node->rhs->lhs) return;
	if(node->rhs->lhs->type & NODE_BEGIN_SCOPE)
		astnode_sprintf_prefix(node->rhs->lhs,"{executed_nodes.push_back(%d);",node->id);
}
void
generate_executed_nodes(ASTNode* root, bool gen_mem_accesses, FILE* stream)
{
  fflush(stream);
  //This is used to eliminate known constexpr conditionals
  //TP: for now set code elimination off
  //bool eliminated_something = false;
  bool eliminated_something = true;

  gen_constexpr_info(root,gen_mem_accesses);
  get_executed_nodes(0);
  while(eliminated_something)
  {
  	eliminated_something = eliminate_conditionals(root,gen_mem_accesses);
  	gen_constexpr_info(root,gen_mem_accesses);
  }
  remove_dead_writes(root);

  clean_stream(stream);
  symboltable_reset();
  traverse(root,
   NODE_DCONST | NODE_VARIABLE | NODE_STENCIL | NODE_DFUNCTION |
       NODE_HOSTDEFINE | NODE_NO_OUT,
   stream);
  fflush(stream);
}
bool
is_for_iteration_statement(const ASTNode* node)
{
	if(node->lhs && node->lhs->lhs && node->lhs->lhs->token == FOR) return true;
	return false;
}
void
replace_variable_with_constant_int(ASTNode* node,const char* old, const char* new)
{
	TRAVERSE_PREAMBLE_PARAMS(replace_variable_with_constant_int,old,new);
	if(node->buffer && node->buffer == old) 
	{
		node->buffer = new;
		node->token = NUMBER;
	}
}
bool only_ints(const ASTNode* node)
{
	bool res = true;
	if(node->lhs)
	{
		res &= only_ints(node->lhs);
	}
	if(node->rhs)
	{
		res &= only_ints(node->rhs);
	}
	if(node->type == NODE_PRIMARY_EXPRESSION)
	{
		if(node->lhs->token != NUMBER) res = false;
	}
	return res;
}
void
fold_const_int_addition(ASTNode* node)
{
	TRAVERSE_PREAMBLE(fold_const_int_addition);
	if(!node_is_binary_expr(node)) return;
	const char* op = get_node_by_token(BINARY_OP,node->rhs->lhs)->buffer;
	if(op != PLUS_STR) return;
	ASTNode* lhs_node = node->lhs;
	if(!only_ints(lhs_node)) return;
	if(!only_ints(node->rhs->rhs)) return;
	const char* lhs_res = intern(combine_all_new(lhs_node));
	if(!is_number(lhs_res)) return;
	const char* rhs_res = intern(combine_all_new(node->rhs->rhs));
	if(!is_number(rhs_res)) return;
	const int lhs_val = atoi(lhs_res);
	const int rhs_val = atoi(rhs_res);
	const char* sum = itoa(lhs_val+rhs_val);
	ASTNode* res = create_primary_expression(sum);
	replace_node(node,res);
}
#include "loop_hoisting.h"
#include "loop_fusion.h"
void
generate_fields_info(const ASTNode* root)
{
          FILE* fp = fopen("fields_info.h","w");
          gen_field_info(fp);
	  //TP: the info depending on the Profile enum order is generated here and not in user_defines.h
	  //    since like the Field order it changes once the dead profiles are known (user_defines.h is generated only once)
	  {
	  string_vec prof_types = get_prof_types();
  {
	FILE* stream = fopen("profiles_info.h","w");
  	//TP: in Profile enum order (alive profiles first, see get_profile_order)
  	fprintf(stream,"static AcProfileType prof_types[NUM_ALL_PROFILES+1] = {");
  	const int_vec profile_symbols = get_profile_symbols();
  	int_vec profile_order   = get_profile_order();
  	for (size_t profile = 0; profile < profile_order.size; ++profile)
  	  {
  	          const size_t i = profile_symbols.data[profile_order.data[profile]];
  	          if(symbol_table[i].tspecifier == intern("Profile<X>"))
  	      		    fprintf(stream,"PROFILE_X");
  	          else if(symbol_table[i].tspecifier == intern("Profile<Y>"))
  	      		    fprintf(stream,"PROFILE_Y");
  	          else if(symbol_table[i].tspecifier == intern("Profile<Z>"))
  	      		    fprintf(stream,"PROFILE_Z");
  	          else if(symbol_table[i].tspecifier == intern("Profile<XY>"))
  	      		    fprintf(stream,"PROFILE_XY");
  	          else if(symbol_table[i].tspecifier == intern("Profile<XZ>"))
  	      		    fprintf(stream,"PROFILE_XZ");
  	          else if(symbol_table[i].tspecifier == intern("Profile<YX>"))
  	      		    fprintf(stream,"PROFILE_YX");
  	          else if(symbol_table[i].tspecifier == intern("Profile<YZ>"))
  	      		    fprintf(stream,"PROFILE_YZ");
  	          else if(symbol_table[i].tspecifier == intern("Profile<ZX>"))
  	      		    fprintf(stream,"PROFILE_ZX");
  	          else if(symbol_table[i].tspecifier == intern("Profile<ZY>"))
  	      		    fprintf(stream,"PROFILE_ZY");
  	          else
  	          	fatal("Unknown profile type for: %s\n",symbol_table[i].identifier);
		  fprintf(stream,",");
  	  }
  	free_int_vec(&profile_order);
  	{int_vec tmp = profile_symbols; free_int_vec(&tmp);}
	//TP: pad by one to get rid of compiler warnings
  	fprintf(stream,"PROFILE_X};\n");
	fclose(stream);
  }
  {
	//TP: in Profile enum order (alive profiles first, see get_profile_order)
	const int_vec profile_symbols = get_profile_symbols();
	int_vec profile_order   = get_profile_order();
	fprintf(fp,"static const char* profile_names[] __attribute__((unused)) = {");
	for(size_t i = 0; i < profile_order.size; ++i)
  		fprintf(fp, "\"%s\",", symbol_table[profile_symbols.data[profile_order.data[i]]].identifier);
	fprintf(fp,"\"padding\",");
	fprintf(fp,"};\n");
  	free_int_vec(&profile_order);
  	{int_vec tmp = profile_symbols; free_int_vec(&tmp);}
  }
	  free_str_vec(&prof_types);
	  }
	  {
	  //TP: dead profiles (at the end of the Profile enum) need no reduction scratchpads
	  const size_t num_real_outputs = count_variables(REAL_STR,OUTPUT_STR);
	  const size_t num_real_scratchpads = count_alive_profiles()+num_real_outputs;
	  fprintf(fp,"\n#define  NUM_REAL_SCRATCHPADS (%zu)\n",num_real_scratchpads);
	  }

	  string_vec field_halos = get_field_halos(root);

          fprintf(fp,"static const AcInt3Param vtxbuf_run_time_halos[NUM_ALL_FIELDS] = {");
	  for(size_t i = 0; i < field_halos.size; ++i)
	  {
                  if(check_symbol(NODE_VARIABLE_ID,field_halos.data[i], INT3_STR, CONST_STR))
		  {
		  	fprintf(fp,"(AcInt3Param)0,");
		  }
		  else
		  {
		  	fprintf(fp,"%s,",field_halos.data[i]);
		  }
	  }
          fprintf(fp,"};");


          fprintf(fp,"static const int3 vtxbuf_compile_time_halos[NUM_ALL_FIELDS] = {");
	  for(size_t i = 0; i < field_halos.size; ++i)
	  {
                  if(check_symbol(NODE_VARIABLE_ID,field_halos.data[i], INT3_STR, CONST_STR))
		  {
		  	const ASTNode* val = get_var_val(field_halos.data[i], root);
		  	fprintf(fp,"%s,",combine_all_new(val));
		  }
		  else
		  {
		  	fprintf(fp,"(int3){-1,-1,-1},");
		  }
	  }
          fprintf(fp,"};");


	  string_vec field_dims = get_field_dims(root);
          fprintf(fp,"static const AcInt3Param vtxbuf_dims[NUM_ALL_FIELDS] = {");
	  for(size_t i = 0; i < field_dims.size; ++i)
	  {
		  fprintf(fp,"%s,",field_dims.data[i]);
	  }
          fprintf(fp,"};");


          fprintf(fp,"static const char* vtxbuf_dims_str[NUM_ALL_FIELDS] __attribute__((unused)) = {");
	  for(size_t i = 0; i < field_dims.size; ++i)
		  fprintf(fp,"\"%s\",",field_dims.data[i]);
          fprintf(fp,"};");

          fclose(fp);

          fp = fopen("device_fields_info.h","w");
          fprintf(fp,"static const __device__ AcInt3Param vtxbuf_device_dims[NUM_ALL_FIELDS] = {");
	  for(size_t i = 0; i < field_dims.size; ++i)
	  {
		  fprintf(fp,"%s,",field_dims.data[i]);
	  }
          fprintf(fp,"};");

          fprintf(fp,"static const __device__ AcInt3Param vtxbuf_run_time_device_halos[NUM_ALL_FIELDS] = {");
	  for(size_t i = 0; i < field_halos.size; ++i)
	  {
                  if(check_symbol(NODE_VARIABLE_ID,field_halos.data[i], INT3_STR, CONST_STR))
		  {
		  	fprintf(fp,"(AcInt3Param)0,");
		  }
		  else
		  {
		  	fprintf(fp,"%s,",field_halos.data[i]);
		  }
	  }
          fprintf(fp,"};");

          fprintf(fp,"static const __device__ int3 vtxbuf_compile_time_device_halos[NUM_ALL_FIELDS] = {");
	  for(size_t i = 0; i < field_halos.size; ++i)
	  {
                  if(check_symbol(NODE_VARIABLE_ID,field_halos.data[i], INT3_STR, CONST_STR))
		  {
		  	const ASTNode* val = get_var_val(field_halos.data[i], root);
		  	fprintf(fp,"%s,",combine_all_new(val));
		  }
		  else
		  {
		  	fprintf(fp,"(int3){-1,-1,-1},");
		  }
	  }
          fprintf(fp,"};");

	  free_str_vec(&field_halos);
	  free_str_vec(&field_dims);
	  fclose(fp);
}
void
gen_array_infos(const ASTNode* root, const bool gen_mem_accesses)
{
	  const string_vec datatypes = get_all_datatypes();

  	  FILE* fp_info = fopen("array_info.h","w");
  	  fprintf(fp_info,"\n #ifdef __cplusplus\n");
  	  fprintf(fp_info,"\n#include <array>\n");
  	  fprintf(fp_info,"typedef struct {int base; const char* member; bool from_config; bool run_const;} AcArrayLen;\n");
  	  fprintf(fp_info,"typedef struct { bool is_dconst; int num_dims; std::array<AcArrayLen,%d> dims; const char* name; bool is_alive; bool is_accessed;} array_info;\n",MAX_ARRAY_RANK);
	  gen_array_qualifiers(root);
  	  for (size_t i = 0; i < datatypes.size; ++i)
	  {
  	  	  gen_array_info(fp_info,datatypes.data[i],root);
	  }
  	  fprintf(fp_info,"\n #endif\n");
  	  fclose(fp_info);

	  //TP: !IMPORTANT! gen_array_info will temporarily update the nodes to push DEAD_STR type qualifiers to dead gmem arrays.
	  //This info is used in gen_gmem_array_declarations so they should be called after each other, maybe will simply combine them into a single function
  	  for (size_t i = 0; i < datatypes.size; ++i)
	  	gen_gmem_array_declarations(datatypes.data[i],root);
	  if(gen_mem_accesses)
	  {
		copy_file("dconst_arrays_decl.h","cpu_dconst_arrays_decl.h");
		copy_file("gmem_arrays_decl.h","cpu_gmem_arrays_decl.h");
	  }
}
static bool
nullable_str_eq(const char* a, const char* b)
{
	if(a == b) return true;
	if(!a || !b) return false;
	return !strcmp(a,b);
}
//TP: structural equality: if true the nodes generate the same code
static bool
ast_equal(const ASTNode* a, const ASTNode* b)
{
	if(a == b) return true;
	if(!a || !b) return false;
	if(a->token != b->token || a->type != b->type || a->is_constexpr != b->is_constexpr || a->no_auto != b->no_auto) return false;
	if(!nullable_str_eq(a->buffer,b->buffer) || !nullable_str_eq(a->prefix,b->prefix) || !nullable_str_eq(a->infix,b->infix) || !nullable_str_eq(a->postfix,b->postfix)) return false;
	if(!nullable_str_eq(a->expr_type,b->expr_type)) return false;
	return ast_equal(a->lhs,b->lhs) && ast_equal(a->rhs,b->rhs);
}
static void
get_optimized_kernels(ASTNode* node, node_vec* dst)
{
	if(node->type & NODE_KFUNCTION)
	{
		if(strstr(get_node(NODE_FUNCTION_ID,node)->buffer,"___optimized_")) push_node(dst,node);
		return;
	}
	if(node->lhs) get_optimized_kernels(node->lhs,dst);
	if(node->rhs) get_optimized_kernels(node->rhs,dst);
}
//TP: after code elimination many of the kernels generated for the combinations of the input params are identical,
//    e.g. if a bool input param affects only code that was eliminated as not executed.
//    For each set of identical optimized kernels of a kernel only the first one is kept: the bodies of the others are emptied
//    and user_kernels_ifs.h dispatches all of the combinations of the set to the kept kernel.
//    The empty kernels stay in the kernel enums since those are already generated, but are never launched.
static void
dedup_optimized_kernels(ASTNode* root, const combinatorial_params_info* info)
{
	node_vec kernels = VEC_INITIALIZER;
	get_optimized_kernels(root,&kernels);
	if(kernels.size == 0)
	{
		free_node_vec(&kernels);
		return;
	}
	int* representatives = malloc(sizeof(int)*MAX_KERNELS*MAX_COMBINATIONS);
	for(int i = 0; i < MAX_KERNELS*MAX_COMBINATIONS; ++i) representatives[i] = i/MAX_KERNELS;
	ASTNode** kept = calloc(MAX_KERNELS*MAX_COMBINATIONS,sizeof(ASTNode*));
	int num_removed = 0;
	for(size_t k = 0; k < kernels.size; ++k)
	{
		ASTNode* kernel = (ASTNode*)kernels.data[k];
		const char* name = get_node(NODE_FUNCTION_ID,kernel)->buffer;
		const int combination_index = get_suffix_int(name,"___optimized_");
		const int kernel_index = str_vec_get_index(info->kernels_with_input_params,remove_suffix_intern(name,"___optimized_"));
		if(kernel_index < 0 || combination_index < 0 || combination_index >= info->params.nums[kernel_index]) continue;
		//TP: never launched, see gen_assume_exclusions_base
		if(is_assume_excluded(name)) continue;
		kept[kernel_index + MAX_KERNELS*combination_index] = kernel;
	}
	for(size_t kernel_index = 0; kernel_index < info->kernels_with_input_params.size; ++kernel_index)
	{
		const char* kernel_name = info->kernels_with_input_params.data[kernel_index];
		if(strstr(kernel_name,"___optimized_") || strstr(kernel_name,"MONOMORPHIZED")) continue;
		for(int i = 0; i < info->params.nums[kernel_index]; ++i)
		{
			ASTNode* kernel = kept[kernel_index + MAX_KERNELS*i];
			if(!kernel) continue;
			for(int j = 0; j < i; ++j)
			{
				const ASTNode* candidate = kept[kernel_index + MAX_KERNELS*j];
				if(!candidate || representatives[kernel_index + MAX_KERNELS*j] != j) continue;
				if(!ast_equal(kernel->rhs,candidate->rhs)) continue;
				representatives[kernel_index + MAX_KERNELS*i] = j;
				//TP: the body is not needed anymore since the kernel is never launched
				kernel->rhs->rhs->lhs = NULL;
				++num_removed;
				break;
			}
		}
	}
	if(num_removed > 0)
	{
		FILE* fp = fopen("user_kernels_ifs.h","w");
		fclose(fp);
		gen_kernel_ifs_base(root,info->params,info->kernels_with_input_params,info->kernel_combinatorial_params,representatives);
	}
	printf("Removed %d duplicate optimized kernels out of %zu\n",num_removed,kernels.size);
	free(kept);
	free(representatives);
	free_node_vec(&kernels);
}
void
generate_minimized_code(ASTNode* root, const bool gen_mem_accesses, const combinatorial_params_info* info)
{
		//TP: known to break code TODO: fix it!
		//Breaks cosmicray sample in PC
  		//eval_conditionals(root,root);
  	      	gen_constexpr_info(root,gen_mem_accesses);
  	        bool eliminated_something = true;
  	        while(eliminated_something)
  	        {
  	        	eliminated_something = eliminate_conditionals(root,gen_mem_accesses);
  	        	remove_dead_writes(root);
  	      		gen_constexpr_info(root,gen_mem_accesses);
  	        }
		//TP: only after the elimination of the known conditionals since before it the loops are in different conditionals
		if(!getenv("AC_NO_LOOP_FUSION") && fuse_loops_and_contract_arrays(root))
		{
  	        	remove_dead_writes(root);
  	      		gen_constexpr_info(root,gen_mem_accesses);
		}
		dedup_optimized_kernels(root,info);

  	        FILE* fp = fopen("ac_minimized_code.ac.raw","w");
  	        symboltable_reset();
  	        traverse_base_params traverse_params;
  	        memset(&traverse_params,0,sizeof(traverse_base_params));
  	        traverse_params.to_DSL= true;
  	        traverse_base(root, NODE_DCONST | NODE_VARIABLE | NODE_FUNCTION | NODE_STENCIL | NODE_NO_OUT, NULL, traverse_params);
  	        char** dfunc_strs = get_dfunc_strs(root,traverse_params);
  	        for(size_t i = 0; i < num_dfuncs; ++i)
  	        {
  	              fprintf(fp,"%s\n",dfunc_strs[i]);
  	              free(dfunc_strs[i]);
  	        }
  	         free(dfunc_strs);

  	        // Kernels
  	         symboltable_reset();
  	        traverse_base(root,
  	          NODE_DCONST | NODE_VARIABLE | NODE_STENCIL | NODE_DFUNCTION |
  	              NODE_HOSTDEFINE | NODE_NO_OUT,
  	          fp,traverse_params);
  	        fclose(fp);
  	        format_source("ac_minimized_code.ac.raw","ac_minimized_code.ac");
  	        printf("Wrote minimized code in ac_minimized_code.ac\n");

  		//TP: these are redone after code elimination to get more accurate static information
		gen_calling_info(root);
}
void
empty_non_optimized_kernels(ASTNode* node, const param_combinations combinations, const string_vec user_kernels_with_input_params ,string_vec* user_kernel_combinatorial_params)
{
	TRAVERSE_PREAMBLE_PARAMS(empty_non_optimized_kernels,combinations,user_kernels_with_input_params,user_kernel_combinatorial_params);
	if(!(node->type & NODE_KFUNCTION))
		return;
	const int kernel_index = str_vec_get_index(user_kernels_with_input_params,get_node(NODE_FUNCTION_ID,node)->buffer);
	if(kernel_index == -1)
		return;
	string_vec combination_params = user_kernel_combinatorial_params[kernel_index];
	if(combination_params.size == 0) return;
	if(combinations.nums[kernel_index] == 0) return;
	const char* func_name = get_node_by_token(IDENTIFIER,node->lhs)->buffer;
	if(strstr(func_name,"___optimized")) return;
	ASTNode* func_body = node->rhs;
	ASTNode* compound_statement = func_body->rhs;
	compound_statement->lhs = NULL;
}

void
generate(const ASTNode* root_in, FILE* stream, const bool gen_mem_accesses, const bool ELIMINATE_CONDITIONALS, const bool runtime_compilation)
{ 
  //TP: the empty kernels are those of the last pass, also if it does not generate the kernel bodies
  reset_empty_kernels();
  set_kernel_prefix(gen_mem_accesses);
  symboltable_reset();
  reset_dfunc_cache = true;
  //TP: all nodes of the pass are freed at the end of it (see ast_arena)
  arena_pass pass;
  begin_arena_pass(&pass);
  ASTNode* root = astnode_dup(root_in,NULL);

  s_info = read_user_structs(root);
  e_info = read_user_enums(root);
  gen_type_info(root);



  fold_const_int_addition(root);
  unroll_constant_loops(root);

  gen_constexpr_info(root,gen_mem_accesses);
  if(gen_mem_accesses)
  {
  	//gen_ssa_in_basic_blocks(root);
	//remove_dead_writes(root);
  }

  {
  	traverse_base_params params;
  	memset(&params,0,sizeof(params));
  	params.do_checks = true;
  	traverse_base(root, 0, NULL, params);
  }
  gen_reduce_info(root);
  gen_kernel_reduce_outputs();

  num_profiles = count_profiles();
  check_global_array_dimensions(root);
  gen_multidimensional_field_accesses_recursive(root,gen_mem_accesses,get_field_dims(root));
  gen_profile_reads(root,gen_mem_accesses);

  generate_error_messages();

  generate_fields_info(root);
  replace_communicated_field_accesses(root);
  symboltable_reset();
  traverse(root, NODE_NO_OUT, NULL);
  //Same condition as for generate_minimized_code below
  eliminate_conditionals_before_array_check = !runtime_compilation && !gen_mem_accesses && executed_nodes.size > 0 &&
                                              OPTIMIZE_MEM_ACCESSES && ELIMINATE_CONDITIONALS;
  //TP: the combinations of the input params are counted before the elimination: it can remove the only use of a param in a kernel,
  //    which would give fewer combinations than the ___optimized_N kernels were generated with
  combinatorial_params_info info = get_combinatorial_params_info(root);
  prune_inline_dfunc_definitions(root);
  if(eliminate_conditionals_before_array_check)
  {
	gen_constexpr_info(root,gen_mem_accesses);
	while(eliminate_conditionals(root,gen_mem_accesses))
		gen_constexpr_info(root,gen_mem_accesses);
  }
  //TP: after the elimination, so that the copy gen_unconditional_gmem_accesses minimizes starts from the eliminated tree
  gen_array_infos(root,gen_mem_accesses);

  // Stencils
  check_for_undeclared_functions(root,root);
  check_for_input_use_in_other_than_computesteps(root,NULL);

  gen_type_info(root);
  //TP: eliminate the known conditionals already before inlining (and again after it in generate_minimized_code),
  //    so the inlined copies of functions do not carry branches that are eliminated anyway.
  //    Gives the same result: the inlined copies keep the node ids of the function definitions,
  //    so the executed information and thus the decision is the same for the definition and all its copies.
  //    Conditionals that become known only after inlining (e.g. on parameters) are eliminated by the second round.
  cache_func_calls(root);
  inline_only_required = gen_mem_accesses;
  inline_dfuncs(root);
  inline_only_required = false;
  if(gen_mem_accesses) add_tracing_to_conditionals(root);
  gen_type_info(root);



  //TP: redo this after inlining and caching
  transform_array_assignments(root);
  transform_array_binary_ops(root);


  gen_matrix_reads(root);
  gen_constexpr_info(root,gen_mem_accesses);


  {
	string_vec tmp  = get_all_datatypes();
	push(&tmp,REAL2_STR);
	push(&tmp,REAL3_STR);
  	preprocess_array_reads(root,root,tmp,gen_mem_accesses);
	free_str_vec(&tmp);
  }

  if(!gen_mem_accesses) gen_user_taskgraphs(root);
  gen_kernel_input_params(root,info.params.vals,info.kernels_with_input_params,info.kernel_combinatorial_params,gen_mem_accesses);
  //replace_boolean_dconsts_in_optimized(root,info.params.vals,info.kernels_with_input_params,info.kernel_combinatorial_params);
  //
  ///If we are only using the optimized kernels we might as well empty the bodies of the original functions to speedup the compilation
  if(USE_ONLY_OPTIMIZED_KERNELS) empty_non_optimized_kernels(root,info.params,info.kernels_with_input_params,info.kernel_combinatorial_params);
  {
	  string_vec array_read_datatypes = str_vec_copy(primitive_datatypes);
	  push(&array_read_datatypes,COMPLEX_STR);
	  free_str_vec(&gmem_write_funcs);
	  free_str_vec(&gmem_write_arrays);
	  gen_array_reads(root,root,array_read_datatypes);
	  gen_gmem_array_possibly_written();
	  free_str_vec(&array_read_datatypes);
  }



  const bool optimize_mem_accesses = OPTIMIZE_MEM_ACCESSES && !runtime_compilation;
  if(!runtime_compilation)
  {
  	if(!gen_mem_accesses && executed_nodes.size > 0 && optimize_mem_accesses && ELIMINATE_CONDITIONALS)
  	{
		generate_minimized_code(root,gen_mem_accesses,&info);
  	}
	if(!gen_mem_accesses) fold_zero_locals(root);
	if(!gen_mem_accesses) sink_accumulators(root);

	//TP: done after possible code elimination to have the most accurate static information
        // Stencil generator
        // Compile
  	{
  	  string_vec* stencils_called = gen_stencil_calling_info(root);
  	  write_calling_info_for_stencilgen(stencils_called);
  	}
        //TP: do this at the very end to not mess with other passes
        resolve_profile_stencils(root);
        gen_stencils(gen_mem_accesses,optimize_mem_accesses,stream);

  	traverse(root, NODE_NO_OUT, NULL);
  	gen_kernel_postfixes(root,gen_mem_accesses);

  	symboltable_reset();
  	traverse(root, NODE_DCONST | NODE_VARIABLE | NODE_FUNCTION | NODE_STENCIL | NODE_NO_OUT, NULL);
	traverse_base_params params;
	memset(&params,0,sizeof(params));
  	char** dfunc_strs = get_dfunc_strs(root,params);
  	// Kernels
  	symboltable_reset();
  	gen_kernels(root, dfunc_strs, gen_mem_accesses);
  	for(size_t i = 0; i < num_dfuncs; ++i)
  		free(dfunc_strs[i]);
  	free(dfunc_strs);

  	//gen_dfunc_internal_names(root);

  	symboltable_reset();
  	traverse(root,
  	         NODE_DCONST | NODE_VARIABLE | NODE_STENCIL | NODE_DFUNCTION |
  	             NODE_HOSTDEFINE | NODE_NO_OUT,
  	         stream);
  	if(gen_mem_accesses && ELIMINATE_CONDITIONALS)
  	{
		generate_executed_nodes(root,gen_mem_accesses,stream);
  	}
  }


  free_structs_info(&s_info);
  //fuse_kernels(intern("reduce_aa_x"),intern("reduce_aa_y"),root);
  //fuse_kernels(intern("remove_aa_x"),intern("remove_aa_y"),root);
  memset(reduce_infos,0,sizeof(node_vec)*MAX_FUNCS);
  free_combinatorial_params_info(&info);
  end_arena_pass(&pass,root);
}


//TP: the kernels include the non-scalar constants once per kernel, which is needed for the actual kernels.
//The analysis kernels are compiled only for the CPU so there the includes can be done once at the top,
//which makes compiling the analysis much faster since the headers are not parsed once per kernel
static void
write_analysis_kernels(const char* src, const char* dst)
{
  const char* hoisted_includes[] = {
	  "#include \"kernel_user_non_scalar_constants.h\"",
	  "#include \"kernel_user_builtin_non_scalar_constants.h\"",
  };
  const size_t num_hoisted_includes = sizeof(hoisted_includes)/sizeof(hoisted_includes[0]);
  FILE* in  = fopen(src,"r");
  FILE* out = fopen(dst,"w");
  if(!in || !out) fatal("Could not open %s or %s\n",src,dst);
  for(size_t i = 0; i < num_hoisted_includes; ++i) fprintf(out,"%s\n",hoisted_includes[i]);
  char* line = NULL;
  size_t line_capacity = 0;
  ssize_t line_len;
  while((line_len = getline(&line,&line_capacity,in)) != -1)
  {
	  const char* start = line;
	  while(*start == ' ' || *start == '\t') ++start;
	  size_t len = line_len - (start-line);
	  while(len > 0 && isspace((unsigned char)start[len-1])) --len;
	  bool is_hoisted = false;
	  for(size_t i = 0; i < num_hoisted_includes; ++i)
		  is_hoisted |= (len == strlen(hoisted_includes[i]) && !strncmp(start,hoisted_includes[i],len));
	  if(!is_hoisted) fputs(line,out);
  }
  free(line);
  fclose(in);
  fclose(out);
}

#define STENCILACC_SPLIT_DIR "ac_analysis_kernels"
int acc_num_analysis_source_files = 1;

typedef struct
{
  size_t start;
  size_t len;
  int    file;
} analysis_kernel_span;

static int
compare_analysis_kernel_spans_by_len(const void* a, const void* b)
{
  const analysis_kernel_span* lhs = *(const analysis_kernel_span* const*)a;
  const analysis_kernel_span* rhs = *(const analysis_kernel_span* const*)b;
  if(lhs->len != rhs->len) return lhs->len < rhs->len ? 1 : -1;
  return lhs->start < rhs->start ? -1 : 1;
}

//TP: like split_user_kernels does for the CUDA kernels, splits the analysis kernels in src to at most max_files translation units in STENCILACC_SPLIT_DIR.
//    Each translation unit includes the part of STENCILACC_SRC preceding the analysis kernels followed by the common prefix of src (the hoisted includes and stencils)
//    and its subset of the kernels.
//    The analysis kernels can differ a lot in size so they are distributed greedily, largest first, to the translation unit with the least code to balance the compilation times.
//    Returns the number of translation units written
static int
split_analysis_kernels(const char* src, const int max_files)
{
  FILE* in = fopen(src,"r");
  if(!in) fatal("Could not open %s\n",src);
  fseek(in,0,SEEK_END);
  const long src_len = ftell(in);
  rewind(in);
  char* text = malloc(src_len+1);
  assert(text);
  if(fread(text,1,src_len,in) != (size_t)src_len) fatal("Could not read %s\n",src);
  text[src_len] = '\0';
  fclose(in);

  const char* kernel_start_str = "__global__ void";
  const char* first_kernel = strstr(text,kernel_start_str);
  if(!first_kernel || max_files < 2)
  {
    free(text);
    return 0;
  }
  const size_t prefix_len = first_kernel - text;

  size_t num_analysis_kernels = 0;
  for(const char* kernel = first_kernel; kernel; kernel = strstr(kernel+1,kernel_start_str)) ++num_analysis_kernels;
  analysis_kernel_span*  spans = malloc(sizeof(analysis_kernel_span)*num_analysis_kernels);
  analysis_kernel_span** sorted_spans = malloc(sizeof(analysis_kernel_span*)*num_analysis_kernels);
  assert(spans && sorted_spans);
  {
    size_t i = 0;
    for(const char* kernel = first_kernel; kernel; ++i)
    {
      const char* next = strstr(kernel+1,kernel_start_str);
      spans[i].start  = kernel - text;
      spans[i].len    = (next ? next : text + src_len) - kernel;
      sorted_spans[i] = &spans[i];
      kernel = next;
    }
  }

  const int num_files = (size_t)max_files < num_analysis_kernels ? max_files : (int)num_analysis_kernels;
  qsort(sorted_spans,num_analysis_kernels,sizeof(analysis_kernel_span*),compare_analysis_kernel_spans_by_len);
  size_t* file_sizes = calloc(num_files,sizeof(size_t));
  assert(file_sizes);
  for(size_t i = 0; i < num_analysis_kernels; ++i)
  {
    int smallest = 0;
    for(int file = 1; file < num_files; ++file)
      if(file_sizes[file] < file_sizes[smallest]) smallest = file;
    sorted_spans[i]->file = smallest;
    file_sizes[smallest] += sorted_spans[i]->len;
  }

  if(mkdir(STENCILACC_SPLIT_DIR, S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH) != 0 && errno != EEXIST)
    fatal("Could not create directory " STENCILACC_SPLIT_DIR ": %s\n",strerror(errno));
  for(int file = 0; file < num_files; ++file)
  {
    char filename[4096];
    sprintf(filename, STENCILACC_SPLIT_DIR "/analysis_kernels_%d.cpp",file);
    FILE* out = fopen(filename,"w");
    if(!out) fatal("Could not open %s\n",filename);
    fprintf(out,"#define AC_STENCIL_ACCESSES_KERNELS_ONLY 1\n");
    fprintf(out,"#include \"%s\"\n",STENCILACC_SRC);
    fwrite(text,1,prefix_len,out);
    for(size_t i = 0; i < num_analysis_kernels; ++i)
    {
      if(spans[i].file != file) continue;
      fwrite(text + spans[i].start,1,spans[i].len,out);
      fprintf(out,"\n");
    }
    fclose(out);
  }

  free(file_sizes);
  free(sorted_spans);
  free(spans);
  free(text);
  return num_files;
}

//TP: posix_spawn instead of fork since copying the page tables of the large acc process is costly
static void
run_helper_compile_commands_in_parallel(char** cmds, const int num_cmds)
{
  pid_t* pids = malloc(sizeof(pid_t)*num_cmds);
  assert(pids);
  fflush(stdout);
  fflush(stderr);
  for(int i = 0; i < num_cmds; ++i)
  {
    char* const argv[] = {(char*)"sh", (char*)"-c", cmds[i], NULL};
    const int err = posix_spawn(&pids[i], "/bin/sh", NULL, NULL, argv, environ);
    if(err) fatal("Was not able to launch %s: %s\n", cmds[i], strerror(err));
  }
  bool success = true;
  for(int i = 0; i < num_cmds; ++i)
  {
    int status;
    if(waitpid(pids[i],&status,0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
    {
      fprintf(stderr, "Failed compile command: %s\n", cmds[i]);
      success = false;
    }
  }
  free(pids);
  if(!success)
  {
    fprintf(stderr, "Catastrophic error: could not compile the stencil access generator.\n");
    exit(EXIT_FAILURE);
  }
}

void
compile_helper(const bool log)
{
  format_source("user_kernels.cu.raw","user_kernels.cu");
  copy_file("user_kernels.cu","user_kernels_backup.cu");
  write_analysis_kernels("user_kernels.cu","user_analysis_kernels.cpp");
  acc_sources_manager_flush(acc_sources_manager_singleton());

  if(log)
  {
  	printf("Compiling %s...\n", STENCILACC_SRC);
#if AC_USE_HIP
  	printf("--- USE_HIP: `%d`\n", HIP_ON);
#else
  	printf("--- USE_HIP not defined\n");
#endif
  	printf("--- ACC_RUNTIME_API_DIR: `%s`\n", ACC_RUNTIME_API_DIR);
  	printf("--- GPU_API_INCLUDES: `%s`\n", GPU_API_INCLUDES);
  }
  const char* api_includes = strlen(GPU_API_INCLUDES) > 0 ? " -I " GPU_API_INCLUDES  " " : "";
  char flags[4096];
  sprintf(flags, "%s " ACC_HELPER_COMPILE_FLAGS " -I. -I " ACC_RUNTIME_API_DIR " -I " INCL_DIR " %s -DAC_CPU_BUILD=1 -DAC_STENCIL_ACCESSES_MAIN=1 -DAC_DOUBLE_PRECISION=%d -DAC_USE_HIP=%d -DXBLOCK_SIZE=1 -DYBLOCK_SIZE=1 -DZBLOCK_SIZE=1 -std=c++1z"
  ,get_compiler(true),api_includes, AC_DOUBLE_PRECISION,HIP_ON 
  );

  //TP: compiling the analysis kernels dominates the compilation time so compile them in parallel in separate translation units
  const int num_kernel_files = split_analysis_kernels("user_analysis_kernels.cpp",acc_num_analysis_source_files);
  if(num_kernel_files > 0)
  {
    const int num_cmds = num_kernel_files+1;
    char** cmds = malloc(sizeof(char*)*num_cmds);
    assert(cmds);
    char link_cmd[4096*8];
    int link_len = sprintf(link_cmd, "%s " ACC_HELPER_COMPILE_FLAGS, get_compiler(true));
    for(int i = 0; i < num_cmds; ++i)
    {
      char src[4096];
      char obj[4096];
      if(i == 0)
      {
        sprintf(src, "%s", STENCILACC_SRC);
        sprintf(obj, STENCILACC_SPLIT_DIR "/stencil_accesses.o");
      }
      else
      {
        sprintf(src, STENCILACC_SPLIT_DIR "/analysis_kernels_%d.cpp", i-1);
        sprintf(obj, STENCILACC_SPLIT_DIR "/analysis_kernels_%d.o", i-1);
      }
      cmds[i] = malloc(strlen(flags) + strlen(src) + strlen(obj) + 128);
      assert(cmds[i]);
      sprintf(cmds[i], "%s -DAC_STENCIL_ACCESSES_SPLIT=1 -c %s -o %s", flags, src, obj);
      link_len += sprintf(link_cmd + link_len, " %s", obj);
      if(log) printf("Compile command: %s\n", cmds[i]);
    }
    sprintf(link_cmd + link_len, " -lm -o " STENCILACC_EXEC);
    run_helper_compile_commands_in_parallel(cmds, num_cmds);
    for(int i = 0; i < num_cmds; ++i) free(cmds[i]);
    free(cmds);

    if(log) printf("Link command: %s\n", link_cmd);
    const int retval = system(link_cmd);
    if (retval != 0) {
      fprintf(stderr, "Catastrophic error: could not link the stencil access generator.\n");
      fprintf(stderr, "Linker error code: %d\n",retval);
      exit(EXIT_FAILURE);
    }
  }
  else
  {
    char cmd[4096*2];
    sprintf(cmd, "%s " STENCILACC_SRC " -lm -o " STENCILACC_EXEC, flags);
    if(log)
    	printf("Compile command: %s\n", cmd);
    const int retval = system(cmd);
    if (retval != 0) {
      fprintf(stderr, "Catastrophic error: could not compile the stencil access "
                      "generator.\n");
      fprintf(stderr, "Compiler error code: %d\n",retval);
      exit(EXIT_FAILURE);
    }
  }
  if(log)
  	printf("%s compilation done\n", STENCILACC_SRC);
}

void
check_status(int status)
{
  if(status != 0)
  {
	if (WIFEXITED(status)) {
    		printf("Stencil accesses exited with status: %d\n", WEXITSTATUS(status));
	}
	else if (WIFSIGNALED(status)) {
    		printf("Stencil accesses killed by signal: %s\n", strsignal(WTERMSIG(status)));
	}
	fatal("Something went wrong during analysis: %d\n",status);
  }
}
void
get_executed_nodes(const int round)
{
	compile_helper(false);
	char dst[4096];
	sprintf(dst,"user_kernels_round_%d.cu",round);
  	format_source("user_kernels.cu",dst);
  	FILE* proc = popen("./" STENCILACC_EXEC " -C", "r");
  	assert(proc);
	check_status(pclose(proc));

  	free_int_vec(&executed_nodes);
  	FILE* fp = fopen("executed_nodes.bin","rb");
  	int size;
  	int tmp;
  	bool reading_successful = fread_errchk(&size, sizeof(int), 1, fp) == 1;
  	for(int i = 0; i < size; ++i)
  	{
  	      reading_successful &= fread_errchk(&tmp, sizeof(int), 1, fp);
  	      push_int(&executed_nodes,tmp);
  	}
	if(!reading_successful) fatal("Was not able to read executed nodes!\n");
  	fclose(fp);
	//TP: the nodes are pushed each time they are executed, so there are many duplicates
	if(executed_nodes.size)
	{
		qsort(executed_nodes.data,executed_nodes.size,sizeof(int),compare_ints);
		size_t n = 1;
		for(size_t i = 1; i < executed_nodes.size; ++i)
			if(executed_nodes.data[i] != executed_nodes.data[n-1]) executed_nodes.data[n++] = executed_nodes.data[i];
		executed_nodes.size = n;
	}
}
void
generate_mem_accesses(void)
{
  compile_helper(true);
  // Generate memory accesses to a header
  // Generate stencil accesses
  FILE* proc = popen("./" STENCILACC_EXEC " stencil_accesses.h", "r");
  assert(proc);
  check_status(pclose(proc));

  bool reading_successful = true;
  FILE* fp = fopen("user_written_fields.bin", "rb");
  written_fields = (int*)malloc(num_kernels*num_fields*sizeof(int));
  reading_successful &= fread_errchk(written_fields, sizeof(int), num_kernels*num_fields, fp);
  fclose(fp);

  fp = fopen("user_read_fields.bin", "rb");
  read_fields = (int*)malloc(num_kernels*num_fields*sizeof(int));
  reading_successful &= fread_errchk(read_fields, sizeof(int), num_kernels*num_fields, fp);
  fclose(fp);

  fp = fopen("user_field_has_stencil_op.bin", "rb");
  field_has_stencil_op = (int*)malloc(num_kernels*num_fields*sizeof(int));
  reading_successful &= fread_errchk(field_has_stencil_op, sizeof(int), num_kernels*num_fields, fp);
  fclose(fp);

  fp = fopen("user_field_has_ray_op.bin", "rb");
  field_has_ray_op = (int*)malloc(num_kernels*num_fields*sizeof(int));
  reading_successful &= fread_errchk(field_has_ray_op, sizeof(int), num_kernels*num_fields, fp);
  fclose(fp);

  fp = fopen("user_field_has_previous_call.bin", "rb");
  field_has_previous_call= (int*)malloc(num_kernels*num_fields*sizeof(int));
  reading_successful &= fread_errchk(field_has_previous_call, sizeof(int), num_kernels*num_fields, fp);
  fclose(fp);

  fp = fopen("user_read_profiles.bin","rb");
  read_profiles     = (int*)malloc(num_kernels*num_profiles*sizeof(int));
  reading_successful &= fread_errchk(read_profiles, sizeof(int), num_kernels*num_profiles, fp);
  fclose(fp);

  fp = fopen("user_reduced_profiles.bin","rb");
  reduced_profiles  = (int*)malloc(num_kernels*num_profiles*sizeof(int));
  reading_successful &= fread_errchk(reduced_profiles, sizeof(int), num_kernels*num_profiles, fp);
  fclose(fp);

  fp = fopen("user_written_profiles.bin","rb");
  written_profiles  = (int*)malloc(num_kernels*num_profiles*sizeof(int));
  reading_successful &= fread_errchk(written_profiles, sizeof(int), num_kernels*num_profiles, fp);
  fclose(fp);

  fp = fopen("user_profile_has_stencil_op.bin","rb");
  profile_has_stencil_op = (int*)malloc(num_kernels*num_profiles*sizeof(int));
  reading_successful &= fread_errchk(profile_has_stencil_op, sizeof(int), num_kernels*num_profiles, fp);
  fclose(fp);

  fp = fopen("user_reduced_reals.bin","rb");
  reduced_reals = (int*)malloc(num_kernels*count_variables(REAL_STR, OUTPUT_STR)*sizeof(int));
  reading_successful &= fread_errchk(reduced_reals, sizeof(int), num_kernels*count_variables(REAL_STR, OUTPUT_STR), fp);
  fclose(fp);

  fp = fopen("user_reduced_ints.bin","rb");
  reduced_ints = (int*)malloc(num_kernels*count_variables(INT_STR, OUTPUT_STR)*sizeof(int));
  reading_successful &= fread_errchk(reduced_ints, sizeof(int), num_kernels*count_variables(INT_STR, OUTPUT_STR), fp);
  fclose(fp);

  fp = fopen("user_reduced_floats.bin","rb");
  reduced_floats = (int*)malloc(num_kernels*count_variables(FLOAT_STR, OUTPUT_STR)*sizeof(int));
  reading_successful &= fread_errchk(reduced_floats , sizeof(int), num_kernels*count_variables(FLOAT_STR, OUTPUT_STR), fp);
  fclose(fp);

  if(!reading_successful) fatal("Was not able to read mem accesses output!\n");
}


/**
int_vec
get_read_fields(const char* func_name)
{
	int_vec res = VEC_INITIALIZER;
  	const bool has_optimization_info = has_optimization_info();
	if(!has_optimization_info) return res;
	const int kernel_index = get_symbol_index(NODE_FUNCTION_ID,func_name,KERNEL_STR);
	if(kernel_index == -1) return res;
	for(size_t i = 0; i < num_fields; ++i)
		if (read_fields[i + num_fields*kernel_index]) push_int(&res,i);
	return res;
}
**/
