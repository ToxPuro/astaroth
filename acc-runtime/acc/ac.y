%{
//#define _GNU_SOURCE
#include <assert.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <hash.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <wordexp.h>

#include "ast.h"
#include "codegen.h"
#include "create_node.h"
#include "create_node_decl.h"
#include "expr.h"
#include "source_manager.h"
#include "particle_sets.h"

extern struct hashmap_s string_intern_hashmap;
extern const char* binary_op_val;

//Id counter for Ast. 
//Declared here to make all compilation objects share a common counter.
int id_counter = 0;
ast_arena* current_ast_arena = NULL;

const char* INT_STR = NULL;
const char* TEN_STR = NULL;
const char* EXTERN_STR = NULL;
const char* EMPTY_STR = NULL;
const char* ZERO_STR = NULL;
const char* REAL_ARR_STR = NULL;
const char* INTRINSIC_STR = NULL;
const char* CHAR_PTR_STR = NULL;
const char* AC_IS_LOADED_STR = NULL;
const char* REAL_PTR_STR = NULL;
const char* BOOL_PTR_STR = NULL;
const char* FALSE_STR = NULL;
const char* TRUE_STR = NULL;
const char* REAL3_PTR_STR = NULL;
const char* FIELD3_PTR_STR = NULL;
const char* VTXBUF_PTR_STR = NULL;
const char* FIELD_PTR_STR = NULL;
const char* STENCIL_STR    = NULL;
const char* MATRIX_STR   = NULL;
const char* TENSOR_STR   = NULL;
const char* REAL2_STR    = NULL;
const char* REAL3_STR    = NULL;
const char* INT3_STR     = NULL;
const char* COMPLEX_STR = NULL;
const char* AND_STR = NULL;
const char* NEQ_STR = NULL;
const char* EQ_STR = NULL;
const char* EQUAL_STR = NULL;
const char* DOT_STR = NULL;
const char* LESS_STR = NULL;
const char* GREATER_STR  = NULL;
const char* MULT_STR = NULL;
const char* MINUS_STR = NULL;
const char* PLUS_STR = NULL;
const char* DIV_STR = NULL;
const char* LEQ_STR = NULL;
const char* GEQ_STR = NULL;
const char* MEQ_STR= NULL;
const char* AEQ_STR= NULL;
const char* MODEQ_STR= NULL;
const char* MINUSEQ_STR= NULL;
const char* DEQ_STR= NULL;
const char* PERIODIC = NULL;
const char* VALUE_STR      = NULL;
const char* OUTPUT_VALUE_STR      = NULL;
const char* DEAD_STR      = NULL;
const char* AUXILIARY_STR      = NULL;
const char* SINGLE_PRECISION_STR      = NULL;
const char* PRECISION_STR      = NULL;
const char* HALF_PRECISION_STR      = NULL;
const char* HALF_STR      = NULL;
const char* COMMUNICATED_STR      = NULL;
const char* DEVICE_ONLY_STR       = NULL;
const char* DIMS_STR = NULL;
const char* HALO_STR = NULL;
const char* FIELD_ORDER_STR = NULL;
const char* OVERRIDE_STR = NULL;
const char* CONST_STR = NULL;
const char* CONSTEXPR_STR = NULL;
const char* OUTPUT_STR = NULL;
const char* INPUT_STR = NULL;
const char* GLOBAL_STR = NULL;
const char* GLOBAL_MEM_STR = NULL;
const char* DYNAMIC_STR = NULL;
const char* INLINE_STR = NULL;
const char* UTILITY_STR = NULL;
const char* ELEMENTAL_STR = NULL;
const char* BOUNDCOND_STR = NULL;
const char* FIXED_BOUNDARY_STR = NULL;
const char* NO_SWAP_STR = NULL;
const char* RAYTRACE_STR = NULL;
const char* RUN_CONST_STR = NULL;
const char* CONST_DIMS_STR = NULL;
const char* DCONST_STR = NULL;
const char* FIELD_STR      = NULL;
const char* KERNEL_STR      = NULL;
const char* FIELD3_STR      = NULL;
const char* FIELD4_STR      = NULL;
const char* PROFILE_STR      = NULL;
const char* COMPLEX_FIELD_STR  = NULL;

bool RUNTIME_COMPILATION = false;
bool READ_OVERRIDES      = false;
bool ELIMINATE_CONDITIONALS = false;
const char* ACC_OVERRIDES_PATH = NULL;
ASTNode* root = NULL;

extern FILE* yyin;
extern char* yytext;
extern int yylineno;

int yylex();
int yyparse();
int yyerror(const char* str);
int yyget_lineno();

#define AC_INCLUDE                         "PREPROCESSOR_AC_INCLUDE"
#define AC_DEFAULT_NUM_OUTPUT_KERNEL_FILES 1

//These are used to generate better error messages in case of errors
FILE* yyin_backup;
const char* stage4_name_backup;
const char* dir_backup;

//These are used to evaluate constant int expressions 
string_vec const_ints;
string_vec const_int_values;

string_vec run_const_ints;
string_vec run_const_int_values;

string_vec const_int_arrays;
string_vec const_int_array_elems;
string_vec const_int_array_elem_values;



void
cleanup(void)
{
    if (root)
        astnode_destroy(root); // Frees all children and itself
}
ASTNode*
astnode_hostdefine(const char* buffer, const int token)
{
        ASTNode* res = astnode_create(NODE_HOSTDEFINE, NULL, NULL);
        res->token = 255 + token;

        astnode_set_prefix("#",res); 

        // Ugly hack
        const char* def_in = "hostdefine";
        const char* def_out = "define";
        assert(strlen(def_in) > strlen(def_out));
        assert(!strncmp(buffer, def_in, strlen(def_in)));


	char* tmp = strdup(buffer);
	replace_substring(tmp,def_in,def_out);
	astnode_set_buffer(tmp,res);
        astnode_set_postfix("\n", res);
	free(tmp);
	return res;
}


static void process_global_assignment(ASTNode* node, ASTNode* variable_definition,ASTNode* declaration_list);
static void process_global_array_declaration(ASTNode* variable_definition, ASTNode* declaration_list, const ASTNode* type_specifier);
static void process_global_const_int_array(ASTNode* node, const ASTNode* type_specifier);
static void process_global_const_int3(ASTNode* node);
static void set_identifier_type(const NodeType type, ASTNode* curr);
void set_identifier_prefix(const char* prefix, ASTNode* curr);
void set_identifier_infix(const char* infix, ASTNode* curr);
ASTNode* get_node_by_token(const int token, const ASTNode* node);
static inline int eval_int(ASTNode* node, const string_vec values, const string_vec names, const string_vec run_values, const string_vec run_names, const bool failure_fatal, int* error_code);
static void replace_const_ints(ASTNode* node, const string_vec values, const string_vec names);
static ASTNode* create_type_declaration(const char* tqual, const char* tspec);
static ASTNode* create_type_qualifiers(const char* tqual);
static ASTNode* create_type_qualifier(const char* tqual);
//TP: basic statement -> { statement }, with the same nodes the grammar makes for a compound statement
static ASTNode*
wrap_in_compound_statement(ASTNode* basic)
{
	ASTNode* non_selection = astnode_create(NODE_UNKNOWN, basic, NULL);
	non_selection->token = BASIC_STATEMENT;
	ASTNode* statement = astnode_create(NODE_UNKNOWN, non_selection, NULL);
	statement->token = STATEMENT;
	ASTNode* statement_list = astnode_create(NODE_STATEMENT_LIST_HEAD, statement, NULL);
	ASTNode* compound_statement = astnode_create(NODE_BEGIN_SCOPE, statement_list, NULL);
	astnode_set_prefix("{", compound_statement);
	astnode_set_postfix("}", compound_statement);
	return compound_statement;
}

bool is_directory(const char *path) {
    if(!path) return false;
    struct stat statbuf;
    if (stat(path, &statbuf) != 0) {
        // If stat fails, return false
        return false;
    }
    return S_ISDIR(statbuf.st_mode);
}

static const char*
get_compiler()
{
        const int gcc_not_available = system("gcc --version > /dev/null");
        if(!gcc_not_available)
        {
        	return "gcc";
        }
        const int cc_not_available = system("cc --version > /dev/null");
        if(!cc_not_available)
        {
        	return "cc";
        }
	fatal("%s","Unable to find a C/C++ compiler to preprocess and compile!!\n");
	return NULL;
}


void
expand_macros(const char* file_in, const char* file_out)
{
          const size_t cmdlen = 4096;
	  char* cmd = malloc(cmdlen*sizeof(char));
          snprintf(cmd, cmdlen, "%s -x c -E %s > %s",get_compiler(),file_in, file_out);
          const int retval = system(cmd);
	  free(cmd);
          if (retval == -1) {
              fprintf(stderr, "Catastrophic error: preprocessing failed.\n");
              assert(retval != -1);
          }
}

void
process_hostdefines(const char* file_in, const char* file_out)
{
  FILE* in = fopen(file_in, "r");
  assert(in);

  FILE* out = fopen(file_out, "w");
  assert(out);

  const size_t  len = 4096;
  char* buf = malloc(len*sizeof(char));
  while (fgets(buf, len, in)) {
    fprintf(out, "%s", buf);

    char* line = buf;
    while (strlen(line) > 0 && line[0] == ' ') // Remove whitespace
      ++line;

    if (!strncmp(line, "hostdefine", strlen("hostdefine"))) {
      while (strlen(line) > 0 && line[0] != ' ') // Until whitespace
        ++line;

      fprintf(out, "#define%s", line);
    }
  }

  free(buf);
  fclose(in);
  fclose(out);
}

void
expand_env_variables(const char* in, char* out)
{
  wordexp_t p;
  char** w;
  wordexp(in, &p, 0 );
  w = p.we_wordv;
  for(size_t i = 0; i < p.we_wordc; ++i)
  {
  	strcat(out,w[0]);
  }
  wordfree( &p );
}

FILE*
get_preprocessed_file(const char* filename, char* file_buf)
{
	const char* stage0 = "AC_INTERNAL_TO_GCC_STAGE0";
	const char* stage1 = "AC_INTERNAL_TO_GCC_STAGE1";
	FILE* in = fopen(filename,"r");
	if(!in) return NULL;
	FILE* out = fopen(stage0,"w");
  	const size_t  len = 4096;
  	char* buf = malloc(len*sizeof(char));
  	while (fgets(buf, len, in)) {
  	  char* line = buf;
	  // Remove whitespace
  	  while (strlen(line) > 0 && line[0] == ' ') ++line;
	  remove_substring(line,";");
          if (!strncmp(line, "#include", strlen("#include")))
    	  	replacestr(line,"#include",AC_INCLUDE);
	  fprintf(out,"%s",line);
	}
        fclose(out);
	fclose(in);
	process_hostdefines(stage0,stage1);
	//expand_macros(stage1,stage2);
	in = fopen(stage1,"r");
	size_t size = 0;
	out = open_memstream(&file_buf,&size);
  	while (fgets(buf, len, in)) {
  	  char* line = buf;
	  fprintf(out,"%s",line);
	}
	fclose(in);
        fclose(out);
	free(buf);
        FILE* res = fmemopen(file_buf,strlen(file_buf),"r");
	if(res == NULL && strlen(file_buf) == 0)
	{
		res = (FILE*)(1);
	}	
	return res;
}


void
process_includes(const size_t depth, const char* dir, const char* file, FILE* out, const bool log)
{
  if(is_directory(file)) 
  {
	DIR* d = opendir(file);
	struct dirent *dir_entry;
	while((dir_entry = readdir(d)) != NULL)
		if(strcmp(dir_entry->d_name,".") && strcmp(dir_entry->d_name,".."))
		{
		        char* file_path = malloc((strlen(file) + strlen(dir_entry->d_name) + 1000)*sizeof(char));
			sprintf(file_path,"%s/%s",file,dir_entry->d_name);
		        process_includes(depth+1,dir,file_path,out,log);
			free(file_path);
		}

	return;
  }
  const size_t max_nests = 64;
  if (depth >= max_nests) {
    fprintf(stderr, "CRITICAL ERROR: Max nests %lu reached when processing includes. Aborting to avoid thrashing the disk. Possible reason: circular includes.\n", max_nests);
    exit(EXIT_FAILURE);
  }

  if(log) printf("Building AC object %s\n", file);
  char* file_buf = NULL;
  FILE* in = get_preprocessed_file(file,file_buf);
  if(in == (FILE*)(1))
  {
	return;
  } 
  if (!in) {
    fprintf(out,"AC_FATAL_ERROR: could not open include file %s\n",file);
    return;
  }

  const size_t  len = 4096;
  char* buf = malloc(len*sizeof(char));
  while (fgets(buf, len, in)) {
    char* line = buf;
    if (!strncmp(line, AC_INCLUDE, strlen(AC_INCLUDE))) {

      char incl[len];
      incl[0] = '\0';
      sscanf(line, AC_INCLUDE" \"%[^\"]\"\n", incl);
      //Also take into account the <> syntax
      if(incl[0] == '\0')
      	sscanf(line, AC_INCLUDE" <%[^\">]\n", incl);
      if(incl[0] == '\0')
      {
	fprintf(stderr,FATAL_ERROR_MESSAGE"empty_include\n");
	exit(EXIT_FAILURE);
      }

      //TP: use the literal instead of len to suppress some compiler warnings with NVHPC compiler
      char path_1[4096];
      char path[2*4096];
      sprintf(path,"%s","");
      sprintf(path_1,"%s","");
      expand_env_variables(incl,path_1);
      //If the path starts with / it means it is an absolute path so simply take it as is
      if(path_1[0] == '/')
      {
      	sprintf(path, "%s",path_1);
      }
      else
      {
      	sprintf(path, "%s/%s", dir,path_1);
      }
      fprintf(out, "// Include file %s start\n", path);
      process_includes(depth+1, dir, path, out,log);
      fprintf(out, "// Included file %s end\n", path);

    } else {
      fprintf(out, "%s", buf);
    }
  }
  free(buf);
  fclose(in);
  free(file_buf);
}


void
check_file(const FILE* fp, const char* filename, const char* error_message)
{
	if(!fp)
	{
	    fprintf(stderr,"Fatal error %s: %s\n",error_message,filename);
		assert(fp);
	    exit(EXIT_FAILURE);
	}
}
void
make_dir(const char* dirname)
{
	if(is_directory(dirname))
	{
		char command[4098];
		sprintf(command, "rm -rf %s\n",dirname);
		int res = system(command);
		if(res)
		{
			fprintf(stderr,"Fatal error: could not remove dir: %s\n",dirname),
			assert(res == 0);
			exit(EXIT_FAILURE);
		}
	}
	int res = mkdir(dirname,0777);
	if(res)
	{
		fprintf(stderr,"Fatal error: could not create dir: %s\n",dirname),
		assert(res == 0);
		exit(EXIT_FAILURE);
	}
}

static void
reset_sources_manager_source(const char* filename)
{
  char stripped_filename[BUFFER_SIZE] = {0};

  strcpy(stripped_filename, filename);
  // Find the first dot in the filename and end the string there.
  char* dot_p = NULL;
  if ((dot_p = strchr(stripped_filename, '.')) != NULL)
    *dot_p = '\0';

  acc_sources_manager_invalidate_source(acc_sources_manager_singleton(), stripped_filename);
}

void
reset_diff_files()
{
  const char* files[] = {
    "array_info.h",
    "gmem_arrays_decl.h",
    "memcpy_from_gmem_arrays.h",
    "memcpy_from_gmem_arrays_header.h",
    "memcpy_to_gmem_arrays.h",
    "memcpy_to_gmem_arrays_header.h",
    "taskgraph_enums.h",
  };
  for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); ++i) {
    FILE* fp = fopen(files[i], "w");
    fclose(fp);

    reset_sources_manager_source(files[i]);
  }
}
void
reset_extra_files()
{
  const char* files[] = {
    ACC_GEN_PATH "/boundcond_kernels.h",
    ACC_GEN_PATH "/extra_dfuncs.h",
  };
  for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); ++i) {
    reset_sources_manager_source(files[i]);

    if (!file_exists(files[i]))
      continue;
    FILE* fp = fopen(files[i], "w");
    check_file(fp, "was not able to create file", files[i]);
    fclose(fp);
  }
}
void
reset_all_files()
{
  const char* files[] = {
    "array_comp_types.h",
    "array_decl.h",
    "array_info_access_operators.h",
    "arrays_accessed_decl.h",
    "arrays_output_accesses.h",
    "array_types.h",
    "builtin_enums.h",
    "call_all_user_loaders.h",
    "comp_decl.h",
    "comp_info_access_operators.h",
    "comp_loaded_decl.h",
    "dconst_arrays_decl.h",
    "dconst_decl.h",
    "device_finalize_reduce.h",
    "device_get_input_decls.h",
    "device_get_input.h",
    "device_get_input_loads.h",
    "device_get_input_overloads.h",
    "device_get_output_decls.h",
    "device_get_output.h",
    "device_get_output_loads.h",
    "device_get_output_overloads.h",
    "device_load_uniform_decl.h",
    "device_load_uniform.h",
    "device_load_uniform_loads.h",
    "device_load_uniform_overloads.h",
    "device_mesh_info_decl.h",
    "device_set_input_decls.h",
    "device_set_input.h",
    "device_set_input_loads.h",
    "device_set_input_overloads.h",
    "device_set_output_decl.h",
    "device_set_output.h",
    "device_set_output_overloads.h",
    "device_store_overloads.h",
    "device_store_uniform_decl.h",
    "device_store_uniform.h",
    "fields_info.h",
    "fused_kernels.h",
    "get_address.h",
    "get_array_info.h",
    "get_arrays.h",
    "get_config_arrays.h",
    "get_default_value.h",
    "get_device_array.h",
    "get_empty_pointer.h",
    "get_gmem_arrays.h",
    "get_num_params.h",
    "get_param_name.h",
    "get_vtxbufs_declares.h",
    "get_vtxbufs_funcs.h",
    "get_vtxbufs_loads.h",
    "gmem_arrays_decl.h",
    "info_access_operators.h",
    "info_loaded_decl.h",
    "info_loaded_operator_decl.h",
    "input_decl.h",
    "is_array_param.h",
    "is_comptime_param.h",
    "is_output_param.h",
    "kernel_input_param_str.h",
    "kernel_reduce_outputs.h",
    "kernel_region_read_info.h",
    "kernel_region_write_info.h",
    "kernel_user_builtin_non_scalar_constants.h",
    "load_ac_kernel_params_def.h",
    "load_ac_kernel_params.h",
    "ac_push_to_config.h",
    "ac_push_to_config_decl.h",
    "ac_push_to_config_loads.h",
    "load_and_store_uniform_funcs.h",
    "load_and_store_uniform_header.h",
    "load_and_store_uniform_overloads.h",
    "load_comp_info.h",
    "load_comp_info_overloads.h",
    "load_dconst_arrays.h",
    "loaded_info_access_operators.h",
    "output_decl.h",
    "output_value_decl.h",
    "param_info_access_operators.h",
    "profiles_info.h",
    "rconst_decl.h",
    "reduce_dst_integers.h",
    "reduce_helpers.h",
    "safe_vtxbuf_input_params.h",
    "scalar_comp_types.h",
    "scalar_info_access_operators.h",
    "scalar_reduce_buffer_defs.h",
    "scalar_reduce_buffers_in_vba.h",
    "scalar_types.h",
    "store_dconst_arrays.h",
    "taskgraph_bc_handles.h",
    "taskgraph_kernel_bcs.h",
    "taskgraph_kernels.h",
    "to_str_funcs.h",
    "user_analysis_kernel_declarations.h",
    "user_builtin_non_scalar_constants.h",
    "user_built-in_constants",
    "user_constants.h",
    "user_declarations.h",
    "user_defines.h",
    "user_dfuncs.h",
    "user_field_has_stencil_op.bin",
    "user_input_typedefs.h",
    "user_kernel_declarations.h",
    "user_kernel_ifs.h",
    "user_kernels.cu",
    "user_kernels.cu.raw",
    "user_loader_impls.h",
    "user_loaders.h",
    "user_read_fields.bin",
    "user_taskgraphs.h",
    "user_typedefs.h",
    "user_written_fields.bin",
    "vtxbuf_is_communicated_func.h",
  };
  for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); ++i) {
    // if(!file_exists(files[i])) continue;
    FILE* fp = fopen(files[i], "w");
    check_file(fp, "was not able to create file", files[i]);
    fclose(fp);

    reset_sources_manager_source(files[i]);
  }
  reset_diff_files();
}


//TP: intermediate files nothing reads after a successful acc run: the preprocessed DSL stages, the formatted
//per-round kernel dumps and the stencil access analysis executable with its split objects (together ~10-20MB per build).
//They are kept if acc fails, or always with AC_KEEP_INTERMEDIATE_FILES set, for debugging.
static void
remove_intermediate_files(void)
{
	if(getenv("AC_KEEP_INTERMEDIATE_FILES")) return;
	const char* files[] = {"user_kernels.ac.pp_stage1","user_kernels.ac.pp_stage2","acc_stencil_accesses.o"};
	for(size_t i = 0; i < sizeof(files)/sizeof(files[0]); ++i) remove(files[i]);
	DIR* dir = opendir(".");
	if(dir)
	{
		struct dirent* entry;
		while((entry = readdir(dir)) != NULL)
		{
			const char* prefix = "user_kernels_round_";
			const size_t len = strlen(entry->d_name);
			if(!strncmp(entry->d_name,prefix,strlen(prefix)) && len > 3 && !strcmp(entry->d_name+len-3,".cu"))
				remove(entry->d_name);
		}
		closedir(dir);
	}
	dir = opendir("ac_analysis_kernels");
	if(dir)
	{
		struct dirent* entry;
		while((entry = readdir(dir)) != NULL)
		{
			const size_t len = strlen(entry->d_name);
			if(len > 2 && !strcmp(entry->d_name+len-2,".o"))
			{
				char path[PATH_MAX];
				snprintf(path,sizeof(path),"ac_analysis_kernels/%s",entry->d_name);
				remove(path);
			}
		}
		closedir(dir);
	}
}
int code_generation_pass(const char* stage0, const char* stage1, const char* stage2, const char* dir, const bool gen_mem_accesses, const bool optimize_input_params, const bool gen_extra_dfuncs, bool gen_bc_kernels)
{
	init_str_vec(&const_ints);
	init_str_vec(&const_int_values);

	init_str_vec(&run_const_ints);
	init_str_vec(&run_const_int_values);
	if(!file_exists(ACC_GEN_PATH))
	  make_dir(ACC_GEN_PATH);
        // Stage 1: Preprocess includes
        {
	  const bool log = !(gen_extra_dfuncs || gen_bc_kernels);
          FILE* out = fopen(stage1, "w");
          assert(out);
    	  const char* AC_HOME_PATH = getenv("AC_HOME");
    	  if (AC_HOME_PATH != NULL) {
	  	fprintf(out,"#define AC_HOME %s\n",AC_HOME_PATH);
    	  }
	  if(AC_CPU_BUILD)
	  {
	  	fprintf(out,"#define AC_CPU_BUILD\n");
	  }
	  if(AC_STENCIL_ORDER != -1)
          {
	  	fprintf(out,"hostdefine STENCIL_ORDER (%d)\n",AC_STENCIL_ORDER);
	  	fprintf(out,"#define STENCIL_ORDER (%d)\n",AC_STENCIL_ORDER);
          }
	  fprintf(out,"#define AC_LAGRANGIAN_GRID %d\n",AC_LAGRANGIAN_GRID);
	  fprintf(out,"#define TWO_D %d\n",TWO_D);
	  fprintf(out,"#define AC_DOUBLE_PRECISION %d\n",AC_DOUBLE_PRECISION);
       	  process_includes(1, dir, ACC_BUILTIN_TYPEDEFS, out,log);
	  if(ACC_OVERRIDES_PATH && file_exists(ACC_OVERRIDES_PATH) && !RUNTIME_COMPILATION && READ_OVERRIDES)
       	  	process_includes(1, dir, ACC_OVERRIDES_PATH, out,log);
       	  process_includes(1, dir, ACC_BUILTIN_INTRINSICS, out,log);
       	  process_includes(1, dir, ACC_BUILTIN_VARIABLES, out,log);
       	  process_includes(1, dir, ACC_BUILTIN_FUNCS, out,log);
	  if(file_exists(ACC_GEN_PATH"/extra_dfuncs.h"))
       	  	process_includes(1, dir, ACC_GEN_PATH"/extra_dfuncs.h", out,log);
	  //the actual includes
          process_includes(0, dir, stage0, out,log);

	  if(file_exists(ACC_GEN_PATH"/boundcond_kernels.h"))
       	  	process_includes(1, dir, ACC_GEN_PATH"/boundcond_kernels.h", out,log);
       	  process_includes(1, dir, ACC_BUILTIN_KERNELS, out,log);
          fclose(out);
        }

        // Stage 2: Preprocess everything else
        {
	  expand_macros(stage1,stage2);
	  FILE* f_check = fopen(stage2,"r");
          char line[4098];
 	  while (fgets(line, sizeof(line), f_check) != NULL) {
          	if (!strncmp(line, "AC_FATAL_ERROR", strlen("AC_FATAL_ERROR")))
		{
      			char message[4098];
      			sscanf(line, "AC_FATAL_ERROR: %[^\"]\n", message);
		        printf("%s %s\n",FATAL_ERROR_MESSAGE,message);	
			exit(EXIT_FAILURE);
		}
	  }
          fclose(f_check);
          //Particles declarations -> gmem arrays, after the preprocessor so that members can be conditional
          lower_particle_sets(stage2);
        }

        // Generate code
        yyin = fopen(stage2, "r");

	stage4_name_backup = stage2;
        yyin_backup = fopen(stage2, "r");
        if (!yyin)
            return EXIT_FAILURE;

	
	//TP: I lex the code now twice as a very hacky way to enable out of order struct definitions.
	//    A better way would to take away the the struct logic out of the lexer into a separate pass,
	//    but this works for now.

	const int save_line_num = yylineno;
        while (yylex() != 0) {
	}
	rewind(yyin);
	yylineno = save_line_num;

        int error = yyparse();
        if (error) {
		fprintf(stderr,"Parsing failed!\n");
		return EXIT_FAILURE;
	}

        fclose(yyin);
	if(gen_extra_dfuncs)
	{
		FILE* fp = fopen(ACC_GEN_PATH"/extra_dfuncs.h","w");
		gen_extra_funcs(root, fp);
		fclose(fp);
		destroy_ast(root);
		root = NULL;
		return EXIT_SUCCESS;
	}
	if(gen_bc_kernels)
	{
		FILE* fp = fopen(ACC_GEN_PATH"/boundcond_kernels.h","w");
		gen_boundcond_kernels(root, fp);
		fclose(fp);
		destroy_ast(root);
		root = NULL;
		return EXIT_SUCCESS;
	}

        // generate(root, stdout);

        // Stage 0: Clear all generated files to ensure acc failure can be detected later
	ASTNode* new_root = astnode_dup(root,NULL);
	destroy_ast(root);
	root = NULL;
	preprocess(new_root, optimize_input_params);

	reset_all_files();
  	gen_output_files(new_root);

	//TP: this is fine to do but we safe time by not doing it
	if(!RUNTIME_COMPILATION)
	{
        	FILE* fp_cpu = fopen("user_kernels.cu.raw", "w");
        	assert(fp_cpu);
        	generate(new_root, fp_cpu, true,ELIMINATE_CONDITIONALS,RUNTIME_COMPILATION);
		fclose(fp_cpu);
	}
	
	//TP: do this here for safety in case OPTIMIZE_MEM_ACCESSES=OFF
	{
		format_source("user_kernels.cu.raw","user_kernels.cu");
		copy_file("user_kernels.cu","user_kernels_backup.cu");
		copy_file("user_kernels.cu","user_analysis_kernels.cpp");
	}

	if(OPTIMIZE_MEM_ACCESSES)
	{
     		if(!RUNTIME_COMPILATION) generate_mem_accesses(); // Uncomment to enable stencil mem access checking
		if(FUSE_KERNELS)
		{
			gen_fused_kernels(new_root);
			gen_kfunc_info(new_root);
			reset_all_files();
			gen_output_files(new_root);

			FILE* fp_cpu = fopen("user_kernels.cu.raw","w");
			generate(new_root,fp_cpu,true,ELIMINATE_CONDITIONALS,RUNTIME_COMPILATION);
			fclose(fp_cpu);
			generate_mem_accesses();
		}
	}
	reset_diff_files();
        FILE* fp = fopen("user_kernels.cu.raw", "w");
        assert(fp);
        generate(new_root, fp, gen_mem_accesses,ELIMINATE_CONDITIONALS,RUNTIME_COMPILATION);

	destroy_ast(new_root);
	
        fclose(fp);

        // Stage 4: Format
        format_source("user_kernels.cu.raw", "user_kernels.cu");


        return EXIT_SUCCESS;
}
void
populate_global_strings()
{
	VALUE_STR = intern("value");
	OUTPUT_VALUE_STR = intern("output_value");

	COMPLEX_STR= intern("AcComplex");
	INT_STR = intern("int");
	TEN_STR = intern("10");
	REAL2_STR= intern("AcReal2");
	REAL3_STR= intern("AcReal3");
	REAL_ARR_STR = intern("AcRealArray");
	INTRINSIC_STR = intern("intrinsic");

	ZERO_STR = intern("0");
	AC_IS_LOADED_STR = intern("ac_is_loaded");
	REAL_PTR_STR = intern("AcReal*");
	BOOL_PTR_STR = intern("bool*");
	TRUE_STR     = intern("true");
	FALSE_STR     = intern("false");
	REAL3_PTR_STR = intern("AcReal3*");
	FIELD3_PTR_STR = intern("Field3*");
	VTXBUF_PTR_STR = intern("VertexBufferHandle*");
	FIELD_PTR_STR = intern("Field*");

	MATRIX_STR = intern("AcMatrix");
	TENSOR_STR = intern("AcTensor");
	INT3_STR = intern("int3");
	AND_STR = intern("&&");
	NEQ_STR = intern("!=");
	EQUAL_STR = intern("==");
	EQ_STR = intern("=");

	DOT_STR = intern("dot");

	LESS_STR = intern("<");
	GREATER_STR = intern(">");
	LEQ_STR = intern("<=");
	GEQ_STR = intern(">=");

	MEQ_STR= intern("*=");
	AEQ_STR= intern("+=");
	MODEQ_STR = intern("%=");
	MINUSEQ_STR= intern("-=");
	DEQ_STR= intern("/=");
	PERIODIC = intern("periodic");
	
	EXTERN_STR = intern("extern");
	CHAR_PTR_STR = intern("char*");
	EMPTY_STR = intern("\0");
	DEAD_STR = intern("dead");
	INLINE_STR = intern("inline");
	UTILITY_STR = intern("utility");
	BOUNDCOND_STR = intern("boundary_condition");
	NO_SWAP_STR  = intern("no_swap");
	FIXED_BOUNDARY_STR = intern("fixed_boundary");
	RAYTRACE_STR = intern("Raytrace");
	ELEMENTAL_STR = intern("elemental");
	AUXILIARY_STR = intern("auxiliary");
	SINGLE_PRECISION_STR = intern("single_precision");
	PRECISION_STR = intern("precision");
	HALF_PRECISION_STR = intern("half_precision");
	HALF_STR = intern("__half");
	COMMUNICATED_STR = intern("communicated");
	DEVICE_ONLY_STR = intern("device_only");
	DIMS_STR = intern("dims");
	HALO_STR = intern("halo");
	FIELD_ORDER_STR = intern("field_order");
	OVERRIDE_STR  = intern("override");
	CONST_STR  = intern("const");
	DCONST_STR = intern("dconst");
	CONSTEXPR_STR = intern("constexpr");
	GLOBAL_MEM_STR  = intern("gmem");
	DYNAMIC_STR  = intern("dynamic");
	OUTPUT_STR  = intern("output");
	GLOBAL_STR  = intern("global");
	INPUT_STR  = intern("input");
	RUN_CONST_STR = intern("run_const");
	CONST_DIMS_STR= intern("const_dims");
	FIELD_STR = intern("Field");
	STENCIL_STR = intern("Stencil");
	KERNEL_STR = intern("Kernel");
	FIELD3_STR = intern("Field3");
	FIELD4_STR = intern("Field4");
	PROFILE_STR = intern("Profile");
	COMPLEX_FIELD_STR = intern("ComplexField");

	MULT_STR = intern("*");
	PLUS_STR = intern("+");
	MINUS_STR = intern("-");
	DIV_STR = intern("/");
}

//TP: the kernels include the non-scalar constants once per kernel (see gen_kernel_block_loops in stencilgen.c),
//    i.e. all DSL constants are parsed again for each kernel, which made up a large part (e.g. 50%) of the code the compiler has to parse.
//    Hence when splitting the kernels into their files the includes are replaced by only the constants the kernel references
//    (transitively, since constants can be defined in terms of other constants).
//    Each constant is a single declaration or #define line, possibly guarded by #ifdef __cplusplus.
//    Removing the declaration of a constant the kernel does not reference can not change the meaning of the kernel.
#define KERNEL_CONSTANTS_INCLUDES \
	"#include \"kernel_user_non_scalar_constants.h\"\n" \
	"#include \"kernel_user_builtin_non_scalar_constants.h\"\n"
typedef struct
{
	char* name;
	char* text;
	int*  deps;
	int   num_deps;
} kernel_constant;
typedef struct
{
	kernel_constant* constants;
	int num_constants;
	struct hashmap_s names;
	bool* needed;
	int*  stack;
} kernel_constants_info;

static bool
is_ident_start(const char c) { return isalpha((unsigned char)c) || c == '_'; }
static bool
is_ident_char(const char c) { return isalnum((unsigned char)c) || c == '_'; }

//TP: calls func(info,index) for each identifier in [start,end) that is the name of a constant
static void
for_each_constant_in(const kernel_constants_info* info, const char* start, const char* end, void (*func)(const kernel_constants_info*, const int, void*), void* data)
{
	const char* c = start;
	while(c < end)
	{
		if(is_ident_start(*c))
		{
			const char* ident = c;
			while(c < end && is_ident_char(*c)) ++c;
			const void* index = hashmap_get(&info->names,ident,(unsigned)(c-ident));
			if(index) func(info,(int)(intptr_t)index-1,data);
		}
		else if(isdigit((unsigned char)*c))
			while(c < end && (is_ident_char(*c) || *c == '.')) ++c;
		else
			++c;
	}
}
static void
add_dep(const kernel_constants_info* info, const int index, void* data)
{
	(void)info;
	kernel_constant* constant = (kernel_constant*)data;
	constant->deps = realloc(constant->deps,sizeof(int)*(constant->num_deps+1));
	constant->deps[constant->num_deps++] = index;
}
//TP: returns false if the line is not of a known form
static bool
add_kernel_constant(kernel_constants_info* info, const char* line, const size_t len, const bool cplusplus_only, const char** value_start)
{
	const char* end = line + len;
	const char* name = NULL;
	size_t name_len = 0;
	const char* c = line;
	while(c < end && isspace((unsigned char)*c)) ++c;
	if(!strncmp(c,"#define",strlen("#define")))
	{
		c += strlen("#define");
		while(c < end && isspace((unsigned char)*c)) ++c;
		name = c;
		while(c < end && is_ident_char(*c)) ++c;
		name_len = c-name;
		*value_start = c;
	}
	else
	{
		const char* eq = memchr(c,'=',end-c);
		if(!eq) return false;
		if(!strncmp(c,"[[maybe_unused]]",strlen("[[maybe_unused]]"))) c += strlen("[[maybe_unused]]");
		const char* lhs_end = memchr(c,'[',eq-c);
		if(!lhs_end) lhs_end = eq;
		//TP: the name is the last identifier of the lhs
		for(const char* i = c; i < lhs_end;)
		{
			if(is_ident_start(*i))
			{
				const char* ident = i;
				while(i < lhs_end && is_ident_char(*i)) ++i;
				name = ident;
				name_len = i-ident;
			}
			else ++i;
		}
		*value_start = eq+1;
	}
	if(!name || !name_len) return false;
	//TP: duplicate names are not expected, bail out to be safe
	if(hashmap_get(&info->names,name,(unsigned)name_len)) return false;
	info->constants = realloc(info->constants,sizeof(kernel_constant)*(info->num_constants+1));
	kernel_constant* constant = &info->constants[info->num_constants];
	constant->name = strndup(name,name_len);
	constant->deps = NULL;
	constant->num_deps = 0;
	//TP: the kernel files are always compiled as C++ (CUDA, HIP or the CPU build), so the #ifdef __cplusplus guards are dropped
	(void)cplusplus_only;
	const char* fmt = "%.*s\n";
	const int text_len = snprintf(NULL,0,fmt,(int)len,line);
	constant->text = malloc(text_len+1);
	snprintf(constant->text,text_len+1,fmt,(int)len,line);
	++info->num_constants;
	hashmap_put(&info->names,constant->name,(unsigned)name_len,(void*)(intptr_t)info->num_constants);
	return true;
}
static char*
read_file(const char* filename, size_t* size)
{
	FILE* fp = fopen(filename,"r");
	if(!fp) return NULL;
	fseek(fp,0,SEEK_END);
	*size = ftell(fp);
	fseek(fp,0,SEEK_SET);
	char* res = malloc(*size+1);
	if(fread(res,1,*size,fp) != *size) { free(res); fclose(fp); return NULL; }
	res[*size] = '\0';
	fclose(fp);
	return res;
}
//TP: returns false if the constants could not be read, in which case the includes are kept as is
static bool
read_kernel_constants(kernel_constants_info* info)
{
	memset(info,0,sizeof(*info));
	hashmap_create(4096,&info->names);
	const char* files[] = {"kernel_user_non_scalar_constants.h","kernel_user_builtin_non_scalar_constants.h"};
	//TP: the values are stored here to resolve the dependencies after all names are known
	const char** values = NULL;
	const char** value_ends = NULL;
	char* contents[2] = {NULL,NULL};
	bool success = true;
	for(int file = 0; file < 2 && success; ++file)
	{
		size_t size = 0;
		contents[file] = read_file(files[file],&size);
		if(!contents[file]) { success = false; break; }
		bool cplusplus_only = false;
		for(const char* line = contents[file]; line < contents[file] + size;)
		{
			const char* line_end = strchr(line,'\n');
			if(!line_end) line_end = contents[file] + size;
			const char* s = line;
			while(s < line_end && isspace((unsigned char)*s)) ++s;
			const size_t len = line_end - s;
			if(len == 0 || (len == strlen("#pragma once") && !strncmp(s,"#pragma once",len))) {}
			else if(len == strlen("#ifdef __cplusplus") && !strncmp(s,"#ifdef __cplusplus",len)) cplusplus_only = true;
			else if(len == strlen("#endif") && !strncmp(s,"#endif",len)) cplusplus_only = false;
			else
			{
				const char* value = NULL;
				if(!add_kernel_constant(info,line,line_end-line,cplusplus_only,&value)) { success = false; break; }
				values = realloc(values,sizeof(char*)*info->num_constants);
				value_ends = realloc(value_ends,sizeof(char*)*info->num_constants);
				values[info->num_constants-1] = value;
				value_ends[info->num_constants-1] = line_end;
			}
			line = line_end + 1;
		}
	}
	if(success)
	{
		for(int i = 0; i < info->num_constants; ++i)
			for_each_constant_in(info,values[i],value_ends[i],add_dep,&info->constants[i]);
		info->needed = calloc(info->num_constants+1,sizeof(bool));
		info->stack  = malloc(sizeof(int)*(info->num_constants+1));
	}
	free(values);
	free(value_ends);
	free(contents[0]);
	free(contents[1]);
	return success;
}
static void
mark_needed(const kernel_constants_info* info, const int index, void* data)
{
	int* stack_size = (int*)data;
	if(info->needed[index]) return;
	info->needed[index] = true;
	info->stack[(*stack_size)++] = index;
}
//TP: writes the kernel in [start,end) replacing the includes of all constants with the constants it references
static void
write_kernel_with_needed_constants(FILE* stream, const kernel_constants_info* info, const char* start, const char* end)
{
	const char* includes = strstr(start,KERNEL_CONSTANTS_INCLUDES);
	if(!includes || includes >= end)
	{
		fprintf(stream, "%.*s\n", (int)(end-start), start);
		return;
	}
	const char* rest = includes + strlen(KERNEL_CONSTANTS_INCLUDES);
	memset(info->needed,0,sizeof(bool)*info->num_constants);
	int stack_size = 0;
	for_each_constant_in(info,start,includes,mark_needed,&stack_size);
	for_each_constant_in(info,rest,end,mark_needed,&stack_size);
	while(stack_size > 0)
	{
		const kernel_constant* constant = &info->constants[info->stack[--stack_size]];
		for(int i = 0; i < constant->num_deps; ++i) mark_needed(info,constant->deps[i],&stack_size);
	}
	fprintf(stream, "%.*s", (int)(includes-start), start);
	//TP: in the order of the headers since constants can only refer to the ones declared before
	for(int i = 0; i < info->num_constants; ++i)
		if(info->needed[i]) fputs(info->constants[i].text,stream);
	fprintf(stream, "%.*s\n", (int)(end-rest), rest);
}
static bool
text_has_identifier(const char* start, const char* end, const char* ident)
{
	const size_t len = strlen(ident);
	for(const char* c = start; c + len <= end; ++c)
		if(!strncmp(c,ident,len) && (c == start || !is_ident_char(c[-1])) && (c + len == end || !is_ident_char(c[len])))
			return true;
	return false;
}
static void
free_kernel_constants(kernel_constants_info* info)
{
	hashmap_destroy(&info->names);
	for(int i = 0; i < info->num_constants; ++i)
	{
		free(info->constants[i].name);
		free(info->constants[i].text);
		free(info->constants[i].deps);
	}
	free(info->constants);
	free(info->needed);
	free(info->stack);
}

//TP: the build options deciding which kernel variants are compiled (see ACC_KERNEL_VARIANT_ENV in acc-runtime/api/CMakeLists.txt).
//    They are given per acc run through the environment since the run-time compilation reuses acc with possibly different options.
//    If they are given only the variants that are compiled are written, else every variant is guarded by the preprocessor
typedef struct {
  bool known;
  int contiguous;      //AC_CONTIGUOUS_KERNELS
  int contiguous_only; //AC_CONTIGUOUS_KERNELS_ONLY
  int launch_bounds;   //AC_LAUNCH_BOUND_VARIANTS
  int max_tpb;         //MAX_THREADS_PER_BLOCK
} kernel_variant_options;
static kernel_variant_options variant_opts = {false,0,0,0,0};

static void
read_kernel_variant_options(void)
{
  const char* names[] = {"ACC_CONTIGUOUS_KERNELS","ACC_CONTIGUOUS_KERNELS_ONLY","ACC_LAUNCH_BOUND_VARIANTS","ACC_MAX_THREADS_PER_BLOCK"};
  int* dsts[] = {&variant_opts.contiguous,&variant_opts.contiguous_only,&variant_opts.launch_bounds,&variant_opts.max_tpb};
  variant_opts.known = true;
  for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); ++i) {
    const char* val = getenv(names[i]);
    if (!val || !*val) { variant_opts.known = false; continue; }
    *dsts[i] = atoi(val);
  }
}

//TP: begins code compiled only if cond (a preprocessor condition) holds, value being its value with the known options.
//    Returns whether the code has to be written: with unknown options it is always written, guarded by #if cond
static bool
begin_kernel_variant(FILE* stream, const char* cond, const bool value)
{
  if (variant_opts.known) return value;
  fprintf(stream, "#if %s\n", cond);
  return true;
}
static void
end_kernel_variant(FILE* stream)
{
  if (!variant_opts.known) fprintf(stream, "#endif\n");
}

//TP: KERNEL_PREFIX (which has MAX_THREADS_PER_BLOCK as a preprocessor condition) with the known options resolved
static const char*
resolved_kernel_prefix(void)
{
  static char res[128];
  if (!variant_opts.known) return KERNEL_PREFIX;
  if (variant_opts.max_tpb) snprintf(res, sizeof(res), "__global__ void __launch_bounds__(%d)\n", variant_opts.max_tpb);
  else                      snprintf(res, sizeof(res), "__global__ void\n");
  return res;
}

//TP: written once per kernel file when the options are known, so that kernels generated for other options are not compiled silently
static void
write_kernel_variant_options_check(FILE* stream)
{
  if (!variant_opts.known) return;
  fprintf(stream, "#if AC_CONTIGUOUS_KERNELS != %d || AC_CONTIGUOUS_KERNELS_ONLY != %d || AC_LAUNCH_BOUND_VARIANTS != %d || MAX_THREADS_PER_BLOCK != %d\n"
                  "#error \"the kernels were generated by acc for other build options, rerun acc\"\n#endif\n",
          variant_opts.contiguous, variant_opts.contiguous_only, variant_opts.launch_bounds, variant_opts.max_tpb);
}

//TP: generates the contiguous variant (taking DeviceVertexBufferArrayContiguous) of the kernel in [start,end).
//    The kernel header
//        KERNEL_PREFIX KERNEL_foo(const int3 start, const int3 end, DeviceVertexBufferArray vba){body}
//    is turned into (if AC_CONTIGUOUS_KERNELS, else the original header is kept as is)
//        template <typename AcVbaT> static __device__ __forceinline__ void KERNEL_foo_ac_body(..., const AcVbaT& vba);
//        KERNEL_PREFIX KERNEL_foo(..., DeviceVertexBufferArray vba){KERNEL_foo_ac_body(start,end,vba);}
//        KERNEL_PREFIX KERNEL_foo_contiguous(..., DeviceVertexBufferArrayContiguous vba){KERNEL_foo_ac_body(start,end,vba);}
//        template <typename AcVbaT> static __device__ __forceinline__ void KERNEL_foo_ac_body(..., const AcVbaT& vba){body}
//    The body does not need to change since vba.in[f] / vba.out[f] work for both VBA types
//    (AcContiguousFieldPointers has operator[]).
//    With AC_LAUNCH_BOUND_VARIANTS the same body is also wrapped in kernels with __launch_bounds__(B) for each B in
//    AC_LAUNCH_BOUNDS (KERNEL_foo_lbB and KERNEL_foo_contiguous_lbB), from which the autotuner picks per launch.
//    For B == MAX_THREADS_PER_BLOCK the default wrapper is used instead (see AC_LB_NAME_B in user_kernel_declarations.h).
//    The body template has a bool parameter AC_INTERNAL_BLOCK_LOOPS (defaulting to true). Kernels with thread block
//    loops (their body reads AC_INTERNAL_BLOCK_LOOPS, see gen_kernel_prefix in stencilgen.c) are always templated and get
//    all of the above wrappers a second time with the suffix NO_BLOCK_LOOPS_KERNEL_SUFFIX calling the body with false,
//    i.e. compiled without the block loops. These are launched when AC_thread_block_loop_factors is (1,1,1).
//    *has_block_loops tells whether the variants without block loops were generated.
//    Writes everything up to the opening brace of the body to stream and returns the position of the brace,
//    or writes nothing and returns start if the header does not have the expected form.
static const char*
write_kernel_header_with_contiguous_variant(FILE* stream, const char* start, const char* end, bool* has_block_loops)
{
  *has_block_loops = false;
  const size_t prefix_len = strlen(KERNEL_PREFIX);
  if ((size_t)(end - start) <= prefix_len || strncmp(start, KERNEL_PREFIX, prefix_len)) return start;
  const char* name_begin = start + prefix_len;
  const char* name_end   = name_begin;
  while (name_end < end && (isalnum((unsigned char)*name_end) || *name_end == '_')) ++name_end;
  if (name_end == name_begin || name_end >= end || *name_end != '(') return start;
  const char* params_end = memchr(name_end, ')', end - name_end);
  if (!params_end) return start;
  //TP: the param list has to be exactly the default one since the wrappers forward start, end and vba
  const char* expected_params[] = {"const int3 start", "const int3 end", "DeviceVertexBufferArray vba"};
  const char* p = name_end + 1;
  for (size_t i = 0; i < sizeof(expected_params)/sizeof(expected_params[0]); ++i) {
    while (p < params_end && isspace((unsigned char)*p)) ++p;
    const size_t len = strlen(expected_params[i]);
    if ((size_t)(params_end - p) < len || strncmp(p, expected_params[i], len)) return start;
    p += len;
    while (p < params_end && isspace((unsigned char)*p)) ++p;
    if (i + 1 < sizeof(expected_params)/sizeof(expected_params[0])) {
      if (p >= params_end || *p != ',') return start;
      ++p;
    }
  }
  if (p != params_end) return start;
  const char* brace = params_end + 1;
  while (brace < end && isspace((unsigned char)*brace)) ++brace;
  if (brace >= end || *brace != '{') return start;

  const int name_len = (int)(name_end - name_begin);
  const char* body_params = "(const int3 start, const int3 end, const AcVbaT& vba)";
  //TP: the kernel text is null-terminated at end by the caller
  const bool block_loops = strstr(brace, "AC_INTERNAL_BLOCK_LOOPS") != NULL;
  *has_block_loops = block_loops;
  const char* header_rest = name_begin; //TP: the header without KERNEL_PREFIX, up to the opening brace
  const int header_rest_len = (int)(brace - name_begin);
  if (variant_opts.known && !block_loops && !variant_opts.contiguous && !variant_opts.launch_bounds) {
    //TP: only the default kernel is compiled, it does not need to be templated
    fprintf(stream, "%s%.*s\n", resolved_kernel_prefix(), header_rest_len, header_rest);
    return brace;
  }
  if (!variant_opts.known) fprintf(stream, "#if %s\n", block_loops ? "1" : "AC_CONTIGUOUS_KERNELS || AC_LAUNCH_BOUND_VARIANTS");
  fprintf(stream, "template <bool AC_INTERNAL_BLOCK_LOOPS = true, typename AcVbaT> static __device__ __forceinline__ void %.*s_ac_body%s;\n",
          name_len, name_begin, body_params);
  const int launch_bounds[] = AC_LAUNCH_BOUNDS_INITIALIZER;
  for (int no_block_loops = 0; no_block_loops < (block_loops ? 2 : 1); ++no_block_loops) {
    const char* nbl_suffix = no_block_loops ? NO_BLOCK_LOOPS_KERNEL_SUFFIX : "";
    const char* body_targs = no_block_loops ? "<false>" : "";
    for (int contiguous = 0; contiguous < 2; ++contiguous) {
      const char* suffix = contiguous ? CONTIGUOUS_KERNEL_SUFFIX : "";
      const char* vba_type = contiguous ? "DeviceVertexBufferArrayContiguous" : "DeviceVertexBufferArray";
      //TP: with AC_CONTIGUOUS_KERNELS_ONLY only the contiguous variant is compiled
      const bool compiled = contiguous ? variant_opts.contiguous : !variant_opts.contiguous_only;
      if (!begin_kernel_variant(stream, contiguous ? "AC_CONTIGUOUS_KERNELS" : "!AC_CONTIGUOUS_KERNELS_ONLY", compiled)) continue;
      fprintf(stream, "%s%.*s%s%s(const int3 start, const int3 end, %s vba)"
                      "{%.*s_ac_body%s(start,end,vba);}\n",
              resolved_kernel_prefix(), name_len, name_begin, suffix, nbl_suffix, vba_type, name_len, name_begin, body_targs);
      for (size_t b = 0; b < sizeof(launch_bounds)/sizeof(launch_bounds[0]); ++b) {
        char cond[128];
        snprintf(cond, sizeof(cond), "AC_LAUNCH_BOUND_VARIANTS && MAX_THREADS_PER_BLOCK != %d", launch_bounds[b]);
        //TP: the variant with B == MAX_THREADS_PER_BLOCK is the default kernel
        if (!begin_kernel_variant(stream, cond, variant_opts.launch_bounds && variant_opts.max_tpb != launch_bounds[b])) continue;
        fprintf(stream, "__global__ void __launch_bounds__(%d) %.*s%s%s" LAUNCH_BOUND_KERNEL_SUFFIX "%d(const int3 start, const int3 end, %s vba)"
                        "{%.*s_ac_body%s(start,end,vba);}\n",
                launch_bounds[b], name_len, name_begin, suffix, nbl_suffix, launch_bounds[b], vba_type,
                name_len, name_begin, body_targs);
        end_kernel_variant(stream);
      }
      end_kernel_variant(stream);
    }
  }
  fprintf(stream, "template <bool AC_INTERNAL_BLOCK_LOOPS, typename AcVbaT> static __device__ __forceinline__ void %.*s_ac_body%s\n",
          name_len, name_begin, body_params);
  if (!variant_opts.known) fprintf(stream, "#else\n%.*s\n#endif\n", (int)(brace - start), start);
  return brace;
}

//TP: appends to user_kernel_declarations.h the tables of the kernel variants without thread block loops
//    (see write_kernel_header_with_contiguous_variant). They are generated here, from the same kernel text as the
//    variants themselves, so that the two can not disagree. The tables are indexed by the position of the kernel
//    in ac_no_block_loop_kernel_names, which acc_runtime.cu maps to AcKernel by kernel_names.
//    ac_no_block_loop_kernel_names ends with NULL so that none of the arrays is empty.
static void
write_no_block_loop_kernel_tables(const char** names, const int n)
{
  FILE* fp = fopen("user_kernel_declarations.h", "a");
  assert(fp);
  const size_t prefix_len = strlen(KERNEL_NAME_PREFIX_DEFAULT "_");
  fprintf(fp, "\n#ifdef __cplusplus\n//TP: the kernel variants without thread block loops, see split_user_kernels in ac.y\n");
  fprintf(fp, "#define AC_NUM_NO_BLOCK_LOOP_KERNELS %d\n", n);
  fprintf(fp, "static const char* ac_no_block_loop_kernel_names[AC_NUM_NO_BLOCK_LOOP_KERNELS+1] = {");
  for (int i = 0; i < n; ++i) {
    const char* name = names[i];
    if (!strncmp(name, KERNEL_NAME_PREFIX_DEFAULT "_", prefix_len)) name += prefix_len;
    fprintf(fp, "\"%s\",", name);
  }
  fprintf(fp, "NULL};\n");
  const int launch_bounds[] = AC_LAUNCH_BOUNDS_INITIALIZER;
  const int num_launch_bounds = sizeof(launch_bounds)/sizeof(launch_bounds[0]);
  for (int contiguous = 0; contiguous < 2; ++contiguous) {
    const char* suffix = contiguous ? CONTIGUOUS_KERNEL_SUFFIX : "";
    const char* type = contiguous ? "KernelContiguous" : "Kernel";
    fprintf(fp, contiguous ? "#if AC_CONTIGUOUS_KERNELS\n" : "#if !AC_CONTIGUOUS_KERNELS_ONLY\n");
    for (int i = 0; i < n; ++i)
      fprintf(fp, "void __global__ %s%s" NO_BLOCK_LOOPS_KERNEL_SUFFIX "(const int3 start, const int3 end, %s vba);\n",
              names[i], suffix, contiguous ? "DeviceVertexBufferArrayContiguous" : "DeviceVertexBufferArray");
    fprintf(fp, "static const %s ac_no_block_loop_kernels%s[AC_NUM_NO_BLOCK_LOOP_KERNELS+1] = {", type, suffix);
    for (int i = 0; i < n; ++i) fprintf(fp, "%s%s" NO_BLOCK_LOOPS_KERNEL_SUFFIX ",", names[i], suffix);
    fprintf(fp, "NULL};\n");
    fprintf(fp, "#if AC_LAUNCH_BOUND_VARIANTS\n");
    for (int b = 0; b < num_launch_bounds; ++b)
      for (int i = 0; i < n; ++i)
        fprintf(fp, "void __global__ AC_LB_NAME_%d(%s%s" NO_BLOCK_LOOPS_KERNEL_SUFFIX ")(const int3 start, const int3 end, %s vba);\n",
                launch_bounds[b], names[i], suffix, contiguous ? "DeviceVertexBufferArrayContiguous" : "DeviceVertexBufferArray");
    fprintf(fp, "static const %s ac_no_block_loop_kernels%s_launch_bounded[AC_NUM_LAUNCH_BOUND_VARIANTS][AC_NUM_NO_BLOCK_LOOP_KERNELS+1] = {\n", type, suffix);
    for (int b = 0; b < num_launch_bounds; ++b) {
      fprintf(fp, "{");
      for (int i = 0; i < n; ++i) fprintf(fp, "AC_LB_NAME_%d(%s%s" NO_BLOCK_LOOPS_KERNEL_SUFFIX "),", launch_bounds[b], names[i], suffix);
      fprintf(fp, "NULL},\n");
    }
    fprintf(fp, "};\n#endif\n#endif\n");
  }
  fprintf(fp, "#endif\n");
  fclose(fp);
}

static void
split_user_kernels(int num_output_kernel_files)
{
  // We want to use this only when more than 1 output file is requested.
  assert(num_output_kernel_files > 1);
  read_kernel_variant_options();

  DIR *ac_kernels_dir = opendir("ac_kernels");
  if (errno == ENOENT) {
    mkdir("ac_kernels", S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH);
    ac_kernels_dir = opendir("ac_kernels");
  }

  int fd = open("user_kernels.cu", O_RDONLY);
  assert(fd >= 0);

  struct stat st;
  fstat(fd, &st);

  if (st.st_size == 0)
  {
    write_no_block_loop_kernel_tables(NULL, 0);
    write_kernel_tables(true);
    return;
  }
  char *user_kernels_cu = mmap(NULL, st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  assert(user_kernels_cu != MAP_FAILED);

  char *kernel_start = strstr(user_kernels_cu, "__global__ void");
  kernel_constants_info constants_info;
  const bool prune_constants = read_kernel_constants(&constants_info);
  if(!prune_constants)
    fprintf(stderr,"AC WARNING: could not parse the constant headers, all constants are included in each kernel\n");
  //TP: assign the kernels to the files by their size (largest first to the currently smallest file) instead of round-robin.
  //    The files are compiled in parallel, so the largest file determines the compilation time,
  //    and round-robin could e.g. put the two largest kernels in the same file.
  //    Within a file the kernels are kept in their original order.
  int num_kernels_found = 0;
  char** kernel_starts = NULL;
  for (char* k = kernel_start; k != NULL; k = strstr(k + 1, "__global__ void")) {
    kernel_starts = realloc(kernel_starts, sizeof(char*) * (num_kernels_found + 2));
    kernel_starts[num_kernels_found++] = k;
  }
  if (num_kernels_found) kernel_starts[num_kernels_found] = kernel_starts[num_kernels_found-1] + strlen(kernel_starts[num_kernels_found-1]);
  //TP: the kernels with empty bodies are not written at all, their entries in the kernel tables are NULL (see write_kernel_tables)
  bool* kernel_is_skipped = calloc(num_kernels_found + 1, sizeof(bool));
  int num_skipped = 0;
  for (int k = 0; k < num_kernels_found; ++k) {
    const char* name = kernel_starts[k] + strlen(KERNEL_PREFIX);
    const char* paren = strchr(name, '(');
    const size_t prefix_len = strlen(KERNEL_NAME_PREFIX_DEFAULT "_");
    if (!paren || strncmp(name, KERNEL_NAME_PREFIX_DEFAULT "_", prefix_len)) continue;
    char* dsl_name = strndup(name + prefix_len, paren - name - prefix_len);
    kernel_is_skipped[k] = acc_kernel_is_empty(dsl_name);
    num_skipped += kernel_is_skipped[k];
    free(dsl_name);
  }
  if (num_skipped) printf("Not generating %d empty kernels\n", num_skipped);
  int* file_of_kernel = malloc(sizeof(int) * (num_kernels_found + 1));
  int* kernels_by_size = malloc(sizeof(int) * (num_kernels_found + 1));
  size_t* file_size = calloc(num_output_kernel_files, sizeof(size_t));
  for (int i = 0; i < num_kernels_found; ++i) kernels_by_size[i] = i;
  //TP: stable insertion sort, the number of kernels is small
  for (int i = 1; i < num_kernels_found; ++i) {
    const int k = kernels_by_size[i];
    const size_t size = kernel_starts[k+1] - kernel_starts[k];
    int j = i;
    for (; j > 0 && (size_t)(kernel_starts[kernels_by_size[j-1]+1] - kernel_starts[kernels_by_size[j-1]]) < size; --j)
      kernels_by_size[j] = kernels_by_size[j-1];
    kernels_by_size[j] = k;
  }
  for (int i = 0; i < num_kernels_found; ++i) {
    const int k = kernels_by_size[i];
    if (kernel_is_skipped[k]) continue;
    int smallest = 0;
    for (int file = 1; file < num_output_kernel_files; ++file)
      if (file_size[file] < file_size[smallest]) smallest = file;
    file_of_kernel[k] = smallest;
    file_size[smallest] += kernel_starts[k+1] - kernel_starts[k];
  }
  //TP: random.cuh includes curand_kernel.h/hiprand_kernel.h (or <random> in the CPU build), one of the heaviest headers to parse,
  //    so it is included only in the files with a kernel that calls rand_uniform (a macro defined there)
  bool* file_needs_random = calloc(num_output_kernel_files, sizeof(bool));
  for (int k = 0; k < num_kernels_found; ++k)
    if (!kernel_is_skipped[k] && text_has_identifier(kernel_starts[k], kernel_starts[k+1], "rand_uniform")) file_needs_random[file_of_kernel[k]] = true;
  for(int file = 0; file < num_output_kernel_files; ++file)
  {
    char filename[BUFFER_SIZE] = {0};
    snprintf(filename,BUFFER_SIZE,"kernel_%d.cu",file % num_output_kernel_files);
    FILE *stream = fdopen(
      openat(
        dirfd(ac_kernels_dir),
        filename,
        O_WRONLY | O_CREAT | O_TRUNC ,
        S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH
      ),
      "w"
    );
    assert(stream != NULL);
    //TP: before user_kernel.h since that defines function-like macros (e.g. size) that would break the standard library headers
    if (file_needs_random[file]) fprintf(stream, "#include \"random.cuh\"\n");
    fprintf(stream, "#include \"user_kernel.h\"\n");
    write_kernel_variant_options_check(stream);
    fprintf(stream, "\n");
    fclose(stream);
  }
  free(file_needs_random);
  char** block_loop_kernels = NULL;
  int num_block_loop_kernels = 0;
  for (int k = 0; k < num_kernels_found; ++k) {
    if (kernel_is_skipped[k]) continue;
    char filename[BUFFER_SIZE] = {0};
    snprintf(filename,BUFFER_SIZE,"kernel_%d.cu",file_of_kernel[k]);

    FILE *stream = fdopen(
      openat(
        dirfd(ac_kernels_dir),
        filename,
        O_WRONLY | O_CREAT,
        S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH
      ),
      "a"
    );
    assert(stream != NULL);

    char *kernel_end = kernel_starts[k+1];
    const char backup = *kernel_end;
    *kernel_end = '\0';

    bool has_block_loops = false;
    const char* body_start = write_kernel_header_with_contiguous_variant(stream, kernel_starts[k], kernel_end, &has_block_loops);
    if (has_block_loops) {
      const char* name = kernel_starts[k] + strlen(KERNEL_PREFIX);
      block_loop_kernels = realloc(block_loop_kernels, sizeof(char*) * (num_block_loop_kernels + 1));
      block_loop_kernels[num_block_loop_kernels++] = strndup(name, strchr(name, '(') - name);
    }
    if (body_start == kernel_starts[k])
    {
      fprintf(stderr, "AC WARNING: could not generate the contiguous variant of the kernel starting with: %.120s\n", kernel_starts[k]);
      if (begin_kernel_variant(stream, "AC_CONTIGUOUS_KERNELS || AC_LAUNCH_BOUND_VARIANTS", variant_opts.contiguous || variant_opts.launch_bounds)) {
        fprintf(stream, "#error \"could not generate the contiguous and launch bound variants of a kernel, see the acc warnings\"\n");
        end_kernel_variant(stream);
      }
    }

    if (prune_constants)
      write_kernel_with_needed_constants(stream, &constants_info, body_start, kernel_end);
    else
      fprintf(stream, "%s\n", body_start);
    *kernel_end = backup;

    fclose(stream);
  }
  write_no_block_loop_kernel_tables((const char**)block_loop_kernels, num_block_loop_kernels);
  write_kernel_tables(true);
  free(kernel_is_skipped);
  for (int i = 0; i < num_block_loop_kernels; ++i) free(block_loop_kernels[i]);
  free(block_loop_kernels);
  free(kernel_starts);
  free(file_of_kernel);
  free(kernels_by_size);
  free(file_size);

  free_kernel_constants(&constants_info);
  unlink("user_kernels.cu");

  munmap(user_kernels_cu, st.st_size);
  close(fd);
  closedir(ac_kernels_dir);
}

int
main(int argc, char** argv)
{
    const char* usage_str = "Usage: ./acc [source file]\n"
    "Usage: ./acc [source_file] [base_include_dir] [eliminate_conditionals] [read_overrides] [runtime_compilation] [acc_overrides_path] [num_output_kernel_files]\n";

    if(argc == 1)
    {
        fprintf(stderr, "%s", usage_str);
        return EXIT_FAILURE;
    }

    //Ask for maximum stack space
    struct rlimit rlim;
    getrlimit(RLIMIT_STACK, &rlim);
    rlim.rlim_cur = rlim.rlim_max;
    setrlimit(RLIMIT_STACK, &rlim);

    atexit(&cleanup);
    char* file = NULL;
    long num_output_kernel_files = AC_DEFAULT_NUM_OUTPUT_KERNEL_FILES;
    if (argc != 2) {
      num_output_kernel_files = strtol(argv[argc-1], NULL, 10);
      if(errno == ERANGE && (num_output_kernel_files == LONG_MAX || num_output_kernel_files == LONG_MIN))
      {
        fprintf(stderr, "Error: Overflow or underflow happened for num_output_kernel_files parameter.\n%s", usage_str);
        return EXIT_FAILURE;
      }
      if (num_output_kernel_files < 1) {
        fprintf(stderr, "Error: The num_output_kernel_files parameter needs to be a non-zero positive integer.\n%s", usage_str);
        return EXIT_FAILURE;
      }
    }
    ACC_OVERRIDES_PATH      = argc == 2 ? NULL  : strip_whitespace_new(argv[argc-2]);
    RUNTIME_COMPILATION     = argc == 2 ? false : !strcmp(strip_whitespace_new(argv[argc-3]),"1"); 
    READ_OVERRIDES          = argc == 2 ? false : !strcmp(strip_whitespace_new(argv[argc-4]),"1"); 
    ELIMINATE_CONDITIONALS  = argc == 2 ? false : !strcmp(strip_whitespace_new(argv[argc-5]),"1"); 
    const char* dir         = argc == 2 ? false : argv[argc-6];

    if(argc == 2 || argc == 8)
    {
	file = argv[1];
    }
    else {
        fprintf(stderr, "%s", usage_str);
        return EXIT_FAILURE;
    }
    //HACK to find if multiple .ac files without DSL_MODULE_FILE
    if(strstr(file,"//"))
    {
      fprintf(stderr, "Error multiple .ac files passed to acc, can only process one at a time. Ensure that DSL_MODULE_DIR contains only one .ac file or specify the file with DSL_MODULE_FILE.\n");
	return EXIT_FAILURE;
    }
	
    char stage0[strlen(file)+1];
    strcpy(stage0, file);
    const char* stage1 = "user_kernels.ac.pp_stage1";
    const char* stage2 = "user_kernels.ac.pp_stage2";
    dir_backup = dir;
    acc_num_analysis_source_files = num_output_kernel_files;
    
    reset_extra_files();

    const unsigned initial_size = 2000;
    hashmap_create(initial_size, &string_intern_hashmap);
    populate_global_strings();
    code_generation_pass(stage0, stage1, stage2,  dir, false, false, true,false); 
    code_generation_pass(stage0, stage1, stage2,  dir, false, false, false,true); 
    code_generation_pass(stage0, stage1, stage2,  dir, false, OPTIMIZE_INPUT_PARAMS, false,false);

    // Writes all the source files managed by the sources manager onto disk.
    acc_sources_manager_flush(acc_sources_manager_singleton());
    
    split_user_kernels(num_output_kernel_files);

    remove_intermediate_files();

    return EXIT_SUCCESS;
}
%}

%define api.value.type {ASTNode*}

%token  SELECTION_STATEMENT 
%token  IDENTIFIER STRING NUMBER REALNUMBER DOUBLENUMBER FLOAT HALF DOUBLE DEFAULT_INITIALIZER
%token  NON_RETURNING_FUNC_CALL
%token  BINARY_OP IF ELIF ELSE WHILE FOR RETURN IN BREAK CONTINUE VARIABLE_DECLARATION
%token  ASSIGNOP QUESTION UNARY_OP
%token  SIZE_T INT UINT REAL MATRIX TENSOR COMPLEX_FIELD FIELD STENCIL PROFILE
%token  BOOL INTRINSIC LONG_LONG LONG 
%token  KERNEL INLINE ELEMENTAL RAYTRACE BOUNDARY_CONDITION NO_SWAP UTILITY SUM MAX EXP_SUM PAIR_SUM HALO FIELD_ORDER DIMS DEVICE_ONLY COMMUNICATED HALF_PRECISION PRECISION SINGLE_PRECISION AUXILIARY DEAD DCONST_QL CONST_QL SHARED DYNAMIC_QL CONSTEXPR RUN_CONST GLOBAL GLOBAL_MEMORY_QL OUTPUT VTXBUFFER COMPUTESTEPS BOUNDCONDS INPUT OVERRIDE
%token  FIXED_BOUNDARY
%token  PROFILE_X PROFILE_Y PROFILE_Z PROFILE_XY PROFILE_XZ PROFILE_YX PROFILE_YZ PROFILE_ZX PROFILE_ZY
%token  HOSTDEFINE
%token  STRUCT_NAME STRUCT_TYPE ENUM_NAME ENUM_TYPE 
%token  STATEMENT_LIST_HEAD STATEMENT
%token  REAL3 INT3 FIRST
%token  RANGE IN_RANGE
%token  CONST_DIMS
%token  CAST BASIC_STATEMENT
%token  TEMPLATE BINARY UNARY PROGRAM

%left QUESTION
%left BINARY_OP
%left ':'
%left EQ
%left AND
%left OR
%left MOD
%nonassoc SHIFT_LEFT
%nonassoc SHIFT_RIGHT
%left LEQ
%left GEQ
%left NEQ
%left '<'
%left '>'
%left '|'
%left '&'
%left '%'
%left '^'
%left '+' '-'
%left '*' '/'
%%


root: program { root = astnode_create(NODE_UNKNOWN, $1, NULL); }
    ;

program: /* Empty*/                  { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); $$->token = PROGRAM;}
       | program variable_definitions {
            $$ = astnode_create(NODE_UNKNOWN, $1, $2);

            ASTNode* variable_definition = $$->rhs;
            assert(variable_definition);

            ASTNode* declaration = (ASTNode*)get_node(NODE_DECLARATION, variable_definition);
            assert(declaration);

            ASTNode* declaration_list = declaration->rhs;
            assert(declaration_list);

	    const bool are_arrays = (get_node(NODE_ARRAY_ACCESS,declaration) != NULL) ||
				    (get_node(NODE_ARRAY_INITIALIZER,declaration) != NULL);
	    const ASTNode* type_specifier= get_node(NODE_TSPEC, declaration);
            ASTNode* assignment = (ASTNode*)get_node(NODE_ASSIGNMENT, variable_definition);
	
            if (get_node_by_token(FIELD, variable_definition)) {
                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
            } 
            else if (get_node_by_token(COMPLEX_FIELD, variable_definition)) {
                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
            } 
            else if(get_node_by_token(PROFILE_X, variable_definition)) {
                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
            }
            else if(get_node_by_token(PROFILE_Y, variable_definition)) {
                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
            }
            else if(get_node_by_token(PROFILE_Z, variable_definition)) {
                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
            }
	    else if(are_arrays)
	    {
		process_global_array_declaration(variable_definition,declaration_list, type_specifier);
                process_global_const_int_array($$, type_specifier);
	    }
	    else if (assignment)
		process_global_assignment($$,variable_definition,declaration_list);

	    else if(has_qualifier($$->rhs,RUN_CONST_STR) || has_qualifier($$->rhs,OUTPUT_STR))
	    {
		//TP: we do this to enable array dimensions with run_const ints
                if(has_qualifier($$->rhs,RUN_CONST_STR))
                {
                        const char* spec = get_node(NODE_TSPEC,$$->rhs)->lhs->buffer;
                        if(spec == INT_STR)
                        {       
                                ASTNode* def_list_head = get_node(NODE_ASSIGN_LIST,$$->rhs)->rhs;
                                node_vec vars = get_nodes_in_list(def_list_head);
                                for(size_t i = 0; i < vars.size; ++i)
                                {       
                                        ASTNode* elem = (ASTNode*) vars.data[i];
                                        const char* name = get_node_by_token(IDENTIFIER,elem)->buffer;
                                        push(&run_const_ints,name);
                                        push(&run_const_int_values,TEN_STR);
                                }
                                free_node_vec(&vars);
                        }
                }

                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
	    }
            else {
                variable_definition->type |= NODE_DCONST;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
            }
	    $$->token = PROGRAM;
         }
       | program intrinsic_definition { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       | program function_definition  { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       | program stencil_definition   { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       | program hostdefine           { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       | program struct_definition   { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       | program steps_definition { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       | program boundconds_definition { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       | program enum_definition   { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = PROGRAM;}
       ;
/*
 * =============================================================================
 * Terminals
 * =============================================================================
 */
struct_name : STRUCT_NAME { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; $$->token = IDENTIFIER;};
enum_name: ENUM_NAME { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
identifier: IDENTIFIER { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken;};
default_initializer: '{' '}' { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("{}", $$); $$->token = DEFAULT_INITIALIZER;};
number: NUMBER         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
      | REALNUMBER     { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); 
			      if(!strcmp(yytext,"inf"))
			      	astnode_set_buffer("INFINITY", $$); 
			      else
			      	astnode_set_buffer(yytext, $$); 
			      $$->token = 255 + yytoken; 
			      astnode_set_prefix("AcReal(", $$); 
			      astnode_set_postfix(")", $$); }
      | DOUBLENUMBER   {
            $$ = astnode_create(NODE_UNKNOWN, NULL, NULL);  $$->token = 255 + yytoken;
            astnode_set_prefix("double(", $$); astnode_set_postfix(")", $$);
            char* tmp = strdup(yytext);
	    tmp[strlen(tmp)-1] = '\0'; // Drop the 'd' postfix
	    astnode_set_buffer(tmp, $$);
	    free(tmp);
        }
      ;
string: STRING         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; }
if: IF                 { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
elif: ELIF             { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
else: ELSE             { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ",$$); };
while: WHILE           { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
for: FOR               { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
in: IN                 { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
break_node: BREAK { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
continue_node: CONTINUE { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
device_only:  DEVICE_ONLY{ $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
communicated: COMMUNICATED { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
dims: DIMS { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("dims", $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
halo: HALO { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("halo", $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
precision: PRECISION { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("precision", $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
field_order: FIELD_ORDER{ $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(RUNTIME_COMPILATION ? "inactive" : "field_order", $$); $$->token = 255 + DIMS; astnode_set_postfix(" ", $$); };
dconst_ql: DCONST_QL   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_x:  PROFILE_X   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_y:  PROFILE_Y   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_z:  PROFILE_Z   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_xy: PROFILE_XY   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_xz: PROFILE_XZ   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_yx: PROFILE_YX   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_yz: PROFILE_YZ   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_zx: PROFILE_ZX   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
profile_zy: PROFILE_ZY   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
override: OVERRIDE { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
const_ql: CONST_QL     { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
shared: SHARED { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
dynamic: DYNAMIC_QL { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
constexpr: CONSTEXPR     { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
run_const: RUN_CONST   { 						
	 								$$ = astnode_create(NODE_UNKNOWN, NULL, NULL); 
  									astnode_set_buffer(RUNTIME_COMPILATION ? "run_const" : "dconst", $$);
                                                                        $$->token =  RUNTIME_COMPILATION ? 255 + yytoken : DCONST_QL;
		       };
output: OUTPUT         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
global: GLOBAL         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
input:  INPUT          { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
global_ql: GLOBAL_MEMORY_QL{ $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
auxiliary: AUXILIARY   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
single_precision: SINGLE_PRECISION { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
half_precision: HALF_PRECISION { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
dead:      DEAD        { 
    			if(!ALLOW_DEAD_VARIABLES) {fatal("%s","Must have ALLOW_DEAD_VARIABLES=ON to have dead variables!\n"); }
    			$$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); 
		       };
int: INT               { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
size_t_node:  SIZE_T         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
long_long: LONG_LONG   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
long     : LONG        { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
uint: UINT             { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
real: REAL             { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("AcReal", $$); /* astnode_set_buffer(yytext, $$); */ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
float:  FLOAT          { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(AC_DOUBLE_PRECISION ? "float" : "AcReal", $$); /* astnode_set_buffer(yytext, $$); */ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
double: DOUBLE         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(AC_DOUBLE_PRECISION ? "AcReal": "double", $$); /* astnode_set_buffer(yytext, $$); */ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
half: HALF { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("__half", $$); /* astnode_set_buffer(yytext, $$); */ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
bool: BOOL             { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("bool", $$); /* astnode_set_buffer(yytext, $$); */ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
matrix: MATRIX         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("AcMatrix", $$); /* astnode_set_buffer(yytext, $$); */ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
tensor: TENSOR { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("AcTensor", $$); /* astnode_set_buffer(yytext, $$); */ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
field: FIELD           { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
complex_field: COMPLEX_FIELD           { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
stencil: STENCIL       { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("Stencil", $$); /*astnode_set_buffer(yytext, $$);*/ $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
return: RETURN         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("return", $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$);};
kernel: KERNEL         { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("Kernel", $$); $$->token = 255 + yytoken; };
vtxbuffer: VTXBUFFER   { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("VertexBufferHandle", $$); $$->token = 255 + yytoken; };
computesteps: COMPUTESTEPS { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("ComputeSteps", $$); $$->token = 255 + yytoken; };
boundconds: BOUNDCONDS{ $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("BoundConds", $$); $$->token = 255 + yytoken; };
intrinsic: INTRINSIC{ $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("intrinsic", $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$);};
inline: INLINE { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("inline", $$); $$->token = 255 + yytoken; };
elemental: ELEMENTAL { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("elemental", $$); $$->token = 255 + yytoken; };
boundary_condition: BOUNDARY_CONDITION { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("boundary_condition", $$); $$->token = 255 + yytoken;};
no_swap: NO_SWAP { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("no_swap", $$); $$->token = 255 + yytoken;};
raytrace: RAYTRACE { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken;};
fixed_boundary    : FIXED_BOUNDARY     { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("fixed_boundary", $$); $$->token = 255 + yytoken;};
utility: UTILITY { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("utility", $$); $$->token = 255 + yytoken;};
profile: PROFILE       { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; astnode_set_postfix(" ", $$); };
sum: SUM               { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("sum", $$); $$->token = 255 + yytoken; };
max: MAX               { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("max", $$); $$->token = 255 + yytoken; };
exp_sum: EXP_SUM { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("exp_sum", $$); $$->token = 255 + yytoken; };
pair_sum: PAIR_SUM { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer("pair_sum", $$); $$->token = 255 + yytoken; };
struct_type: STRUCT_TYPE { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
enum_type: ENUM_TYPE { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; };
hostdefine: HOSTDEFINE { $$ = astnode_hostdefine(yytext,yytoken);};

/*
 * =============================================================================
 * Structure Definitions 
 * =============================================================================
*/

function_call_list: function_call {$$ = astnode_create(NODE_UNKNOWN,$1,NULL); }
		  | function_call_list  function_call {$$ = astnode_create(NODE_UNKNOWN,$1,$2);}
		  ;

steps_definition_call: identifier '(' identifier ')' {$$ = astnode_create(NODE_UNKNOWN,$1,$3);}
		     ;
boundconds_definition: boundconds identifier '{' function_call_list '}' {$$ = astnode_create(NODE_BOUNDCONDS_DEF, $2, $4);}
	       ;
steps_definition: computesteps steps_definition_call '{' function_call_list '}' {$$ = astnode_create(NODE_TASKGRAPH_DEF, $2, $4);}
steps_definition: computesteps steps_definition_call '{''}' {$$ = astnode_create(NODE_TASKGRAPH_DEF, $2, NULL);}
	       ;


struct_definition:     struct_name'{' declarations '}' {
                        $$ = astnode_create(NODE_STRUCT_DEF,$1,$3);
			char* tmp = strdup($$->lhs->buffer);
			strip_whitespace(tmp);
			astnode_set_buffer(tmp,$$->lhs);
			free(tmp);
                 }
		 ;
enum_definition: enum_name '{' declaration_list_trailing_allowed '}'{
                        $$ = astnode_create(NODE_ENUM_DEF,$1,$3);
			char* tmp = strdup($1->buffer);
		        strip_whitespace(tmp);
			astnode_set_buffer(tmp,$1);
			free(tmp);
		}
		| enum_name '{' assignment_list '}' {
                        $$ = astnode_create(NODE_ENUM_DEF,$1,$3);
			char* tmp = strdup($1->buffer);
		        strip_whitespace(tmp);
			astnode_set_buffer(tmp,$1);
			free(tmp);
		}
		;

/*
 * =============================================================================
 * Types
 * =============================================================================
*/
scalar_type_specifier: 
		int          { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | size_t_node  { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | uint         { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | long         { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | long_long    { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | real         { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | float        { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | double       { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | half         { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | bool         { $$ = astnode_create(NODE_TSPEC, $1, NULL); }


non_scalar_arr_types:
                 field            { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
               | struct_type      { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
               | complex_field    { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
type_specifier: 
	        scalar_type_specifier {$$ = astnode_create(NODE_UNKNOWN,$1,NULL); }
	      | scalar_type_specifier '[' ']' {
				$$ = astnode_create(NODE_UNKNOWN,$1,NULL); 
				astnode_sprintf($1->lhs,"%s*",$1->lhs->buffer);
			}
	      | non_scalar_arr_types '[' ']' {
				$$ = astnode_create(NODE_UNKNOWN,$1,NULL); 
				astnode_sprintf($1->lhs,"%s*",$1->lhs->buffer);
			}
              | matrix       { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | tensor       { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | matrix '[' expression ']'
		{ 
		   astnode_sprintf($1,"AcMatrixN<%s>",combine_all_new($3));
  		}
              | field         { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | complex_field { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | stencil      { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | raytrace '(' expression_list ')' { $$ = astnode_create(NODE_TSPEC, $1, $3); }
              | enum_type    { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | vtxbuffer    { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
	      | kernel       { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | profile { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | struct_type  { $$ = astnode_create(NODE_TSPEC, $1, NULL); }
              | profile_x                   { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_y                   { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_z                   { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_xy                  { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_xz                  { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_yx                  { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_yz                  { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_zx                  { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              | profile_zy                  { $$ = astnode_create(NODE_TSPEC, $1, NULL);}
              ;

type_specifiers: type_specifiers ',' type_specifier {$$ = astnode_create(NODE_UNKNOWN,$1,$3); }
	       | type_specifier  {$$ = astnode_create(NODE_UNKNOWN,$1,NULL); }
	       ;


type_qualifier: sum          { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | max          { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | exp_sum      { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | pair_sum     { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | device_only  { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | communicated { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | dims '(' expression ')' { $$ = astnode_create(NODE_TQUAL, $1, $3); }
              | precision '(' expression ')' { $$ = astnode_create(NODE_TQUAL, $1, $3); }
              | halo '(' expression ')' { $$ = astnode_create(NODE_TQUAL, $1, $3); }
              | field_order '(' expression ')' { $$ = astnode_create(NODE_TQUAL, $1, $3); 
						int err = 0;
						int res = eval_int($3, const_int_values, const_ints, run_const_int_values, run_const_ints, false, &err);
						if(err)
					        {	
							
							fprintf(stderr,"AC WARNING was not able to parse %s into an integer in field_order so replacing it with -1!\n",
							combine_all_new_with_whitespace($3));
							res = -1;
						}
						set_buffers_empty($3);
						astnode_set_buffer(itoa(res),$3);
						$3->lhs = NULL;
						$3->rhs = NULL;
						$3->type = NODE_UNKNOWN;
						}
              | dconst_ql    { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | override     { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | const_ql     { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | shared       { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | dynamic      { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | constexpr    { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | run_const    { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | global_ql    { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | output       { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | input        { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | global{ $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | auxiliary    { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | single_precision { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | half_precision { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | dead         { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | inline       { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | elemental    { $$ = astnode_create(NODE_TQUAL, $1, NULL); }
              | boundary_condition     { $$ = astnode_create(NODE_TQUAL, $1, NULL);}
              | no_swap                { $$ = astnode_create(NODE_TQUAL, $1, NULL);}
              | fixed_boundary         { $$ = astnode_create(NODE_TQUAL, $1, NULL);}
              | utility                { $$ = astnode_create(NODE_TQUAL, $1, NULL);}
              ;

type_qualifiers: type_qualifiers type_qualifier {$$ = astnode_create(NODE_UNKNOWN,$1,$2); }
	       | type_qualifier {$$ = astnode_create(NODE_UNKNOWN,$1,NULL); }
	       ;




/*
 * =============================================================================
 * Operators
 * =============================================================================
*/


unary_op: '-'        { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = UNARY_OP; }
        | '+'        { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = UNARY_OP; }
        | '!'        { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = UNARY_OP; }
        | '&'        { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = UNARY_OP; }
        | UNARY_OP  { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$);  $$->token = UNARY_OP; }
        ;

assignment_op: ASSIGNOP    { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL); astnode_set_buffer(yytext, $$); $$->token = 255 + yytoken; }
             ;

/*
 * =============================================================================
 * Expressions
 * =============================================================================
*/

primary_expression: identifier         { $$ = astnode_create(NODE_PRIMARY_EXPRESSION, $1, NULL); }
                  | number             { $$ = astnode_create(NODE_PRIMARY_EXPRESSION, $1, NULL); }
                  | string             { $$ = astnode_create(NODE_PRIMARY_EXPRESSION, $1, NULL); }
	          | default_initializer { $$ = astnode_create(NODE_PRIMARY_EXPRESSION, $1, NULL); }
                  ;

struct_initializer: 
                  '{' expression_list_trailing_allowed '}' { $$ = astnode_create(NODE_STRUCT_INITIALIZER, $2, NULL); astnode_set_prefix("{", $$); astnode_set_postfix("}", $$); }
		  ;

base_identifier:
		  identifier         { $$ = astnode_create(NODE_PRIMARY_EXPRESSION, $1, NULL); }
                  | base_identifier '[' expression ']' { $$ = astnode_create(NODE_ARRAY_ACCESS, $1, $3); astnode_set_infix("[", $$); astnode_set_postfix("]", $$); }
                  | base_identifier '.' identifier     { $$ = astnode_create(NODE_STRUCT_EXPRESSION, $1, $3); astnode_set_infix(".", $$); set_identifier_type(NODE_MEMBER_ID, $$->rhs); }
		  ;

struct_access_expression:
                   base_identifier '.' identifier          { $$ = astnode_create(NODE_STRUCT_EXPRESSION, $1, $3); astnode_set_infix(".", $$); set_identifier_type(NODE_MEMBER_ID, $$->rhs); }
		  | func_call '.' identifier               { $$ = astnode_create(NODE_STRUCT_EXPRESSION, $1, $3); astnode_set_infix(".", $$); set_identifier_type(NODE_MEMBER_ID, $$->rhs); }

func_call:
                    primary_expression '(' ')'                 { $$ = astnode_create(NODE_FUNCTION_CALL, $1, NULL); astnode_set_infix("(", $$); astnode_set_postfix(")", $$); }
                  | primary_expression '(' expression_list ')' { $$ = astnode_create(NODE_FUNCTION_CALL, $1, $3); astnode_set_infix("(", $$); astnode_set_postfix(")", $$); } 
                  | struct_access_expression '(' expression_list ')' { $$ = astnode_create(NODE_FUNCTION_CALL, $1, $3); astnode_set_infix("(", $$); astnode_set_postfix(")", $$); } 


postfix_expression: primary_expression                         { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
                  | base_identifier '[' expression ']'      { $$ = astnode_create(NODE_ARRAY_ACCESS, $1, $3); astnode_set_infix("[", $$); astnode_set_postfix("]", $$); }
                  | func_call                                {$$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
		  | struct_access_expression {$$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
                  | type_specifier '(' expression_list ')'     { $$ = astnode_create(NODE_UNKNOWN, $1, $3);   
								 $$->expr_type = intern(combine_all_new($$->lhs)); 
								 astnode_set_postfix(")", $$);  
								 astnode_set_infix("(", $$); 
								 //TP: do special transformation from struct(a,b,c) --> (struct){a,b,c} to ensure backwards compatibility
								 if(get_node_by_token(STRUCT_TYPE,$$->lhs))
								 {
								 	astnode_set_postfix("}", $$);  
								 	astnode_set_infix("{", $$); 

								 	astnode_set_prefix("(", $$); 
								 	astnode_set_infix("){", $$);  
								 	astnode_set_postfix("}", $$);  
								 }
								 $$->lhs->type ^= NODE_TSPEC; $$->token = CAST; /* Unset NODE_TSPEC flag, casts are handled as functions */ 
							       }
                  | '(' type_specifier ')' struct_initializer { 
						$$ = astnode_create(NODE_UNKNOWN, $2, $4); 
						astnode_set_prefix("(",$$);
						astnode_set_infix(")",$$);
						$$->token = CAST;
						}
                  | '(' type_specifier ')' func_call { 
						$$ = astnode_create(NODE_UNKNOWN, $2, $4);
						astnode_set_prefix("(",$$);
						astnode_set_infix(")",$$);
						$$->token = CAST;
						}
                  | '(' type_specifier ')' primary_expression { 
						$$ = astnode_create(NODE_UNKNOWN, $2, $4);
						astnode_set_prefix("(",$$);
						astnode_set_infix(")",$$);
						$$->token = CAST;
						}
                  | '[' expression_list ']' { $$ = astnode_create(NODE_ARRAY_INITIALIZER, $2, NULL); astnode_set_prefix("{", $$); astnode_set_postfix("}", $$); }
                  | '[' ']' { 
				ASTNode* empty_list = astnode_create(NODE_UNKNOWN,NULL,NULL);
				$$ = astnode_create(NODE_ARRAY_INITIALIZER, empty_list, NULL); astnode_set_prefix("{", $$); astnode_set_postfix("}", $$); }
		  | struct_initializer {$$ = astnode_create(NODE_UNKNOWN,$1,NULL); }
                  | '(' expression ')' { $$ = astnode_create(NODE_UNKNOWN, $2, NULL); astnode_set_prefix("(", $$); astnode_set_postfix(")", $$); }


unary_expression: postfix_expression          { $$ = astnode_create(NODE_EXPRESSION, $1, NULL); $$->token = UNARY;}
                | unary_op postfix_expression { $$ = astnode_create(NODE_EXPRESSION, $1, $2);   $$->token = UNARY;}
                ;

//Plus and minus have to be in the parser since based on context they are unary or binary ops

binary_expression: 
		  expression '/' expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer("/",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1,rhs);
					}
		 | expression '*' expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer("*",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1,rhs); 
					}
		 
		 | expression '+' expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer("+",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1,rhs);
					}
		 | expression '-' expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer("-",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1,rhs); 
					}
		| expression '<' expression { 
				 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
								astnode_set_buffer("<",op);
								op->token = BINARY_OP;
				 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
												op, $3);
				 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
							}
		| expression '|' expression { 
				 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
								astnode_set_buffer("|",op);
								op->token = BINARY_OP;
				 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
												op, $3);
				 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
							}
		| expression '>' expression { 
				 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
								astnode_set_buffer(">",op);
								op->token = BINARY_OP;
				 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
												op, $3);
				 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
							}
		| expression EQ expression { 
				 			ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
							astnode_set_buffer("==",op);
							op->token = BINARY_OP;
				 			ASTNode* rhs = astnode_create(NODE_UNKNOWN,
											op, $3);
				 			$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression LEQ expression { 
				 			ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
							astnode_set_buffer("<=",op);
							op->token = BINARY_OP;
				 			ASTNode* rhs = astnode_create(NODE_UNKNOWN,
											op, $3);
				 			$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression GEQ expression { 
				 			ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
							astnode_set_buffer(">=",op);
							op->token = BINARY_OP;
				 			ASTNode* rhs = astnode_create(NODE_UNKNOWN,
											op, $3);
				 			$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression NEQ expression { 
				 			ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
							astnode_set_buffer("!=",op);
							op->token = BINARY_OP;
				 			ASTNode* rhs = astnode_create(NODE_UNKNOWN,
											op, $3);
				 			$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression AND expression { 
				 			ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
							astnode_set_buffer("&&",op);
							op->token = BINARY_OP;
				 			ASTNode* rhs = astnode_create(NODE_UNKNOWN,
											op, $3);
				 			$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression OR expression { 
				 			ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
							astnode_set_buffer("||",op);
							op->token = BINARY_OP;
				 			ASTNode* rhs = astnode_create(NODE_UNKNOWN,
											op, $3);
				 			$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression SHIFT_LEFT expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer("<<",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression SHIFT_RIGHT expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer(">>",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression MOD expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer("%",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
		| expression '&' expression { 
		 				ASTNode* op = astnode_create(NODE_UNKNOWN,NULL,NULL);
						astnode_set_buffer("&",op);
						op->token = BINARY_OP;
		 				ASTNode* rhs = astnode_create(NODE_UNKNOWN,
										op, $3);
		 				$$ = astnode_create(NODE_BINARY_EXPRESSION,$1, rhs); 
					}
                 ;
expression: unary_expression             { $$ = astnode_create(NODE_EXPRESSION, $1, NULL); }
	  | expression QUESTION expression ':' expression           
		{ 
			ASTNode* cond = $1;
			ASTNode* choose = $$ = astnode_create(NODE_UNKNOWN,$3,$5);
			astnode_set_prefix("?",$$->lhs);
			astnode_set_prefix(":",$$->rhs);
			$$ = astnode_create(NODE_TERNARY_EXPRESSION,cond,choose); 
		} 
          | binary_expression { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }


expression_list: expression                     { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
               | expression_list ',' expression { $$ = astnode_create(NODE_UNKNOWN, $1, $3); astnode_set_infix(",", $$); }
               ;

expression_list_trailing_allowed: expression                     { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
               | expression_list_trailing_allowed ',' expression { $$ = astnode_create(NODE_UNKNOWN, $1, $3); astnode_set_infix(",", $$); }
               | expression_list_trailing_allowed ',' {$$ = $1;}
               ;


/*
 * =============================================================================
 * Definitions and Declarations
 * =============================================================================
*/
variable_definition: declaration { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); astnode_set_postfix(";", $$); $$->token = VARIABLE_DECLARATION;}
                   | assignment  { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); astnode_set_postfix(";", $$); }
                   ;

intrinsic_body: identifier {$$ = astnode_create(NODE_UNKNOWN, $1,NULL); }
	      | identifier '(' type_specifiers ')' {  $$ = astnode_create(NODE_UNKNOWN,$1,$3); }
	      ;

intrinsic_type_declaration: type_declaration intrinsic
			    {
				$$ = astnode_create(NODE_UNKNOWN,$1,$2);  
			    }
intrinsic_definition:  
		    intrinsic_type_declaration intrinsic_body {
		    		$$ = astnode_create(NODE_DECLARATION, $1, $2);
				$$ -> type |= NODE_NO_OUT;
                		set_identifier_type(NODE_FUNCTION_ID, $2);
				node_vec qualifiers = VEC_INITIALIZER;
				push_node(&qualifiers,create_type_qualifier("intrinsic"));
 				if($$->lhs->lhs)
                                {
                                        if(count_num_of_nodes_in_list($$->lhs->lhs) == 1 && !strcmp(get_node(NODE_TSPEC,$$->lhs->lhs)->lhs->buffer,"AcReal"))
					      push_node(&qualifiers,create_type_qualifier("AcReal"));
                                }
				ASTNode* tqualifiers = build_list_node(qualifiers,"");
				free_node_vec(&qualifiers);
				ASTNode* types = astnode_create(NODE_UNKNOWN,tqualifiers,NULL);
                                $$->rhs->lhs->rhs = types;
                                types->parent = $$->rhs->lhs->rhs;

		    }
		     ;
variable_definitions: non_null_declaration { 
		    		$$ = astnode_create(NODE_UNKNOWN, $1, NULL); 
				astnode_set_postfix(";", $$); 
			}
                   |  type_declaration assignment_list  
				{ 
				  if(!get_node(NODE_TSPEC,$1))
				  {
				  	fprintf(stderr,"Fatal error: all global variables have to have a type specifier\n");
				  	fprintf(stderr,"Offending variable: %s\n",get_node_by_token(IDENTIFIER,$2)->buffer);
				  	exit(EXIT_FAILURE);
				  }
				  $$ = astnode_create(NODE_ASSIGN_LIST, $1, $2); $$->type |= NODE_DECLARATION; astnode_set_postfix(";", $$); 
				  //if list assignment make the type a pointer type
				  const ASTNode* assignment = get_node(NODE_ASSIGNMENT, $2);
				  if(get_node(NODE_ARRAY_INITIALIZER,assignment->rhs))
				  {
					ASTNode* tspec = (ASTNode*) get_node(NODE_TSPEC,$1);
					astnode_sprintf(tspec->lhs,"%s*",tspec->lhs->buffer);
				  }
				}
                   ;


assignment_list_leaf: base_identifier assignment_op expression {
		    							$$ = astnode_create(NODE_ASSIGNMENT,$1,$3);
								 }
		    ;
assignment_list: assignment_list ',' assignment_list_leaf {$$ = astnode_create(NODE_UNKNOWN,$1,$3);}
	       | assignment_list_leaf {$$ = astnode_create(NODE_UNKNOWN,$1,NULL);}

declarations: declarations declaration {$$ = astnode_create(NODE_UNKNOWN, $1,$2); }
	    | declaration {$$ = astnode_create(NODE_UNKNOWN, $1,NULL); }
	    ;
non_null_declaration: type_declaration declaration_list { 

				if(!get_node(NODE_TSPEC,$1))
				{
					fprintf(stderr,"Fatal error: all global variables have to have a type specifier\n");
					fprintf(stderr,"Offending variable: %s\n",get_node_by_token(IDENTIFIER,$2)->buffer);
					exit(EXIT_FAILURE);
				}

		    		$$ = astnode_create(NODE_DECLARATION | NODE_GLOBAL, $1, $2); 
			}
           ;

declaration: type_declaration  declaration_list { $$ = astnode_create(NODE_DECLARATION, $1, $2); }
	   //| type_declaration  '{' declaration_list '}' { $$ = astnode_create(NODE_DECLARATION, $1, $2); }
           ;



declaration_list: base_identifier { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
                | declaration_list ',' base_identifier { $$ = astnode_create(NODE_UNKNOWN, $1, $3); astnode_set_infix(";", $$); /* Note ';' infix */ }
                ;

declaration_list_trailing_allowed:     base_identifier { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
                | declaration_list ',' base_identifier { $$ = astnode_create(NODE_UNKNOWN, $1, $3); astnode_set_infix(",", $$); /* Note ';' infix */ }
                | declaration_list ',' {$$ = $1;}
                ;

parameter: type_declaration identifier { $$ = astnode_create(NODE_DECLARATION, $1, $2); }
         ;

parameter_list: parameter                    { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
              | parameter_list ',' parameter { $$ = astnode_create(NODE_UNKNOWN, $1, $3); astnode_set_infix(",", $$); }
              ;

type_declaration: /* Empty */                            { $$ = astnode_create(NODE_UNKNOWN, NULL, NULL);}
                | type_specifier                         { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
                | type_qualifiers                        { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
                | type_qualifiers type_specifier         { $$ = astnode_create(NODE_UNKNOWN, $1, $2); }
                ;


assignment: declaration assignment_body { 
	  		$$ = astnode_create(NODE_ASSIGNMENT, $1, $2); 
			//Convert C-arrays to AcArrays to standardize all arrays to AcArrays such that each DSL array has the same functionality.
			//If the std::array implementation was better on HIP could also not require type specifier since it could be inferred
			if($2->prefix && !strcmp($2->prefix,"[]"))
			{
				ASTNode* tspec = (ASTNode*)get_node(NODE_TSPEC,$1);
				if(tspec)
				{
					astnode_set_prefix("",$2);
					astnode_sprintf(tspec->lhs,"AcArray<%s,%d>",tspec->lhs->buffer,count_num_of_nodes_in_list($2->rhs));
				}
			}
			if(get_node(NODE_ARRAY_INITIALIZER,$2))
			{
				ASTNode* tspec = (ASTNode*)get_node(NODE_TSPEC,$1);
				if(tspec)
				{
					astnode_sprintf(tspec->lhs,"AcArray<%s,%d>",tspec->lhs->buffer,count_num_of_nodes_in_list(get_node(NODE_ARRAY_INITIALIZER,$2)->lhs));
				}
			}
			const int num_of_elems = count_num_of_nodes_in_list($1->rhs);
			if(num_of_elems > 1)
			{
				astnode_set_prefix("auto [",$1);
				astnode_set_postfix("]",$1);
				add_no_auto($1, NULL);
                                astnode_change_infixes($1,";",",");
			}
		}
          ;


assignment_body: assignment_op expression_list
	       {
                    $$ = astnode_create(NODE_UNKNOWN, $1, $2);

		    const int n_vars = count_num_of_nodes_in_list($$->rhs);
                    if (n_vars > 1) {
			ASTNode* rhs = astnode_create(NODE_ARRAY_INITIALIZER,$$->rhs,NULL);
			astnode_set_prefix("{",rhs);
			astnode_set_postfix("}",rhs);
			$$->rhs = rhs;
                    }

                }
               ;

/*
 * =============================================================================
 * Statements
 * =============================================================================
*/

basic_statement: 
	   variable_definition  { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
         | return expression    { $$ = astnode_create(NODE_UNKNOWN, $1, $2); astnode_set_postfix(";", $$); }
         | function_call        { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); astnode_set_postfix(";", $$); $$->token = NON_RETURNING_FUNC_CALL;}
         ;

non_selection_statement: 
	   basic_statement { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); $$->token = BASIC_STATEMENT;}
         | iteration_statement  { $$ = astnode_create(NODE_BEGIN_SCOPE, $1, NULL); }
         ;

statement: selection_statement     { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); $$->token = STATEMENT;}
	 | non_selection_statement {$$ = astnode_create(NODE_UNKNOWN, $1, NULL);  $$->token = STATEMENT;}
         ;


statement_list: statement                { $$ = astnode_create(NODE_STATEMENT_LIST_HEAD, $1, NULL); }
              | statement_list statement { $$ = astnode_create(NODE_STATEMENT_LIST_HEAD, $1, $2);}
              ;


compound_statement: '{' '}'                { $$ = astnode_create(NODE_BEGIN_SCOPE, NULL, NULL); astnode_set_prefix("{", $$); astnode_set_postfix("}", $$); }
                  | '{' statement_list '}' { 
						$$ = astnode_create(NODE_BEGIN_SCOPE, $2, NULL); astnode_set_prefix("{", $$); astnode_set_postfix("}", $$); 
					   }
                  ;

selection_statement: if if_statement        { $$ = astnode_create(NODE_UNKNOWN, $1, $2); $$->token = SELECTION_STATEMENT; }
                   ;

if_statement: expression if_root  {$$ = astnode_create(NODE_IF, $1, $2); astnode_set_prefix("(",$$); astnode_set_infix(")",$$); }
	    
if_root: compound_statement else_statement { $$ = astnode_create(NODE_UNKNOWN, $1, $2);}
       | non_selection_statement else_statement { 
						        ASTNode* statement = astnode_create(NODE_UNKNOWN,$1,NULL);
							statement->token = STATEMENT;
							ASTNode* statement_list = astnode_create(NODE_STATEMENT_LIST_HEAD, statement, NULL);
							ASTNode* compound_statement = astnode_create(NODE_BEGIN_SCOPE,statement_list,NULL); 
							astnode_set_prefix("{",compound_statement); astnode_set_postfix("}",compound_statement);  
							$$ = astnode_create(NODE_UNKNOWN, compound_statement, $2);
						}
       | compound_statement elif_statement { $$ = astnode_create(NODE_UNKNOWN, $1, $2);}
       | non_selection_statement elif_statement { 
						        ASTNode* statement = astnode_create(NODE_UNKNOWN,$1,NULL);
							statement->token = STATEMENT;
							ASTNode* statement_list = astnode_create(NODE_STATEMENT_LIST_HEAD, statement, NULL);
							ASTNode* compound_statement = astnode_create(NODE_BEGIN_SCOPE,statement_list,NULL); 
							astnode_set_prefix("{",compound_statement); astnode_set_postfix("}",compound_statement);  
							$$ = astnode_create(NODE_UNKNOWN, compound_statement, $2);
						}       
       | compound_statement { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); 
				if($$->lhs->lhs)
				{
					const int n_statements = count_num_of_nodes_in_list($$->lhs->lhs);
					if(n_statements == 1)
					{
						//$$->lhs->type = NODE_UNKNOWN;
					}
				}
			    }

       | statement 	    {  
				ASTNode* statement_list = astnode_create(NODE_STATEMENT_LIST_HEAD, $1, NULL);
				ASTNode* compound_statement = astnode_create(NODE_BEGIN_SCOPE,statement_list,NULL); astnode_set_prefix("{",compound_statement); astnode_set_postfix("}",compound_statement);  
				$$ = astnode_create(NODE_UNKNOWN, compound_statement, NULL);
			    }
         ;

elif_statement: elif if_statement                 { $$ = astnode_create(NODE_UNKNOWN, $1, $2); }
              ;

else_statement: else compound_statement { $$ = astnode_create(NODE_UNKNOWN, $1, $2); }
	      | else statement          {  

						ASTNode* statement_list = astnode_create(NODE_STATEMENT_LIST_HEAD, $2, NULL);
						ASTNode* compound_statement = astnode_create(NODE_BEGIN_SCOPE,statement_list,NULL); 
						astnode_set_prefix("{",compound_statement); astnode_set_postfix("}",compound_statement);  
						$$ = astnode_create(NODE_UNKNOWN, $1, compound_statement);
					}
              ;

iteration_statement: while_statement compound_statement { $$ = astnode_create(NODE_UNKNOWN, $1, $2); }
                   | for_statement compound_statement   { $$ = astnode_create(NODE_UNKNOWN, $1, $2); }
                   //TP: a body without braces is put into a compound statement like for if statements: the passes that add statements
                   //    (e.g. the hoisting and inlining of calls) assume each statement is in a statement list of its own scope
                   | for_statement variable_definition  {
							ASTNode* basic = astnode_create(NODE_UNKNOWN, $2, NULL);
							$$ = astnode_create(NODE_UNKNOWN, $1, wrap_in_compound_statement(basic));
						}
                   | for_statement function_call        {
							ASTNode* basic = astnode_create(NODE_UNKNOWN, $2, NULL);
							astnode_set_postfix(";", basic);
							basic->token = NON_RETURNING_FUNC_CALL;
							$$ = astnode_create(NODE_UNKNOWN, $1, wrap_in_compound_statement(basic));
						}
                   ;

while_statement: while expression { $$ = astnode_create(NODE_UNKNOWN, $1, $2); astnode_set_infix("(", $$); astnode_set_postfix(")", $$); }
               ;

for_statement: for for_expression { $$ = astnode_create(NODE_UNKNOWN, $1, $2); astnode_set_infix("(", $$); astnode_set_postfix(")", $$); }
             ;

for_expression: identifier in expression {
			ASTNode* lhs = create_declaration($1->buffer,NULL,NULL);
    			$$ = astnode_create(NODE_UNKNOWN, lhs, $3);
			astnode_set_buffer(":",$$);
			$$->token = IN_RANGE;
	      }
	      | identifier in range {
			//TP: this is a little ugly but much better than having the identifier in infix and postfixes
			//TODO: clean
			ASTNode* init_expression = $3->lhs;
			ASTNode* end_expression  = $3->rhs;

			//TP: hack to suppress warnings about different signed comparisons for loops like: i in 0:size(arr)
			//TP: either use this or make size calls return an int
			//TP: for now return int from size calls, not sure which is better...
			//{
			//	const char* end_str = combine_all_new(end_expression);
			//	if(strstr(end_str,"size("))
			//		$1->expr_type = intern("size_t");
			//}
			ASTNode* init = astnode_create(NODE_UNKNOWN,init_expression,astnode_dup($1,NULL));
			astnode_set_prefix("=",init);
			astnode_set_prefix(";",init->rhs);
			astnode_set_postfix("<",init->rhs);

			ASTNode* end = astnode_create(NODE_UNKNOWN,end_expression,astnode_dup($1,NULL));
			astnode_set_infix(";++",end);

			ASTNode* range = astnode_create(NODE_UNKNOWN,init,end);
			range->token = RANGE;	

    			$$ = astnode_create(NODE_UNKNOWN, $1,range);
	      }
	      ;

range: expression ':' expression { $$ = astnode_create(NODE_UNKNOWN, $1, $3); $$->token = RANGE;}
     ;

/*
 * =============================================================================
 * Functions
 * =============================================================================
*/
function_definition: declaration function_body {
                        $$ = astnode_create(NODE_UNKNOWN, $1, $2);
			if(get_node(NODE_TSPEC,$$->lhs) && strcmp(get_node(NODE_TSPEC,$$->lhs)->lhs->buffer,"Kernel"))
			{
				fprintf(stderr,"%s","Fatal error: can't specify the type of functions, since they will be inferred\n");
				fprintf(stderr,"%s","Consider instead leaving a code comment telling the return type\n");
				fprintf(stderr,"Offending function: %s\n",get_node_by_token(IDENTIFIER,$$->lhs)->buffer);
				assert(false);
				exit(EXIT_FAILURE);
			}

			if(has_qualifier($$,EXTERN_STR))
			{
				$$->type |= NODE_NO_OUT;
			}

                        ASTNode* fn_identifier = get_node_by_token(IDENTIFIER, $$->lhs);
                        assert(fn_identifier);
                        set_identifier_type(NODE_FUNCTION_ID, fn_identifier);

                        if (get_node_by_token(KERNEL, $$)) {
			    astnode_set_prefix(KERNEL_PREFIX,$$);
                            $$->type |= NODE_KFUNCTION;
			    if($$->rhs->lhs) $$->rhs->lhs->type |= NODE_NO_OUT;
                            // Set kernel built-in variables
                            const char* default_param_list=  "(const int3 start, const int3 end, DeviceVertexBufferArray vba";
                            astnode_set_prefix(default_param_list, $$->rhs);
                        } else {
                            astnode_set_infix(" __attribute__((unused)) =[&]", $$);
                            astnode_set_postfix(";", $$);
                            $$->type |= NODE_DFUNCTION;
                            set_identifier_type(NODE_DFUNCTION_ID, fn_identifier);

                            // Pass device function parameters by const reference
                            if ($$->rhs->lhs) {
                                set_identifier_prefix("const ", $$->rhs->lhs);
                                set_identifier_infix("&", $$->rhs->lhs);
                            }
			    ASTNode* tdecl = $$->lhs->lhs;
			    if(!tdecl->lhs && INLINING)
			    {
				    ASTNode* tqualifiers = create_type_qualifiers("inline");
				    tqualifiers -> parent = tdecl;
				    tdecl->lhs = tqualifiers;
			    }
                        }
                    }
                   ;

function_body: '(' ')' compound_statement                { $$ = astnode_create(NODE_BEGIN_SCOPE, NULL, $3); astnode_set_prefix("(", $$); astnode_set_infix(")", $$); }
             | '(' parameter_list ')' compound_statement { $$ = astnode_create(NODE_BEGIN_SCOPE, $2, $4); astnode_set_prefix("(", $$); astnode_set_infix(")", $$); }
             ;

function_call: declaration '(' ')'                 { $$ = astnode_create(NODE_FUNCTION_CALL, $1, NULL); astnode_set_infix("(", $$); astnode_set_postfix(")", $$); }
             | declaration '(' expression_list ')' { $$ = astnode_create(NODE_FUNCTION_CALL, $1, $3); astnode_set_infix("(", $$); astnode_set_postfix(")", $$);   }
             | break_node { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
             | continue_node { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
             ;

/*
 * =============================================================================
 * Stencils
 * =============================================================================
*/
assignment_body_designated: assignment_op expression { $$ = astnode_create(NODE_UNKNOWN, $1, $2); astnode_set_infix("\"", $$); astnode_set_postfix("\"", $$); }
          ;

stencilpoint: stencil_index_list assignment_body_designated { 
	    								$$ = astnode_create(NODE_UNKNOWN, $1, $2); 
									const int num_of_indexes = count_num_of_nodes_in_list($1);
									if(num_of_indexes != 3)	
									{
										assert(num_of_indexes == 3);
										fatal("Have to specify [z][y][x] offsets for stencils\n");
										exit(EXIT_FAILURE);
									}
							    }
            ;

stencil_index: '[' expression ']' { $$ = astnode_create(NODE_UNKNOWN, $2, NULL); astnode_set_prefix("[STENCIL_ORDER/2 +", $$); astnode_set_postfix("]", $$); }
     ;

stencil_index_list: stencil_index            { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
          | stencil_index_list stencil_index { $$ = astnode_create(NODE_UNKNOWN, $1, $2); }
          ;

stencilpoint_list: stencilpoint                       { $$ = astnode_create(NODE_UNKNOWN, $1, NULL); }
                 | stencilpoint_list ',' stencilpoint { $$ = astnode_create(NODE_UNKNOWN, $1, $3); astnode_set_infix(",", $$); }
                 | stencilpoint_list ',' { $$ = $1; }
                 ;

stencil_body: '{' stencilpoint_list '}' { $$ = astnode_create(NODE_BEGIN_SCOPE, $2, NULL); astnode_set_prefix("{", $$); astnode_set_postfix("},", $$); }
            ;

stencil_definition: declaration stencil_body { 
			const ASTNode* tspec = get_node(NODE_TSPEC,$1);
			const ASTNode* id = get_node_by_token(IDENTIFIER,$1);
			if(!tspec)
			{
				fprintf(stderr,"Please put the Stencil specifier on %s!\n",id->buffer);
				fprintf(stderr,"Please put the Stencil specifier on %s!\n",id->buffer);
				fprintf(stderr,"Please put the Stencil specifier on %s!\n",id->buffer);
			}
		  	$$ = astnode_create(NODE_STENCIL, $1, $2); set_identifier_type(NODE_FUNCTION_ID, $$->lhs); 
		  }
                  ;
%%

void
print(void)
{
    printf("%s\n", yytext);
}

int
yyerror(const char* str)
{
    int line_num = yyget_lineno();
    fprintf(stderr, "\n%s on line %d when processing char %d: [%s]\n", str, line_num, *yytext, yytext);
    char* line;
    size_t size = 0;
    ssize_t len = 0;
    for(int i=0;i<line_num;++i) len = getline(&line,&size,yyin_backup);
    (void)len;
    //if(len == -1) fatal("Was not able to get erronous line!\n");
    fprintf(stderr, "erroneous line: %s", line);
    fprintf(stderr, "in file: %s/%s\n\n",ACC_OUTPUT_DIR"/../api",stage4_name_backup);
    exit(EXIT_FAILURE);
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


void
set_identifier_prefix(const char* prefix, ASTNode* curr)
{
    assert(curr);
    if (curr->token == IDENTIFIER) {
        astnode_set_prefix(prefix, curr);
        return;
    }

    if (curr->rhs)
      set_identifier_prefix(prefix, curr->rhs);
    if (curr->lhs)
      set_identifier_prefix(prefix, curr->lhs);
}

void
set_identifier_infix(const char* infix, ASTNode* curr)
{
    assert(curr);
    if (curr->token == IDENTIFIER) {
        astnode_set_infix(infix, curr);
        return;
    }

    if (curr->rhs)
      set_identifier_infix(infix, curr->rhs);
    if (curr->lhs)
      set_identifier_infix(infix, curr->lhs);
}


static void process_global_array_declaration(ASTNode* variable_definition, ASTNode* declaration_list, const ASTNode* type_specifier)
{
                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);
		//make it an array type i.e. pointer

		if(!strstr(type_specifier->lhs->buffer,"*"))
			astnode_sprintf(type_specifier->lhs,"%s*",type_specifier->lhs->buffer);

		//if dconst array evaluate the dimension to a single integer to make further transformations easier
		const ASTNode* tqual = get_node(NODE_TQUAL,variable_definition);
		if(!tqual || has_qualifier(variable_definition,DCONST_STR))
		{
			
			node_vec dims = VEC_INITIALIZER;
			get_array_access_nodes(variable_definition,&dims);
			for(size_t i = 0; i < dims.size; ++i)
			{
				ASTNode* elem = (ASTNode*) dims.data[i];
				int err = 0;
				const int array_len = eval_int(elem, const_int_values, const_ints, run_const_int_values, run_const_ints, false, &err);
				if(err && has_qualifier(variable_definition,DCONST_STR)) 
				{
					const char* name = get_node_by_token(IDENTIFIER,variable_definition)->buffer;
					fprintf(stderr,"\n");
					fprintf(stderr,"AC WARNING demoting array %s from dconst to gmem since the dimensions are not known at compile-time!\n",
						name);
					fprintf(stderr,"AC WARNING demoting array %s from dconst to gmem since the dimensions are not known at compile-time!\n",
						name);
					fprintf(stderr,"AC WARNING demoting array %s from dconst to gmem since the dimensions are not known at compile-time!\n",
						name);
					fprintf(stderr ,"\n");
					change_qualifier(variable_definition,DCONST_STR,GLOBAL_MEM_STR);
				}
				else
				{
					set_buffers_empty(elem);
					astnode_set_buffer(itoa(array_len),elem);
				}
			}
			free_node_vec(&dims);
		}
		//NOTE: important to have if here because we can potentially transform dconst --> gmem above
		//if gmem simply replace const ints with numeric values to enable differentation of the const declarations
		//and the array dims and also to notice easily if dims are known statically
		if(has_qualifier(variable_definition,GLOBAL_MEM_STR))
		{
			node_vec dims = VEC_INITIALIZER;
			get_array_access_nodes(variable_definition,&dims);
			for(size_t i = 0; i < dims.size; ++i)
			{
				ASTNode* elem = (ASTNode*) dims.data[i];
				replace_const_ints(elem,const_int_values,const_ints);
				replace_const_ints(elem,run_const_int_values,run_const_ints);
				//Try to eval int, such that later we can assume all const int expressions are only a single numerical value
				//TP: for some reason does not work, for now can do without
				/**
				int err = 0;
				const int array_len = eval_int(elem, const_int_values, const_ints, run_const_int_values, run_const_ints, false,&err);
				if(!err)
				{
					set_buffers_empty(elem);
					elem->buffer = itoa(array_len);
				}
				**/
			}
			free_node_vec(&dims);
		}	
		if(has_qualifier(variable_definition,GLOBAL_MEM_STR) && has_qualifier(variable_definition,DCONST_STR))
		{
		        const char* name = get_node_by_token(IDENTIFIER,variable_definition)->buffer;
			fprintf(stderr,"AC FATAL ERROR: array %s has both gmem and dconst qualifiers which is not possible!\n",name);
			exit(EXIT_FAILURE);
		}
		if(has_qualifier(variable_definition,GLOBAL_MEM_STR) && has_qualifier(variable_definition,RUN_CONST_STR))
		{
		        const char* name = get_node_by_token(IDENTIFIER,variable_definition)->buffer;
			fprintf(stderr,"AC FATAL ERROR: array %s has both gmem and run_const qualifiers which is not possible!\n",name);
			exit(EXIT_FAILURE);
		}
		if(has_qualifier(variable_definition,DCONST_STR) && has_qualifier(variable_definition,RUN_CONST_STR))
		{
		        const char* name = get_node_by_token(IDENTIFIER,variable_definition)->buffer;
			fprintf(stderr,"AC FATAL ERROR: array %s has both dconst and run_const qualifiers which is not possible!\n",name);
			exit(EXIT_FAILURE);
		}
}

//TP: record the values of const int arrays with an initializer e.g. const int arr = [1,2,3], to make them usable in compile-time int expressions e.g. field_order(arr[2]-1)
static void process_global_const_int_array(ASTNode* node, const ASTNode* type_specifier)
{
       if(!has_qualifier(node->rhs,CONST_STR)) return;
       if(!type_specifier || !type_specifier->lhs || !type_specifier->lhs->buffer) return;
       if(strcmp(type_specifier->lhs->buffer,"int*") && strcmp(type_specifier->lhs->buffer,"int")) return;
       const ASTNode* assign_list = get_node(NODE_ASSIGN_LIST,node->rhs);
       if(!assign_list) return;
       node_vec vars = get_nodes_in_list(assign_list->rhs);
       for(size_t i = 0; i < vars.size; ++i)
       {
               const ASTNode* elem = (ASTNode*) vars.data[i];
               const ASTNode* initializer = get_node(NODE_ARRAY_INITIALIZER,elem->rhs);
               if(!initializer) continue;
               const char* name = get_node_by_token(IDENTIFIER,elem->lhs)->buffer;
               if(str_vec_get_index(const_int_arrays,name) != -1) continue;
               push(&const_int_arrays,name);
               node_vec values = get_nodes_in_list(initializer->lhs);
               for(size_t j = 0; j < values.size; ++j)
               {
                       if(!values.data[j]) continue;
                       //TP: evaluate a copy since eval_int modifies the tree
                       ASTNode* value = astnode_dup(values.data[j],NULL);
                       int err = 0;
                       const int val = eval_int(value, const_int_values, const_ints, (string_vec)VEC_INITIALIZER, (string_vec)VEC_INITIALIZER, false, &err);
                       if(err) continue;
                       push(&const_int_array_elems,sprintf_intern("%s[%zu]",name,j));
                       push(&const_int_array_elem_values,intern(itoa(val)));
               }
               free_node_vec(&values);
       }
       free_node_vec(&vars);
}

//TP: record the members of const int3s with an initializer e.g. const int3 vec = {1,2,3} as "vec.x" etc., to make them usable in compile-time int expressions e.g. field_order(vec.x-1)
static void process_global_const_int3(ASTNode* node)
{
       const ASTNode* assign_list = get_node(NODE_ASSIGN_LIST,node->rhs);
       if(!assign_list) return;
       node_vec vars = get_nodes_in_list(assign_list->rhs);
       for(size_t i = 0; i < vars.size; ++i)
       {
               const ASTNode* elem = (ASTNode*) vars.data[i];
               const ASTNode* initializer = get_node(NODE_STRUCT_INITIALIZER,elem->rhs);
               if(!initializer || !initializer->lhs) continue;
               const char* name = get_node_by_token(IDENTIFIER,elem->lhs)->buffer;
               if(str_vec_get_index(const_int_arrays,name) != -1) continue;
               node_vec values = get_nodes_in_list(initializer->lhs);
               if(values.size == 3)
               {
                       push(&const_int_arrays,name);
                       const char* members[] = {"x","y","z"};
                       for(size_t j = 0; j < 3; ++j)
                       {
                               if(!values.data[j]) continue;
                               //TP: evaluate a copy since eval_int modifies the tree
                               ASTNode* value = astnode_dup(values.data[j],NULL);
                               int err = 0;
                               const int val = eval_int(value, const_int_values, const_ints, (string_vec)VEC_INITIALIZER, (string_vec)VEC_INITIALIZER, false, &err);
                               if(err) continue;
                               push(&const_int_array_elems,sprintf_intern("%s.%s",name,members[j]));
                               push(&const_int_array_elem_values,intern(itoa(val)));
                       }
               }
               free_node_vec(&values);
       }
       free_node_vec(&vars);
}


static void process_global_assignment(ASTNode* node,ASTNode* variable_definition, ASTNode* declaration_list)
	    {
                variable_definition->type |= NODE_VARIABLE;
                set_identifier_type(NODE_VARIABLE_ID, declaration_list);

		const bool is_const = has_qualifier(node->rhs,CONST_STR);
		const bool is_run_const = has_qualifier(node->rhs,RUN_CONST_STR);
		if(!is_const && !is_run_const) return;
		const char* spec = get_node(NODE_TSPEC,node->rhs)->lhs->buffer;
		if(spec == INT_STR)
		{	

			ASTNode* def_list_head = get_node(NODE_ASSIGN_LIST,node->rhs)->rhs;
			node_vec vars = get_nodes_in_list(def_list_head);
			for(size_t i = 0; i < vars.size; ++i)
			{
				ASTNode* elem = (ASTNode*) vars.data[i];
				const char* name = get_node_by_token(IDENTIFIER,elem)->buffer;
				int val = eval_int(elem->rhs, const_int_values, const_ints, run_const_int_values, run_const_ints, true,NULL);
				if(is_const)
				{
					push(&const_ints,name);
					push(&const_int_values,intern(itoa(val)));
				}
				else
				{
                                        push(&run_const_ints,name);
                                        push(&run_const_int_values,intern("10"));
				}
			}
			free_node_vec(&vars);
		}
	
	    }
