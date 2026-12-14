#pragma once
//TP: handling of constant loops at the start of generate (unroll_constant_loops), included in codegen.c after the AST helpers it uses
//    (is_for_iteration_statement, replace_variable_with_constant_int, create_func_call, push_to_statement_list, get_nodes, eval_int, ...).
//    Short loops are unrolled as before, long loops are kept rolled with their iteration-specific stencil calls hoisted (see below).

#ifndef MAX_UNROLL_ITERATIONS
#define MAX_UNROLL_ITERATIONS (4)
#endif
//TP: a constant loop with more than MAX_UNROLL_ITERATIONS iterations is kept rolled if that saves at least this many values
//    preloaded at the start of the kernel (stencil values and previous values, see count_preloads_saved_by_rolled_loop), otherwise it is unrolled
#ifndef MIN_PRELOADS_SAVED_BY_ROLLED_LOOP
#define MIN_PRELOADS_SAVED_BY_ROLLED_LOOP (16)
#endif
//TP: long constant loops (more than MAX_UNROLL_ITERATIONS iterations), e.g. loops over 32 dust species.
//    Unrolling them makes every iteration-specific stencil call a call on a compile-time known field, so all of them are preloaded
//    at the start of the kernel and the kernels spill heavily to scratch.
//    Instead the loop is kept rolled and the stencil calls that depend only on the loop variable are hoisted to locals at the start of each
//    iteration between ac_dynamic_stencils_begin() and ac_dynamic_stencils_end(). The analysis marks the stencil calls in between
//    with AC_STENCIL_DYNAMIC_CALL and stencilgen computes the stencils that are called only like this on demand instead of preloading them.
//    So the loads of one iteration are still issued together while the working set is that of one iteration.
//    The previous() calls in a rolled loop are read on demand as well (see mark_rolled_loop_body).
//    A long loop is kept rolled only if that saves at least MIN_PRELOADS_SAVED_BY_ROLLED_LOOP stored values (preloaded stencils and previous values,
//    and elements of arrays local to the function that can be contracted after loop fusion, see loop_fusion.h), otherwise it is unrolled:
//    e.g. if the arrays indexed in the hoisted calls are used also outside long loops their stencils are preloaded anyways.
typedef struct
{
	string_vec stencils;
	string_vec funcs;
	node_vec   func_callees; //TP: data[i] is actually a string_vec* of the callees of funcs[i]
	node_vec   func_stencils; //TP: data[i] is actually a string_vec* of the stencils funcs[i] calls directly or through other functions
	bool*      has_side_effects;
	bool*      reaches_previous; //TP: funcs[i] calls previous() directly or through other functions
	string_vec local_arrays;     //TP: arrays declared inside function bodies, e.g. DF_DUST_VELOCITY[ndustspec] or the per species pencils
	struct hashmap_s used_outside_long_loops; //TP: keys "array:stencil" of the stencils called on the elements of the array outside long loops, "array:previous" for previous()
	int        hoist_counter;
} loop_hoist_info;

static bool
is_side_effect_call_name(const char* name)
{
	return !strncmp(name,"write",5) || !strncmp(name,"reduce",6) || !strncmp(name,"print",5) || !strncmp(name,"fprintf",7)
		|| !strncmp(name,"atomic",6) || !strncmp(name,"AC_INTERNAL_write",17) || !strncmp(name,"ac_dummy_write",14);
}
static const char*
get_func_call_name(const ASTNode* node)
{
	if(!(node->type & NODE_FUNCTION_CALL) || !node->lhs) return NULL;
	const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
	return id ? id->buffer : NULL;
}
static void
collect_callee_names(const ASTNode* node, string_vec* dst)
{
	if(node->lhs) collect_callee_names(node->lhs,dst);
	if(node->rhs) collect_callee_names(node->rhs,dst);
	const char* name = get_func_call_name(node);
	if(name && str_vec_get_index(*dst,name) < 0) push(dst,name);
}
static bool
eval_loop_bound(const ASTNode* bound, int* res)
{
	const char* str = intern(combine_buffers_new(bound));
	if(is_number(str))
	{
		*res = atoi(str);
		return true;
	}
	int err = 0;
	ASTNode* copy = astnode_dup(bound,NULL);
	*res = eval_int(copy,const_int_values,const_ints,run_const_int_values,run_const_ints,false,&err);
	return err == 0;
}
//TP: -1 if not a for loop over a range with bounds known at compile time.
//    *literal_bounds tells whether the bounds are int literals: only those loops are unrolled, the others are rolled as before
//    but they can be long loops of which the iteration-specific calls are hoisted, e.g. for k in 1:ndustspec+1
static int
get_const_loop_trip_count_base(const ASTNode* node, bool* literal_bounds, int* start_value)
{
	if(!is_for_iteration_statement(node)) return -1;
	const ASTNode* for_expr = node->lhs->rhs;
	if(!for_expr || !for_expr->rhs || for_expr->rhs->token != RANGE) return -1;
	const ASTNode* start_node = for_expr->rhs->lhs->lhs;
	const ASTNode* end_node   = for_expr->rhs->rhs->lhs;
	if(!start_node || !end_node) return -1;
	*literal_bounds = is_number(intern(combine_buffers_new(start_node))) && is_number(intern(combine_buffers_new(end_node)));
	int start = 0, end = 0;
	if(!eval_loop_bound(start_node,&start) || !eval_loop_bound(end_node,&end)) return -1;
	*start_value = start;
	return end > start ? end-start : 0;
}
static bool
is_long_const_loop(const ASTNode* node)
{
	bool literal_bounds;
	int start;
	return get_const_loop_trip_count_base(node,&literal_bounds,&start) > MAX_UNROLL_ITERATIONS;
}
static const string_vec*
get_callee_stencils(const loop_hoist_info* info, const char* name, string_vec* tmp)
{
	if(str_vec_get_index(info->stencils,name) >= 0)
	{
		push(tmp,name);
		return tmp;
	}
	const int index = str_vec_get_index(info->funcs,name);
	if(index < 0) return tmp;
	return (const string_vec*)info->func_stencils.data[index];
}
static bool
call_reaches_previous(const loop_hoist_info* info, const char* name)
{
	if(!strcmp(name,"previous") || !strcmp(name,"previous_base")) return true;
	const int index = str_vec_get_index(info->funcs,name);
	return index >= 0 && info->reaches_previous[index];
}
static void
mark_used_outside_long_loops(loop_hoist_info* info, const char* array, const char* stencil)
{
	const char* key = sprintf_intern("%s:%s",array,stencil);
	if(!hashmap_get(&info->used_outside_long_loops,key,strlen(key)))
		hashmap_put(&info->used_outside_long_loops,key,strlen(key),(void*)key);
}
static bool
used_outside_long_loops(const loop_hoist_info* info, const char* array, const char* stencil)
{
	const char* key = sprintf_intern("%s:%s",array,stencil);
	return hashmap_get((struct hashmap_s*)&info->used_outside_long_loops,key,strlen(key)) != NULL;
}
static void
collect_identifiers(const ASTNode* node, string_vec* dst)
{
	if(node->token == IDENTIFIER && node->buffer && str_vec_get_index(*dst,node->buffer) < 0) push(dst,node->buffer);
	if(node->lhs) collect_identifiers(node->lhs,dst);
	if(node->rhs) collect_identifiers(node->rhs,dst);
}
//TP: an identifier in the arguments of a call is marked as used with the stencils of the callee,
//    an identifier outside calls, e.g. F_DUST_DENSITY in nd = F_DUST_DENSITY, with the value stencil.
//    Conservative: all identifiers are marked, not only fields
static void
collect_stencil_uses_outside_long_loops(const ASTNode* node, const bool in_function, const bool in_call_args, loop_hoist_info* info)
{
	if(is_long_const_loop(node)) return;
	const bool in_func = in_function || (node->type & NODE_FUNCTION);
	if(in_func && !in_call_args && node->token == IDENTIFIER && node->buffer)
		mark_used_outside_long_loops(info,node->buffer,intern("value_stencil"));
	const char* name = in_func ? get_func_call_name(node) : NULL;
	if(name && node->rhs)
	{
		string_vec tmp = VEC_INITIALIZER;
		const string_vec* stencils = get_callee_stencils(info,name,&tmp);
		const bool previous = call_reaches_previous(info,name);
		if(stencils->size || previous)
		{
			string_vec ids = VEC_INITIALIZER;
			collect_identifiers(node->rhs,&ids);
			for(size_t i = 0; i < ids.size; ++i)
			{
				for(size_t j = 0; j < stencils->size; ++j)
					mark_used_outside_long_loops(info,ids.data[i],stencils->data[j]);
				if(previous) mark_used_outside_long_loops(info,ids.data[i],intern("previous"));
			}
			free_str_vec(&ids);
		}
		free_str_vec(&tmp);
	}
	if(node->lhs) collect_stencil_uses_outside_long_loops(node->lhs,in_func,in_call_args,info);
	if(node->rhs) collect_stencil_uses_outside_long_loops(node->rhs,in_func,in_call_args || name != NULL,info);
}
static void
collect_local_arrays(const ASTNode* node, const bool in_function, string_vec* dst)
{
	if(!node) return;
	const bool in_func = in_function || (node->type & NODE_FUNCTION);
	if(in_func && (node->type & NODE_DECLARATION) && !(node->type & NODE_GLOBAL) && node->rhs)
	{
		const ASTNode* access = get_node(NODE_ARRAY_ACCESS,node->rhs);
		const ASTNode* id = access ? get_node_by_token(IDENTIFIER,access->lhs) : NULL;
		if(id && str_vec_get_index(*dst,intern(id->buffer)) < 0) push(dst,intern(id->buffer));
		return;
	}
	collect_local_arrays(node->lhs,in_func,dst);
	collect_local_arrays(node->rhs,in_func,dst);
}
static loop_hoist_info
get_loop_hoist_info(const ASTNode* root)
{
	loop_hoist_info info;
	memset(&info,0,sizeof(info));
	{
		node_vec nodes = VEC_INITIALIZER;
		get_nodes(root,&nodes,&info.stencils,NODE_STENCIL);
		free_node_vec(&nodes);
	}
	node_vec funcs = VEC_INITIALIZER;
	string_vec func_names = VEC_INITIALIZER;
	get_nodes(root,&funcs,&func_names,NODE_DFUNCTION);
	//TP: overloads share the name so the info of a name is the union over them
	for(size_t i = 0; i < funcs.size; ++i)
	{
		int index = str_vec_get_index(info.funcs,func_names.data[i]);
		if(index < 0)
		{
			push(&info.funcs,func_names.data[i]);
			string_vec* callees = calloc(1,sizeof(string_vec));
			push_node(&info.func_callees,(const ASTNode*)callees);
			index = info.funcs.size-1;
		}
		collect_callee_names(funcs.data[i]->rhs ? funcs.data[i]->rhs : funcs.data[i],(string_vec*)info.func_callees.data[index]);
	}
	free_node_vec(&funcs);
	free_str_vec(&func_names);
	const size_t n = info.funcs.size;
	for(size_t i = 0; i < n; ++i) push_node(&info.func_stencils,(const ASTNode*)calloc(1,sizeof(string_vec)));
	info.has_side_effects = calloc(n+1,sizeof(bool));
	info.reaches_previous = calloc(n+1,sizeof(bool));
	bool changed = true;
	while(changed)
	{
		changed = false;
		for(size_t i = 0; i < n; ++i)
		{
			const string_vec* callees = (const string_vec*)info.func_callees.data[i];
			for(size_t j = 0; j < callees->size; ++j)
			{
				const char* callee = callees->data[j];
				const int index = str_vec_get_index(info.funcs,callee);
				string_vec* own_stencils = (string_vec*)info.func_stencils.data[i];
				if(str_vec_get_index(info.stencils,callee) >= 0 && str_vec_get_index(*own_stencils,callee) < 0) { push(own_stencils,callee); changed = true; }
				if(index >= 0 && index != (int)i)
				{
					const string_vec* callee_stencils = (const string_vec*)info.func_stencils.data[index];
					for(size_t k = 0; k < callee_stencils->size; ++k)
						if(str_vec_get_index(*own_stencils,callee_stencils->data[k]) < 0) { push(own_stencils,callee_stencils->data[k]); changed = true; }
				}
				const bool side_effects = is_side_effect_call_name(callee) || (index >= 0 && info.has_side_effects[index]);
				if(side_effects && !info.has_side_effects[i]) { info.has_side_effects[i] = true; changed = true; }
				const bool previous = !strcmp(callee,"previous") || !strcmp(callee,"previous_base") || (index >= 0 && info.reaches_previous[index]);
				if(previous && !info.reaches_previous[i]) { info.reaches_previous[i] = true; changed = true; }
			}
		}
	}
	hashmap_create(4096,&info.used_outside_long_loops);
	collect_stencil_uses_outside_long_loops(root,false,false,&info);
	collect_local_arrays(root,false,&info.local_arrays);
	return info;
}
static void
free_loop_hoist_info(loop_hoist_info* info)
{
	for(size_t i = 0; i < info->func_callees.size; ++i)
	{
		string_vec* callees = (string_vec*)info->func_callees.data[i];
		free_str_vec(callees);
		free(callees);
	}
	free_node_vec(&info->func_callees);
	for(size_t i = 0; i < info->func_stencils.size; ++i)
	{
		string_vec* stencils = (string_vec*)info->func_stencils.data[i];
		free_str_vec(stencils);
		free(stencils);
	}
	free_node_vec(&info->func_stencils);
	free_str_vec(&info->stencils);
	free_str_vec(&info->funcs);
	hashmap_destroy(&info->used_outside_long_loops);
	free(info->has_side_effects);
	free(info->reaches_previous);
	free_str_vec(&info->local_arrays);
}
static bool
subtree_has_identifier(const ASTNode* node, const char* id)
{
	if(node->token == IDENTIFIER && node->buffer == id) return true;
	return (node->lhs && subtree_has_identifier(node->lhs,id)) || (node->rhs && subtree_has_identifier(node->rhs,id));
}
static bool
subtree_has_any_identifier(const ASTNode* node, const string_vec ids)
{
	if(node->token == IDENTIFIER && node->buffer && str_vec_get_index(ids,node->buffer) >= 0) return true;
	return (node->lhs && subtree_has_any_identifier(node->lhs,ids)) || (node->rhs && subtree_has_any_identifier(node->rhs,ids));
}
static void
collect_identifiers_outside_indexes(const ASTNode* node, string_vec* dst)
{
	if(node->token == IDENTIFIER && node->buffer && str_vec_get_index(*dst,node->buffer) < 0) push(dst,node->buffer);
	if(node->lhs) collect_identifiers_outside_indexes(node->lhs,dst);
	if(node->rhs && !(node->type & NODE_ARRAY_ACCESS)) collect_identifiers_outside_indexes(node->rhs,dst);
}
//TP: the variables declared or assigned inside the loop body, a call depending on them can not be moved to the start of the iteration
static void
collect_assigned_identifiers(const ASTNode* node, string_vec* dst)
{
	//TP: the indexes of an assigned array element, e.g. the loop variable in arr[k-1] = ..., are only read
	if((node->type & NODE_ASSIGNMENT) && node->lhs) collect_identifiers_outside_indexes(node->lhs,dst);
	if((node->type & NODE_DECLARATION)  && node->rhs) collect_identifiers_outside_indexes(node->rhs,dst);
	if(node->lhs) collect_assigned_identifiers(node->lhs,dst);
	if(node->rhs) collect_assigned_identifiers(node->rhs,dst);
}
static bool
is_loop_statement(const ASTNode* node)
{
	if(is_for_iteration_statement(node)) return true;
	return node->lhs && node->lhs->lhs && node->lhs->lhs->token == WHILE;
}
static bool
is_logical_binary_expression(const ASTNode* node)
{
	if(!node_is_binary_expr(node)) return false;
	const ASTNode* op = get_node_by_token(BINARY_OP,node->rhs->lhs);
	return op && op->buffer && (!strcmp(op->buffer,"&&") || !strcmp(op->buffer,"||"));
}
static bool
is_hoistable_call(const ASTNode* node, const char* loop_variable, const string_vec assigned, const loop_hoist_info* info)
{
	const char* name = get_func_call_name(node);
	if(!name || !node->rhs) return false;
	if(node->parent && node->parent->token == NON_RETURNING_FUNC_CALL) return false;
	const int index = str_vec_get_index(info->funcs,name);
	const bool is_stencil = str_vec_get_index(info->stencils,name) >= 0;
	if(!is_stencil && (index < 0 || ((const string_vec*)info->func_stencils.data[index])->size == 0 || info->has_side_effects[index])) return false;
	if(!subtree_has_identifier(node->rhs,loop_variable)) return false;
	if(subtree_has_any_identifier(node->rhs,assigned)) return false;
	return true;
}
static bool
subtree_has_func_call(const ASTNode* node)
{
	if(node->type & NODE_FUNCTION_CALL) return true;
	return (node->lhs && subtree_has_func_call(node->lhs)) || (node->rhs && subtree_has_func_call(node->rhs));
}
//TP: a condition that is the same for all iterations and does not read fields, e.g. AC_lpencil__mod__cdata[i_uud-1] in the transpiled PC code.
//    Typically these are eliminated as known at compile time.
static bool
is_uniform_condition(const ASTNode* node, const char* loop_variable, const string_vec assigned)
{
	return !subtree_has_func_call(node) && !subtree_has_identifier(node,loop_variable) && !subtree_has_any_identifier(node,assigned);
}
//TP: goes through the loop body in program order and stops hoisting at the first write since the calls could read the written values.
//    Calls in conditionally executed code are not hoisted since they could be invalid if executed unconditionally,
//    except under uniform conditions (see is_uniform_condition): if such a condition is false the hoisted call is only unneeded work
//    that the compiler removes since the result is not used. The field the call is on could be invalid if the condition is false
//    but on the device the stencil functions return NAN for an unknown field and the analysis skips invalid fields.
static void
find_hoistable_calls(const ASTNode* node, const char* loop_variable, const string_vec assigned, const loop_hoist_info* info, const bool conditional, bool* write_seen, node_vec* dst)
{
	if(*write_seen) return;
	if((node->type & NODE_FUNCTION_CALL) && !conditional && is_hoistable_call(node,loop_variable,assigned,info))
	{
		push_node(dst,node);
		return;
	}
	if(node->type & NODE_IF)
	{
		const bool uniform = node->lhs && is_uniform_condition(node->lhs,loop_variable,assigned);
		if(node->lhs) find_hoistable_calls(node->lhs,loop_variable,assigned,info,conditional,write_seen,dst);
		if(node->rhs) find_hoistable_calls(node->rhs,loop_variable,assigned,info,conditional || !uniform,write_seen,dst);
		return;
	}
	const bool cond = conditional || (node->type & NODE_TERNARY) || is_loop_statement(node);
	if(node->lhs) find_hoistable_calls(node->lhs,loop_variable,assigned,info,cond,write_seen,dst);
	if(node->rhs) find_hoistable_calls(node->rhs,loop_variable,assigned,info,cond || is_logical_binary_expression(node),write_seen,dst);
	const char* name = get_func_call_name(node);
	if(name)
	{
		const int index = str_vec_get_index(info->funcs,name);
		if(is_side_effect_call_name(name) || (index >= 0 && info->has_side_effects[index])) *write_seen = true;
	}
}
static ASTNode*
create_non_returning_call_statement(const char* func_name)
{
	node_vec params = VEC_INITIALIZER;
	ASTNode* call = create_func_call(func_name,params);
	ASTNode* basic_statement = astnode_create(NODE_UNKNOWN,call,NULL);
	astnode_set_postfix(";",basic_statement);
	basic_statement->token = NON_RETURNING_FUNC_CALL;
	return create_basic_statement(basic_statement);
}
static bool
has_jump_statement(const ASTNode* node)
{
	if(node->token == RETURN) return true;
	if(node->buffer && (!strcmp(node->buffer,"break") || !strcmp(node->buffer,"continue") || !strcmp(node->buffer,"return"))) return true;
	return (node->lhs && has_jump_statement(node->lhs)) || (node->rhs && has_jump_statement(node->rhs));
}
//TP: the body of a long loop kept rolled is put between ac_rolled_loop_begin() and ac_rolled_loop_end().
//    The analysis marks the previous() calls in between as dynamic and stencilgen reads vba.out at those calls
//    instead of preloading the previous values at the start of the kernel (e.g. the rk updates of the dust species
//    at the end of the RHS kernel would otherwise preload the previous values of all dust fields).
//    Not done if the body can be left early since then the end marker would be skipped.
static void
mark_rolled_loop_body(ASTNode* node)
{
	ASTNode* body = node->rhs;
	if(!body || !(body->type & NODE_BEGIN_SCOPE) || !body->lhs || !(body->lhs->type & NODE_STATEMENT_LIST_HEAD)) return;
	if(has_jump_statement(body)) return;
	ASTNode* head = body->lhs;
	while(head->lhs && (head->lhs->type & NODE_STATEMENT_LIST_HEAD)) head = head->lhs;
	push_to_statement_list(head,create_non_returning_call_statement("ac_rolled_loop_begin"));
	ASTNode* new_head = astnode_create(NODE_STATEMENT_LIST_HEAD,body->lhs,create_non_returning_call_statement("ac_rolled_loop_end"));
	body->lhs = new_head;
	new_head->parent = body;
}
typedef enum { LOOP_UNROLL, LOOP_KEEP_ROLLED, LOOP_HOISTED } long_loop_action;
//TP: number of fields an element of the loop-indexed array stands for, e.g. 3 for F_DUST_VELOCITY[k] of type Field3
static int
get_num_field_components(ASTNode* array_access)
{
	const char* type = get_expr_type(array_access);
	if(!type) return 1;
	if(strstr(type,"FieldSymmetricTensor")) return 6;
	if(strstr(type,"Field4")) return 4;
	if(strstr(type,"Field3")) return 3;
	if(strstr(type,"Field2")) return 2;
	if(strstr(type,"real3") || strstr(type,"Real3")) return 3;
	return 1;
}
//TP: the array accesses indexed with the loop variable, e.g. F_DUST_VELOCITY[k-1], with their bases
static void
collect_loop_indexed_accesses(ASTNode* node, const char* loop_variable, string_vec* bases, node_vec* accesses)
{
	if((node->type & NODE_ARRAY_ACCESS) && node->lhs && node->rhs && subtree_has_identifier(node->rhs,loop_variable))
	{
		const ASTNode* base = get_node_by_token(IDENTIFIER,node->lhs);
		if(base && str_vec_get_index(*bases,base->buffer) < 0)
		{
			push(bases,base->buffer);
			push_node(accesses,node);
		}
	}
	if(node->lhs) collect_loop_indexed_accesses(node->lhs,loop_variable,bases,accesses);
	if(node->rhs) collect_loop_indexed_accesses(node->rhs,loop_variable,bases,accesses);
}
static void
collect_previous_reaching_calls(ASTNode* node, const loop_hoist_info* info, node_vec* dst)
{
	const char* name = get_func_call_name(node);
	if(name && node->rhs && call_reaches_previous(info,name)) push_node(dst,node);
	if(node->lhs) collect_previous_reaching_calls(node->lhs,info,dst);
	if(node->rhs) collect_previous_reaching_calls(node->rhs,info,dst);
}
//TP: estimate of how many values preloaded at the start of the kernel keeping the loop rolled saves compared to unrolling it.
//    Unrolled every iteration-specific stencil call and previous() call is on a field known at compile time, so its value is preloaded.
//    Rolled the stencils of the hoisted calls and the previous values are computed/read on demand,
//    except for the (array,stencil) pairs (or (array,previous)) that are used also outside long loops since those are preloaded anyways.
//    Each saved pair counts trip_count times the number of fields of an array element.
//    Only the hoisted stencil calls count: the other stencil calls in a rolled loop are still preloaded for all the fields.
static int
count_preloads_saved_by_rolled_loop(ASTNode* body, const char* loop_variable, const int trip_count, const node_vec calls, const loop_hoist_info* info)
{
	int saved = 0;
	string_vec counted = VEC_INITIALIZER;
	for(size_t i = 0; i < calls.size; ++i)
	{
		string_vec bases = VEC_INITIALIZER;
		node_vec accesses = VEC_INITIALIZER;
		collect_loop_indexed_accesses(calls.data[i]->rhs,loop_variable,&bases,&accesses);
		string_vec tmp = VEC_INITIALIZER;
		const string_vec* stencils = get_callee_stencils(info,get_func_call_name(calls.data[i]),&tmp);
		for(size_t a = 0; a < bases.size; ++a)
			for(size_t st = 0; st < stencils->size; ++st)
			{
				const char* key = sprintf_intern("%s:%s",bases.data[a],stencils->data[st]);
				if(str_vec_get_index(counted,key) >= 0 || used_outside_long_loops(info,bases.data[a],stencils->data[st])) continue;
				push(&counted,key);
				saved += trip_count*get_num_field_components((ASTNode*)accesses.data[a]);
			}
		free_str_vec(&tmp);
		free_str_vec(&bases);
		free_node_vec(&accesses);
	}
	//TP: the previous() calls are read on demand only if the body gets the rolled loop markers (see mark_rolled_loop_body)
	if(!has_jump_statement(body))
	{
		node_vec previous_calls = VEC_INITIALIZER;
		collect_previous_reaching_calls(body,info,&previous_calls);
		for(size_t i = 0; i < previous_calls.size; ++i)
		{
			string_vec bases = VEC_INITIALIZER;
			node_vec accesses = VEC_INITIALIZER;
			collect_loop_indexed_accesses(previous_calls.data[i]->rhs,loop_variable,&bases,&accesses);
			for(size_t a = 0; a < bases.size; ++a)
			{
				const char* key = sprintf_intern("%s:previous",bases.data[a]);
				if(str_vec_get_index(counted,key) >= 0 || used_outside_long_loops(info,bases.data[a],intern("previous"))) continue;
				push(&counted,key);
				saved += trip_count*get_num_field_components((ASTNode*)accesses.data[a]);
			}
			free_str_vec(&bases);
			free_node_vec(&accesses);
		}
		free_node_vec(&previous_calls);
	}
	//TP: arrays declared in the function and indexed with the loop variable, e.g. DF_DUST_VELOCITY[k-1], can be contracted
	//    into a single variable if the loops touching them are fused after the elimination of the known conditionals (see loop_fusion.h).
	//    Unrolled they become trip_count variables.
	{
		string_vec bases = VEC_INITIALIZER;
		node_vec accesses = VEC_INITIALIZER;
		collect_loop_indexed_accesses(body,loop_variable,&bases,&accesses);
		for(size_t a = 0; a < bases.size; ++a)
		{
			if(str_vec_get_index(info->local_arrays,intern(bases.data[a])) < 0) continue;
			const char* key = sprintf_intern("%s:local_array",bases.data[a]);
			if(str_vec_get_index(counted,key) >= 0) continue;
			push(&counted,key);
			saved += trip_count*get_num_field_components((ASTNode*)accesses.data[a]);
		}
		free_str_vec(&bases);
		free_node_vec(&accesses);
	}
	free_str_vec(&counted);
	return saved;
}
static long_loop_action
hoist_iteration_specific_calls(ASTNode* node, const int trip_count, loop_hoist_info* info)
{
	ASTNode* body = node->rhs;
	if(!body || !(body->type & NODE_BEGIN_SCOPE) || !body->lhs || !(body->lhs->type & NODE_STATEMENT_LIST_HEAD)) return LOOP_UNROLL;
	const char* loop_variable = node->lhs->rhs->lhs->buffer;
	string_vec assigned = VEC_INITIALIZER;
	collect_assigned_identifiers(body,&assigned);
	node_vec calls = VEC_INITIALIZER;
	bool write_seen = false;
	find_hoistable_calls(body,loop_variable,assigned,info,false,&write_seen,&calls);
	free_str_vec(&assigned);
	//TP: kept rolled only if that saves a significant amount of preloaded values, otherwise unrolled
	if(count_preloads_saved_by_rolled_loop(body,loop_variable,trip_count,calls,info) < MIN_PRELOADS_SAVED_BY_ROLLED_LOOP)
	{
		free_node_vec(&calls);
		return LOOP_UNROLL;
	}
	if(calls.size == 0)
	{
		free_node_vec(&calls);
		return LOOP_KEEP_ROLLED;
	}
	ASTNode* head = body->lhs;
	while(head->lhs && (head->lhs->type & NODE_STATEMENT_LIST_HEAD)) head = head->lhs;
	push_to_statement_list(head,create_non_returning_call_statement("ac_dynamic_stencils_begin"));
	//TP: the same call is hoisted only once
	string_vec hoisted_calls = VEC_INITIALIZER;
	string_vec hoisted_vars  = VEC_INITIALIZER;
	for(size_t i = 0; i < calls.size; ++i)
	{
		ASTNode* call = (ASTNode*)calls.data[i];
		const char* call_str = intern(combine_all_new(call));
		const int index = str_vec_get_index(hoisted_calls,call_str);
		if(index >= 0)
		{
			replace_node(call,create_primary_expression(hoisted_vars.data[index]));
			continue;
		}
		//TP: numbered per function such that the otherwise identical copies of a kernel stay identical (see dedup_optimized_kernels)
		const char* var_name = sprintf_intern("ac_loop_hoisted_%d",info->hoist_counter++);
		//TP: typed such that remove_dead_writes can remove the hoisted calls that are not needed
		const char* type = get_expr_type(call);
		ASTNode* call_copy = astnode_dup(call,NULL);
		replace_node(call,create_primary_expression(var_name));
		push_to_statement_list(head,create_assignment(create_declaration(var_name,type,CONST_STR),call_copy,EQ_STR));
		push(&hoisted_calls,call_str);
		push(&hoisted_vars,var_name);
	}
	free_str_vec(&hoisted_calls);
	free_str_vec(&hoisted_vars);
	push_to_statement_list(head,create_non_returning_call_statement("ac_dynamic_stencils_end"));
	free_node_vec(&calls);
	return LOOP_HOISTED;
}
static void
unroll_constant_loops_recursive(ASTNode* node, loop_hoist_info* info)
{
	if(node->type & NODE_FUNCTION)
	{
		const int counter = info->hoist_counter;
		info->hoist_counter = 0;
		if(node->lhs) unroll_constant_loops_recursive(node->lhs,info);
		if(node->rhs) unroll_constant_loops_recursive(node->rhs,info);
		info->hoist_counter = counter;
		return;
	}
	TRAVERSE_PREAMBLE_PARAMS(unroll_constant_loops_recursive,info);
	bool literal_bounds = false;
	int start_value = 0;
	const int trip_count = get_const_loop_trip_count_base(node,&literal_bounds,&start_value);
	if(trip_count < 0) return;
	if(trip_count > MAX_UNROLL_ITERATIONS && hoist_iteration_specific_calls(node,trip_count,info) != LOOP_UNROLL)
	{
		mark_rolled_loop_body(node);
		return;
	}
	//TP: a loop that can not be unrolled is still rolled, so the previous() calls in it can be read on demand
	if(!literal_bounds)
	{
		if(trip_count > MAX_UNROLL_ITERATIONS) mark_rolled_loop_body(node);
		return;
	}
	const ASTNode* for_expr = node->lhs->rhs;
	const char* loop_variable = for_expr->lhs->buffer;
	const ASTNode* iterated_body = node->rhs;
	//TP: a compound body has to stay a scope also for the DSL: with only the {} emitted for the C++ compiler
	//the declarations of the later iterations are generated as assignments to variables
	//that the C++ compiler sees declared only inside the {} of the first iteration
	//if(iterated_body->type & NODE_BEGIN_SCOPE && iterated_body->lhs) iterated_body = iterated_body->lhs;

	const int end_value   = start_value + trip_count;
	node_vec nodes = VEC_INITIALIZER;
	for(int i = start_value; i < end_value; ++i)
	{
		const char* replacement = intern(itoa(i));
		ASTNode* res = astnode_dup(iterated_body,NULL);
		replace_variable_with_constant_int(res,loop_variable,replacement);
		push_node(&nodes,res);

	}
	ASTNode* res = build_list_node(nodes,"");
	//res is null if we have 0:0 loop then no need to replace
	//or if we have some other error we should skip unrolling since it is optional and thus return
	if(res == NULL) return;
	free_node_vec(&nodes);
	replace_node(node,res);
	if(node->parent->type == NODE_BEGIN_SCOPE)
		node->parent->type = NODE_UNKNOWN;
}
void
unroll_constant_loops(ASTNode* root)
{
	loop_hoist_info info = get_loop_hoist_info(root);
	unroll_constant_loops_recursive(root,&info);
	free_loop_hoist_info(&info);
}
