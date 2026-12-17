#pragma once
//TP: loop fusion and array contraction, run in generate_minimized_code after the known conditionals have been eliminated
//    (before that the loops are inside different conditionals, e.g. if(ldustvelocity) and if(ldustdensity)).
//    Included in codegen.c after loop_hoisting.h whose helpers it uses (get_func_call_name, is_side_effect_call_name,
//    get_const_loop_trip_count_base, has_jump_statement, collect_loop_indexed_accesses, ...).
//
//    Motivation: per species arrays like DF_DUST_VELOCITY[ndustspec] or the per species pencils (ac_transformed_pencil_uud[ndustspec])
//    are computed in one rolled loop and used in others, e.g. DF_DUST_VELOCITY is initialized in one loop, updated in several RHS loops
//    and written out in the rk loop at the end of the kernel. Since the arrays are indexed with a run-time loop variable they are in local memory.
//    If all the loops touching an array are fused into a single loop in which each iteration touches only its own element,
//    the array is contracted into a single local variable (real3 or real) declared at the start of the loop body.
//
//    Fusion: two constant loops with the same trip count are fused if
//      1. one of them can be moved next to the other: the moved loop is independent of all the statements between them
//         (neither writes a variable the other reads or writes, conservatively at the granularity of whole variables)
//      2. every variable written in either loop and accessed in both is
//         a) an array of which both loops access only the element of the current iteration (index = loop variable + the same offset), or
//         b) a scalar that is private to each loop accessing it (its first access in the loop body is an unconditional full assignment).
//      3. they share an array accessed at the current iteration in both (unrelated loops are not fused).
//    The bodies are kept as separate scopes in the fused loop, so their locals do not clash, and the loop variable of the second loop
//    is declared from the one of the first if the names differ.
//    write(F[k],...) is a write and value(F[k]), stencil calls on F[k] reads of the element k of the field array F,
//    so a write is never moved past a read of the same field. previous(F) is pure: it is the value at the start of the kernel
//    regardless of the writes (acAnalysisCheckForDSLErrors in stencil_accesses.cpp checks that it is never called after a write to F),
//    so it only reads what its argument depends on, e.g. the index in previous(F[k]). Other calls with side effects are barriers except reductions,
//    which write a pseudo variable per output.
//
//    Contraction: an array declared in the kernel body, without initializer, of which every use in the kernel is an access at the
//    current iteration of a single loop (same offset) is replaced by a scalar declared at the start of the loop body.
//    Each element is only touched in its own iteration and the array is not initialized so the per iteration scalar is equivalent.
//    Not done for kernels with buffered writes (FUSED kernels) since there a value() call after a write reads the written value.

typedef enum { LF_SCALAR, LF_ELEM, LF_UNKNOWN } lf_access_kind;
typedef struct
{
	const char*    var;
	lf_access_kind kind;
	int            offset; //TP: for LF_ELEM: the accessed element at iteration 0, i.e. at loop_var = start
	bool           write;
	bool           full;   //TP: write of the whole variable with = (not +=, not a member, not an element)
	bool           conditional;
	bool           declaration; //TP: the variable is declared at the top level of the statement
	char           reduction;   //TP: 'M' for v = max(v,expr), 'm' for v = min(v,expr) with expr not depending on v, else 0
} lf_access;
typedef struct
{
	lf_access* data;
	size_t     size;
	size_t     capacity;
} lf_access_vec;
static void
lf_push_access(lf_access_vec* vec, const lf_access access)
{
	if(vec->size == vec->capacity)
	{
		vec->capacity = vec->capacity ? 2*vec->capacity : 16;
		vec->data = (lf_access*)realloc(vec->data,vec->capacity*sizeof(lf_access));
	}
	vec->data[vec->size++] = access;
}
static void
lf_free_accesses(lf_access_vec* vec)
{
	free(vec->data);
	*vec = (lf_access_vec){NULL,0,0};
}

typedef struct
{
	ASTNode*      statement;
	ASTNode*      loop;        //TP: iteration statement if the statement is a fusable constant loop, else NULL
	const char*   loop_var;
	int           start;
	int           trip_count;
	lf_access_vec accesses;    //TP: in program order, without the locals of the statement
	bool          barrier;
} lf_statement;

typedef struct
{
	const char*    loop_var;
	int            start;
	string_vec     locals;
	int            scope_depth;
	bool           conditional;
	bool           barrier;
	lf_access_vec* dst;
} lf_context;

static bool
lf_is_local(const lf_context* ctx, const char* var)
{
	return str_vec_get_index(ctx->locals,var) >= 0;
}
//TP: the element of the iteration that the index points to: index(loop_var = start) if index(start+1) - index(start) == 1
static lf_access_kind
lf_classify_index(const ASTNode* index, const char* loop_var, const int start, int* offset)
{
	if(!loop_var || !subtree_has_identifier(index,loop_var)) return LF_UNKNOWN;
	int values[2];
	for(int i = 0; i < 2; ++i)
	{
		ASTNode* copy = astnode_dup(index,NULL);
		replace_variable_with_constant_int(copy,loop_var,intern(itoa(start+i)));
		if(subtree_has_identifier(copy,loop_var)) return LF_UNKNOWN;
		int err = 0;
		values[i] = eval_int(copy,const_int_values,const_ints,run_const_int_values,run_const_ints,false,&err);
		if(err) return LF_UNKNOWN;
	}
	if(values[1]-values[0] != 1) return LF_UNKNOWN;
	*offset = values[0];
	return LF_ELEM;
}
static void lf_collect(const ASTNode* node, lf_context* ctx);
#define LF_SET_BARRIER(ctx) do { (ctx)->barrier = true; if(getenv("AC_DEBUG_LOOP_FUSION_BARRIER")) fprintf(stderr,"LFBARRIER line %d\n",__LINE__); } while(0)
static void
lf_debug_dump(const ASTNode* node, const int depth)
{
	if(!node || depth > 40) return;
	fprintf(stderr,"%*s type=%llx token=%d buf=%s\n",2*depth,"",(unsigned long long)node->type,node->token,node->buffer ? node->buffer : "");
	lf_debug_dump(node->lhs,depth+1);
	lf_debug_dump(node->rhs,depth+1);
}
//TP: v = max(v,expr) or v = min(v,expr) with v a scalar not appearing in expr.
//    Such updates commute exactly with each other so they do not prevent reordering or fusing.
static const ASTNode*
lf_strip_wrappers(const ASTNode* node)
{
	while(node && !node->rhs && node->lhs && node->token != IDENTIFIER && !(node->type & NODE_FUNCTION_CALL)) node = node->lhs;
	return node;
}
static bool
lf_is_reduction(const ASTNode* target, const ASTNode* expression, const char** var, char* op)
{
	target = lf_strip_wrappers(target);
	if(!target || target->token != IDENTIFIER || !target->buffer) return false;
	const ASTNode* call = lf_strip_wrappers(expression);
	if(!call || !(call->type & NODE_FUNCTION_CALL)) return false;
	const char* name = get_func_call_name(call);
	if(!name || (strcmp(name,"max") && strcmp(name,"min")) || !call->rhs) return false;
	node_vec args = get_nodes_in_list(call->rhs);
	bool res = false;
	if(args.size == 2)
	{
		const char* v = intern(target->buffer);
		for(int i = 0; i < 2 && !res; ++i)
		{
			const ASTNode* self = lf_strip_wrappers(args.data[i]);
			if(self && self->token == IDENTIFIER && self->buffer && intern(self->buffer) == v && !subtree_has_identifier(args.data[1-i],v))
			{
				res = true;
				if(var) *var = v;
				if(op)  *op  = !strcmp(name,"max") ? 'M' : 'm';
			}
		}
	}
	free_node_vec(&args);
	return res;
}
static bool
lf_collect_reduction(const ASTNode* target, const ASTNode* expression, lf_context* ctx)
{
	const char* var = NULL;
	char op = 0;
	if(!lf_is_reduction(target,expression,&var,&op)) return false;
	//TP: the other argument
	const ASTNode* call = lf_strip_wrappers(expression);
	node_vec args = get_nodes_in_list(call->rhs);
	for(size_t i = 0; i < args.size; ++i)
	{
		const ASTNode* self = lf_strip_wrappers(args.data[i]);
		if(self && self->token == IDENTIFIER && self->buffer && intern(self->buffer) == var) continue;
		lf_collect(args.data[i],ctx);
	}
	free_node_vec(&args);
	if(!lf_is_local(ctx,var)) lf_push_access(ctx->dst,(lf_access){var,LF_SCALAR,0,true,false,ctx->conditional,false,op});
	return true;
}
static void
lf_record(lf_context* ctx, const char* var, const lf_access_kind kind, const int offset, const bool write, const bool full)
{
	if(!var || lf_is_local(ctx,var)) return;
	lf_push_access(ctx->dst,(lf_access){intern(var),kind,offset,write,full && !ctx->conditional,ctx->conditional,false,0});
}
//TP: an access to a variable, an array element or a member of either, e.g. DF_DUST_VELOCITY[k-1].x
static void
lf_collect_target(const ASTNode* node, lf_context* ctx, const bool write, const bool read, const bool full_assignment)
{
	bool member = false;
	const ASTNode* target = node;
	//TP: strip wrappers and member accesses down to the variable or the array access
	while(target && !(target->type & NODE_ARRAY_ACCESS) && target->token != IDENTIFIER)
	{
		if(target->lhs && target->rhs)
		{
			//TP: member access: the member is in rhs
			member = true;
			if(target->rhs) lf_collect(target->rhs,ctx); //TP: harmless for member ids since they are skipped
			target = target->lhs;
		}
		else target = target->lhs;
	}
	if(!target)
	{
		LF_SET_BARRIER(ctx);
		return;
	}
	if(target->token == IDENTIFIER)
	{
		if(read)  lf_record(ctx,target->buffer,LF_SCALAR,0,false,false);
		if(write) lf_record(ctx,target->buffer,LF_SCALAR,0,true,full_assignment && !member);
		return;
	}
	//TP: array access
	const ASTNode* base = get_node_by_token(IDENTIFIER,target->lhs);
	if(!base)
	{
		LF_SET_BARRIER(ctx);
		return;
	}
	lf_collect(target->rhs,ctx);
	int offset = 0;
	const bool multidimensional = get_node(NODE_ARRAY_ACCESS,target->lhs) != NULL;
	if(multidimensional) lf_collect(target->lhs,ctx);
	const lf_access_kind kind = multidimensional ? LF_UNKNOWN : lf_classify_index(target->rhs,ctx->loop_var,ctx->start,&offset);
	if(read)  lf_record(ctx,base->buffer,kind,offset,false,false);
	if(write) lf_record(ctx,base->buffer,kind,offset,true,full_assignment && !member);
}
static void
lf_collect_declaration(const ASTNode* declaration, lf_context* ctx)
{
	if(!declaration->rhs) return;
	node_vec vars = get_nodes_in_list(declaration->rhs);
	for(size_t i = 0; i < vars.size; ++i)
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,vars.data[i]);
		if(!id) continue;
		//TP: a declaration at the top level of the summarized statement is visible to the statements after it, so it is a write
		if(ctx->scope_depth == 0) lf_push_access(ctx->dst,(lf_access){intern(id->buffer),LF_SCALAR,0,true,false,ctx->conditional,true,0});
		else push(&ctx->locals,intern(id->buffer));
	}
	free_node_vec(&vars);
}
static bool
lf_is_new_declaration(const ASTNode* declaration)
{
	return declaration->lhs && (declaration->lhs->lhs || declaration->lhs->rhs);
}
static bool
lf_is_marker_call(const char* name)
{
	return !strcmp(name,"ac_dynamic_stencils_begin") || !strcmp(name,"ac_dynamic_stencils_end")
	    || !strcmp(name,"ac_rolled_loop_begin") || !strcmp(name,"ac_rolled_loop_end");
}
//TP: a global Field, Field3, ... (or an array of them). Only the global symbol table is checked, so a local Field3 s is not one
static bool
lf_is_global_field(const char* name)
{
	const Symbol* sym = get_symbol(NODE_VARIABLE_ID,intern(name),NULL);
	return sym && is_field_expr(sym->tspecifier);
}
//TP: the reads of the argument of previous: everything except the global fields themselves, since previous does not see the writes to them
static void
lf_collect_previous_arg(const ASTNode* node, lf_context* ctx)
{
	if(!node) return;
	if(node->token == IDENTIFIER && node->buffer && !(node->type & NODE_MEMBER_ID))
	{
		if(!lf_is_global_field(node->buffer)) lf_record(ctx,node->buffer,LF_SCALAR,0,false,false);
		return;
	}
	if(node->type & NODE_ARRAY_ACCESS)
	{
		lf_collect_previous_arg(node->lhs,ctx);
		lf_collect(node->rhs,ctx);
		return;
	}
	if(node->type & NODE_FUNCTION_CALL)
	{
		lf_collect(node,ctx);
		return;
	}
	lf_collect_previous_arg(node->lhs,ctx);
	lf_collect_previous_arg(node->rhs,ctx);
}
static void
lf_collect_call(const ASTNode* node, const char* name, lf_context* ctx)
{
	if(lf_is_marker_call(name)) return;
	node_vec args = node->rhs ? get_nodes_in_list(node->rhs) : (node_vec)VEC_INITIALIZER;
	const bool is_write = !strcmp(name,"write") || !strncmp(name,"write_AC_MANGLED_NAME__",strlen("write_AC_MANGLED_NAME__"));
	const bool is_previous = !strcmp(name,"previous") || !strncmp(name,"previous_AC_MANGLED_NAME__",strlen("previous_AC_MANGLED_NAME__"));
	if(is_previous)
	{
		//TP: pure, see the comment at the top
		for(size_t i = 0; i < args.size; ++i) lf_collect_previous_arg(args.data[i],ctx);
	}
	else if(is_write && args.size == 2)
	{
		lf_collect(args.data[1],ctx);
		lf_collect_target(args.data[0],ctx,true,false,false);
	}
	else if(!strncmp(name,"reduce",6) && args.size >= 1)
	{
		for(size_t i = 0; i+1 < args.size; ++i) lf_collect(args.data[i],ctx);
		const ASTNode* output = get_node_by_token(IDENTIFIER,args.data[args.size-1]);
		if(!output) LF_SET_BARRIER(ctx);
		else lf_record(ctx,sprintf_intern("ac_reduce:%s",output->buffer),LF_SCALAR,0,true,false);
	}
	else if(is_side_effect_call_name(name))
	{
		if(getenv("AC_DEBUG_LOOP_FUSION_BARRIER")) fprintf(stderr,"LFBARRIER call %s nargs %zu\n",name,args.size);
		LF_SET_BARRIER(ctx);
	}
	else
	{
		if(node->rhs) lf_collect(node->rhs,ctx);
	}
	free_node_vec(&args);
}
static void
lf_collect(const ASTNode* node, lf_context* ctx)
{
	if(!node || !ctx) return;
	if(node->token == RETURN || (node->buffer && (!strcmp(node->buffer,"break") || !strcmp(node->buffer,"continue") || !strcmp(node->buffer,"return"))))
	{
		LF_SET_BARRIER(ctx);
		return;
	}
	if(node->type & NODE_BEGIN_SCOPE)
	{
		const size_t num_locals = ctx->locals.size;
		++ctx->scope_depth;
		lf_collect(node->lhs,ctx);
		lf_collect(node->rhs,ctx);
		--ctx->scope_depth;
		ctx->locals.size = num_locals;
		return;
	}
	if(is_for_iteration_statement(node))
	{
		const ASTNode* for_expr = node->lhs->rhs;
		//TP: the bounds are evaluated before the loop variable is declared
		if(for_expr && for_expr->rhs) lf_collect(for_expr->rhs,ctx);
		const size_t num_locals = ctx->locals.size;
		if(for_expr && for_expr->lhs && for_expr->lhs->buffer) push(&ctx->locals,intern(for_expr->lhs->buffer));
		const bool conditional = ctx->conditional;
		ctx->conditional = true;
		lf_collect(node->rhs,ctx);
		ctx->conditional = conditional;
		ctx->locals.size = num_locals;
		return;
	}
	if(is_loop_statement(node))
	{
		//TP: while loop
		const bool conditional = ctx->conditional;
		ctx->conditional = true;
		lf_collect(node->lhs,ctx);
		lf_collect(node->rhs,ctx);
		ctx->conditional = conditional;
		return;
	}
	if(node->type & NODE_IF)
	{
		lf_collect(node->lhs,ctx);
		const bool conditional = ctx->conditional;
		ctx->conditional = true;
		lf_collect(node->rhs,ctx);
		ctx->conditional = conditional;
		return;
	}
	if(node->type & NODE_TERNARY || is_logical_binary_expression(node))
	{
		lf_collect(node->lhs,ctx);
		const bool conditional = ctx->conditional;
		ctx->conditional = true;
		lf_collect(node->rhs,ctx);
		ctx->conditional = conditional;
		return;
	}
	if(node->type & NODE_ASSIGNMENT)
	{
		const ASTNode* assignment_body = node->rhs;
		const char* op = assignment_body && assignment_body->lhs && assignment_body->lhs->buffer ? assignment_body->lhs->buffer : "=";
		const bool plain = !strcmp(op,"=");
		if(node->lhs && (node->lhs->type & NODE_DECLARATION) && !lf_is_new_declaration(node->lhs) && plain && assignment_body
		   && node->lhs->rhs && node->lhs->rhs->lhs && !node->lhs->rhs->rhs && lf_is_reduction(node->lhs->rhs->lhs,assignment_body->rhs,NULL,NULL))
		{
			lf_collect_reduction(node->lhs->rhs->lhs,assignment_body->rhs,ctx);
			return;
		}
		if(assignment_body) lf_collect(assignment_body->rhs,ctx);
		if(node->lhs && (node->lhs->type & NODE_DECLARATION))
		{
			const ASTNode* declaration = node->lhs;
			if(lf_is_new_declaration(declaration))
			{
				lf_collect_declaration(declaration,ctx);
				return;
			}
			if(!declaration->rhs || !declaration->rhs->lhs || declaration->rhs->rhs)
			{
				LF_SET_BARRIER(ctx);
				return;
			}
			lf_collect_target(declaration->rhs->lhs,ctx,true,!plain,plain);
			return;
		}
		if(!node->lhs)
		{
			LF_SET_BARRIER(ctx);
			return;
		}
		lf_collect_target(node->lhs,ctx,true,!plain,plain);
		return;
	}
	if(node->type & NODE_DECLARATION)
	{
		//TP: the parser wraps also uses of existing variables in expressions into declarations without a type
		if(lf_is_new_declaration(node)) lf_collect_declaration(node,ctx);
		else if(node->rhs)
		{
			node_vec vars = get_nodes_in_list(node->rhs);
			for(size_t i = 0; i < vars.size; ++i) lf_collect_target(vars.data[i],ctx,false,true,false);
			free_node_vec(&vars);
		}
		return;
	}
	if(node->type & NODE_FUNCTION_CALL)
	{
		const char* name = get_func_call_name(node);
		if(!name)
		{
			LF_SET_BARRIER(ctx);
			return;
		}
		lf_collect_call(node,name,ctx);
		return;
	}
	if(node->type & NODE_ARRAY_ACCESS)
	{
		lf_collect_target(node,ctx,false,true,false);
		return;
	}
	if(node->token == IDENTIFIER && node->buffer && !(node->type & NODE_MEMBER_ID))
	{
		lf_record(ctx,node->buffer,LF_SCALAR,0,false,false);
		return;
	}
	lf_collect(node->lhs,ctx);
	lf_collect(node->rhs,ctx);
}

//TP: the iteration statement of a statement of a statement list, e.g. STATEMENT -> BEGIN_SCOPE -> iteration statement
static ASTNode*
lf_get_loop(ASTNode* statement)
{
	ASTNode* node = statement;
	for(int depth = 0; node && depth < 6; ++depth)
	{
		if(is_for_iteration_statement(node)) return node;
		if(node->rhs) return NULL;
		node = node->lhs;
	}
	return NULL;
}
static bool
lf_loop_body_ok(const ASTNode* loop)
{
	const ASTNode* body = loop->rhs;
	return body && (body->type & NODE_BEGIN_SCOPE) && body->lhs && (body->lhs->type & NODE_STATEMENT_LIST_HEAD) && !has_jump_statement(body);
}
static void
lf_summarize(lf_statement* st)
{
	lf_free_accesses(&st->accesses);
	st->loop = lf_get_loop(st->statement);
	st->loop_var = NULL;
	st->barrier = false;
	if(st->loop)
	{
		bool literal_bounds = false;
		int start = 0;
		const int trip_count = get_const_loop_trip_count_base(st->loop,&literal_bounds,&start);
		if(trip_count > 0 && lf_loop_body_ok(st->loop))
		{
			st->loop_var   = intern(st->loop->lhs->rhs->lhs->buffer);
			st->start      = start;
			st->trip_count = trip_count;
		}
		else st->loop = NULL;
	}
	lf_context ctx;
	memset(&ctx,0,sizeof(ctx));
	ctx.dst = &st->accesses;
	if(st->loop)
	{
		ctx.loop_var = st->loop_var;
		ctx.start    = st->start;
		push(&ctx.locals,st->loop_var);
		ctx.scope_depth = 1;
		const ASTNode* for_expr = st->loop->lhs->rhs;
		if(for_expr->rhs) lf_collect(for_expr->rhs,&ctx);
		lf_collect(st->loop->rhs,&ctx);
	}
	else
	{
		lf_collect(st->statement,&ctx);
	}
	st->barrier = ctx.barrier;
	free_str_vec(&ctx.locals);
}
static bool
lf_accesses_var(const lf_statement* st, const char* var)
{
	for(size_t i = 0; i < st->accesses.size; ++i)
		if(st->accesses.data[i].var == var) return true;
	return false;
}
static bool
lf_writes_var(const lf_statement* st, const char* var)
{
	for(size_t i = 0; i < st->accesses.size; ++i)
		if(st->accesses.data[i].var == var && st->accesses.data[i].write) return true;
	return false;
}
//TP: the first access to var in the loop body is an unconditional full assignment so each iteration uses its own value
static bool
lf_is_private(const lf_statement* st, const char* var)
{
	for(size_t i = 0; i < st->accesses.size; ++i)
	{
		const lf_access* a = &st->accesses.data[i];
		if(a->var != var) continue;
		return a->write && a->full && a->kind == LF_SCALAR && !a->conditional;
	}
	return true;
}
//TP: the first access of var in the loop is an unconditional assignment of the whole element of the current iteration,
//    so the element does not carry a value into the loop (e.g. the zero initialization of an array)
static bool
lf_element_written_first(const lf_statement* st, const char* var)
{
	for(size_t i = 0; i < st->accesses.size; ++i)
	{
		const lf_access* a = &st->accesses.data[i];
		if(a->var != var) continue;
		return a->write && a->full && a->kind == LF_ELEM && !a->conditional;
	}
	return false;
}
//TP: all accesses of var in the statement are to the element of the current iteration with the given offset
static bool
lf_only_current_element(const lf_statement* st, const char* var, int* offset, bool* offset_set)
{
	for(size_t i = 0; i < st->accesses.size; ++i)
	{
		const lf_access* a = &st->accesses.data[i];
		if(a->var != var) continue;
		if(a->kind != LF_ELEM) return false;
		if(*offset_set && a->offset != *offset) return false;
		*offset = a->offset;
		*offset_set = true;
	}
	return true;
}
static char
lf_reduction_op(const lf_statement* st, const char* var)
{
	char op = 0;
	for(size_t i = 0; i < st->accesses.size; ++i)
	{
		const lf_access* a = &st->accesses.data[i];
		if(a->var != var) continue;
		if(!a->reduction || (op && op != a->reduction)) return 0;
		op = a->reduction;
	}
	return op;
}
//TP: both statements update var only with the same commuting reduction
static bool
lf_same_reduction(const lf_statement* a, const lf_statement* b, const char* var)
{
	const char op = lf_reduction_op(a,var);
	return op && op == lf_reduction_op(b,var);
}
static bool
lf_only_scalar_accesses(const lf_statement* st, const char* var)
{
	for(size_t i = 0; i < st->accesses.size; ++i)
		if(st->accesses.data[i].var == var && st->accesses.data[i].kind != LF_SCALAR) return false;
	return true;
}
static bool
lf_declared_in_list(const lf_statement* sts, const size_t n, const char* var)
{
	for(size_t s = 0; s < n; ++s)
		for(size_t i = 0; i < sts[s].accesses.size; ++i)
			if(sts[s].accesses.data[i].var == var && sts[s].accesses.data[i].declaration) return true;
	return false;
}
//TP: the value of the variable after the statement at position pos is not used:
//    the variable is declared in the kernel and every later statement accessing it assigns it before reading it
static bool
lf_dead_after(const lf_statement* sts, const size_t n, const size_t pos, const char* var)
{
	if(!lf_declared_in_list(sts,n,var)) return false;
	for(size_t s = pos+1; s < n; ++s)
	{
		if(!lf_accesses_var(&sts[s],var)) continue;
		return lf_is_private(&sts[s],var) && lf_only_scalar_accesses(&sts[s],var);
	}
	return true;
}
//TP: the statements at positions p < q can be swapped.
//    A variable accessed in both and written in either is a dependence, except a scalar that both assign before reading it
//    (e.g. the temporaries of the transpiled code reused all over the kernel) if its value after them is not used.
static const char* lf_conflict_var = NULL;
static bool
lf_independent(const lf_statement* sts, const size_t n, const size_t p, const size_t q)
{
	const lf_statement* a = &sts[p];
	const lf_statement* b = &sts[q];
	lf_conflict_var = NULL;
	if(a->barrier || b->barrier)
	{
		lf_conflict_var = "<barrier>";
		return false;
	}
	for(size_t i = 0; i < a->accesses.size; ++i)
	{
		const char* var = a->accesses.data[i].var;
		bool seen = false;
		for(size_t j = 0; j < i && !seen; ++j) seen = a->accesses.data[j].var == var;
		if(seen) continue;
		if(!lf_accesses_var(b,var)) continue;
		if(!lf_writes_var(a,var) && !lf_writes_var(b,var)) continue;
		if(lf_same_reduction(a,b,var)) continue;
		if(lf_only_scalar_accesses(a,var) && lf_only_scalar_accesses(b,var) && lf_is_private(a,var) && lf_is_private(b,var)
		   && lf_dead_after(sts,n,q,var)) continue;
		lf_conflict_var = var;
		return false;
	}
	return true;
}
static bool lf_redeclares(const ASTNode* node, const char* var);
static const char* lf_unfusable_reason = NULL;
static bool
lf_fusable(const lf_statement* a, const lf_statement* b)
{
	lf_unfusable_reason = NULL;
	if(!a->loop || !b->loop || a->barrier || b->barrier) return false;
	if(a->trip_count != b->trip_count) return false;
	//TP: a variable of the second body with the name of the loop variable of the first would be shadowed by it
	if(a->loop_var != b->loop_var && lf_accesses_var(b,a->loop_var)) return false;
	//TP: the loop variable of b is substituted in its body (see lf_fuse)
	if(a->loop_var == b->loop_var && a->start != b->start) return false;
	if(a->loop_var != b->loop_var && lf_redeclares(b->loop->rhs,b->loop_var)) return false;
	bool share_array = false;
	for(size_t i = 0; i < a->accesses.size; ++i)
	{
		const char* var = a->accesses.data[i].var;
		//TP: each variable once
		bool seen = false;
		for(size_t j = 0; j < i && !seen; ++j) seen = a->accesses.data[j].var == var;
		if(seen) continue;
		if(!lf_accesses_var(b,var)) continue;
		int offset = 0;
		bool offset_set = false;
		const bool current_element = lf_only_current_element(a,var,&offset,&offset_set) && lf_only_current_element(b,var,&offset,&offset_set);
		//TP: only arrays written in either loop relate the loops, not e.g. a field read in both
		if(current_element && (lf_writes_var(a,var) || lf_writes_var(b,var))) share_array = true;
		if(!lf_writes_var(a,var) && !lf_writes_var(b,var)) continue;
		if(current_element) continue;
		if(lf_same_reduction(a,b,var)) continue;
		if(lf_is_private(a,var) && lf_is_private(b,var) && lf_only_scalar_accesses(a,var) && lf_only_scalar_accesses(b,var)) continue;
		lf_unfusable_reason = var;
		return false;
	}
	return share_array;
}
static ASTNode*
lf_create_statement(ASTNode* content)
{
	ASTNode* statement = astnode_create(NODE_UNKNOWN,content,NULL);
	statement->token = STATEMENT;
	return statement;
}
static ASTNode*
lf_build_statement_list(const node_vec statements)
{
	ASTNode* head = astnode_create(NODE_STATEMENT_LIST_HEAD,(ASTNode*)statements.data[0],NULL);
	for(size_t i = 1; i < statements.size; ++i)
		head = astnode_create(NODE_STATEMENT_LIST_HEAD,head,(ASTNode*)statements.data[i]);
	return head;
}
static ASTNode*
lf_create_scope(ASTNode* statement_list)
{
	ASTNode* scope = astnode_create(NODE_BEGIN_SCOPE,statement_list,NULL);
	astnode_set_prefix("{",scope);
	astnode_set_postfix("}",scope);
	return scope;
}
//TP: the loop variable of b is replaced in its body by (loop variable of a + start of b - start of a),
//    so that the accesses stay recognizable as accesses to the element of the current iteration
static void
lf_substitute_loop_var(ASTNode* node, const char* var, const char* new_var, const int diff)
{
	if(!node) return;
	if(node->token == IDENTIFIER && node->buffer && intern(node->buffer) == var && !(node->type & NODE_MEMBER_ID))
	{
		if(diff == 0)
		{
			node->buffer = new_var;
			return;
		}
		ASTNode* sum = create_binary_expression(create_primary_expression(new_var),create_primary_expression(intern(itoa(abs(diff)))),diff > 0 ? "+" : "-");
		ASTNode* parenthesized = astnode_create(NODE_PRIMARY_EXPRESSION,sum,NULL);
		astnode_set_prefix("(",parenthesized);
		astnode_set_postfix(")",parenthesized);
		replace_node(node,parenthesized);
		return;
	}
	lf_substitute_loop_var(node->lhs,var,new_var,diff);
	lf_substitute_loop_var(node->rhs,var,new_var,diff);
}
//TP: the variable is the loop variable of a loop or declared in the subtree, then it can not be substituted
static bool
lf_redeclares(const ASTNode* node, const char* var)
{
	if(!node) return false;
	if(is_for_iteration_statement(node))
	{
		const ASTNode* for_expr = node->lhs->rhs;
		if(for_expr && for_expr->lhs && for_expr->lhs->buffer && intern(for_expr->lhs->buffer) == var) return true;
	}
	if((node->type & NODE_DECLARATION) && lf_is_new_declaration(node) && node->rhs)
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,node->rhs);
		if(id && intern(id->buffer) == var) return true;
	}
	return lf_redeclares(node->lhs,var) || lf_redeclares(node->rhs,var);
}
//TP: the body of b is appended to the body of a as its own scope
static void
lf_fuse(lf_statement* a, lf_statement* b)
{
	ASTNode* body_a = a->loop->rhs;
	ASTNode* body_b = b->loop->rhs;
	if(a->loop_var != b->loop_var) lf_substitute_loop_var(body_b,b->loop_var,a->loop_var,b->start - a->start);
	node_vec statements = VEC_INITIALIZER;
	push_node(&statements,lf_create_statement(body_a));
	push_node(&statements,lf_create_statement(body_b));
	ASTNode* new_body = lf_create_scope(lf_build_statement_list(statements));
	free_node_vec(&statements);
	a->loop->rhs = new_body;
	new_body->parent = a->loop;
}
//TP: the statements of a statement list, with the statement lists left unscoped by eliminated conditionals spliced in
static void
lf_flatten_statements(const ASTNode* head, node_vec* dst)
{
	node_vec statements = get_nodes_in_list(head);
	for(size_t i = 0; i < statements.size; ++i)
	{
		ASTNode* statement = (ASTNode*)statements.data[i];
		const ASTNode* content = statement->lhs;
		if(statement->token == STATEMENT && !statement->rhs && content && !(content->type & NODE_BEGIN_SCOPE) && !content->prefix && !content->postfix
		   && !content->rhs && content->lhs && (content->lhs->type & NODE_STATEMENT_LIST_HEAD))
		{
			lf_flatten_statements(content->lhs,dst);
			continue;
		}
		push_node(dst,statement);
	}
	free_node_vec(&statements);
}
static void
lf_move(lf_statement* sts, const size_t from, const size_t to)
{
	const lf_statement tmp = sts[from];
	if(from < to) memmove(&sts[from],&sts[from+1],(to-from)*sizeof(lf_statement));
	else          memmove(&sts[to+1],&sts[to],(from-to)*sizeof(lf_statement));
	sts[to] = tmp;
}
static bool
lf_fuse_statements(lf_statement* sts, size_t* n)
{
	for(size_t i = 0; i < *n; ++i)
	{
		if(!sts[i].loop) continue;
		for(size_t j = i+1; j < *n; ++j)
		{
			if(!sts[j].loop) continue;
			if(!lf_fusable(&sts[i],&sts[j]))
			{
				if(getenv("AC_DEBUG_LOOP_FUSION") && lf_unfusable_reason)
					fprintf(stderr,"LOOPFUSION %zu %s + %zu %s: not fusable because of %s\n",i,sts[i].loop_var,j,sts[j].loop_var,lf_unfusable_reason);
				continue;
			}
			//TP: the loop variable of the second loop is assigned from the one of the first, so its value after the loop changes
			if(sts[i].loop_var != sts[j].loop_var && !lf_dead_after(sts,*n,j,sts[j].loop_var) && lf_declared_in_list(sts,*n,sts[j].loop_var))
			{
				if(getenv("AC_DEBUG_LOOP_FUSION")) fprintf(stderr,"LOOPFUSION %zu %s + %zu %s: loop variable used after\n",i,sts[i].loop_var,j,sts[j].loop_var);
				continue;
			}
			bool move_up = true;
			size_t blocking_up = 0;
			for(size_t m = i+1; m < j && move_up; ++m) { move_up = lf_independent(sts,*n,m,j); blocking_up = m; }
			const char* conflict_up = lf_conflict_var;
			bool move_down = !move_up;
			size_t blocking_down = 0;
			for(size_t m = i+1; m < j && move_down; ++m) { move_down = lf_independent(sts,*n,i,m); blocking_down = m; }
			//TP: else the statements between the loops that the second loop depends on, directly or through each other,
			//    are moved before the first loop if they are independent of it, e.g. the computation of uy0 used in the shear loop
			bool hoist = false;
			if(!move_up && !move_down)
			{
				const size_t k = j-i-1;
				bool* before = (bool*)calloc(k,sizeof(bool));
				hoist = true;
				for(size_t m = j-1; m > i && hoist; --m)
				{
					bool dep = !lf_independent(sts,*n,m,j);
					for(size_t p = m+1; p < j && !dep; ++p) if(before[p-i-1]) dep = !lf_independent(sts,*n,m,p);
					if(!dep) continue;
					before[m-i-1] = true;
					hoist = lf_independent(sts,*n,i,m);
				}
				if(hoist)
				{
					size_t first = i;
					for(size_t m = i+1; m < j; ++m)
						if(before[m-i-1]) lf_move(sts,m,first++);
					if(getenv("AC_DEBUG_LOOP_FUSION")) fprintf(stderr,"LOOPFUSION %zu %s + %zu %s: hoisted %zu statements before the first loop\n",i,sts[first].loop_var,j,sts[j].loop_var,first-i);
					i = first;
					move_up = true;
				}
				free(before);
			}
			if(!move_up && !move_down)
			{
				if(getenv("AC_DEBUG_LOOP_FUSION"))
					fprintf(stderr,"LOOPFUSION %zu %s + %zu %s: up blocked by %zu (%s), down blocked by %zu (%s)\n",
							i,sts[i].loop_var,j,sts[j].loop_var,blocking_up,conflict_up ? conflict_up : "",blocking_down,lf_conflict_var ? lf_conflict_var : "");
				continue;
			}
			if(getenv("AC_DEBUG_LOOP_FUSION")) fprintf(stderr,"LOOPFUSION %zu %s + %zu %s: fused (%s)\n",i,sts[i].loop_var,j,sts[j].loop_var,move_up ? "up" : "down");
			//TP: fused at the place of the first loop if the second one can be moved up, else at the place of the second one
			if(move_down)
			{
				lf_move(sts,i,j-1);
				i = j-1;
				j = i+1;
			}
			lf_fuse(&sts[i],&sts[j]);
			lf_free_accesses(&sts[j].accesses);
			memmove(&sts[j],&sts[j+1],(*n-j-1)*sizeof(lf_statement));
			--(*n);
			lf_summarize(&sts[i]);
			return true;
		}
	}
	return false;
}
//TP: the top level declaration statement of var: STATEMENT -> BASIC_STATEMENT -> ... -> VARIABLE_DECLARATION -> DECLARATION
static const ASTNode*
lf_get_array_declaration(const ASTNode* statement, const char* var)
{
	const ASTNode* node = statement;
	bool variable_definition = false;
	while(node && !(node->type & NODE_DECLARATION))
	{
		if(node->rhs) return NULL;
		variable_definition |= node->token == VARIABLE_DECLARATION;
		node = node->lhs;
	}
	if(!node || !variable_definition || !node->rhs) return NULL;
	node_vec vars = get_nodes_in_list(node->rhs);
	const bool single = vars.size == 1;
	free_node_vec(&vars);
	if(!single) return NULL;
	const ASTNode* access = get_node(NODE_ARRAY_ACCESS,node->rhs);
	if(!access) return NULL;
	const ASTNode* id = get_node_by_token(IDENTIFIER,access->lhs);
	if(!id || intern(id->buffer) != var) return NULL;
	//TP: only one dimension
	if(get_node(NODE_ARRAY_ACCESS,access->lhs)) return NULL;
	return node;
}
static void
lf_replace_array_accesses(ASTNode* node, const char* var, const char* scalar, const char** type)
{
	if(!node) return;
	if(node->type & NODE_ARRAY_ACCESS)
	{
		const ASTNode* id = get_node_by_token(IDENTIFIER,node->lhs);
		if(id && intern(id->buffer) == var)
		{
			if(!*type) *type = get_expr_type(node);
			replace_node(node,create_primary_expression(scalar));
			return;
		}
	}
	lf_replace_array_accesses(node->lhs,var,scalar,type);
	lf_replace_array_accesses(node->rhs,var,scalar,type);
}
static const char*
lf_get_declared_type(const ASTNode* declaration)
{
	const ASTNode* tspec = get_node(NODE_TSPEC,declaration);
	if(!tspec) return NULL;
	return intern(combine_all_new(tspec));
}
static bool
lf_contract_arrays(lf_statement* sts, size_t* n)
{
	bool res = false;
	for(size_t l = 0; l < *n; ++l)
	{
		if(!sts[l].loop) continue;
		string_vec candidates = VEC_INITIALIZER;
		for(size_t i = 0; i < sts[l].accesses.size; ++i)
		{
			const char* var = sts[l].accesses.data[i].var;
			if(str_vec_get_index(candidates,var) >= 0) continue;
			int offset = 0;
			bool offset_set = false;
			if(lf_only_current_element(&sts[l],var,&offset,&offset_set) && lf_element_written_first(&sts[l],var)) push(&candidates,var);
		}
		for(size_t c = 0; c < candidates.size; ++c)
		{
			const char* var = candidates.data[c];
			size_t declaration_index = *n;
			bool used_elsewhere = false;
			for(size_t s = 0; s < *n && !used_elsewhere; ++s)
			{
				//TP: also the statements whose accesses are not known (barriers) are checked
				if(s == l || (!lf_accesses_var(&sts[s],var) && !subtree_has_identifier(sts[s].statement,var))) continue;
				if(declaration_index == *n && lf_get_array_declaration(sts[s].statement,var)) declaration_index = s;
				else used_elsewhere = true;
			}
			if(getenv("AC_DEBUG_LOOP_FUSION"))
			{
				fprintf(stderr,"LFCONTRACT %s loop %zu decl %zu used_elsewhere %d; accessed in:",var,l,declaration_index,used_elsewhere);
				for(size_t s = 0; s < *n; ++s) if(subtree_has_identifier(sts[s].statement,var)) fprintf(stderr," %zu%s%s",s,lf_accesses_var(&sts[s],var) ? "" : "(MISSED)",sts[s].barrier ? "(B)" : "");
				fprintf(stderr,"\n");
				static bool dumped = false;
				if(!dumped && !strcmp(var,"DF_DUST_VELOCITY"))
				{
					dumped = true;
					for(size_t s = 0; s < *n; ++s) if(subtree_has_identifier(sts[s].statement,var) && !lf_accesses_var(&sts[s],var))
					{
						fprintf(stderr,"LFDUMP %zu loop_var=%s\n",s,sts[s].loop_var ? sts[s].loop_var : "");
						lf_debug_dump(sts[s].statement,0);
						break;
					}
					fprintf(stderr,"LFDUMP decl\n");
					lf_debug_dump(sts[declaration_index].statement,0);
				}
			}
			if(used_elsewhere || declaration_index == *n || declaration_index > l) continue;
			const ASTNode* declaration = lf_get_array_declaration(sts[declaration_index].statement,var);
			const char* scalar = sprintf_intern("ac_contracted_%s",var);
			const char* type = lf_get_declared_type(declaration);
			const char* access_type = NULL;
			lf_replace_array_accesses(sts[l].loop->rhs,var,scalar,&access_type);
			//TP: the element type, the declared one is e.g. AcArray<AcReal3,16>
			if(type && !strncmp(type,"AcArray<",8))
			{
				char* element = strdup(type+8);
				char* comma = strrchr(element,',');
				if(comma) *comma = '\0';
				type = intern(element);
				free(element);
			}
			if(access_type && strlen(access_type) > 0) type = access_type;
			if(!type || strchr(type,'<') || strchr(type,'[')) fatal("Could not get the element type of the contracted array %s\n",var);
			ASTNode* head = sts[l].loop->rhs->lhs;
			while(head->lhs && (head->lhs->type & NODE_STATEMENT_LIST_HEAD)) head = head->lhs;
			ASTNode* definition = astnode_create(NODE_UNKNOWN,create_declaration(scalar,type,NULL),NULL);
			astnode_set_postfix(";",definition);
			definition->token = VARIABLE_DECLARATION;
			push_to_statement_list(head,create_basic_statement(definition));
			//TP: the declaration of the array is removed
			lf_free_accesses(&sts[declaration_index].accesses);
			memmove(&sts[declaration_index],&sts[declaration_index+1],(*n-declaration_index-1)*sizeof(lf_statement));
			--(*n);
			if(declaration_index < l) --l;
			res = true;
		}
		free_str_vec(&candidates);
	}
	return res;
}
static bool
lf_process_statement_list(ASTNode* head)
{
	node_vec statements = VEC_INITIALIZER;
	lf_flatten_statements(head,&statements);
	size_t n = statements.size;
	if(n == 0)
	{
		free_node_vec(&statements);
		return false;
	}
	lf_statement* sts = (lf_statement*)calloc(n,sizeof(lf_statement));
	for(size_t i = 0; i < n; ++i)
	{
		sts[i].statement = (ASTNode*)statements.data[i];
		lf_summarize(&sts[i]);
	}
	bool changed = false;
	while(lf_fuse_statements(sts,&n)) changed = true;
	changed |= lf_contract_arrays(sts,&n);
	if(changed)
	{
		node_vec new_statements = VEC_INITIALIZER;
		for(size_t i = 0; i < n; ++i) push_node(&new_statements,sts[i].statement);
		ASTNode* new_head = lf_build_statement_list(new_statements);
		replace_node(head,new_head);
		free_node_vec(&new_statements);
	}
	for(size_t i = 0; i < n; ++i) lf_free_accesses(&sts[i].accesses);
	free(sts);
	free_node_vec(&statements);
	return changed;
}
bool
fuse_loops_and_contract_arrays(ASTNode* node)
{
	if(!node) return false;
	if(node->type & NODE_KFUNCTION)
	{
		const ASTNode* id = get_node(NODE_FUNCTION_ID,node);
		if(id && id->buffer && strstr(id->buffer,"FUSED")) return false;
		if(!node->rhs || !node->rhs->rhs || !node->rhs->rhs->lhs) return false;
		return lf_process_statement_list(node->rhs->rhs->lhs);
	}
	bool res = false;
	res |= fuse_loops_and_contract_arrays(node->lhs);
	res |= fuse_loops_and_contract_arrays(node->rhs);
	return res;
}
