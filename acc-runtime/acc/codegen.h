/*
    Copyright (C) 2021, Johannes Pekkila.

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
#pragma once
#include <stdbool.h>

#include "ast.h"

void generate(const ASTNode* root, FILE* stream, const bool gen_mem_accesses, const bool eliminate_conditionals, const bool optimize_mem_accesses);

void generate_mem_accesses(void);

//Number of translation units the analysis kernels are split into when compiling the stencil access generator
extern int acc_num_analysis_source_files;

void gen_extra_funcs(const ASTNode* root, FILE* stream);

void preprocess(ASTNode* root, const bool optimize_conditionals);

void gen_output_files(ASTNode* root);
//TP: whether the body of the kernel (by DSL name) is empty after the last code generation pass, see gen_kernels_recursive
bool acc_kernel_is_empty(const char* name);
//TP: writes the tables of the kernel function pointers (user_kernel_tables.h), with NULL for the empty kernels if skip_empty
void write_kernel_tables(const bool skip_empty);

void gen_boundcond_kernels(const ASTNode* root_in, FILE* stream);

void gen_fused_kernels(ASTNode* root);

void gen_kfunc_info(const ASTNode* root);

//Destroys the tree and resets the caches pointing to it
void destroy_ast(ASTNode* root);
