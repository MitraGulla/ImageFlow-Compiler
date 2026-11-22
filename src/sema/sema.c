#include "sema.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

// Forward declarations
static void pass1_collect_declarations(AstNode *program, SemaContext *ctx);
static void check_main_function(AstNode *program, SemaContext *ctx);
static void check_global_initializers(AstNode *program, SemaContext *ctx);
static void pass2_check_functions(AstNode *program, SemaContext *ctx);
static void check_function(AstNode *func, SemaContext *ctx);
static void check_block(AstNode *block, SemaContext *ctx);
static void check_block_statements(AstNode *block, SemaContext *ctx);
static void check_statement(AstNode *stmt, SemaContext *ctx);
static void check_var_decl_init(AstNode *var_decl, SemaContext *ctx);
static AstNode *check_expression(AstNode *expr, SemaContext *ctx);

// Definite-assignment snapshot helpers across control-flow branches
typedef struct {
    Symbol *sym;
    bool is_initialized;
} InitEntry;

typedef struct {
    InitEntry *entries;
    size_t count;
} InitSnapshot;

static InitSnapshot snapshot_init_state(SymbolTable *st) {
    InitSnapshot snap = {NULL, 0};
    if (!st) return snap;
    size_t total = 0;
    for (Scope *sc = st->current_scope; sc != NULL; sc = sc->parent) {
        for (Symbol *s = sc->symbols; s != NULL; s = s->next) total++;
    }
    if (total == 0) return snap;
    snap.entries = (InitEntry *)malloc(total * sizeof(InitEntry));
    size_t idx = 0;
    for (Scope *sc = st->current_scope; sc != NULL; sc = sc->parent) {
        for (Symbol *s = sc->symbols; s != NULL; s = s->next) {
            snap.entries[idx].sym = s;
            snap.entries[idx].is_initialized = s->is_initialized;
            idx++;
        }
    }
    snap.count = idx;
    return snap;
}

static void restore_init_state(const InitSnapshot *snap) {
    if (!snap || !snap->entries) return;
    for (size_t i = 0; i < snap->count; ++i) {
        snap->entries[i].sym->is_initialized = snap->entries[i].is_initialized;
    }
}

static void free_init_snapshot(InitSnapshot *snap) {
    if (snap && snap->entries) {
        free(snap->entries);
        snap->entries = NULL;
        snap->count = 0;
    }
}

// Recursively propagate static array sizes from nested AST_ARRAY literals into AstType
static void set_array_type_sizes(AstNode *type_node, AstNode *init_expr) {
    AstNode *t = type_node;
    AstNode *e = init_expr;
    while (t && is_array(t) && e && e->kind == AST_ARRAY) {
        t->as.type.array_size = e->as.array.size;
        t = t->as.type.element_type;
        if (e->as.array.elements && e->as.array.elements->node) {
            e = e->as.array.elements->node;
        } else {
            break;
        }
    }
}

// Check static array dimensions compatibility on assignment (when both sizes are statically known)
static bool array_sizes_compatible(const AstNode *target_type, const AstNode *val_type) {
    const AstNode *t1 = target_type;
    const AstNode *t2 = val_type;
    while (t1 && t2 && is_array(t1) && is_array(t2)) {
        if (t1->as.type.array_size > 0 && t2->as.type.array_size > 0 &&
            t1->as.type.array_size != t2->as.type.array_size) {
            return false;
        }
        t1 = t1->as.type.element_type;
        t2 = t2->as.type.element_type;
    }
    return true;
}

// Main entry point
int sema_check_program(AstNode *root) {
    if (!root || root->kind != AST_PROGRAM) {
        return 0;
    }

    sema_error_reset();

    SemaContext ctx;
    ctx.st = symbol_table_create();
    ctx.current_func = NULL;
    ctx.loop_depth = 0;
    ctx.current_var_decl = NULL;

    // Register all function signatures and global variables in the global scope
    pass1_collect_declarations(root, &ctx);

    // function to verify for main() entry point
    check_main_function(root, &ctx);

    // Validate initializers of global variables
    check_global_initializers(root, &ctx);

    // Type check and analyze function bodies & statements
    pass2_check_functions(root, &ctx);

    symbol_table_free(ctx.st);
    return sema_error_count;
}

// Collect All Global Function Signatures and Global Variables
static void pass1_collect_declarations(AstNode *program, SemaContext *ctx) {
    AstNodeList *item = program->as.program.declarations;
    while (item != NULL) {
        AstNode *decl = item->node;
        if (decl) {
            if (decl->kind == AST_FUNCTION_DECL) {
                const char *name = decl->as.function_decl.name;
                AstNode *ret_type = decl->as.function_decl.return_type;
                AstNodeList *params = decl->as.function_decl.params;

                if (!symbol_insert_func(ctx->st, name, ret_type, params, decl->loc)) {
                    sema_error_name(decl->loc, "redefinition of function", name);
                }
            } else if (decl->kind == AST_VAR_DECL) {
                const char *name = decl->as.var_decl.name;
                AstNode *declared_type = decl->as.var_decl.type;

                if (contains_void_type(declared_type)) {
                    sema_error(decl->loc, "variable cannot be declared with 'Void' type");
                } else if (!symbol_insert_var(ctx->st, name, declared_type, decl->loc)) {
                    sema_error_name(decl->loc, "redefinition of variable in this scope", name);
                }
            }
        }
        item = item->next;
    }
}

// Verify main() entry point
static void check_main_function(AstNode *program, SemaContext *ctx) {
    Symbol *main_sym = symbol_lookup(ctx->st, "main");
    if (!main_sym) {
        SourceLoc loc = program->loc;
        if (loc.first_line == 0) {
            loc.first_line = 1;
            loc.first_column = 1;
        }
        sema_error(loc, "program must contain a 'main' function");
        return;
    }

    if (main_sym->kind != SYMBOL_FUNC) {
        sema_error(main_sym->loc, "'main' must be a function, not a variable");
        return;
    }

    if (main_sym->params != NULL) {
        sema_error(main_sym->loc, "'main' function cannot take parameters");
    }

    if (!is_void(main_sym->type) && !is_int(main_sym->type)) {
        sema_error_type(main_sym->loc, "'main' function return type must be Void or Int",
                        "Void or Int", get_type_name(main_sym->type));
    }
}

// Check variable initializer type against declared type
static void check_var_decl_init(AstNode *var_decl, SemaContext *ctx) {
    AstNode *declared_type = var_decl->as.var_decl.type;
    AstNode *init = var_decl->as.var_decl.init_expr;

    // check initializer can be converted to declared type
    if (init != NULL) {
        AstNode *prev_decl = ctx->current_var_decl;
        ctx->current_var_decl = var_decl;
        AstNode *init_type = check_expression(init, ctx);
        ctx->current_var_decl = prev_decl;
        if (!is_error_type(init_type)) {
            if (!can_implicitly_convert(init_type, declared_type)) {
                sema_error_type(var_decl->loc, "variable initialization mismatch",
                                get_type_name(declared_type), get_type_name(init_type));
            } else if (!types_match(init_type, declared_type)) {
                var_decl->as.var_decl.init_expr = ast_create_cast(clone_type_node(declared_type), init, init->loc);
            }
        }
    }
}

// Validate initializers of global variables
static void check_global_initializers(AstNode *program, SemaContext *ctx) {
    AstNodeList *item = program->as.program.declarations;
    while (item != NULL) {
        AstNode *decl = item->node;
        if (decl && decl->kind == AST_VAR_DECL) {
            if (is_image(decl->as.var_decl.type) && !decl->as.var_decl.init_expr) {
                sema_error(decl->loc, "global Image variable must be initialized (Image has no default representation)");
            }
            if (is_kernel(decl->as.var_decl.type) && !decl->as.var_decl.init_expr) {
                sema_error(decl->loc, "global Kernel variable must be initialized (Kernel has no default representation)");
            }
            if (is_array(decl->as.var_decl.type) && !decl->as.var_decl.init_expr) {
                sema_error(decl->loc, "global array variable must be initialized with a fixed-size array literal");
            }
            if (is_array(decl->as.var_decl.type) && decl->as.var_decl.init_expr && decl->as.var_decl.init_expr->kind == AST_ARRAY) {
                set_array_type_sizes(decl->as.var_decl.type, decl->as.var_decl.init_expr);
            }
            check_var_decl_init(decl, ctx);
        }
        item = item->next;
    }
}

// Analyze Function Bodies
static void pass2_check_functions(AstNode *program, SemaContext *ctx) {
    AstNodeList *item = program->as.program.declarations;
    while (item != NULL) {
        AstNode *decl = item->node;
        if (decl && decl->kind == AST_FUNCTION_DECL) {
            check_function(decl, ctx);
        }
        item = item->next;
    }
}

static void check_function(AstNode *func, SemaContext *ctx) {
    ctx->current_func = func;
    ctx->loop_depth = 0;

    scope_enter(ctx->st);
    // Register parameters in the local scope
    AstNodeList *p = func->as.function_decl.params;
    while (p != NULL) {
        AstNode *param = p->node;
        if (param && param->kind == AST_PARAM) {
            const char *pname = param->as.param.name;
            AstNode *ptype = param->as.param.type;

            if (contains_void_type(ptype)) {
                sema_error(param->loc, "parameter cannot be declared with 'Void' type");
            } else if (!symbol_insert_param(ctx->st, pname, ptype, param->loc)) {
                sema_error_name(param->loc, "duplicate parameter name", pname);
            }
        }
        p = p->next;
    }

    // Check statements in the function body
    if (func->as.function_decl.body) {
        check_block_statements(func->as.function_decl.body, ctx);
    }

    AstNode *ret_type = func->as.function_decl.return_type;
    if (ret_type && !is_void(ret_type)) {
        bool has_direct_return = false;
        if (func->as.function_decl.body && func->as.function_decl.body->kind == AST_BLOCK) {
            AstNodeList *item = func->as.function_decl.body->as.block.stmts;
            while (item != NULL) {
                if (item->node && item->node->kind == AST_RETURN) {
                    has_direct_return = true;
                    break;
                }
                item = item->next;
            }
        }

        if (!has_direct_return) {
            sema_error(func->loc, "non-void function must contain at least one direct return statement");
        }
    }

    scope_exit(ctx->st);
    ctx->current_func = NULL;
}

static void check_block_statements(AstNode *block, SemaContext *ctx) {
    if (!block || block->kind != AST_BLOCK) return;

    AstNodeList *stmts = block->as.block.stmts;
    while (stmts != NULL) {
        check_statement(stmts->node, ctx);
        stmts = stmts->next;
    }
}

static void check_block(AstNode *block, SemaContext *ctx) {
    if (!block || block->kind != AST_BLOCK) return;

    scope_enter(ctx->st);
    check_block_statements(block, ctx);
    scope_exit(ctx->st);
}

// Statement Checking
static void check_statement(AstNode *stmt, SemaContext *ctx) {
    if (!stmt) return;

    switch (stmt->kind) {
        case AST_BLOCK:
            check_block(stmt, ctx);
            break;

        case AST_VAR_DECL: {
            const char *name = stmt->as.var_decl.name;
            AstNode *declared_type = stmt->as.var_decl.type;

            if (contains_void_type(declared_type)) {
                sema_error(stmt->loc, "variable cannot be declared with 'Void' type");
            } else if (is_array(declared_type) && stmt->as.var_decl.init_expr == NULL) {
                sema_error(stmt->loc, "array declaration must be initialized with a fixed-size array literal");
            } else {
                if (is_array(declared_type) && stmt->as.var_decl.init_expr && stmt->as.var_decl.init_expr->kind == AST_ARRAY) {
                    set_array_type_sizes(declared_type, stmt->as.var_decl.init_expr);
                }
                // If initialized, check that initializer matches declared type
                check_var_decl_init(stmt, ctx);

                // Insert into the current scope
                if (!symbol_insert_var(ctx->st, name, declared_type, stmt->loc)) {
                    sema_error_name(stmt->loc, "redefinition of variable in this scope", name);
                } else {
                    Symbol *s = symbol_lookup_current_scope(ctx->st, name);
                    if (s) {
                        if (stmt->as.var_decl.init_expr != NULL || is_numeric(declared_type) || is_bool(declared_type)) {
                            s->is_initialized = true;
                        } else {
                            s->is_initialized = false;
                        }
                    }
                }
            }
            break;
        }

        case AST_ASSIGN: {
            AstNode *target = stmt->as.assign.target;
            AstNode *val = stmt->as.assign.value;
            AssignOp op = stmt->as.assign.op;

            // Target must be a valid lvalue (variable identifier or array/image indexing)
            if (target->kind != AST_LVALUE_ID && target->kind != AST_INDEX) {
                sema_error(stmt->loc, "assignment target must be a variable or indexable element");
                return;
            }

            AstNode *target_type = NULL;
            Symbol *target_sym = NULL;
            if (target->kind == AST_LVALUE_ID) {
                const char *tname = target->as.lvalue_id.name;
                target_sym = symbol_lookup(ctx->st, tname);
                if (target_sym == NULL || target_sym->kind == SYMBOL_FUNC) {
                    sema_error_name(target->loc, "use of undeclared variable", tname);
                    target_type = get_type_error();
                } else {
                    // Check self-reference in variable's own initializer (e.g. Int a = a + 1;)
                    if (ctx->current_var_decl && ctx->current_var_decl->as.var_decl.name &&
                        strcmp(tname, ctx->current_var_decl->as.var_decl.name) == 0) {
                        sema_error_name(target->loc, "variable cannot be referenced in its own initializer", tname);
                        target_type = get_type_error();
                    }
                    // Check declare-before-use for global variables
                    if (target_sym->kind == SYMBOL_VAR && target_sym->loc.first_line > 0 && target->loc.first_line > 0) {
                        if (target_sym->loc.first_line > target->loc.first_line ||
                            (target_sym->loc.first_line == target->loc.first_line && target_sym->loc.first_column >= target->loc.first_column)) {
                            sema_error_name(target->loc, "use of undeclared variable", tname);
                            target_type = get_type_error();
                        }
                    }
                    if (!target_type) {
                        if (op != ASSIGN_PLAIN && !target_sym->is_initialized) {
                            sema_error_name(target->loc, "use of uninitialized variable", tname);
                            target_type = get_type_error();
                        } else {
                            target_type = target_sym->type;
                        }
                    }
                }
            } else {
                target_type = check_expression(target, ctx);
            }

            AstNode *val_type = check_expression(val, ctx);

            if (!is_error_type(target_type) && !is_error_type(val_type)) {
                if (op == ASSIGN_PLAIN) {
                    if (!can_implicitly_convert(val_type, target_type)) {
                        sema_error_type(stmt->loc, "cannot assign value to target",
                                        get_type_name(target_type), get_type_name(val_type));
                    } else if (is_array(target_type) && is_array(val_type) &&
                               !array_sizes_compatible(target_type, val_type)) {
                        sema_error(stmt->loc, "array assignment size mismatch");
                    } else if (!types_match(val_type, target_type)) {
                        stmt->as.assign.value = ast_create_cast(clone_type_node(target_type), val, val->loc);
                    }
                    if (target_sym) {
                        target_sym->is_initialized = true;
                    }
                } else if (op == ASSIGN_MOD) {
                    if (!is_int(target_type)) {
                        sema_error_type(stmt->loc, "modulo assignment '%=' requires Int target",
                                        "Int", get_type_name(target_type));
                    } else if (!is_int(val_type)) {
                        sema_error_type(stmt->loc, "modulo assignment '%=' requires Int operand",
                                        "Int", get_type_name(val_type));
                    }
                } else if (op == ASSIGN_AND || op == ASSIGN_OR || op == ASSIGN_XOR) {
                    // Compound bitwise assignment
                    if (is_float(target_type) || is_float(val_type)) {
                        sema_error(stmt->loc, "bitwise assignment operator cannot be applied to Float operands");
                    } else if (is_int(target_type)) {
                        if (!is_int(val_type)) {
                            sema_error_type(stmt->loc, "bitwise assignment on Int requires Int operand",
                                            "Int", get_type_name(val_type));
                        }
                    } else if (is_pixel(target_type)) {
                        if (!is_pixel(val_type) && !is_int(val_type)) {
                            sema_error_type(stmt->loc, "bitwise assignment on Pixel requires Pixel or Int operand",
                                            "Pixel or Int", get_type_name(val_type));
                        }
                    } else if (is_image(target_type)) {
                        if (!is_image(val_type) && !is_int(val_type) && !is_pixel(val_type)) {
                            sema_error_type(stmt->loc, "bitwise assignment on Image requires Image, Pixel, or Int operand",
                                            "Image, Pixel, or Int", get_type_name(val_type));
                        }
                    } else {
                        sema_error_type(stmt->loc, "bitwise assignment operator not supported for target type",
                                        "Int, Pixel, or Image", get_type_name(target_type));
                    }
                } else {
                    // Compound arithmetic assignment
                    if (is_int(target_type)) {
                        if (is_numeric(val_type)) {
                            if (is_float(val_type)) {
                                stmt->as.assign.value = ast_create_cast(get_type_int(), val, val->loc);
                            }
                        } else {
                            sema_error_type(stmt->loc, "invalid operand for integer compound assignment",
                                            "Int or Float", get_type_name(val_type));
                        }
                    } else if (is_float(target_type)) {
                        if (is_numeric(val_type)) {
                            if (is_int(val_type)) {
                                stmt->as.assign.value = ast_create_cast(get_type_float(), val, val->loc);
                            }
                        } else {
                            sema_error_type(stmt->loc, "invalid operand for float compound assignment",
                                            "Float or Int", get_type_name(val_type));
                        }
                    } else if (is_string(target_type)) {
                        sema_error(stmt->loc, "compound assignment operators are not supported for String");
                    } else if (is_pixel(target_type)) {
                        if (is_pixel(val_type) || is_numeric(val_type)) {
                            // Pixel op= Pixel or Pixel op= Scalar
                        } else {
                            sema_error_type(stmt->loc, "invalid operand for Pixel compound assignment",
                                            "Pixel or numeric scalar", get_type_name(val_type));
                        }
                    } else if (is_image(target_type)) {
                        if (is_pixel(val_type)) {
                            sema_error(stmt->loc, "arithmetic compound assignment cannot mix Image and Pixel operands");
                        } else if (is_image(val_type)) {
                            if (stmt->as.assign.op == ASSIGN_MUL || stmt->as.assign.op == ASSIGN_DIV) {
                                sema_error(stmt->loc, "Image *= Image and Image /= Image are not supported");
                            }
                        } else if (is_numeric(val_type)) {
                            // Image op= Scalar
                        } else {
                            sema_error_type(stmt->loc, "invalid operand for Image compound assignment",
                                            "Image or numeric scalar", get_type_name(val_type));
                        }
                    } else {
                        sema_error_type(stmt->loc, "compound assignment operator not supported for target type",
                                        "Int, Float, String, Pixel, or Image", get_type_name(target_type));
                    }
                }
            }
            break;
        }

        case AST_EXPR_STMT:
            check_expression(stmt->as.expr_stmt.expr, ctx);
            break;

        case AST_IF: {
            AstNode *cond_type = check_expression(stmt->as.if_stmt.cond, ctx);
            if (!is_error_type(cond_type)) {
                if (!is_bool(cond_type) && !is_numeric(cond_type)) {
                    sema_error_type(stmt->loc, "condition in 'if' statement must be Bool or numeric scalar",
                                    "Bool or numeric", get_type_name(cond_type));
                } else if (!is_bool(cond_type)) {
                    stmt->as.if_stmt.cond = ast_create_cast(get_type_bool(), stmt->as.if_stmt.cond, stmt->as.if_stmt.cond->loc);
                }
            }
            InitSnapshot before_if = snapshot_init_state(ctx->st);
            if (stmt->as.if_stmt.then_block) {
                check_block(stmt->as.if_stmt.then_block, ctx);
            }
            bool *then_init = NULL;
            if (before_if.count > 0) {
                then_init = (bool *)malloc(before_if.count * sizeof(bool));
                for (size_t i = 0; i < before_if.count; ++i) {
                    then_init[i] = before_if.entries[i].sym->is_initialized;
                }
            }
            restore_init_state(&before_if);

            bool has_else = (stmt->as.if_stmt.else_block != NULL);
            if (has_else) {
                if (stmt->as.if_stmt.else_block->kind == AST_BLOCK) {
                    check_block(stmt->as.if_stmt.else_block, ctx);
                } else if (stmt->as.if_stmt.else_block->kind == AST_IF) {
                    check_statement(stmt->as.if_stmt.else_block, ctx);
                }
            }
            for (size_t i = 0; i < before_if.count; ++i) {
                bool else_inited = before_if.entries[i].sym->is_initialized;
                bool was_inited = before_if.entries[i].is_initialized;
                before_if.entries[i].sym->is_initialized =
                    was_inited || (has_else && then_init[i] && else_inited);
            }
            if (then_init) free(then_init);
            free_init_snapshot(&before_if);
            break;
        }

        case AST_WHILE: {
            AstNode *cond_type = check_expression(stmt->as.while_stmt.cond, ctx);
            if (!is_error_type(cond_type)) {
                if (!is_bool(cond_type) && !is_numeric(cond_type)) {
                    sema_error_type(stmt->loc, "condition in 'while' statement must be Bool or numeric scalar",
                                    "Bool or numeric", get_type_name(cond_type));
                } else if (!is_bool(cond_type)) {
                    stmt->as.while_stmt.cond = ast_create_cast(get_type_bool(), stmt->as.while_stmt.cond, stmt->as.while_stmt.cond->loc);
                }
            }

            InitSnapshot before_while = snapshot_init_state(ctx->st);
            ctx->loop_depth++;
            if (stmt->as.while_stmt.body) {
                check_block(stmt->as.while_stmt.body, ctx);
            }
            ctx->loop_depth--;
            restore_init_state(&before_while);
            free_init_snapshot(&before_while);
            break;
        }

        case AST_FOR: {
            // For loop introduces its own scope for loop index variables
            scope_enter(ctx->st);

            if (stmt->as.for_stmt.init) {
                check_statement(stmt->as.for_stmt.init, ctx);
            }

            if (stmt->as.for_stmt.cond) {
                AstNode *cond_type = check_expression(stmt->as.for_stmt.cond, ctx);
                if (!is_error_type(cond_type)) {
                    if (!is_bool(cond_type) && !is_numeric(cond_type)) {
                        sema_error_type(stmt->loc, "condition in 'for' loop must be Bool or numeric scalar",
                                        "Bool or numeric", get_type_name(cond_type));
                    } else if (!is_bool(cond_type)) {
                        stmt->as.for_stmt.cond = ast_create_cast(get_type_bool(), stmt->as.for_stmt.cond, stmt->as.for_stmt.cond->loc);
                    }
                }
            }

            InitSnapshot before_for = snapshot_init_state(ctx->st);
            if (stmt->as.for_stmt.update) {
                if (stmt->as.for_stmt.update->kind == AST_ASSIGN ||
                    stmt->as.for_stmt.update->kind == AST_EXPR_STMT) {
                    check_statement(stmt->as.for_stmt.update, ctx);
                } else {
                    check_expression(stmt->as.for_stmt.update, ctx);
                }
            }

            ctx->loop_depth++;
            if (stmt->as.for_stmt.body) {
                check_block(stmt->as.for_stmt.body, ctx);
            }
            ctx->loop_depth--;
            restore_init_state(&before_for);
            free_init_snapshot(&before_for);

            scope_exit(ctx->st);
            break;
        }

        case AST_RETURN: {
            AstNode *expected_ret = ctx->current_func ? 
                                    ctx->current_func->as.function_decl.return_type : NULL;
            AstNode *expr = stmt->as.return_stmt.expr;

            if (expected_ret != NULL) {
                if (is_void(expected_ret)) {
                    if (expr != NULL) {
                        sema_error(stmt->loc, "void function cannot return a value");
                    }
                } else {
                    if (expr == NULL) {
                        sema_error_type(stmt->loc, "non-void function must return a value",
                                        get_type_name(expected_ret), "Void");
                    } else {
                        AstNode *actual_ret = check_expression(expr, ctx);
                        if (!is_error_type(actual_ret)) {
                            if (!can_implicitly_convert(actual_ret, expected_ret)) {
                                sema_error_type(stmt->loc, "return type mismatch",
                                                get_type_name(expected_ret), get_type_name(actual_ret));
                            } else if (!types_match(actual_ret, expected_ret)) {
                                stmt->as.return_stmt.expr = ast_create_cast(clone_type_node(expected_ret), expr, expr->loc);
                            }
                        }
                    }
                }
            }
            break;
        }

        case AST_BREAK:
            if (ctx->loop_depth <= 0) {
                sema_error(stmt->loc, "'break' statement outside of loop");
            }
            break;

        case AST_CONTINUE:
            if (ctx->loop_depth <= 0) {
                sema_error(stmt->loc, "'continue' statement outside of loop");
            }
            break;

        default:
            break;
    }
}

// Expression Type Checking & Evaluation
static AstNode *check_expression(AstNode *expr, SemaContext *ctx) {
    if (!expr) return get_type_error();

    switch (expr->kind) {
        case AST_LITERAL_INT:
            if (expr->as.literal_int.value > 2147483647LL) {
                sema_error(expr->loc, "integer literal out of range for 32-bit signed integer");
                return get_type_error();
            }
            return get_type_int();

        case AST_LITERAL_FLOAT:
            return get_type_float();

        case AST_LITERAL_STRING:
            return get_type_string();

        case AST_LITERAL_BOOL:
            return get_type_bool();

        case AST_DIRECTION:
            return get_type_direction();

        case AST_BOUNDARY:
            return get_type_boundary();

        case AST_LVALUE_ID: {
            const char *name = expr->as.lvalue_id.name;
            Symbol *sym = symbol_lookup(ctx->st, name);
            if (sym == NULL) {
                sema_error_name(expr->loc, "use of undeclared variable", name);
                return get_type_error();
            }
            if (sym->kind == SYMBOL_FUNC) {
                sema_error_name(expr->loc, "use of undeclared variable", name);
                return get_type_error();
            }
            // Check self-reference in variable's own initializer (e.g. Int a = a + 1;)
            if (ctx->current_var_decl && ctx->current_var_decl->as.var_decl.name &&
                strcmp(name, ctx->current_var_decl->as.var_decl.name) == 0) {
                sema_error_name(expr->loc, "variable cannot be referenced in its own initializer", name);
                return get_type_error();
            }
            // Check declare-before-use for global variables
            if (sym->kind == SYMBOL_VAR && sym->loc.first_line > 0 && expr->loc.first_line > 0) {
                if (sym->loc.first_line > expr->loc.first_line ||
                    (sym->loc.first_line == expr->loc.first_line && sym->loc.first_column >= expr->loc.first_column)) {
                    sema_error_name(expr->loc, "use of undeclared variable", name);
                    return get_type_error();
                }
            }
            if (!sym->is_initialized) {
                sema_error_name(expr->loc, "use of uninitialized variable", name);
                return get_type_error();
            }
            return sym->type;
        }

        // Array literals (must be of same type and dimensions)
        case AST_ARRAY: {
            AstNodeList *elems = expr->as.array.elements;
            if (!elems) {
                return create_array_type(get_type_void());
            }

            AstNode *first_node = elems->node;
            AstNode *first_type = check_expression(first_node, ctx);

            // Check array dimensions and sizes.
            bool is_multidim = is_array(first_type);
            int expected_sub_size = -1;
            if (first_node && first_node->kind == AST_ARRAY) {
                expected_sub_size = first_node->as.array.size;
            }

            AstNodeList *curr = elems->next;

            while (curr != NULL) {
                AstNode *elem_node = curr->node;
                AstNode *elem_type = check_expression(elem_node, ctx);

                if (!is_error_type(elem_type) && !is_error_type(first_type)) {
                    if (!types_match(first_type, elem_type)) {
                        sema_error_type(elem_node ? elem_node->loc : curr->node->loc,
                                        "array elements must have identical types",
                                        get_type_name(first_type), get_type_name(elem_type));
                    }
                }

                // Check that all rows have the same length.
                if (is_multidim && elem_node) {
                    if (elem_node->kind == AST_ARRAY) {
                        if (expected_sub_size == -1) {
                            expected_sub_size = elem_node->as.array.size;
                        } else if (elem_node->as.array.size != expected_sub_size) {
                            sema_error(elem_node->loc,
                                       "all rows in multidimensional array must have matching lengths");
                        }
                    }
                }

                curr = curr->next;
            }

            AstNode *arr_res = create_array_type(first_type);
            arr_res->as.type.array_size = expr->as.array.size;
            return arr_res;
        }

        // Kernel constructor: Kernel([[...]])
        case AST_KERNEL_CONSTRUCTOR:
            return check_kernel_constructor(expr, check_expression, ctx);

        // Binary Expressions (Arithmetic, Image math, Comparisons, Logic)
        case AST_BINARY_EXPR: {
            BinaryOp op = expr->as.binary_expr.op;
            AstNode *left = check_expression(expr->as.binary_expr.left, ctx);
            AstNode *right = check_expression(expr->as.binary_expr.right, ctx);

            if (is_error_type(left) || is_error_type(right)) {
                return get_type_error();
            }

            // Division / modulo by literal zero check
            if (op == BINOP_DIV || op == BINOP_MOD) {
                AstNode *right_expr = expr->as.binary_expr.right;
                bool is_zero = false;
                if (right_expr->kind == AST_LITERAL_INT && right_expr->as.literal_int.value == 0) {
                    is_zero = true;
                } else if (right_expr->kind == AST_LITERAL_FLOAT && right_expr->as.literal_float.value == 0.0) {
                    is_zero = true;
                } else if (right_expr->kind == AST_UNARY_EXPR && right_expr->as.unary_expr.operand) {
                    AstNode *inner = right_expr->as.unary_expr.operand;
                    if (inner->kind == AST_LITERAL_INT && inner->as.literal_int.value == 0) {
                        is_zero = true;
                    } else if (inner->kind == AST_LITERAL_FLOAT && inner->as.literal_float.value == 0.0) {
                        is_zero = true;
                    }
                }
                if (is_zero) {
                    sema_error(right_expr->loc, "division by zero");
                    return get_type_error();
                }
            }

            // 1. Arithmetic (+, -, *, /)
            if (op == BINOP_ADD || op == BINOP_SUB || op == BINOP_MUL || 
                op == BINOP_DIV) {

                // Case A: Image - Image, Image + Image (reject Image * Image and Image / Image)
                if (is_image(left) && is_image(right)) {
                    if (op == BINOP_MUL || op == BINOP_DIV) {
                        sema_error(expr->loc, "operator '*' or '/' cannot be applied to Image operands");
                        return get_type_error();
                    }
                    return get_type_image();
                }

                // Case B: Image - Scalar, Image * Scalar (e.g. img * 1.2, img - 20.0)
                if (is_image(left) && is_numeric(right)) {
                    return get_type_image();
                }
                if (is_numeric(left) && is_image(right)) {
                    return get_type_image();
                }

                // Case C: Pixel - Pixel, Pixel + Pixel
                if (is_pixel(left) && is_pixel(right)) {
                    return get_type_pixel();
                }

                // Case D: Pixel * Scalar (e.g. pixel * 1.5 in brighten function)
                if (is_pixel(left) && is_numeric(right)) {
                    return get_type_pixel();
                }
                if (is_numeric(left) && is_pixel(right)) {
                    return get_type_pixel();
                }

                // Case E: numeric math (Int + Float -> Float)
                if (is_numeric(left) && is_numeric(right)) {
                    if (is_float(left) || is_float(right)) {
                        if (is_int(left)) {
                            expr->as.binary_expr.left = ast_create_cast(get_type_float(), expr->as.binary_expr.left, expr->as.binary_expr.left->loc);
                        }
                        if (is_int(right)) {
                            expr->as.binary_expr.right = ast_create_cast(get_type_float(), expr->as.binary_expr.right, expr->as.binary_expr.right->loc);
                        }
                        return get_type_float();
                    }
                    return get_type_int();
                }

                if (is_string(left) || is_string(right)) {
                    sema_error(expr->loc, "arithmetic operators are not supported for String operands");
                    return get_type_error();
                }

                sema_error(expr->loc, "invalid operands for arithmetic operator");
                return get_type_error();
            }

            // 2. Modulo (%) - Integer operands
            if (op == BINOP_MOD) {
                if (!is_int(left) || !is_int(right)) {
                    sema_error(expr->loc, "modulo operator '%' requires Int operands");
                    return get_type_error();
                }
                return get_type_int();
            }

            // 3. Bitwise operators (&, |, ^) for Int, Pixel, Image
            if (op == BINOP_BIT_AND || op == BINOP_BIT_OR || op == BINOP_BIT_XOR) {
                if (is_float(left) || is_float(right)) {
                    sema_error(expr->loc, "bitwise operator cannot be applied to Float operands");
                    return get_type_error();
                }

                // Image with Image
                if (is_image(left) && is_image(right)) {
                    return get_type_image();
                }
                // Image with scalar
                if ((is_image(left) && is_int(right)) || (is_int(left) && is_image(right))) {
                    return get_type_image();
                }
                // Image with Pixel
                if ((is_image(left) && is_pixel(right)) || (is_pixel(left) && is_image(right))) {
                    return get_type_image();
                }
                // Pixel with Pixel
                if (is_pixel(left) && is_pixel(right)) {
                    return get_type_pixel();
                }
                // Pixel with scalar
                if ((is_pixel(left) && is_int(right)) || (is_int(left) && is_pixel(right))) {
                    return get_type_pixel();
                }
                // Int with Int
                if (is_int(left) && is_int(right)) {
                    return get_type_int();
                }

                sema_error(expr->loc, "bitwise operator requires Int, Pixel, or Image operands");
                return get_type_error();
            }

            // 4. Comparison (<, <=, >, >=)
            if (op == BINOP_LT || op == BINOP_LE || op == BINOP_GT || op == BINOP_GE) {
                if (is_numeric(left) && is_numeric(right)) {
                    if (is_float(left) && is_int(right)) {
                        expr->as.binary_expr.right = ast_create_cast(get_type_float(), expr->as.binary_expr.right, expr->as.binary_expr.right->loc);
                    } else if (is_int(left) && is_float(right)) {
                        expr->as.binary_expr.left = ast_create_cast(get_type_float(), expr->as.binary_expr.left, expr->as.binary_expr.left->loc);
                    }
                    return get_type_bool();
                }
                if (is_string(left) || is_string(right)) {
                    sema_error(expr->loc, "comparison operator requires numeric operands");
                    return get_type_error();
                }
                sema_error(expr->loc, "comparison operator requires numeric operands");
                return get_type_error();
            }

            // 5. Equality (==, !=)
            if (op == BINOP_EQ || op == BINOP_NE) {
                if (is_image(left) || is_pixel(left) || is_array(left) || is_kernel(left) || is_string(left) ||
                    is_image(right) || is_pixel(right) || is_array(right) || is_kernel(right) || is_string(right)) {
                    sema_error(expr->loc, "equality operator '==' or '!=' cannot be applied to Image, Pixel, Array, Kernel, or String");
                    return get_type_error();
                }
                if (is_numeric(left) && is_numeric(right)) {
                    if (is_float(left) && is_int(right)) {
                        expr->as.binary_expr.right = ast_create_cast(get_type_float(), expr->as.binary_expr.right, expr->as.binary_expr.right->loc);
                    } else if (is_int(left) && is_float(right)) {
                        expr->as.binary_expr.left = ast_create_cast(get_type_float(), expr->as.binary_expr.left, expr->as.binary_expr.left->loc);
                    }
                    return get_type_bool();
                }
                if (types_match(left, right)) {
                    return get_type_bool();
                }
                sema_error_type(expr->loc, "equality operator requires operands of same types",
                                get_type_name(left), get_type_name(right));
                return get_type_error();
            }

            // 6. Logic (&&, ||)
            if (op == BINOP_AND || op == BINOP_OR) {
                if ((!is_bool(left) && !is_numeric(left)) || (!is_bool(right) && !is_numeric(right))) {
                    sema_error(expr->loc, "logical operator requires Bool or numeric scalar operands");
                    return get_type_error();
                }
                if (!is_bool(left)) {
                    expr->as.binary_expr.left = ast_create_cast(get_type_bool(), expr->as.binary_expr.left, expr->as.binary_expr.left->loc);
                }
                if (!is_bool(right)) {
                    expr->as.binary_expr.right = ast_create_cast(get_type_bool(), expr->as.binary_expr.right, expr->as.binary_expr.right->loc);
                }
                return get_type_bool();
            }

            return get_type_error();
        }

        // Unary Expressions (Negation '-', Not '!', Increment '++', Decrement '--')
        case AST_UNARY_EXPR: {
            UnaryOp op = expr->as.unary_expr.op;
            if (op == UNOP_NEG && expr->as.unary_expr.operand &&
                expr->as.unary_expr.operand->kind == AST_LITERAL_INT) {
                int64_t v = expr->as.unary_expr.operand->as.literal_int.value;
                if (v > 2147483648LL) {
                    sema_error(expr->loc, "integer literal out of range for 32-bit signed integer");
                    return get_type_error();
                }
                return get_type_int();
            }
            AstNode *op_type = check_expression(expr->as.unary_expr.operand, ctx);
            if (is_error_type(op_type)) return get_type_error();

            if (op == UNOP_NEG) {
                if (is_pixel(op_type) || is_image(op_type)) {
                    sema_error(expr->loc, "unary '-' cannot be applied to Pixel or Image");
                    return get_type_error();
                }
                if (!is_numeric(op_type)) {
                    sema_error(expr->loc, "unary negation '-' requires numeric operand");
                    return get_type_error();
                }
                return op_type;
            } else if (op == UNOP_NOT) {
                if (!is_bool(op_type) && !is_numeric(op_type)) {
                    sema_error(expr->loc, "logical not '!' requires Bool or numeric operand");
                    return get_type_error();
                }
                if (!is_bool(op_type)) {
                    expr->as.unary_expr.operand = ast_create_cast(get_type_bool(), expr->as.unary_expr.operand, expr->as.unary_expr.operand->loc);
                }
                return get_type_bool();
            } else if (op == UNOP_PRE_INC || op == UNOP_PRE_DEC ||
                       op == UNOP_POST_INC || op == UNOP_POST_DEC) {
                AstNode *operand = expr->as.unary_expr.operand;
                if (operand->kind != AST_LVALUE_ID && operand->kind != AST_INDEX) {
                    sema_error(expr->loc, "target of increment/decrement must be a variable");
                    return get_type_error();
                }
                if (is_int(op_type) || is_float(op_type) || is_pixel(op_type) || is_image(op_type)) {
                    return op_type;
                } else {
                    sema_error_type(expr->loc, "increment/decrement operator requires Int, Float, Pixel, or Image",
                                    "Int, Float, Pixel, or Image", get_type_name(op_type));
                    return get_type_error();
                }
            }
            return get_type_error();
        }

        // Indexing: arr[index] or img[row][col]
        case AST_INDEX: {
            // Collect the entire index chain from outer to root base
            AstNode *indices[64];
            int num_indices = 0;
            AstNode *curr = expr;

            while (curr->kind == AST_INDEX && num_indices < 64) {
                indices[num_indices++] = curr->as.index.index;
                curr = curr->as.index.base;
            }
            AstNode *root_base = curr;

            // Reverse indices so idx_nodes[0] is the first leftmost index
            AstNode *idx_nodes[64];
            for (int k = 0; k < num_indices; k++) {
                idx_nodes[k] = indices[num_indices - 1 - k];
            }

            AstNode *root_type = check_expression(root_base, ctx);
            if (is_error_type(root_type)) {
                for (int k = 0; k < num_indices; k++) {
                    check_expression(idx_nodes[k], ctx);
                }
                return get_type_error();
            }

            AstNode *curr_type = root_type;
            int i = 0;
            while (i < num_indices) {
                if (is_image(curr_type)) {
                    int remaining = num_indices - i;
                    if (remaining < 2) {
                        for (int k = i; k < num_indices; k++) {
                            check_expression(idx_nodes[k], ctx);
                        }
                        sema_error(expr->loc, "image indexing requires at least 2D coordinates img[row][col]");
                        return get_type_error();
                    }

                    AstNode *row_node = idx_nodes[i];
                    AstNode *col_node = idx_nodes[i + 1];
                    AstNode *row_type = check_expression(row_node, ctx);
                    AstNode *col_type = check_expression(col_node, ctx);
                    bool ok = true;

                    if (!is_error_type(row_type) && !is_int(row_type)) {
                        sema_error_type(row_node->loc, "index must be Int", "Int", get_type_name(row_type));
                        ok = false;
                    }
                    if (!is_error_type(col_type) && !is_int(col_type)) {
                        sema_error_type(col_node->loc, "index must be Int", "Int", get_type_name(col_type));
                        ok = false;
                    }

                    if (is_error_type(row_type) || is_error_type(col_type) || !ok) {
                        return get_type_error();
                    }

                    curr_type = get_type_pixel();
                    i += 2;
                    continue;
                } else if (is_array(curr_type)) {
                    AstNode *idx_node = idx_nodes[i];
                    AstNode *idx_type = check_expression(idx_node, ctx);
                    if (is_error_type(idx_type)) {
                        return get_type_error();
                    }
                    if (!is_int(idx_type)) {
                        sema_error_type(idx_node->loc, "index must be Int", "Int", get_type_name(idx_type));
                        return get_type_error();
                    }
                    int idx_val = 0;
                    bool has_lit = false;
                    if (idx_node->kind == AST_LITERAL_INT) {
                        idx_val = idx_node->as.literal_int.value;
                        has_lit = true;
                    } else if (idx_node->kind == AST_UNARY_EXPR && idx_node->as.unary_expr.op == UNOP_NEG &&
                               idx_node->as.unary_expr.operand && idx_node->as.unary_expr.operand->kind == AST_LITERAL_INT) {
                        idx_val = -idx_node->as.unary_expr.operand->as.literal_int.value;
                        has_lit = true;
                    }
                    if (has_lit) {
                        if (idx_val < 0 || (curr_type->as.type.array_size > 0 && idx_val >= curr_type->as.type.array_size)) {
                            sema_error(idx_node->loc, "array index out of bounds");
                            return get_type_error();
                        }
                    }
                    curr_type = curr_type->as.type.element_type;
                    i++;
                } else if (is_pixel(curr_type)) {
                    AstNode *idx_node = idx_nodes[i];
                    AstNode *idx_type = check_expression(idx_node, ctx);
                    if (is_error_type(idx_type)) {
                        return get_type_error();
                    }
                    if (!is_int(idx_type)) {
                        sema_error_type(idx_node->loc, "index must be Int", "Int", get_type_name(idx_type));
                        return get_type_error();
                    }
                    int idx_val = 0;
                    bool has_lit = false;
                    if (idx_node->kind == AST_LITERAL_INT) {
                        idx_val = idx_node->as.literal_int.value;
                        has_lit = true;
                    } else if (idx_node->kind == AST_UNARY_EXPR && idx_node->as.unary_expr.op == UNOP_NEG &&
                               idx_node->as.unary_expr.operand && idx_node->as.unary_expr.operand->kind == AST_LITERAL_INT) {
                        idx_val = -idx_node->as.unary_expr.operand->as.literal_int.value;
                        has_lit = true;
                    }
                    if (has_lit) {
                        if (idx_val < 0 || idx_val > 2) {
                            sema_error(idx_node->loc, "pixel channel index out of bounds: must be 0 (R), 1 (G), or 2 (B)");
                            return get_type_error();
                        }
                    }
                    curr_type = get_type_float();
                    i++;
                } else {
                    AstNode *idx_node = idx_nodes[i];
                    check_expression(idx_node, ctx);
                    sema_error(idx_node->loc, "indexing requires an Array, Image, or Pixel");
                    return get_type_error();
                }
            }

            if (is_array(curr_type)) {
                sema_error(expr->loc, "partial indexing of multidimensional array is not supported; supply all array dimensions");
                return get_type_error();
            }

            return curr_type;
        }

        // Function calls (User-defined or Built-in)
        case AST_CALL: {
            CallKind kind = expr->as.call.kind;

            // Custom user-defined function call
            if (kind == CALL_CUSTOM) {
                const char *name = expr->as.call.name;
                Symbol *sym = symbol_lookup(ctx->st, name);
                if (sym == NULL || sym->kind != SYMBOL_FUNC) {
                    sema_error_name(expr->loc, "call to undeclared function", name);
                    return get_type_error();
                }

                // Verify argument count and types against parameter list
                AstNodeList *expected = sym->params;
                AstNodeList *actual = expr->as.call.args;
                int arg_idx = 1;

                while (expected != NULL && actual != NULL) {
                    AstNode *exp_type = expected->node->as.param.type;
                    AstNode *act_type = check_expression(actual->node, ctx);

                    if (!is_error_type(act_type)) {
                        if (!can_implicitly_convert(act_type, exp_type)) {
                            sema_error_type(actual->node->loc, "argument type mismatch in function call",
                                            get_type_name(exp_type), get_type_name(act_type));
                        } else if (!types_match(act_type, exp_type)) {
                            actual->node = ast_create_cast(clone_type_node(exp_type), actual->node, actual->node->loc);
                        }
                    }
                    expected = expected->next;
                    actual = actual->next;
                    arg_idx++;
                }

                if (expected != NULL || actual != NULL) {
                    sema_error_name(expr->loc, "wrong number of arguments for function", name);
                }

                return sym->type;
            } else {
                // Built-in image operation (all 20 functions handled here)
                return check_builtin_call(expr, check_expression, ctx);
            }
        }

        // Explicit type cast: (type)expr
        case AST_CAST: {
            AstNode *target_type = expr->as.cast.target_type;
            AstNode *op_type = check_expression(expr->as.cast.operand, ctx);
            if (is_error_type(op_type)) return get_type_error();
            if (!can_explicitly_cast(op_type, target_type)) {
                sema_error_type(expr->loc, "cannot cast expression to target type",
                                get_type_name(target_type), get_type_name(op_type));
                return get_type_error();
            }
            return target_type;
        }

        default:
            return get_type_error();
    }
}