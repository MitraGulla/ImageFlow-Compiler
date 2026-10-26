#include "sema.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Forward declarations
static void pass1_collect_functions(AstNode *program, SemaContext *ctx);
static void pass2_check_functions(AstNode *program, SemaContext *ctx);
static void check_function(AstNode *func, SemaContext *ctx);
static void check_block(AstNode *block, SemaContext *ctx);
static void check_statement(AstNode *stmt, SemaContext *ctx);
static AstNode *check_expression(AstNode *expr, SemaContext *ctx);

// Wrapper for function pointer passed to sema_builtins
static AstNode *check_expr_wrapper(AstNode *expr, void *ctx) {
    return check_expression(expr, (SemaContext *)ctx);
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

    // Register all function signatures in the global scope
    pass1_collect_functions(root, &ctx);

    // Type check and analyze function bodies & statements
    pass2_check_functions(root, &ctx);

    symbol_table_free(ctx.st);
    return sema_error_count;
}

// Collect All Global Function Signatures
static void pass1_collect_functions(AstNode *program, SemaContext *ctx) {
    AstNodeList *item = program->as.program.functions;
    while (item != NULL) {
        AstNode *func = item->node;
        if (func && func->kind == AST_FUNCTION_DECL) {
            const char *name = func->as.function_decl.name;
            AstNode *ret_type = func->as.function_decl.return_type;
            AstNodeList *params = func->as.function_decl.params;

            if (!symbol_insert_func(ctx->st, name, ret_type, params, func->loc)) {
                sema_error_name(func->loc, "redefinition of function", name);
            }
        }
        item = item->next;
    }
}

// Analyze Function Bodies
static void pass2_check_functions(AstNode *program, SemaContext *ctx) {
    AstNodeList *item = program->as.program.functions;
    while (item != NULL) {
        AstNode *func = item->node;
        if (func && func->kind == AST_FUNCTION_DECL) {
            check_function(func, ctx);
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

            if (!symbol_insert_param(ctx->st, pname, ptype, param->loc)) {
                sema_error_name(param->loc, "duplicate parameter name", pname);
            }
        }
        p = p->next;
    }

    // Check statements in the function body
    if (func->as.function_decl.body) {
        check_block(func->as.function_decl.body, ctx);
    }
    scope_exit(ctx->st);
    ctx->current_func = NULL;
}

static void check_block(AstNode *block, SemaContext *ctx) {
    if (!block || block->kind != AST_BLOCK) return;

    scope_enter(ctx->st);

    AstNodeList *stmts = block->as.block.stmts;
    while (stmts != NULL) {
        check_statement(stmts->node, ctx);
        stmts = stmts->next;
    }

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
            AstNode *init = stmt->as.var_decl.init_expr;

            // If initialized, check that initializer matches declared type
            if (init != NULL) {
                AstNode *init_type = check_expression(init, ctx);
                if (!is_error_type(init_type) && !types_match(declared_type, init_type)) {
                    sema_error_type(stmt->loc, "variable initialization mismatch",
                                    get_type_name(declared_type), get_type_name(init_type));
                }
            }

            // Insert into the current scope
            if (!symbol_insert_var(ctx->st, name, declared_type, stmt->loc)) {
                sema_error_name(stmt->loc, "redefinition of variable in this scope", name);
            }
            break;
        }

        case AST_ASSIGN: {
            AstNode *target = stmt->as.assign.target;
            AstNode *val = stmt->as.assign.value;

            // Target must be a valid lvalue (variable identifier or array/image indexing)
            if (target->kind != AST_LVALUE_ID && target->kind != AST_INDEX) {
                sema_error(stmt->loc, "assignment target must be a variable or indexable element");
                return;
            }

            AstNode *target_type = check_expression(target, ctx);
            AstNode *val_type = check_expression(val, ctx);

            if (!is_error_type(target_type) && !is_error_type(val_type)) {
                if (!types_match(target_type, val_type)) {
                    sema_error_type(stmt->loc, "cannot assign value to target",
                                    get_type_name(target_type), get_type_name(val_type));
                }
            }
            break;
        }

        case AST_EXPR_STMT:
            check_expression(stmt->as.expr_stmt.expr, ctx);
            break;

        case AST_IF: {
            AstNode *cond_type = check_expression(stmt->as.if_stmt.cond, ctx);
            if (!is_error_type(cond_type) && !is_bool(cond_type)) {
                sema_error_type(stmt->loc, "condition in 'if' statement must be Bool",
                                "Bool", get_type_name(cond_type));
            }
            if (stmt->as.if_stmt.then_block) {
                check_block(stmt->as.if_stmt.then_block, ctx);
            }
            if (stmt->as.if_stmt.else_block) {
                if (stmt->as.if_stmt.else_block->kind == AST_BLOCK) {
                    check_block(stmt->as.if_stmt.else_block, ctx);
                } else if (stmt->as.if_stmt.else_block->kind == AST_IF) {
                    check_statement(stmt->as.if_stmt.else_block, ctx);
                }
            }
            break;
        }

        case AST_WHILE: {
            AstNode *cond_type = check_expression(stmt->as.while_stmt.cond, ctx);
            if (!is_error_type(cond_type) && !is_bool(cond_type)) {
                sema_error_type(stmt->loc, "condition in 'while' statement must be Bool",
                                "Bool", get_type_name(cond_type));
            }

            ctx->loop_depth++;
            if (stmt->as.while_stmt.body) {
                check_block(stmt->as.while_stmt.body, ctx);
            }
            ctx->loop_depth--;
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
                if (!is_error_type(cond_type) && !is_bool(cond_type)) {
                    sema_error_type(stmt->loc, "condition in 'for' loop must be Bool",
                                    "Bool", get_type_name(cond_type));
                }
            }

            if (stmt->as.for_stmt.update) {
                check_statement(stmt->as.for_stmt.update, ctx);
            }

            ctx->loop_depth++;
            if (stmt->as.for_stmt.body) {
                check_block(stmt->as.for_stmt.body, ctx);
            }
            ctx->loop_depth--;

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
                        if (!is_error_type(actual_ret) && !types_match(expected_ret, actual_ret)) {
                            sema_error_type(stmt->loc, "return type mismatch",
                                            get_type_name(expected_ret), get_type_name(actual_ret));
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
