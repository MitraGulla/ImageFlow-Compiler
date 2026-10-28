#include "sema.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Forward declarations
static void pass1_collect_declarations(AstNode *program, SemaContext *ctx);
static void check_global_initializers(AstNode *program, SemaContext *ctx);
static void pass2_check_functions(AstNode *program, SemaContext *ctx);
static void check_function(AstNode *func, SemaContext *ctx);
static void check_block(AstNode *block, SemaContext *ctx);
static void check_block_statements(AstNode *block, SemaContext *ctx);
static void check_statement(AstNode *stmt, SemaContext *ctx);
static void check_var_decl_init(AstNode *var_decl, SemaContext *ctx);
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

    // Register all function signatures and global variables in the global scope
    pass1_collect_declarations(root, &ctx);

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

                if (!symbol_insert_var(ctx->st, name, declared_type, decl->loc)) {
                    sema_error_name(decl->loc, "redefinition of variable in this scope", name);
                }
            }
        }
        item = item->next;
    }
}

// Check variable initializer type against declared type
static void check_var_decl_init(AstNode *var_decl, SemaContext *ctx) {
    AstNode *declared_type = var_decl->as.var_decl.type;
    AstNode *init = var_decl->as.var_decl.init_expr;

    // If initialized, check that initializer matches declared type
    if (init != NULL) {
        AstNode *init_type = check_expression(init, ctx);
        if (!is_error_type(init_type) && !types_match(declared_type, init_type)) {
            sema_error_type(var_decl->loc, "variable initialization mismatch",
                            get_type_name(declared_type), get_type_name(init_type));
        }
    }
}

// Validate initializers of global variables
static void check_global_initializers(AstNode *program, SemaContext *ctx) {
    AstNodeList *item = program->as.program.declarations;
    while (item != NULL) {
        AstNode *decl = item->node;
        if (decl && decl->kind == AST_VAR_DECL) {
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

            if (!symbol_insert_param(ctx->st, pname, ptype, param->loc)) {
                sema_error_name(param->loc, "duplicate parameter name", pname);
            }
        }
        p = p->next;
    }

    // Check statements in the function body
    if (func->as.function_decl.body) {
        check_block_statements(func->as.function_decl.body, ctx);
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

            // If initialized, check that initializer matches declared type
            check_var_decl_init(stmt, ctx);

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

// Expression Type Checking & Evaluation
static AstNode *check_expression(AstNode *expr, SemaContext *ctx) {
    if (!expr) return get_type_error();

    switch (expr->kind) {
        case AST_LITERAL_INT:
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
            return sym->type;
        }

        // Array literal [e1, e2, e3] (must be homogeneous)
        case AST_ARRAY: {
            AstNodeList *elems = expr->as.array.elements;
            if (!elems) {
                return create_array_type(get_type_void());
            }

            AstNode *first_type = check_expression(elems->node, ctx);
            AstNodeList *curr = elems->next;

            while (curr != NULL) {
                AstNode *elem_type = check_expression(curr->node, ctx);
                if (!is_error_type(elem_type) && !is_error_type(first_type)) {
                    if (!types_match(first_type, elem_type)) {
                        sema_error_type(curr->node->loc, "array elements must have identical types",
                                        get_type_name(first_type), get_type_name(elem_type));
                    }
                }
                curr = curr->next;
            }

            return create_array_type(first_type);
        }

        // Kernel constructor: Kernel([[...]])
        case AST_KERNEL_CONSTRUCTOR:
            return check_kernel_constructor(expr, check_expr_wrapper, ctx->st);

        // Binary Expressions (Arithmetic, Image math, Comparisons, Logic)
        case AST_BINARY_EXPR: {
            BinaryOp op = expr->as.binary_expr.op;
            AstNode *left = check_expression(expr->as.binary_expr.left, ctx);
            AstNode *right = check_expression(expr->as.binary_expr.right, ctx);

            if (is_error_type(left) || is_error_type(right)) {
                return get_type_error();
            }

            // 1. Arithmetic (+, -, *, /, %)
            if (op == BINOP_ADD || op == BINOP_SUB || op == BINOP_MUL || 
                op == BINOP_DIV || op == BINOP_MOD) {

                // Case A: Image - Image, Image + Image, Image * Image
                if (is_image(left) && is_image(right)) {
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

                // Case E: Standard numeric math (Int + Int, Float + Float)
                if (is_numeric(left) && is_numeric(right)) {
                    if (!types_match(left, right)) {
                        sema_error_type(expr->loc, "arithmetic operands must have matching types",
                                        get_type_name(left), get_type_name(right));
                        return get_type_error();
                    }
                    return left;
                }

                sema_error(expr->loc, "invalid operands for arithmetic operator");
                return get_type_error();
            }

            // 2. Comparison (<, <=, >, >=)
            if (op == BINOP_LT || op == BINOP_LE || op == BINOP_GT || op == BINOP_GE) {
                if (!is_numeric(left) || !is_numeric(right)) {
                    sema_error(expr->loc, "comparison operator requires numeric operands");
                    return get_type_error();
                }
                return get_type_bool();
            }

            // 3. Equality (==, !=)
            if (op == BINOP_EQ || op == BINOP_NE) {
                if (!types_match(left, right)) {
                    sema_error_type(expr->loc, "equality operator requires operands of same type",
                                    get_type_name(left), get_type_name(right));
                    return get_type_error();
                }
                return get_type_bool();
            }

            // 4. Logic (&&, ||)
            if (op == BINOP_AND || op == BINOP_OR) {
                if (!is_bool(left) || !is_bool(right)) {
                    sema_error(expr->loc, "logical operator requires Bool operands");
                    return get_type_error();
                }
                return get_type_bool();
            }

            return get_type_error();
        }

        // Unary Expressions (Negation '-', Not '!')
        case AST_UNARY_EXPR: {
            UnaryOp op = expr->as.unary_expr.op;
            AstNode *op_type = check_expression(expr->as.unary_expr.operand, ctx);
            if (is_error_type(op_type)) return get_type_error();

            if (op == UNOP_NEG) {
                if (!is_numeric(op_type) && !is_pixel(op_type)) {
                    sema_error(expr->loc, "unary negation '-' requires numeric or Pixel operand");
                    return get_type_error();
                }
                return op_type;
            } else if (op == UNOP_NOT) {
                if (!is_bool(op_type)) {
                    sema_error(expr->loc, "logical not '!' requires Bool operand");
                    return get_type_error();
                }
                return get_type_bool();
            }
            return get_type_error();
        }

        // Indexing: arr[index] or img[index]
        case AST_INDEX: {
            AstNode *base_type = check_expression(expr->as.index.base, ctx);
            AstNode *idx_type = check_expression(expr->as.index.index, ctx);

            if (is_error_type(base_type) || is_error_type(idx_type)) {
                return get_type_error();
            }

            if (!is_int(idx_type)) {
                sema_error_type(expr->loc, "index must be Int", "Int", get_type_name(idx_type));
            }

            if (is_array(base_type)) {
                return base_type->as.type.element_type;
            } else if (is_image(base_type)) {
                return get_type_pixel();
            } else {
                sema_error(expr->loc, "indexing requires an Array or Image");
                return get_type_error();
            }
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

                    if (!is_error_type(act_type) && !types_match(exp_type, act_type)) {
                        sema_error_type(actual->node->loc, "argument type mismatch in function call",
                                        get_type_name(exp_type), get_type_name(act_type));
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
                return check_builtin_call(expr, check_expr_wrapper, ctx->st);
            }
        }

        default:
            return get_type_error();
    }
}

