#include "sema_builtins.h"
#include "sema.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

// Helper to count arguments in linked list
static int count_args(AstNodeList *args) {
    int count = 0;
    while (args != NULL) {
        count++;
        args = args->next;
    }
    return count;
}

// Helper to get n-th argument node (0-based)
static AstNode *get_arg(AstNodeList *args, int index) {
    int i = 0;
    while (args != NULL) {
        if (i == index) return args->node;
        i++;
        args = args->next;
    }
    return NULL;
}

// Helper to extract compile-time integer constant (including unary negation)
static bool get_constant_int_val(AstNode *node, int64_t *out_val) {
    if (!node) return false;
    if (node->kind == AST_LITERAL_INT) {
        *out_val = node->as.literal_int.value;
        return true;
    }
    if (node->kind == AST_UNARY_EXPR && node->as.unary_expr.op == UNOP_NEG) {
        if (node->as.unary_expr.operand && node->as.unary_expr.operand->kind == AST_LITERAL_INT) {
            *out_val = -node->as.unary_expr.operand->as.literal_int.value;
            return true;
        }
    }
    return false;
}

// Helper to extract compile-time numeric constant as double (unwrapping casts & unary negation)
static bool get_constant_float_val(AstNode *node, double *out_val) {
    if (!node) return false;
    if (node->kind == AST_CAST) {
        return get_constant_float_val(node->as.cast.operand, out_val);
    }
    if (node->kind == AST_LITERAL_FLOAT) {
        *out_val = node->as.literal_float.value;
        return true;
    }
    if (node->kind == AST_LITERAL_INT) {
        *out_val = (double)node->as.literal_int.value;
        return true;
    }
    if (node->kind == AST_UNARY_EXPR && node->as.unary_expr.op == UNOP_NEG) {
        double inner = 0.0;
        if (get_constant_float_val(node->as.unary_expr.operand, &inner)) {
            *out_val = -inner;
            return true;
        }
    }
    return false;
}


// Check Built-in Operation Calls
AstNode *check_builtin_call(AstNode *call_node, ExprCheckerFunc check_expr, SemaContext *ctx) {
    if (!call_node || call_node->kind != AST_CALL) {
        return get_type_error();
    }

    CallKind kind = call_node->as.call.kind;
    AstNodeList *args = call_node->as.call.args;
    int num_args = count_args(args);
    const char *op_name = ast_call_kind_to_string(kind);

    // 1. load(path: String) -> Image
    if (kind == CALL_LOAD) {
        if (num_args != 1) {
            sema_error(call_node->loc, "load() expects exactly 1 argument (String path)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        if (!is_error_type(t1) && !is_string(t1)) {
            sema_error_type(call_node->loc, "load() argument must be String", "String", get_type_name(t1));
        }
        return get_type_image();
    }

    // 2. save(image: Image, path: String) -> Void
    if (kind == CALL_SAVE) {
        if (num_args != 2) {
            sema_error(call_node->loc, "save() expects exactly 2 arguments (Image, String)");
            return get_type_void();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        if (!is_error_type(t1) && !is_image(t1)) {
            sema_error_type(call_node->loc, "save() 1st argument must be Image", "Image", get_type_name(t1));
        }
        if (!is_error_type(t2) && !is_string(t2)) {
            sema_error_type(call_node->loc, "save() 2nd argument must be String", "String", get_type_name(t2));
        }
        return get_type_void();
    }

    // 3. crop & region: (Image, Int, Int, Int, Int) -> Image
    if (kind == CALL_CROP || kind == CALL_REGION) {
        if (num_args != 5) {
            sema_error(call_node->loc, "crop/region expects 5 arguments (Image, Int, Int, Int, Int)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        if (!is_error_type(t1) && !is_image(t1)) {
            sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        }
        for (int i = 1; i <= 4; i++) {
            AstNode *ti = check_expr(get_arg(args, i), ctx);
            if (!is_error_type(ti) && !is_int(ti)) {
                sema_error_type(call_node->loc, "crop/region coordinates must be Int", "Int", get_type_name(ti));
            }
        }
        AstNode *wArg = get_arg(args, 3);
        AstNode *hArg = get_arg(args, 4);
        int64_t wVal = 0, hVal = 0;
        if (get_constant_int_val(wArg, &wVal) && wVal <= 0) {
            sema_error(call_node->loc, "crop width must be positive");
        }
        if (get_constant_int_val(hArg, &hVal) && hVal <= 0) {
            sema_error(call_node->loc, "crop height must be positive");
        }
        return get_type_image();
    }

    // 4. resize: (Image, Int, Int) -> Image
    if (kind == CALL_RESIZE) {
        if (num_args != 3) {
            sema_error(call_node->loc, "resize() expects 3 arguments (Image, Int width, Int height)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *wArg = get_arg(args, 1);
        AstNode *hArg = get_arg(args, 2);
        AstNode *t2 = check_expr(wArg, ctx);
        AstNode *t3 = check_expr(hArg, ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) sema_error_type(call_node->loc, "width must be Int", "Int", get_type_name(t2));
        if (!is_error_type(t3) && !is_int(t3)) sema_error_type(call_node->loc, "height must be Int", "Int", get_type_name(t3));
        int64_t wVal = 0, hVal = 0;
        if (get_constant_int_val(wArg, &wVal) && wVal <= 0) {
            sema_error(call_node->loc, "resize width must be positive");
        }
        if (get_constant_int_val(hArg, &hVal) && hVal <= 0) {
            sema_error(call_node->loc, "resize height must be positive");
        }
        return get_type_image();
    }

    // 5. rotate: (Image, Int) -> Image
    if (kind == CALL_ROTATE) {
        if (num_args != 2) {
            sema_error(call_node->loc, "rotate() expects 2 arguments (Image, Int angle)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *arg2 = get_arg(args, 1);
        AstNode *t2 = check_expr(arg2, ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) sema_error_type(call_node->loc, "angle must be Int", "Int", get_type_name(t2));
        int64_t a = 0;
        if (get_constant_int_val(arg2, &a)) {
            int64_t norm = ((a % 360) + 360) % 360;
            if (norm != 0 && norm != 90 && norm != 180 && norm != 270) {
                sema_error(call_node->loc, "rotate angle must be a multiple of 90 degrees (0, 90, 180, or 270)");
            }
        }
        return get_type_image();
    }

    // 6. flip: (Image, Direction) -> Image
    if (kind == CALL_FLIP) {
        if (num_args != 2) {
            sema_error_name(call_node->loc, "expects 2 arguments (Image, Direction)", op_name);
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *arg2 = get_arg(args, 1);
        AstNode *t2 = check_expr(arg2, ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_direction(t2)) sema_error_type(call_node->loc, "2nd argument must be Direction", "Direction", get_type_name(t2));
        if (arg2->kind == AST_DIRECTION) {
            if (arg2->as.direction.direction != DIR_HORIZONTAL && arg2->as.direction.direction != DIR_VERTICAL) {
                sema_error(call_node->loc, "flip direction must be HORIZONTAL or VERTICAL");
            }
        }
        return get_type_image();
    }

    // 7. sobel, prewitt: (Image, Direction [, Boundary]) -> Image
    if (kind == CALL_SOBEL || kind == CALL_PREWITT) {
        if (num_args < 2 || num_args > 3) {
            sema_error_name(call_node->loc, "expects 2 or 3 arguments (Image, Direction [, Boundary])", op_name);
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *arg2 = get_arg(args, 1);
        AstNode *t2 = check_expr(arg2, ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_direction(t2)) sema_error_type(call_node->loc, "2nd argument must be Direction", "Direction", get_type_name(t2));
        if (arg2->kind == AST_DIRECTION) {
            if (arg2->as.direction.direction != DIR_X && arg2->as.direction.direction != DIR_Y && arg2->as.direction.direction != DIR_BOTH) {
                sema_error(call_node->loc, "sobel/prewitt direction must be X, Y, or BOTH");
            }
        }
        if (num_args == 3) {
            AstNode *t3 = check_expr(get_arg(args, 2), ctx);
            if (!is_error_type(t3) && !is_boundary(t3)) sema_error_type(call_node->loc, "3rd argument must be Boundary", "Boundary", get_type_name(t3));
        } else if (num_args == 2) {
            call_node->as.call.args = ast_node_list_append(call_node->as.call.args, ast_create_boundary(BOUNDARY_EDGE, call_node->loc));
        }
        return get_type_image();
    }

    // 8. grayscale: (Image) -> Image
    if (kind == CALL_GRAYSCALE) {
        if (num_args != 1) {
            sema_error(call_node->loc, "grayscale() expects exactly 1 argument (Image)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "grayscale() argument must be Image", "Image", get_type_name(t1));
        return get_type_image();
    }

    // 9. threshold: (Image, Int) -> Image
    if (kind == CALL_THRESHOLD) {
        if (num_args != 2) {
            sema_error_name(call_node->loc, "expects 2 arguments (Image, Int)", op_name);
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) {
            sema_error_type(call_node->loc, "2nd argument must be Int", "Int", get_type_name(t2));
        }
        return get_type_image();
    }

    // 10. blur, median_filter: (Image, Int [, Boundary]) -> Image
    if (kind == CALL_BLUR || kind == CALL_MEDIAN_FILTER) {
        if (num_args < 2 || num_args > 3) {
            sema_error_name(call_node->loc, "expects 2 or 3 arguments (Image, Int [, Boundary])", op_name);
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) {
            sema_error_type(call_node->loc, "2nd argument must be Int", "Int", get_type_name(t2));
        } else {
            AstNode *k_arg = get_arg(args, 1);
            if (k_arg && k_arg->kind == AST_LITERAL_INT) {
                int k_val = k_arg->as.literal_int.value;
                if (k_val <= 0 || k_val % 2 == 0) {
                    sema_error(call_node->loc, "neighborhood size k must be a positive odd integer");
                }
            } else if (k_arg && k_arg->kind == AST_UNARY_EXPR && k_arg->as.unary_expr.op == UNOP_NEG &&
                       k_arg->as.unary_expr.operand && k_arg->as.unary_expr.operand->kind == AST_LITERAL_INT) {
                sema_error(call_node->loc, "neighborhood size k must be a positive odd integer");
            }
        }
        if (num_args == 3) {
            AstNode *t3 = check_expr(get_arg(args, 2), ctx);
            if (!is_error_type(t3) && !is_boundary(t3)) sema_error_type(call_node->loc, "3rd argument must be Boundary", "Boundary", get_type_name(t3));
        } else if (num_args == 2) {
            call_node->as.call.args = ast_node_list_append(call_node->as.call.args, ast_create_boundary(BOUNDARY_EDGE, call_node->loc));
        }
        return get_type_image();
    }

    // 10b. laplacian: (Image [, Boundary]) -> Image
    if (kind == CALL_LAPLACIAN) {
        if (num_args < 1 || num_args > 2) {
            sema_error_name(call_node->loc, "expects 1 or 2 arguments (Image [, Boundary])", op_name);
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (num_args == 2) {
            AstNode *t2 = check_expr(get_arg(args, 1), ctx);
            if (!is_error_type(t2) && !is_boundary(t2)) sema_error_type(call_node->loc, "2nd argument must be Boundary", "Boundary", get_type_name(t2));
        } else if (num_args == 1) {
            call_node->as.call.args = ast_node_list_append(call_node->as.call.args, ast_create_boundary(BOUNDARY_EDGE, call_node->loc));
        }
        return get_type_image();
    }

    // 11. gaussian_blur: (Image, Int k, Float sigma [, Boundary]) -> Image
    if (kind == CALL_GAUSSIAN_BLUR) {
        if (num_args < 3 || num_args > 4) {
            sema_error(call_node->loc, "gaussian_blur() expects 3 or 4 arguments (Image, Int k, Float sigma [, Boundary])");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        AstNode *t3 = check_expr(get_arg(args, 2), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) {
            sema_error_type(call_node->loc, "k must be Int", "Int", get_type_name(t2));
        } else {
            AstNode *k_arg = get_arg(args, 1);
            if (k_arg && k_arg->kind == AST_LITERAL_INT) {
                int k_val = k_arg->as.literal_int.value;
                if (k_val <= 0 || k_val % 2 == 0) {
                    sema_error(call_node->loc, "neighborhood size k must be a positive odd integer");
                }
            } else if (k_arg && k_arg->kind == AST_UNARY_EXPR && k_arg->as.unary_expr.op == UNOP_NEG &&
                       k_arg->as.unary_expr.operand && k_arg->as.unary_expr.operand->kind == AST_LITERAL_INT) {
                sema_error(call_node->loc, "neighborhood size k must be a positive odd integer");
            }
        }
        AstNode *sigma_arg = get_arg(args, 2);
        if (!is_error_type(t3)) {
            if (!can_implicitly_convert(t3, get_type_float())) {
                sema_error_type(call_node->loc, "sigma must be Float", "Float", get_type_name(t3));
            } else if (!types_match(t3, get_type_float())) {
                args->next->next->node = ast_create_cast(get_type_float(), sigma_arg, sigma_arg->loc);
                sigma_arg = args->next->next->node;
            }
        }
        if (sigma_arg) {
            double val = 1.0;
            if (get_constant_float_val(sigma_arg, &val) && val <= 0.0) {
                sema_error(call_node->loc, "sigma must be strictly greater than zero");
            }
        }
        if (num_args == 4) {
            AstNode *t4 = check_expr(get_arg(args, 3), ctx);
            if (!is_error_type(t4) && !is_boundary(t4)) sema_error_type(call_node->loc, "4th argument must be Boundary", "Boundary", get_type_name(t4));
        } else if (num_args == 3) {
            call_node->as.call.args = ast_node_list_append(call_node->as.call.args, ast_create_boundary(BOUNDARY_EDGE, call_node->loc));
        }
        return get_type_image();
    }

    // 12. sharpen: (Image, Float strength) -> Image
    if (kind == CALL_SHARPEN) {
        if (num_args != 2) {
            sema_error(call_node->loc, "sharpen() expects 2 arguments (Image, Float strength)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *arg2 = get_arg(args, 1);
        AstNode *t2 = check_expr(arg2, ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2)) {
            if (!can_implicitly_convert(t2, get_type_float())) {
                sema_error_type(call_node->loc, "strength must be Float", "Float", get_type_name(t2));
            } else if (!types_match(t2, get_type_float())) {
                args->next->node = ast_create_cast(get_type_float(), arg2, arg2->loc);
            }
        }
        return get_type_image();
    }

    // 13. convolve: (Image, Kernel) or (Image, Kernel, Boundary) -> Image
    if (kind == CALL_CONVOLVE) {
        if (num_args < 2 || num_args > 3) {
            sema_error(call_node->loc, "convolve() expects 2 or 3 arguments: (Image, Kernel [, Boundary])");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_kernel(t2)) sema_error_type(call_node->loc, "2nd argument must be Kernel", "Kernel", get_type_name(t2));
        if (num_args == 3) {
            AstNode *t3 = check_expr(get_arg(args, 2), ctx);
            if (!is_error_type(t3) && !is_boundary(t3)) sema_error_type(call_node->loc, "3rd argument must be Boundary", "Boundary", get_type_name(t3));
        } else if (num_args == 2) {
            call_node->as.call.args = ast_node_list_append(call_node->as.call.args, ast_create_boundary(BOUNDARY_EDGE, call_node->loc));
        }
        return get_type_image();
    }

    // 14. clamp: (value, lo, hi) -> same domain type as value
    if (kind == CALL_CLAMP) {
        if (num_args != 3) {
            sema_error(call_node->loc, "clamp() expects 3 arguments (value, lo, hi)");
            return get_type_error();
        }
        AstNode *val_type = check_expr(get_arg(args, 0), ctx);
        AstNode *lo_type = check_expr(get_arg(args, 1), ctx);
        AstNode *hi_type = check_expr(get_arg(args, 2), ctx);

        if (!is_error_type(val_type) && !is_numeric(val_type) && !is_image(val_type) && !is_pixel(val_type)) {
            sema_error(call_node->loc, "clamp() value must be numeric, Pixel, or Image");
        }
        if (!is_error_type(lo_type) && !is_numeric(lo_type)) sema_error_type(call_node->loc, "clamp() 'lo' must be numeric", "Float", get_type_name(lo_type));
        if (!is_error_type(hi_type) && !is_numeric(hi_type)) sema_error_type(call_node->loc, "clamp() 'hi' must be numeric", "Float", get_type_name(hi_type));

        if (is_int(val_type)) {
            if (is_float(lo_type)) {
                args->next->node = ast_create_cast(get_type_int(), args->next->node, args->next->node->loc);
            }
            if (is_float(hi_type)) {
                args->next->next->node = ast_create_cast(get_type_int(), args->next->next->node, args->next->next->node->loc);
            }
        } else if (is_float(val_type) || is_image(val_type) || is_pixel(val_type)) {
            if (is_int(lo_type)) {
                args->next->node = ast_create_cast(get_type_float(), args->next->node, args->next->node->loc);
            }
            if (is_int(hi_type)) {
                args->next->next->node = ast_create_cast(get_type_float(), args->next->next->node, args->next->next->node->loc);
            }
        }

        return val_type;
    }

    // 15. map: (Image, func) -> Image  where func has signature Pixel -> Pixel
    if (kind == CALL_MAP) {
        if (num_args != 2) {
            sema_error(call_node->loc, "map() expects 2 arguments (Image, Pixel->Pixel func)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        if (!is_error_type(t1) && !is_image(t1)) {
            sema_error_type(call_node->loc, "1st argument of map() must be Image", "Image", get_type_name(t1));
        }

        AstNode *fn_arg = get_arg(args, 1);
        if (fn_arg && fn_arg->kind == AST_LVALUE_ID) {
            const char *fn_name = fn_arg->as.lvalue_id.name;
            // Lookup function in symbol table
            Symbol *fn_sym = symbol_lookup(ctx->st, fn_name);
            if (!fn_sym || fn_sym->kind != SYMBOL_FUNC) {
                sema_error_name(fn_arg->loc, "map() 2nd argument must be a declared function", fn_name);
            } else {
                // Must return Pixel
                if (!is_pixel(fn_sym->type)) {
                    sema_error_type(fn_arg->loc, "pixel function for map() must return Pixel", "Pixel", get_type_name(fn_sym->type));
                }
                // Must take exactly 1 argument of type Pixel
                if (count_args(fn_sym->params) != 1) {
                    sema_error(fn_arg->loc, "pixel function for map() must accept exactly 1 parameter");
                } else if (!is_pixel(fn_sym->params->node->as.param.type)) {
                    sema_error_type(fn_arg->loc, "pixel function parameter must be Pixel", "Pixel", get_type_name(fn_sym->params->node->as.param.type));
                }
            }
        } else {
            sema_error(call_node->loc, "2nd argument of map() must be a function name");
        }
        return get_type_image();
    }

    // 16. Gray: (Int) -> Pixel
    if (kind == CALL_GRAY) {
        if (num_args != 1) {
            sema_error(call_node->loc, "Gray() expects exactly 1 argument (Int)");
            return get_type_pixel();
        }
        AstNode *t = check_expr(args->node, ctx);
        if (!is_error_type(t)) {
            if (!can_implicitly_convert(t, get_type_int())) {
                sema_error_type(call_node->loc, "Gray() argument must be Int", "Int", get_type_name(t));
            } else if (!types_match(t, get_type_int())) {
                args->node = ast_create_cast(get_type_int(), args->node, args->node->loc);
            }
        }
        return get_type_pixel();
    }

    // 17. RGB: (Int, Int, Int) -> Pixel
    if (kind == CALL_RGB) {
        if (num_args != 3) {
            sema_error(call_node->loc, "RGB() expects exactly 3 arguments (Int, Int, Int)");
            return get_type_pixel();
        }
        AstNodeList *curr = args;
        while (curr != NULL) {
            AstNode *t = check_expr(curr->node, ctx);
            if (!is_error_type(t)) {
                if (!can_implicitly_convert(t, get_type_int())) {
                    sema_error_type(call_node->loc, "RGB() arguments must be Int", "Int", get_type_name(t));
                } else if (!types_match(t, get_type_int())) {
                    curr->node = ast_create_cast(get_type_int(), curr->node, curr->node->loc);
                }
            }
            curr = curr->next;
        }
        return get_type_pixel();
    }

    // 18. GrayF: (Float) -> Pixel
    if (kind == CALL_GRAY_F) {
        if (num_args != 1) {
            sema_error(call_node->loc, "GrayF() expects exactly 1 argument (Float)");
            return get_type_pixel();
        }
        AstNode *t = check_expr(args->node, ctx);
        if (!is_error_type(t)) {
            if (!can_implicitly_convert(t, get_type_float())) {
                sema_error_type(call_node->loc, "GrayF() argument must be Float", "Float", get_type_name(t));
            } else if (!types_match(t, get_type_float())) {
                args->node = ast_create_cast(get_type_float(), args->node, args->node->loc);
            }
        }
        return get_type_pixel();
    }

    // 19. RGBF: (Float, Float, Float) -> Pixel
    if (kind == CALL_RGB_F) {
        if (num_args != 3) {
            sema_error(call_node->loc, "RGBF() expects exactly 3 arguments (Float, Float, Float)");
            return get_type_pixel();
        }
        AstNodeList *curr = args;
        while (curr != NULL) {
            AstNode *t = check_expr(curr->node, ctx);
            if (!is_error_type(t)) {
                if (!can_implicitly_convert(t, get_type_float())) {
                    sema_error_type(call_node->loc, "RGBF() arguments must be Float", "Float", get_type_name(t));
                } else if (!types_match(t, get_type_float())) {
                    curr->node = ast_create_cast(get_type_float(), curr->node, curr->node->loc);
                }
            }
            curr = curr->next;
        }
        return get_type_pixel();
    }

    return get_type_image();
}


// Check Kernel([[...]]) constructor
AstNode *check_kernel_constructor(AstNode *kernel_node, ExprCheckerFunc check_expr, SemaContext *ctx) {
    if (!kernel_node || kernel_node->kind != AST_KERNEL_CONSTRUCTOR) {
        return get_type_error();
    }

    AstNode *matrix = kernel_node->as.kernel_constructor.matrix;
    if (!matrix || matrix->kind != AST_ARRAY) {
        sema_error(kernel_node->loc, "Kernel constructor requires a 2D array matrix [[...]]");
        return get_type_error();
    }

    AstNodeList *rows = matrix->as.array.elements;
    if (!rows) {
        sema_error(kernel_node->loc, "Kernel matrix cannot be empty");
        return get_type_error();
    }

    int expected_cols = -1;
    int row_idx = 0;

    while (rows != NULL) {
        AstNode *row_node = rows->node;
        if (!row_node || row_node->kind != AST_ARRAY) {
            sema_error(row_node ? row_node->loc : kernel_node->loc, 
                       "Kernel matrix must be a 2D array of rows [[...], [...]]");
            return get_type_error();
        }

        AstNodeList *cols = row_node->as.array.elements;
        int current_cols = count_args(cols);

        if (expected_cols == -1) {
            expected_cols = current_cols;
        } else if (current_cols != expected_cols) {
            sema_error(row_node->loc, 
                       "Kernel matrix must be rectangular (row has different length)");
            return get_type_error();
        }

        // Verify each element in the row is a numeric constant
        while (cols != NULL) {
            AstNode *elem = cols->node;
            AstNode *elem_type = check_expr(elem, ctx);
            if (!is_error_type(elem_type) && !is_numeric(elem_type)) {
                sema_error_type(elem->loc, "Kernel coefficients must be numeric (Int or Float)",
                                "Float", get_type_name(elem_type));
            } else {
                bool is_constant_lit = (elem->kind == AST_LITERAL_INT || elem->kind == AST_LITERAL_FLOAT);
                if (!is_constant_lit && elem->kind == AST_UNARY_EXPR &&
                    elem->as.unary_expr.op == UNOP_NEG) {
                    AstNode *opnd = elem->as.unary_expr.operand;
                    if (opnd && (opnd->kind == AST_LITERAL_INT || opnd->kind == AST_LITERAL_FLOAT)) {
                        is_constant_lit = true;
                    }
                }
                if (!is_constant_lit) {
                    sema_error(elem->loc, "Kernel coefficients must be compile-time numeric constants");
                }
            }
            cols = cols->next;
        }

        row_idx++;
        rows = rows->next;
    }

    if (row_idx % 2 == 0 || expected_cols % 2 == 0) {
        sema_error(kernel_node->loc, "Kernel dimensions must be odd numbers (e.g. 3x3, 5x5)");
    }

    return get_type_kernel();
}