#include "sema_builtins.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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


// Check Built-in Operation Calls
AstNode *check_builtin_call(AstNode *call_node, ExprCheckerFunc check_expr, void *ctx) {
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
        return get_type_image();
    }

    // 4. resize: (Image, Int, Int) -> Image
    if (kind == CALL_RESIZE) {
        if (num_args != 3) {
            sema_error(call_node->loc, "resize() expects 3 arguments (Image, Int width, Int height)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        AstNode *t3 = check_expr(get_arg(args, 2), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) sema_error_type(call_node->loc, "width must be Int", "Int", get_type_name(t2));
        if (!is_error_type(t3) && !is_int(t3)) sema_error_type(call_node->loc, "height must be Int", "Int", get_type_name(t3));
        return get_type_image();
    }

    // 5. rotate: (Image, Int) -> Image
    if (kind == CALL_ROTATE) {
        if (num_args != 2) {
            sema_error(call_node->loc, "rotate() expects 2 arguments (Image, Int angle)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) sema_error_type(call_node->loc, "angle must be Int", "Int", get_type_name(t2));
        return get_type_image();
    }

    // 6. flip, sobel, prewitt: (Image, Direction) -> Image
    if (kind == CALL_FLIP || kind == CALL_SOBEL || kind == CALL_PREWITT) {
        if (num_args != 2) {
            sema_error_name(call_node->loc, "expects 2 arguments (Image, Direction)", op_name);
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_direction(t2)) sema_error_type(call_node->loc, "2nd argument must be Direction", "Direction", get_type_name(t2));
        return get_type_image();
    }

    // 7. grayscale: (Image) -> Image
    if (kind == CALL_GRAYSCALE) {
        if (num_args != 1) {
            sema_error(call_node->loc, "grayscale() expects exactly 1 argument (Image)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "grayscale() argument must be Image", "Image", get_type_name(t1));
        return get_type_image();
    }

    // 8. blur, median_filter, laplacian, threshold: (Image, Int) -> Image
    if (kind == CALL_BLUR || kind == CALL_MEDIAN_FILTER || 
        kind == CALL_LAPLACIAN || kind == CALL_THRESHOLD) {
        if (num_args != 2) {
            sema_error_name(call_node->loc, "expects 2 arguments (Image, Int)", op_name);
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) sema_error_type(call_node->loc, "2nd argument must be Int", "Int", get_type_name(t2));
        return get_type_image();
    }

    // 9. gaussian_blur: (Image, Int k, Float sigma) -> Image
    if (kind == CALL_GAUSSIAN_BLUR) {
        if (num_args != 3) {
            sema_error(call_node->loc, "gaussian_blur() expects 3 arguments (Image, Int k, Float sigma)");
            return get_type_image();
        }
        AstNode *t1 = check_expr(get_arg(args, 0), ctx);
        AstNode *t2 = check_expr(get_arg(args, 1), ctx);
        AstNode *t3 = check_expr(get_arg(args, 2), ctx);
        if (!is_error_type(t1) && !is_image(t1)) sema_error_type(call_node->loc, "1st argument must be Image", "Image", get_type_name(t1));
        if (!is_error_type(t2) && !is_int(t2)) sema_error_type(call_node->loc, "k must be Int", "Int", get_type_name(t2));
        if (!is_error_type(t3) && !is_float(t3)) sema_error_type(call_node->loc, "sigma must be Float", "Float", get_type_name(t3));
        return get_type_image();
    }
    

    return get_type_image();
}
