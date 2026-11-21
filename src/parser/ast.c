#include "ast.h"
#include <string.h>

AstNode *imageflow_ast_root = NULL;

static AstNode *allocate_node(AstNodeKind kind, SourceLoc loc) {
    AstNode *node = (AstNode *)calloc(1, sizeof(AstNode));
    if (!node) {
        fprintf(stderr, "Fatal error: memory allocation failed for AstNode\n");
        exit(EXIT_FAILURE);
    }
    node->kind = kind;
    node->loc = loc;
    return node;
}

// Helper functions
AstNodeList *ast_node_list_create(AstNode *node) {
    if (!node) return NULL;
    AstNodeList *list = (AstNodeList *)malloc(sizeof(AstNodeList));
    if (!list) {
        fprintf(stderr, "Fatal error: memory allocation failed for AstNodeList\n");
        exit(EXIT_FAILURE);
    }
    list->node = node;
    list->next = NULL;
    return list;
}

AstNodeList *ast_node_list_append(AstNodeList *list, AstNode *node) {
    if (!node) return list;
    if (!list) return ast_node_list_create(node);
    AstNodeList *curr = list;
    while (curr->next) {
        curr = curr->next;
    }
    curr->next = ast_node_list_create(node);
    return list;
}

int ast_node_list_length(const AstNodeList *list) {
    int len = 0;
    while (list != NULL) {
        len++;
        list = list->next;
    }
    return len;
}

void ast_node_list_free(AstNodeList *list) {
    while (list) {
        AstNodeList *next = list->next;
        ast_free(list->node);
        free(list);
        list = next;
    }
}

// Constructors
AstNode *ast_create_program(AstNodeList *declarations, SourceLoc loc) {
    AstNode *node = allocate_node(AST_PROGRAM, loc);
    node->as.program.declarations = declarations;
    return node;
}

AstNode *ast_create_function_decl(char *name, AstNodeList *params, AstNode *return_type, AstNode *body, SourceLoc loc) {
    AstNode *node = allocate_node(AST_FUNCTION_DECL, loc);
    node->as.function_decl.name = name;
    node->as.function_decl.params = params;
    node->as.function_decl.return_type = return_type;
    node->as.function_decl.body = body;
    return node;
}

AstNode *ast_create_param(AstNode *type, char *name, SourceLoc loc) {
    AstNode *node = allocate_node(AST_PARAM, loc);
    node->as.param.type = type;
    node->as.param.name = name;
    return node;
}

AstNode *ast_create_primitive_type(TypeKind kind, SourceLoc loc) {
    AstNode *node = allocate_node(AST_TYPE, loc);
    node->as.type.kind = kind;
    node->as.type.element_type = NULL;
    return node;
}

AstNode *ast_create_array_type(AstNode *element_type, SourceLoc loc) {
    AstNode *node = allocate_node(AST_TYPE, loc);
    node->as.type.kind = TYPE_ARRAY;
    node->as.type.element_type = element_type;
    node->as.type.array_size = -1;
    return node;
}

AstNode *ast_create_block(AstNodeList *stmts, SourceLoc loc) {
    AstNode *node = allocate_node(AST_BLOCK, loc);
    node->as.block.stmts = stmts;
    return node;
}

AstNode *ast_create_var_decl(AstNode *type, char *name, AstNode *init_expr, SourceLoc loc) {
    AstNode *node = allocate_node(AST_VAR_DECL, loc);
    node->as.var_decl.type = type;
    node->as.var_decl.name = name;
    node->as.var_decl.init_expr = init_expr;
    return node;
}

AstNode *ast_create_assign(AstNode *target, AstNode *value, SourceLoc loc) {
    return ast_create_assign_op(ASSIGN_PLAIN, target, value, loc);
}

AstNode *ast_create_assign_op(AssignOp op, AstNode *target, AstNode *value, SourceLoc loc) {
    AstNode *node = allocate_node(AST_ASSIGN, loc);
    node->as.assign.op = op;
    node->as.assign.target = target;
    node->as.assign.value = value;
    return node;
}

AstNode *ast_create_expr_stmt(AstNode *expr, SourceLoc loc) {
    AstNode *node = allocate_node(AST_EXPR_STMT, loc);
    node->as.expr_stmt.expr = expr;
    return node;
}

AstNode *ast_create_if(AstNode *cond, AstNode *then_block, AstNode *else_block, SourceLoc loc) {
    AstNode *node = allocate_node(AST_IF, loc);
    node->as.if_stmt.cond = cond;
    node->as.if_stmt.then_block = then_block;
    node->as.if_stmt.else_block = else_block;
    return node;
}

AstNode *ast_create_for(AstNode *init, AstNode *cond, AstNode *update, AstNode *body, SourceLoc loc) {
    AstNode *node = allocate_node(AST_FOR, loc);
    node->as.for_stmt.init = init;
    node->as.for_stmt.cond = cond;
    node->as.for_stmt.update = update;
    node->as.for_stmt.body = body;
    return node;
}

AstNode *ast_create_while(AstNode *cond, AstNode *body, SourceLoc loc) {
    AstNode *node = allocate_node(AST_WHILE, loc);
    node->as.while_stmt.cond = cond;
    node->as.while_stmt.body = body;
    return node;
}

AstNode *ast_create_return(AstNode *expr, SourceLoc loc) {
    AstNode *node = allocate_node(AST_RETURN, loc);
    node->as.return_stmt.expr = expr;
    return node;
}

AstNode *ast_create_break(SourceLoc loc) {
    return allocate_node(AST_BREAK, loc);
}

AstNode *ast_create_continue(SourceLoc loc) {
    return allocate_node(AST_CONTINUE, loc);
}

AstNode *ast_create_lvalue_id(char *name, SourceLoc loc) {
    AstNode *node = allocate_node(AST_LVALUE_ID, loc);
    node->as.lvalue_id.name = name;
    return node;
}

AstNode *ast_create_index(AstNode *base, AstNode *index, SourceLoc loc) {
    AstNode *node = allocate_node(AST_INDEX, loc);
    node->as.index.base = base;
    node->as.index.index = index;
    return node;
}

AstNode *ast_create_call_custom(char *name, AstNodeList *args, SourceLoc loc) {
    AstNode *node = allocate_node(AST_CALL, loc);
    node->as.call.kind = CALL_CUSTOM;
    node->as.call.name = name;
    node->as.call.args = args;
    return node;
}

AstNode *ast_create_call_builtin(CallKind kind, AstNodeList *args, SourceLoc loc) {
    AstNode *node = allocate_node(AST_CALL, loc);
    node->as.call.kind = kind;
    node->as.call.name = NULL;
    node->as.call.args = args;
    return node;
}

AstNode *ast_create_binary_expr(BinaryOp op, AstNode *left, AstNode *right, SourceLoc loc) {
    AstNode *node = allocate_node(AST_BINARY_EXPR, loc);
    node->as.binary_expr.op = op;
    node->as.binary_expr.left = left;
    node->as.binary_expr.right = right;
    return node;
}

AstNode *ast_create_unary_expr(UnaryOp op, AstNode *operand, SourceLoc loc) {
    AstNode *node = allocate_node(AST_UNARY_EXPR, loc);
    node->as.unary_expr.op = op;
    node->as.unary_expr.operand = operand;
    return node;
}

AstNode *ast_create_literal_int(int64_t value, SourceLoc loc) {
    AstNode *node = allocate_node(AST_LITERAL_INT, loc);
    node->as.literal_int.value = value;
    return node;
}

AstNode *ast_create_literal_float(double value, SourceLoc loc) {
    AstNode *node = allocate_node(AST_LITERAL_FLOAT, loc);
    node->as.literal_float.value = value;
    return node;
}

AstNode *ast_create_literal_string(char *value, SourceLoc loc) {
    AstNode *node = allocate_node(AST_LITERAL_STRING, loc);
    node->as.literal_string.value = value;
    return node;
}

AstNode *ast_create_literal_bool(bool value, SourceLoc loc) {
    AstNode *node = allocate_node(AST_LITERAL_BOOL, loc);
    node->as.literal_bool.value = value;
    return node;
}

AstNode *ast_create_array(AstNodeList *elements, SourceLoc loc) {
    AstNode *node = allocate_node(AST_ARRAY, loc);
    node->as.array.elements = elements;
    node->as.array.size = ast_node_list_length(elements);
    return node;
}

AstNode *ast_create_kernel_constructor(AstNode *matrix, SourceLoc loc) {
    AstNode *node = allocate_node(AST_KERNEL_CONSTRUCTOR, loc);
    node->as.kernel_constructor.matrix = matrix;
    return node;
}

AstNode *ast_create_direction(DirectionConst direction, SourceLoc loc) {
    AstNode *node = allocate_node(AST_DIRECTION, loc);
    node->as.direction.direction = direction;
    return node;
}

AstNode *ast_create_boundary(BoundaryMode mode, SourceLoc loc) {
    AstNode *node = allocate_node(AST_BOUNDARY, loc);
    node->as.boundary.mode = mode;
    return node;
}

AstNode *ast_create_cast(AstNode *target_type, AstNode *operand, SourceLoc loc) {
    AstNode *node = allocate_node(AST_CAST, loc);
    node->as.cast.target_type = target_type;
    node->as.cast.operand = operand;
    return node;
}

// Recursive Destructor
void ast_free(AstNode *node) {
    if (!node) return;
    switch (node->kind) {
        case AST_PROGRAM:
            ast_node_list_free(node->as.program.declarations);
            break;
        case AST_FUNCTION_DECL:
            free(node->as.function_decl.name);
            ast_node_list_free(node->as.function_decl.params);
            ast_free(node->as.function_decl.return_type);
            ast_free(node->as.function_decl.body);
            break;
        case AST_PARAM:
            free(node->as.param.name);
            ast_free(node->as.param.type);
            break;
        case AST_TYPE:
            if (node->as.type.element_type) {
                ast_free(node->as.type.element_type);
            }
            break;
        case AST_BLOCK:
            ast_node_list_free(node->as.block.stmts);
            break;
        case AST_VAR_DECL:
            free(node->as.var_decl.name);
            ast_free(node->as.var_decl.type);
            ast_free(node->as.var_decl.init_expr);
            break;
        case AST_ASSIGN:
            ast_free(node->as.assign.target);
            ast_free(node->as.assign.value);
            break;
        case AST_EXPR_STMT:
            ast_free(node->as.expr_stmt.expr);
            break;
        case AST_IF:
            ast_free(node->as.if_stmt.cond);
            ast_free(node->as.if_stmt.then_block);
            ast_free(node->as.if_stmt.else_block);
            break;
        case AST_FOR:
            ast_free(node->as.for_stmt.init);
            ast_free(node->as.for_stmt.cond);
            ast_free(node->as.for_stmt.update);
            ast_free(node->as.for_stmt.body);
            break;
        case AST_WHILE:
            ast_free(node->as.while_stmt.cond);
            ast_free(node->as.while_stmt.body);
            break;
        case AST_RETURN:
            ast_free(node->as.return_stmt.expr);
            break;
        case AST_BREAK:
        case AST_CONTINUE:
            break;
        case AST_LVALUE_ID:
            free(node->as.lvalue_id.name);
            break;
        case AST_INDEX:
            ast_free(node->as.index.base);
            ast_free(node->as.index.index);
            break;
        case AST_CALL:
            if (node->as.call.name) {
                free(node->as.call.name);
            }
            ast_node_list_free(node->as.call.args);
            break;
        case AST_BINARY_EXPR:
            ast_free(node->as.binary_expr.left);
            ast_free(node->as.binary_expr.right);
            break;
        case AST_UNARY_EXPR:
            ast_free(node->as.unary_expr.operand);
            break;
        case AST_LITERAL_STRING:
            free(node->as.literal_string.value);
            break;
        case AST_LITERAL_INT:
        case AST_LITERAL_FLOAT:
        case AST_LITERAL_BOOL:
            break;
        case AST_ARRAY:
            ast_node_list_free(node->as.array.elements);
            break;
        case AST_KERNEL_CONSTRUCTOR:
            ast_free(node->as.kernel_constructor.matrix);
            break;
        case AST_DIRECTION:
        case AST_BOUNDARY:
            break;
        case AST_CAST:
            ast_free(node->as.cast.target_type);
            ast_free(node->as.cast.operand);
            break;
    }
    free(node);
}
// String representations
const char *ast_type_kind_to_string(TypeKind kind) {
    switch (kind) {
        case TYPE_IMAGE: return "Image";
        case TYPE_PIXEL: return "Pixel";
        case TYPE_KERNEL: return "Kernel";
        case TYPE_INT: return "Int";
        case TYPE_FLOAT: return "Float";
        case TYPE_BOOL: return "Bool";
        case TYPE_STRING: return "String";
        case TYPE_VOID: return "Void";
        case TYPE_ARRAY: return "Array";
        default: return "UnknownType";
    }
}

const char *ast_assign_op_to_string(AssignOp op) {
    switch (op) {
        case ASSIGN_PLAIN: return "=";
        case ASSIGN_ADD: return "+=";
        case ASSIGN_SUB: return "-=";
        case ASSIGN_MUL: return "*=";
        case ASSIGN_DIV: return "/=";
        case ASSIGN_MOD: return "%=";
        case ASSIGN_AND: return "&=";
        case ASSIGN_OR: return "|=";
        case ASSIGN_XOR: return "^=";
        default: return "UnknownAssignOp";
    }
}

const char *ast_binary_op_to_string(BinaryOp op) {
    switch (op) {
        case BINOP_ADD: return "+";
        case BINOP_SUB: return "-";
        case BINOP_MUL: return "*";
        case BINOP_DIV: return "/";
        case BINOP_MOD: return "%";
        case BINOP_EQ: return "==";
        case BINOP_NE: return "!=";
        case BINOP_LT: return "<";
        case BINOP_LE: return "<=";
        case BINOP_GT: return ">";
        case BINOP_GE: return ">=";
        case BINOP_AND: return "&&";
        case BINOP_OR: return "||";
        case BINOP_BIT_AND: return "&";
        case BINOP_BIT_OR: return "|";
        case BINOP_BIT_XOR: return "^";
        default: return "UnknownOp";
    }
}

const char *ast_unary_op_to_string(UnaryOp op) {
    switch (op) {
        case UNOP_NEG: return "-";
        case UNOP_NOT: return "!";
        case UNOP_PRE_INC: return "++ (pre)";
        case UNOP_PRE_DEC: return "-- (pre)";
        case UNOP_POST_INC: return "++ (post)";
        case UNOP_POST_DEC: return "-- (post)";
        default: return "UnknownUnaryOp";
    }
}

const char *ast_direction_to_string(DirectionConst dir) {
    switch (dir) {
        case DIR_HORIZONTAL: return "HORIZONTAL";
        case DIR_VERTICAL: return "VERTICAL";
        case DIR_X: return "X";
        case DIR_Y: return "Y";
        case DIR_BOTH: return "BOTH";
        default: return "UnknownDir";
    }
}

const char *ast_boundary_to_string(BoundaryMode mode) {
    switch (mode) {
        case BOUNDARY_EDGE: return "EDGE";
        case BOUNDARY_ZERO: return "ZERO";
        case BOUNDARY_REFLECT: return "REFLECT";
        default: return "UnknownBoundary";
    }
}

const char *ast_call_kind_to_string(CallKind kind) {
    switch (kind) {
        case CALL_CUSTOM: return "CustomFunction";
        case CALL_LOAD: return "load";
        case CALL_SAVE: return "save";
        case CALL_CROP: return "crop";
        case CALL_REGION: return "region";
        case CALL_RESIZE: return "resize";
        case CALL_ROTATE: return "rotate";
        case CALL_FLIP: return "flip";
        case CALL_GRAYSCALE: return "grayscale";
        case CALL_BLUR: return "blur";
        case CALL_GAUSSIAN_BLUR: return "gaussian_blur";
        case CALL_SHARPEN: return "sharpen";
        case CALL_MEDIAN_FILTER: return "median_filter";
        case CALL_SOBEL: return "sobel";
        case CALL_PREWITT: return "prewitt";
        case CALL_LAPLACIAN: return "laplacian";
        case CALL_THRESHOLD: return "threshold";
        case CALL_CONVOLVE: return "convolve";
        case CALL_CLAMP: return "clamp";
        case CALL_MAP: return "map";
        case CALL_GRAY: return "Gray";
        case CALL_RGB: return "RGB";
        case CALL_GRAY_F: return "GrayF";
        case CALL_RGB_F: return "RGBF";
        default: return "UnknownCallKind";
    }
}

// AST Printing
static void print_indent(int indent) {
    for (int i = 0; i < indent; i++) {
        printf("  ");
    }
}

void ast_print(const AstNode *node, int indent) {
    if (!node) {
        print_indent(indent);
        printf("<null>\n");
        return;
    }

    print_indent(indent);
    switch (node->kind) {
        case AST_PROGRAM: {
            printf("Program (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            for (AstNodeList *l = node->as.program.declarations; l; l = l->next) {
                ast_print(l->node, indent + 1);
            }
            break;
        }
        case AST_FUNCTION_DECL: {
            printf("FunctionDecl '%s' (line %d, col %d):\n", 
                   node->as.function_decl.name, node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("ReturnType:\n");
            ast_print(node->as.function_decl.return_type, indent + 2);
            print_indent(indent + 1);
            printf("Parameters:\n");
            if (!node->as.function_decl.params) {
                print_indent(indent + 2);
                printf("<none>\n");
            } else {
                for (AstNodeList *l = node->as.function_decl.params; l; l = l->next) {
                    ast_print(l->node, indent + 2);
                }
            }
            print_indent(indent + 1);
            printf("Body:\n");
            ast_print(node->as.function_decl.body, indent + 2);
            break;
        }
        case AST_PARAM: {
            printf("Param '%s':\n", node->as.param.name);
            ast_print(node->as.param.type, indent + 1);
            break;
        }
        case AST_TYPE: {
            if (node->as.type.kind == TYPE_ARRAY) {
                printf("Type: Array<\n");
                ast_print(node->as.type.element_type, indent + 1);
                print_indent(indent);
                printf(">\n");
            } else {
                printf("Type: %s\n", ast_type_kind_to_string(node->as.type.kind));
            }
            break;
        }
        case AST_BLOCK: {
            printf("Block (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            if (!node->as.block.stmts) {
                print_indent(indent + 1);
                printf("<empty>\n");
            } else {
                for (AstNodeList *l = node->as.block.stmts; l; l = l->next) {
                    ast_print(l->node, indent + 1);
                }
            }
            break;
        }
        case AST_VAR_DECL: {
            printf("VarDecl '%s' (line %d, col %d):\n", 
                   node->as.var_decl.name, node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("Type:\n");
            ast_print(node->as.var_decl.type, indent + 2);
            if (node->as.var_decl.init_expr) {
                print_indent(indent + 1);
                printf("Init:\n");
                ast_print(node->as.var_decl.init_expr, indent + 2);
            }
            break;
        }
        case AST_ASSIGN: {
            if (node->as.assign.op == ASSIGN_PLAIN) {
                printf("Assign (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            } else {
                printf("Assign '%s' (line %d, col %d):\n", 
                       ast_assign_op_to_string(node->as.assign.op),
                       node->loc.first_line, node->loc.first_column);
            }
            print_indent(indent + 1);
            printf("Target:\n");
            ast_print(node->as.assign.target, indent + 2);
            print_indent(indent + 1);
            printf("Value:\n");
            ast_print(node->as.assign.value, indent + 2);
            break;
        }
        case AST_EXPR_STMT: {
            printf("ExprStmt (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            ast_print(node->as.expr_stmt.expr, indent + 1);
            break;
        }
        case AST_IF: {
            printf("If (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("Condition:\n");
            ast_print(node->as.if_stmt.cond, indent + 2);
            print_indent(indent + 1);
            printf("Then:\n");
            ast_print(node->as.if_stmt.then_block, indent + 2);
            if (node->as.if_stmt.else_block) {
                print_indent(indent + 1);
                printf("Else:\n");
                ast_print(node->as.if_stmt.else_block, indent + 2);
            }
            break;
        }
        case AST_FOR: {
            printf("For (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("Init:\n");
            ast_print(node->as.for_stmt.init, indent + 2);
            print_indent(indent + 1);
            printf("Condition:\n");
            ast_print(node->as.for_stmt.cond, indent + 2);
            print_indent(indent + 1);
            printf("Update:\n");
            ast_print(node->as.for_stmt.update, indent + 2);
            print_indent(indent + 1);
            printf("Body:\n");
            ast_print(node->as.for_stmt.body, indent + 2);
            break;
        }
        case AST_WHILE: {
            printf("While (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("Condition:\n");
            ast_print(node->as.while_stmt.cond, indent + 2);
            print_indent(indent + 1);
            printf("Body:\n");
            ast_print(node->as.while_stmt.body, indent + 2);
            break;
        }
        case AST_RETURN: {
            printf("Return (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            if (node->as.return_stmt.expr) {
                ast_print(node->as.return_stmt.expr, indent + 1);
            } else {
                print_indent(indent + 1);
                printf("<void>\n");
            }
            break;
        }
        case AST_BREAK: {
            printf("Break (line %d, col %d)\n", node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_CONTINUE: {
            printf("Continue (line %d, col %d)\n", node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_LVALUE_ID: {
            printf("LValueId '%s' (line %d, col %d)\n", 
                   node->as.lvalue_id.name, node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_INDEX: {
            printf("Index (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("Base:\n");
            ast_print(node->as.index.base, indent + 2);
            print_indent(indent + 1);
            printf("Index:\n");
            ast_print(node->as.index.index, indent + 2);
            break;
        }
        case AST_CALL: {
            if (node->as.call.kind == CALL_CUSTOM) {
                printf("Call '%s' (line %d, col %d):\n", 
                       node->as.call.name, node->loc.first_line, node->loc.first_column);
            } else {
                printf("Call Builtin '%s' (line %d, col %d):\n", 
                       ast_call_kind_to_string(node->as.call.kind), node->loc.first_line, node->loc.first_column);
            }
            print_indent(indent + 1);
            printf("Arguments:\n");
            if (!node->as.call.args) {
                print_indent(indent + 2);
                printf("<none>\n");
            } else {
                for (AstNodeList *l = node->as.call.args; l; l = l->next) {
                    ast_print(l->node, indent + 2);
                }
            }
            break;
        }
        case AST_BINARY_EXPR: {
            printf("BinaryExpr '%s' (line %d, col %d):\n", 
                   ast_binary_op_to_string(node->as.binary_expr.op), node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("Left:\n");
            ast_print(node->as.binary_expr.left, indent + 2);
            print_indent(indent + 1);
            printf("Right:\n");
            ast_print(node->as.binary_expr.right, indent + 2);
            break;
        }
        case AST_UNARY_EXPR: {
            printf("UnaryExpr '%s' (line %d, col %d):\n", 
                   ast_unary_op_to_string(node->as.unary_expr.op), node->loc.first_line, node->loc.first_column);
            ast_print(node->as.unary_expr.operand, indent + 1);
            break;
        }
        case AST_LITERAL_INT: {
            printf("LiteralInt: %ld (line %d, col %d)\n", 
                   (long)node->as.literal_int.value, node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_LITERAL_FLOAT: {
            printf("LiteralFloat: %f (line %d, col %d)\n", 
                   node->as.literal_float.value, node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_LITERAL_STRING: {
            printf("LiteralString: \"%s\" (line %d, col %d)\n", 
                   node->as.literal_string.value, node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_LITERAL_BOOL: {
            printf("LiteralBool: %s (line %d, col %d)\n", 
                   node->as.literal_bool.value ? "true" : "false", node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_ARRAY: {
            printf("Array (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            if (!node->as.array.elements) {
                print_indent(indent + 1);
                printf("<empty>\n");
            } else {
                for (AstNodeList *l = node->as.array.elements; l; l = l->next) {
                    ast_print(l->node, indent + 1);
                }
            }
            break;
        }
        case AST_KERNEL_CONSTRUCTOR: {
            printf("KernelConstructor (line %d, col %d):\n", 
                   node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("Matrix:\n");
            ast_print(node->as.kernel_constructor.matrix, indent + 2);
            break;
        }
        case AST_DIRECTION: {
            printf("Direction: %s (line %d, col %d)\n", 
                   ast_direction_to_string(node->as.direction.direction), node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_BOUNDARY: {
            printf("Boundary: %s (line %d, col %d)\n", 
                   ast_boundary_to_string(node->as.boundary.mode), node->loc.first_line, node->loc.first_column);
            break;
        }
        case AST_CAST: {
            printf("Cast (line %d, col %d):\n", node->loc.first_line, node->loc.first_column);
            print_indent(indent + 1);
            printf("TargetType:\n");
            ast_print(node->as.cast.target_type, indent + 2);
            print_indent(indent + 1);
            printf("Operand:\n");
            ast_print(node->as.cast.operand, indent + 2);
            break;
        }
    }
}