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

void ast_node_list_free(AstNodeList *list) {
    while (list) {
        AstNodeList *next = list->next;
        ast_free(list->node);
        free(list);
        list = next;
    }
}

// Constructors
AstNode *ast_create_program(AstNodeList *functions, SourceLoc loc) {
    AstNode *node = allocate_node(AST_PROGRAM, loc);
    node->as.program.functions = functions;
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
    AstNode *node = allocate_node(AST_ASSIGN, loc);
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

AstNode *ast_create_literal_int(int value, SourceLoc loc) {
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

// Recursive Destructor
void ast_free(AstNode *node) {
    if (!node) return;
    switch (node->kind) {
        case AST_PROGRAM:
            ast_node_list_free(node->as.program.functions);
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
    }
    free(node);
}

