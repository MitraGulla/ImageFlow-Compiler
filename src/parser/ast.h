#ifndef AST_H
#define AST_H

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>

extern int syntax_error_count;
extern int lexical_error_count;
    // source location Information
    typedef struct SourceLoc
{
    int first_line;
    int first_column;
    int last_line;
    int last_column;
} SourceLoc;

#define YYLTYPE SourceLoc
#define YYLTYPE_IS_DECLARED 1
#define YYLTYPE_IS_TRIVIAL 1

// Forward declarations
typedef struct AstNode AstNode;
typedef struct AstNodeList AstNodeList;

// Generic linked list for AST nodes
struct AstNodeList {
    AstNode *node;
    AstNodeList *next;
};

// AST Node Kinds
typedef enum {
    // Program & Declarations
    AST_PROGRAM,
    AST_FUNCTION_DECL,
    AST_PARAM,
    AST_TYPE,

    // Statements
    AST_BLOCK,
    AST_VAR_DECL,
    AST_ASSIGN,
    AST_EXPR_STMT,
    AST_IF,
    AST_FOR,
    AST_WHILE,
    AST_RETURN,
    AST_BREAK,
    AST_CONTINUE,

    // Expressions & Literals
    AST_LVALUE_ID,
    AST_INDEX,
    AST_CALL,
    AST_BINARY_EXPR,
    AST_UNARY_EXPR,
    AST_LITERAL_INT,
    AST_LITERAL_FLOAT,
    AST_LITERAL_STRING,
    AST_LITERAL_BOOL,
    AST_ARRAY,
    AST_KERNEL_CONSTRUCTOR,
    AST_DIRECTION,
    AST_BOUNDARY,
    AST_CAST
} AstNodeKind;

// Types
typedef enum {
    TYPE_IMAGE,
    TYPE_PIXEL,
    TYPE_KERNEL,
    TYPE_INT,
    TYPE_FLOAT,
    TYPE_BOOL,
    TYPE_STRING,
    TYPE_VOID,
    TYPE_ARRAY
} TypeKind;

// Assignment Operators
typedef enum {
    ASSIGN_PLAIN,
    ASSIGN_ADD,
    ASSIGN_SUB,
    ASSIGN_MUL,
    ASSIGN_DIV,
    ASSIGN_MOD,
    ASSIGN_AND,
    ASSIGN_OR,
    ASSIGN_XOR
} AssignOp;

// Binary Operators
typedef enum {
    BINOP_ADD,
    BINOP_SUB,
    BINOP_MUL,
    BINOP_DIV,
    BINOP_MOD,
    BINOP_EQ,
    BINOP_NE,
    BINOP_LT,
    BINOP_LE,
    BINOP_GT,
    BINOP_GE,
    BINOP_AND,
    BINOP_OR,
    BINOP_BIT_AND,
    BINOP_BIT_OR,
    BINOP_BIT_XOR
} BinaryOp;

// Unary Operators
typedef enum {
    UNOP_NEG,
    UNOP_NOT,
    UNOP_PRE_INC,
    UNOP_PRE_DEC,
    UNOP_POST_INC,
    UNOP_POST_DEC
} UnaryOp;

// Direction Constants
typedef enum {
    DIR_HORIZONTAL,
    DIR_VERTICAL,
    DIR_X,
    DIR_Y,
    DIR_BOTH
} DirectionConst;

// Boundary Modes
typedef enum {
    BOUNDARY_EDGE,
    BOUNDARY_ZERO,
    BOUNDARY_REFLECT
} BoundaryMode;

// Builtin Operation Kinds
typedef enum {
    CALL_CUSTOM,
    CALL_LOAD,
    CALL_SAVE,
    CALL_CROP,
    CALL_REGION,
    CALL_RESIZE,
    CALL_ROTATE,
    CALL_FLIP,
    CALL_GRAYSCALE,
    CALL_BLUR,
    CALL_GAUSSIAN_BLUR,
    CALL_SHARPEN,
    CALL_MEDIAN_FILTER,
    CALL_SOBEL,
    CALL_PREWITT,
    CALL_LAPLACIAN,
    CALL_THRESHOLD,
    CALL_CONVOLVE,
    CALL_CLAMP,
    CALL_MAP,
    CALL_GRAY,
    CALL_RGB,
    CALL_GRAY_F,
    CALL_RGB_F
} CallKind;

// Specific AST Node Payload Structures

typedef struct {
    AstNodeList *declarations;
} AstProgram;

typedef struct {
    char *name;
    AstNodeList *params;
    AstNode *return_type;
    AstNode *body;
} AstFunctionDecl;

typedef struct {
    AstNode *type;
    char *name;
} AstParam;

typedef struct {
    TypeKind kind;
    AstNode *element_type;
    int array_size;
} AstType;

typedef struct {
    AstNodeList *stmts;
} AstBlock;

typedef struct {
    AstNode *type;
    char *name;
    AstNode *init_expr;
} AstVarDecl;

typedef struct {
    AssignOp op;
    AstNode *target;
    AstNode *value;
} AstAssign;

typedef struct {
    AstNode *expr;
} AstExprStmt;

typedef struct {
    AstNode *cond;
    AstNode *then_block;
    AstNode *else_block;
} AstIf;

typedef struct {
    AstNode *init;
    AstNode *cond;
    AstNode *update;
    AstNode *body;
} AstFor;

typedef struct {
    AstNode *cond;
    AstNode *body;
} AstWhile;

typedef struct {
    AstNode *expr;
} AstReturn;

typedef struct {
    char *name;
} AstLValueId;

typedef struct {
    AstNode *base;
    AstNode *index;
} AstIndex;

typedef struct {
    CallKind kind;
    char *name;
    AstNodeList *args;
} AstCall;

typedef struct {
    BinaryOp op;
    AstNode *left;
    AstNode *right;
} AstBinaryExpr;

typedef struct {
    UnaryOp op;
    AstNode *operand;
} AstUnaryExpr;

typedef struct { int64_t value; } AstLiteralInt;
typedef struct { double value; } AstLiteralFloat;
typedef struct { char *value; } AstLiteralString;
typedef struct { bool value; } AstLiteralBool;

typedef struct {
    AstNodeList *elements;
    int size;
} AstArray;

typedef struct {
    AstNode *matrix;
} AstKernelConstructor;

typedef struct {
    DirectionConst direction;
} AstDirection;

typedef struct {
    BoundaryMode mode;
} AstBoundary;

typedef struct {
    AstNode *target_type;
    AstNode *operand;
} AstCast;

// Main AST Node Structure
struct AstNode {
    AstNodeKind kind;
    SourceLoc loc;
    union {
        AstProgram program;
        AstFunctionDecl function_decl;
        AstParam param;
        AstType type;
        AstBlock block;
        AstVarDecl var_decl;
        AstAssign assign;
        AstExprStmt expr_stmt;
        AstIf if_stmt;
        AstFor for_stmt;
        AstWhile while_stmt;
        AstReturn return_stmt;
        AstLValueId lvalue_id;
        AstIndex index;
        AstCall call;
        AstBinaryExpr binary_expr;
        AstUnaryExpr unary_expr;
        AstLiteralInt literal_int;
        AstLiteralFloat literal_float;
        AstLiteralString literal_string;
        AstLiteralBool literal_bool;
        AstArray array;
        AstKernelConstructor kernel_constructor;
        AstDirection direction;
        AstBoundary boundary;
        AstCast cast;
    } as;
};

extern AstNode *imageflow_ast_root;

// Helper functions
AstNodeList *ast_node_list_create(AstNode *node);
AstNodeList *ast_node_list_append(AstNodeList *list, AstNode *node);
int ast_node_list_length(const AstNodeList *list);
void ast_node_list_free(AstNodeList *list);

AstNode *ast_create_program(AstNodeList *declarations, SourceLoc loc);
AstNode *ast_create_function_decl(char *name, AstNodeList *params, AstNode *return_type, AstNode *body, SourceLoc loc);
AstNode *ast_create_param(AstNode *type, char *name, SourceLoc loc);
AstNode *ast_create_primitive_type(TypeKind kind, SourceLoc loc);
AstNode *ast_create_array_type(AstNode *element_type, SourceLoc loc);

AstNode *ast_create_block(AstNodeList *stmts, SourceLoc loc);
AstNode *ast_create_var_decl(AstNode *type, char *name, AstNode *init_expr, SourceLoc loc);
AstNode *ast_create_assign(AstNode *target, AstNode *value, SourceLoc loc);
AstNode *ast_create_assign_op(AssignOp op, AstNode *target, AstNode *value, SourceLoc loc);
AstNode *ast_create_expr_stmt(AstNode *expr, SourceLoc loc);
AstNode *ast_create_if(AstNode *cond, AstNode *then_block, AstNode *else_block, SourceLoc loc);
AstNode *ast_create_for(AstNode *init, AstNode *cond, AstNode *update, AstNode *body, SourceLoc loc);
AstNode *ast_create_while(AstNode *cond, AstNode *body, SourceLoc loc);
AstNode *ast_create_return(AstNode *expr, SourceLoc loc);
AstNode *ast_create_break(SourceLoc loc);
AstNode *ast_create_continue(SourceLoc loc);

AstNode *ast_create_lvalue_id(char *name, SourceLoc loc);
AstNode *ast_create_index(AstNode *base, AstNode *index, SourceLoc loc);
AstNode *ast_create_call_custom(char *name, AstNodeList *args, SourceLoc loc);
AstNode *ast_create_call_builtin(CallKind kind, AstNodeList *args, SourceLoc loc);
AstNode *ast_create_binary_expr(BinaryOp op, AstNode *left, AstNode *right, SourceLoc loc);
AstNode *ast_create_unary_expr(UnaryOp op, AstNode *operand, SourceLoc loc);
AstNode *ast_create_literal_int(int64_t value, SourceLoc loc);
AstNode *ast_create_literal_float(double value, SourceLoc loc);
AstNode *ast_create_literal_string(char *value, SourceLoc loc);
AstNode *ast_create_literal_bool(bool value, SourceLoc loc);
AstNode *ast_create_array(AstNodeList *elements, SourceLoc loc);
AstNode *ast_create_kernel_constructor(AstNode *matrix, SourceLoc loc);
AstNode *ast_create_direction(DirectionConst direction, SourceLoc loc);
AstNode *ast_create_boundary(BoundaryMode mode, SourceLoc loc);
AstNode *ast_create_cast(AstNode *target_type, AstNode *operand, SourceLoc loc);


void ast_free(AstNode *node);
void ast_print(const AstNode *node, int indent);

const char *ast_type_kind_to_string(TypeKind kind);
const char *ast_assign_op_to_string(AssignOp op);
const char *ast_binary_op_to_string(BinaryOp op);
const char *ast_unary_op_to_string(UnaryOp op);
const char *ast_direction_to_string(DirectionConst dir);
const char *ast_boundary_to_string(BoundaryMode mode);
const char *ast_call_kind_to_string(CallKind kind);


extern int syntax_error_count;
extern int lexical_error_count;
void lexer_reset(void);
#endif