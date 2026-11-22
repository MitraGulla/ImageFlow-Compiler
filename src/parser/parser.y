%{
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include "ast.h"

extern int yylex(void);
extern void yyerror(const char *s);
FILE* tokens_out;
FILE* parsed_out;

int syntax_error_count = 0;
#define MAX_SYNTAX_ERRORS 20

static SourceLoc make_loc(YYLTYPE loc) {
    SourceLoc sloc;
    sloc.first_line = loc.first_line;
    sloc.first_column = loc.first_column;
    sloc.last_line = loc.last_line;
    sloc.last_column = loc.last_column;
    return sloc;
}
%}

%locations
%define parse.error verbose

%code requires {
#include "ast.h"
}

%union {
    int64_t int_val;
    double float_val;
    char *str_val;
    int bool_val;
    CallKind call_kind;

    AstNode *node;
    AstNodeList *node_list;
}

%token <str_val> IDENTIFIER STRING_LITERAL

%destructor { free($$); } <str_val>
%destructor { ast_free($$); } <node>
%destructor { ast_node_list_free($$); } <node_list>

%token <int_val> INT_CONSTANT
%token <float_val> FLOAT_CONSTANT
%token <bool_val> TRUE FALSE

%token FUNC RETURN IF ELSE FOR WHILE BREAK CONTINUE
%token IMAGE_TYPE PIXEL_TYPE KERNEL_TYPE INT_TYPE FLOAT_TYPE BOOL_TYPE STRING_TYPE VOID ARRAY

%token LOAD SAVE CROP REGION RESIZE ROTATE FLIP GRAYSCALE BLUR GAUSSIAN_BLUR
%token SHARPEN MEDIAN_FILTER SOBEL PREWITT LAPLACIAN THRESHOLD CONVOLVE CLAMP MAP
%token GRAY "Gray" RGB "RGB" GRAY_F "GrayF" RGB_F "RGBF"

%token HORIZONTAL_DIR VERTICAL_DIR X_DIR Y_DIR BOTH_DIR
%token EDGE ZERO REFLECT

%token LPAREN "(" RPAREN ")"
%token LBRACE "{" RBRACE "}"
%token LBRACKET "[" RBRACKET "]"
%token COMMA "," SEMICOLON ";"

%token PLUS "+" MINUS "-" MUL "*" DIV "/" MOD "%"
%token ASSIGN "="
%token ADD_ASSIGN "+=" SUB_ASSIGN "-=" MUL_ASSIGN "*=" DIV_ASSIGN "/=" MOD_ASSIGN "%="
%token AND_ASSIGN "&=" OR_ASSIGN "|=" XOR_ASSIGN "^="
%token PLUS_PLUS "++" MINUS_MINUS "--"
%token BIT_AND "&" BIT_OR "|" BIT_XOR "^"
%token LT "<" GT ">" LE "<=" GE ">=" EQ "==" NE "!="
%token AND "&&" OR "||" NOT "!"
%token ARROW "->"

%type <node> program global_decl func_decl param type stmt block_stmt var_decl_stmt assign_stmt expr_stmt if_stmt for_stmt for_init for_var_decl for_update while_stmt return_stmt break_stmt continue_stmt expr primary_expr lvalue call_expr array_literal
%type <node_list> global_decl_list param_list param_list_nonempty stmt_list array_elements_opt array_elements arg_list arg_list_nonempty
%type <call_kind> operation_name

// Operator precedence and associativity
%left OR
%left AND
%left BIT_OR
%left BIT_XOR
%left BIT_AND
%left EQ NE
%nonassoc LT LE GT GE
%left PLUS MINUS
%left MUL DIV MOD
%precedence NOT UMINUS PREFIX
%precedence PLUS_PLUS MINUS_MINUS

%start program

%%

// Grammar
program: global_decl_list { imageflow_ast_root = ast_create_program($1, make_loc(@$));
                            $$ = NULL;}
        ;
            
global_decl: func_decl { $$ = $1; }
            | var_decl_stmt { $$ = $1;}
            ;
            
global_decl_list: global_decl { $$ = ast_node_list_create($1); }
                | global_decl_list global_decl { $$ = ast_node_list_append($1, $2); }
                ;

func_decl : FUNC IDENTIFIER LPAREN param_list RPAREN ARROW type block_stmt {
              $$ = ast_create_function_decl($2, $4, $7, $8, make_loc(@$));
          }
          | FUNC IDENTIFIER LPAREN error RPAREN ARROW type block_stmt {
                yyerrok;
                free($2);
                ast_free($7);
                ast_free($8);
                $$ = NULL; 
            }
          | error block_stmt {
                yyerrok;
                ast_free($2);
                if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
                    fprintf(stderr, "Error limit reached (%d syntax errors) \n", MAX_SYNTAX_ERRORS);
                    YYABORT;
                }
                $$ = NULL;
            }
          ;

param_list : param_list_nonempty { $$ = $1; }
           | %empty { $$ = NULL; }
           ;

param_list_nonempty : param { $$ = ast_node_list_create($1); }
                    | param_list_nonempty COMMA param { $$ = ast_node_list_append($1, $3); }
                    ;

param : type IDENTIFIER { $$ = ast_create_param($1, $2, make_loc(@$)); }
      ;


type : IMAGE_TYPE { $$ = ast_create_primitive_type(TYPE_IMAGE, make_loc(@$)); }
     | PIXEL_TYPE { $$ = ast_create_primitive_type(TYPE_PIXEL, make_loc(@$)); }
     | KERNEL_TYPE { $$ = ast_create_primitive_type(TYPE_KERNEL, make_loc(@$)); }
     | INT_TYPE { $$ = ast_create_primitive_type(TYPE_INT, make_loc(@$)); }
     | FLOAT_TYPE { $$ = ast_create_primitive_type(TYPE_FLOAT, make_loc(@$)); }
     | BOOL_TYPE {  $$ = ast_create_primitive_type(TYPE_BOOL, make_loc(@$)); }
     | STRING_TYPE { $$ = ast_create_primitive_type(TYPE_STRING, make_loc(@$)); }
     | VOID { $$ = ast_create_primitive_type(TYPE_VOID, make_loc(@$)); }
     | ARRAY LT type GT { $$ = ast_create_array_type($3, make_loc(@$)); }
     ;


stmt_list : stmt_list stmt { $$ = ast_node_list_append($1, $2); }
          | %empty { $$ = NULL; }
          ;

stmt : var_decl_stmt { $$ = $1; }
     | assign_stmt { $$ = $1; }
     | expr_stmt{ $$ = $1;}
     | if_stmt{ $$ = $1; }
     | for_stmt{ $$ = $1; }
     | while_stmt{ $$ = $1; }
     | return_stmt{ $$ = $1; }
     | break_stmt{ $$ = $1; }
     | continue_stmt{ $$ = $1; }
     | block_stmt{ $$ = $1; }
     | error SEMICOLON {
           yyerrok;
           if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
               fprintf(stderr, "Error limit reached (%d syntax errors) \n", MAX_SYNTAX_ERRORS);
               YYABORT;
           }
           $$ = NULL;
       }
     ;

block_stmt : LBRACE stmt_list RBRACE{ $$ = ast_create_block($2, make_loc(@$)); }
           | LBRACE stmt_list error RBRACE {
                 yyerrok;
                 if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
                     fprintf(stderr, "Error limit reached (%d syntax errors) \n", MAX_SYNTAX_ERRORS);
                     YYABORT;
                 }
                 $$ = ast_create_block($2, make_loc(@$));
             }
           ;

var_decl_stmt : type IDENTIFIER ASSIGN expr SEMICOLON {
                  $$ = ast_create_var_decl($1, $2, $4, make_loc(@$));
              }
              | type IDENTIFIER SEMICOLON {
                  $$ = ast_create_var_decl($1, $2, NULL, make_loc(@$));
              }
              ;

assign_stmt : lvalue ASSIGN expr SEMICOLON { $$ = ast_create_assign($1, $3, make_loc(@$)); }
            | lvalue ADD_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_ADD, $1, $3, make_loc(@$)); }
            | lvalue SUB_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_SUB, $1, $3, make_loc(@$)); }
            | lvalue MUL_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_MUL, $1, $3, make_loc(@$)); }
            | lvalue DIV_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_DIV, $1, $3, make_loc(@$)); }
            | lvalue MOD_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_MOD, $1, $3, make_loc(@$)); }
            | lvalue AND_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_AND, $1, $3, make_loc(@$)); }
            | lvalue OR_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_OR, $1, $3, make_loc(@$)); }
            | lvalue XOR_ASSIGN expr SEMICOLON { $$ = ast_create_assign_op(ASSIGN_XOR, $1, $3, make_loc(@$)); }
            ;

expr_stmt : expr SEMICOLON { $$ = ast_create_expr_stmt($1, make_loc(@$)); }
          ;

if_stmt : IF LPAREN expr RPAREN block_stmt { $$ = ast_create_if($3, $5, NULL, make_loc(@$)); }
        | IF LPAREN expr RPAREN block_stmt ELSE block_stmt { $$ = ast_create_if($3, $5, $7, make_loc(@$)); }
        | IF LPAREN expr RPAREN block_stmt ELSE if_stmt { $$ = ast_create_if($3, $5, $7, make_loc(@$)); }
        | IF LPAREN error RPAREN block_stmt {
            yyerrok;
            ast_free($5);
            $$ = NULL;
        }
        ;

for_stmt : FOR LPAREN for_init SEMICOLON expr SEMICOLON for_update RPAREN block_stmt {
             $$ = ast_create_for($3, $5, $7, $9, make_loc(@$));
         }
         | FOR LPAREN for_init SEMICOLON SEMICOLON for_update RPAREN block_stmt {
             $$ = ast_create_for($3, ast_create_literal_bool(1, make_loc(@$)), $6, $8, make_loc(@$));
         }
         | FOR LPAREN error RPAREN block_stmt {
            yyerrok;
            ast_free($5);
            $$ = NULL;
        }
         ;

for_init : for_var_decl { $$ = $1; }
         | lvalue ASSIGN expr { $$ = ast_create_assign($1, $3, make_loc(@$)); }
         | lvalue ADD_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_ADD, $1, $3, make_loc(@$)); }
         | lvalue SUB_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_SUB, $1, $3, make_loc(@$)); }
         | lvalue MUL_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_MUL, $1, $3, make_loc(@$)); }
         | lvalue DIV_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_DIV, $1, $3, make_loc(@$)); }
         | lvalue MOD_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_MOD, $1, $3, make_loc(@$)); }
         | lvalue AND_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_AND, $1, $3, make_loc(@$)); }
         | lvalue OR_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_OR, $1, $3, make_loc(@$)); }
         | lvalue XOR_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_XOR, $1, $3, make_loc(@$)); }
         | expr { $$ = ast_create_expr_stmt($1, make_loc(@$)); }
         | %empty { $$ = NULL; }
         ;

for_var_decl : type IDENTIFIER ASSIGN expr {
                 $$ = ast_create_var_decl($1, $2, $4, make_loc(@$));
             }
             | type IDENTIFIER {
                 $$ = ast_create_var_decl($1, $2, NULL, make_loc(@$));
             }
             ;

for_update : lvalue ASSIGN expr { $$ = ast_create_assign($1, $3, make_loc(@$)); }
           | lvalue ADD_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_ADD, $1, $3, make_loc(@$)); }
           | lvalue SUB_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_SUB, $1, $3, make_loc(@$)); }
           | lvalue MUL_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_MUL, $1, $3, make_loc(@$)); }
           | lvalue DIV_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_DIV, $1, $3, make_loc(@$)); }
           | lvalue MOD_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_MOD, $1, $3, make_loc(@$)); }
           | lvalue AND_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_AND, $1, $3, make_loc(@$)); }
           | lvalue OR_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_OR, $1, $3, make_loc(@$)); }
           | lvalue XOR_ASSIGN expr { $$ = ast_create_assign_op(ASSIGN_XOR, $1, $3, make_loc(@$)); }
           | expr { $$ = $1; }
           | %empty { $$ = NULL; }
           ;

while_stmt : WHILE LPAREN expr RPAREN block_stmt { $$ = ast_create_while($3, $5, make_loc(@$)); }
            | WHILE LPAREN error RPAREN block_stmt {
                yyerrok;
                ast_free($5);
                $$ = NULL;
            }
           ;

return_stmt : RETURN expr SEMICOLON { $$ = ast_create_return($2, make_loc(@$)); }
            | RETURN SEMICOLON { $$ = ast_create_return(NULL, make_loc(@$)); }
            ;

break_stmt : BREAK SEMICOLON { $$ = ast_create_break(make_loc(@$)); }
           ;

continue_stmt : CONTINUE SEMICOLON { $$ = ast_create_continue(make_loc(@$)); }
              ;


expr : expr OR expr { $$ = ast_create_binary_expr(BINOP_OR, $1, $3, make_loc(@$)); }
     | expr AND expr { $$ = ast_create_binary_expr(BINOP_AND, $1, $3, make_loc(@$)); }
     | expr BIT_OR expr { $$ = ast_create_binary_expr(BINOP_BIT_OR, $1, $3, make_loc(@$)); }
     | expr BIT_XOR expr { $$ = ast_create_binary_expr(BINOP_BIT_XOR, $1, $3, make_loc(@$)); }
     | expr BIT_AND expr { $$ = ast_create_binary_expr(BINOP_BIT_AND, $1, $3, make_loc(@$)); }
     | expr EQ expr { $$ = ast_create_binary_expr(BINOP_EQ, $1, $3, make_loc(@$)); }
     | expr NE expr { $$ = ast_create_binary_expr(BINOP_NE, $1, $3, make_loc(@$)); }
     | expr LT expr { $$ = ast_create_binary_expr(BINOP_LT, $1, $3, make_loc(@$)); }
     | expr LE expr { $$ = ast_create_binary_expr(BINOP_LE, $1, $3, make_loc(@$)); }
     | expr GT expr { $$ = ast_create_binary_expr(BINOP_GT, $1, $3, make_loc(@$)); }
     | expr GE expr { $$ = ast_create_binary_expr(BINOP_GE, $1, $3, make_loc(@$)); }
     | expr PLUS expr { $$ = ast_create_binary_expr(BINOP_ADD, $1, $3, make_loc(@$)); }
     | expr MINUS expr { $$ = ast_create_binary_expr(BINOP_SUB, $1, $3, make_loc(@$)); }
     | expr MUL expr { $$ = ast_create_binary_expr(BINOP_MUL, $1, $3, make_loc(@$)); }
     | expr DIV expr { $$ = ast_create_binary_expr(BINOP_DIV, $1, $3, make_loc(@$)); }
     | expr MOD expr { $$ = ast_create_binary_expr(BINOP_MOD, $1, $3, make_loc(@$)); }
     | NOT expr { $$ = ast_create_unary_expr(UNOP_NOT, $2, make_loc(@$)); }
     | MINUS expr %prec UMINUS { $$ = ast_create_unary_expr(UNOP_NEG, $2, make_loc(@$));}
     | LPAREN type RPAREN expr %prec UMINUS { $$ = ast_create_cast($2, $4, make_loc(@$)); }
     | PLUS_PLUS expr %prec PREFIX { $$ = ast_create_unary_expr(UNOP_PRE_INC, $2, make_loc(@$)); }
     | MINUS_MINUS expr %prec PREFIX { $$ = ast_create_unary_expr(UNOP_PRE_DEC, $2, make_loc(@$)); }
     | expr PLUS_PLUS { $$ = ast_create_unary_expr(UNOP_POST_INC, $1, make_loc(@$)); }
     | expr MINUS_MINUS { $$ = ast_create_unary_expr(UNOP_POST_DEC, $1, make_loc(@$)); }
     | primary_expr { $$ = $1; }
     ;

primary_expr : lvalue { $$ = $1; }
             | call_expr { $$ = $1; }
             | INT_CONSTANT { $$ = ast_create_literal_int($1, make_loc(@$)); }
             | FLOAT_CONSTANT { $$ = ast_create_literal_float($1, make_loc(@$)); }
             | STRING_LITERAL { $$ = ast_create_literal_string($1, make_loc(@$)); }
             | TRUE { $$ = ast_create_literal_bool(true, make_loc(@$)); }
             | FALSE { $$ = ast_create_literal_bool(false, make_loc(@$)); }
             | LPAREN expr RPAREN { $$ = $2; }
             | array_literal { $$ = $1; }
             | HORIZONTAL_DIR { $$ = ast_create_direction(DIR_HORIZONTAL, make_loc(@$)); }
             | VERTICAL_DIR { $$ = ast_create_direction(DIR_VERTICAL, make_loc(@$)); }
             | X_DIR { $$ = ast_create_direction(DIR_X, make_loc(@$)); }
             | Y_DIR { $$ = ast_create_direction(DIR_Y, make_loc(@$)); }
             | BOTH_DIR { $$ = ast_create_direction(DIR_BOTH, make_loc(@$)); }
             | EDGE { $$ = ast_create_boundary(BOUNDARY_EDGE, make_loc(@$)); }
             | ZERO { $$ = ast_create_boundary(BOUNDARY_ZERO, make_loc(@$)); }
             | REFLECT { $$ = ast_create_boundary(BOUNDARY_REFLECT, make_loc(@$)); }
             ;

lvalue : IDENTIFIER {
           $$ = ast_create_lvalue_id($1, make_loc(@$));
       }
       | lvalue LBRACKET expr RBRACKET {
           $$ = ast_create_index($1, $3, make_loc(@$));
       }
       ;

call_expr : IDENTIFIER LPAREN arg_list RPAREN {
              if (strcmp($1, "kernel") == 0) {
                  if ($3 != NULL && $3->next == NULL && $3->node->kind == AST_ARRAY) {
                      AstNode *matrix = $3->node;
                      free($3);
                      free($1);
                      $$ = ast_create_kernel_constructor(matrix, make_loc(@$));
                  } else {
                      yyerror("malformed kernel constructor: expected array argument");
                      ast_node_list_free($3);
                      free($1);
                      YYERROR;
                  }
              } else {
                  $$ = ast_create_call_custom($1, $3, make_loc(@$));
              }
          }
          | operation_name LPAREN arg_list RPAREN {
              $$ = ast_create_call_builtin($1, $3, make_loc(@$));
          }
          ;

array_literal : LBRACKET array_elements_opt RBRACKET { $$ = ast_create_array($2, make_loc(@$)); }
              ;

array_elements_opt : array_elements { $$ = $1; }
                   | %empty  { $$ = NULL; }
                   ;

array_elements : expr { $$ = ast_node_list_create($1); }
               | array_elements COMMA expr { $$ = ast_node_list_append($1, $3); }
               ;

operation_name : LOAD { $$ = CALL_LOAD; }
             | SAVE { $$ = CALL_SAVE; }
             | CROP { $$ = CALL_CROP; }
             | REGION { $$ = CALL_REGION; }
             | RESIZE { $$ = CALL_RESIZE; }
             | ROTATE { $$ = CALL_ROTATE; }
             | FLIP { $$ = CALL_FLIP; }
             | GRAYSCALE { $$ = CALL_GRAYSCALE; }
             | BLUR { $$ = CALL_BLUR; }
             | GAUSSIAN_BLUR { $$ = CALL_GAUSSIAN_BLUR; }
             | SHARPEN { $$ = CALL_SHARPEN; }
             | MEDIAN_FILTER { $$ = CALL_MEDIAN_FILTER; }
             | SOBEL { $$ = CALL_SOBEL; }
             | PREWITT { $$ = CALL_PREWITT; }
             | LAPLACIAN { $$ = CALL_LAPLACIAN; }
             | THRESHOLD { $$ = CALL_THRESHOLD; }
             | CONVOLVE { $$ = CALL_CONVOLVE; }
             | CLAMP { $$ = CALL_CLAMP; }
             | MAP { $$ = CALL_MAP; }
             | GRAY { $$ = CALL_GRAY; }
             | RGB { $$ = CALL_RGB; }
             | GRAY_F { $$ = CALL_GRAY_F; }
             | RGB_F { $$ = CALL_RGB_F; }
             ;

arg_list : arg_list_nonempty { $$ = $1; }
         | %empty { $$ = NULL; }
         ;

arg_list_nonempty : expr { $$ = ast_node_list_create($1);}
                  | arg_list_nonempty COMMA expr { $$ = ast_node_list_append($1, $3); }
                  ;

%%

// Error handling
void yyerror(const char *s){
    if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
        return;
    }
    syntax_error_count++;
    fprintf(stderr, "Syntax error at line %d, column %d: %s\n", yylloc.first_line, yylloc.first_column, s);
}
