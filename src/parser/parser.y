%{
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>

extern int yylex(void);
extern void yyerror(const char *s);

int syntax_error_count = 0;
#define MAX_SYNTAX_ERRORS 20
%}

%locations
%define parse.error verbose

%union {
    int int_val;
    double float_val;
    char *str_val;
    int bool_val;
}

%token <str_val> IDENTIFIER STRING_LITERAL
%token <int_val> INT_CONSTANT
%token <float_val> FLOAT_CONSTANT
%token <bool_val> TRUE FALSE

%token FUNC RETURN IF ELSE FOR WHILE BREAK CONTINUE
%token IMAGE_TYPE PIXEL_TYPE KERNEL_TYPE INT_TYPE FLOAT_TYPE BOOL_TYPE STRING_TYPE VOID ARRAY

%token LOAD SAVE CROP REGION RESIZE ROTATE FLIP GRAYSCALE BLUR GAUSSIAN_BLUR
%token SHARPEN MEDIAN_FILTER SOBEL PREWITT LAPLACIAN THRESHOLD CONVOLVE CLAMP MAP

%token HORIZONTAL_DIR VERTICAL_DIR X_DIR Y_DIR BOTH_DIR
%token EDGE ZERO REFLECT

%token PLUS MINUS MUL DIV MOD ASSIGN
%token LT GT LE GE EQ NE
%token AND OR NOT ARROW

%token LPAREN RPAREN LBRACE RBRACE LBRACKET RBRACKET COMMA SEMICOLON

// Operator precedence and associativity
%left OR
%left AND
%left EQ NE
%left LT LE GT GE
%left PLUS MINUS
%left MUL DIV MOD
%precedence NOT UMINUS

%start program

%%

// Grammar

program : func_decl_list
        ;

func_decl_list : func_decl
               | func_decl_list func_decl
               ;

func_decl : FUNC IDENTIFIER LPAREN param_list RPAREN ARROW type block_stmt
          | error block_stmt
            {
                yyerrok;
                if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
                    YYABORT;
                }
            }
          ;

param_list : param_list_nonempty
           | %empty
           ;

param_list_nonempty : param
                    | param_list_nonempty COMMA param
                    ;

param : type IDENTIFIER
      ;


type : IMAGE_TYPE
     | PIXEL_TYPE
     | KERNEL_TYPE
     | INT_TYPE
     | FLOAT_TYPE
     | BOOL_TYPE
     | STRING_TYPE
     | VOID
     | ARRAY LT type GT
     ;


stmt_list : stmt_list stmt
          | %empty
          ;

stmt : var_decl_stmt
     | assign_stmt
     | expr_stmt
     | if_stmt
     | for_stmt
     | while_stmt
     | return_stmt
     | break_stmt
     | continue_stmt
     | block_stmt
     | error SEMICOLON
       {
           yyerrok;
           if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
               YYABORT;
           }
       }
     ;

block_stmt : LBRACE stmt_list RBRACE
           | LBRACE stmt_list error RBRACE
             {
                 yyerrok;
                 if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
                     YYABORT;
                 }
             }
           ;

var_decl_stmt : type IDENTIFIER ASSIGN expr SEMICOLON
              | type IDENTIFIER SEMICOLON
              ;

assign_stmt : lvalue ASSIGN expr SEMICOLON
            ;

expr_stmt : expr SEMICOLON
          ;

if_stmt : IF LPAREN expr RPAREN block_stmt
        | IF LPAREN expr RPAREN block_stmt ELSE block_stmt
        | IF LPAREN expr RPAREN block_stmt ELSE if_stmt
        ;

for_stmt : FOR LPAREN for_init SEMICOLON expr SEMICOLON for_update RPAREN block_stmt
         ;

for_init : for_var_decl
         | lvalue ASSIGN expr
         | %empty 
         ;

for_var_decl : type IDENTIFIER ASSIGN expr
             | type IDENTIFIER
             ;

for_update : lvalue ASSIGN expr
           | expr
           | %empty
           ;

while_stmt : WHILE LPAREN expr RPAREN block_stmt
           ;

return_stmt : RETURN expr SEMICOLON
            | RETURN SEMICOLON
            ;

break_stmt : BREAK SEMICOLON
           ;

continue_stmt : CONTINUE SEMICOLON
              ;


expr : expr OR expr
     | expr AND expr
     | expr EQ expr
     | expr NE expr
     | expr LT expr
     | expr LE expr
     | expr GT expr
     | expr GE expr
     | expr PLUS expr
     | expr MINUS expr
     | expr MUL expr
     | expr DIV expr
     | expr MOD expr
     | NOT expr
     | MINUS expr %prec UMINUS
     | primary_expr
     ;

primary_expr : lvalue
             | call_expr
             | INT_CONSTANT
             | FLOAT_CONSTANT
             | STRING_LITERAL
             | TRUE
             | FALSE
             | LPAREN expr RPAREN
             | array_literal
             | HORIZONTAL_DIR
             | VERTICAL_DIR
             | X_DIR
             | Y_DIR
             | BOTH_DIR
             | EDGE
             | ZERO
             | REFLECT
             ;

lvalue : IDENTIFIER
       | lvalue LBRACKET expr RBRACKET
       ;

call_expr : IDENTIFIER LPAREN arg_list RPAREN
          | operation_name LPAREN arg_list RPAREN
          ;

array_literal : LBRACKET array_elements_opt RBRACKET
              ;

array_elements_opt : array_elements
                   | %empty 
                   ;

array_elements : expr
               | array_elements COMMA expr
               ;

operation_name : LOAD
             | SAVE
             | CROP
             | REGION
             | RESIZE
             | ROTATE
             | FLIP
             | GRAYSCALE
             | BLUR
             | GAUSSIAN_BLUR
             | SHARPEN
             | MEDIAN_FILTER
             | SOBEL
             | PREWITT
             | LAPLACIAN
             | THRESHOLD
             | CONVOLVE
             | CLAMP
             | MAP
             ;

arg_list : arg_list_nonempty
         | %empty
         ;

arg_list_nonempty : expr
                  | arg_list_nonempty COMMA expr
                  ;

%%

// Error handling

void yyerror(const char *s) {
    syntax_error_count++;
    fprintf(stderr, "Syntax error at line %d, column %d: %s\n", yylloc.first_line, yylloc.first_column, s);
    if (syntax_error_count >= MAX_SYNTAX_ERRORS) {
        fprintf(stderr, "Error limit reached (%d syntax errors). Aborting parse.\n", MAX_SYNTAX_ERRORS);
    }
}
