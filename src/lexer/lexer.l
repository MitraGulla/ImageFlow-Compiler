%{
    #include <ctype.h>
    #include <errno.h>
    #include <limits.h>
    #include <stdarg.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include "token.h"

    int current_line=1;
    int current_column=1;
    int token_line;
    int token_column;

    void update_position(void);
    void invalid_token(const char *text, int line, int column);
%}

DIGIT       [0-9]
LETTER      [a-zA-Z_]
ID          {LETTER}({LETTER}|{DIGIT})*
INTEGER     {DIGIT}+
FLOAT       {DIGIT}+"."{DIGIT}+
STRING      \"([^\"\\]|\\.)*\"
BOOLEAN     true|false











































{BOOLEAN}  {update_position(); return (strcmp(yytext,"true")==0)?TRUE:FALSE;}
{FLOAT}    {update_position(); return FLOAT_CONSTANT;}
{INTEGER}  {update_position(); return INT_CONSTANT;}
\"([^\"\\\n]|\\.)* {update_position(); invalid_token(yytext, token_line, token_column);}
{STRING}   {update_position(); return STRING_LITERAL;}
{ID}       {update_position(); return IDENTIFIER;}






















[ \t\n\r]+  {update_position();}
"//".*      {update_position();}
"("   {update_position(); return LPAREN;}
")"   {update_position(); return RPAREN;}
"{"   {update_position(); return LBRACE;}
"}"   {update_position(); return RBRACE;}
"["   {update_position(); return LBRACKET;}
"]"   {update_position(); return RBRACKET;}
","   {update_position(); return COMMA;}
";"   {update_position(); return SEMICOLON;}
.     {update_position(); invalid_token(yytext,token_line,token_column);}

%%

void update_position(void){
    int i;
    token_line=current_line;
    token_column=current_column;

    for (i=0;i<yyleng;i++){
        if(yytext[i]=='\n'){
            current_line++;
            current_column=1;
        }
        else{
            current_column++;
        }
    }
}

void invalid_token(const char *text, int line, int column){
    fprintf(stderr,"Invalid token '%s' at line %d, column %d\n",text,line,column);
}

int yywrap(void){
    return 1;
}