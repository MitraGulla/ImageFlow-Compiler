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


%%
"Image"     {update_position(); return IMAGE_TYPE;}
"Pixel"     {update_position(); return PIXEL_TYPE;}
"Kernel"    {update_position(); return KERNEL_TYPE;}
"Int"       {update_position(); return INT_TYPE;}
"Float"     {update_position(); return FLOAT_TYPE;}
"Bool"      {update_position(); return BOOL_TYPE;}
"String"    {update_position(); return STRING_TYPE;}
"Void"      {update_position(); return VOID;}
"Array"     {update_position(); return ARRAY;}

"func"      {update_position(); return FUNC;}
"return"    {update_position(); return RETURN;}
"if"        {update_position(); return IF;}
"else"      {update_position(); return ELSE;}
"for"       {update_position(); return FOR;}
"while"     {update_position(); return WHILE;}
"break"     {update_position(); return BREAK;}
"continue"  {update_position(); return CONTINUE;}

"load"              {update_position(); return LOAD;}
"save"              {update_position(); return SAVE;}
"crop"              {update_position(); return CROP;}
"region"            {update_position(); return REGION;}
"resize"            {update_position(); return RESIZE;}
"rotate"            {update_position(); return ROTATE;}
"flip"              {update_position(); return FLIP;}
"grayscale"         {update_position(); return GRAYSCALE;}
"blur"              {update_position(); return BLUR;}
"gaussian_blur"     {update_position(); return GAUSSIAN_BLUR;}
"sharpen"           {update_position(); return SHARPEN;}
"median_filter"     {update_position(); return MEDIAN_FILTER;}
"sobel"             {update_position(); return SOBEL;}
"prewitt"           {update_position(); return PREWITT;}
"laplacian"         {update_position(); return LAPLACIAN;}
"threshold"         {update_position(); return THRESHOLD;}
"convolve"          {update_position(); return CONVOLVE;}
"clamp"             {update_position(); return CLAMP;}
"map"               {update_position(); return MAP;}


"HORIZONTAL"        {update_position(); return HORIZONTAL_DIR;}
"VERTICAL"          {update_position(); return VERTICAL_DIR;}
"X"                 {update_position(); return X_DIR;}
"Y"                 {update_position(); return Y_DIR;}
"BOTH"              {update_position(); return BOTH_DIR;}

"EDGE"              {update_position(); return EDGE;}
"ZERO"              {update_position(); return ZERO;}
"REFLECT"           {update_position(); return REFLECT;}


{BOOLEAN}  {update_position(); return (strcmp(yytext,"true")==0)?TRUE:FALSE;}
{FLOAT}    {update_position(); return FLOAT_CONSTANT;}
{INTEGER}  {update_position(); return INT_CONSTANT;}
\"([^\"\\\n]|\\.)* {update_position(); invalid_token(yytext, token_line, token_column);}
{STRING}   {update_position(); return STRING_LITERAL;}
{ID}       {update_position(); return IDENTIFIER;}

"<="        {update_position(); return LE;}
">="        {update_position(); return GE;}
"=="        {update_position(); return EQ;}
"!="        {update_position(); return NE;}
"&&"        {update_position(); return AND;}
"||"        {update_position(); return OR;}
"->"        {update_position(); return ARROW;}

"="         {update_position(); return ASSIGN;}
"+"         {update_position(); return PLUS;}
"-"         {update_position(); return MINUS;}
"*"         {update_position(); return MUL;}
"/"         {update_position(); return DIV;}
"%"         {update_position(); return MOD;}

"<"         {update_position(); return LT;}
">"         {update_position(); return GT;}
"!"         {update_position(); return NOT;}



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