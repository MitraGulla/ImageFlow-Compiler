%{
    #include <ctype.h>
    #include <errno.h>
    #include <limits.h>
    #include <stdarg.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    #include "parser.tab.h"
    extern FILE* tokens_out;
    int current_line=1;
    int current_column=1;
    int token_line=1;
    int token_column=1;
    int lexical_error_count=0;

    void update_position(void);
    void invalid_token(const char *text, int line, int column);
    void lexer_reset(void);
    static const char *token_name(int token)
{
    switch (token)
    {
    case IDENTIFIER:
        return "IDENTIFIER";
    case INT_CONSTANT:
        return "INT_CONSTANT";
    case FLOAT_CONSTANT:
        return "FLOAT_CONSTANT";
    case STRING_LITERAL:
        return "STRING_LITERAL";

    case FUNC:
        return "FUNC";
    case RETURN:
        return "RETURN";
    case IF:
        return "IF";
    case ELSE:
        return "ELSE";
    case FOR:
        return "FOR";
    case WHILE:
        return "WHILE";
    case BREAK:
        return "BREAK";
    case CONTINUE:
        return "CONTINUE";

    case IMAGE_TYPE:
        return "IMAGE_TYPE";
    case PIXEL_TYPE:
        return "PIXEL_TYPE";
    case KERNEL_TYPE:
        return "KERNEL_TYPE";
    case INT_TYPE:
        return "INT_TYPE";
    case FLOAT_TYPE:
        return "FLOAT_TYPE";
    case BOOL_TYPE:
        return "BOOL_TYPE";
    case STRING_TYPE:
        return "STRING_TYPE";
    case VOID:
        return "VOID";
    case ARRAY:
        return "ARRAY";

    case TRUE:
        return "TRUE";
    case FALSE:
        return "FALSE";

    case LOAD:
        return "LOAD";
    case SAVE:
        return "SAVE";
    case CROP:
        return "CROP";
    case REGION:
        return "REGION";
    case RESIZE:
        return "RESIZE";
    case ROTATE:
        return "ROTOKEN: IMAGE_TYPE            LEXEME: Image
TOKEN: PIXEL_TYPE            LEXEME: Pixel
TOKEN: KERNEL_TYPE           LEXEME: Kernel
TOKEN: INT_TYPE              LEXEME: Int
TOKEN: FLOAT_TYPE            LEXEME: Float
TOKEN: BOOL_TYPE             LEXEME: Bool
TOKEN: STRING_TYPE           LEXEME: String
TOKEN: VOID                  LEXEME: Void
TOKEN: ARRAY                 LEXEME: Array
TOKEN: FUNC                  LEXEME: func
TOKEN: RETURN                LEXEME: return
TOKEN: IF                    LEXEME: if
TOKEN: ELSE                  LEXEME: else
TOKEN: FOR                   LEXEME: for
TOKEN: WHILE                 LEXEME: while
TOKEN: BREAK                 LEXEME: break
TOKEN: CONTINUE              LEXEME: continue
TOKEN: TRUE                  LEXEME: true
TOKEN: FALSE                 LEXEME: false
TOKEN: LOAD                  LEXEME: load
TOKEN: SAVE                  LEXEME: save
TOKEN: CROP                  LEXEME: crop
TOKEN: REGION                LEXEME: region
TOKEN: RESIZE                LEXEME: resize
TOKEN: ROTATE                LEXEME: rotate
TOKEN: FLIP                  LEXEME: flip
TOKEN: GRAYSCALE             LEXEME: grayscale
TOKEN: BLUR                  LEXEME: blur
TOKEN: GAUSSIAN_BLUR         LEXEME: gaussian_blur
TOKEN: SHARPEN               LEXEME: sharpen
TOKEN: MEDIAN_FILTER         LEXEME: median_filter
TOKEN: SOBEL                 LEXEME: sobel
TOKEN: PREWITT               LEXEME: prewitt
TOKEN: LAPLACIAN             LEXEME: laplacian
TOKEN: THRESHOLD             LEXEME: threshold
TOKEN: CONVOLVE              LEXEME: convolve
TOKEN: CLAMP                 LEXEME: clamp
TOKEN: MAP                   LEXEME: map
TOKEN: HORIZONTAL_DIR        LEXEME: HORIZONTAL
TOKEN: VERTICAL_DIR          LEXEME: VERTICAL
TOKEN: X_DIR                 LEXEME: X
TOKEN: Y_DIR                 LEXEME: Y
TOKEN: BOTH_DIR              LEXEME: BOTH
TOKEN: EDGE                  LEXEME: EDGE
TOKEN: ZERO                  LEXEME: ZERO
TOKEN: REFLECT               LEXEME: REFLECT
TOKEN: IDENTIFIER            LEXEME: my_variable_123
TOKEN: INT_CONSTANT          LEXEME: 0
TOKEN: INT_CONSTANT          LEXEME: 12345
TOKEN: FLOAT_CONSTANT        LEXEME: 3.14159
TOKEN: FLOAT_CONSTANT        LEXEME: 0.0
TOKEN: STRING_LITERAL        LEXEME: "test string"
TOKEN: STRING_LITERAL        LEXEME: "escaped \"string\""
TOKEN: LE                    LEXEME: <=
TOKEN: GE                    LEXEME: >=
TOKEN: EQ                    LEXEME: ==
TOKEN: NE                    LEXEME: !=
TOKEN: AND                   LEXEME: &&
TOKEN: OR                    LEXEME: ||
TOKEN: ARROW                 LEXEME: ->
TOKEN: ASSIGN                LEXEME: =
TOKEN: PLUS                  LEXEME: +
TOKEN: MINUS                 LEXEME: -
TOKEN: MUL                   LEXEME: *
TOKEN: DIV                   LEXEME: /
TOKEN: MOD                   LEXEME: %
TOKEN: LT                    LEXEME: <
TOKEN: GT                    LEXEME: >
TOKEN: NOT                   LEXEME: !
TOKEN: LPAREN                LEXEME: (
TOKEN: RPAREN                LEXEME: )
TOKEN: LBRACE                LEXEME: {
TOKEN: RBRACE                LEXEME: }
TOKEN: LBRACKET              LEXEME: [
TOKEN: RBRACKET              LEXEME: ]
TOKEN: COMMA                 LEXEME: ,
TOKEN: SEMICOLON             LEXEME: ;
TATE";
    case FLIP:
        return "FLIP";
    case GRAYSCALE:
        return "GRAYSCALE";
    case BLUR:
        return "BLUR";
    case GAUSSIAN_BLUR:
        return "GAUSSIAN_BLUR";
    case SHARPEN:
        return "SHARPEN";
    case MEDIAN_FILTER:
        return "MEDIAN_FILTER";
    case SOBEL:
        return "SOBEL";
    case PREWITT:
        return "PREWITT";
    case LAPLACIAN:
        return "LAPLACIAN";
    case THRESHOLD:
        return "THRESHOLD";
    case CONVOLVE:
        return "CONVOLVE";
    case CLAMP:
        return "CLAMP";
    case MAP:
        return "MAP";
    


    case HORIZONTAL_DIR:
        return "HORIZONTAL_DIR";
    case VERTICAL_DIR:
        return "VERTICAL_DIR";
    case X_DIR:
        return "X_DIR";
    case Y_DIR:
        return "Y_DIR";
    case BOTH_DIR:
        return "BOTH_DIR";

    case EDGE:
        return "EDGE";

    case ZERO:
        return "ZERO";
    case REFLECT:
        return "REFLECT";

    case PLUS:
        return "PLUS";
    case MINUS:
        return "MINUS";
    case MUL:
        return "MUL";
    case DIV:
        return "DIV";
    case MOD:
        return "MOD";
    case ASSIGN:
        return "ASSIGN";

    case LT:
        return "LT";
    case GT:
        return "GT";
    case LE:
        return "LE";
    case GE:
        return "GE";
    case EQ:
        return "EQ";
    case NE:
        return "NE";

    case AND:
        return "AND";
    case OR:
        return "OR";
    case NOT:
        return "NOT";

    case ARROW:
        return "ARROW";

    case LPAREN:
        return "LPAREN";
    case RPAREN:
        return "RPAREN";
    case LBRACE:
        return "LBRACE";
    case RBRACE:
        return "RBRACE";
    case LBRACKET:
        return "LBRACKET";
    case RBRACKET:
        return "RBRACKET";

    case COMMA:
        return "COMMA";
    case SEMICOLON:
        return "SEMICOLON";

    default:
        return "UNKNOWN";
    }
}


    void  print_match(int token,const char* s){
        if (tokens_out != NULL) {
            fprintf(tokens_out, "TOKEN: %-20s  LEXEME: %s\n", token_name(token), s);
        }
    }
%}

DIGIT       [0-9]
LETTER      [a-zA-Z_]
ID          {LETTER}({LETTER}|{DIGIT})*
INTEGER     {DIGIT}+
FLOAT       {DIGIT}+"."{DIGIT}+
STRING      \"([^\"\\]|\\.)*\"
BOOLEAN     true|false


%%
"Image"     {update_position(); print_match(IMAGE_TYPE, yytext); return IMAGE_TYPE;}
"Pixel"     {update_position(); print_match(PIXEL_TYPE, yytext); return PIXEL_TYPE;}
"Kernel"    {update_position(); print_match(KERNEL_TYPE, yytext); return KERNEL_TYPE;}
"Int"       {update_position(); print_match(INT_TYPE, yytext); return INT_TYPE;}
"Float"     {update_position(); print_match(FLOAT_TYPE, yytext); return FLOAT_TYPE;}
"Bool"      {update_position(); print_match(BOOL_TYPE, yytext); return BOOL_TYPE;}
"String"    {update_position(); print_match(STRING_TYPE, yytext); return STRING_TYPE;}
"Void"      {update_position(); print_match(VOID, yytext); return VOID;}
"Array"     {update_position(); print_match(ARRAY, yytext); return ARRAY;}

"func"      {update_position(); print_match(FUNC, yytext); return FUNC;}
"return"    {update_position(); print_match(RETURN, yytext); return RETURN;}
"if"        {update_position(); print_match(IF, yytext); return IF;}
"else"      {update_position(); print_match(ELSE, yytext); return ELSE;}
"for"       {update_position(); print_match(FOR, yytext); return FOR;}
"while"     {update_position(); print_match(WHILE, yytext); return WHILE;}
"break"     {update_position(); print_match(BREAK, yytext); return BREAK;}
"continue"  {update_position(); print_match(CONTINUE, yytext); return CONTINUE;}

"load"              {update_position(); print_match(LOAD, yytext); return LOAD;}
"save"              {update_position(); print_match(SAVE, yytext); return SAVE;}
"crop"              {update_position(); print_match(CROP, yytext); return CROP;}
"region"            {update_position(); print_match(REGION, yytext); return REGION;}
"resize"            {update_position(); print_match(RESIZE, yytext); return RESIZE;}
"rotate"            {update_position(); print_match(ROTATE, yytext); return ROTATE;}
"flip"              {update_position(); print_match(FLIP, yytext); return FLIP;}
"grayscale"         {update_position(); print_match(GRAYSCALE, yytext); return GRAYSCALE;}
"blur"              {update_position(); print_match(BLUR, yytext); return BLUR;}
"gaussian_blur"     {update_position(); print_match(GAUSSIAN_BLUR, yytext); return GAUSSIAN_BLUR;}
"sharpen"           {update_position(); print_match(SHARPEN, yytext); return SHARPEN;}
"median_filter"     {update_position(); print_match(MEDIAN_FILTER, yytext); return MEDIAN_FILTER;}
"sobel"             {update_position(); print_match(SOBEL, yytext); return SOBEL;}
"prewitt"           {update_position(); print_match(PREWITT, yytext); return PREWITT;}
"laplacian"         {update_position(); print_match(LAPLACIAN, yytext); return LAPLACIAN;}
"threshold"         {update_position(); print_match(THRESHOLD, yytext); return THRESHOLD;}
"convolve"          {update_position(); print_match(CONVOLVE, yytext); return CONVOLVE;}
"clamp"             {update_position(); print_match(CLAMP, yytext); return CLAMP;}
"map"               {update_position(); print_match(MAP, yytext); return MAP;}


"HORIZONTAL"        {update_position(); print_match(HORIZONTAL_DIR, yytext); return HORIZONTAL_DIR;}
"VERTICAL"          {update_position(); print_match(VERTICAL_DIR, yytext); return VERTICAL_DIR;}
"X"                 {update_position(); print_match(X_DIR, yytext); return X_DIR;}
"Y"                 {update_position(); print_match(Y_DIR, yytext); return Y_DIR;}
"BOTH"              {update_position(); print_match(BOTH_DIR, yytext); return BOTH_DIR;}

"EDGE"              {update_position(); print_match(EDGE, yytext); return EDGE;}
"ZERO"              {update_position(); print_match(ZERO, yytext); return ZERO;}
"REFLECT"           {update_position(); print_match(REFLECT, yytext); return REFLECT;}


{BOOLEAN}  {
    update_position(); 
    int tok = (strcmp(yytext,"true")==0)?TRUE:FALSE;
    yylval.bool_val = (strcmp(yytext,"true")==0)?1:0;
    print_match(tok, yytext);
    return tok;
}
{FLOAT}    {
    update_position(); 
    yylval.float_val = atof(yytext);
    print_match(FLOAT_CONSTANT, yytext);
    return FLOAT_CONSTANT;
}
{INTEGER}  {
    update_position(); 
    yylval.int_val = atoi(yytext);
    print_match(INT_CONSTANT, yytext);
    return INT_CONSTANT;
}
\"([^\"\\\n]|\\.)* {update_position(); invalid_token(yytext, token_line, token_column);}
{STRING}   {
    update_position(); 
    yylval.str_val = strdup(yytext);
    print_match(STRING_LITERAL, yytext);
    return STRING_LITERAL;
}
{ID}       {
    update_position(); 
    yylval.str_val = strdup(yytext);
    print_match(IDENTIFIER, yytext);
    return IDENTIFIER;
}

"<="        {update_position(); print_match(LE, yytext); return LE;}
">="        {update_position(); print_match(GE, yytext); return GE;}
"=="        {update_position(); print_match(EQ, yytext); return EQ;}
"!="        {update_position(); print_match(NE, yytext); return NE;}
"&&"        {update_position(); print_match(AND, yytext); return AND;}
"||"        {update_position(); print_match(OR, yytext); return OR;}
"->"        {update_position(); print_match(ARROW, yytext); return ARROW;}

"="         {update_position(); print_match(ASSIGN, yytext); return ASSIGN;}
"+"         {update_position(); print_match(PLUS, yytext); return PLUS;}
"-"         {update_position(); print_match(MINUS, yytext); return MINUS;}
"*"         {update_position(); print_match(MUL, yytext); return MUL;}
"/"         {update_position(); print_match(DIV, yytext); return DIV;}
"%"         {update_position(); print_match(MOD, yytext); return MOD;}

"<"         {update_position(); print_match(LT, yytext); return LT;}
">"         {update_position(); print_match(GT, yytext); return GT;}
"!"         {update_position(); print_match(NOT, yytext); return NOT;}



[ \t\n\r]+  {update_position();}
"//".*      {update_position();}
"("   {update_position(); print_match(LPAREN, yytext); return LPAREN;}
")"   {update_position(); print_match(RPAREN, yytext); return RPAREN;}
"{"   {update_position(); print_match(LBRACE, yytext); return LBRACE;}
"}"   {update_position(); print_match(RBRACE, yytext); return RBRACE;}
"["   {update_position(); print_match(LBRACKET, yytext); return LBRACKET;}
"]"   {update_position(); print_match(RBRACKET, yytext); return RBRACKET;}
","   {update_position(); print_match(COMMA, yytext); return COMMA;}
";"   {update_position(); print_match(SEMICOLON, yytext); return SEMICOLON;}
.     {update_position(); invalid_token(yytext,token_line,token_column);}
<<EOF>> {
    yylloc.first_line = current_line;
    yylloc.first_column = current_column;
    yylloc.last_line = current_line;
    yylloc.last_column = current_column;
    return 0;
}

%%

void update_position(void){
    int i;
    token_line=current_line;
    token_column=current_column;

    yylloc.first_line = current_line;
    yylloc.first_column = current_column;
    yylloc.last_line = current_line;
    yylloc.last_column = current_column;

    for (i=0;i<yyleng;i++){
        yylloc.last_line = current_line;
        yylloc.last_column = current_column;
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
    lexical_error_count++;
    if (text[0] == '"') {
        fprintf(stderr, "Lexical error at line %d, column %d: unterminated string literal\n", line, column);
    } else {
        fprintf(stderr, "Lexical error at line %d, column %d: invalid character '%s'\n", line, column, text);
    }
}

void lexer_reset(void) {
    current_line = 1;
    current_column = 1;
    token_line = 1;
    token_column = 1;
    lexical_error_count = 0;
}

int yywrap(void){
    return 1;
}