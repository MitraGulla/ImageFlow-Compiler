#include <stdio.h>
#include "token.h"

extern int yylex(void);
extern FILE *yyin;
extern char *yytext;

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        printf("Usage:./lexer_driver input.txt output.txt\n");
        return 1;
    }

    yyin = fopen(argv[1], "r");
    if (yyin == NULL)
    {
        printf("Error in Opening File 1\n");
        return 1;
    }
    FILE *out = fopen(argv[2], "w");
    if (out == NULL)
    {
        printf("Error in Opening File 2\n");
        fclose(yyin);
        return 1;
    }
    TokenType token;

    while ((token = yylex()) != 0)
    {
        fprintf(out, "TOKEN: %-20s  LEXEME: %s\n", token_name(token), yytext);
    }
    fclose(yyin);
    fclose(out);

    return 0;
}