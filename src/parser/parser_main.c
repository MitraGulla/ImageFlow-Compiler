#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#define DUP dup
#define DUP2 dup2
#define CLOSE close
#define FILENO fileno
#include "ast.h"

// External declarations from lexer and parser
extern int yyparse(void);
extern FILE *yyin;
extern FILE *tokens_out;
extern FILE *parsed_out;
extern int syntax_error_count;
extern int lexical_error_count;
extern void lexer_reset(void);

int main(int argc, char *argv[])
{
    if (argc < 4)
    {
        printf("Usage: %s <input_file> <tokens_out> <parser_out>\n", argv[0]);
        return 1;
    }

    yyin = fopen(argv[1], "r");
    if (yyin == NULL)
    {
        printf("Error opening input file: %s\n", argv[1]);
        return 1;
    }

    tokens_out = fopen(argv[2], "w");
    if (tokens_out == NULL)
    {
        printf("Error opening tokens output file: %s\n", argv[2]);
        fclose(yyin);
        return 1;
    }

    parsed_out = fopen(argv[3], "w");
    if (parsed_out == NULL)
    {
        printf("Error opening parser output file: %s\n", argv[3]);
        fclose(yyin);
        fclose(tokens_out);
        tokens_out = NULL;
        return 1;
    }

    // Reset state before parsing
    imageflow_ast_root = NULL;
    syntax_error_count = 0;
    lexer_reset();

    // Single-pass parsing
    int parse_result = yyparse();
    fclose(yyin);
    yyin = NULL;

    int exit_code = 0;
    if (parse_result == 0 && syntax_error_count == 0 && lexical_error_count == 0 && imageflow_ast_root != NULL)
    {
        printf("Parsing successful!\n");
        fprintf(parsed_out, "Parsing successful!\n");

        fflush(parsed_out);
        fflush(stdout);
        int stdout_fd = DUP(FILENO(stdout));
        if (stdout_fd >= 0 && DUP2(FILENO(parsed_out), FILENO(stdout)) >= 0)
        {
            printf("\nAbstract Syntax Tree:\n");
            fflush(stdout);
            ast_print(imageflow_ast_root, 0);
            fflush(stdout);
            DUP2(stdout_fd, FILENO(stdout));
        }
        else
        {
            fprintf(stderr, "Unable to redirect AST output to parser output file.\n");
            if (stdout_fd >= 0)
                DUP2(stdout_fd, FILENO(stdout));
        }
        if (stdout_fd >= 0)
            CLOSE(stdout_fd);

        ast_free(imageflow_ast_root);
        imageflow_ast_root = NULL;
        exit_code = 0;
    }
    else
    {
        printf("Parsing failed.\n");
        fprintf(parsed_out, "Parsing failed.\n");

        if (imageflow_ast_root)
        {
            ast_free(imageflow_ast_root);
            imageflow_ast_root = NULL;
        }
        exit_code = 1;
    }

    fclose(tokens_out);
    tokens_out = NULL;
    fclose(parsed_out);
    parsed_out = NULL;

    
    return exit_code;
}
