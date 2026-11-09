#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define DUP dup
#define DUP2 dup2
#define CLOSE close
#define FILENO fileno

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/ToolOutputFile.h"

extern "C"
{
#include "parser/ast.h"
#include "sema/sema.h"
#include "sema/sema_error.h"

    // External declarations from lexer and parser
    extern int yyparse(void);
    extern FILE *yyin;
    extern FILE *tokens_out;
    extern FILE *parsed_out;
    extern int syntax_error_count;
    extern int lexical_error_count;
    extern void lexer_reset(void);
    extern AstNode *imageflow_ast_root;
}

#include "mlir/MLIRGen/MLIRGen.h"

int main(int argc, char *argv[])
{
    if (argc < 6 && argc != 3 && argc != 2)
    {
        printf("Usage: %s <input_file> <tokens_out> <parser_out> <sema_out> <mlir_out>\n", argv[0]);
        return 1;
    }

    const char *inputFile = argv[1];
    const char *tokensFile = (argc >= 6) ? argv[2] : nullptr;
    const char *parserFile = (argc >= 6) ? argv[3] : nullptr;
    const char *semaFile = (argc >= 6) ? argv[4] : nullptr;
    const char *mlirFile = (argc >= 6) ? argv[5] : ((argc >= 3) ? argv[2] : nullptr);

    yyin = fopen(inputFile, "r");
    if (yyin == NULL)
    {
        printf("Error opening input file: %s\n", inputFile);
        return 1;
    }

    if (tokensFile)
    {
        tokens_out = fopen(tokensFile, "w");
        if (tokens_out == NULL)
        {
            printf("Error opening tokens output file: %s\n", tokensFile);
            fclose(yyin);
            return 1;
        }
    }
    else
    {
        tokens_out = NULL;
    }

    if (parserFile)
    {
        parsed_out = fopen(parserFile, "w");
        if (parsed_out == NULL)
        {
            printf("Error opening parser output file: %s\n", parserFile);
            fclose(yyin);
            if (tokens_out)
            {
                fclose(tokens_out);
                tokens_out = NULL;
            }
            return 1;
        }
    }
    else
    {
        parsed_out = NULL;
    }

    FILE *sema_out = NULL;
    if (semaFile)
    {
        sema_out = fopen(semaFile, "w");
        if (sema_out == NULL)
        {
            printf("Error opening semantic output file: %s\n", semaFile);
            fclose(yyin);
            if (tokens_out)
            {
                fclose(tokens_out);
                tokens_out = NULL;
            }
            if (parsed_out)
            {
                fclose(parsed_out);
                parsed_out = NULL;
            }
            return 1;
        }
    }

    // Reset state before parsing
    imageflow_ast_root = NULL;
    syntax_error_count = 0;
    lexical_error_count = 0;
    lexer_reset();
    sema_error_reset();

    // Single-pass parsing
    int parse_result = yyparse();
    fclose(yyin);
    yyin = NULL;

    int exit_code = 0;

    if (parse_result == 0 && syntax_error_count == 0 && lexical_error_count == 0 && imageflow_ast_root != NULL)
    {

        if (parsed_out)
        {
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
        }

        // Run semantic analysis only after successful parsing
        int sema_result = sema_check_program(imageflow_ast_root);

        if (sema_result == 0 && sema_error_count == 0)
        {
            if (sema_out)
            {
                fprintf(sema_out, "Semantic analysis passed.\n");
                fflush(sema_out);
                fflush(stdout);

                int stdout_fd_sema = DUP(FILENO(stdout));

                if (stdout_fd_sema >= 0 && DUP2(FILENO(sema_out), FILENO(stdout)) >= 0)
                {
                    printf("\nAbstract Syntax Tree:\n");
                    fflush(stdout);
                    ast_print(imageflow_ast_root, 0);
                    fflush(stdout);
                    DUP2(stdout_fd_sema, FILENO(stdout));
                }
                else
                {
                    fprintf(stderr, "Unable to redirect AST output to semantic output file.\n");

                    if (stdout_fd_sema >= 0)
                        DUP2(stdout_fd_sema, FILENO(stdout));
                }

                if (stdout_fd_sema >= 0)
                    CLOSE(stdout_fd_sema);
            }

            // Run MLIR generation only after successful semantic analysis
            mlir::MLIRContext context;
            mlir::OwningOpRef<mlir::ModuleOp> module =
                mlir::imageflow::mlirGen(context, imageflow_ast_root, inputFile);

            if (module)
            {
                printf("Parsing, semantic analysis, and MLIR generation successful!\n");

                if (mlirFile)
                {
                    std::string errorMessage;
                    auto output = mlir::openOutputFile(mlirFile, &errorMessage);
                    if (!output)
                    {
                        llvm::errs() << "Error opening MLIR output file: " << errorMessage << "\n";
                        exit_code = 1;
                    }
                    else
                    {
                        module->print(output->os());
                        output->keep();
                        exit_code = 0;
                    }
                }
                else
                {
                    module->print(llvm::outs());
                    exit_code = 0;
                }
            }
            else
            {
                printf("MLIR generation failed.\n");
                exit_code = 1;
            }

            ast_free(imageflow_ast_root);
            imageflow_ast_root = NULL;
        }
        else
        {
            printf("Semantic analysis failed.\n");
            if (sema_out)
            {
                fprintf(sema_out, "Semantic analysis failed.\n");
            }
            if (imageflow_ast_root)
            {
                ast_free(imageflow_ast_root);
                imageflow_ast_root = NULL;
            }
            exit_code = 1;
        }
    }
    else
    {
        printf("Parsing failed.\n");
        if (parsed_out)
        {
            fprintf(parsed_out, "Parsing failed.\n");
        }
        if (sema_out)
        {
            fprintf(sema_out, "Semantic analysis not performed because parsing failed.\n");
        }

        if (imageflow_ast_root)
        {
            ast_free(imageflow_ast_root);
            imageflow_ast_root = NULL;
        }

        exit_code = 1;
    }

    if (tokens_out)
    {
        fclose(tokens_out);
        tokens_out = NULL;
    }

    if (parsed_out)
    {
        fclose(parsed_out);
        parsed_out = NULL;
    }

    if (sema_out)
    {
        fclose(sema_out);
        sema_out = NULL;
    }

    return exit_code;
}