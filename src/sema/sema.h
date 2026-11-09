#ifndef SEMA_H
#define SEMA_H

#include "../parser/ast.h"
#include "symbol_table.h"
#include "type_check.h"
#include "sema_error.h"
#include "sema_builtins.h"

// Context passed down during AST traversal
typedef struct SemaContext {
    SymbolTable *st;            // Active symbol table with scopes
    AstNode *current_func;      // Function currently being analyzed (for return checks)
    int loop_depth;             // Depth inside loops (0 = not in loop, 1+ = inside for/while)
    AstNode *current_var_decl;  // Variable currently being declared (to detect self-reference)
} SemaContext;

int sema_check_program(AstNode *root);

#endif // SEMA_H