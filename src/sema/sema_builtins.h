#ifndef SEMA_BUILTINS_H
#define SEMA_BUILTINS_H

#include "../parser/ast.h"
#include "symbol_table.h"
#include "type_check.h"
#include "sema_error.h"


// Function pointer to expression checker to avoid circular dependency
typedef AstNode *(*ExprCheckerFunc)(AstNode *expr, void *ctx);

// Returns the resulting Type of the call
AstNode *check_builtin_call(AstNode *call_node, ExprCheckerFunc check_expr, void *ctx);

// Validates Kernel([[...]]) constructor (2D rectangular numeric matrix)
AstNode *check_kernel_constructor(AstNode *kernel_node, ExprCheckerFunc check_expr, void *ctx);

#endif // SEMA_BUILTINS_H
