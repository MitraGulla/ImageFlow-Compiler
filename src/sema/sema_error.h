#ifndef SEMA_ERROR_H
#define SEMA_ERROR_H

#include "../parser/ast.h"

extern int sema_error_count;

// For simple errors (e.g. "break statement outside of loop")
void sema_error(SourceLoc loc,const char* msg);

//For use of undeclared ones like variable or function name (e.g "undeclared variable 'x")
void sema_error_name(SourceLoc loc,const char* msg,const char *name);

//For type mismatch ()e.g. expected Int, got Bool)
void sema_error_type(SourceLoc loc,const char* msg,const char* expected,const char* got);

//to reset error count 
void sema_error_reset(void);






#endif