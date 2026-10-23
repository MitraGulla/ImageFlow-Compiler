#include "sema_error.h"
#include <stdio.h>

int sema_error_count = 0;

void sema_error(SourceLoc loc, const char *msg){
    sema_error_count++;
    fprintf(stderr, "Semantic error at line %d, column %d: %s\n",
            loc.first_line, loc.first_column, msg);
}

void sema_error_name(SourceLoc loc, const char *msg, const char *name){
    sema_error_count++;
    fprintf(stderr, "Semantic error at line %d, column %d: %s '%s'\n",
            loc.first_line, loc.first_column, msg, name);
}

void sema_error_type(SourceLoc loc, const char *msg, const char *expected, const char *got){
    sema_error_count++;
    fprintf(stderr, "Semantic error at line %d, column %d: %s (expected %s, got %s)\n",
            loc.first_line, loc.first_column, msg, expected, got);
}

void sema_error_reset(void){
    sema_error_count = 0;
}