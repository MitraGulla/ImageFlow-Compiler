#ifndef SYMBOL_TABLE_H
#define SYMBOL_TABLE_H

#include "../parser/ast.h"
#include <stdbool.h>

// What kind of symbol 
typedef enum
{
    SYMBOL_VAR,   // Normal variable (e.g. Int count)
    SYMBOL_PARAM, // Function parameter (e.g. Image img)
    SYMBOL_FUNC   // Function declaration (e.g. func main)
} SymbolKind;

// A single symbol record
typedef struct Symbol
{
    char *name;          
    SymbolKind kind;     // VAR, PARAM, or FUNC
    AstNode *type;       // Variable type, or function return type
    AstNodeList *params;
    SourceLoc loc;       
    bool is_initialized;
    struct Symbol *next; // Next symbol in this scope list
} Symbol;


// A scope ,which is list of symbols and it has parent scope pointer(NULL if it is global)
typedef struct Scope
{
    Symbol *symbols;      
    struct Scope *parent; 
} Scope;

// Symbol table 
typedef struct SymbolTable
{
    Scope *current_scope; // Pointer to the innermost active scope
} SymbolTable;


SymbolTable *symbol_table_create(void);
void symbol_table_free(SymbolTable *st);

// Scope management (push and pop scopes)
void scope_enter(SymbolTable *st);
void scope_exit(SymbolTable *st);

// Insert into the current scope (returns false if name already exists in current scope)
bool symbol_insert_var(SymbolTable *st, const char *name, AstNode *type, SourceLoc loc);
bool symbol_insert_param(SymbolTable *st, const char *name, AstNode *type, SourceLoc loc);
bool symbol_insert_func(SymbolTable *st, const char *name, AstNode *ret_type, AstNodeList *params, SourceLoc loc);

// Look up a symbol by name
Symbol *symbol_lookup(SymbolTable *st, const char *name);               // Searches current and outer scopes
Symbol *symbol_lookup_current_scope(SymbolTable *st, const char *name); // Searches only current scope

#endif 