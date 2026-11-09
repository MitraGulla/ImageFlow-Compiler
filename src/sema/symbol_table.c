#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "symbol_table.h"

// Allocate  new scope
static Scope *scope_create(Scope *parent)
{
    Scope *s = (Scope *)malloc(sizeof(Scope));
    s->symbols = NULL;
    s->parent = parent;
    return s;
}

// free symbol
static void symbol_free(Symbol *sym)
{
    if (!sym)
        return;
    if (sym->name)
    {
        free(sym->name);
    }
    free(sym);
}

// Free entire scope
static void scope_free(Scope *s)
{
    if (!s)
        return;
    Symbol *curr = s->symbols;
    while (curr != NULL)
    {
        Symbol *next = curr->next;
        symbol_free(curr);
        curr = next;
    }
    free(s);
}

// Initialize symbol table with global scope
SymbolTable *symbol_table_create()
{
    SymbolTable *st = (SymbolTable *)malloc(sizeof(SymbolTable));
    st->current_scope = scope_create(NULL);
    return st;
}

// Free entire Symbol Table
void symbol_table_free(SymbolTable *st)
{
    if (!st)
        return;
    while (st->current_scope != NULL)
    {
        Scope *parent = st->current_scope->parent;
        scope_free(st->current_scope);
        st->current_scope = parent;
    }
    free(st);
}

// Entering new scope
void scope_enter(SymbolTable *st)
{
    if (!st)
        return;
    st->current_scope = scope_create(st->current_scope);
}

// leaving current scope
void scope_exit(SymbolTable *st)
{
    if (!st || !st->current_scope)
        return;
    Scope *old_scope = st->current_scope;
    st->current_scope = old_scope->parent;
    scope_free(old_scope);
}

// Search only the current active scope
Symbol *symbol_lookup_current_scope(SymbolTable *st, const char *name)
{
    if (!st || !st->current_scope || !name)
        return NULL;
    Symbol *curr = st->current_scope->symbols;
    while (curr != NULL)
    {
        if (strcmp(curr->name, name) == 0)
        {
            return curr;
        }
        curr = curr->next;
    }
    return NULL;
}

// Search current scope and all outer enclosing scopes
Symbol *symbol_lookup(SymbolTable *st, const char *name)
{
    if (!st || !name)
        return NULL;

    Scope *scope = st->current_scope;
    while (scope != NULL)
    {
        Symbol *curr = scope->symbols;
        while (curr != NULL)
        {
            if (strcmp(curr->name, name) == 0)
            {
                return curr;
            }
            curr = curr->next;
        }
        scope = scope->parent;
    }
    return NULL;
}

// Insert Symbol into Current Scope
static bool insert_symbol(SymbolTable *st, Symbol *sym)
{
    if (!st || !st->current_scope || !sym)
        return false;

    // Check for duplicate in the same scope
    if (symbol_lookup_current_scope(st, sym->name) != NULL)
    {
        symbol_free(sym);
        return false;
    }

    // Add to the front of the current scope's symbol list
    sym->next = st->current_scope->symbols;
    st->current_scope->symbols = sym;
    return true;
}

bool symbol_insert_var(SymbolTable *st, const char *name, AstNode *type, SourceLoc loc)
{
    Symbol *sym = (Symbol *)malloc(sizeof(Symbol));
    sym->name = strdup(name);
    sym->kind = SYMBOL_VAR;
    sym->type = type;
    sym->params = NULL;
    sym->loc = loc;
    sym->is_initialized = true;
    sym->next = NULL;
    return insert_symbol(st, sym);
}

bool symbol_insert_param(SymbolTable *st, const char *name, AstNode *type, SourceLoc loc)
{
    Symbol *sym = (Symbol *)malloc(sizeof(Symbol));
    sym->name = strdup(name);
    sym->kind = SYMBOL_PARAM;
    sym->type = type;
    sym->params = NULL;
    sym->loc = loc;
    sym->is_initialized = true;
    sym->next = NULL;
    return insert_symbol(st, sym);
}

bool symbol_insert_func(SymbolTable *st, const char *name, AstNode *ret_type, AstNodeList *params, SourceLoc loc)
{
    Symbol *sym = (Symbol *)malloc(sizeof(Symbol));
    sym->name = strdup(name);
    sym->kind = SYMBOL_FUNC;
    sym->type = ret_type;
    sym->params = params;
    sym->loc = loc;
    sym->is_initialized = true;
    sym->next = NULL;
    return insert_symbol(st, sym);
}