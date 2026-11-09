#include "type_check.h"
#include <stdio.h>
#include <string.h>

static SourceLoc dummy_loc = {0, 0, 0, 0};

// Static singleton nodes for special types
static AstNode error_type_node = {
    .kind = AST_TYPE,
    .loc = {0, 0, 0, 0},
    .as.type = { .kind = (TypeKind)-1, .element_type = NULL }
};

static AstNode direction_type_node = {
    .kind = AST_TYPE,
    .loc = {0, 0, 0, 0},
    .as.type = { .kind = (TypeKind)-2, .element_type = NULL }
};

static AstNode boundary_type_node = {
    .kind = AST_TYPE,
    .loc = {0, 0, 0, 0},
    .as.type = { .kind = (TypeKind)-3, .element_type = NULL }
};

AstNode *get_type_error(void) {
    return &error_type_node;
}

AstNode *get_type_direction(void) {
    return &direction_type_node;
}

AstNode *get_type_boundary(void) {
    return &boundary_type_node;
}

bool is_error_type(const AstNode *type) {
    if (type == NULL) return true;
    return (type == &error_type_node || 
            (type->kind == AST_TYPE && (int)type->as.type.kind == -1));
}

bool is_direction(const AstNode *type) {
    if (!type) return false;
    return (type == &direction_type_node || 
            type->kind == AST_DIRECTION ||
            (type->kind == AST_TYPE && (int)type->as.type.kind == -2));
}

bool is_boundary(const AstNode *type) {
    if (!type) return false;
    return (type == &boundary_type_node || 
            type->kind == AST_BOUNDARY ||
            (type->kind == AST_TYPE && (int)type->as.type.kind == -3));
}

bool is_int(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_INT;
}

bool is_float(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_FLOAT;
}

bool is_bool(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_BOOL;
}

bool is_string(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_STRING;
}

bool is_image(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_IMAGE;
}

bool is_pixel(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_PIXEL;
}

bool is_kernel(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_KERNEL;
}

bool is_void(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_VOID;
}

bool contains_void_type(const AstNode *type) {
    if (!type) return false;
    if (is_void(type)) return true;
    if (is_array(type)) {
        return contains_void_type(type->as.type.element_type);
    }
    return false;
}

bool is_array(const AstNode *type) {
    if (!type || type->kind != AST_TYPE) return false;
    return type->as.type.kind == TYPE_ARRAY;
}

bool is_numeric(const AstNode *type) {
    return is_int(type) || is_float(type);
}

// Check if two types are the exact same
bool types_match(const AstNode *t1, const AstNode *t2) {
    if (!t1 || !t2) return false;
    if (is_error_type(t1) || is_error_type(t2)) return false;

    // Check special domain types
    if (is_direction(t1) && is_direction(t2)) return true;
    if (is_boundary(t1) && is_boundary(t2)) return true;

    if (t1->kind != AST_TYPE || t2->kind != AST_TYPE) return false;

    if (t1->as.type.kind != t2->as.type.kind) {
        return false;
    }

    // If both are arrays, check their inner element types (e.g. Array<Pixel> == Array<Pixel>)
    if (t1->as.type.kind == TYPE_ARRAY) {
        return types_match(t1->as.type.element_type, t2->as.type.element_type);
    }

    return true;
}

// Implicit type conversions
bool can_implicitly_convert(const AstNode *from, const AstNode *to) {
    if (!from || !to) return false;
    if (is_error_type(from) || is_error_type(to)) return false;

    // Identical types can always convert
    if (types_match(from, to)) return true;

    // Implicit conversions between numeric types (Int <-> Float)
    if (is_numeric(from) && is_numeric(to)) return true;

    // Implicit scalar conversion to Bool and Bool to numeric
    if ((is_numeric(from) && is_bool(to)) || (is_bool(from) && is_numeric(to))) return true;

    return false;
}

// Explicit type casts (type)expr - Scalar types only (Int, Float, Bool)
bool can_explicitly_cast(const AstNode *from, const AstNode *to) {
    if (!from || !to) return false;
    if (is_error_type(from) || is_error_type(to)) return false;

    if (types_match(from, to)) return true;

    // Any scalar (Int, Float, Bool) can be cast to any scalar
    if ((is_numeric(from) || is_bool(from)) && (is_numeric(to) || is_bool(to))) {
        return true;
    }

    return false;
}

static char type_name_bufs[8][256];
static int type_name_idx = 0;

const char *get_type_name(const AstNode *type) {
    if (!type) return "<unknown>";
    if (is_error_type(type)) return "<error>";
    if (is_direction(type)) return "Direction";
    if (is_boundary(type)) return "Boundary";

    if (type->kind != AST_TYPE) return "<invalid>";

    if (type->as.type.kind == TYPE_ARRAY) {
        const char *inner = get_type_name(type->as.type.element_type);
        char *buf = type_name_bufs[(type_name_idx++) % 8];
        snprintf(buf, 256, "Array<%s>", inner);
        return buf;
    }

    return ast_type_kind_to_string(type->as.type.kind);
}

AstNode *get_type_int(void) {
    return ast_create_primitive_type(TYPE_INT, dummy_loc);
}

AstNode *get_type_float(void) {
    return ast_create_primitive_type(TYPE_FLOAT, dummy_loc);
}

AstNode *get_type_bool(void) {
    return ast_create_primitive_type(TYPE_BOOL, dummy_loc);
}

AstNode *get_type_string(void) {
    return ast_create_primitive_type(TYPE_STRING, dummy_loc);
}

AstNode *get_type_image(void) {
    return ast_create_primitive_type(TYPE_IMAGE, dummy_loc);
}

AstNode *get_type_pixel(void) {
    return ast_create_primitive_type(TYPE_PIXEL, dummy_loc);
}

AstNode *get_type_kernel(void) {
    return ast_create_primitive_type(TYPE_KERNEL, dummy_loc);
}

AstNode *get_type_void(void) {
    return ast_create_primitive_type(TYPE_VOID, dummy_loc);
}

AstNode *create_array_type(AstNode *element_type) {
    return ast_create_array_type(element_type, dummy_loc);
}

AstNode *clone_type_node(const AstNode *type) {
    if (!type) return NULL;
    if (type->kind != AST_TYPE) return NULL;
    if (type->as.type.kind == TYPE_ARRAY) {
        AstNode *res = create_array_type(clone_type_node(type->as.type.element_type));
        res->as.type.array_size = type->as.type.array_size;
        return res;
    }
    return ast_create_primitive_type(type->as.type.kind, type->loc);
}