#ifndef TYPE_CHECK_H
#define TYPE_CHECK_H

#include "../parser/ast.h"
#include <stdbool.h>

// Type queries
bool is_int(const AstNode *type);
bool is_float(const AstNode *type);
bool is_bool(const AstNode *type);
bool is_string(const AstNode *type);
bool is_image(const AstNode *type);
bool is_pixel(const AstNode *type);
bool is_kernel(const AstNode *type);
bool is_void(const AstNode *type);
bool is_array(const AstNode *type);
bool contains_void_type(const AstNode *type);
bool is_direction(const AstNode *type);
bool is_boundary(const AstNode *type);

// Helper queries
bool is_numeric(const AstNode *type);       // Int or Float
bool is_error_type(const AstNode *type);    // Invalid/Error type sentinel

// Type comparison (e.g. Int == Int, Array<Pixel> == Array<Pixel>)
bool types_match(const AstNode *t1, const AstNode *t2);

// Type conversions
bool can_implicitly_convert(const AstNode *from, const AstNode *to);
bool can_explicitly_cast(const AstNode *from, const AstNode *to);

// Printable type name for error messages
const char *get_type_name(const AstNode *type);

// Creaet Types for expression inference
AstNode *get_type_int(void);
AstNode *get_type_float(void);
AstNode *get_type_bool(void);
AstNode *get_type_string(void);
AstNode *get_type_image(void);
AstNode *get_type_pixel(void);
AstNode *get_type_kernel(void);
AstNode *get_type_void(void);
AstNode *get_type_direction(void);
AstNode *get_type_boundary(void);
AstNode *get_type_error(void);
AstNode *create_array_type(AstNode *element_type);
AstNode *clone_type_node(const AstNode *type);

#endif
