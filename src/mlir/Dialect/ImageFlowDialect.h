#ifndef IMAGEFLOW_DIALECT_H
#define IMAGEFLOW_DIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"

#include "ImageFlowDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "ImageFlowTypes.h.inc"

#endif
