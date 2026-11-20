#include "ImageFlowDialect.h"
#include "ImageFlowOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "ImageFlowDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "ImageFlowTypes.cpp.inc"

namespace mlir::imageflow
{

  void ImageFlowDialect::initialize()
  {
    addOperations<
#define GET_OP_LIST
#include "ImageFlowOps.cpp.inc"
        >();

    addTypes<
#define GET_TYPEDEF_LIST
#include "ImageFlowTypes.cpp.inc"
        >();
  }

}