#include "MLIRGen.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/ImageFlowOps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::imageflow {

mlir::Value generateImageOp(MLIRGenImpl &gen, AstCall &call, SourceLoc loc) {
  mlir::OpBuilder &builder = gen.getBuilder();
  auto mlirLoc = gen.getLoc(loc);
  auto imageType = builder.getType<mlir::imageflow::ImageType>();
  auto pixelType = builder.getType<mlir::imageflow::PixelType>();

  // Collect arguments into an indexed vector for O(1) access
  llvm::SmallVector<AstNode *, 6> args;
  for (AstNodeList *curr = call.args; curr; curr = curr->next) {
    args.push_back(curr->node);
  }

  switch (call.kind) {
  // load and save operations
  case CALL_LOAD: {
    if (args.empty())
      return nullptr;
    mlir::Value pathVal = gen.generateExpression(args[0]);
    if (!pathVal)
      return nullptr;
    return builder.create<mlir::imageflow::LoadOp>(mlirLoc, imageType, pathVal);
  }

  case CALL_SAVE: {
    if (args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if (!img)
      return nullptr;
    mlir::Value pathVal = gen.generateExpression(args[1]);
    if (!pathVal)
      return nullptr;
    builder.create<mlir::imageflow::SaveOp>(mlirLoc, img, pathVal);
    return nullptr;
  }

  // Geometric and image transform operations
  case CALL_CROP: 

  default:
    gen.emitError(loc, "Unsupported ImageFlow builtin operation: " + llvm::Twine(call.name ? call.name : "unknown"));
    return nullptr;
  }
}

}
