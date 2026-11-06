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

static mlir::Value ensureF32(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value val) {
  if (val && val.getType().isInteger())
    return builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), val);
  return val;
}

static mlir::Value ensureI32(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value val) {
  if (val && val.getType().isF32())
    return builder.create<mlir::arith::FPToSIOp>(loc, builder.getI32Type(), val);
  return val;
}

static std::string getBoundaryModeStr(MLIRGenImpl &gen, AstNode *arg, SourceLoc loc) {
  if (!arg)
    return "edge";

  if (arg->kind == AST_BOUNDARY) {
    switch (arg->as.boundary.mode) {
    case BOUNDARY_EDGE:
      return "edge";
    case BOUNDARY_ZERO:
      return "zero";
    case BOUNDARY_REFLECT:
      return "reflect";
    default:
      gen.emitError(loc, "Invalid boundary mode; only EDGE, ZERO, and REFLECT are supported.");
      return "edge";
    }
  }

  gen.emitError(loc, "Expected a valid boundary mode.");
  return "edge";
}

static std::string getDirectionStr(MLIRGenImpl &gen, AstNode *arg, SourceLoc loc) {
  if (!arg || arg->kind != AST_DIRECTION) {
    gen.emitError(loc, "Expected a valid direction constant.");
    return "HORIZONTAL";
  }

  switch (arg->as.direction.direction) {
  case DIR_HORIZONTAL:
    return "HORIZONTAL";
  case DIR_VERTICAL:
    return "VERTICAL";
  case DIR_X:
    return "X";
  case DIR_Y:
    return "Y";
  case DIR_BOTH:
    return "BOTH";
  default:
    gen.emitError(loc, "Invalid direction constant.");
    return "HORIZONTAL";
  }
}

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

  // Geometric and  image transform operations
  case CALL_CROP: {
    if (args.size() < 5)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value x = gen.generateExpression(args[1]);
    mlir::Value y = gen.generateExpression(args[2]);
    mlir::Value w = gen.generateExpression(args[3]);
    mlir::Value h = gen.generateExpression(args[4]);
    if (!img || !x || !y || !w || !h)
      return nullptr;
    return builder.create<mlir::imageflow::CropOp>(mlirLoc, imageType, img, x, y, w, h);
  }

  case CALL_REGION: {
    if (args.size() < 5)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value x = gen.generateExpression(args[1]);
    mlir::Value y = gen.generateExpression(args[2]);
    mlir::Value w = gen.generateExpression(args[3]);
    mlir::Value h = gen.generateExpression(args[4]);
    if (!img || !x || !y || !w || !h)
      return nullptr;
    return builder.create<mlir::imageflow::RegionOp>(mlirLoc, imageType, img, x, y, w, h);
  }

  case CALL_RESIZE: {
    if (args.size() < 3)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value w = gen.generateExpression(args[1]);
    mlir::Value h = gen.generateExpression(args[2]);
    if (!img || !w || !h)
      return nullptr;
    return builder.create<mlir::imageflow::ResizeOp>(mlirLoc, imageType, img, w, h);
  }

  case CALL_ROTATE: {
    if (args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value angle = gen.generateExpression(args[1]);
    if (!img || !angle)
      return nullptr;
    return builder.create<mlir::imageflow::RotateOp>(mlirLoc, imageType, img, angle);
  }

  case CALL_FLIP: {
    if (args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if (!img)
      return nullptr;
    std::string dir = getDirectionStr(gen, args[1], loc);
    return builder.create<mlir::imageflow::FlipOp>(mlirLoc, imageType, img, builder.getStringAttr(dir));
  } 

}