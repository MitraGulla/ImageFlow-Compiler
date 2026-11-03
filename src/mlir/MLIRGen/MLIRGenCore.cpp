#include "MLIRGen.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::imageflow {

MLIRGenImpl::MLIRGenImpl(mlir::MLIRContext &ctx)
    : context(ctx), builder(&ctx) {
  theModule = mlir::ModuleOp::create(builder.getUnknownLoc());
}

mlir::Location MLIRGenImpl::getLoc(SourceLoc loc) {
  return mlir::FileLineColLoc::get(builder.getStringAttr("source.if"),
                                  loc.first_line, loc.first_column);
}

void MLIRGenImpl::emitError(SourceLoc loc, const llvm::Twine &message) {
  errorCount++;
  mlir::emitError(getLoc(loc), message);
}

mlir::Value MLIRGenImpl::createAlloca(mlir::Location loc, mlir::Type elemType) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  mlir::Block *curr = builder.getBlock();
  if (curr) {
    mlir::Operation *parentOp = curr->getParentOp();
    while (parentOp && !llvm::isa<mlir::func::FuncOp>(parentOp)) {
      parentOp = parentOp->getParentOp();
    }
    if (parentOp && parentOp->getNumRegions() > 0 && !parentOp->getRegion(0).empty()) {
      builder.setInsertionPointToStart(&parentOp->getRegion(0).front());
    }
  }
  auto memrefType = mlir::MemRefType::get({1}, elemType);
  return builder.create<mlir::memref::AllocaOp>(loc, memrefType);
}

mlir::Type MLIRGenImpl::convertType(AstNode *typeNode) {
  if (!typeNode)
    return builder.getNoneType();

  if (is_int(typeNode))
    return builder.getI32Type();

  if (is_float(typeNode))
    return builder.getF32Type();

  if (is_bool(typeNode))
    return builder.getI1Type();

  if (is_void(typeNode))
    return builder.getNoneType();

  if (is_image(typeNode))
    return builder.getType<mlir::imageflow::ImageType>();

  if (is_pixel(typeNode))
    return builder.getType<mlir::imageflow::PixelType>();

  if (is_kernel(typeNode))
    return builder.getType<mlir::imageflow::KernelType>();

  if (is_string(typeNode))
    return mlir::MemRefType::get({mlir::ShapedType::kDynamic}, builder.getI8Type());

  if (is_array(typeNode)) {
    mlir::Type elemType = convertType(typeNode->as.type.element_type);
    if (!elemType || llvm::isa<mlir::NoneType>(elemType))
      return builder.getNoneType();
    if (typeNode->as.type.array_size > 0)
      return mlir::MemRefType::get({typeNode->as.type.array_size}, elemType);
    return mlir::MemRefType::get({mlir::ShapedType::kDynamic}, elemType);
  }

  return builder.getNoneType();
}

VariableInfo *MLIRGenImpl::lookupVariable(llvm::StringRef name) {
  for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
    auto found = it->find(name);
    if (found != it->end())
      return &found->second;
  }
  return nullptr;
}

void MLIRGenImpl::declareVariable(llvm::StringRef name, VarKind kind, mlir::Value val) {
  if (!scopes.empty()) {
    scopes.back()[name] = {kind, val};
  }
}

mlir::Value MLIRGenImpl::loadScalar(mlir::Location loc, mlir::Value slot) {
  mlir::Value c0 = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  return builder.create<mlir::memref::LoadOp>(loc, slot, mlir::ValueRange{c0});
}

void MLIRGenImpl::storeScalar(mlir::Location loc, mlir::Value val, mlir::Value slot) {
  mlir::Value c0 = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  builder.create<mlir::memref::StoreOp>(loc, val, slot, mlir::ValueRange{c0});
}

mlir::Value MLIRGenImpl::castType(mlir::Location loc, mlir::Value val, mlir::Type targetTy) {
  if (!val || val.getType() == targetTy)
    return val;
  if (val.getType().isInteger() && targetTy.isF32())
    return builder.create<mlir::arith::SIToFPOp>(loc, targetTy, val);
  if (val.getType().isF32() && targetTy.isInteger())
    return builder.create<mlir::arith::FPToSIOp>(loc, targetTy, val);
  return val;
}

mlir::func::FuncOp MLIRGenImpl::lookupFunction(llvm::StringRef name) {
  return theModule.lookupSymbol<mlir::func::FuncOp>(name);
}

mlir::OwningOpRef<mlir::ModuleOp> MLIRGenImpl::generateModule(AstNode *program) {
  if (!program || program->kind != AST_PROGRAM) {
    emitError({1, 1, 1, 1}, "Invalid program node");
    return nullptr;
  }

  // pre declare functions to allow forward calls and recursion
  AstNodeList *decls = program->as.program.declarations;
  while (decls) {
    if (decls->node && decls->node->kind == AST_FUNCTION_DECL) {
      if (mlir::failed(generateFunctionDecl(decls->node)))
        return nullptr;
    }
    decls = decls->next;
  }

  // generate function definition
  decls = program->as.program.declarations;
  while (decls) {
    if (decls->node && decls->node->kind == AST_FUNCTION_DECL) {
      if (mlir::failed(generateFunction(decls->node)))
        return nullptr;
    }
    decls = decls->next;
  }

  return theModule;
}