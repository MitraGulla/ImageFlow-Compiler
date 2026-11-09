#include "MLIRGen.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/ImageFlowOps.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::imageflow {

MLIRGenImpl::GlobalVarInfo *MLIRGenImpl::findGlobalVar(llvm::StringRef name) {
  for (auto &g : globalVariables) {
    if (g.name == name)
      return &g;
  }
  return nullptr;
}

void MLIRGenImpl::bindGlobalVariables(mlir::Location loc, int64_t maxLine) {
  for (const auto &g : globalVariables) {
    if (maxLine > 0 && g.astNode && g.astNode->loc.first_line > maxLine)
      continue;
    if (g.kind == VarKind::ScalarSlot) {
      auto slot = builder.create<mlir::memref::GetGlobalOp>(loc, g.type, g.name);
      declareVariable(g.name, g.kind, slot, g.elemType);
    } 
    else if (g.kind == VarKind::ArraySlot) {
      auto slot = builder.create<mlir::memref::GetGlobalOp>(loc, g.type, g.name);
      declareVariable(g.name, g.kind, slot, g.type);
    }
    else if (g.kind == VarKind::SSAVariable) {

      if (g.elemType && llvm::isa<mlir::imageflow::ImageType, mlir::imageflow::KernelType>(g.elemType)) {
        std::string getterName = "__get_global_" + g.name;
        auto callOp = builder.create<mlir::func::CallOp>(loc, getterName, mlir::TypeRange{g.elemType});
        declareVariable(g.name, VarKind::SSAVariable, callOp.getResult(0), g.elemType);
      } 
      else if (isStringMemRef(g.type)) {
        auto slot = builder.create<mlir::memref::GetGlobalOp>(loc, g.type, g.name);
        auto dynTy = mlir::MemRefType::get({mlir::ShapedType::kDynamic}, builder.getI8Type());
        auto cast = builder.create<mlir::memref::CastOp>(loc, dynTy, slot);
        declareVariable(g.name, VarKind::SSAVariable, cast, dynTy);
      }
    }
  }
}

mlir::LogicalResult MLIRGenImpl::generateImageGlobalGetter(AstNode *varNode) {
  const char *varName = varNode->as.var_decl.name;
  auto loc = getLoc(varNode->loc);
  mlir::Type resType = convertType(varNode->as.var_decl.type);
  std::string getterName = "__get_global_" + std::string(varName);

  auto funcType = builder.getFunctionType({}, {resType});
  auto funcOp = mlir::func::FuncOp::create(loc, getterName, funcType);
  funcOp.setVisibility(mlir::SymbolTable::Visibility::Private);
  theModule.push_back(funcOp);

  mlir::OpBuilder::InsertionGuard guard(builder);
  mlir::Block *entry = funcOp.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  auto prevFunc = currentFuncOp;
  currentFuncOp = funcOp;
  enterScope();

  mlir::Value val = nullptr;
  if (varNode->as.var_decl.init_expr) {
    val = generateExpression(varNode->as.var_decl.init_expr);
  }
  if (!val) {
    exitScope();
    currentFuncOp = prevFunc;
    return mlir::failure();
  }

  builder.create<mlir::func::ReturnOp>(loc, val);
  exitScope();
  currentFuncOp = prevFunc;
  return mlir::success();
}

mlir::LogicalResult MLIRGenImpl::generateInitGlobals(const llvm::SmallVectorImpl<AstNode *> &globalDecls) {
  auto loc = builder.getUnknownLoc();
  std::string initFnName = "__init_globals";

  if (theModule.lookupSymbol<mlir::func::FuncOp>(initFnName))
    return mlir::success();

  auto guardMemTy = mlir::MemRefType::get({1}, builder.getI1Type());
  auto guardInitAttr = mlir::DenseElementsAttr::get(
      mlir::RankedTensorType::get({1}, builder.getI1Type()), llvm::ArrayRef<bool>{false});
  {
    mlir::OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointToStart(theModule.getBody());
    builder.create<mlir::memref::GlobalOp>(
        loc, "__globals_initialized", builder.getStringAttr("private"),
        guardMemTy, guardInitAttr, false, nullptr);
  }

  auto funcType = builder.getFunctionType({}, {});
  auto initFunc = mlir::func::FuncOp::create(loc, initFnName, funcType);
  initFunc.setVisibility(mlir::SymbolTable::Visibility::Private);
  theModule.push_back(initFunc);

  mlir::OpBuilder::InsertionGuard guard(builder);
  mlir::Block *entry = initFunc.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  auto prevFunc = currentFuncOp;
  currentFuncOp = initFunc;
  enterScope();

  mlir::Value c0Idx = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
  mlir::Value guardSlot = builder.create<mlir::memref::GetGlobalOp>(loc, guardMemTy, "__globals_initialized");
  mlir::Value isInit = builder.create<mlir::memref::LoadOp>(loc, guardSlot, mlir::ValueRange{c0Idx});
  mlir::Value falseVal = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 1);
  mlir::Value notInit = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, isInit, falseVal);

  auto ifOp = builder.create<mlir::scf::IfOp>(loc, notInit, false);
  builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

  mlir::Value trueVal = builder.create<mlir::arith::ConstantIntOp>(loc, 1, 1);
  builder.create<mlir::memref::StoreOp>(loc, trueVal, guardSlot, mlir::ValueRange{c0Idx});

  // Declare all global slots in scope for generateExpression()
  bindGlobalVariables(loc);

  for (AstNode *varNode : globalDecls) {
    const char *varName = varNode->as.var_decl.name;
    auto varLoc = getLoc(varNode->loc);
    AstNode *initExpr = varNode->as.var_decl.init_expr;
    AstNode *typeNode = varNode->as.var_decl.type;

    if (is_int(typeNode) || is_float(typeNode) || is_bool(typeNode) || is_pixel(typeNode)) {
      auto *varInfo = lookupVariable(varName);
      mlir::Type targetElemTy = convertType(typeNode);
      mlir::Value initVal = nullptr;
      if (initExpr) {
        initVal = generateExpression(initExpr);
        if (!initVal) return mlir::failure();
        initVal = castType(varLoc, initVal, targetElemTy);
      } 
      else if (!is_pixel(typeNode)) {
        if (is_float(typeNode))
          initVal = builder.create<mlir::arith::ConstantOp>(varLoc, builder.getF32FloatAttr(0.0f));
        else if (is_int(typeNode))
          initVal = builder.create<mlir::arith::ConstantIntOp>(varLoc, 0, 32);
        else
          initVal = builder.create<mlir::arith::ConstantIntOp>(varLoc, 0, 1);
      }

      if (initVal)
        storeScalar(varLoc, initVal, varInfo->value);
    }
    else if (is_array(typeNode)) {
      auto *varInfo = lookupVariable(varName);
      if (initExpr) {
        mlir::Value arrVal = generateExpression(initExpr);
        if (!arrVal) return mlir::failure();
        builder.create<mlir::memref::CopyOp>(varLoc, arrVal, varInfo->value);
      }
    } 
    else if (is_string(typeNode)) {
      int64_t strLen = 1;
      const char *s = "";
      if (initExpr && initExpr->kind == AST_LITERAL_STRING && initExpr->as.literal_string.value) {
        s = initExpr->as.literal_string.value;
        strLen = (int64_t)(strlen(s) + 1);
      }
      auto strMemTy = mlir::MemRefType::get({strLen}, builder.getI8Type());
      auto strSlot = builder.create<mlir::memref::GetGlobalOp>(varLoc, strMemTy, varName);
      storeStringBytes(varLoc, strSlot, s, strLen);
    }
  }

  builder.setInsertionPointAfter(ifOp);
  builder.create<mlir::func::ReturnOp>(loc);

  exitScope();
  currentFuncOp = prevFunc;
  return mlir::success();
}

}