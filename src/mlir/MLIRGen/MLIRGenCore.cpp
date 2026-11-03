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

mlir::LogicalResult MLIRGenImpl::generateFunctionDecl(AstNode *fnNode){
    if (!fnNode || fnNode->kind != AST_FUNCTION_DECL)
      return mlir::failure();
  
    auto loc = getLoc(fnNode->loc);
    const char *name = fnNode->as.function_decl.name;
    if (!name)
      return mlir::failure();
  
    if (theModule.lookupSymbol<mlir::func::FuncOp>(name))
      return mlir::success();
  
    llvm::SmallVector<mlir::Type, 4> paramTypes;
    AstNodeList *p = fnNode->as.function_decl.params;
    while (p) {
      if (p->node && p->node->kind == AST_PARAM) {
        paramTypes.push_back(convertType(p->node->as.param.type));
      }
      p = p->next;
    }
  
    llvm::SmallVector<mlir::Type, 1> resultTypes;
    AstNode *retType = fnNode->as.function_decl.return_type;
    if (retType && !is_void(retType)) {
      resultTypes.push_back(convertType(retType));
    }
  
    auto funcType = builder.getFunctionType(paramTypes, resultTypes);
    auto funcOp = mlir::func::FuncOp::create(loc, name, funcType);
    theModule.push_back(funcOp);
    return mlir::success();
}
  
mlir::LogicalResult MLIRGenImpl::generateFunction(AstNode *fnNode){
    if (!fnNode || fnNode->kind != AST_FUNCTION_DECL)
      return mlir::failure();
  
    auto loc = getLoc(fnNode->loc);
    const char *name = fnNode->as.function_decl.name;
    auto funcOp = theModule.lookupSymbol<mlir::func::FuncOp>(name);
    if (!funcOp) {
      emitError(fnNode->loc, "Function declaration not found: " + llvm::Twine(name));
      return mlir::failure();
    }
  
    if (!fnNode->as.function_decl.body)
      return mlir::success();
  
    mlir::Block *entryBlock = funcOp.addEntryBlock();
    builder.setInsertionPointToStart(entryBlock);
  
    currentFuncOp = funcOp;
    enterScope();
  
    AstNodeList *p = fnNode->as.function_decl.params;
    for (auto arg : entryBlock->getArguments()) {
      if (!p || !p->node)
        break;
      const char *paramName = p->node->as.param.name;
      if (llvm::isa<mlir::imageflow::ImageType, mlir::imageflow::PixelType, mlir::imageflow::KernelType>(arg.getType())) {
        declareVariable(paramName, VarKind::SSAVariable, arg);
      } else if (llvm::isa<mlir::MemRefType>(arg.getType())) {
        declareVariable(paramName, VarKind::ArraySlot, arg);
      } else {
        mlir::Value slot = createAlloca(loc, arg.getType());
        storeScalar(loc, arg, slot);
        declareVariable(paramName, VarKind::ScalarSlot, slot);
      }
      p = p->next;
    }
  
    if (mlir::failed(generateBlock(fnNode->as.function_decl.body))) {
      exitScope();
      return mlir::failure();
    }
  
    mlir::Block *currBlock = builder.getBlock();
    if (currBlock && (currBlock->empty() || !currBlock->back().hasTrait<mlir::OpTrait::IsTerminator>())) {
      if (funcOp.getFunctionType().getNumResults() == 0) {
        builder.create<mlir::func::ReturnOp>(loc);
      } else {
        mlir::Type retTy = funcOp.getFunctionType().getResult(0);
        mlir::Value defaultRet = builder.create<mlir::arith::ConstantOp>(
            loc, builder.getZeroAttr(retTy));
        builder.create<mlir::func::ReturnOp>(loc, defaultRet);
      }
    }
  
    exitScope();
    return mlir::success();
}

mlir::LogicalResult MLIRGenImpl::generateBlock(AstNode *blockNode) {
  if (!blockNode)
    return mlir::success();

  if (blockNode->kind != AST_BLOCK)
    return generateStatement(blockNode);

  ScopeGuard blockScope(*this);
  return generateStatements(blockNode->as.block.stmts);
}

mlir::LogicalResult MLIRGenImpl::generateStatements(AstNodeList *stmts) {
  while (stmts) {
    AstNode *stmt = stmts->node;
    stmts = stmts->next;
    if (!stmt)
      continue;

    mlir::Block *currB = builder.getBlock();
    if (currB && !currB->empty() && currB->back().hasTrait<mlir::OpTrait::IsTerminator>())
      break;

    if (mlir::failed(generateStatement(stmt)))
      return mlir::failure();

    if (stmt->kind == AST_RETURN)
      break;
  }
  return mlir::success();
}

mlir::LogicalResult MLIRGenImpl::generateStatement(AstNode *stmt) {
  if (!stmt)
    return mlir::success();

  auto loc = getLoc(stmt->loc);

  switch (stmt->kind) {
  case AST_BLOCK:
    return generateBlock(stmt);

  case AST_VAR_DECL: {
    const char *varName = stmt->as.var_decl.name;
    mlir::Type type = convertType(stmt->as.var_decl.type);
    if (!type || llvm::isa<mlir::NoneType>(type)) {
      emitError(stmt->loc, "Invalid variable type");
      return mlir::failure();
    }

    mlir::Value slot = createAlloca(loc, type);
    declareVariable(varName, VarKind::ScalarSlot, slot);

    if (stmt->as.var_decl.init_expr) {
      mlir::Value initVal = generateExpression(stmt->as.var_decl.init_expr);
      if (!initVal)
        return mlir::failure();

      initVal = castType(loc, initVal, type);
      storeScalar(loc, initVal, slot);
    }
    return mlir::success();
  }

  case AST_ASSIGN: {
    AstNode *target = stmt->as.assign.target;
    if (!target || target->kind != AST_LVALUE_ID) {
      emitError(stmt->loc, "Invalid assignment target");
      return mlir::failure();
    }

    const char *idName = target->as.lvalue_id.name;
    VariableInfo *var = lookupVariable(idName);
    if (!var) {
      emitError(target->loc, "Undefined variable: " + llvm::Twine(idName));
      return mlir::failure();
    }

    mlir::Value newVal = generateExpression(stmt->as.assign.value);
    if (!newVal)
      return mlir::failure();

    mlir::Value slot = var->value;
    auto memTy = llvm::cast<mlir::MemRefType>(slot.getType());
    mlir::Type slotElemTy = memTy.getElementType();

    if (stmt->as.assign.op == ASSIGN_PLAIN) {
      newVal = castType(loc, newVal, slotElemTy);
      storeScalar(loc, newVal, slot);
    } else {
      mlir::Value oldVal = loadScalar(loc, slot);
      mlir::Value combinedVal;
      bool isFp = slotElemTy.isF32() || newVal.getType().isF32();

      if (isFp) {
        if (oldVal.getType().isInteger())
          oldVal = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), oldVal);
        if (newVal.getType().isInteger())
          newVal = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), newVal);
      }

      switch (stmt->as.assign.op) {
      case ASSIGN_ADD:
        combinedVal = isFp ? mlir::Value(builder.create<mlir::arith::AddFOp>(loc, oldVal, newVal))
                           : mlir::Value(builder.create<mlir::arith::AddIOp>(loc, oldVal, newVal));
        break;
      case ASSIGN_SUB:
        combinedVal = isFp ? mlir::Value(builder.create<mlir::arith::SubFOp>(loc, oldVal, newVal))
                           : mlir::Value(builder.create<mlir::arith::SubIOp>(loc, oldVal, newVal));
        break;
      case ASSIGN_MUL:
        combinedVal = isFp ? mlir::Value(builder.create<mlir::arith::MulFOp>(loc, oldVal, newVal))
                           : mlir::Value(builder.create<mlir::arith::MulIOp>(loc, oldVal, newVal));
        break;
      case ASSIGN_DIV:
        combinedVal = isFp ? mlir::Value(builder.create<mlir::arith::DivFOp>(loc, oldVal, newVal))
                           : mlir::Value(builder.create<mlir::arith::DivSIOp>(loc, oldVal, newVal));
        break;
      default:
        combinedVal = newVal;
        break;
      }
      combinedVal = castType(loc, combinedVal, slotElemTy);
      storeScalar(loc, combinedVal, slot);
    }
    return mlir::success();
  }

  case AST_EXPR_STMT: {
    if (stmt->as.expr_stmt.expr)
      generateExpression(stmt->as.expr_stmt.expr);
    return mlir::success();
  }

  case AST_RETURN: {
    mlir::Value retVal = nullptr;
    if (stmt->as.return_stmt.expr) {
      retVal = generateExpression(stmt->as.return_stmt.expr);
      if (!retVal)
        return mlir::failure();

      if (currentFuncOp && currentFuncOp.getFunctionType().getNumResults() > 0) {
        mlir::Type expectedTy = currentFuncOp.getFunctionType().getResult(0);
        retVal = castType(loc, retVal, expectedTy);
      }
      builder.create<mlir::func::ReturnOp>(loc, retVal);
    } else {
      builder.create<mlir::func::ReturnOp>(loc);
    }
    return mlir::success();
  }

  default:
    emitError(stmt->loc, "Unsupported statement: " + llvm::Twine(stmt->kind));
    return mlir::failure();
  }
}

mlir::Value MLIRGenImpl::generateExpression(AstNode *expr) {
  if (!expr)
    return nullptr;

  auto loc = getLoc(expr->loc);

  switch (expr->kind) {
  case AST_LITERAL_INT:
    return builder.create<mlir::arith::ConstantOp>(
        loc, builder.getI32IntegerAttr(expr->as.literal_int.value));

  case AST_LITERAL_FLOAT:
    return builder.create<mlir::arith::ConstantOp>(
        loc, builder.getF32FloatAttr(static_cast<float>(expr->as.literal_float.value)));

  case AST_LITERAL_BOOL:
    return builder.create<mlir::arith::ConstantOp>(
        loc, builder.getBoolAttr(expr->as.literal_bool.value));

  case AST_LITERAL_STRING: {
    llvm::StringRef str = expr->as.literal_string.value ? expr->as.literal_string.value : "";
    int64_t len = str.size();
    auto memrefType = mlir::MemRefType::get({len + 1}, builder.getI8Type());
    mlir::Value strMem = builder.create<mlir::memref::AllocaOp>(loc, memrefType);

    for (int64_t i = 0; i <= len; ++i) {
      mlir::Value idx = builder.create<mlir::arith::ConstantIndexOp>(loc, i);
      char ch = (i < len) ? str[i] : '\0';
      mlir::Value byteVal = builder.create<mlir::arith::ConstantOp>(
          loc, builder.getI8IntegerAttr(ch));
      builder.create<mlir::memref::StoreOp>(loc, byteVal, strMem, mlir::ValueRange{idx});
    }
    return strMem;
  }

  case AST_LVALUE_ID: {

  }

  case AST_CALL: {

  }

  case AST_BINARY_EXPR: {

  }

  case AST_UNARY_EXPR: {

  }

  case AST_CAST: {

  }

  default:
  
  }
}

}