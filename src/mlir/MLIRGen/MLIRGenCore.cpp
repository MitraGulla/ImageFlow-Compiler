#include "MLIRGen.h"
#include "mlir/IR/Diagnostics.h"

namespace mlir::imageflow {

static bool hasBreakOrContinue(AstNode *node) {
  if (!node)
    return false;
  if (node->kind == AST_BREAK || node->kind == AST_CONTINUE)
    return true;
  if (node->kind == AST_WHILE || node->kind == AST_FOR)
    return false;
  if (node->kind == AST_BLOCK) {
    for (AstNodeList *curr = node->as.block.stmts; curr; curr = curr->next) {
      if (hasBreakOrContinue(curr->node))
        return true;
    }
    return false;
  }
  if (node->kind == AST_IF) {
    if (hasBreakOrContinue(node->as.if_stmt.then_block))
      return true;
    if (hasBreakOrContinue(node->as.if_stmt.else_block))
      return true;
    return false;
  }
  return false;
}

static bool blockAlwaysReturns(AstNode *node) {
  if (!node)
    return false;
  if (node->kind == AST_RETURN)
    return true;
  if (node->kind == AST_BLOCK) {
    for (AstNodeList *curr = node->as.block.stmts; curr; curr = curr->next) {
      if (blockAlwaysReturns(curr->node))
        return true;
    }
    return false;
  }
  if (node->kind == AST_IF) {
    if (!node->as.if_stmt.else_block)
      return false;
    return blockAlwaysReturns(node->as.if_stmt.then_block) &&
              blockAlwaysReturns(node->as.if_stmt.else_block);
  }
  return false;
}

static mlir::Value emitCompoundScalarOp( mlir::OpBuilder &builder, mlir::Location loc, AssignOp op,
    mlir::Value oldVal, mlir::Value newVal, mlir::Type targetElemTy, MLIRGenImpl &gen) {

  mlir::Value combinedVal;

  if (op == ASSIGN_MOD) {
    combinedVal = builder.create<mlir::arith::RemSIOp>(loc, oldVal, newVal);
  } else if (op == ASSIGN_AND) {
    combinedVal = builder.create<mlir::arith::AndIOp>(loc, oldVal, newVal);
  } else if (op == ASSIGN_OR) {
    combinedVal = builder.create<mlir::arith::OrIOp>(loc, oldVal, newVal);
  } else if (op == ASSIGN_XOR) {
    combinedVal = builder.create<mlir::arith::XOrIOp>(loc, oldVal, newVal);
  } else {
    bool isFp = targetElemTy.isF32() || newVal.getType().isF32();
    if (isFp) {
      if (oldVal.getType().isInteger())
        oldVal = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), oldVal);
      if (newVal.getType().isInteger())
        newVal = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), newVal);
    }

    switch (op) {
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
  }

  return gen.castType(loc, combinedVal, targetElemTy);
}

enum class DomainOpKind { Add, Sub, Mul, Div, BitAnd, BitOr, BitXOr };

static mlir::Value emitDomainOp(mlir::OpBuilder &builder, mlir::Location loc, DomainOpKind kind, mlir::Type resTy,
                                mlir::Value lhs, mlir::Value rhs) {
  switch (kind) {
  case DomainOpKind::Add:
    return builder.create<mlir::imageflow::AddOp>(loc, resTy, lhs, rhs);
  case DomainOpKind::Sub:
    return builder.create<mlir::imageflow::SubOp>(loc, resTy, lhs, rhs);
  case DomainOpKind::Mul:
    return builder.create<mlir::imageflow::MulOp>(loc, resTy, lhs, rhs);
  case DomainOpKind::Div:
    return builder.create<mlir::imageflow::DivOp>(loc, resTy, lhs, rhs);
  case DomainOpKind::BitAnd:
    return builder.create<mlir::imageflow::AndOp>(loc, resTy, lhs, rhs);
  case DomainOpKind::BitOr:
    return builder.create<mlir::imageflow::OrOp>(loc, resTy, lhs, rhs);
  case DomainOpKind::BitXOr:
    return builder.create<mlir::imageflow::XOrOp>(loc, resTy, lhs, rhs);
  }
  return nullptr;
}

static mlir::Value emitCompoundDomainOp(mlir::OpBuilder &builder, mlir::Location loc,AssignOp op,
                                        mlir::Value lhs, mlir::Value rhs) {
  DomainOpKind kind;
  switch (op) {
  case ASSIGN_ADD: kind = DomainOpKind::Add; break;
  case ASSIGN_SUB: kind = DomainOpKind::Sub; break;
  case ASSIGN_MUL: kind = DomainOpKind::Mul; break;
  case ASSIGN_DIV: kind = DomainOpKind::Div; break;
  case ASSIGN_AND: kind = DomainOpKind::BitAnd; break;
  case ASSIGN_OR:  kind = DomainOpKind::BitOr; break;
  case ASSIGN_XOR: kind = DomainOpKind::BitXOr; break;
  default: return nullptr;
  }
  return emitDomainOp(builder, loc, kind, lhs.getType(), lhs, rhs);
}

static mlir::Value emitDomainIncDec(mlir::OpBuilder &builder, mlir::Location loc,
                                    mlir::Value val, bool isInc) {
  mlir::Value c1 = builder.create<mlir::arith::ConstantIntOp>(loc, 1, 32);
  if (isInc)
    return builder.create<mlir::imageflow::AddOp>(loc, val.getType(), val, c1);
  return builder.create<mlir::imageflow::SubOp>(loc, val.getType(), val, c1);
}

static mlir::Value emitScalarIncDec(mlir::OpBuilder &builder, mlir::Location loc,
                                    mlir::Value oldVal, bool isInc) {
  mlir::Type ty = oldVal.getType();
  mlir::Value c1 = builder.create<mlir::arith::ConstantOp>(loc, builder.getOneAttr(ty));
  if (isInc)
    return ty.isF32() ? mlir::Value(builder.create<mlir::arith::AddFOp>(loc, oldVal, c1))
                      : mlir::Value(builder.create<mlir::arith::AddIOp>(loc, oldVal, c1));
  return ty.isF32() ? mlir::Value(builder.create<mlir::arith::SubFOp>(loc, oldVal, c1))
                    : mlir::Value(builder.create<mlir::arith::SubIOp>(loc, oldVal, c1));
}


MLIRGenImpl::MLIRGenImpl(mlir::MLIRContext &ctx, llvm::StringRef sourceFile)
    : context(ctx), builder(&ctx), sourceFilename(sourceFile.str()) {
  theModule = mlir::ModuleOp::create(builder.getUnknownLoc());
}

mlir::Location MLIRGenImpl::getLoc(SourceLoc loc) {
  return mlir::FileLineColLoc::get(builder.getStringAttr(sourceFilename),
                                   loc.first_line > 0 ? loc.first_line : 1,
                                   loc.first_column > 0 ? loc.first_column : 1);
}

void MLIRGenImpl::emitError(SourceLoc loc, const llvm::Twine &message) {
  errorCount++;
  mlir::emitError(getLoc(loc), message);
}

mlir::Value MLIRGenImpl::createAlloca(mlir::Location loc, mlir::Type elemType) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  if (currentFuncOp && !currentFuncOp.getBody().empty()) {
    builder.setInsertionPointToStart(&currentFuncOp.getBody().front());
  }
  auto memrefType = mlir::MemRefType::get({1}, elemType);
  return builder.create<mlir::memref::AllocaOp>(loc, memrefType);
}

mlir::Value MLIRGenImpl::createAlloca(mlir::Location loc, mlir::MemRefType memrefType) {
  mlir::OpBuilder::InsertionGuard guard(builder);
  if (currentFuncOp && !currentFuncOp.getBody().empty()) {
    builder.setInsertionPointToStart(&currentFuncOp.getBody().front());
  }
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
    llvm::SmallVector<int64_t, 4> shape;
    AstNode *curr = typeNode;
    while (curr && is_array(curr)) {
      int64_t sz = curr->as.type.array_size;
      shape.push_back(sz > 0 ? sz : mlir::ShapedType::kDynamic);
      curr = curr->as.type.element_type;
    }
    mlir::Type baseElemType = convertType(curr);
    if (!baseElemType || llvm::isa<mlir::NoneType>(baseElemType))
      return builder.getNoneType();
    return mlir::MemRefType::get(shape, baseElemType);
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

void MLIRGenImpl::declareVariable(llvm::StringRef name, VarKind kind, mlir::Value val, mlir::Type type) {
  if (!scopes.empty()) {
    mlir::Type varType = type ? type : (val ? val.getType() : nullptr);
    scopes.back()[name] = {kind, val, varType};
  }
}

bool MLIRGenImpl::isSsaVar(llvm::StringRef name) {
  if (auto *info = lookupVariable(name))
    return info->kind == VarKind::SSAVariable;
  return false;
}

void MLIRGenImpl::recordStringVariable(llvm::StringRef name, const std::string &value) {
  stringTable[name] = value;
}

std::string MLIRGenImpl::getStringValue(AstNode *expr) {
  if (!expr)
    return "";
  if (expr->kind == AST_LITERAL_STRING)
    return expr->as.literal_string.value ? expr->as.literal_string.value : "";
  if (expr->kind == AST_LVALUE_ID && expr->as.lvalue_id.name) {
    auto it = stringTable.find(expr->as.lvalue_id.name);
    if (it != stringTable.end())
      return it->second;
  }
  return "";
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

  mlir::Type srcTy = val.getType();

  // MemRef to MemRef cast
  if (llvm::isa<mlir::MemRefType>(srcTy) && llvm::isa<mlir::MemRefType>(targetTy))
    return builder.create<mlir::memref::CastOp>(loc, targetTy, val);

  // Cast to boolean (i1) - non zero is 1 (true) and zero is 0 (false)
  if (targetTy.isInteger(1)) {
    if (srcTy.isInteger()) {
      mlir::Value zero = builder.create<mlir::arith::ConstantOp>(loc, builder.getZeroAttr(srcTy));
      return builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, val, zero);
    } else if (srcTy.isF32()) {
      mlir::Value zero = builder.create<mlir::arith::ConstantOp>(loc, builder.getZeroAttr(srcTy));
      return builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::UNE, val, zero);
    }
  }

  // Cast from boolean (i1) to Float (f32)
  if (srcTy.isInteger(1) && targetTy.isF32()) {
    mlir::Value asI32 = builder.create<mlir::arith::ExtUIOp>(loc, builder.getI32Type(), val);
    return builder.create<mlir::arith::SIToFPOp>(loc, targetTy, asI32);
  }

  // Cast from boolean (i1) to any other integer
  if (srcTy.isInteger(1) && targetTy.isInteger()) {
    return builder.create<mlir::arith::ExtUIOp>(loc, targetTy, val);
  }

  // Integer to Float
  if (srcTy.isInteger() && targetTy.isF32())
    return builder.create<mlir::arith::SIToFPOp>(loc, targetTy, val);

  // Float to Integer
  if (srcTy.isF32() && targetTy.isInteger()) {
    if (targetTy.isInteger(32)) {
      return builder.create<mlir::arith::FPToSIOp>(loc, targetTy, val);
    }
    mlir::Value i32Val = builder.create<mlir::arith::FPToSIOp>(loc, builder.getI32Type(), val);
    return castType(loc, i32Val, targetTy);
  }

  // Integer to Integer bitwidth adjustment
  if (srcTy.isInteger() && targetTy.isInteger()) {
    unsigned srcW = srcTy.getIntOrFloatBitWidth();
    unsigned dstW = targetTy.getIntOrFloatBitWidth();
    if (srcW < dstW)
      return builder.create<mlir::arith::ExtSIOp>(loc, targetTy, val);
    else if (srcW > dstW)
      return builder.create<mlir::arith::TruncIOp>(loc, targetTy, val);
    return val;
  }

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

  // Traverse global variable declarations
  globalVariables.clear();
  stringLiteralGlobals.clear();

  llvm::SmallVector<AstNode *, 16> allGlobalDecls;
  AstNodeList *decls = program->as.program.declarations;
  while (decls) {
    if (decls->node && decls->node->kind == AST_VAR_DECL) {
      allGlobalDecls.push_back(decls->node);
    }
    decls = decls->next;
  }

  builder.setInsertionPointToStart(theModule.getBody());
  for (AstNode *varNode : allGlobalDecls) {
    const char *varName = varNode->as.var_decl.name;
    auto loc = getLoc(varNode->loc);
    AstNode *typeNode = varNode->as.var_decl.type;

    if (is_image(typeNode) || is_kernel(typeNode)) {
      if (mlir::failed(generateImageGlobalGetter(varNode)))
        return nullptr;
      globalVariables.push_back({varName, mlir::MemRefType(), VarKind::SSAVariable, varNode, convertType(typeNode)});
    } else if (is_string(typeNode)) {
      int64_t strLen = 1;
      if (varNode->as.var_decl.init_expr && varNode->as.var_decl.init_expr->kind == AST_LITERAL_STRING &&
          varNode->as.var_decl.init_expr->as.literal_string.value) {
        strLen = (int64_t)(strlen(varNode->as.var_decl.init_expr->as.literal_string.value) + 1);
      }
      auto strMemTy = mlir::MemRefType::get({strLen}, builder.getI8Type());
      builder.create<mlir::memref::GlobalOp>(
          loc, varName, builder.getStringAttr("private"),
          strMemTy, builder.getUnitAttr(), false, nullptr);
      globalVariables.push_back({varName, strMemTy, VarKind::SSAVariable, varNode, strMemTy});
    } else if (is_array(typeNode)) {
      mlir::Type elemType = convertType(typeNode->as.type.element_type);
      llvm::SmallVector<int64_t, 4> shape;
      AstNode *curr = typeNode;
      while (curr && is_array(curr)) {
        int64_t sz = curr->as.type.array_size;
        if (sz <= 0 && varNode->as.var_decl.init_expr && varNode->as.var_decl.init_expr->kind == AST_ARRAY)
          sz = varNode->as.var_decl.init_expr->as.array.size;
        shape.push_back(sz > 0 ? sz : 1);
        curr = curr->as.type.element_type;
      }
      auto arrMemTy = mlir::MemRefType::get(shape, elemType);
      builder.create<mlir::memref::GlobalOp>(
          loc, varName, builder.getStringAttr("private"),
          arrMemTy, builder.getUnitAttr(), false, nullptr);
      globalVariables.push_back({varName, arrMemTy, VarKind::ArraySlot, varNode, elemType});
    } else {
      mlir::Type varType = convertType(typeNode);
      auto memTy = mlir::MemRefType::get({1}, varType);
      builder.create<mlir::memref::GlobalOp>(
          loc, varName, builder.getStringAttr("private"),
          memTy, builder.getUnitAttr(), false, nullptr);
      globalVariables.push_back({varName, memTy, VarKind::ScalarSlot, varNode, varType});
    }
  }

  if (!allGlobalDecls.empty()) {
    if (mlir::failed(generateInitGlobals(allGlobalDecls)))
      return nullptr;
  }

  // pre declare functions to allow forward calls and recursion
  decls = program->as.program.declarations;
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

mlir::LogicalResult MLIRGenImpl::generateFunction(AstNode *fnNode) {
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

    if (theModule.lookupSymbol<mlir::func::FuncOp>("__init_globals")) {
      builder.create<mlir::func::CallOp>(loc, "__init_globals", mlir::TypeRange{});
    }

    // Instantiate global variables declared before function
    int64_t fnLine = fnNode->loc.first_line;
    bindGlobalVariables(loc, fnLine);

    AstNodeList *p = fnNode->as.function_decl.params;
    for (auto arg : entryBlock->getArguments()) {
      if (!p || !p->node)
        break;
      const char *paramName = p->node->as.param.name;
      if (llvm::isa<mlir::imageflow::ImageType, mlir::imageflow::PixelType, mlir::imageflow::KernelType>(arg.getType())) {
        declareVariable(paramName, VarKind::SSAVariable, arg);
      } else if (llvm::isa<mlir::MemRefType>(arg.getType())) {
        if (is_string(p->node->as.param.type)) {
          declareVariable(paramName, VarKind::SSAVariable, arg, arg.getType());
        } else {
          declareVariable(paramName, VarKind::ArraySlot, arg);
        }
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
      }
    }

    exitScope();
    return mlir::success();
}

bool MLIRGenImpl::isStringMemRef(mlir::Type t) {
  if (auto mem = llvm::dyn_cast_if_present<mlir::MemRefType>(t))
    return mem.getElementType().isInteger(8);
  return false;
}

void MLIRGenImpl::storeStringBytes(mlir::Location loc, mlir::Value slot, llvm::StringRef str, int64_t maxLen) {
  int64_t copyLen = maxLen > 0 ? std::min((int64_t)str.size(), maxLen - 1) : (int64_t)str.size();
  for (int64_t idx = 0; idx < copyLen; ++idx) {
    mlir::Value cIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, idx);
    mlir::Value bVal = builder.create<mlir::arith::ConstantIntOp>(loc, (int64_t)str[idx], 8);
    builder.create<mlir::memref::StoreOp>(loc, bVal, slot, mlir::ValueRange{cIdx});
  }
  mlir::Value cTerm = builder.create<mlir::arith::ConstantIndexOp>(loc, copyLen);
  mlir::Value b0 = builder.create<mlir::arith::ConstantIntOp>(loc, 0, 8);
  builder.create<mlir::memref::StoreOp>(loc, b0, slot, mlir::ValueRange{cTerm});
}

void MLIRGenImpl::appendYield(mlir::Location loc, mlir::ValueRange yields) {
  mlir::Block *currB = builder.getBlock();
  if (currB && (currB->empty() || !currB->back().hasTrait<mlir::OpTrait::IsTerminator>())) {
    if (yields.empty()) {
      builder.create<mlir::scf::YieldOp>(loc);
    } else {
      builder.create<mlir::scf::YieldOp>(loc, yields);
    }
  }
}

llvm::SmallVector<mlir::Value, 4> MLIRGenImpl::getSsaValues(const llvm::SmallVectorImpl<std::string> &names) {
  llvm::SmallVector<mlir::Value, 4> vals;
  vals.reserve(names.size());
  for (const auto &name : names) {
    if (auto *var = lookupVariable(name)) {
      if (var->value) {
        vals.push_back(var->value);
      } else {
        emitError({1, 1, 1, 1}, "Variable '" + llvm::Twine(name) + "' used before being initialized");
      }
    }
  }
  return vals;
}

void MLIRGenImpl::setSsaValues(const llvm::SmallVectorImpl<std::string> &names, mlir::ValueRange values) {
  assert(names.size() == values.size() && "Size mismatch");
  for (size_t i = 0; i < names.size(); ++i) {
    if (auto *var = lookupVariable(names[i]))
      var->value = values[i];
  }
}

void MLIRGenImpl::collectAssignedVariables(
    AstNode *node, std::vector<llvm::DenseSet<llvm::StringRef>> &localScopeStack,
    llvm::DenseSet<llvm::StringRef> &assignedOuterVars) {
  if (!node) return;

  auto markAssigned = [&](llvm::StringRef name) {
    if (name.empty()) return;
    for (const auto &scope : localScopeStack) {
      if (scope.count(name))
        return;
    }
    assignedOuterVars.insert(name);
  };

  switch (node->kind) {
  case AST_BLOCK: {
    localScopeStack.emplace_back();
    for (AstNodeList *stmts = node->as.block.stmts; stmts; stmts = stmts->next) {
      collectAssignedVariables(stmts->node, localScopeStack, assignedOuterVars);
    }
    localScopeStack.pop_back();
    break;
  }
  case AST_VAR_DECL: {
    const char *name = node->as.var_decl.name;
    if (name && !localScopeStack.empty()) {
      localScopeStack.back().insert(name);
    }
    if (node->as.var_decl.init_expr)
      collectAssignedVariables(node->as.var_decl.init_expr, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_ASSIGN: {
    AstNode *target = node->as.assign.target;
    if (target) {
      if (target->kind == AST_LVALUE_ID && target->as.lvalue_id.name) {
        markAssigned(target->as.lvalue_id.name);
      } else {
        collectAssignedVariables(target, localScopeStack, assignedOuterVars);
      }
    }
    if (node->as.assign.value)
      collectAssignedVariables(node->as.assign.value, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_EXPR_STMT: {
    collectAssignedVariables(node->as.expr_stmt.expr, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_UNARY_EXPR: {
    UnaryOp op = node->as.unary_expr.op;
    if (op == UNOP_PRE_INC || op == UNOP_POST_INC || op == UNOP_PRE_DEC || op == UNOP_POST_DEC) {
      AstNode *operand = node->as.unary_expr.operand;
      if (operand) {
        if (operand->kind == AST_LVALUE_ID && operand->as.lvalue_id.name) {
          markAssigned(operand->as.lvalue_id.name);
        } else if (operand->kind == AST_INDEX) {
          llvm::SmallVector<AstNode *, 4> idxNodes;
          AstNode *base = collectIndices(operand, idxNodes);
          if (base && base->kind == AST_LVALUE_ID && base->as.lvalue_id.name) {
            markAssigned(base->as.lvalue_id.name);
          }
        }
      }
    }
    if (node->as.unary_expr.operand)
      collectAssignedVariables(node->as.unary_expr.operand, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_BINARY_EXPR: {
    collectAssignedVariables(node->as.binary_expr.left, localScopeStack, assignedOuterVars);
    collectAssignedVariables(node->as.binary_expr.right, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_CALL: {
    for (AstNodeList *args = node->as.call.args; args; args = args->next) {
      if (args->node)
        collectAssignedVariables(args->node, localScopeStack, assignedOuterVars);
    }
    break;
  }
  case AST_INDEX: {
    collectAssignedVariables(node->as.index.base, localScopeStack, assignedOuterVars);
    collectAssignedVariables(node->as.index.index, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_CAST: {
    collectAssignedVariables(node->as.cast.operand, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_ARRAY: {
    for (AstNodeList *elems = node->as.array.elements; elems; elems = elems->next) {
      if (elems->node)
        collectAssignedVariables(elems->node, localScopeStack, assignedOuterVars);
    }
    break;
  }
  case AST_KERNEL_CONSTRUCTOR: {
    collectAssignedVariables(node->as.kernel_constructor.matrix, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_RETURN: {
    if (node->as.return_stmt.expr)
      collectAssignedVariables(node->as.return_stmt.expr, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_IF: {
    if (node->as.if_stmt.cond)
      collectAssignedVariables(node->as.if_stmt.cond, localScopeStack, assignedOuterVars);
    collectAssignedVariables(node->as.if_stmt.then_block, localScopeStack, assignedOuterVars);
    if (node->as.if_stmt.else_block)
      collectAssignedVariables(node->as.if_stmt.else_block, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_FOR: {
    localScopeStack.emplace_back();
    if (node->as.for_stmt.init)
      collectAssignedVariables(node->as.for_stmt.init, localScopeStack, assignedOuterVars);
    if (node->as.for_stmt.cond)
      collectAssignedVariables(node->as.for_stmt.cond, localScopeStack, assignedOuterVars);
    if (node->as.for_stmt.body)
      collectAssignedVariables(node->as.for_stmt.body, localScopeStack, assignedOuterVars);
    if (node->as.for_stmt.update)
      collectAssignedVariables(node->as.for_stmt.update, localScopeStack, assignedOuterVars);
    localScopeStack.pop_back();
    break;
  }
  case AST_WHILE: {
    if (node->as.while_stmt.cond)
      collectAssignedVariables(node->as.while_stmt.cond, localScopeStack, assignedOuterVars);
    if (node->as.while_stmt.body)
      collectAssignedVariables(node->as.while_stmt.body, localScopeStack, assignedOuterVars);
    break;
  }
  default:
    break;
  }
}

SsaVariableList MLIRGenImpl::collectModifiedSsaVars(const llvm::SmallVectorImpl<AstNode *> &nodes) {
  SsaVariableList result;
  llvm::DenseSet<llvm::StringRef> assignedOuterVars;
  std::vector<llvm::DenseSet<llvm::StringRef>> localScopeStack;

  for (auto *node : nodes) {
    if (node)
      collectAssignedVariables(node, localScopeStack, assignedOuterVars);
  }

  for (auto varName : assignedOuterVars) {
    if (auto *info = lookupVariable(varName)) {
      if (info->kind == VarKind::SSAVariable) {
        if (!info->value) {
          emitError(nodes.empty() ? SourceLoc{1, 1, 1, 1} : nodes[0]->loc,
                    "Variable '" + varName + "' is branched or modified without being initialized.");
          continue;
        }
        result.names.push_back(varName.str());
        result.types.push_back(info->value.getType());
        result.values.push_back(info->value);
      }
    }
  }
  return result;
}

mlir::LogicalResult MLIRGenImpl::generateConditionalStatement(AstNode *stmt, mlir::Value active) {
  auto loc = getLoc(stmt->loc);
  llvm::SmallVector<AstNode *, 1> stmtNodes{stmt};
  SsaVariableList modifiedVars = collectModifiedSsaVars(stmtNodes);

  if (modifiedVars.empty()) {
    auto ifOp = builder.create<mlir::scf::IfOp>(loc, active, false);
    builder.setInsertionPointToStart(ifOp.thenBlock());
    if (mlir::failed(generateStatement(stmt)))
      return mlir::failure();
    appendYield(loc);
    builder.setInsertionPointAfter(ifOp);
  } else {
    llvm::SmallVector<mlir::Value, 4> preIfSsa = modifiedVars.values;
    auto ifOp = builder.create<mlir::scf::IfOp>(loc, modifiedVars.types, active, true /* hasElse */);
    builder.setInsertionPointToStart(ifOp.thenBlock());
    if (mlir::failed(generateStatement(stmt)))
      return mlir::failure();
    appendYield(loc, getSsaValues(modifiedVars.names));

    builder.setInsertionPointToStart(ifOp.elseBlock());
    builder.create<mlir::scf::YieldOp>(loc, preIfSsa);

    builder.setInsertionPointAfter(ifOp);
    setSsaValues(modifiedVars.names, ifOp.getResults());
  }
  return mlir::success();
}

mlir::LogicalResult MLIRGenImpl::generateLoop(mlir::Location loc,
    AstNode *condNode, AstNode *bodyNode, AstNode *updateNode,
    const llvm::SmallVectorImpl<AstNode *> &nodesToScan) {

  SsaVariableList loopVars = collectModifiedSsaVars(nodesToScan);

  bool hasBC = hasBreakOrContinue(bodyNode);
  mlir::Value breakFlag, activeFlag, cTrue;
  if (hasBC) {
    breakFlag = createAlloca(loc, builder.getI1Type());
    activeFlag = createAlloca(loc, builder.getI1Type());
    mlir::Value cFalse = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(false));
    cTrue = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(true));
    storeScalar(loc, cFalse, breakFlag);
    loopStack.push_back({breakFlag, activeFlag, (updateNode != nullptr), updateNode, true});
  }

  auto whileOp = builder.create<mlir::scf::WhileOp>(loc, loopVars.types, loopVars.values);

  // before block: condition evaluation and break check
  mlir::Block *beforeBlock = builder.createBlock(&whileOp.getBefore());

  for (auto ty : loopVars.types)
    beforeBlock->addArgument(ty, loc);
  builder.setInsertionPointToStart(beforeBlock);
  setSsaValues(loopVars.names, beforeBlock->getArguments());

  mlir::Value condVal;
  if (condNode) {
    condVal = generateExpression(condNode);
    if (!condVal) {
      if (hasBC) loopStack.pop_back();
      return mlir::failure();
    }
    if (condVal.getType() != builder.getI1Type()) {
      emitError(condNode->loc, "Condition in loop must be of boolean type.");
      if (hasBC) loopStack.pop_back();
      return mlir::failure();
    }
  } else {
    condVal = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(true));
  }

  mlir::Value loopCond = condVal;
  if (hasBC) {
    mlir::Value isBroken = loadScalar(loc, breakFlag);
    mlir::Value notBroken = builder.create<mlir::arith::XOrIOp>(loc, isBroken, cTrue);
    loopCond = builder.create<mlir::arith::AndIOp>(loc, condVal, notBroken);
  }
  builder.create<mlir::scf::ConditionOp>(loc, loopCond, beforeBlock->getArguments());

  // after block: loop body followed by update
  mlir::Block *afterBlock = builder.createBlock(&whileOp.getAfter());
  for (auto ty : loopVars.types)
    afterBlock->addArgument(ty, loc);

  builder.setInsertionPointToStart(afterBlock);
  setSsaValues(loopVars.names, afterBlock->getArguments());
  if (hasBC)
    storeScalar(loc, cTrue, activeFlag);

  if (bodyNode) {
    if (mlir::failed(generateBlock(bodyNode))) {
      if (hasBC) loopStack.pop_back();
      return mlir::failure();
    }
  }

  if (updateNode) {
    mlir::Block *afterB = builder.getBlock();
    if (afterB && (afterB->empty() || !afterB->back().hasTrait<mlir::OpTrait::IsTerminator>())) {
      if (hasBC) {
        mlir::Value currBroken = loadScalar(loc, breakFlag);
        mlir::Value notBrk = builder.create<mlir::arith::XOrIOp>(loc, currBroken, cTrue);
        auto ifUpd = builder.create<mlir::scf::IfOp>(loc, notBrk, false);
        builder.setInsertionPointToStart(ifUpd.thenBlock());
        if (updateNode->kind == AST_ASSIGN) {
          if (mlir::failed(generateStatement(updateNode))) {
            loopStack.pop_back();
            return mlir::failure();
          }
        } else {
          generateExpression(updateNode);
        }
        appendYield(loc);
        builder.setInsertionPointAfter(ifUpd);
      } else {
        if (updateNode->kind == AST_ASSIGN) {
          if (mlir::failed(generateStatement(updateNode))) {
            return mlir::failure();
          }
        } else {
          generateExpression(updateNode);
        }
      }
    }
  }

  appendYield(loc, getSsaValues(loopVars.names));

  if (hasBC) loopStack.pop_back();
  builder.setInsertionPointAfter(whileOp);
  setSsaValues(loopVars.names, whileOp.getResults());
  return mlir::success();
}

AstNode *MLIRGenImpl::collectIndices(AstNode *expr, llvm::SmallVectorImpl<AstNode *> &indices) {
  AstNode *curr = expr;
  llvm::SmallVector<AstNode *, 4> rev;
  while (curr && curr->kind == AST_INDEX) {
    rev.push_back(curr->as.index.index);
    curr = curr->as.index.base;
  }
  for (int i = (int)rev.size() - 1; i >= 0; --i) {
    indices.push_back(rev[i]);
  }
  return curr;
}

bool MLIRGenImpl::resolveIndexTarget(AstNode *expr, IndexTarget &target) {
  llvm::SmallVector<AstNode *, 4> idxNodes;
  AstNode *base = collectIndices(expr, idxNodes);
  if (!base || base->kind != AST_LVALUE_ID) {
    emitError(expr->loc, "Invalid indexing base.");
    return false;
  }
  VariableInfo *var = lookupVariable(base->as.lvalue_id.name);
  if (!var) {
    emitError(expr->loc, "Indexing on undefined variable: " + llvm::Twine(base->as.lvalue_id.name));
    return false;
  }
  target.var = var;
  target.slot = var->value;
  auto loc = getLoc(expr->loc);
  for (auto *ie : idxNodes) {
    mlir::Value iv = generateExpression(ie);
    if (!iv)
      return false;
    target.indices.push_back(builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), iv));
  }
  return true;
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
    AstNodeList *remainingStmts = stmts->next;
    stmts = stmts->next;
    if (!stmt)
      continue;

    mlir::Block *currB = builder.getBlock();
    if (currB) {
      auto ip = builder.getInsertionPoint();
      if (ip != currB->begin() && std::prev(ip)->hasTrait<mlir::OpTrait::IsTerminator>())
        break;
    }

    // handle AST_IF nodes having return statements
    if (stmt->kind == AST_IF) {
      bool thenRet = blockAlwaysReturns(stmt->as.if_stmt.then_block);
      bool elseRet = stmt->as.if_stmt.else_block && blockAlwaysReturns(stmt->as.if_stmt.else_block);

      if (thenRet || elseRet) {
        if (mlir::failed(generateReturningIf(stmt, remainingStmts, thenRet, elseRet)))
          return mlir::failure();
        break;
      }
    }

    if (!loopStack.empty() && loopStack.back().hasBreakContinue) {
      auto loc = getLoc(stmt->loc);
      mlir::Value active = loadScalar(loc, loopStack.back().activeFlag);
      if (mlir::failed(generateConditionalStatement(stmt, active)))
        return mlir::failure();
    } else {
      if (mlir::failed(generateStatement(stmt)))
        return mlir::failure();
    }

    if (stmt->kind == AST_RETURN || stmt->kind == AST_BREAK || stmt->kind == AST_CONTINUE)
      break;
  }
  return mlir::success();
}

mlir::LogicalResult MLIRGenImpl::generateReturningIf(AstNode *ifNode, 
                      AstNodeList *remainingStmts, bool thenRet, bool elseRet) {
  auto loc = getLoc(ifNode->loc);
  mlir::Value condVal = generateExpression(ifNode->as.if_stmt.cond);
  if (!condVal)
    return mlir::failure();

  if (condVal.getType() != builder.getI1Type()) {
    emitError(ifNode->loc, "Condition in 'if' statement must be of boolean type.");
    return mlir::failure();
  }

  mlir::Type retType = (currentFuncOp && currentFuncOp.getFunctionType().getNumResults() > 0)
                           ? currentFuncOp.getFunctionType().getResult(0) : nullptr;

  mlir::Type prevRetCtx = currentReturnContext;
  currentReturnContext = retType;

  auto ifOp = retType ? builder.create<mlir::scf::IfOp>(loc, retType, condVal, /*hasElse=*/true)
                      : builder.create<mlir::scf::IfOp>(loc, condVal, /*hasElse=*/true);

  auto generateBranch = [&](mlir::Block *block, AstNode *branchBlock, bool branchReturns) -> mlir::LogicalResult {
    builder.setInsertionPointToStart(block);
    if (branchBlock) {
      if (mlir::failed(generateBlock(branchBlock)))
        return mlir::failure();
    }
    if (!branchReturns && remainingStmts) {
      if (mlir::failed(generateStatements(remainingStmts)))
        return mlir::failure();
    }
    if (!retType) {
      appendYield(loc);
    }
    return mlir::success();
  };

  if (mlir::failed(generateBranch(ifOp.thenBlock(), ifNode->as.if_stmt.then_block, thenRet))) {
    currentReturnContext = prevRetCtx;
    return mlir::failure();
  }

  if (mlir::failed(generateBranch(ifOp.elseBlock(), ifNode->as.if_stmt.else_block, elseRet))) {
    currentReturnContext = prevRetCtx;
    return mlir::failure();
  }

  currentReturnContext = prevRetCtx;
  builder.setInsertionPointAfter(ifOp);

  mlir::Block *currB = builder.getBlock();
  bool atFuncRoot = currB && currB->getParentOp() == currentFuncOp;

  if (retType) {
    if (atFuncRoot) {
      builder.create<mlir::func::ReturnOp>(loc, ifOp.getResult(0));
    } else if (currentReturnContext == retType) {
      builder.create<mlir::scf::YieldOp>(loc, ifOp.getResult(0));
    } else {
      appendYield(loc);
    }
  } else {
    if (atFuncRoot) {
      builder.create<mlir::func::ReturnOp>(loc);
    } else {
      appendYield(loc);
    }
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
    if (is_string(stmt->as.var_decl.type)) {
      auto dynTy = mlir::MemRefType::get({mlir::ShapedType::kDynamic}, builder.getI8Type());
      if (stmt->as.var_decl.init_expr) {
        mlir::Value strVal = generateExpression(stmt->as.var_decl.init_expr);
        if (!strVal)
          return mlir::failure();
        strVal = castType(loc, strVal, dynTy);
        declareVariable(varName, VarKind::SSAVariable, strVal, dynTy);
        std::string sVal = getStringValue(stmt->as.var_decl.init_expr);
        if (!sVal.empty())
          recordStringVariable(varName, sVal);
      } else {
        declareVariable(varName, VarKind::SSAVariable, nullptr, dynTy);
      }
      return mlir::success();
    }

    if (is_array(stmt->as.var_decl.type)) {
      if (stmt->as.var_decl.init_expr) {
        mlir::Value arrVal = generateExpression(stmt->as.var_decl.init_expr);
        if (!arrVal)
          return mlir::failure();
        declareVariable(varName, VarKind::ArraySlot, arrVal);
        return mlir::success();
      }
      emitError(stmt->loc, "Array declaration requires initializer");
      return mlir::failure();
    }

    if (is_image(stmt->as.var_decl.type) || is_pixel(stmt->as.var_decl.type) || is_kernel(stmt->as.var_decl.type)) {
      mlir::Type domType = convertType(stmt->as.var_decl.type);
      if (stmt->as.var_decl.init_expr) {
        mlir::Value val = generateExpression(stmt->as.var_decl.init_expr);
        if (!val)
          return mlir::failure();
        declareVariable(varName, VarKind::SSAVariable, val, domType);
      } else {
        declareVariable(varName, VarKind::SSAVariable, nullptr, domType);
      }
      return mlir::success();
    }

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
    if (!target)
      return mlir::failure();

    mlir::Value newVal = generateExpression(stmt->as.assign.value);
    if (!newVal)
      return mlir::failure();

  if (target->kind == AST_LVALUE_ID) {
    const char *idName = target->as.lvalue_id.name;
    VariableInfo *var = lookupVariable(idName);
    if (!var) {
      emitError(target->loc, "Undefined variable: " + llvm::Twine(idName));
      return mlir::failure();
    }

    GlobalVarInfo *globalInfo = findGlobalVar(idName);

    if (var->kind == VarKind::SSAVariable) {
      if (stmt->as.assign.op == ASSIGN_PLAIN) {
        if (isStringMemRef(var->type)) {
          newVal = castType(loc, newVal, var->type);
          std::string sVal = getStringValue(stmt->as.assign.value);
          if (!sVal.empty())
            recordStringVariable(idName, sVal);

          if (globalInfo && isStringMemRef(globalInfo->type) && !sVal.empty()) {
            auto strSlot = builder.create<mlir::memref::GetGlobalOp>(loc, globalInfo->type, idName);
            int64_t maxLen = globalInfo->type.getDimSize(0);
            storeStringBytes(loc, strSlot, sVal, maxLen);
          }
        }

        var->value = newVal;
        return mlir::success();
      } else {
        mlir::Value oldVal = var->value;
        mlir::Value combinedVal = emitCompoundDomainOp(builder, loc, stmt->as.assign.op, oldVal, newVal);
        if (!combinedVal) {
          emitError(target->loc, "Unsupported compound assignment operator on domain type.");
          return mlir::failure();
        }
        var->value = combinedVal;
        return mlir::success();
      }
    }

    if (var->kind == VarKind::ArraySlot) {
      if (stmt->as.assign.op == ASSIGN_PLAIN) {
        builder.create<mlir::memref::CopyOp>(loc, newVal, var->value);
        return mlir::success();
      } else {
        emitError(target->loc, "Compound assignment not supported on arrays.");
        return mlir::failure();
      }
    }

    mlir::Value slot = var->value;
    auto memTy = llvm::cast<mlir::MemRefType>(slot.getType());
    mlir::Type slotElemTy = memTy.getElementType();

    if (stmt->as.assign.op == ASSIGN_PLAIN) {
      newVal = castType(loc, newVal, slotElemTy);
      storeScalar(loc, newVal, slot);
    } else {
      mlir::Value oldVal = loadScalar(loc, slot);
      mlir::Value combinedVal;
      if (llvm::isa<mlir::imageflow::PixelType>(slotElemTy)) {
        combinedVal = emitCompoundDomainOp(builder, loc, stmt->as.assign.op, oldVal, newVal);
      } else {
        combinedVal = emitCompoundScalarOp(
            builder, loc, stmt->as.assign.op, oldVal, newVal, slotElemTy, *this);
      }
      storeScalar(loc, combinedVal, slot);
    }
    return mlir::success();
    } else if (target->kind == AST_INDEX) {
      IndexTarget it;
      if (!resolveIndexTarget(target, it))
        return mlir::failure();
      mlir::Value slot = it.slot;
      auto &idxVals = it.indices;

      // Target is an Image: img[r][c]
      if (llvm::isa<mlir::imageflow::ImageType>(slot.getType())) {
        if (idxVals.size() != 2) {
          emitError(target->loc, "Image indexing requires exactly 2 indices [row][col].");
          return mlir::failure();
        }
        if (stmt->as.assign.op == ASSIGN_PLAIN) {
          builder.create<mlir::imageflow::WritePixelOp>(loc, slot, idxVals[0], idxVals[1], newVal);
        } else {
          mlir::Value oldPixel = builder.create<mlir::imageflow::ReadPixelOp>(
              loc, builder.getType<mlir::imageflow::PixelType>(), slot, idxVals[0], idxVals[1]);
          mlir::Value combinedPixel = emitCompoundDomainOp(builder, loc, stmt->as.assign.op, oldPixel, newVal);
          if (!combinedPixel) {
            emitError(target->loc, "Unsupported compound operator on image pixel.");
            return mlir::failure();
          }
          builder.create<mlir::imageflow::WritePixelOp>(loc, slot, idxVals[0], idxVals[1], combinedPixel);
        }
        return mlir::success();
      }

      // Target is an Array (MemRefType)
      auto memTy = llvm::cast<mlir::MemRefType>(slot.getType());
      mlir::Type elemTy = memTy.getElementType();
      if (stmt->as.assign.op == ASSIGN_PLAIN) {
        newVal = castType(loc, newVal, elemTy);
        builder.create<mlir::memref::StoreOp>(loc, newVal, slot, idxVals);
      } else {
        mlir::Value oldVal = builder.create<mlir::memref::LoadOp>(loc, slot, idxVals);
        mlir::Value combinedVal;
        if (llvm::isa<mlir::imageflow::PixelType>(elemTy)) {
          combinedVal = emitCompoundDomainOp(builder, loc, stmt->as.assign.op, oldVal, newVal);
          if (!combinedVal) {
            emitError(target->loc, "Unsupported compound operator on pixel array element.");
            return mlir::failure();
          }
        } else {
          combinedVal = emitCompoundScalarOp(
              builder, loc, stmt->as.assign.op, oldVal, newVal, elemTy, *this);
        }
        builder.create<mlir::memref::StoreOp>(loc, combinedVal, slot, idxVals);
      }
      return mlir::success();
    }

  emitError(target->loc, "Unsupported assignment target kind.");
  return mlir::failure();
}

  case AST_EXPR_STMT: {
    if (stmt->as.expr_stmt.expr) {
      int prevErrors = errorCount;
      generateExpression(stmt->as.expr_stmt.expr);
      if (errorCount > prevErrors)
        return mlir::failure();
    }
    return mlir::success();
  }

  case AST_IF: {
    mlir::Value condVal = generateExpression(stmt->as.if_stmt.cond);
    if (!condVal)
      return mlir::failure();

    if (condVal.getType() != builder.getI1Type()) {
      emitError(stmt->loc, "Condition in 'if' statement must be of boolean type.");
      return mlir::failure();
    }

    llvm::SmallVector<AstNode *, 2> ifBranches;
    if (stmt->as.if_stmt.then_block)
      ifBranches.push_back(stmt->as.if_stmt.then_block);
    if (stmt->as.if_stmt.else_block)
      ifBranches.push_back(stmt->as.if_stmt.else_block);

    SsaVariableList ssaVars = collectModifiedSsaVars(ifBranches);

    if (ssaVars.empty()) {
      bool hasElse = (stmt->as.if_stmt.else_block != nullptr);
      auto ifOp = builder.create<mlir::scf::IfOp>(loc, condVal, hasElse);

      builder.setInsertionPointToStart(ifOp.thenBlock());
      if (mlir::failed(generateBlock(stmt->as.if_stmt.then_block)))
        return mlir::failure();
      appendYield(loc);

      if (hasElse) {
        builder.setInsertionPointToStart(ifOp.elseBlock());
        if (mlir::failed(generateBlock(stmt->as.if_stmt.else_block)))
          return mlir::failure();
        appendYield(loc);
      }

      builder.setInsertionPointAfter(ifOp);
      return mlir::success();
    }

    llvm::SmallVector<mlir::Value, 4> preIfSsa = ssaVars.values;
    auto ifOp = builder.create<mlir::scf::IfOp>(loc, ssaVars.types, condVal, true);

    // if then branch
    builder.setInsertionPointToStart(ifOp.thenBlock());
    if (mlir::failed(generateBlock(stmt->as.if_stmt.then_block)))
      return mlir::failure();
    appendYield(loc, getSsaValues(ssaVars.names));

    // else branch: restore previous if values before running else
    setSsaValues(ssaVars.names, preIfSsa);
    builder.setInsertionPointToStart(ifOp.elseBlock());
    if (stmt->as.if_stmt.else_block) {
      if (mlir::failed(generateBlock(stmt->as.if_stmt.else_block)))
        return mlir::failure();
    }
    appendYield(loc, getSsaValues(ssaVars.names));

    builder.setInsertionPointAfter(ifOp);
    setSsaValues(ssaVars.names, ifOp.getResults());
    return mlir::success();
  }

  case AST_WHILE: {
    llvm::SmallVector<AstNode *, 1> loopNodes;
    if (stmt->as.while_stmt.body)
      loopNodes.push_back(stmt->as.while_stmt.body);
    return generateLoop(loc, stmt->as.while_stmt.cond, stmt->as.while_stmt.body, nullptr, loopNodes);
  }

  case AST_FOR: {
    ScopeGuard forScope(*this);
    if (stmt->as.for_stmt.init) {
      if (mlir::failed(generateStatement(stmt->as.for_stmt.init)))
        return mlir::failure();
    }

    llvm::SmallVector<AstNode *, 2> loopNodes;
    if (stmt->as.for_stmt.body)
      loopNodes.push_back(stmt->as.for_stmt.body);
    if (stmt->as.for_stmt.update)
      loopNodes.push_back(stmt->as.for_stmt.update);

    return generateLoop(loc, stmt->as.for_stmt.cond, stmt->as.for_stmt.body,
                        stmt->as.for_stmt.update, loopNodes);
  }

  case AST_BREAK: {
    if (loopStack.empty()) {
      emitError(stmt->loc, "'break' statement outside loop");
      return mlir::failure();
    }
    mlir::Value cTrue = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(true));
    mlir::Value cFalse = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(false));
    storeScalar(loc, cTrue, loopStack.back().breakFlag);
    storeScalar(loc, cFalse, loopStack.back().activeFlag);
    return mlir::success();
  }

  case AST_CONTINUE: {
    if (loopStack.empty()) {
      emitError(stmt->loc, "'continue' statement outside loop");
      return mlir::failure();
    }
    mlir::Value cFalse = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(false));
    storeScalar(loc, cFalse, loopStack.back().activeFlag);
    return mlir::success();
  }

  case AST_RETURN: {
    mlir::Value retVal = nullptr;
    if (stmt->as.return_stmt.expr) {
      retVal = generateExpression(stmt->as.return_stmt.expr);
      if (!retVal)
        return mlir::failure();

      mlir::Type expectedTy = currentReturnContext ? currentReturnContext
                                  : (currentFuncOp && currentFuncOp.getFunctionType().getNumResults() > 0
                                         ? currentFuncOp.getFunctionType().getResult(0) : nullptr);
      if (expectedTy) {
        retVal = castType(loc, retVal, expectedTy);
      }
    }

    if (currentReturnContext) {
      if (retVal) {
        builder.create<mlir::scf::YieldOp>(loc, retVal);
      } else {
        appendYield(loc);
      }
    } else {
      mlir::Block *currB = builder.getBlock();
      bool insideRegion = currB && currB->getParentOp() != currentFuncOp;
      if (insideRegion) {
        appendYield(loc);
      } else {
        if (retVal)
          builder.create<mlir::func::ReturnOp>(loc, retVal);
        else
          builder.create<mlir::func::ReturnOp>(loc);
      }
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
    const char *strVal = expr->as.literal_string.value ? expr->as.literal_string.value : "";
    size_t len = strlen(strVal);
    int64_t totalBytes = static_cast<int64_t>(len + 1);
    auto staticMemRefTy = mlir::MemRefType::get({totalBytes}, builder.getI8Type());
    auto dynMemRefTy = mlir::MemRefType::get({mlir::ShapedType::kDynamic}, builder.getI8Type());

    std::string symName;
    auto it = stringLiteralGlobals.find(strVal);
    if (it != stringLiteralGlobals.end()) {
      symName = it->second;
    } else {
      symName = "__str_lit_" + std::to_string(stringLiteralGlobals.size());
      stringLiteralGlobals[strVal] = symName;

      llvm::SmallVector<char, 16> bytes(strVal, strVal + len + 1);
      auto tensorTy = mlir::RankedTensorType::get({totalBytes}, builder.getI8Type());
      auto initAttr = mlir::DenseElementsAttr::get(tensorTy, llvm::ArrayRef<char>(bytes));

      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(theModule.getBody());
      builder.create<mlir::memref::GlobalOp>(
          loc, symName, builder.getStringAttr("private"),
          staticMemRefTy, initAttr, /*constant=*/true, nullptr);
    }

    mlir::Value getGlobal = builder.create<mlir::memref::GetGlobalOp>(loc, staticMemRefTy, symName);
    return builder.create<mlir::memref::CastOp>(loc, dynMemRefTy, getGlobal);
  }

  case AST_ARRAY: {
    AstNodeList *elems = expr->as.array.elements;
    if (!elems) {
      emitError(expr->loc, "Array literal cannot be empty");
      return nullptr;
    }

    // find shape of N-D array by traversing the first element at each nesting level
    llvm::SmallVector<int64_t, 4> shape;
    AstNode *curr = expr;
    while (curr && curr->kind == AST_ARRAY) {
      shape.push_back(curr->as.array.size);
      if (curr->as.array.elements && curr->as.array.elements->node) {
        curr = curr->as.array.elements->node;
      } else {
        break;
      }
    }

    // Recursively collect all leaf expressions
    llvm::SmallVector<mlir::Value, 16> flatVals;
    mlir::Type elemType;

    auto collectLeaves = [&](auto &self, AstNode *node) -> bool {
      if (!node)
        return false;
      if (node->kind == AST_ARRAY) {
        AstNodeList *sub = node->as.array.elements;
        while (sub) {
          if (sub->node) {
            if (!self(self, sub->node))
              return false;
          }
          sub = sub->next;
        }
        return true;
      }
      mlir::Value v = generateExpression(node);
      if (!v)
        return false;
      flatVals.push_back(v);
      if (!elemType)
        elemType = v.getType();
      return true;
    };

    if (!collectLeaves(collectLeaves, expr))
      return nullptr;

    if (!elemType || llvm::isa<mlir::NoneType>(elemType)) {
      emitError(expr->loc, "Unable to determine element type of array");
      return nullptr;
    }

    auto memrefType = mlir::MemRefType::get(shape, elemType);
    mlir::Value arraySlot = createAlloca(loc, memrefType);

    for (size_t idx = 0; idx < flatVals.size(); ++idx) {
      mlir::Value val = castType(loc, flatVals[idx], elemType);
      llvm::SmallVector<mlir::Value, 4> coords(shape.size());
      int64_t rem = idx;
      for (int d = (int)shape.size() - 1; d >= 0; --d) {
        int64_t coord = (shape[d] > 0) ? (rem % shape[d]) : 0;
        rem = (shape[d] > 0) ? (rem / shape[d]) : 0;
        coords[d] = builder.create<mlir::arith::ConstantIndexOp>(loc, coord);
      }
      builder.create<mlir::memref::StoreOp>(loc, val, arraySlot, coords);
    }
    return arraySlot;
  }

  case AST_KERNEL_CONSTRUCTOR: {
    AstNode *matrix = expr->as.kernel_constructor.matrix;
    if (!matrix || matrix->kind != AST_ARRAY) {
      emitError(expr->loc, "Kernel constructor requires a 2D array matrix");
      return nullptr;
    }
    int rows = matrix->as.array.size;
    int cols = 0;
    llvm::SmallVector<double, 9> values;
    AstNodeList *rowList = matrix->as.array.elements;
    while (rowList) {
      if (rowList->node && rowList->node->kind == AST_ARRAY) {
        if (cols == 0)
          cols = rowList->node->as.array.size;
        AstNodeList *elemList = rowList->node->as.array.elements;
        while (elemList) {
          if (elemList->node) {
            double v = 0.0;
            if (elemList->node->kind == AST_LITERAL_FLOAT) {
              v = elemList->node->as.literal_float.value;
            } else if (elemList->node->kind == AST_LITERAL_INT) {
              v = (double)elemList->node->as.literal_int.value;
            } else if (elemList->node->kind == AST_UNARY_EXPR &&
                       elemList->node->as.unary_expr.op == UNOP_NEG) {
              AstNode *opNode = elemList->node->as.unary_expr.operand;
              if (opNode && opNode->kind == AST_LITERAL_FLOAT)
                v = -opNode->as.literal_float.value;
              else if (opNode && opNode->kind == AST_LITERAL_INT)
                v = -(double)opNode->as.literal_int.value;
            }
            values.push_back(v);
          }
          elemList = elemList->next;
        }
      }
      rowList = rowList->next;
    }
    auto kernelTy = builder.getType<mlir::imageflow::KernelType>();
    return builder.create<mlir::imageflow::KernelConstantOp>(
        loc, kernelTy, builder.getI32IntegerAttr(rows),
        builder.getI32IntegerAttr(cols), builder.getF64ArrayAttr(values));
  }

  case AST_LVALUE_ID: {
    const char *name = expr->as.lvalue_id.name;
    VariableInfo *var = lookupVariable(name);
    if (!var) {
      emitError(expr->loc, "Reference to undefined variable: " + llvm::Twine(name));
      return nullptr;
    }
    if (var->kind == VarKind::SSAVariable || var->kind == VarKind::ArraySlot)
      return var->value;

    return loadScalar(loc, var->value);
  }

  case AST_INDEX: {
    IndexTarget it;
    if (!resolveIndexTarget(expr, it))
      return nullptr;
    if (llvm::isa<mlir::imageflow::ImageType>(it.slot.getType())) {
      if (it.indices.size() != 2) {
        emitError(expr->loc, "Image indexing requires exactly 2 indices [row][col].");
        return nullptr;
      }
      return builder.create<mlir::imageflow::ReadPixelOp>(
          loc, builder.getType<mlir::imageflow::PixelType>(), it.slot, it.indices[0], it.indices[1]);
    }
    return builder.create<mlir::memref::LoadOp>(loc, it.slot, it.indices);
  }

  case AST_CALL: {
    if (expr->as.call.kind == CALL_CUSTOM) {
      const char *fnName = expr->as.call.name;
      auto callee = theModule.lookupSymbol<mlir::func::FuncOp>(fnName);
      if (!callee) {
        emitError(expr->loc, "Call to undeclared function: " + llvm::Twine(fnName));
        return nullptr;
      }
      llvm::SmallVector<mlir::Value, 4> argVals;
      for (AstNodeList *args = expr->as.call.args; args; args = args->next) {
        if (args->node) {
          mlir::Value argV = generateExpression(args->node);
          if (!argV)
            return nullptr;
          argVals.push_back(argV);
        }
      }

      for (size_t i = 0; i < argVals.size(); ++i) {
        if (i < callee.getFunctionType().getNumInputs()) {
          mlir::Type expectedTy = callee.getFunctionType().getInput(i);
          argVals[i] = castType(loc, argVals[i], expectedTy);
        }
      }

      auto callOp = builder.create<mlir::func::CallOp>(loc, callee, argVals);
      if (callOp.getNumResults() > 0)
        return callOp.getResult(0);
      return nullptr;
    }
    return generateImageOp(*this, expr->as.call, expr->loc);
  }

  case AST_BINARY_EXPR: {
    BinaryOp op = expr->as.binary_expr.op;

    // Logical AND, OR operators
    if (op == BINOP_AND || op == BINOP_OR) {
      bool isAnd = (op == BINOP_AND);
      const char *opStr = isAnd ? "&&" : "||";
      mlir::Value lhs = generateExpression(expr->as.binary_expr.left);
      if (!lhs)
        return nullptr;
      if (lhs.getType() != builder.getI1Type()) {
        emitError(expr->loc, llvm::Twine("Left operand of '") + opStr + "' must be of boolean type.");
        return nullptr;
      }
      auto ifOp = builder.create<mlir::scf::IfOp>(loc, builder.getI1Type(), lhs, true);
      builder.setInsertionPointToStart(isAnd ? ifOp.thenBlock() : ifOp.elseBlock());
      mlir::Value rhs = generateExpression(expr->as.binary_expr.right);
      if (!rhs)
        return nullptr;
      if (rhs.getType() != builder.getI1Type()) {
        emitError(expr->loc, llvm::Twine("Right operand of '") + opStr + "' must be of boolean type.");
        return nullptr;
      }
      builder.create<mlir::scf::YieldOp>(loc, rhs);

      builder.setInsertionPointToStart(isAnd ? ifOp.elseBlock() : ifOp.thenBlock());
      mlir::Value fallback = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(!isAnd));
      builder.create<mlir::scf::YieldOp>(loc, fallback);

      builder.setInsertionPointAfter(ifOp);
      return ifOp.getResult(0);
    }

    mlir::Value lhs = generateExpression(expr->as.binary_expr.left);
    mlir::Value rhs = generateExpression(expr->as.binary_expr.right);
    if (!lhs || !rhs)
      return nullptr;

    // Image and Pixel arithmetic and bitwise
    if (llvm::isa<mlir::imageflow::ImageType, mlir::imageflow::PixelType>(lhs.getType()) ||
        llvm::isa<mlir::imageflow::ImageType, mlir::imageflow::PixelType>(rhs.getType())) {
      mlir::Type resTy = (llvm::isa<mlir::imageflow::ImageType>(lhs.getType()) ||
                          llvm::isa<mlir::imageflow::ImageType>(rhs.getType()))
                             ? mlir::Type(builder.getType<mlir::imageflow::ImageType>())
                             : mlir::Type(builder.getType<mlir::imageflow::PixelType>());
      DomainOpKind kind;
      bool isDomainOp = true;
      switch (op) {
      case BINOP_ADD:     kind = DomainOpKind::Add; break;
      case BINOP_SUB:     kind = DomainOpKind::Sub; break;
      case BINOP_MUL:     kind = DomainOpKind::Mul; break;
      case BINOP_DIV:     kind = DomainOpKind::Div; break;
      case BINOP_BIT_AND: kind = DomainOpKind::BitAnd; break;
      case BINOP_BIT_OR:  kind = DomainOpKind::BitOr; break;
      case BINOP_BIT_XOR: kind = DomainOpKind::BitXOr; break;
      default:            isDomainOp = false; break;
      }
      if (isDomainOp)
        return emitDomainOp(builder, loc, kind, resTy, lhs, rhs);
    }

    bool isFp = lhs.getType().isF32() || rhs.getType().isF32();
    if (isFp) {
      if (lhs.getType().isInteger())
        lhs = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), lhs);
      if (rhs.getType().isInteger())
        rhs = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), rhs);
    }

    switch (op) {
    // Arithmetic
    case BINOP_ADD:
      return isFp ? mlir::Value(builder.create<mlir::arith::AddFOp>(loc, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::AddIOp>(loc, lhs, rhs));
    case BINOP_SUB:
      return isFp ? mlir::Value(builder.create<mlir::arith::SubFOp>(loc, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::SubIOp>(loc, lhs, rhs));
    case BINOP_MUL:
      return isFp ? mlir::Value(builder.create<mlir::arith::MulFOp>(loc, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::MulIOp>(loc, lhs, rhs));
    case BINOP_DIV:
      return isFp ? mlir::Value(builder.create<mlir::arith::DivFOp>(loc, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::DivSIOp>(loc, lhs, rhs));
    case BINOP_MOD:
      return builder.create<mlir::arith::RemSIOp>(loc, lhs, rhs);

    // Comparisons
    case BINOP_EQ:
      return isFp ? mlir::Value(builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OEQ, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, lhs, rhs));
    case BINOP_NE:
      return isFp ? mlir::Value(builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::ONE, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, lhs, rhs));
    case BINOP_LT:
      return isFp ? mlir::Value(builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, lhs, rhs));
    case BINOP_LE:
      return isFp ? mlir::Value(builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLE, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sle, lhs, rhs));
    case BINOP_GT:
      return isFp ? mlir::Value(builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sgt, lhs, rhs));
    case BINOP_GE:
      return isFp ? mlir::Value(builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGE, lhs, rhs))
                  : mlir::Value(builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, lhs, rhs));

    // Bitwise and logical operators
    case BINOP_BIT_AND:
      return builder.create<mlir::arith::AndIOp>(loc, lhs, rhs);
    case BINOP_BIT_OR:
      return builder.create<mlir::arith::OrIOp>(loc, lhs, rhs);
    case BINOP_BIT_XOR:
      return builder.create<mlir::arith::XOrIOp>(loc, lhs, rhs);

    default:
      emitError(expr->loc, "Unsupported binary operator: " + llvm::Twine(op));
      return nullptr;
    }
  }

  case AST_UNARY_EXPR: {
    UnaryOp op = expr->as.unary_expr.op;
    AstNode *operand = expr->as.unary_expr.operand;

    // Increment and decrement operators
    if (op == UNOP_PRE_INC || op == UNOP_POST_INC || op == UNOP_PRE_DEC || op == UNOP_POST_DEC) {
      bool isInc = (op == UNOP_PRE_INC || op == UNOP_POST_INC);
      bool isPre = (op == UNOP_PRE_INC || op == UNOP_PRE_DEC);

      if (!operand) {
        emitError(expr->loc, "Increment/decrement requires lvalue operand.");
        return nullptr;
      }

      // Simple identifier - Scalar and SSA variable
      if (operand->kind == AST_LVALUE_ID) {
        const char *varName = operand->as.lvalue_id.name;
        VariableInfo *var = lookupVariable(varName);
        if (!var) {
          emitError(expr->loc, "Undefined variable: " + llvm::Twine(varName));
          return nullptr;
        }

        // Domain SSA variable -Image and Pixel
        if (var->kind == VarKind::SSAVariable) {
          mlir::Value oldVal = var->value;
          mlir::Value newVal = emitDomainIncDec(builder, loc, oldVal, isInc);
          var->value = newVal;
          return isPre ? newVal : oldVal;
        }

        // Scalar alloca slot
        if (var->kind == VarKind::ScalarSlot) {
          mlir::Value slot = var->value;
          mlir::Value oldVal = loadScalar(loc, slot);
          mlir::Value newVal;
          if (var->type && llvm::isa<mlir::imageflow::PixelType>(var->type)) {
            newVal = emitDomainIncDec(builder, loc, oldVal, isInc);
          } else {
            newVal = emitScalarIncDec(builder, loc, oldVal, isInc);
          }
          storeScalar(loc, newVal, slot);
          return isPre ? newVal : oldVal;
        }

        emitError(expr->loc, "Increment/decrement not supported on this variable kind.");
        return nullptr;
      }

      // Indexed lvalue - arr[i]++ and img[r][c]++
      if (operand->kind == AST_INDEX) {
        IndexTarget it;
        if (!resolveIndexTarget(operand, it))
          return nullptr;
        mlir::Value slot = it.slot;
        auto &idxVals = it.indices;

        // Image pixel: img[r][c]++
        if (llvm::isa<mlir::imageflow::ImageType>(slot.getType())) {
          if (idxVals.size() != 2) {
            emitError(expr->loc, "Image indexing requires exactly 2 indices [row][col].");
            return nullptr;
          }
          mlir::Value oldVal = builder.create<mlir::imageflow::ReadPixelOp>(
              loc, builder.getType<mlir::imageflow::PixelType>(), slot, idxVals[0], idxVals[1]);
          mlir::Value newVal = emitDomainIncDec(builder, loc, oldVal, isInc);
          builder.create<mlir::imageflow::WritePixelOp>(loc, slot, idxVals[0], idxVals[1], newVal);
          return isPre ? newVal : oldVal;
        }

        // Array element: arr[i]++
        if (llvm::isa<mlir::MemRefType>(slot.getType())) {
          auto memTy = llvm::cast<mlir::MemRefType>(slot.getType());
          mlir::Type elemTy = memTy.getElementType();
          mlir::Value oldVal = builder.create<mlir::memref::LoadOp>(loc, slot, idxVals);
          mlir::Value newVal = llvm::isa<mlir::imageflow::PixelType>(elemTy)
                                   ? emitDomainIncDec(builder, loc, oldVal, isInc)
                                   : emitScalarIncDec(builder, loc, oldVal, isInc);
          builder.create<mlir::memref::StoreOp>(loc, newVal, slot, idxVals);
          return isPre ? newVal : oldVal;
        }

        emitError(expr->loc, "Increment/decrement on unsupported indexed target.");
        return nullptr;
      }

      emitError(expr->loc, "Increment/decrement requires lvalue identifier or indexed expression.");
      return nullptr;
    }

    mlir::Value val = generateExpression(operand);
    if (!val)
      return nullptr;

    switch (op) {
    case UNOP_NEG:
      if (val.getType().isF32()) {
        return builder.create<mlir::arith::NegFOp>(loc, val);
      } else {
        mlir::Value zero = builder.create<mlir::arith::ConstantOp>(loc, builder.getZeroAttr(val.getType()));
        return builder.create<mlir::arith::SubIOp>(loc, zero, val);
      }
    case UNOP_NOT: {
      if (val.getType() != builder.getI1Type()) {
        emitError(expr->loc, "Operand of '!' must be of boolean type.");
        return nullptr;
      }
      mlir::Value cTrue = builder.create<mlir::arith::ConstantOp>(loc, builder.getBoolAttr(true));
      return builder.create<mlir::arith::XOrIOp>(loc, val, cTrue);
    }
    default:
      emitError(expr->loc, "Unsupported unary operator: " + llvm::Twine(op));
      return nullptr;
    }
  }

  case AST_CAST: {
    mlir::Value val = generateExpression(expr->as.cast.operand);
    if (!val)
      return nullptr;
    return castType(loc, val, convertType(expr->as.cast.target_type));
  }

  default:
    emitError(expr->loc, "Unsupported expression: " + llvm::Twine(expr->kind));
    return nullptr;
  }
}

}