#include "MLIRGen.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/SmallVector.h"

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

static mlir::Value emitCompoundScalarOp( mlir::OpBuilder &builder, mlir::Location loc, AssignOp op,
    mlir::Value oldVal, mlir::Value newVal, mlir::Type targetElemTy, MLIRGenImpl &gen) {

  if (op == ASSIGN_MOD)
    return builder.create<mlir::arith::RemSIOp>(loc, oldVal, newVal);
  if (op == ASSIGN_AND)
    return builder.create<mlir::arith::AndIOp>(loc, oldVal, newVal);
  if (op == ASSIGN_OR)
    return builder.create<mlir::arith::OrIOp>(loc, oldVal, newVal);
  if (op == ASSIGN_XOR)
    return builder.create<mlir::arith::XOrIOp>(loc, oldVal, newVal);

  bool isFp = targetElemTy.isF32() || newVal.getType().isF32();
  if (isFp) {
    if (oldVal.getType().isInteger())
      oldVal = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), oldVal);
    if (newVal.getType().isInteger())
      newVal = builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), newVal);
  }

  mlir::Value combinedVal;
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

  return gen.castType(loc, combinedVal, targetElemTy);
}


MLIRGenImpl::MLIRGenImpl(mlir::MLIRContext &ctx)
    : context(ctx), builder(&ctx) {
  theModule = mlir::ModuleOp::create(builder.getUnknownLoc());
}

mlir::Location MLIRGenImpl::getLoc(SourceLoc loc) {
  return mlir::FileLineColLoc::get(builder.getStringAttr("source.if"),
                                   loc.first_line > 0 ? loc.first_line : 1,
                                   loc.first_column > 0 ? loc.first_column : 1);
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

mlir::Value MLIRGenImpl::createAlloca(mlir::Location loc, mlir::MemRefType memrefType) {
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
      }
    }

    exitScope();
    return mlir::success();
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

void MLIRGenImpl::collectAssignedVariables( AstNode *node, std::vector<llvm::DenseSet<llvm::StringRef>> &localScopeStack,
    llvm::DenseSet<llvm::StringRef> &assignedOuterVars) {
  if (!node) return;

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
    break;
  }
  case AST_ASSIGN: {
    AstNode *target = node->as.assign.target;
    if (target && target->kind == AST_LVALUE_ID && target->as.lvalue_id.name) {
      llvm::StringRef name = target->as.lvalue_id.name;
      bool isLocal = false;
      for (const auto &scope : localScopeStack) {
        if (scope.count(name)) {
          isLocal = true;
          break;
        }
      }
      if (!isLocal) {
        assignedOuterVars.insert(name);
      }
    }
    break;
  }
  case AST_IF: {
    collectAssignedVariables(node->as.if_stmt.then_block, localScopeStack, assignedOuterVars);
    if (node->as.if_stmt.else_block)
      collectAssignedVariables(node->as.if_stmt.else_block, localScopeStack, assignedOuterVars);
    break;
  }
  case AST_FOR: {
    localScopeStack.emplace_back();
    if (node->as.for_stmt.init)
      collectAssignedVariables(node->as.for_stmt.init, localScopeStack, assignedOuterVars);
    if (node->as.for_stmt.body)
      collectAssignedVariables(node->as.for_stmt.body, localScopeStack, assignedOuterVars);
    if (node->as.for_stmt.update)
      collectAssignedVariables(node->as.for_stmt.update, localScopeStack, assignedOuterVars);
    localScopeStack.pop_back();
    break;
  }
  case AST_WHILE: {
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
  auto ifOp = builder.create<mlir::scf::IfOp>(loc, active, false);
  builder.setInsertionPointToStart(ifOp.thenBlock());
  if (mlir::failed(generateStatement(stmt)))
    return mlir::failure();
  appendYield(loc);
  builder.setInsertionPointAfter(ifOp);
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

mlir::LogicalResult MLIRGenImpl::generateStatement(AstNode *stmt) {
  if (!stmt)
    return mlir::success();

  auto loc = getLoc(stmt->loc);

  switch (stmt->kind) {
  case AST_BLOCK:
    return generateBlock(stmt);

  case AST_VAR_DECL: {
    const char *varName = stmt->as.var_decl.name;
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

    if (var->kind == VarKind::SSAVariable) {
      if (stmt->as.assign.op == ASSIGN_PLAIN) {
        var->value = newVal;
        return mlir::success();
      } else {
        mlir::Value oldVal = var->value;
        mlir::Value combinedVal;
        switch (stmt->as.assign.op) {
        case ASSIGN_ADD:
          combinedVal = builder.create<mlir::imageflow::AddOp>(loc, oldVal.getType(), oldVal, newVal);
          break;
        case ASSIGN_SUB:
          combinedVal = builder.create<mlir::imageflow::SubOp>(loc, oldVal.getType(), oldVal, newVal);
          break;
        case ASSIGN_MUL:
          combinedVal = builder.create<mlir::imageflow::MulOp>(loc, oldVal.getType(), oldVal, newVal);
          break;
        case ASSIGN_DIV:
          combinedVal = builder.create<mlir::imageflow::DivOp>(loc, oldVal.getType(), oldVal, newVal);
          break;
        default:
          emitError(target->loc, "Unsupported compound assignment operator on domain type.");
          return mlir::failure();
        }
        var->value = combinedVal;
        return mlir::success();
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
      mlir::Value combinedVal = emitCompoundScalarOp(
          builder, loc, stmt->as.assign.op, oldVal, newVal, slotElemTy, *this);
      storeScalar(loc, combinedVal, slot);
    }
    return mlir::success();
    } else if (target->kind == AST_INDEX) {
      llvm::SmallVector<AstNode *, 4> idxNodes;
      AstNode *base = collectIndices(target, idxNodes);
      if (!base || base->kind != AST_LVALUE_ID) {
        emitError(target->loc, "Invalid indexing target.");
        return mlir::failure();
      }
      VariableInfo *var = lookupVariable(base->as.lvalue_id.name);
      if (!var) {
        emitError(target->loc, "Array indexing on undefined variable: " + llvm::Twine(base->as.lvalue_id.name));
        return mlir::failure();
      }
      mlir::Value slot = var->value;
      llvm::SmallVector<mlir::Value, 4> idxVals;
      for (auto *ie : idxNodes) {
        mlir::Value iv = generateExpression(ie);
        if (!iv)
          return mlir::failure();
        idxVals.push_back(builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), iv));
      }
      auto memTy = llvm::cast<mlir::MemRefType>(slot.getType());
      mlir::Type elemTy = memTy.getElementType();
      if (stmt->as.assign.op == ASSIGN_PLAIN) {
        newVal = castType(loc, newVal, elemTy);
        builder.create<mlir::memref::StoreOp>(loc, newVal, slot, idxVals);
      } else {
        mlir::Value oldVal = builder.create<mlir::memref::LoadOp>(loc, slot, idxVals);
        mlir::Value combinedVal = emitCompoundScalarOp(
            builder, loc, stmt->as.assign.op, oldVal, newVal, elemTy, *this);
        builder.create<mlir::memref::StoreOp>(loc, combinedVal, slot, idxVals);
      }
      return mlir::success();
    }

  emitError(target->loc, "Unsupported assignment target kind.");
  return mlir::failure();
}

  case AST_EXPR_STMT: {
    if (stmt->as.expr_stmt.expr)
      generateExpression(stmt->as.expr_stmt.expr);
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
    const char *strVal = expr->as.literal_string.value ? expr->as.literal_string.value : "";
    size_t len = strlen(strVal);
    auto memrefType = mlir::MemRefType::get({static_cast<int64_t>(len + 1)}, builder.getI8Type());
    mlir::Value strMem = createAlloca(loc, memrefType);

    for (size_t i = 0; i <= len; ++i) {
      mlir::Value idx = builder.create<mlir::arith::ConstantIndexOp>(loc, i);
      mlir::Value byteVal = builder.create<mlir::arith::ConstantOp>(
          loc, builder.getI8IntegerAttr(strVal[i]));
      builder.create<mlir::memref::StoreOp>(loc, byteVal, strMem, mlir::ValueRange{idx});
    }
    return strMem;
  }

  case AST_ARRAY: {
    AstNodeList *elems = expr->as.array.elements;
    if (!elems) {
      emitError(expr->loc, "Array literal cannot be empty");
      return nullptr;
    }

    if (elems->node && elems->node->kind == AST_ARRAY) {
      int64_t rows = expr->as.array.size;
      int64_t cols = elems->node->as.array.size;
      mlir::Type innerElemType;
      llvm::SmallVector<mlir::Value, 16> flatVals;
      AstNodeList *rowList = elems;
      while (rowList) {
        if (rowList->node && rowList->node->kind == AST_ARRAY) {
          AstNodeList *colList = rowList->node->as.array.elements;
          while (colList) {
            if (colList->node) {
              mlir::Value v = generateExpression(colList->node);
              if (!v)
                return nullptr;
              flatVals.push_back(v);
              if (!innerElemType)
                innerElemType = v.getType();
            }
            colList = colList->next;
          }
        }
        rowList = rowList->next;
      }
      if (!innerElemType || llvm::isa<mlir::NoneType>(innerElemType)) {
        emitError(expr->loc, "Unable to determine element type of 2D array");
        return nullptr;
      }

      auto memrefType = mlir::MemRefType::get({rows, cols}, innerElemType);
      mlir::Value arraySlot = createAlloca(loc, memrefType);
      for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
          size_t idx = r * cols + c;
          if (idx < flatVals.size()) {
            mlir::Value rIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, r);
            mlir::Value cIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, c);
            builder.create<mlir::memref::StoreOp>(loc, flatVals[idx], arraySlot, mlir::ValueRange{rIdx, cIdx});
          }
        }
      }
      return arraySlot;
    }

    // 1D Array
    llvm::SmallVector<mlir::Value, 8> elemVals;
    mlir::Type elemType;
    while (elems) {
      if (elems->node) {
        mlir::Value v = generateExpression(elems->node);
        if (!v)
          return nullptr;
        elemVals.push_back(v);
        if (!elemType)
          elemType = v.getType();
      }
      elems = elems->next;
    }
    if (!elemType || llvm::isa<mlir::NoneType>(elemType)) {
      emitError(expr->loc, "Unable to determine element type of array");
      return nullptr;
    }

    int64_t sz = elemVals.size();
    auto memrefType = mlir::MemRefType::get({sz}, elemType);
    mlir::Value arraySlot = createAlloca(loc, memrefType);
    for (size_t i = 0; i < elemVals.size(); ++i) {
      mlir::Value idx = builder.create<mlir::arith::ConstantIndexOp>(loc, i);
      builder.create<mlir::memref::StoreOp>(loc, elemVals[i], arraySlot, mlir::ValueRange{idx});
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
    llvm::SmallVector<AstNode *, 4> idxNodes;
    AstNode *base = collectIndices(expr, idxNodes);
    if (!base || base->kind != AST_LVALUE_ID) {
      emitError(expr->loc, "Invalid indexing base.");
      return nullptr;
    }
    VariableInfo *var = lookupVariable(base->as.lvalue_id.name);
    if (!var) {
      emitError(expr->loc, "Reference to undefined array: " + llvm::Twine(base->as.lvalue_id.name));
      return nullptr;
    }
    mlir::Value slot = var->value;
    llvm::SmallVector<mlir::Value, 4> idxVals;
    for (auto *ie : idxNodes) {
      mlir::Value iv = generateExpression(ie);
      if (!iv)
        return nullptr;
      idxVals.push_back(builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), iv));
    }
    return builder.create<mlir::memref::LoadOp>(loc, slot, idxVals);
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
          if (argVals[i].getType() != expectedTy) {
            if (llvm::isa<mlir::MemRefType>(argVals[i].getType()) &&
                llvm::isa<mlir::MemRefType>(expectedTy)) {
              argVals[i] = builder.create<mlir::memref::CastOp>(loc, expectedTy, argVals[i]);
            }
          }
        }
      }

      auto callOp = builder.create<mlir::func::CallOp>(loc, callee, argVals);
      return callOp.getNumResults() > 0 ? callOp.getResult(0) : nullptr;
    }
    emitError(expr->loc, "Built-in function call not supported: " + llvm::Twine(expr->as.call.name));
    return nullptr;
  }

  case AST_BINARY_EXPR: {
    BinaryOp op = expr->as.binary_expr.op;
    mlir::Value lhs = generateExpression(expr->as.binary_expr.left);
    mlir::Value rhs = generateExpression(expr->as.binary_expr.right);
    if (!lhs || !rhs)
      return nullptr;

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

    // Bitwise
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
    mlir::Value val = generateExpression(expr->as.unary_expr.operand);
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

    mlir::Type dstType = convertType(expr->as.cast.target_type);
    mlir::Type srcType = val.getType();
    if (srcType == dstType)
      return val;

    // Cast to boolean (i1)
    if (dstType.isInteger(1)) {
      if (srcType.isInteger()) {
        mlir::Value zero = builder.create<mlir::arith::ConstantOp>(
            loc, builder.getZeroAttr(srcType));
        return builder.create<mlir::arith::CmpIOp>(
            loc, mlir::arith::CmpIPredicate::ne, val, zero);
      } else if (srcType.isF32()) {
        mlir::Value zero = builder.create<mlir::arith::ConstantOp>(
            loc, builder.getZeroAttr(srcType));
        return builder.create<mlir::arith::CmpFOp>(
            loc, mlir::arith::CmpFPredicate::UNE, val, zero);
      }
    }

    // Cast from boolean (i1) to integer
    if (srcType.isInteger(1) && dstType.isInteger()) {
      return builder.create<mlir::arith::ExtUIOp>(loc, dstType, val);
    }

    if (srcType.isInteger() && dstType.isF32()) {
      return builder.create<mlir::arith::SIToFPOp>(loc, dstType, val);
    } else if (srcType.isF32() && dstType.isInteger()) {
      return builder.create<mlir::arith::FPToSIOp>(loc, dstType, val);
    } else if (srcType.isInteger() && dstType.isInteger()) {
      unsigned srcW = srcType.getIntOrFloatBitWidth();
      unsigned dstW = dstType.getIntOrFloatBitWidth();
      if (srcW < dstW)
        return builder.create<mlir::arith::ExtSIOp>(loc, dstType, val);
      else if (srcW > dstW)
        return builder.create<mlir::arith::TruncIOp>(loc, dstType, val);
      return val;
    }
    return val;
  }

  default:
    emitError(expr->loc, "Unsupported expression: " + llvm::Twine(expr->kind));
    return nullptr;
  }
}

}