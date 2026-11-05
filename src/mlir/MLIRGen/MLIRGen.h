#ifndef IMAGEFLOW_MLIRGEN_H
#define IMAGEFLOW_MLIRGEN_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <deque>

extern "C" {
  #include "parser/ast.h"
  #include "sema/type_check.h"
  #include "sema/sema.h"
}

#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/ImageFlowOps.h"

namespace mlir::imageflow {

enum class VarKind {
  ScalarSlot,
  ArraySlot,
  SSAVariable
};

struct VariableInfo {
  VarKind kind;
  mlir::Value value;
};

class MLIRGenImpl {
public:
  explicit MLIRGenImpl(mlir::MLIRContext &context);
  ~MLIRGenImpl() = default;

  mlir::OwningOpRef<mlir::ModuleOp> generateModule(AstNode *program);
  mlir::LogicalResult generateFunctionDecl(AstNode *fnNode);
  mlir::LogicalResult generateFunction(AstNode *fnNode);
  mlir::LogicalResult generateBlock(AstNode *blockNode);
  mlir::LogicalResult generateStatements(AstNodeList *stmts);
  mlir::LogicalResult generateStatement(AstNode *stmt);
  mlir::Value generateExpression(AstNode *expr);

  mlir::Type convertType(AstNode *typeNode);
  mlir::Location getLoc(SourceLoc loc);

  void enterScope() { scopes.emplace_back(); }
  void exitScope() {
    if (!scopes.empty())
      scopes.pop_back();
  }

  struct ScopeGuard {
    MLIRGenImpl &gen;
    explicit ScopeGuard(MLIRGenImpl &g) : gen(g) { gen.enterScope(); }
    ~ScopeGuard() { gen.exitScope(); }
  };

  VariableInfo *lookupVariable(llvm::StringRef name);
  void declareVariable(llvm::StringRef name, VarKind kind, mlir::Value val);
  mlir::func::FuncOp lookupFunction(llvm::StringRef name);

  struct LoopState {
    mlir::Value breakFlag;
    mlir::Value activeFlag;
    bool isForLoop;
    AstNode *updateStmt;
    bool hasBreakContinue;
  };

  void appendYield(mlir::Location loc);
  mlir::LogicalResult generateConditionalStatement(AstNode *stmt, mlir::Value active);
  mlir::LogicalResult generateLoop(mlir::Location loc, AstNode *condNode, AstNode *bodyNode, AstNode *updateNode);
  AstNode *collectIndices(AstNode *expr, llvm::SmallVectorImpl<AstNode *> &indices);

  mlir::OpBuilder &getBuilder() { return builder; }
  mlir::MLIRContext &getContext() { return context; }
  mlir::ModuleOp getModule() { return theModule; }

  void emitError(SourceLoc loc, const llvm::Twine &message);
  bool hasErrors() const { return errorCount > 0; }

  mlir::Value createAlloca(mlir::Location loc, mlir::Type elemType);
  mlir::Value createAlloca(mlir::Location loc, mlir::MemRefType memrefType);
  mlir::Value loadScalar(mlir::Location loc, mlir::Value slot);
  void storeScalar(mlir::Location loc, mlir::Value val, mlir::Value slot);
  mlir::Value castType(mlir::Location loc, mlir::Value val, mlir::Type targetTy);

protected:
  mlir::MLIRContext &context;
  mlir::OpBuilder builder;
  mlir::ModuleOp theModule;

  std::deque<llvm::StringMap<VariableInfo>> scopes;
  mlir::func::FuncOp currentFuncOp;
  llvm::SmallVector<LoopState, 4> loopStack;
  int errorCount = 0;
};

mlir::OwningOpRef<mlir::ModuleOp> mlirGen(mlir::MLIRContext &context, AstNode *program);

}

#endif