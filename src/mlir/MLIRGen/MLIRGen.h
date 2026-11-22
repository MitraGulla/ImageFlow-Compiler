#ifndef IMAGEFLOW_MLIRGEN_H
#define IMAGEFLOW_MLIRGEN_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <bits/stdc++.h>

extern "C" {
  #include "parser/ast.h"
  #include "sema/type_check.h"
  #include "sema/sema.h"
}

#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/ImageFlowOps.h"

namespace mlir::imageflow {

class MLIRGenImpl;

// Builtin image operation mlir code generator
mlir::Value generateImageOp(MLIRGenImpl &gen, AstCall &call, SourceLoc loc);

enum class VarKind {
  ScalarSlot,
  ArraySlot,
  SSAVariable
};

struct VariableInfo {
  VarKind kind;
  mlir::Value value;
  mlir::Type type = nullptr;
};

struct SsaVariableList {
  llvm::SmallVector<std::string, 4> names;
  llvm::SmallVector<mlir::Type, 4> types;
  llvm::SmallVector<mlir::Value, 4> values;
  bool empty() const { return names.empty(); }
  size_t size() const { return names.size(); }
};

class MLIRGenImpl {
public:
  explicit MLIRGenImpl(mlir::MLIRContext &context, llvm::StringRef sourceFile);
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
  void declareVariable(llvm::StringRef name, VarKind kind, mlir::Value val, mlir::Type type = nullptr);
  bool isSsaVar(llvm::StringRef name);
  mlir::func::FuncOp lookupFunction(llvm::StringRef name);

  struct LoopState {
    mlir::Value breakFlag;
    mlir::Value activeFlag;
    bool isForLoop;
    AstNode *updateStmt;
    bool hasBreakContinue;
  };

  void appendYield(mlir::Location loc, mlir::ValueRange yields = {});
  llvm::SmallVector<mlir::Value, 4> getSsaValues(const llvm::SmallVectorImpl<std::string> &names);
  void setSsaValues(const llvm::SmallVectorImpl<std::string> &names, mlir::ValueRange values);

  void collectAssignedVariables(AstNode *node, std::vector<llvm::DenseSet<llvm::StringRef>> &localScopeStack,
                                llvm::DenseSet<llvm::StringRef> &assignedOuterVars);
  void collectPixelWrittenImages(AstNode *node, std::vector<llvm::DenseSet<llvm::StringRef>> &localScopeStack,
                                 llvm::DenseSet<llvm::StringRef> &writtenImages);
  SsaVariableList collectModifiedSsaVars(const llvm::SmallVectorImpl<AstNode *> &nodes);
  mlir::Value generateEmptyString(mlir::Location loc);
  
  mlir::LogicalResult generateConditionalStatement(AstNode *stmt, mlir::Value active);
  mlir::LogicalResult generateReturningIf(AstNode *ifNode, AstNodeList *remainingStmts,
                                          bool thenRet, bool elseRet);
  mlir::LogicalResult generateLoop(mlir::Location loc, AstNode *condNode, AstNode *bodyNode,
                                   AstNode *updateNode, const llvm::SmallVectorImpl<AstNode *> &nodesToScan);
  AstNode *collectIndices(AstNode *expr, llvm::SmallVectorImpl<AstNode *> &indices);

  struct IndexTarget {
    VariableInfo *var = nullptr;
    mlir::Value slot;
    llvm::SmallVector<mlir::Value, 4> indices;
  };
  bool resolveIndexTarget(AstNode *expr, IndexTarget &target);
  mlir::Value loadIndexTarget(mlir::Location loc, const IndexTarget &it, int64_t line);
  mlir::LogicalResult storeIndexTarget(mlir::Location loc, const IndexTarget &it, mlir::Value newVal, int64_t line);

  void recordStringVariable(llvm::StringRef name, const std::string &value);
  std::string getStringValue(AstNode *expr);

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

  mlir::LogicalResult generateInitGlobals(const llvm::SmallVectorImpl<AstNode *> &globalDecls);
  mlir::LogicalResult generateImageGlobalGetter(AstNode *varNode);

  struct GlobalVarInfo {
    std::string name;
    mlir::MemRefType type;
    VarKind kind;
    AstNode *astNode = nullptr;
    mlir::Type elemType;
  };

  void bindGlobalVariables(mlir::Location loc, int64_t maxLine = -1);
  GlobalVarInfo *findGlobalVar(llvm::StringRef name);
  void storeStringBytes(mlir::Location loc, mlir::Value slot, llvm::StringRef str, int64_t maxLen);
  static bool isStringMemRef(mlir::Type t);

  // Runtime safety check helpers
  void emitArrayBoundsCheck(mlir::Location loc, mlir::Value memrefVal,
                            mlir::ValueRange indices, int64_t line);
  void emitPixelBoundsCheck(mlir::Location loc, mlir::Value channelIdx, int64_t line);
  mlir::Value emitCheckedIntArith(mlir::Location loc, BinaryOp op,
                                  mlir::Value lhs, mlir::Value rhs, int64_t line);
  void ensureStackGuardDeclarations(mlir::Location loc);

protected:
  mlir::MLIRContext &context;
  mlir::OpBuilder builder;
  mlir::ModuleOp theModule;
  std::string sourceFilename;

  std::deque<llvm::StringMap<VariableInfo>> scopes;
  mlir::func::FuncOp currentFuncOp;
  llvm::SmallVector<LoopState, 4> loopStack;
  mlir::Value funcReturnSlot = nullptr;
  mlir::Value funcReturnFlag = nullptr;
  bool mayHaveReturned = false;
  llvm::DenseSet<mlir::Value> uniquelyOwnedImages;
  
  llvm::SmallVector<GlobalVarInfo, 4> globalVariables;

  mlir::Type currentReturnContext = nullptr;
  llvm::StringMap<std::string> stringTable;
  llvm::StringMap<std::string> stringLiteralGlobals;
  int errorCount = 0;
};

mlir::OwningOpRef<mlir::ModuleOp> mlirGen(mlir::MLIRContext &context, AstNode *program, llvm::StringRef sourceFilename);

}

#endif