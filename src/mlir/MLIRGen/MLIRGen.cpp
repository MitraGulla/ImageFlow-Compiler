#include "MLIRGen.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::imageflow {

mlir::OwningOpRef<mlir::ModuleOp> mlirGen(mlir::MLIRContext &context, AstNode *program, llvm::StringRef sourceFilename) {
  // Required dialects in context registry
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect,
                  mlir::arith::ArithDialect,
                  mlir::scf::SCFDialect,
                  mlir::memref::MemRefDialect,
                  mlir::math::MathDialect,
                  mlir::imageflow::ImageFlowDialect>();
  context.appendDialectRegistry(registry);

  // Loading dialects into active context
  context.loadAllAvailableDialects();

  if (!program || program->kind != AST_PROGRAM) {
    llvm::errs() << "MLIRGen Error: AST root is null or not an AST_PROGRAM node.\n";
    return nullptr;
  }

  MLIRGenImpl generator(context, sourceFilename);

  // Generate MLIR module
  mlir::OwningOpRef<mlir::ModuleOp> module = generator.generateModule(program);
  if (!module) {
    llvm::errs() << "MLIRGen Error: Failed to generate module from AST.\n";
    return nullptr;
  }

  if (generator.hasErrors()) {
    llvm::errs() << "MLIRGen Error: Generation encountered semantic or structural errors.\n";
    return nullptr;
  }

  // verify generated MLIR module
  if (mlir::failed(mlir::verify(*module))) {
    llvm::errs() << "MLIRGen Error: Verification of generated MLIR module failed.\n";
    module->dump();
    return nullptr;
  }

  return module;
}

}
