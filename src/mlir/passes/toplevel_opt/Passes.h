#ifndef IMAGEFLOW_PASSES_H
#define IMAGEFLOW_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/PatternMatch.h"
#include <memory>

namespace imageflow {

// Pass 1: Domain-specific algebraic simplification and color-space reordering
std::unique_ptr<mlir::Pass> createDomainSimplificationPass();
void populateDomainSimplificationPatterns(mlir::RewritePatternSet &patterns);

// Pass 2: Geometric and coordinate optimization (crop-push, bounding box, rotation)
std::unique_ptr<mlir::Pass> createGeometricOptimizationPass();
void populateGeometricOptimizationPatterns(mlir::RewritePatternSet &patterns);

// Pass 3: Pipeline and operation fusion (loop and DRAM buffer elimination)
std::unique_ptr<mlir::Pass> createPipelineFusionPass();

// Constructs the complete top-level optimization pipeline (Pass 1 -> Pass 2 -> Pass 3)
inline void buildTopLevelOptimizationPipeline(mlir::PassManager &pm) {
  pm.addPass(createDomainSimplificationPass());
  pm.addPass(createGeometricOptimizationPass());
  pm.addPass(createPipelineFusionPass());
}

}

#endif
