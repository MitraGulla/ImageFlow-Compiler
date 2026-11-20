#ifndef IMAGEFLOW_PASSES_MIDLEVEL_PASSES_H
#define IMAGEFLOW_PASSES_MIDLEVEL_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include <memory>

namespace imageflow {
namespace midlevel {

std::unique_ptr<mlir::Pass> createLoopInvariantCodeMotionPass();
std::unique_ptr<mlir::Pass> createCanonicalizerPass();
std::unique_ptr<mlir::Pass> createCSEPass();
std::unique_ptr<mlir::Pass> createSCFCanonicalizationPass();

std::unique_ptr<mlir::Pass> createStencilLoopUnrollPass();
std::unique_ptr<mlir::Pass> createPointwiseLoopCoalescingPass();
std::unique_ptr<mlir::Pass> createBufferDeallocationPass();

std::unique_ptr<mlir::Pass> createLoopTilingPass(unsigned tileSize = 32);
std::unique_ptr<mlir::Pass> createVectorizeInnerLoopsPass(unsigned vectorWidth = 8);

void buildMidLevelOptimizationPipeline(mlir::PassManager &pm);

}
}

#endif