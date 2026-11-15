#include "Passes.h"
#include "Common.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace imageflow {

class PipelineFusionPass : public mlir::PassWrapper<PipelineFusionPass, mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PipelineFusionPass)

  llvm::StringRef getArgument() const override { return "imageflow-pipeline-fusion"; }
  llvm::StringRef getDescription() const override {
    return "Fuses multi-operation image pipelines into single 2D loop traversals";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *context = &getContext();
    mlir::RewritePatternSet patterns(context);

    // Clean up and merge existing fuse blocks
    populateFuseOpCleanupPatterns(patterns);

    // Fuse pointwise operations together
    populatePointwiseFusionPatterns(patterns);

    // Fuse stencil filters with pointwise producers and consumers
    populateStencilToPointwiseFusionPatterns(patterns);
    populatePointwiseToStencilFusionPatterns(patterns);

    // Fold cascaded stencil filters
    populateStencilCascadeFusionPatterns(patterns);

    mlir::GreedyRewriteConfig config;
    if (mlir::failed(mlir::applyPatternsGreedily(module, std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};

std::unique_ptr<mlir::Pass> createPipelineFusionPass() {
  return std::make_unique<PipelineFusionPass>();
}

}
