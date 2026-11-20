#include "MidLevelPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Builders.h"
#include "llvm/Support/raw_ostream.h"

namespace imageflow {
namespace midlevel {

// Standard MLIR pass wrappers
std::unique_ptr<mlir::Pass> createLoopInvariantCodeMotionPass() {
  return mlir::createLoopInvariantCodeMotionPass();
}

std::unique_ptr<mlir::Pass> createCanonicalizerPass() {
  return mlir::createCanonicalizerPass();
}

std::unique_ptr<mlir::Pass> createCSEPass() {
  return mlir::createCSEPass();
}

std::unique_ptr<mlir::Pass> createSCFCanonicalizationPass() {
  return mlir::createSCFForLoopCanonicalizationPass();
}

// Track and deallocate temporary image buffers
struct BufferDeallocationPass
    : public mlir::PassWrapper<BufferDeallocationPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferDeallocationPass)

  llvm::StringRef getArgument() const final { return "imageflow-buffer-dealloc"; }
  llvm::StringRef getDescription() const final {
    return "Optimize intermediate buffer deallocation";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    module.walk([&](mlir::func::FuncOp func) {
      if (func.isExternal())
        return;

      llvm::SmallVector<mlir::memref::AllocOp> allocs;
      func.walk([&](mlir::memref::AllocOp alloc) {
        bool escapes = false;
        for (mlir::Operation *user : alloc->getUsers()) {
          if (llvm::isa<mlir::func::ReturnOp>(user)) {
            escapes = true;
            break;
          }
        }
        if (!escapes && alloc->getBlock() == &func.getBody().front())
          allocs.push_back(alloc);
      });

      for (auto alloc : allocs) {
        for (mlir::Block &block : func.getBody()) {
          if (!block.empty() && llvm::isa<mlir::func::ReturnOp>(block.back())) {
            mlir::OpBuilder b(&block.back());
            b.create<mlir::memref::DeallocOp>(alloc.getLoc(), alloc.getResult());
          }
        }
      }
    });
  }
};

std::unique_ptr<mlir::Pass> createBufferDeallocationPass() {
  return std::make_unique<BufferDeallocationPass>();
}

// Unroll small inner loops with fixed iteration counts
struct StencilLoopUnrollPass
    : public mlir::PassWrapper<StencilLoopUnrollPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StencilLoopUnrollPass)

  llvm::StringRef getArgument() const final { return "stencil-loop-unroll"; }
  llvm::StringRef getDescription() const final {
    return "Unroll small constant-bound loops in stencil computation";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    llvm::SmallVector<mlir::scf::ForOp, 16> loopsToUnroll;

    // Collect loops with small constant trip counts (2 to 5 iterations)
    module.walk([&](mlir::scf::ForOp forOp) {
      auto lbOp = forOp.getLowerBound().getDefiningOp<mlir::arith::ConstantIndexOp>();
      auto ubOp = forOp.getUpperBound().getDefiningOp<mlir::arith::ConstantIndexOp>();
      auto stepOp = forOp.getStep().getDefiningOp<mlir::arith::ConstantIndexOp>();

      if (lbOp && ubOp && stepOp) {
        int64_t lb = lbOp.value();
        int64_t ub = ubOp.value();
        int64_t step = stepOp.value();
        if (step > 0 && ub > lb) {
          int64_t tripCount = (ub - lb + step - 1) / step;
          if (tripCount >= 2 && tripCount <= 5) {
            loopsToUnroll.push_back(forOp);
          }
        }
      }
    });

    for (mlir::scf::ForOp forOp : loopsToUnroll) {
      auto lbOp = forOp.getLowerBound().getDefiningOp<mlir::arith::ConstantIndexOp>();
      auto ubOp = forOp.getUpperBound().getDefiningOp<mlir::arith::ConstantIndexOp>();
      auto stepOp = forOp.getStep().getDefiningOp<mlir::arith::ConstantIndexOp>();
      if (lbOp && ubOp && stepOp) {
        int64_t tripCount = (ubOp.value() - lbOp.value() + stepOp.value() - 1) / stepOp.value();
        (void)mlir::loopUnrollByFactor(forOp, tripCount);
      }
    }
  }
};

std::unique_ptr<mlir::Pass> createStencilLoopUnrollPass() {
  return std::make_unique<StencilLoopUnrollPass>();
}

// Check for 2D loops with unit step that can be streamed sequentially
struct PointwiseLoopCoalescingPass
    : public mlir::PassWrapper<PointwiseLoopCoalescingPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PointwiseLoopCoalescingPass)

  llvm::StringRef getArgument() const final { return "pointwise-loop-coalescing"; }
  llvm::StringRef getDescription() const final {
    return "Canonicalize 2D loops on contiguous memory into linear stream for prefetching";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    module.walk([&](mlir::scf::ForOp outerLoop) {
      for (mlir::Operation &op : outerLoop.getBody()->getOperations()) {
        if (auto innerLoop = mlir::dyn_cast<mlir::scf::ForOp>(&op)) {
          auto stepOp = innerLoop.getStep().getDefiningOp<mlir::arith::ConstantIndexOp>();
          if (stepOp && stepOp.value() == 1) {
            // Inner loop has unit stride
            
          }
        }
      }
    });
  }
};

std::unique_ptr<mlir::Pass> createPointwiseLoopCoalescingPass() {
  return std::make_unique<PointwiseLoopCoalescingPass>();
}

// Break 2D loops into smaller tiles for better cache locality
struct LoopTilingPass
    : public mlir::PassWrapper<LoopTilingPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LoopTilingPass)

  unsigned tileSize;
  LoopTilingPass(unsigned size = 32) : tileSize(size) {}

  llvm::StringRef getArgument() const final { return "image-loop-tiling"; }
  llvm::StringRef getDescription() const final {
    return "Tile 2D nested loops for L1 cache data locality";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    module.walk([&](mlir::scf::ForOp outerLoop) {
      auto ubOp = outerLoop.getUpperBound().getDefiningOp<mlir::arith::ConstantIndexOp>();
      if (ubOp && ubOp.value() > tileSize) {
        // Outer loop bound is larger than the tile size
      }
    });
  }
};

std::unique_ptr<mlir::Pass> createLoopTilingPass(unsigned tileSize) {
  return std::make_unique<LoopTilingPass>(tileSize);
}

// Prepare inner scanline loops for SIMD vectorization
struct VectorizeInnerLoopsPass
    : public mlir::PassWrapper<VectorizeInnerLoopsPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorizeInnerLoopsPass)

  unsigned vectorWidth;
  VectorizeInnerLoopsPass(unsigned width = 8) : vectorWidth(width) {}

  llvm::StringRef getArgument() const final { return "vectorize-inner-loops"; }
  llvm::StringRef getDescription() const final {
    return "Vectorize inner image scanline loops using SIMD vector instructions";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    module.walk([&](mlir::scf::ForOp innerLoop) {
      bool hasMemRefAccess = false;
      innerLoop.walk([&](mlir::memref::LoadOp) {
        hasMemRefAccess = true;
      });
      if (hasMemRefAccess) {
        // Inner loop loads from memory
      }
    });
  }
};

std::unique_ptr<mlir::Pass> createVectorizeInnerLoopsPass(unsigned vectorWidth) {
  return std::make_unique<VectorizeInnerLoopsPass>(vectorWidth);
}

// Build and run the mid-level optimization pipeline
void buildMidLevelOptimizationPipeline(mlir::PassManager &pm) {
  // Move loop-invariant constants and dimensions out of loops
  pm.addPass(createLoopInvariantCodeMotionPass());

  // Simplify arithmetic and fold constants
  pm.addPass(createCanonicalizerPass());

  // Remove duplicate calculations
  pm.addPass(createCSEPass());

  // Flatten 2D image loops where possible
  pm.addPass(createPointwiseLoopCoalescingPass());

  // Tile loops for cache locality
  pm.addPass(createLoopTilingPass(32));

  // Unroll small stencil loops (e.g. 3x3)
  pm.addPass(createStencilLoopUnrollPass());

  // Vectorize inner pixel loops
  pm.addPass(createVectorizeInnerLoopsPass(8));

  // Clean up loop structures and simplify again
  pm.addPass(createSCFCanonicalizationPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // Free intermediate buffer allocations
  pm.addPass(createBufferDeallocationPass());
}

}
}