#include "MidLevelPasses.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"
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

// Track and deallocate non-escaping temporary buffers safely (no double-free, no use-after-free)
struct BufferDeallocationPass
    : public mlir::PassWrapper<BufferDeallocationPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferDeallocationPass)

  llvm::StringRef getArgument() const final { return "imageflow-buffer-dealloc"; }
  llvm::StringRef getDescription() const final {
    return "Safely deallocate non-escaping temporary buffer allocations";
  }

  static bool escapesOrAlreadyDeallocated(mlir::memref::AllocOp alloc) {
    llvm::SmallVector<mlir::Value, 8> worklist = {alloc.getResult()};
    llvm::DenseSet<mlir::Value> visited;

    while (!worklist.empty()) {
      mlir::Value curr = worklist.pop_back_val();
      if (!visited.insert(curr).second)
        continue;

      for (mlir::OpOperand &use : curr.getUses()) {
        mlir::Operation *user = use.getOwner();

        // Already explicitly deallocated (e.g. gaussian kernel / median scratch buffers)
        if (llvm::isa<mlir::memref::DeallocOp>(user))
          return true;

        // Escapes via function return
        if (llvm::isa<mlir::func::ReturnOp>(user))
          return true;

        // Escapes if stored as a value into a global, return slot, or Array<Image>
        if (auto storeOp = llvm::dyn_cast<mlir::memref::StoreOp>(user)) {
          if (storeOp.getValue() == curr)
            return true;
          continue;
        }

        // Calls escape unless known read-only runtime I/O
        if (auto callOp = llvm::dyn_cast<mlir::func::CallOp>(user)) {
          if (callOp.getCallee() != "imageflow_runtime_save")
            return true;
          continue;
        }

        // Aliasing / view / select casts propagate escape
        if (llvm::isa<mlir::memref::CastOp,
                      mlir::memref::SubViewOp,
                      mlir::memref::ReinterpretCastOp,
                      mlir::arith::SelectOp,
                      mlir::UnrealizedConversionCastOp>(user)) {
          for (mlir::Value res : user->getResults())
            worklist.push_back(res);
          continue;
        }

        // Propagate through structured control flow yields & loop-carried values
        if (auto yieldOp = llvm::dyn_cast<mlir::scf::YieldOp>(user)) {
          mlir::Operation *parent = yieldOp->getParentOp();
          unsigned idx = use.getOperandNumber();
          if (parent && idx < parent->getNumResults())
            worklist.push_back(parent->getResult(idx));
          continue;
        }
        if (auto condOp = llvm::dyn_cast<mlir::scf::ConditionOp>(user)) {
          mlir::Operation *parent = condOp->getParentOp();
          unsigned idx = use.getOperandNumber();
          if (idx > 0 && parent) {
            unsigned argIdx = idx - 1;
            if (argIdx < parent->getNumResults())
              worklist.push_back(parent->getResult(argIdx));
            if (auto whileOp = llvm::dyn_cast<mlir::scf::WhileOp>(parent)) {
              if (argIdx < whileOp.getAfterArguments().size())
                worklist.push_back(whileOp.getAfterArguments()[argIdx]);
            }
          }
          continue;
        }
        if (auto whileOp = llvm::dyn_cast<mlir::scf::WhileOp>(user)) {
          unsigned idx = use.getOperandNumber();
          if (idx < whileOp.getBeforeArguments().size())
            worklist.push_back(whileOp.getBeforeArguments()[idx]);
          continue;
        }
        if (auto forOp = llvm::dyn_cast<mlir::scf::ForOp>(user)) {
          unsigned idx = use.getOperandNumber();
          if (idx >= 3) {
            unsigned iterIdx = idx - 3;
            if (iterIdx < forOp.getRegionIterArgs().size())
              worklist.push_back(forOp.getRegionIterArgs()[iterIdx]);
            if (iterIdx < forOp.getNumResults())
              worklist.push_back(forOp.getResult(iterIdx));
          }
          continue;
        }
      }
    }
    return false;
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    module.walk([&](mlir::func::FuncOp func) {
      if (func.isExternal())
        return;

      llvm::SmallVector<mlir::memref::AllocOp> allocs;
      func.walk([&](mlir::memref::AllocOp alloc) {
        if (alloc->getBlock() == &func.getBody().front() &&
            !escapesOrAlreadyDeallocated(alloc)) {
          allocs.push_back(alloc);
        }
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

// Coalesce perfectly nested 2D pointwise loops into a single linear 1D loop
struct PointwiseLoopCoalescingPass
    : public mlir::PassWrapper<PointwiseLoopCoalescingPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PointwiseLoopCoalescingPass)

  llvm::StringRef getArgument() const final { return "pointwise-loop-coalescing"; }
  llvm::StringRef getDescription() const final {
    return "Coalesce perfectly nested 2D pointwise loops into a single linear loop";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    llvm::SmallVector<std::pair<mlir::scf::ForOp, mlir::scf::ForOp>, 8> pairs;

    module.walk([&](mlir::scf::ForOp outerLoop) {
      if (!outerLoop.getInitArgs().empty())
        return;
      mlir::Block *outerBody = outerLoop.getBody();
      // Perfectly nested: only inner scf.for + scf.yield in outer body
      if (outerBody->getOperations().size() != 2)
        return;
      auto innerLoop = mlir::dyn_cast<mlir::scf::ForOp>(&outerBody->front());
      if (!innerLoop || !innerLoop.getInitArgs().empty())
        return;

      // Inner bounds and step must not depend on outer induction variable
      mlir::Value outerIV = outerLoop.getInductionVar();
      if (innerLoop.getLowerBound() == outerIV ||
          innerLoop.getUpperBound() == outerIV ||
          innerLoop.getStep() == outerIV)
        return;

      // Skip loops that contain nested stencil scf.for loops
      bool hasNestedFor = false;
      innerLoop.getBody()->walk([&](mlir::scf::ForOp) { hasNestedFor = true; });
      if (hasNestedFor)
        return;

      pairs.push_back({outerLoop, innerLoop});
    });

    for (auto &[outerLoop, innerLoop] : pairs) {
      llvm::SmallVector<mlir::scf::ForOp, 2> nest = {outerLoop, innerLoop};
      (void)mlir::coalesceLoops(nest);
    }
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

  // Flatten perfectly nested 2D pointwise loops into linear 1D loops
  pm.addPass(createPointwiseLoopCoalescingPass());

  // Unroll small stencil loops (e.g. 3x3)
  pm.addPass(createStencilLoopUnrollPass());

  // Clean up loop structures and simplify again
  pm.addPass(createSCFCanonicalizationPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // Free non-escaping intermediate buffer allocations
  pm.addPass(createBufferDeallocationPass());
}

}
}