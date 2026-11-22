#include "Common.h"
#include "opt_logger.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Casting.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

// Check if an operation is a pointwise operation
bool isPointwiseOp(Operation *op) {
  return isa<AddOp, SubOp, MulOp, DivOp, ClampOp,
             ThresholdOp, GrayscaleOp, AndOp, OrOp, XOrOp>(op);
}

// Check if an operation is a filter or stencil
bool isStencilOp(Operation *op) {
  return isa<BlurOp, GaussianBlurOp, SharpenOp, MedianFilterOp,
             SobelOp, PrewittOp, LaplacianOp, ConvolveOp>(op);
}

// Check if an operation produces an Image result
bool isImageOp(Operation *op) {
  return op->getNumResults() == 1 && isa<ImageType>(op->getResult(0).getType());
}

// Check if an SSA value is a Image
bool isImageVal(Value v) {
  return llvm::isa<ImageType>(v.getType());
}

// Read integer constant from an SSA value
std::optional<int64_t> getConstantIntValue(Value val) {
  if (!val) return std::nullopt;
  if (auto op = val.getDefiningOp<mlir::arith::ConstantIntOp>())
    return op.value();
  if (auto op = val.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto attr = llvm::dyn_cast<IntegerAttr>(op.getValue()))
      return attr.getInt();
  }
  return std::nullopt;
}

// Read float constant from an SSA value
std::optional<double> getConstantFloatValue(Value val) {
  if (!val) return std::nullopt;
  if (auto op = val.getDefiningOp<mlir::arith::ConstantFloatOp>())
    return op.value().convertToDouble();
  if (auto op = val.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto attr = llvm::dyn_cast<FloatAttr>(op.getValue()))
      return attr.getValueAsDouble();
    if (auto attr = llvm::dyn_cast<IntegerAttr>(op.getValue()))
      return static_cast<double>(attr.getInt());
  }
  return std::nullopt;
}

// Get the kernel window size for a filter
std::optional<int64_t> getStencilKernelSize(Operation *op) {
  if (auto blur = dyn_cast<BlurOp>(op)) return getConstantIntValue(blur.getKernelSize());
  if (auto gblur = dyn_cast<GaussianBlurOp>(op)) return getConstantIntValue(gblur.getKernelSize());
  if (auto med = dyn_cast<MedianFilterOp>(op)) return getConstantIntValue(med.getKernelSize());
  if (isa<SobelOp, PrewittOp, SharpenOp, LaplacianOp>(op)) return 3;
  if (auto conv = dyn_cast<ConvolveOp>(op)) {
    if (auto kConst = conv.getKernel().getDefiningOp<KernelConstantOp>()) {
      int64_t r = kConst.getRows();
      int64_t c = kConst.getCols();
      return std::max(r, c);
    }
  }
  return std::nullopt;
}

// Check if an operation is fast enough to fuse before a filter
bool isCheapPointwiseOp(Operation *op) {
  if (!isPointwiseOp(op))
    return false;

  // Division by another image is slow
  if (auto divOp = dyn_cast<DivOp>(op)) {
    if (isImageVal(divOp.getRhs()))
      return false;
  }
  return true;
}

void collectReachedStencils(Block &body, Value arg, llvm::SmallVectorImpl<Operation *> &out) {
  llvm::SmallVector<Value, 8> worklist = {arg};
  llvm::DenseSet<Value> visited;
  llvm::DenseSet<Operation *> seenStencils;
  while (!worklist.empty()) {
    Value curr = worklist.pop_back_val();
    if (!visited.insert(curr).second)
      continue;
    for (Operation *user : curr.getUsers()) {
      if (user->getBlock() != &body)
        continue;
      if (isStencilOp(user)) {
        if (seenStencils.insert(user).second)
          out.push_back(user);
      }
      for (Value res : user->getResults()) {
        worklist.push_back(res);
      }
    }
  }
}

bool reachesStencil(Block &body, Value arg) {
  llvm::SmallVector<Operation *, 4> stencils;
  collectReachedStencils(body, arg, stencils);
  return !stencils.empty();
}

// Clone an image operation into a pixel-level operation inside a fused block
Value cloneOpAsPixel(OpBuilder &b, Location loc, Operation *op, const IRMapping &map) {
  auto pxType = PixelType::get(b.getContext());
  OperationState state(loc, op->getName());
  for (Value operand : op->getOperands()) {
    if (map.contains(operand)) {
      state.addOperands(map.lookup(operand));
    } else {
      state.addOperands(operand);
    }
  }
  state.addAttributes(op->getAttrs());
  state.addTypes({pxType});
  Operation *newOp = b.create(state);
  return newOp->getResult(0);
}

// Clone a filter to run on a single pixel inside a fused block
Value cloneStencilAsPixelOp(OpBuilder &b, Location loc, Operation *op, Value inputPixel) {
  auto pxType = PixelType::get(b.getContext());
  OperationState state(loc, op->getName());
  state.addOperands({inputPixel});
  for (size_t i = 1; i < op->getNumOperands(); ++i) {
    state.addOperands(op->getOperand(i));
  }
  state.addAttributes(op->getAttrs());
  state.addTypes({pxType});
  Operation *newOp = b.create(state);
  return newOp->getResult(0);
}

// Merge two chained fuse blocks into a single block
struct FuseMergePattern : public OpRewritePattern<FuseOp> {
  FuseMergePattern(MLIRContext *ctx) : OpRewritePattern<FuseOp>(ctx, /*benefit=*/4) {}

  LogicalResult matchAndRewrite(FuseOp consumerFuse, PatternRewriter &rewriter) const override {
    for (auto it : llvm::enumerate(consumerFuse.getInputs())) {
      auto producerFuse = it.value().getDefiningOp<FuseOp>();
      if (!producerFuse || !producerFuse->hasOneUse() || producerFuse.getInputs().size() != 1)
        continue;

      size_t idx = it.index();
      Block &producerBody = producerFuse.getBody().front();
      auto producerYield = dyn_cast<YieldOp>(producerBody.getTerminator());
      if (!producerYield)
        continue;

      Block &consumerBody = consumerFuse.getBody().front();
      Value consumerArg = consumerBody.getArgument(idx);

      // Do not merge if producer and consumer both have stencils, or if consumerArg
      // transitively reaches a stencil and producer contains non-cheap ops or blows cost budget
      bool producerHasStencil = false;
      bool producerAllCheapPointwise = true;
      int64_t producerOps = 0;
      for (Operation &op : producerBody.without_terminator()) {
        if (isStencilOp(&op))
          producerHasStencil = true;
        if (!isCheapPointwiseOp(&op))
          producerAllCheapPointwise = false;
        producerOps++;
      }
      bool consumerHasStencil = false;
      for (Operation &op : consumerBody.without_terminator()) {
        if (isStencilOp(&op)) {
          consumerHasStencil = true;
          break;
        }
      }
      if (producerHasStencil && consumerHasStencil)
        continue;

      llvm::SmallVector<Operation *, 4> reachedStencils;
      collectReachedStencils(consumerBody, consumerArg, reachedStencils);
      if (!reachedStencils.empty()) {
        if (!producerAllCheapPointwise)
          continue;
        bool exceedsBudget = false;
        for (Operation *stOp : reachedStencils) {
          auto k = getStencilKernelSize(stOp);
          if (!k.has_value()) {
            exceedsBudget = true;
            break;
          }
          int64_t existingPreOps = 0;
          for (Operation &op : consumerBody.without_terminator()) {
            if (&op == stOp) break;
            if (isPointwiseOp(&op)) existingPreOps++;
          }
          if (k.value() * k.value() * (existingPreOps + producerOps) > 64) {
            exceedsBudget = true;
            break;
          }
        }
        if (exceedsBudget)
          continue;
      }

      // Save uses of the consumer argument before inlining
      llvm::SmallVector<OpOperand *> oldUses;
      for (OpOperand &use : consumerArg.getUses()) {
        oldUses.push_back(&use);
      }

      // Copy producer operations into the consumer block
      rewriter.setInsertionPointToStart(&consumerBody);
      IRMapping map;
      map.map(producerBody.getArgument(0), consumerArg);

      for (Operation &op : producerBody.without_terminator()) {
        rewriter.clone(op, map);
      }

      Value yieldedPixel = map.lookup(producerYield.getValue());

      // Replace old uses with the producer's final yielded pixel
      for (OpOperand *use : oldUses) {
        use->set(yieldedPixel);
      }

      // Point the consumer input to the producer's original input image
      consumerFuse->setOperand(idx, producerFuse.getInputs()[0]);
      OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "FuseMergePattern",
                        "Merged adjacent fused blocks into single kernel", consumerFuse.getLoc());
      return success();
    }
    return failure();
  }
};

// If a fused block takes the same image twice, combine them into one input
struct DeduplicateFuseInputsPattern : public OpRewritePattern<FuseOp> {
  DeduplicateFuseInputsPattern(MLIRContext *ctx)
      : OpRewritePattern<FuseOp>(ctx, /*benefit=*/1) {}

  LogicalResult matchAndRewrite(FuseOp fuseOp, PatternRewriter &rewriter) const override {
    if (fuseOp.getInputs().size() <= 1)
      return failure();

    Block &body = fuseOp.getBody().front();
    for (size_t i = 0; i < fuseOp.getInputs().size(); ++i) {
      for (size_t j = i + 1; j < fuseOp.getInputs().size(); ++j) {
        if (fuseOp.getInputs()[i] == fuseOp.getInputs()[j]) {
          rewriter.replaceAllUsesWith(body.getArgument(j), body.getArgument(i));
          rewriter.modifyOpInPlace(fuseOp, [&]() {
            body.eraseArgument(j);
            fuseOp->eraseOperand(j);
          });
          OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "DeduplicateFuseInputsPattern",
                            "Deduplicated redundant image inputs in fused kernel", fuseOp.getLoc());
          return success();
        }
      }
    }
    return failure();
  }
};

// Register cleanup patterns for fused operations
void populateFuseOpCleanupPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseMergePattern>(patterns.getContext());
  patterns.add<DeduplicateFuseInputsPattern>(patterns.getContext());
}

}