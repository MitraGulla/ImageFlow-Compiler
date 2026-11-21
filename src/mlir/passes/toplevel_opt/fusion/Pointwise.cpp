#include "Common.h"
#include "opt_logger.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/IRMapping.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

// Fuse two pointwise operations into one loop
struct PointwisePairFusionPattern : public RewritePattern {
  PointwisePairFusionPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), 2, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    if (!isPointwiseOp(op) || !isImageOp(op))
      return failure();

    // Find the previous operation that created one of our input images
    Operation *producer = nullptr;
    for (Value operand : op->getOperands()) {
      if (auto def = operand.getDefiningOp()) {
        if (isPointwiseOp(def) && isImageOp(def)) {
          producer = def;
          break;
        }
      }
    }
    if (!producer || !producer->hasOneUse())
      return failure();

    // Collect the input images needed by both operations
    llvm::SmallVector<Value, 4> inputImages;
    auto addInput = [&](Value v) {
      if (isImageVal(v) && v != producer->getResult(0)) {
        if (!llvm::is_contained(inputImages, v))
          inputImages.push_back(v);
      }
    };

    for (Value operand : producer->getOperands()) addInput(operand);
    for (Value operand : op->getOperands()) addInput(operand);

    if (inputImages.empty())
      return failure();

    Location loc = op->getLoc();
    auto imgType = ImageType::get(rewriter.getContext());
    auto pxType = PixelType::get(rewriter.getContext());

    // Create the fused loop where each input image becomes a pixel argument
    auto fuseOp = rewriter.create<FuseOp>(loc, imgType, inputImages);

    Block *body = rewriter.createBlock(&fuseOp.getBody(), {}, {}, {});
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(body);

    IRMapping map;
    for (Value img : inputImages) {
      Value pixelArg = body->addArgument(pxType, loc);
      map.map(img, pixelArg);
    }

    // Run both operations inside the loop at the pixel level
    Value firstPixel = cloneOpAsPixel(rewriter, loc, producer, map);
    if (!firstPixel)
      return failure();
    map.map(producer->getResult(0), firstPixel);

    Value secondPixel = cloneOpAsPixel(rewriter, loc, op, map);
    if (!secondPixel)
      return failure();

    rewriter.create<YieldOp>(loc, secondPixel);

    rewriter.replaceOp(op, fuseOp.getResult());
    OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "PointwisePairFusionPattern",
                      "Fused pointwise operations into a single loop (eliminated intermediate image buffer)", op->getLoc());
    return success();
  }
};

// Add another pointwise operation into an existing fused loop
struct PointwiseChainFusePattern : public RewritePattern {
  PointwiseChainFusePattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), 3, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    if (!isPointwiseOp(op) || !isImageOp(op))
      return failure();

    // Check if this operation uses the output of an existing fused loop
    FuseOp fuseOp = nullptr;
    for (Value operand : op->getOperands()) {
      if (auto def = operand.getDefiningOp<FuseOp>()) {
        fuseOp = def;
        break;
      }
    }
    if (!fuseOp || !fuseOp->hasOneUse())
      return failure();

    Block &body = fuseOp.getBody().front();
    auto yieldOp = dyn_cast<YieldOp>(body.getTerminator());
    if (!yieldOp)
      return failure();

    Location loc = op->getLoc();
    auto pxType = PixelType::get(rewriter.getContext());

    IRMapping map;
    map.map(fuseOp.getResult(), yieldOp.getValue());

    for (auto it : llvm::zip(fuseOp.getInputs(), body.getArguments())) {
      map.map(std::get<0>(it), std::get<1>(it));
    }

    // Pass in any new input image that this operation needs
    for (Value operand : op->getOperands()) {
      if (isImageVal(operand) && operand != fuseOp.getResult()) {
        if (!map.contains(operand)) {
          fuseOp->insertOperands(fuseOp.getNumOperands(), {operand});
          Value newPixelArg = body.addArgument(pxType, loc);
          map.map(operand, newPixelArg);
        }
      }
    }

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(yieldOp);

    // Insert the operation at the end of the loop and update the output pixel
    Value newPixel = cloneOpAsPixel(rewriter, loc, op, map);
    if (!newPixel)
      return failure();

    yieldOp->setOperand(0, newPixel);
    rewriter.replaceOp(op, fuseOp.getResult());
    OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "PointwiseChainFusePattern",
                      "Fused additional pointwise operation into existing loop", op->getLoc());
    return success();
  }
};

void populatePointwiseFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<PointwisePairFusionPattern>(patterns.getContext());
  patterns.add<PointwiseChainFusePattern>(patterns.getContext());
}

}
