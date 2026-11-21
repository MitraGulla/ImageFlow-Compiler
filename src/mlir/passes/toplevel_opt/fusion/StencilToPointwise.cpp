#include "Common.h"
#include "opt_logger.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/IRMapping.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

// Fuse a stencil operation with a following pointwise operation
struct StencilPointwisePairPattern : public RewritePattern {
  StencilPointwisePairPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), 2, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {

    // check if consumer is a pointwise operation
    if (!isPointwiseOp(op) || !isImageOp(op))
      return failure();

    // find the stencil operation producing one of our inputs
    Operation *producer = nullptr;
    for (Value operand : op->getOperands()) {
      if (auto def = operand.getDefiningOp()) {
        if (isStencilOp(def) && isImageOp(def)) {
          producer = def;
          break;
        }
      }
    }
    if (!producer || !producer->hasOneUse())
      return failure();

    // collect all input images: stencil input plus any extra images used by the pointwise op
    llvm::SmallVector<Value, 4> inputImages;
    Value stencilInput = producer->getOperand(0);
    if (!isImageVal(stencilInput))
      return failure();
    inputImages.push_back(stencilInput);

    for (Value operand : op->getOperands()) {
      if (isImageVal(operand) && operand != producer->getResult(0)) {
        if (!llvm::is_contained(inputImages, operand))
          inputImages.push_back(operand);
      }
    }

    Location loc = op->getLoc();
    auto imgType = ImageType::get(rewriter.getContext());
    auto pxType = PixelType::get(rewriter.getContext());

    // Create a fused loop for all input images
    auto fuseOp = rewriter.create<FuseOp>(loc, imgType, inputImages);

    Block *body = rewriter.createBlock(&fuseOp.getBody(), {}, {}, {});
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(body);

    IRMapping map;
    for (Value img : inputImages) {
      Value pixelArg = body->addArgument(pxType, loc);
      map.map(img, pixelArg);
    }

    // Run the filter on the input pixel
    Value pixelInput = map.lookup(stencilInput);
    Value stencilPixel = cloneStencilAsPixelOp(rewriter, loc, producer, pixelInput);
    if (!stencilPixel)
      return failure();
    map.map(producer->getResult(0), stencilPixel);

    // Apply the pointwise operation right on the filtered pixel
    Value outputPixel = cloneOpAsPixel(rewriter, loc, op, map);
    if (!outputPixel)
      return failure();

    rewriter.create<YieldOp>(loc, outputPixel);
    rewriter.replaceOp(op, fuseOp.getResult());
    OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "StencilPointwisePairPattern",
                      "Fused stencil filter with following pointwise operation", op->getLoc());
    return success();
  }
};

// Fuse a stencil operation into an existing fused loop
struct StencilToPointwiseFusePattern : public OpRewritePattern<FuseOp> {
  StencilToPointwiseFusePattern(MLIRContext *ctx)
      : OpRewritePattern<FuseOp>(ctx, 3) {}

  LogicalResult matchAndRewrite(FuseOp fuseOp, PatternRewriter &rewriter) const override {
    if (fuseOp.getInputs().empty())
      return failure();

    for (auto it : llvm::enumerate(fuseOp.getInputs())) {
      Operation *producer = it.value().getDefiningOp();
      if (producer && isStencilOp(producer) && producer->hasOneUse()) {
        size_t idx = it.index();
        Value sourceImg = producer->getOperand(0);
        if (!isImageVal(sourceImg))
          continue;

        Location loc = fuseOp.getLoc();
        Block &body = fuseOp.getBody().front();

        // Stencils cannot consume another stencil inside the same fuse block
        bool bodyHasStencil = false;
        for (Operation &op : body) {
          if (isStencilOp(&op)) {
            bodyHasStencil = true;
            break;
          }
        }
        if (bodyHasStencil)
          continue;

        Value oldPixelArg = body.getArgument(idx);

        // Put the filter operation at the start of the loop body
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(&body);

        Value stencilPixel = cloneStencilAsPixelOp(rewriter, loc, producer, oldPixelArg);
        if (!stencilPixel)
          continue;

        // Replace uses of the raw pixel with the filtered result
        oldPixelArg.replaceUsesWithIf(stencilPixel, [&](OpOperand &use) {
          return use.getOwner() != stencilPixel.getDefiningOp();
        });

        // Point the loop input to the original image
        fuseOp->setOperand(idx, sourceImg);
        OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "StencilToPointwiseFusePattern",
                          "Fused stencil producer into existing pointwise loop", fuseOp.getLoc());
        return success();
      }
    }
    return failure();
  }
};

void populateStencilToPointwiseFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<StencilPointwisePairPattern>(patterns.getContext());
  patterns.add<StencilToPointwiseFusePattern>(patterns.getContext());
}

}