#include "Common.h"
#include "opt_logger.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/IRMapping.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

// Fuse a pointwise operation into a following stencil operation
struct PointwiseStencilPairPattern : public RewritePattern {
  PointwiseStencilPairPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), 2, ctx) {}

  LogicalResult matchAndRewrite(Operation *stencilOp, PatternRewriter &rewriter) const override {
    if (!isStencilOp(stencilOp) || !isImageOp(stencilOp))
      return failure();

    auto k = getStencilKernelSize(stencilOp);
    if (!k.has_value())
      return failure();

    // Find the operation that produced the input image
    Value inputImg = stencilOp->getOperand(0);
    Operation *producer = inputImg.getDefiningOp();
    if (!producer || !producer->hasOneUse())
      return failure();

    // When the producer is a single pointwise operation
    if (isCheapPointwiseOp(producer) && isImageOp(producer)) {
      // Skip if the filter footprint is too large to recompute efficiently
      if (k.value() * k.value() > 64)
        return failure();

      llvm::SmallVector<Value, 2> inputImages;
      for (Value operand : producer->getOperands()) {
        if (isImageVal(operand))
          inputImages.push_back(operand);
      }
      if (inputImages.empty())
        return failure();

      Location loc = stencilOp->getLoc();
      auto imgType = ImageType::get(rewriter.getContext());
      auto pxType = PixelType::get(rewriter.getContext());

      // Create a fused loop for the input images
      auto fuseOp = rewriter.create<FuseOp>(loc, imgType, inputImages);
      Block *body = rewriter.createBlock(&fuseOp.getBody(), {}, {}, {});
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(body);

      IRMapping map;
      for (Value img : inputImages) {
        Value pixelArg = body->addArgument(pxType, loc);
        map.map(img, pixelArg);
      }

      // Compute the pointwise operation for each neighbor pixel as it is sampled
      Value neighborPixel = cloneOpAsPixel(rewriter, loc, producer, map);
      if (!neighborPixel)
        return failure();

      // Run the filter using the computed neighbor pixels
      Value stencilPixel = cloneStencilAsPixelOp(rewriter, loc, stencilOp, neighborPixel);
      if (!stencilPixel)
        return failure();

      rewriter.create<YieldOp>(loc, stencilPixel);
      rewriter.replaceOp(stencilOp, fuseOp.getResult());
      OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "PointwiseStencilPairPattern",
                        "Fused pointwise pre-processing into stencil on-the-fly", stencilOp->getLoc());
      return success();
    }

    // When the producer is an existing fused loop of pointwise operations
    if (auto producerFuseOp = dyn_cast<FuseOp>(producer)) {
      int64_t numPreOps = 0;
      for (Operation &innerOp : producerFuseOp.getBody().front()) {
        if (isa<YieldOp>(innerOp))
          continue;
        if (!isCheapPointwiseOp(&innerOp))
          return failure();
        numPreOps++;
      }

      if (k.value() * k.value() * numPreOps > 64)
        return failure();

      auto inputImages = producerFuseOp.getInputs();
      if (inputImages.empty())
        return failure();

      Location loc = stencilOp->getLoc();
      auto imgType = ImageType::get(rewriter.getContext());
      auto pxType = PixelType::get(rewriter.getContext());

      auto fuseOp = rewriter.create<FuseOp>(loc, imgType, inputImages);
      Block *body = rewriter.createBlock(&fuseOp.getBody(), {}, {}, {});
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(body);

      IRMapping map;
      for (size_t i = 0; i < inputImages.size(); ++i) {
        Value pixelArg = body->addArgument(pxType, loc);
        map.map(producerFuseOp.getBody().front().getArgument(i), pixelArg);
      }

      // Clone the chain of pointwise operations inside the new loop
      Value neighborPixel = nullptr;
      for (Operation &innerOp : producerFuseOp.getBody().front()) {
        if (auto yieldOp = dyn_cast<YieldOp>(innerOp)) {
          neighborPixel = map.lookupOrDefault(yieldOp.getValue());
          break;
        }
        Operation *cloned = rewriter.clone(innerOp, map);
        if (innerOp.getNumResults() > 0)
          map.map(innerOp.getResult(0), cloned->getResult(0));
      }

      if (!neighborPixel)
        return failure();

      // Run the filter using the computed neighbor pixels
      Value stencilPixel = cloneStencilAsPixelOp(rewriter, loc, stencilOp, neighborPixel);
      if (!stencilPixel)
        return failure();

      rewriter.create<YieldOp>(loc, stencilPixel);
      rewriter.replaceOp(stencilOp, fuseOp.getResult());
      OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "PointwiseStencilPairPattern",
                        "Fused pointwise pre-processing into stencil on-the-fly", stencilOp->getLoc());
      return success();
    }

    return failure();
  }
};

// Add a pointwise operation into an existing loop ahead of a stencil
struct PointwiseToStencilFusePattern : public OpRewritePattern<FuseOp> {
  PointwiseToStencilFusePattern(MLIRContext *ctx)
      : OpRewritePattern<FuseOp>(ctx, 3) {}

  LogicalResult matchAndRewrite(FuseOp fuseOp, PatternRewriter &rewriter) const override {
    if (fuseOp.getInputs().empty())
      return failure();

    Block &body = fuseOp.getBody().front();

    // Find the stencil operation inside this loop
    Operation *innerStencilOp = nullptr;
    for (Operation &innerOp : body) {
      if (isStencilOp(&innerOp)) {
        innerStencilOp = &innerOp;
        break;
      }
    }
    if (!innerStencilOp)
      return failure();

    auto k = getStencilKernelSize(innerStencilOp);
    if (!k.has_value())
      return failure();

    for (auto it : llvm::enumerate(fuseOp.getInputs())) {
      size_t idx = it.index();
      Value oldPixelArg = body.getArgument(idx);

      // Check if this input feeds the stencil operation
      bool reaches = (innerStencilOp->getOperand(0) == oldPixelArg);
      if (!reaches) {
        Operation *def = innerStencilOp->getOperand(0).getDefiningOp();
        while (def && def->getBlock() == &body) {
          if (llvm::is_contained(def->getOperands(), oldPixelArg)) {
            reaches = true;
            break;
          }
          if (def->getNumOperands() == 0)
            break;
          def = def->getOperand(0).getDefiningOp();
        }
      }
      if (!reaches)
        continue;

      Operation *producer = it.value().getDefiningOp();
      if (!producer || !isCheapPointwiseOp(producer) || !isImageOp(producer))
        continue;

      // Limit how many operations we recompute inside the filter
      int64_t numPreOps = 0;
      for (Operation &op : body) {
        if (&op == innerStencilOp)
          break;
        if (isPointwiseOp(&op))
          numPreOps++;
      }
      if (k.value() * k.value() * (numPreOps + 1) > 64)
        continue;

      // Make sure the producer has no other external uses
      if (!producer->hasOneUse()) {
        bool safe = true;
        for (auto *user : producer->getUsers()) {
          if (user != fuseOp.getOperation() && user->getBlock() != &body) {
            safe = false;
            break;
          }
        }
        if (!safe)
          continue;
      }

      llvm::SmallVector<Value, 2> producerImages;
      for (Value operand : producer->getOperands()) {
        if (isImageVal(operand))
          producerImages.push_back(operand);
      }
      if (producerImages.empty())
        continue;

      Location loc = fuseOp.getLoc();
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&body);

      // Map primary image to the existing argument, and add arguments for extra images
      IRMapping map;
      map.map(producerImages[0], oldPixelArg);

      llvm::SmallVector<Value, 2> newInputs;
      for (size_t pIdx = 1; pIdx < producerImages.size(); ++pIdx) {
        Value extraImg = producerImages[pIdx];
        Value newPixelArg = body.addArgument(PixelType::get(rewriter.getContext()), loc);
        map.map(extraImg, newPixelArg);
        newInputs.push_back(extraImg);
      }

      Value neighborPixel = cloneOpAsPixel(rewriter, loc, producer, map);
      if (!neighborPixel)
        continue;

      // Replace uses of the old argument with the new neighbor pixel
      Operation *neighborOp = neighborPixel.getDefiningOp();
      rewriter.replaceUsesWithIf(oldPixelArg, neighborPixel, [&](OpOperand &use) {
        return use.getOwner() != neighborOp;
      });

      // Point the loop inputs to the producer's source images
      fuseOp->setOperand(idx, producerImages[0]);
      for (Value extraImg : newInputs) {
        fuseOp.getInputsMutable().append(extraImg);
      }
      OptLogger::record("Pass 3: Pipeline & Stencil Fusion", "PointwiseToStencilFusePattern",
                        "Fused pointwise operation into existing stencil loop", fuseOp->getLoc());
      return success();
    }

    return failure();
  }
};

void populatePointwiseToStencilFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<PointwiseStencilPairPattern>(patterns.getContext());
  patterns.add<PointwiseToStencilFusePattern>(patterns.getContext());
}

}
