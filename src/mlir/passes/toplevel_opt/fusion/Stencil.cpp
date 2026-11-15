#include "Common.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include <cmath>

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

// Combine two Gaussian blurs in a row into a single blur
// gaussian_blur(gaussian_blur(img, k1, s1), k2, s2) -> gaussian_blur(img, k_eff, s_eff)
struct GaussianCascadePattern : public OpRewritePattern<GaussianBlurOp> {
  GaussianCascadePattern(MLIRContext *ctx) : OpRewritePattern<GaussianBlurOp>(ctx, 3) {}

  LogicalResult matchAndRewrite(GaussianBlurOp outerBlur, PatternRewriter &rewriter) const override {
    Value inputImg = outerBlur.getInput();
    auto innerBlur = inputImg.getDefiningOp<GaussianBlurOp>();
    if (!innerBlur || !innerBlur->hasOneUse())
      return failure();

    auto k1 = getConstantIntValue(innerBlur.getKernelSize());
    auto k2 = getConstantIntValue(outerBlur.getKernelSize());
    auto s1 = getConstantFloatValue(innerBlur.getSigma());
    auto s2 = getConstantFloatValue(outerBlur.getSigma());

    if (!k1.has_value() || !k2.has_value() || !s1.has_value() || !s2.has_value())
      return failure();

    int64_t kEff = k1.value() + k2.value() - 1;
    // Kernel size must stay odd
    if (kEff % 2 == 0)
      kEff += 1;

    double sEff = std::sqrt(s1.value() * s1.value() + s2.value() * s2.value());

    Location loc = outerBlur.getLoc();
    auto kEffAttr = rewriter.getI32IntegerAttr(static_cast<int32_t>(kEff));
    auto sEffAttr = rewriter.getF32FloatAttr(static_cast<float>(sEff));
    auto kEffVal = rewriter.create<mlir::arith::ConstantOp>(loc, kEffAttr);
    auto sEffVal = rewriter.create<mlir::arith::ConstantOp>(loc, sEffAttr);

    rewriter.replaceOpWithNewOp<GaussianBlurOp>(
        outerBlur,
        outerBlur.getType(),
        innerBlur.getInput(),
        kEffVal,
        sEffVal,
        outerBlur.getBoundaryAttr());
    return success();
  }
};

// Combine Sobel X and Y gradients added together into a single Sobel "BOTH"
// sobel(img, "X") + sobel(img, "Y") -> sobel(img, "BOTH")
struct SobelBothPattern : public OpRewritePattern<AddOp> {
  SobelBothPattern(MLIRContext *ctx) : OpRewritePattern<AddOp>(ctx, 3) {}

  LogicalResult matchAndRewrite(AddOp addOp, PatternRewriter &rewriter) const override {
    auto sobelLhs = addOp.getLhs().getDefiningOp<SobelOp>();
    auto sobelRhs = addOp.getRhs().getDefiningOp<SobelOp>();
    if (!sobelLhs || !sobelRhs)
      return failure();

    // Must operate on the same input
    if (sobelLhs.getInput() != sobelRhs.getInput())
      return failure();

    if (!sobelLhs->hasOneUse() || !sobelRhs->hasOneUse())
      return failure();

    StringRef dirLhs = sobelLhs.getDirection();
    StringRef dirRhs = sobelRhs.getDirection();

    // One must be horizontal and the other vertical
    bool isLhsX = (dirLhs == "X" || dirLhs == "HORIZONTAL");
    bool isLhsY = (dirLhs == "Y" || dirLhs == "VERTICAL");
    bool isRhsX = (dirRhs == "X" || dirRhs == "HORIZONTAL");
    bool isRhsY = (dirRhs == "Y" || dirRhs == "VERTICAL");
    bool isComplementary = (isLhsX && isRhsY) || (isLhsY && isRhsX);
    if (!isComplementary)
      return failure();

    rewriter.replaceOpWithNewOp<SobelOp>(
        addOp,
        addOp.getType(),
        sobelLhs.getInput(),
        rewriter.getStringAttr("BOTH"),
        sobelLhs.getBoundaryAttr());
    return success();
  }
};

// Combine Prewitt X and Y gradients added together into a single Prewitt "BOTH"
// prewitt(img, "X") + prewitt(img, "Y") -> prewitt(img, "BOTH")
struct PrewittBothPattern : public OpRewritePattern<AddOp> {
  PrewittBothPattern(MLIRContext *ctx) : OpRewritePattern<AddOp>(ctx, 3) {}

  LogicalResult matchAndRewrite(AddOp addOp, PatternRewriter &rewriter) const override {
    auto prewittLhs = addOp.getLhs().getDefiningOp<PrewittOp>();
    auto prewittRhs = addOp.getRhs().getDefiningOp<PrewittOp>();
    if (!prewittLhs || !prewittRhs)
      return failure();

    // Must operate on the same input
    if (prewittLhs.getInput() != prewittRhs.getInput())
      return failure();

    if (!prewittLhs->hasOneUse() || !prewittRhs->hasOneUse())
      return failure();

    StringRef dirLhs = prewittLhs.getDirection();
    StringRef dirRhs = prewittRhs.getDirection();

    // One must be horizontal and the other vertical
    bool isLhsX = (dirLhs == "X" || dirLhs == "HORIZONTAL");
    bool isLhsY = (dirLhs == "Y" || dirLhs == "VERTICAL");
    bool isRhsX = (dirRhs == "X" || dirRhs == "HORIZONTAL");
    bool isRhsY = (dirRhs == "Y" || dirRhs == "VERTICAL");
    bool isComplementary = (isLhsX && isRhsY) || (isLhsY && isRhsX);
    if (!isComplementary)
      return failure();

    rewriter.replaceOpWithNewOp<PrewittOp>(
        addOp,
        addOp.getType(),
        prewittLhs.getInput(),
        rewriter.getStringAttr("BOTH"),
        prewittLhs.getBoundaryAttr());
    return success();
  }
};

// Combine two convolutions into one at compile time by convolving their kernels
// convolve(convolve(img, K1), K2) -> convolve(img, K1 * K2)
struct KernelCascadePattern : public OpRewritePattern<ConvolveOp> {
  KernelCascadePattern(MLIRContext *ctx) : OpRewritePattern<ConvolveOp>(ctx, 3) {}

  LogicalResult matchAndRewrite(ConvolveOp outerConvolve, PatternRewriter &rewriter) const override {
    Value inputImg = outerConvolve.getInput();
    auto innerConvolve = inputImg.getDefiningOp<ConvolveOp>();
    if (!innerConvolve || !innerConvolve->hasOneUse())
      return failure();

    // Both must use constant kernels
    auto k1Const = innerConvolve.getKernel().getDefiningOp<KernelConstantOp>();
    auto k2Const = outerConvolve.getKernel().getDefiningOp<KernelConstantOp>();
    if (!k1Const || !k2Const)
      return failure();

    // Boundary modes must match
    if (innerConvolve.getBoundary() != outerConvolve.getBoundary())
      return failure();

    int32_t r1 = k1Const.getRows();
    int32_t c1 = k1Const.getCols();
    int32_t r2 = k2Const.getRows();
    int32_t c2 = k2Const.getCols();

    int32_t rEff = r1 + r2 - 1;
    int32_t cEff = c1 + c2 - 1;

    // Only combine if the resulting kernel is small (5x5 or smaller)
    if (rEff > 5 || cEff > 5)
      return failure();

    ArrayAttr vals1 = k1Const.getValues();
    ArrayAttr vals2 = k2Const.getValues();

    SmallVector<double, 25> v1, v2;
    for (Attribute a : vals1)
      v1.push_back(cast<FloatAttr>(a).getValueAsDouble());
    for (Attribute a : vals2)
      v2.push_back(cast<FloatAttr>(a).getValueAsDouble());

    // Convolve the two 2D kernels together
    SmallVector<Attribute, 25> vEffAttrs;
    vEffAttrs.reserve(rEff * cEff);
    for (int32_t r = 0; r < rEff; ++r) {
      for (int32_t c = 0; c < cEff; ++c) {
        double sum = 0.0;
        for (int32_t i = 0; i < r1; ++i) {
          for (int32_t j = 0; j < c1; ++j) {
            int32_t rPrev = r - i;
            int32_t cPrev = c - j;
            if (rPrev >= 0 && rPrev < r2 && cPrev >= 0 && cPrev < c2) {
              sum += v1[i * c1 + j] * v2[rPrev * c2 + cPrev];
            }
          }
        }
        vEffAttrs.push_back(rewriter.getF64FloatAttr(sum));
      }
    }

    Location loc = outerConvolve.getLoc();
    auto newKernel = rewriter.create<KernelConstantOp>(
        loc,
        rewriter.getType<KernelType>(),
        rewriter.getI32IntegerAttr(rEff),
        rewriter.getI32IntegerAttr(cEff),
        rewriter.getArrayAttr(vEffAttrs));

    rewriter.replaceOpWithNewOp<ConvolveOp>(
        outerConvolve,
        outerConvolve.getType(),
        innerConvolve.getInput(),
        newKernel.getResult(),
        outerConvolve.getBoundaryAttr());
    return success();
  }
};

void populateStencilCascadeFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<GaussianCascadePattern>(patterns.getContext());
  patterns.add<SobelBothPattern>(patterns.getContext());
  patterns.add<PrewittBothPattern>(patterns.getContext());
  patterns.add<KernelCascadePattern>(patterns.getContext());
}

}
