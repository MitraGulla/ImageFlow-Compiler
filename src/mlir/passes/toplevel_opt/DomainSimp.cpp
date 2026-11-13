#include "Passes.h"
#include "mlir/Dialect/ImageFlowOps.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Casting.h"
#include <optional>

namespace imageflow {

// Read integer constant from an SSA value
static std::optional<int64_t> getConstantIntValue(mlir::Value val) {
  if (!val) return std::nullopt;
  if (auto op = val.getDefiningOp<mlir::arith::ConstantIntOp>())
    return op.value();
  if (auto op = val.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto attr = llvm::dyn_cast<mlir::IntegerAttr>(op.getValue()))
      return attr.getInt();
  }
  return std::nullopt;
}

// Read float constant from an SSA value
static std::optional<double> getConstantFloatValue(mlir::Value val) {
  if (!val) return std::nullopt;
  if (auto op = val.getDefiningOp<mlir::arith::ConstantFloatOp>())
    return op.value().convertToDouble();
  if (auto op = val.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto attr = llvm::dyn_cast<mlir::FloatAttr>(op.getValue()))
      return attr.getValueAsDouble();
    if (auto attr = llvm::dyn_cast<mlir::IntegerAttr>(op.getValue()))
      return static_cast<double>(attr.getInt());
  }
  return std::nullopt;
}

// Check if an operation is a spatial filter and simple arithmetic that commutes with grayscale
static bool isSpatialFilter(mlir::Operation *op) {
  return llvm::isa<mlir::imageflow::BlurOp,
                   mlir::imageflow::GaussianBlurOp,
                   mlir::imageflow::LaplacianOp,
                   mlir::imageflow::SharpenOp,
                   mlir::imageflow::SobelOp,
                   mlir::imageflow::PrewittOp,
                   mlir::imageflow::ConvolveOp>(op);
}

static bool isScalarMath(mlir::Operation *op) {
  return llvm::isa<mlir::imageflow::MulOp,
                   mlir::imageflow::AddOp,
                   mlir::imageflow::SubOp,
                   mlir::imageflow::DivOp>(op);
}


// Run grayscale first before spatial filters and scalar math
struct GrayscaleFirstPattern : public mlir::OpRewritePattern<mlir::imageflow::GrayscaleOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::GrayscaleOp grayOp,
                                      mlir::PatternRewriter &rewriter) const override {
    mlir::Value input = grayOp.getInput();
    mlir::Operation *producer = input.getDefiningOp();
    if (!producer || !producer->hasOneUse())
      return mlir::failure();

    auto loc = grayOp.getLoc();
    auto imgType = grayOp.getType();

    // Spatial filter (blur, sobel, sharpen, prewitt, laplacian, convolve)  
    if (isSpatialFilter(producer)) {
      auto newGray = rewriter.create<mlir::imageflow::GrayscaleOp>(loc, imgType, producer->getOperand(0));
      mlir::IRMapping mapping;
      mapping.map(producer->getOperand(0), newGray.getResult());
      mlir::Operation *newFilter = rewriter.clone(*producer, mapping);
      rewriter.replaceOp(grayOp, newFilter->getResult(0));
      return mlir::success();
    }

    // Scalar arithmetic (mul, add, sub, div with a constant)
    if (isScalarMath(producer)) {
      if (getConstantFloatValue(producer->getOperand(1)).has_value()) {
        auto newGray = rewriter.create<mlir::imageflow::GrayscaleOp>(loc, imgType, producer->getOperand(0));
        mlir::IRMapping mapping;
        mapping.map(producer->getOperand(0), newGray.getResult());
        mlir::Operation *newMath = rewriter.clone(*producer, mapping);
        rewriter.replaceOp(grayOp, newMath->getResult(0));
        return mlir::success();
      }
    }

    return mlir::failure();
  }
};

// If the image is already grayscale, remove the extra grayscale
struct RemoveExtraGrayscalePattern : public mlir::OpRewritePattern<mlir::imageflow::GrayscaleOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::GrayscaleOp grayOp,
                                      mlir::PatternRewriter &rewriter) const override {
    mlir::Value input = grayOp.getInput();
    mlir::Operation *producer = input.getDefiningOp();
    if (!producer)
      return mlir::failure();

    // Already 1-channel monochrome (Grayscale or Threshold)
    if (llvm::isa<mlir::imageflow::GrayscaleOp,
                  mlir::imageflow::ThresholdOp>(producer)) {
      rewriter.replaceOp(grayOp, input);
      return mlir::success();
    }

    return mlir::failure();
  }
};


// Filters with 1x1 window sample only the center pixel -> remove filter
template <typename FilterOp>
struct Remove1x1FilterPattern : public mlir::OpRewritePattern<FilterOp> {
  using mlir::OpRewritePattern<FilterOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(FilterOp filterOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto k = getConstantIntValue(filterOp.getKernelSize());
    if (k.has_value() && k.value() <= 1) {
      rewriter.replaceOp(filterOp, filterOp.getInput());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// Sharpen with 0 strength does nothing -> remove sharpen
struct RemoveZeroSharpenPattern : public mlir::OpRewritePattern<mlir::imageflow::SharpenOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::SharpenOp sharpOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto strength = getConstantFloatValue(sharpOp.getStrength());
    if (strength.has_value() && strength.value() == 0.0) {
      rewriter.replaceOp(sharpOp, sharpOp.getInput());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// Threshold already keeps values between 0 and 1 -> remove redundant clamp
struct RemoveClampAfterThresholdPattern : public mlir::OpRewritePattern<mlir::imageflow::ClampOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::ClampOp clampOp,
                                      mlir::PatternRewriter &rewriter) const override {
    mlir::Value input = clampOp.getInput();
    if (!input.getDefiningOp<mlir::imageflow::ThresholdOp>())
      return mlir::failure();

    auto minVal = getConstantFloatValue(clampOp.getMinVal());
    auto maxVal = getConstantFloatValue(clampOp.getMaxVal());

    if (minVal.has_value() && maxVal.has_value()) {
      if (minVal.value() <= 0.0 && maxVal.value() >= 255.0) {
        rewriter.replaceOp(clampOp, input);
        return mlir::success();
      }
    }
    return mlir::failure();
  }
};

// Merge clamp(clamp(img, min1, max1), min2, max2) into a single clamp
struct MergeClampsPattern : public mlir::OpRewritePattern<mlir::imageflow::ClampOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::ClampOp clamp2,
                                      mlir::PatternRewriter &rewriter) const override {
    auto clamp1 = clamp2.getInput().getDefiningOp<mlir::imageflow::ClampOp>();
    if (!clamp1 || !clamp1->hasOneUse())
      return mlir::failure();

    auto min1 = getConstantFloatValue(clamp1.getMinVal());
    auto max1 = getConstantFloatValue(clamp1.getMaxVal());
    auto min2 = getConstantFloatValue(clamp2.getMinVal());
    auto max2 = getConstantFloatValue(clamp2.getMaxVal());

    if (min1.has_value() && max1.has_value() && min2.has_value() && max2.has_value()) {
      double newMin = std::max(min1.value(), min2.value());
      double newMax = std::min(max1.value(), max2.value());

      auto loc = clamp2.getLoc();
      auto minAttr = rewriter.getF32FloatAttr(static_cast<float>(newMin));
      auto maxAttr = rewriter.getF32FloatAttr(static_cast<float>(newMax));
      auto cMin = rewriter.create<mlir::arith::ConstantOp>(loc, minAttr);
      auto cMax = rewriter.create<mlir::arith::ConstantOp>(loc, maxAttr);

      rewriter.replaceOpWithNewOp<mlir::imageflow::ClampOp>(
          clamp2, clamp2.getType(), clamp1.getInput(), cMin, cMax);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// Threshold on already thresholded image is removed
struct RemoveDoubleThresholdPattern : public mlir::OpRewritePattern<mlir::imageflow::ThresholdOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::ThresholdOp threshOp,
                                      mlir::PatternRewriter &rewriter) const override {
    mlir::Value input = threshOp.getInput();
    if (input.getDefiningOp<mlir::imageflow::ThresholdOp>()) {
      rewriter.replaceOp(threshOp, input);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// Rotate by 0 or 360 degrees gives the same image -> remove rotate
struct RotateZeroPattern : public mlir::OpRewritePattern<mlir::imageflow::RotateOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::RotateOp rotOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto angle = getConstantIntValue(rotOp.getAngle());
    if (angle.has_value()) {
      int64_t deg = ((angle.value() % 360) + 360) % 360;
      if (deg == 0) {
        rewriter.replaceOp(rotOp, rotOp.getInput());
        return mlir::success();
      }
    }
    return mlir::failure();
  }
};

// Flipping twice in the same direction gives the same image -> remove both flips
struct DoubleFlipPattern : public mlir::OpRewritePattern<mlir::imageflow::FlipOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::FlipOp flip2,
                                      mlir::PatternRewriter &rewriter) const override {
    auto flip1 = flip2.getInput().getDefiningOp<mlir::imageflow::FlipOp>();
    if (!flip1 || !flip1->hasOneUse())
      return mlir::failure();

    if (flip1.getDirection() == flip2.getDirection()) {
      rewriter.replaceOp(flip2, flip1.getInput());
      return mlir::success();
    }

    return mlir::failure();
  }
};

// img + 0.0 or 0.0 + img -> img
struct AddZeroPattern : public mlir::OpRewritePattern<mlir::imageflow::AddOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::AddOp addOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto rhsVal = getConstantFloatValue(addOp.getRhs());
    if (rhsVal.has_value() && rhsVal.value() == 0.0) {
      rewriter.replaceOp(addOp, addOp.getLhs());
      return mlir::success();
    }
    auto lhsVal = getConstantFloatValue(addOp.getLhs());
    if (lhsVal.has_value() && lhsVal.value() == 0.0) {
      rewriter.replaceOp(addOp, addOp.getRhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img - 0.0 -> img
struct SubZeroPattern : public mlir::OpRewritePattern<mlir::imageflow::SubOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::SubOp subOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto rhsVal = getConstantFloatValue(subOp.getRhs());
    if (rhsVal.has_value() && rhsVal.value() == 0.0) {
      rewriter.replaceOp(subOp, subOp.getLhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img * 1.0 or 1.0 * img -> img
struct MulOnePattern : public mlir::OpRewritePattern<mlir::imageflow::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::MulOp mulOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto rhsVal = getConstantFloatValue(mulOp.getRhs());
    if (rhsVal.has_value() && rhsVal.value() == 1.0) {
      rewriter.replaceOp(mulOp, mulOp.getLhs());
      return mlir::success();
    }
    auto lhsVal = getConstantFloatValue(mulOp.getLhs());
    if (lhsVal.has_value() && lhsVal.value() == 1.0) {
      rewriter.replaceOp(mulOp, mulOp.getRhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img / 1.0 -> img
struct DivOnePattern : public mlir::OpRewritePattern<mlir::imageflow::DivOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::DivOp divOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto rhsVal = getConstantFloatValue(divOp.getRhs());
    if (rhsVal.has_value() && rhsVal.value() == 1.0) {
      rewriter.replaceOp(divOp, divOp.getLhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img & 255 -> img (mask with all ones is the same image)
struct And255Pattern : public mlir::OpRewritePattern<mlir::imageflow::AndOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::AndOp andOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto rhsVal = getConstantIntValue(andOp.getRhs());
    if (rhsVal.has_value() && (rhsVal.value() == 255 || rhsVal.value() == 0xFF)) {
      rewriter.replaceOp(andOp, andOp.getLhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img | 0 -> img
struct OrZeroPattern : public mlir::OpRewritePattern<mlir::imageflow::OrOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::OrOp orOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto rhsVal = getConstantIntValue(orOp.getRhs());
    if (rhsVal.has_value() && rhsVal.value() == 0) {
      rewriter.replaceOp(orOp, orOp.getLhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img ^ 0 or 0 ^ img -> img
struct XorZeroPattern : public mlir::OpRewritePattern<mlir::imageflow::XOrOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::XOrOp xorOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto rhsVal = getConstantIntValue(xorOp.getRhs());
    if (rhsVal.has_value() && rhsVal.value() == 0) {
      rewriter.replaceOp(xorOp, xorOp.getLhs());
      return mlir::success();
    }
    auto lhsVal = getConstantIntValue(xorOp.getLhs());
    if (lhsVal.has_value() && lhsVal.value() == 0) {
      rewriter.replaceOp(xorOp, xorOp.getRhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img & img -> img
struct AndSelfPattern : public mlir::OpRewritePattern<mlir::imageflow::AndOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::AndOp andOp,
                                      mlir::PatternRewriter &rewriter) const override {
    if (andOp.getLhs() == andOp.getRhs()) {
      rewriter.replaceOp(andOp, andOp.getLhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// img | img -> img
struct OrSelfPattern : public mlir::OpRewritePattern<mlir::imageflow::OrOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::OrOp orOp,
                                      mlir::PatternRewriter &rewriter) const override {
    if (orOp.getLhs() == orOp.getRhs()) {
      rewriter.replaceOp(orOp, orOp.getLhs());
      return mlir::success();
    }
    return mlir::failure();
  }
};

// (%img * c1) * c2 -> %img * (c1 * c2)
struct MulChainPattern : public mlir::OpRewritePattern<mlir::imageflow::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::MulOp op2,
                                      mlir::PatternRewriter &rewriter) const override {
    auto op1 = op2.getLhs().getDefiningOp<mlir::imageflow::MulOp>();
    if (!op1 || !op1->hasOneUse())
      return mlir::failure();

    auto c2 = getConstantFloatValue(op2.getRhs());
    auto c1 = getConstantFloatValue(op1.getRhs());
    if (c1.has_value() && c2.has_value()) {
      float combinedVal = static_cast<float>(c1.value() * c2.value());
      auto loc = op2.getLoc();
      auto cCombined = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getF32FloatAttr(combinedVal));
      rewriter.replaceOpWithNewOp<mlir::imageflow::MulOp>(
          op2, op2.getType(), op1.getLhs(), cCombined);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// (%img + c1) + c2 -> %img + (c1 + c2)
struct AddChainPattern : public mlir::OpRewritePattern<mlir::imageflow::AddOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::AddOp op2,
                                      mlir::PatternRewriter &rewriter) const override {
    auto op1 = op2.getLhs().getDefiningOp<mlir::imageflow::AddOp>();
    if (!op1 || !op1->hasOneUse())
      return mlir::failure();

    auto c2 = getConstantFloatValue(op2.getRhs());
    auto c1 = getConstantFloatValue(op1.getRhs());
    if (c1.has_value() && c2.has_value()) {
      float combinedVal = static_cast<float>(c1.value() + c2.value());
      auto loc = op2.getLoc();
      auto cCombined = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getF32FloatAttr(combinedVal));
      rewriter.replaceOpWithNewOp<mlir::imageflow::AddOp>(
          op2, op2.getType(), op1.getLhs(), cCombined);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// (%img - c1) - c2 -> %img - (c1 + c2)
struct SubChainPattern : public mlir::OpRewritePattern<mlir::imageflow::SubOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::SubOp op2,
                                      mlir::PatternRewriter &rewriter) const override {
    auto op1 = op2.getLhs().getDefiningOp<mlir::imageflow::SubOp>();
    if (!op1 || !op1->hasOneUse())
      return mlir::failure();

    auto c2 = getConstantFloatValue(op2.getRhs());
    auto c1 = getConstantFloatValue(op1.getRhs());
    if (c1.has_value() && c2.has_value()) {
      float combinedVal = static_cast<float>(c1.value() + c2.value());
      auto loc = op2.getLoc();
      auto cCombined = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getF32FloatAttr(combinedVal));
      rewriter.replaceOpWithNewOp<mlir::imageflow::SubOp>(
          op2, op2.getType(), op1.getLhs(), cCombined);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// (%img / c1) / c2 -> %img / (c1 * c2)
struct DivChainPattern : public mlir::OpRewritePattern<mlir::imageflow::DivOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::DivOp op2,
                                      mlir::PatternRewriter &rewriter) const override {
    auto op1 = op2.getLhs().getDefiningOp<mlir::imageflow::DivOp>();
    if (!op1 || !op1->hasOneUse())
      return mlir::failure();

    auto c2 = getConstantFloatValue(op2.getRhs());
    auto c1 = getConstantFloatValue(op1.getRhs());
    if (c1.has_value() && c2.has_value() && c1.value() != 0.0 && c2.value() != 0.0) {
      float combinedVal = static_cast<float>(c1.value() * c2.value());
      auto loc = op2.getLoc();
      auto cCombined = rewriter.create<mlir::arith::ConstantOp>(
          loc, rewriter.getF32FloatAttr(combinedVal));
      rewriter.replaceOpWithNewOp<mlir::imageflow::DivOp>(
          op2, op2.getType(), op1.getLhs(), cCombined);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// Pattern Registration and pass Definition
void populateDomainSimplificationPatterns(mlir::RewritePatternSet &patterns) {
  patterns.add<
      // Color conversion
      GrayscaleFirstPattern,
      RemoveExtraGrayscalePattern,

      // 1x1 or zero-strength filters
      Remove1x1FilterPattern<mlir::imageflow::BlurOp>,
      Remove1x1FilterPattern<mlir::imageflow::GaussianBlurOp>,
      Remove1x1FilterPattern<mlir::imageflow::MedianFilterOp>,
      RemoveZeroSharpenPattern,

      // Clamp and threshold
      RemoveClampAfterThresholdPattern,
      MergeClampsPattern,
      RemoveDoubleThresholdPattern,

      // Arithmetic identities
      AddZeroPattern,
      SubZeroPattern,
      MulOnePattern,
      DivOnePattern,

      // Bitwise identities
      And255Pattern,
      OrZeroPattern,
      XorZeroPattern,
      AndSelfPattern,
      OrSelfPattern,

      // Constant folding chains
      MulChainPattern,
      AddChainPattern,
      SubChainPattern,
      DivChainPattern,

      // Geometric transforms
      RotateZeroPattern,
      DoubleFlipPattern
  >(patterns.getContext());
}

class DomainSimplificationPass
    : public mlir::PassWrapper<DomainSimplificationPass, mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DomainSimplificationPass)

  llvm::StringRef getArgument() const override { return "imageflow-simplify"; }
  llvm::StringRef getDescription() const override {
    return "Domain-specific simplification, color-space reordering, and algebraic folding";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *context = &getContext();
    mlir::RewritePatternSet patterns(context);

    populateDomainSimplificationPatterns(patterns);

    mlir::GreedyRewriteConfig config;
    if (mlir::failed(mlir::applyPatternsGreedily(module, std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};

std::unique_ptr<mlir::Pass> createDomainSimplificationPass() {
  return std::make_unique<DomainSimplificationPass>();
}

}
