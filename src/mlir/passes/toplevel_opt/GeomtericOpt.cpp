#include "Passes.h"
#include "mlir/Dialect/ImageFlowOps.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Casting.h"
#include <algorithm>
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

// Calculate the filter radius needed for stencil neighborhood operations
static std::optional<int64_t> getFilterRadius(mlir::Operation *op) {
  if (auto blurOp = llvm::dyn_cast<mlir::imageflow::BlurOp>(op)) {
    auto k = getConstantIntValue(blurOp.getKernelSize());
    return k.has_value() ? std::optional<int64_t>(k.value() / 2) : std::nullopt;
  }
  if (auto gblurOp = llvm::dyn_cast<mlir::imageflow::GaussianBlurOp>(op)) {
    auto k = getConstantIntValue(gblurOp.getKernelSize());
    return k.has_value() ? std::optional<int64_t>(k.value() / 2) : std::nullopt;
  }

  if (auto medOp = llvm::dyn_cast<mlir::imageflow::MedianFilterOp>(op)) {
    auto k = getConstantIntValue(medOp.getKernelSize());
    return k.has_value() ? std::optional<int64_t>(k.value() / 2) : std::nullopt;
  }
  if (llvm::isa<mlir::imageflow::SharpenOp,
                mlir::imageflow::SobelOp,
                mlir::imageflow::PrewittOp,
                mlir::imageflow::LaplacianOp,
                mlir::imageflow::ConvolveOp>(op)) {
    return 1;
  }
  return std::nullopt;
}

// check if an operation is an element wise pointwise operation

static bool isPointwiseOp(mlir::Operation *op) {
  return llvm::isa<mlir::imageflow::GrayscaleOp,
                   mlir::imageflow::ThresholdOp,
                   mlir::imageflow::ClampOp,
                   mlir::imageflow::AddOp,
                   mlir::imageflow::SubOp,
                   mlir::imageflow::MulOp,
                   mlir::imageflow::DivOp,
                   mlir::imageflow::AndOp,
                   mlir::imageflow::OrOp,
                   mlir::imageflow::XOrOp>(op);
}

// push crop op before spatial filters 
struct CropBeforeFilterPattern : public mlir::OpRewritePattern<mlir::imageflow::CropOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::CropOp cropOp, mlir::PatternRewriter &rewriter) const override {
    mlir::Value input = cropOp.getInput();
    mlir::Operation *producer = input.getDefiningOp();
    if (!producer || !producer->hasOneUse())
      return mlir::failure();

    // Guard against infinite loops if the filter input was already cropped
    if (producer->getNumOperands() > 0 &&
        producer->getOperand(0).getDefiningOp<mlir::imageflow::CropOp>())
      return mlir::failure();

    auto x = getConstantIntValue(cropOp.getX());
    auto y = getConstantIntValue(cropOp.getY());
    auto w = getConstantIntValue(cropOp.getWidth());
    auto h = getConstantIntValue(cropOp.getHeight());
    if (!x || !y || !w || !h)
      return mlir::failure();

    auto radiusOpt = getFilterRadius(producer);
    if (!radiusOpt || radiusOpt.value() <= 0)
      return mlir::failure();

    int64_t radius = radiusOpt.value();
    int64_t origX = x.value();
    int64_t origY = y.value();
    int64_t origW = w.value();
    int64_t origH = h.value();

    // expand crop coordinates by stencil radius
    int64_t expX = std::max<int64_t>(0, origX - radius);
    int64_t expY = std::max<int64_t>(0, origY - radius);
    int64_t expW = origW + 2 * radius;
    int64_t expH = origH + 2 * radius;

    int64_t subX = origX - expX;
    int64_t subY = origY - expY;

    auto loc = cropOp.getLoc();
    auto imgType = cropOp.getType();

    auto cExpX = rewriter.create<mlir::arith::ConstantIntOp>(loc, expX, 32);
    auto cExpY = rewriter.create<mlir::arith::ConstantIntOp>(loc, expY, 32);
    auto cExpW = rewriter.create<mlir::arith::ConstantIntOp>(loc, expW, 32);
    auto cExpH = rewriter.create<mlir::arith::ConstantIntOp>(loc, expH, 32);

    mlir::Value filterInput = producer->getOperand(0);
    auto expandedCrop = rewriter.create<mlir::imageflow::CropOp>(
        loc, imgType, filterInput, cExpX, cExpY, cExpW, cExpH);

    // Clone the spatial filter with the expanded cropped input
    mlir::IRMapping mapping;
    mapping.map(producer->getOperand(0), expandedCrop.getResult());
    mlir::Operation *newFilter = rewriter.clone(*producer, mapping);

    // Subcrop the filtered region to restore original crop dimensions
    auto cSubX = rewriter.create<mlir::arith::ConstantIntOp>(loc, subX, 32);
    auto cSubY = rewriter.create<mlir::arith::ConstantIntOp>(loc, subY, 32);
    auto subCrop = rewriter.create<mlir::imageflow::CropOp>(
        loc, imgType, newFilter->getResult(0), cSubX, cSubY, cropOp.getWidth(), cropOp.getHeight());

    rewriter.replaceOp(cropOp, subCrop.getResult());
    return mlir::success();
  }
};

// push crop op before pointwise operations
struct CropBeforePointwisePattern : public mlir::OpRewritePattern<mlir::imageflow::CropOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::CropOp cropOp,
                                      mlir::PatternRewriter &rewriter) const override {
    mlir::Value input = cropOp.getInput();
    mlir::Operation *producer = input.getDefiningOp();
    if (!producer || !producer->hasOneUse())
      return mlir::failure();

    if (producer->getNumOperands() > 0 &&
        producer->getOperand(0).getDefiningOp<mlir::imageflow::CropOp>())
      return mlir::failure();

    if (!isPointwiseOp(producer))
      return mlir::failure();

    auto loc = cropOp.getLoc();
    auto imgType = cropOp.getType();

    // Crop any image inputs before the pointwise operation
    mlir::IRMapping mapping;
    for (mlir::Value operand : producer->getOperands()) {
      if (llvm::isa<mlir::imageflow::ImageType>(operand.getType())) {
        auto newCrop = rewriter.create<mlir::imageflow::CropOp>(
            loc, imgType, operand, cropOp.getX(), cropOp.getY(), cropOp.getWidth(), cropOp.getHeight());
        mapping.map(operand, newCrop.getResult());
      }
    }

    mlir::Operation *newPointwise = rewriter.clone(*producer, mapping);
    rewriter.replaceOp(cropOp, newPointwise->getResult(0));
    return mlir::success();
  }
};

// Fold two consecutive crops into a single bounding box crop
struct ConsecutiveCropPattern : public mlir::OpRewritePattern<mlir::imageflow::CropOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::CropOp cropOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto innerCrop = cropOp.getInput().getDefiningOp<mlir::imageflow::CropOp>();
    if (!innerCrop || !innerCrop->hasOneUse())
      return mlir::failure();

    auto x1 = getConstantIntValue(innerCrop.getX());
    auto y1 = getConstantIntValue(innerCrop.getY());
    auto w1 = getConstantIntValue(innerCrop.getWidth());
    auto h1 = getConstantIntValue(innerCrop.getHeight());

    auto x2 = getConstantIntValue(cropOp.getX());
    auto y2 = getConstantIntValue(cropOp.getY());
    auto w2 = getConstantIntValue(cropOp.getWidth());
    auto h2 = getConstantIntValue(cropOp.getHeight());

    if (!x1 || !y1 || !w1 || !h1 || !x2 || !y2 || !w2 || !h2)
      return mlir::failure();

    int64_t newX = x1.value() + x2.value();
    int64_t newY = y1.value() + y2.value();
    int64_t newW = std::min(w2.value(), std::max<int64_t>(0, w1.value() - x2.value()));
    int64_t newH = std::min(h2.value(), std::max<int64_t>(0, h1.value() - y2.value()));

    auto loc = cropOp.getLoc();
    auto cX = rewriter.create<mlir::arith::ConstantIntOp>(loc, newX, 32);
    auto cY = rewriter.create<mlir::arith::ConstantIntOp>(loc, newY, 32);
    auto cW = rewriter.create<mlir::arith::ConstantIntOp>(loc, newW, 32);
    auto cH = rewriter.create<mlir::arith::ConstantIntOp>(loc, newH, 32);

    rewriter.replaceOpWithNewOp<mlir::imageflow::CropOp>(
        cropOp, cropOp.getType(), innerCrop.getInput(), cX, cY, cW, cH);
    return mlir::success();
  }
};

// Fold consecutive resizes into final target dimension
struct ConsecutiveResizePattern : public mlir::OpRewritePattern<mlir::imageflow::ResizeOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::ResizeOp resizeOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto innerResize = resizeOp.getInput().getDefiningOp<mlir::imageflow::ResizeOp>();
    if (!innerResize || !innerResize->hasOneUse())
      return mlir::failure();

    rewriter.replaceOpWithNewOp<mlir::imageflow::ResizeOp>(
        resizeOp, resizeOp.getType(), innerResize.getInput(),
        resizeOp.getWidth(), resizeOp.getHeight());
    return mlir::success();
  }
};

// combine consecutive rotations: (a1 + a2) % 360
struct RotateCombinePattern : public mlir::OpRewritePattern<mlir::imageflow::RotateOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::RotateOp rotOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto innerRot = rotOp.getInput().getDefiningOp<mlir::imageflow::RotateOp>();
    if (!innerRot || !innerRot->hasOneUse())
      return mlir::failure();

    auto a1 = getConstantIntValue(innerRot.getAngle());
    auto a2 = getConstantIntValue(rotOp.getAngle());
    if (!a1 || !a2)
      return mlir::failure();

    int64_t sumAngle = ((a1.value() + a2.value()) % 360 + 360) % 360;
    if (sumAngle == 0) {
      rewriter.replaceOp(rotOp, innerRot.getInput());
      return mlir::success();
    }

    auto loc = rotOp.getLoc();
    auto cAngle = rewriter.create<mlir::arith::ConstantIntOp>(loc, sumAngle, 32);
    rewriter.replaceOpWithNewOp<mlir::imageflow::RotateOp>(
        rotOp, rotOp.getType(), innerRot.getInput(), cAngle);
    return mlir::success();
  }
};

// combine horizontal and vertical flips into a 180 degree rotation
struct FlipOrthogonalComposePattern : public mlir::OpRewritePattern<mlir::imageflow::FlipOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::imageflow::FlipOp flipOp,
                                      mlir::PatternRewriter &rewriter) const override {
    auto innerFlip = flipOp.getInput().getDefiningOp<mlir::imageflow::FlipOp>();
    if (!innerFlip || !innerFlip->hasOneUse())
      return mlir::failure();

    bool isInnerH = (innerFlip.getDirection() == "HORIZONTAL" || innerFlip.getDirection() == "X");
    bool isInnerV = (innerFlip.getDirection() == "VERTICAL" || innerFlip.getDirection() == "Y");
    bool isOuterH = (flipOp.getDirection() == "HORIZONTAL" || flipOp.getDirection() == "X");
    bool isOuterV = (flipOp.getDirection() == "VERTICAL" || flipOp.getDirection() == "Y");

    if ((isInnerH && isOuterV) || (isInnerV && isOuterH)) {
      auto loc = flipOp.getLoc();
      auto c180 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 180, 32);
      rewriter.replaceOpWithNewOp<mlir::imageflow::RotateOp>(
          flipOp, flipOp.getType(), innerFlip.getInput(), c180);
      return mlir::success();
    }
    return mlir::failure();
  }
};

// Pattern Registration and Pass Definition
void populateGeometricOptimizationPatterns(mlir::RewritePatternSet &patterns) {
  patterns.add<
      // crop op reordering
      CropBeforeFilterPattern,
      CropBeforePointwisePattern,

      // Bounding box and interpolation compositions
      ConsecutiveCropPattern,
      ConsecutiveResizePattern,

      // Rotation and flip compositions
      RotateCombinePattern,
      FlipOrthogonalComposePattern
  >(patterns.getContext());
}

class GeometricOptimizationPass
    : public mlir::PassWrapper<GeometricOptimizationPass, mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GeometricOptimizationPass)

  llvm::StringRef getArgument() const override { return "imageflow-geometric-opt"; }
  llvm::StringRef getDescription() const override {
    return "Geometric and coordinate optimization (crop-push, bounding-box composition, geometric folding)";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::MLIRContext *context = &getContext();
    mlir::RewritePatternSet patterns(context);

    populateGeometricOptimizationPatterns(patterns);

    mlir::GreedyRewriteConfig config;
    if (mlir::failed(mlir::applyPatternsGreedily(module, std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};

std::unique_ptr<mlir::Pass> createGeometricOptimizationPass() {
  return std::make_unique<GeometricOptimizationPass>();
}

}