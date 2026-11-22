#include "Passes.h"
#include "opt_logger.h"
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
  if (auto convOp = llvm::dyn_cast<mlir::imageflow::ConvolveOp>(op)) {
    if (auto kOp = convOp.getKernel().getDefiningOp<mlir::imageflow::KernelConstantOp>()) {
      int64_t rows = kOp.getRows();
      int64_t cols = kOp.getCols();
      if (rows == cols && (rows % 2 == 1)) {
        return rows / 2;
      }
    }
    return std::nullopt;
  }
  if (llvm::isa<mlir::imageflow::SharpenOp,
                mlir::imageflow::SobelOp,
                mlir::imageflow::PrewittOp,
                mlir::imageflow::LaplacianOp>(op)) {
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

// Trace back through shape-preserving operations to find a canonical base image
static mlir::Value getShapeBaseImage(mlir::Value img) {
  for (int depth = 0; depth < 32; ++depth) {
    mlir::Operation *def = img.getDefiningOp();
    if (!def)
      return img;
    if (llvm::isa<mlir::imageflow::GrayscaleOp,
                  mlir::imageflow::ThresholdOp,
                  mlir::imageflow::ClampOp,
                  mlir::imageflow::BlurOp,
                  mlir::imageflow::GaussianBlurOp,
                  mlir::imageflow::SharpenOp,
                  mlir::imageflow::MedianFilterOp,
                  mlir::imageflow::SobelOp,
                  mlir::imageflow::PrewittOp,
                  mlir::imageflow::LaplacianOp,
                  mlir::imageflow::ConvolveOp,
                  mlir::imageflow::FlipOp,
                  mlir::imageflow::CopyOp,
                  mlir::imageflow::MapOp,
                  mlir::imageflow::FuseOp>(def)) {
      if (def->getNumOperands() > 0 && llvm::isa<mlir::imageflow::ImageType>(def->getOperand(0).getType())) {
        img = def->getOperand(0);
        continue;
      }
    }
    if (llvm::isa<mlir::imageflow::AddOp, mlir::imageflow::SubOp, mlir::imageflow::MulOp,
                  mlir::imageflow::DivOp, mlir::imageflow::AndOp, mlir::imageflow::OrOp,
                  mlir::imageflow::XOrOp>(def)) {
      for (mlir::Value opnd : def->getOperands()) {
        if (llvm::isa<mlir::imageflow::ImageType>(opnd.getType())) {
          img = opnd;
          break;
        }
      }
      continue;
    }
    break;
  }
  return img;
}

static bool haveSameDimensions(mlir::Value a, mlir::Value b) {
  return getShapeBaseImage(a) == getShapeBaseImage(b);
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

    // Only sound for EDGE boundary mode (and SharpenOp, which always uses edge),
    // because image width/height are dynamic at compile time and expandedCrop clamps right/bottom edges
    if (!llvm::isa<mlir::imageflow::SharpenOp>(producer)) {
      auto bAttr = producer->getAttrOfType<mlir::StringAttr>("boundary");
      if (!bAttr || bAttr.getValue() != "edge")
        return mlir::failure();
    }

    int64_t radius = radiusOpt.value();
    int64_t origX = x.value();
    int64_t origY = y.value();
    int64_t origW = w.value();
    int64_t origH = h.value();

    // Guard: Only allow when the expanded crop is fully within image bounds
    if (origX < radius || origY < radius)
      return mlir::failure();

    // expand crop coordinates by stencil radius
    int64_t expX = origX - radius;
    int64_t expY = origY - radius;
    int64_t expW = origW + 2 * radius;
    int64_t expH = origH + 2 * radius;

    int64_t subX = radius;
    int64_t subY = radius;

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
    if (newFilter->hasAttr("boundary")) {
      newFilter->setAttr("boundary", rewriter.getStringAttr("edge"));
    }

    // Subcrop the filtered region to restore original crop dimensions
    auto cSubX = rewriter.create<mlir::arith::ConstantIntOp>(loc, subX, 32);
    auto cSubY = rewriter.create<mlir::arith::ConstantIntOp>(loc, subY, 32);
    auto subCrop = rewriter.create<mlir::imageflow::CropOp>(
        loc, imgType, newFilter->getResult(0), cSubX, cSubY, cropOp.getWidth(), cropOp.getHeight());

    rewriter.replaceOp(cropOp, subCrop.getResult());
    OptLogger::record("Pass 2: Geometric & Coordinate Optimizations", "CropBeforeFilterPattern",
                      "Pushed crop before spatial filter to shrink computation domain", cropOp.getLoc());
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

    // For binary two-image pointwise ops, only push crop if both images are statically guaranteed
    // to share dimensions, so runtime dimension-mismatch checks are never masked
    mlir::Value firstImg = nullptr;
    for (mlir::Value operand : producer->getOperands()) {
      if (llvm::isa<mlir::imageflow::ImageType>(operand.getType())) {
        if (!firstImg) {
          firstImg = operand;
        } else if (!haveSameDimensions(firstImg, operand)) {
          return mlir::failure();
        }
      }
    }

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
    OptLogger::record("Pass 2: Geometric & Coordinate Optimizations", "CropBeforePointwisePattern",
                      "Pushed crop before pointwise operation", cropOp.getLoc());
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

    // Only fold consecutive crops when the inner crop lies completely within the first crop's bounds
    if (x2.value() < 0 || y2.value() < 0 ||
        x2.value() + w2.value() > w1.value() ||
        y2.value() + h2.value() > h1.value())
      return mlir::failure();

    int64_t newX = x1.value() + x2.value();
    int64_t newY = y1.value() + y2.value();
    int64_t newW = w2.value();
    int64_t newH = h2.value();

    auto loc = cropOp.getLoc();
    auto cX = rewriter.create<mlir::arith::ConstantIntOp>(loc, newX, 32);
    auto cY = rewriter.create<mlir::arith::ConstantIntOp>(loc, newY, 32);
    auto cW = rewriter.create<mlir::arith::ConstantIntOp>(loc, newW, 32);
    auto cH = rewriter.create<mlir::arith::ConstantIntOp>(loc, newH, 32);

    rewriter.replaceOpWithNewOp<mlir::imageflow::CropOp>(
        cropOp, cropOp.getType(), innerCrop.getInput(), cX, cY, cW, cH);
    OptLogger::record("Pass 2: Geometric & Coordinate Optimizations", "ConsecutiveCropPattern",
                      "Merged consecutive crops into single bounding box", cropOp.getLoc());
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
      OptLogger::record("Pass 2: Geometric & Coordinate Optimizations", "RotateCombinePattern",
                        "Eliminated complementary rotations ((a1 + a2) % 360 == 0)", rotOp.getLoc());
      return mlir::success();
    }

    auto loc = rotOp.getLoc();
    auto cAngle = rewriter.create<mlir::arith::ConstantIntOp>(loc, sumAngle, 32);
    rewriter.replaceOpWithNewOp<mlir::imageflow::RotateOp>(
        rotOp, rotOp.getType(), innerRot.getInput(), cAngle);
    OptLogger::record("Pass 2: Geometric & Coordinate Optimizations", "RotateCombinePattern",
                      "Folded consecutive rotations into single rotation", rotOp.getLoc());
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
      OptLogger::record("Pass 2: Geometric & Coordinate Optimizations", "FlipOrthogonalComposePattern",
                        "Combined orthogonal flips into 180-degree rotation", flipOp.getLoc());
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