#include "Common.h"
#include "mlir/Transforms/DialectConversion.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;



namespace {

// Pixel constructors - RGB, Gray, RGBF, GrayF
struct PixelRGBOpLowering : public OpConversionPattern<PixelRGBOp> {
  using OpConversionPattern<PixelRGBOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(PixelRGBOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value red = getOrEmitF32(rewriter, loc, adaptor.getR());
    Value green = getOrEmitF32(rewriter, loc, adaptor.getG());
    Value blue = getOrEmitF32(rewriter, loc, adaptor.getB());
    rewriter.replaceOp(op, RGBPixel(red, green, blue).toVector(rewriter, loc));
    return success();
  }
};

struct PixelGrayOpLowering : public OpConversionPattern<PixelGrayOp> {
  using OpConversionPattern<PixelGrayOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(PixelGrayOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value gray = getOrEmitF32(rewriter, loc, adaptor.getVal());
    rewriter.replaceOp(op, RGBPixel(gray, gray, gray).toVector(rewriter, loc));
    return success();
  }
};

struct PixelRGBFOpLowering : public OpConversionPattern<PixelRGBFOp> {
  using OpConversionPattern<PixelRGBFOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(PixelRGBFOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value scale = createF32Constant(rewriter, loc, 255.0f);
    Value red = rewriter.create<arith::MulFOp>(loc, adaptor.getR(), scale);
    Value green = rewriter.create<arith::MulFOp>(loc, adaptor.getG(), scale);
    Value blue = rewriter.create<arith::MulFOp>(loc, adaptor.getB(), scale);
    rewriter.replaceOp(op, RGBPixel(red, green, blue).toVector(rewriter, loc));
    return success();
  }
};

struct PixelGrayFOpLowering : public OpConversionPattern<PixelGrayFOp> {
  using OpConversionPattern<PixelGrayFOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(PixelGrayFOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value scale = createF32Constant(rewriter, loc, 255.0f);
    Value gray = rewriter.create<arith::MulFOp>(loc, adaptor.getVal(), scale);
    rewriter.replaceOp(op, RGBPixel(gray, gray, gray).toVector(rewriter, loc));
    return success();
  }
};

static void ensurePanicBoundsDecl(ModuleOp module, OpBuilder &rewriter, Location loc) {
  if (!module.lookupSymbol<func::FuncOp>("imageflow_runtime_panic_bounds")) {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    auto idxTy = rewriter.getIndexType();
    auto fnType = rewriter.getFunctionType({idxTy, idxTy, idxTy}, {});
    auto checkFn = rewriter.create<func::FuncOp>(loc, "imageflow_runtime_panic_bounds", fnType);
    checkFn.setPrivate();
  }
}
}
}
