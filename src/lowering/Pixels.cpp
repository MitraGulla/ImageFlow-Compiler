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

// Accessing pixel from memory - read_pixel and write_pixel
struct ReadPixelOpLowering : public OpConversionPattern<ReadPixelOp> {
  using OpConversionPattern<ReadPixelOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(ReadPixelOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    ensurePanicBoundsDecl(module, rewriter, loc);

    Value img = adaptor.getImage();
    Value height, width;
    getImageDimensions(rewriter, loc, img, height, width);

    Value row = ensureIndex(rewriter, loc, adaptor.getRow());
    Value col = ensureIndex(rewriter, loc, adaptor.getCol());

    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value ln = rewriter.create<arith::ConstantIndexOp>(loc, 0);

    Value rowTooSmall = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, row, zero);
    Value rowTooLarge = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, row, height);
    Value rowOutOfBounds = rewriter.create<arith::OrIOp>(loc, rowTooSmall, rowTooLarge);

    rewriter.create<scf::IfOp>(loc, rowOutOfBounds, [&](OpBuilder &thenB, Location thenLoc) {
      thenB.create<func::CallOp>(thenLoc, "imageflow_runtime_panic_bounds", TypeRange{},
                                 ValueRange{row, height, ln});
      thenB.create<scf::YieldOp>(thenLoc);
    });

    Value colTooSmall = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, col, zero);
    Value colTooLarge = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, col, width);
    Value colOutOfBounds = rewriter.create<arith::OrIOp>(loc, colTooSmall, colTooLarge);

    rewriter.create<scf::IfOp>(loc, colOutOfBounds, [&](OpBuilder &thenB, Location thenLoc) {
      thenB.create<func::CallOp>(thenLoc, "imageflow_runtime_panic_bounds", TypeRange{},
                                 ValueRange{col, width, ln});
      thenB.create<scf::YieldOp>(thenLoc);
    });

    RGBPixel pixel = loadRGBPixel(rewriter, loc, img, row, col);
    rewriter.replaceOp(op, pixel.toVector(rewriter, loc));
    return success();
  }
};

struct WritePixelOpLowering : public OpConversionPattern<WritePixelOp> {
  using OpConversionPattern<WritePixelOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(WritePixelOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    ensurePanicBoundsDecl(module, rewriter, loc);

    Value img = adaptor.getImage();
    Value height, width;
    getImageDimensions(rewriter, loc, img, height, width);

    Value row = ensureIndex(rewriter, loc, adaptor.getRow());
    Value col = ensureIndex(rewriter, loc, adaptor.getCol());

    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value ln = rewriter.create<arith::ConstantIndexOp>(loc, 0);

    Value rowTooSmall = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, row, zero);
    Value rowTooLarge = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, row, height);
    Value rowOutOfBounds = rewriter.create<arith::OrIOp>(loc, rowTooSmall, rowTooLarge);

    rewriter.create<scf::IfOp>(loc, rowOutOfBounds, [&](OpBuilder &thenB, Location thenLoc) {
      thenB.create<func::CallOp>(thenLoc, "imageflow_runtime_panic_bounds", TypeRange{},
                                 ValueRange{row, height, ln});
      thenB.create<scf::YieldOp>(thenLoc);
    });

    Value colTooSmall = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, col, zero);
    Value colTooLarge = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, col, width);
    Value colOutOfBounds = rewriter.create<arith::OrIOp>(loc, colTooSmall, colTooLarge);

    rewriter.create<scf::IfOp>(loc, colOutOfBounds, [&](OpBuilder &thenB, Location thenLoc) {
      thenB.create<func::CallOp>(thenLoc, "imageflow_runtime_panic_bounds", TypeRange{},
                                 ValueRange{col, width, ln});
      thenB.create<scf::YieldOp>(thenLoc);
    });

    RGBPixel pixel = RGBPixel::fromVector(rewriter, loc, adaptor.getPixel());
    storeRGBPixel(rewriter, loc, img, row, col, pixel);
    rewriter.eraseOp(op);
    return success();
  }
};

// Channel accessing - pixel.extract and pixel.insert
struct PixelExtractOpLowering : public OpConversionPattern<PixelExtractOp> {
  using OpConversionPattern<PixelExtractOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(PixelExtractOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value channelIndex = ensureIndex(rewriter, loc, adaptor.getChannel());
    Value result = rewriter.create<vector::ExtractOp>(
        loc, adaptor.getPixel(), OpFoldResult(channelIndex));
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct PixelInsertOpLowering : public OpConversionPattern<PixelInsertOp> {
  using OpConversionPattern<PixelInsertOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(PixelInsertOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value channelIndex = ensureIndex(rewriter, loc, adaptor.getChannel());
    Value value = getOrEmitF32(rewriter, loc, adaptor.getValue());
    Value result = rewriter.create<vector::InsertOp>(
        loc, value, adaptor.getPixel(), OpFoldResult(channelIndex));
    rewriter.replaceOp(op, result);
    return success();
  }
};

}

void populatePixelLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns) {
  
  patterns.add<PixelRGBOpLowering>(typeConverter, patterns.getContext());
  patterns.add<PixelGrayOpLowering>(typeConverter, patterns.getContext());
  patterns.add<PixelRGBFOpLowering>(typeConverter, patterns.getContext());
  patterns.add<PixelGrayFOpLowering>(typeConverter, patterns.getContext());

  patterns.add<ReadPixelOpLowering>(typeConverter, patterns.getContext());
  patterns.add<WritePixelOpLowering>(typeConverter, patterns.getContext());

  patterns.add<PixelExtractOpLowering>(typeConverter, patterns.getContext());
  patterns.add<PixelInsertOpLowering>(typeConverter, patterns.getContext());
}

}