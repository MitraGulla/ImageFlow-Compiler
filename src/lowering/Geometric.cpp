#include "Common.h"
#include "mlir/Transforms/DialectConversion.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

namespace {

// clamps pixels and integer coordinates to [lo, hi]
static Value clampIndex(OpBuilder &builder, Location loc, Value val, Value lo, Value hi) {
  Value isLt = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, val, lo);
  Value atLo = builder.create<arith::SelectOp>(loc, isLt, lo, val);
  Value isGt = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, atLo, hi);
  return builder.create<arith::SelectOp>(loc, isGt, hi, atLo);
}

// Lowering for crop and region rectangular slices
template <typename OpT>
struct RectangularSliceOpLowering : public OpConversionPattern<OpT> {
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inputMemRef = adaptor.getInput();

    Value srcHeight, srcWidth;
    getImageDimensions(rewriter, loc, inputMemRef, srcHeight, srcWidth);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value maxRow = rewriter.create<arith::SubIOp>(loc, srcHeight, c1);
    Value maxCol = rewriter.create<arith::SubIOp>(loc, srcWidth, c1);

    Value startX = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), adaptor.getX());
    Value startY = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), adaptor.getY());
    Value cropWidth = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), adaptor.getWidth());
    Value cropHeight = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), adaptor.getHeight());

    ModuleOp module = op->template getParentOfType<ModuleOp>();
    emitPositiveDimCheck(rewriter, loc, module, cropWidth, cropHeight);

    Value outputMemRef = allocateImageBuffer(rewriter, loc, cropHeight, cropWidth);

    createImage2DLoop(rewriter, loc, cropHeight, cropWidth,
                      [&](OpBuilder &b, Location loopLoc, Value row, Value col) {
      Value rawY = b.create<arith::AddIOp>(loopLoc, startY, row);
      Value rawX = b.create<arith::AddIOp>(loopLoc, startX, col);

      Value safeY = clampIndex(b, loopLoc, rawY, c0, maxRow);
      Value safeX = clampIndex(b, loopLoc, rawX, c0, maxCol);

      RGBPixel pixel = loadRGBPixel(b, loopLoc, inputMemRef, safeY, safeX);
      storeRGBPixel(b, loopLoc, outputMemRef, row, col, pixel);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// Lowering for flip operation
struct FlipOpLowering : public OpConversionPattern<FlipOp> {
  using OpConversionPattern<FlipOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(FlipOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inputMemRef = adaptor.getInput();

    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    StringRef dir = op.getDirection();
    bool isHorizontal = (dir == "HORIZONTAL" || dir == "X");
    bool isVertical = (dir == "VERTICAL" || dir == "Y");
    bool isBoth = (dir == "BOTH");

    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value maxCol = rewriter.create<arith::SubIOp>(loc, width, c1);
    Value maxRow = rewriter.create<arith::SubIOp>(loc, height, c1);

    createImage2DLoop(rewriter, loc, height, width,
                      [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      Value srcY = (isVertical || isBoth) ? b.create<arith::SubIOp>(loopLoc, maxRow, y) : y;
      Value srcX = (isHorizontal || isBoth) ? b.create<arith::SubIOp>(loopLoc, maxCol, x) : x;

      RGBPixel pixel = loadRGBPixel(b, loopLoc, inputMemRef, srcY, srcX);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, pixel);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// Lowering for rotation by 0, 90, 180, and 270 degrees
struct RotateOpLowering : public OpConversionPattern<RotateOp> {
  using OpConversionPattern<RotateOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(RotateOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inputMemRef = adaptor.getInput();

    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);

    Value angleVal = adaptor.getAngle();
    Value c360 = rewriter.create<arith::ConstantIntOp>(loc, 360, 32);
    Value rem = rewriter.create<arith::RemSIOp>(loc, angleVal, c360);
    Value remAdd = rewriter.create<arith::AddIOp>(loc, rem, c360);
    Value normAngle = rewriter.create<arith::RemSIOp>(loc, remAdd, c360);

    ModuleOp module = op->getParentOfType<ModuleOp>();
    emitValidRotateAngleCheck(rewriter, loc, module, normAngle, angleVal);

    Value c90 = rewriter.create<arith::ConstantIntOp>(loc, 90, 32);
    Value c180 = rewriter.create<arith::ConstantIntOp>(loc, 180, 32);
    Value c270 = rewriter.create<arith::ConstantIntOp>(loc, 270, 32);

    Value is90 = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, normAngle, c90);
    Value is180 = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, normAngle, c180);
    Value is270 = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, normAngle, c270);
    Value isSwap = rewriter.create<arith::OrIOp>(loc, is90, is270);

    Value outHeight = rewriter.create<arith::SelectOp>(loc, isSwap, width, height);
    Value outWidth = rewriter.create<arith::SelectOp>(loc, isSwap, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, outHeight, outWidth);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value maxRow = rewriter.create<arith::SubIOp>(loc, height, c1);
    Value maxCol = rewriter.create<arith::SubIOp>(loc, width, c1);

    createImage2DLoop(rewriter, loc, outHeight, outWidth,
                      [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      // 0 degrees rotation
      Value y0 = y;
      Value x0 = x;

      // 90 degrees rotation
      Value y90 = b.create<arith::SubIOp>(loopLoc, maxRow, x);
      Value x90 = y;

      // 180 degrees rotation
      Value y180 = b.create<arith::SubIOp>(loopLoc, maxRow, y);
      Value x180 = b.create<arith::SubIOp>(loopLoc, maxCol, x);

      // 270 degrees rotation
      Value y270 = x;
      Value x270 = b.create<arith::SubIOp>(loopLoc, maxCol, y);

      Value curY = y0;
      Value curX = x0;
      curY = b.create<arith::SelectOp>(loopLoc, is90, y90, curY);
      curX = b.create<arith::SelectOp>(loopLoc, is90, x90, curX);
      curY = b.create<arith::SelectOp>(loopLoc, is180, y180, curY);
      curX = b.create<arith::SelectOp>(loopLoc, is180, x180, curX);
      curY = b.create<arith::SelectOp>(loopLoc, is270, y270, curY);
      curX = b.create<arith::SelectOp>(loopLoc, is270, x270, curX);

      Value safeY = clampIndex(b, loopLoc, curY, c0, maxRow);
      Value safeX = clampIndex(b, loopLoc, curX, c0, maxCol);

      RGBPixel pixel = loadRGBPixel(b, loopLoc, inputMemRef, safeY, safeX);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, pixel);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// lowering for resize operation using bilinear interpolation
struct ResizeOpLowering : public OpConversionPattern<ResizeOp> {
  using OpConversionPattern<ResizeOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(ResizeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inputMemRef = adaptor.getInput();

    Value srcHeight, srcWidth;
    getImageDimensions(rewriter, loc, inputMemRef, srcHeight, srcWidth);

    Value newWidth = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), adaptor.getWidth());
    Value newHeight = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), adaptor.getHeight());

    ModuleOp module = op->getParentOfType<ModuleOp>();
    emitPositiveDimCheck(rewriter, loc, module, newWidth, newHeight);

    Value outputMemRef = allocateImageBuffer(rewriter, loc, newHeight, newWidth);

    // Coordinate scaling factors
    Value srcWidthI32 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), srcWidth);
    Value srcHeightI32 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), srcHeight);
    Value srcWidthF = rewriter.create<arith::SIToFPOp>(loc, rewriter.getF32Type(), srcWidthI32);
    Value srcHeightF = rewriter.create<arith::SIToFPOp>(loc, rewriter.getF32Type(), srcHeightI32);

    Value newWidthF = rewriter.create<arith::SIToFPOp>(loc, rewriter.getF32Type(), adaptor.getWidth());
    Value newHeightF = rewriter.create<arith::SIToFPOp>(loc, rewriter.getF32Type(), adaptor.getHeight());

    Value scaleX = rewriter.create<arith::DivFOp>(loc, srcWidthF, newWidthF);
    Value scaleY = rewriter.create<arith::DivFOp>(loc, srcHeightF, newHeightF);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value maxCol = rewriter.create<arith::SubIOp>(loc, srcWidth, c1);
    Value maxRow = rewriter.create<arith::SubIOp>(loc, srcHeight, c1);
    Value c1F = createF32Constant(rewriter, loc, 1.0f);

    createImage2DLoop(rewriter, loc, newHeight, newWidth,
                      [&](OpBuilder &b, Location loopLoc, Value yDst, Value xDst) {
      Value xDstI32 = b.create<arith::IndexCastOp>(loopLoc, b.getI32Type(), xDst);
      Value yDstI32 = b.create<arith::IndexCastOp>(loopLoc, b.getI32Type(), yDst);
      Value xDstF = b.create<arith::SIToFPOp>(loopLoc, b.getF32Type(), xDstI32);
      Value yDstF = b.create<arith::SIToFPOp>(loopLoc, b.getF32Type(), yDstI32);

      Value gx = b.create<arith::MulFOp>(loopLoc, xDstF, scaleX);
      Value gy = b.create<arith::MulFOp>(loopLoc, yDstF, scaleY);

      // Floor to integer corner coordinates
      Value x0I32 = b.create<arith::FPToSIOp>(loopLoc, b.getI32Type(), gx);
      Value y0I32 = b.create<arith::FPToSIOp>(loopLoc, b.getI32Type(), gy);
      Value x0Idx = b.create<arith::IndexCastOp>(loopLoc, b.getIndexType(), x0I32);
      Value y0Idx = b.create<arith::IndexCastOp>(loopLoc, b.getIndexType(), y0I32);

      Value x0Clamped = clampIndex(b, loopLoc, x0Idx, c0, maxCol);
      Value y0Clamped = clampIndex(b, loopLoc, y0Idx, c0, maxRow);

      Value x1Idx = b.create<arith::AddIOp>(loopLoc, x0Clamped, c1);
      Value y1Idx = b.create<arith::AddIOp>(loopLoc, y0Clamped, c1);
      Value x1Clamped = clampIndex(b, loopLoc, x1Idx, c0, maxCol);
      Value y1Clamped = clampIndex(b, loopLoc, y1Idx, c0, maxRow);

      // Sub-pixel fractional offsets
      Value x0F = b.create<arith::SIToFPOp>(loopLoc, b.getF32Type(), x0I32);
      Value y0F = b.create<arith::SIToFPOp>(loopLoc, b.getF32Type(), y0I32);
      Value dx = b.create<arith::SubFOp>(loopLoc, gx, x0F);
      Value dy = b.create<arith::SubFOp>(loopLoc, gy, y0F);

      Value oneMinusDx = b.create<arith::SubFOp>(loopLoc, c1F, dx);
      Value oneMinusDy = b.create<arith::SubFOp>(loopLoc, c1F, dy);

      // 4-tap bilinear weights
      Value w00 = b.create<arith::MulFOp>(loopLoc, oneMinusDx, oneMinusDy);
      Value w10 = b.create<arith::MulFOp>(loopLoc, dx, oneMinusDy);
      Value w01 = b.create<arith::MulFOp>(loopLoc, oneMinusDx, dy);
      Value w11 = b.create<arith::MulFOp>(loopLoc, dx, dy);

      // Sample 4 corners
      RGBPixel p00 = loadRGBPixel(b, loopLoc, inputMemRef, y0Clamped, x0Clamped);
      RGBPixel p10 = loadRGBPixel(b, loopLoc, inputMemRef, y0Clamped, x1Clamped);
      RGBPixel p01 = loadRGBPixel(b, loopLoc, inputMemRef, y1Clamped, x0Clamped);
      RGBPixel p11 = loadRGBPixel(b, loopLoc, inputMemRef, y1Clamped, x1Clamped);

      auto blend = [&](Value c00, Value c10, Value c01, Value c11) -> Value {
        Value t0 = b.create<arith::AddFOp>(loopLoc,
            b.create<arith::MulFOp>(loopLoc, c00, w00),
            b.create<arith::MulFOp>(loopLoc, c10, w10));
        Value t1 = b.create<arith::AddFOp>(loopLoc,
            b.create<arith::MulFOp>(loopLoc, c01, w01),
            b.create<arith::MulFOp>(loopLoc, c11, w11));
        return b.create<arith::AddFOp>(loopLoc, t0, t1);
      };

      Value r = blend(p00.r, p10.r, p01.r, p11.r);
      Value g = blend(p00.g, p10.g, p01.g, p11.g);
      Value blue = blend(p00.b, p10.b, p01.b, p11.b);

      storeRGBPixel(b, loopLoc, outputMemRef, yDst, xDst, RGBPixel(r, g, blue));
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

}

void populateGeometricLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<RectangularSliceOpLowering<CropOp>,
               RectangularSliceOpLowering<RegionOp>,
               FlipOpLowering,
               RotateOpLowering,
               ResizeOpLowering>(typeConverter, patterns.getContext());
}

}