#include "Common.h"
#include "mlir/Transforms/DialectConversion.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

RGBPixel evalAdd(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs) {
  Value r = builder.create<arith::AddFOp>(loc, lhs.r, rhs.r);
  Value g = builder.create<arith::AddFOp>(loc, lhs.g, rhs.g);
  Value b = builder.create<arith::AddFOp>(loc, lhs.b, rhs.b);
  return RGBPixel(r, g, b);
}

RGBPixel evalSub(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs) {
  Value r = builder.create<arith::SubFOp>(loc, lhs.r, rhs.r);
  Value g = builder.create<arith::SubFOp>(loc, lhs.g, rhs.g);
  Value b = builder.create<arith::SubFOp>(loc, lhs.b, rhs.b);
  return RGBPixel(r, g, b);
}

RGBPixel evalMul(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs, bool isScalar) {
  Value r = builder.create<arith::MulFOp>(loc, lhs.r, rhs.r);
  Value g = builder.create<arith::MulFOp>(loc, lhs.g, rhs.g);
  Value b = builder.create<arith::MulFOp>(loc, lhs.b, rhs.b);
  if (isScalar)
    return RGBPixel(r, g, b);

  Value scale = createF32Constant(builder, loc, 255.0f);
  r = builder.create<arith::DivFOp>(loc, r, scale);
  g = builder.create<arith::DivFOp>(loc, g, scale);
  b = builder.create<arith::DivFOp>(loc, b, scale);
  return RGBPixel(r, g, b);
}

RGBPixel evalDiv(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs, bool isScalar) {
  Value r = builder.create<arith::DivFOp>(loc, lhs.r, rhs.r);
  Value g = builder.create<arith::DivFOp>(loc, lhs.g, rhs.g);
  Value b = builder.create<arith::DivFOp>(loc, lhs.b, rhs.b);
  if (isScalar)
    return RGBPixel(r, g, b);

  Value scale = createF32Constant(builder, loc, 255.0f);
  r = builder.create<arith::MulFOp>(loc, r, scale);
  g = builder.create<arith::MulFOp>(loc, g, scale);
  b = builder.create<arith::MulFOp>(loc, b, scale);
  return RGBPixel(r, g, b);
}

RGBPixel evalBitwise(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs, unsigned opKind) {
  auto applyBitwise = [&](Value c1, Value c2) -> Value {
    Value i1 = builder.create<arith::FPToSIOp>(loc, builder.getI32Type(), c1);
    Value i2 = builder.create<arith::FPToSIOp>(loc, builder.getI32Type(), c2);
    Value resInt;
    if (opKind == 0) resInt = builder.create<arith::AndIOp>(loc, i1, i2);
    else if (opKind == 1) resInt = builder.create<arith::OrIOp>(loc, i1, i2);
    else resInt = builder.create<arith::XOrIOp>(loc, i1, i2);
    return builder.create<arith::SIToFPOp>(loc, builder.getF32Type(), resInt);
  };

  return RGBPixel(applyBitwise(lhs.r, rhs.r), applyBitwise(lhs.g, rhs.g),
                  applyBitwise(lhs.b, rhs.b));
}

RGBPixel evalClamp(OpBuilder &builder, Location loc, RGBPixel input, Value lo, Value hi) {
  auto clampChannel = [&](Value ch) {
    Value maxed = builder.create<arith::MaximumFOp>(loc, ch, lo);
    return builder.create<arith::MinimumFOp>(loc, maxed, hi);
  };
  return RGBPixel(clampChannel(input.r), clampChannel(input.g), clampChannel(input.b));
}

RGBPixel evalThreshold(OpBuilder &builder, Location loc, RGBPixel input, Value thresh,
                       Value wR, Value wG, Value wB, Value c0, Value c255) {
  Value lum = builder.create<arith::AddFOp>(loc,
      builder.create<arith::MulFOp>(loc, input.r, wR),
      builder.create<arith::AddFOp>(loc,
          builder.create<arith::MulFOp>(loc, input.g, wG),
          builder.create<arith::MulFOp>(loc, input.b, wB)));

  Value cond = builder.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGE, lum, thresh);
  Value binaryVal = builder.create<arith::SelectOp>(loc, cond, c255, c0);
  return RGBPixel(binaryVal, binaryVal, binaryVal);
}

RGBPixel evalGrayscale(OpBuilder &builder, Location loc, RGBPixel input,
                      Value wR, Value wG, Value wB) {
  Value lum = builder.create<arith::AddFOp>(loc,
      builder.create<arith::MulFOp>(loc, input.r, wR),
      builder.create<arith::AddFOp>(loc,
          builder.create<arith::MulFOp>(loc, input.g, wG),
          builder.create<arith::MulFOp>(loc, input.b, wB)));
  return RGBPixel(lum, lum, lum);
}

namespace {

static RGBPixel resolveOperandPixel(OpBuilder &builder, Location loc, Value val, Value y, Value x) {
  Type type = val.getType();
  if (isa<MemRefType>(type)) {
    return loadRGBPixel(builder, loc, val, y, x);
  }
  if (isa<VectorType>(type)) {
    return RGBPixel::fromVector(builder, loc, val);
  }
  if (isa<PixelType>(type)) {
    auto vecType = getPixelVectorType(builder.getContext());
    Value vec = builder.create<UnrealizedConversionCastOp>(loc, vecType, val).getResult(0);
    return RGBPixel::fromVector(builder, loc, vec);
  }
  Value scalar = getOrEmitF32(builder, loc, val);
  return RGBPixel(scalar, scalar, scalar);
}

template <typename OpType, unsigned OpKind>
struct BinaryPointwiseOpLowering : public OpConversionPattern<OpType> {
  using OpConversionPattern<OpType>::OpConversionPattern;

  LogicalResult matchAndRewrite(OpType op, typename OpType::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type resultType = op.getType();

    Value lhsVal = adaptor.getLhs();
    Value rhsVal = adaptor.getRhs();

    // When the binary operation produces an image
    if (isa<ImageType>(resultType)) {
      Value imageVal = isa<MemRefType>(lhsVal.getType()) ? lhsVal : rhsVal;
      Value height, width;
      getImageDimensions(rewriter, loc, imageVal, height, width);

      // Checking runtime dimension equality for image-image operations
      if (isa<MemRefType>(lhsVal.getType()) && isa<MemRefType>(rhsVal.getType())) {
        Value h2, w2;
        getImageDimensions(rewriter, loc, rhsVal, h2, w2);
        Value diffH = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, height, h2);
        Value diffW = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, width, w2);
        Value mismatch = rewriter.create<arith::OrIOp>(loc, diffH, diffW);

        ModuleOp module = op->template getParentOfType<ModuleOp>();
        if (!module.template lookupSymbol<func::FuncOp>("imageflow_runtime_panic_bounds")) {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointToStart(module.getBody());
          auto idxTy = rewriter.getIndexType();
          auto fnType = rewriter.getFunctionType({idxTy, idxTy, idxTy}, {});
          auto checkFn = rewriter.create<func::FuncOp>(loc, "imageflow_runtime_panic_bounds", fnType);
          checkFn.setPrivate();
        }

        Value ln = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        rewriter.create<scf::IfOp>(loc, mismatch, [&](OpBuilder &thenB, Location thenLoc) {
          thenB.create<func::CallOp>(thenLoc, "imageflow_runtime_panic_bounds", TypeRange{},
                                     ValueRange{height, h2, ln});
          thenB.create<scf::YieldOp>(thenLoc);
        });
      }

      Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

      bool isScalar = !isa<MemRefType, ImageType, VectorType, PixelType>(lhsVal.getType()) ||
                      !isa<MemRefType, ImageType, VectorType, PixelType>(rhsVal.getType());

      createImage2DLoop(rewriter, loc, height, width,
                        [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
        RGBPixel lhs = resolveOperandPixel(b, loopLoc, lhsVal, y, x);
        RGBPixel rhs = resolveOperandPixel(b, loopLoc, rhsVal, y, x);

        RGBPixel result;
        if constexpr (OpKind == 0) result = evalAdd(b, loopLoc, lhs, rhs);
        else if constexpr (OpKind == 1) result = evalSub(b, loopLoc, lhs, rhs);
        else if constexpr (OpKind == 2) result = evalMul(b, loopLoc, lhs, rhs, isScalar);
        else if constexpr (OpKind == 3) result = evalDiv(b, loopLoc, lhs, rhs, isScalar);
        else if constexpr (OpKind >= 4 && OpKind <= 6) result = evalBitwise(b, loopLoc, lhs, rhs, OpKind - 4);

        storeRGBPixel(b, loopLoc, outputMemRef, y, x, result);
      });

      rewriter.replaceOp(op, outputMemRef);
      return success();
    }

    // When the binary operation produces a pixel
    if (isa<PixelType>(resultType) || isa<VectorType>(resultType)) {
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      RGBPixel lhs = resolveOperandPixel(rewriter, loc, lhsVal, zero, zero);
      RGBPixel rhs = resolveOperandPixel(rewriter, loc, rhsVal, zero, zero);

      bool isScalar = !isa<MemRefType, ImageType, VectorType, PixelType>(lhsVal.getType()) ||
                      !isa<MemRefType, ImageType, VectorType, PixelType>(rhsVal.getType());

      RGBPixel result;
      if constexpr (OpKind == 0) result = evalAdd(rewriter, loc, lhs, rhs);
      else if constexpr (OpKind == 1) result = evalSub(rewriter, loc, lhs, rhs);
      else if constexpr (OpKind == 2) result = evalMul(rewriter, loc, lhs, rhs, isScalar);
      else if constexpr (OpKind == 3) result = evalDiv(rewriter, loc, lhs, rhs, isScalar);
      else if constexpr (OpKind >= 4 && OpKind <= 6) result = evalBitwise(rewriter, loc, lhs, rhs, OpKind - 4);

      rewriter.replaceOp(op, result.toVector(rewriter, loc));
      return success();
    }

    return failure();
  }
};

struct ClampOpLowering : public OpConversionPattern<ClampOp> {
  using OpConversionPattern<ClampOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(ClampOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type resultType = op.getType();

    Value lo = getOrEmitF32(rewriter, loc, adaptor.getMinVal());
    Value hi = getOrEmitF32(rewriter, loc, adaptor.getMaxVal());

    if (isa<ImageType>(resultType)) {
      Value inputMemRef = adaptor.getInput();
      Value height, width;
      getImageDimensions(rewriter, loc, inputMemRef, height, width);
      Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

      createImage2DLoop(rewriter, loc, height, width,
                        [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
        RGBPixel px = loadRGBPixel(b, loopLoc, inputMemRef, y, x);
        RGBPixel clamped = evalClamp(b, loopLoc, px, lo, hi);
        storeRGBPixel(b, loopLoc, outputMemRef, y, x, clamped);
      });

      rewriter.replaceOp(op, outputMemRef);
      return success();
    }

    if (isa<PixelType>(resultType) || isa<VectorType>(resultType)) {
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      RGBPixel px = resolveOperandPixel(rewriter, loc, adaptor.getInput(), zero, zero);
      RGBPixel clamped = evalClamp(rewriter, loc, px, lo, hi);
      rewriter.replaceOp(op, clamped.toVector(rewriter, loc));
      return success();
    }

    if (isa<FloatType>(resultType)) {
      Value inVal = getOrEmitF32(rewriter, loc, adaptor.getInput());
      Value maxed = rewriter.create<arith::MaximumFOp>(loc, inVal, lo);
      Value res = rewriter.create<arith::MinimumFOp>(loc, maxed, hi);
      rewriter.replaceOp(op, res);
      return success();
    }

    if (isa<IntegerType>(resultType)) {
      Value inVal = adaptor.getInput();
      Value loInt = adaptor.getMinVal();
      Value hiInt = adaptor.getMaxVal();
      if (isa<FloatType>(loInt.getType()))
        loInt = rewriter.create<arith::FPToSIOp>(loc, inVal.getType(), loInt);
      if (isa<FloatType>(hiInt.getType()))
        hiInt = rewriter.create<arith::FPToSIOp>(loc, inVal.getType(), hiInt);
      Value maxed = rewriter.create<arith::MaxSIOp>(loc, inVal, loInt);
      Value res = rewriter.create<arith::MinSIOp>(loc, maxed, hiInt);
      rewriter.replaceOp(op, res);
      return success();
    }

    return failure();
  }
};

struct ThresholdOpLowering : public OpConversionPattern<ThresholdOp> {
  using OpConversionPattern<ThresholdOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(ThresholdOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type resultType = op.getType();

    Value thresh = getOrEmitF32(rewriter, loc, adaptor.getThreshold());
    Value wR = createF32Constant(rewriter, loc, 0.299f);
    Value wG = createF32Constant(rewriter, loc, 0.587f);
    Value wB = createF32Constant(rewriter, loc, 0.114f);
    Value c0 = createF32Constant(rewriter, loc, 0.0f);
    Value c255 = createF32Constant(rewriter, loc, 255.0f);

    if (isa<ImageType>(resultType)) {
      Value inputMemRef = adaptor.getInput();
      Value height, width;
      getImageDimensions(rewriter, loc, inputMemRef, height, width);
      Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

      createImage2DLoop(rewriter, loc, height, width,
                        [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
        RGBPixel px = loadRGBPixel(b, loopLoc, inputMemRef, y, x);
        RGBPixel bin = evalThreshold(b, loopLoc, px, thresh, wR, wG, wB, c0, c255);
        storeRGBPixel(b, loopLoc, outputMemRef, y, x, bin);
      });

      rewriter.replaceOp(op, outputMemRef);
      return success();
    }

    if (isa<PixelType>(resultType) || isa<VectorType>(resultType)) {
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      RGBPixel px = resolveOperandPixel(rewriter, loc, adaptor.getInput(), zero, zero);
      RGBPixel bin = evalThreshold(rewriter, loc, px, thresh, wR, wG, wB, c0, c255);
      rewriter.replaceOp(op, bin.toVector(rewriter, loc));
      return success();
    }

    return failure();
  }
};

struct GrayscaleOpLowering : public OpConversionPattern<GrayscaleOp> {
  using OpConversionPattern<GrayscaleOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(GrayscaleOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type resultType = op.getType();

    Value wR = createF32Constant(rewriter, loc, 0.299f);
    Value wG = createF32Constant(rewriter, loc, 0.587f);
    Value wB = createF32Constant(rewriter, loc, 0.114f);

    if (isa<ImageType>(resultType)) {
      Value inputMemRef = adaptor.getInput();
      Value height, width;
      getImageDimensions(rewriter, loc, inputMemRef, height, width);
      Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

      createImage2DLoop(rewriter, loc, height, width,
                        [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
        RGBPixel px = loadRGBPixel(b, loopLoc, inputMemRef, y, x);
        RGBPixel gray = evalGrayscale(b, loopLoc, px, wR, wG, wB);
        storeRGBPixel(b, loopLoc, outputMemRef, y, x, gray);
      });

      rewriter.replaceOp(op, outputMemRef);
      return success();
    }

    if (isa<PixelType>(resultType) || isa<VectorType>(resultType)) {
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      RGBPixel px = resolveOperandPixel(rewriter, loc, adaptor.getInput(), zero, zero);
      RGBPixel gray = evalGrayscale(rewriter, loc, px, wR, wG, wB);
      rewriter.replaceOp(op, gray.toVector(rewriter, loc));
      return success();
    }

    return failure();
  }
};

struct MapOpLowering : public OpConversionPattern<MapOp> {
  using OpConversionPattern<MapOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(MapOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inputMemRef = adaptor.getInput();

    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    VectorType pixelVecType = getPixelVectorType(rewriter.getContext());
    StringRef fnName = op.getPixelFn();

    createImage2DLoop(rewriter, loc, height, width,
                      [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel inPx = loadRGBPixel(b, loopLoc, inputMemRef, y, x);
      Value inVec = inPx.toVector(b, loopLoc);

      auto callOp = b.create<func::CallOp>(loopLoc, fnName, pixelVecType, ValueRange{inVec});
      RGBPixel outPx = RGBPixel::fromVector(b, loopLoc, callOp.getResult(0));

      storeRGBPixel(b, loopLoc, outputMemRef, y, x, outPx);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

struct CopyOpLowering : public OpConversionPattern<CopyOp> {
  using OpConversionPattern<CopyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(CopyOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inputMemRef = adaptor.getInput();

    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);
    rewriter.create<memref::CopyOp>(loc, inputMemRef, outputMemRef);

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

}

void populatePointwiseLoweringPatterns(TypeConverter &typeConverter,
                                      RewritePatternSet &patterns) {
  patterns.add<
      BinaryPointwiseOpLowering<AddOp, 0>,
      BinaryPointwiseOpLowering<SubOp, 1>,
      BinaryPointwiseOpLowering<MulOp, 2>,
      BinaryPointwiseOpLowering<DivOp, 3>,
      BinaryPointwiseOpLowering<AndOp, 4>,
      BinaryPointwiseOpLowering<OrOp, 5>,
      BinaryPointwiseOpLowering<XOrOp, 6>,

      ClampOpLowering,
      ThresholdOpLowering,
      GrayscaleOpLowering,
      MapOpLowering,
      CopyOpLowering>(typeConverter, patterns.getContext());
}

}