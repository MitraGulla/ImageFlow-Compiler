#include "Common.h"
#include "mlir/IR/BuiltinOps.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

MemRefType getImageMemRefType(MLIRContext *context) {
  auto f32Type = Float32Type::get(context);
  return MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, 3}, f32Type);
}

VectorType getPixelVectorType(MLIRContext *context) {
  return VectorType::get({3}, Float32Type::get(context));
}

Value RGBPixel::toVector(OpBuilder &builder, Location loc) const {
  VectorType vecType = getPixelVectorType(builder.getContext());
  return builder.create<vector::FromElementsOp>(loc, vecType, ValueRange{r, g, b});
}

RGBPixel RGBPixel::fromVector(OpBuilder &builder, Location loc, Value vec) {
  Value r = builder.create<vector::ExtractOp>(loc, vec, 0);
  Value g = builder.create<vector::ExtractOp>(loc, vec, 1);
  Value b = builder.create<vector::ExtractOp>(loc, vec, 2);
  return RGBPixel(r, g, b);
}

void configureImageFlowTypeConverter(TypeConverter &typeConverter) {
  typeConverter.addConversion([](Type type) { return type; });

  typeConverter.addConversion([](ImageType type) {
    return getImageMemRefType(type.getContext());
  });

  typeConverter.addConversion([](PixelType type) {
    return getPixelVectorType(type.getContext());
  });

  typeConverter.addConversion([](KernelType type) {
    auto f32Type = Float32Type::get(type.getContext());
    return MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, f32Type);
  });

  typeConverter.addConversion([&typeConverter](MemRefType type) -> std::optional<Type> {
    Type elemType = typeConverter.convertType(type.getElementType());
    if (!elemType)
      return std::nullopt;
    return MemRefType::get(type.getShape(), elemType, type.getLayout(), type.getMemorySpace());
  });

  typeConverter.addTargetMaterialization(
      [](OpBuilder &builder, Type resultType, ValueRange inputs, Location loc) -> Value {
        if (inputs.size() != 1) return nullptr;
        return builder.create<UnrealizedConversionCastOp>(loc, resultType, inputs[0]).getResult(0);
      });

  typeConverter.addSourceMaterialization(
      [](OpBuilder &builder, Type resultType, ValueRange inputs, Location loc) -> Value {
        if (inputs.size() != 1) return nullptr;
        return builder.create<UnrealizedConversionCastOp>(loc, resultType, inputs[0]).getResult(0);
      });
}

Value createF32Constant(OpBuilder &builder, Location loc, float val) {
  return builder.create<arith::ConstantOp>(loc, builder.getF32FloatAttr(val));
}

Value getOrEmitF32(OpBuilder &builder, Location loc, Value val) {
  if (isa<FloatType>(val.getType())) return val;
  if (isa<IntegerType>(val.getType()))
    return builder.create<arith::SIToFPOp>(loc, builder.getF32Type(), val);
  return val;
}

Value getOrEmitI32(OpBuilder &builder, Location loc, Value val) {
  if (isa<IntegerType>(val.getType())) {
    if (val.getType().getIntOrFloatBitWidth() == 32) return val;
    return builder.create<arith::ExtSIOp>(loc, builder.getI32Type(), val);
  }
  if (isa<FloatType>(val.getType()))
    return builder.create<arith::FPToSIOp>(loc, builder.getI32Type(), val);
  return val;
}

Value ensureIndex(OpBuilder &b, Location loc, Value v) {
  if (v.getType().isIndex()) return v;
  return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
}

void getImageDimensions(OpBuilder &builder, Location loc, Value imageMemRef,
                        Value &height, Value &width) {
  Value dim0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value dim1 = builder.create<arith::ConstantIndexOp>(loc, 1);
  height = builder.create<memref::DimOp>(loc, imageMemRef, dim0);
  width = builder.create<memref::DimOp>(loc, imageMemRef, dim1);
}

Value allocateImageBuffer(OpBuilder &builder, Location loc, Value height, Value width) {
  MemRefType memrefType = getImageMemRefType(builder.getContext());
  return builder.create<memref::AllocOp>(loc, memrefType, ValueRange{height, width});
}

void createImage2DLoop(OpBuilder &builder, Location loc, Value height, Value width,
                       llvm::function_ref<void(OpBuilder &, Location, Value, Value)> bodyFn) {
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value one = builder.create<arith::ConstantIndexOp>(loc, 1);

  auto yLoop = builder.create<scf::ForOp>(loc, zero, height, one);
  OpBuilder yBuilder = OpBuilder::atBlockBegin(yLoop.getBody());
  Value y = yLoop.getInductionVar();

  auto xLoop = yBuilder.create<scf::ForOp>(loc, zero, width, one);
  OpBuilder xBuilder = OpBuilder::atBlockBegin(xLoop.getBody());
  Value x = xLoop.getInductionVar();

  bodyFn(xBuilder, loc, y, x);
}

RGBPixel loadRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x) {
  Value idxY = ensureIndex(builder, loc, y);
  Value idxX = ensureIndex(builder, loc, x);
  Value ch0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value ch1 = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value ch2 = builder.create<arith::ConstantIndexOp>(loc, 2);

  Value r = builder.create<memref::LoadOp>(loc, imageMemRef, ValueRange{idxY, idxX, ch0});
  Value g = builder.create<memref::LoadOp>(loc, imageMemRef, ValueRange{idxY, idxX, ch1});
  Value b = builder.create<memref::LoadOp>(loc, imageMemRef, ValueRange{idxY, idxX, ch2});
  return RGBPixel(r, g, b);
}

void storeRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x, RGBPixel pixel) {
  Value idxY = ensureIndex(builder, loc, y);
  Value idxX = ensureIndex(builder, loc, x);
  Value ch0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value ch1 = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value ch2 = builder.create<arith::ConstantIndexOp>(loc, 2);

  builder.create<memref::StoreOp>(loc, pixel.r, imageMemRef, ValueRange{idxY, idxX, ch0});
  builder.create<memref::StoreOp>(loc, pixel.g, imageMemRef, ValueRange{idxY, idxX, ch1});
  builder.create<memref::StoreOp>(loc, pixel.b, imageMemRef, ValueRange{idxY, idxX, ch2});
}

static Value resolveBoundaryCoord1D(OpBuilder &builder, Location loc, Value coord, Value dim,
                                    StringRef boundaryMode, Value &isInBounds) {
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value dimMinus1 = builder.create<arith::SubIOp>(loc, dim, one);

  Value isNeg = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, coord, zero);
  Value isOver = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, coord, dim);
  Value isOut = builder.create<arith::OrIOp>(loc, isNeg, isOver);
  Value trueVal = builder.create<arith::ConstantIntOp>(loc, 1, 1);
  isInBounds = builder.create<arith::XOrIOp>(loc, isOut, trueVal);

  if (boundaryMode == "zero") {
    Value safeNeg = builder.create<arith::SelectOp>(loc, isNeg, zero, coord);
    return builder.create<arith::SelectOp>(loc, isOver, dimMinus1, safeNeg);
  }

  if (boundaryMode == "reflect") {
    Value two = builder.create<arith::ConstantIndexOp>(loc, 2);
    Value reflNeg = builder.create<arith::SubIOp>(loc, zero, coord);
    Value twoDim = builder.create<arith::MulIOp>(loc, dim, two);
    Value twoDimMinus2 = builder.create<arith::SubIOp>(loc, twoDim, two);
    Value reflOver = builder.create<arith::SubIOp>(loc, twoDimMinus2, coord);
    Value selNeg = builder.create<arith::SelectOp>(loc, isNeg, reflNeg, coord);
    Value rawRefl = builder.create<arith::SelectOp>(loc, isOver, reflOver, selNeg);

    Value safeNeg = builder.create<arith::SelectOp>(loc,
        builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, rawRefl, zero), zero, rawRefl);
    return builder.create<arith::SelectOp>(loc,
        builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, safeNeg, dim), dimMinus1, safeNeg);
  }

  Value safeNeg = builder.create<arith::SelectOp>(loc, isNeg, zero, coord);
  return builder.create<arith::SelectOp>(loc, isOver, dimMinus1, safeNeg);
}

RGBPixel sampleWithBoundary(OpBuilder &builder, Location loc,
                            PixelLoaderFn loader,
                            Value y, Value x, Value height, Value width,
                            Value dy, Value dx, StringRef boundaryMode) {
  Value targetY = builder.create<arith::AddIOp>(loc, y, dy);
  Value targetX = builder.create<arith::AddIOp>(loc, x, dx);

  Value yValid, xValid;
  Value safeY = resolveBoundaryCoord1D(builder, loc, targetY, height, boundaryMode, yValid);
  Value safeX = resolveBoundaryCoord1D(builder, loc, targetX, width, boundaryMode, xValid);

  RGBPixel loaded = loader(builder, loc, safeY, safeX);
  if (boundaryMode == "zero") {
    Value inBounds = builder.create<arith::AndIOp>(loc, yValid, xValid);
    Value zero = createF32Constant(builder, loc, 0.0f);
    Value r = builder.create<arith::SelectOp>(loc, inBounds, loaded.r, zero);
    Value g = builder.create<arith::SelectOp>(loc, inBounds, loaded.g, zero);
    Value b = builder.create<arith::SelectOp>(loc, inBounds, loaded.b, zero);
    return RGBPixel(r, g, b);
  }
  return loaded;
}

RGBPixel sampleImageWithBoundary(OpBuilder &builder, Location loc, Value imageMemRef,
                                Value y, Value x, Value height, Value width,
                                Value dy, Value dx, StringRef boundaryMode) {
  return sampleWithBoundary(builder, loc,
      [&](OpBuilder &b, Location l, Value sy, Value sx) {
        return loadRGBPixel(b, l, imageMemRef, sy, sx);
      },
      y, x, height, width, dy, dx, boundaryMode);
}

RGBPixel sampleImageWithBoundary(OpBuilder &builder, Location loc, Value imageMemRef,
                                Value y, Value x, Value height, Value width,
                                int64_t dy, int64_t dx, StringRef boundaryMode) {
  Value dyVal = builder.create<arith::ConstantIndexOp>(loc, dy);
  Value dxVal = builder.create<arith::ConstantIndexOp>(loc, dx);
  return sampleImageWithBoundary(builder, loc, imageMemRef, y, x, height, width, dyVal, dxVal, boundaryMode);
}

Neighborhood3x3 loadNeighborhood3x3(OpBuilder &builder, Location loc,
                                    PixelLoaderFn loader,
                                    Value y, Value x, Value height, Value width,
                                    StringRef boundaryMode) {
  Neighborhood3x3 n;
  for (int64_t dy = -1; dy <= 1; ++dy) {
    for (int64_t dx = -1; dx <= 1; ++dx) {
      Value dyVal = builder.create<arith::ConstantIndexOp>(loc, dy);
      Value dxVal = builder.create<arith::ConstantIndexOp>(loc, dx);
      n.p[dy + 1][dx + 1] = sampleWithBoundary(builder, loc, loader, y, x,
                                               height, width, dyVal, dxVal, boundaryMode);
    }
  }
  return n;
}

Neighborhood3x3 loadNeighborhood3x3(OpBuilder &builder, Location loc, Value imageMemRef,
                                    Value y, Value x, Value height, Value width,
                                    StringRef boundaryMode) {
  return loadNeighborhood3x3(builder, loc,
      [&](OpBuilder &b, Location l, Value sy, Value sx) {
        return loadRGBPixel(b, l, imageMemRef, sy, sx);
      },
      y, x, height, width, boundaryMode);
}

}