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

  typeConverter.addConversion([&typeConverter](MemRefType type) -> std::optional<Type> {
    Type elemType = typeConverter.convertType(type.getElementType());
    if (!elemType)
      return std::nullopt;
    return MemRefType::get(type.getShape(), elemType, type.getLayout(), type.getMemorySpace());
  });

  typeConverter.addTargetMaterialization(
      [](OpBuilder &builder, Type resultType, ValueRange inputs, Location loc) -> Value {
        if (inputs.size() != 1) return nullptr;
        return inputs[0];
      });

  typeConverter.addSourceMaterialization(
      [](OpBuilder &builder, Type resultType, ValueRange inputs, Location loc) -> Value {
        if (inputs.size() != 1) return nullptr;
        return inputs[0];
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

}