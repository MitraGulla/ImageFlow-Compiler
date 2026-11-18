#ifndef IMAGEFLOW_LOWERING_COMMON_H
#define IMAGEFLOW_LOWERING_COMMON_H

#include "mlir/Dialect/ImageFlowOps.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

struct RGBPixel {
  Value r;
  Value g;
  Value b;

  RGBPixel() : r(nullptr), g(nullptr), b(nullptr) {}
  RGBPixel(Value red, Value green, Value blue) : r(red), g(green), b(blue) {}

  Value toVector(OpBuilder &builder, Location loc) const;
  static RGBPixel fromVector(OpBuilder &builder, Location loc, Value vec);
};

MemRefType getImageMemRefType(MLIRContext *context);
VectorType getPixelVectorType(MLIRContext *context);
void configureImageFlowTypeConverter(TypeConverter &typeConverter);

Value createF32Constant(OpBuilder &builder, Location loc, float val);
Value getOrEmitF32(OpBuilder &builder, Location loc, Value val);
Value ensureIndex(OpBuilder &builder, Location loc, Value val);

void getImageDimensions(OpBuilder &builder, Location loc, Value imageMemRef,
                        Value &height, Value &width);
Value allocateImageBuffer(OpBuilder &builder, Location loc, Value height, Value width);

void createImage2DLoop(OpBuilder &builder, Location loc, Value height, Value width,
                       llvm::function_ref<void(OpBuilder &, Location, Value, Value)> bodyFn);

RGBPixel loadRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x);
void storeRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x, RGBPixel pixel);

RGBPixel evalAdd(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs);
RGBPixel evalSub(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs);
RGBPixel evalMul(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs, bool isScalar);
RGBPixel evalDiv(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs, bool isScalar);
RGBPixel evalBitwise(OpBuilder &builder, Location loc, RGBPixel lhs, RGBPixel rhs, unsigned opKind);

RGBPixel evalClamp(OpBuilder &builder, Location loc, RGBPixel input, Value lo, Value hi);
RGBPixel evalThreshold(OpBuilder &builder, Location loc, RGBPixel input, Value thresh,
                       Value wR, Value wG, Value wB, Value c0, Value c255);
RGBPixel evalGrayscale(OpBuilder &builder, Location loc, RGBPixel input,
                      Value wR, Value wG, Value wB);

void populatePixelLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);
void populatePointwiseLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);

}

#endif