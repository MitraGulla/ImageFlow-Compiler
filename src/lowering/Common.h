#ifndef IMAGEFLOW_LOWERING_COMMON_H
#define IMAGEFLOW_LOWERING_COMMON_H

#include "mlir/Dialect/ImageFlowOps.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include <memory>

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

struct Neighborhood3x3 {
  RGBPixel p[3][3];
};

using PixelLoaderFn = llvm::function_ref<RGBPixel(OpBuilder &builder, Location loc, Value y, Value x)>;

MemRefType getImageMemRefType(MLIRContext *context);
VectorType getPixelVectorType(MLIRContext *context);
void configureImageFlowTypeConverter(TypeConverter &typeConverter);

Value createF32Constant(OpBuilder &builder, Location loc, float val);
Value getOrEmitF32(OpBuilder &builder, Location loc, Value val);
Value getOrEmitI32(OpBuilder &builder, Location loc, Value val);
Value ensureIndex(OpBuilder &builder, Location loc, Value val);

int64_t getSourceLine(Location loc);
void emitDimMismatchCheck(OpBuilder &builder, Location loc, ModuleOp module,
                          Value h1, Value w1, Value h2, Value w2);
void emitPositiveDimCheck(OpBuilder &builder, Location loc, ModuleOp module,
                          Value widthIdx, Value heightIdx);
void emitValidKernelSizeCheck(OpBuilder &builder, Location loc, ModuleOp module,
                              Value kI32);
void emitPositiveSigmaCheck(OpBuilder &builder, Location loc, ModuleOp module,
                            Value sigmaF32);
void emitValidRotateAngleCheck(OpBuilder &builder, Location loc, ModuleOp module,
                               Value normAngleI32, Value rawAngleI32);

void getImageDimensions(OpBuilder &builder, Location loc, Value imageMemRef,
                        Value &height, Value &width);
Value allocateImageBuffer(OpBuilder &builder, Location loc, Value height, Value width);

void createImage2DLoop(OpBuilder &builder, Location loc, Value height, Value width,
                       llvm::function_ref<void(OpBuilder &, Location, Value, Value)> bodyFn);

RGBPixel loadRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x);
void storeRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x, RGBPixel pixel);

RGBPixel sampleWithBoundary(OpBuilder &builder, Location loc,
                            PixelLoaderFn loader,
                            Value y, Value x, Value height, Value width,
                            Value dy, Value dx, StringRef boundaryMode);

RGBPixel sampleImageWithBoundary(OpBuilder &builder, Location loc, Value imageMemRef,
                                Value y, Value x, Value height, Value width,
                                Value dy, Value dx, StringRef boundaryMode);

RGBPixel sampleImageWithBoundary(OpBuilder &builder, Location loc, Value imageMemRef,
                                Value y, Value x, Value height, Value width,
                                int64_t dy, int64_t dx, StringRef boundaryMode);

Neighborhood3x3 loadNeighborhood3x3(OpBuilder &builder, Location loc,
                                    PixelLoaderFn loader,
                                    Value y, Value x, Value height, Value width,
                                    StringRef boundaryMode);

Neighborhood3x3 loadNeighborhood3x3(OpBuilder &builder, Location loc, Value imageMemRef,
                                    Value y, Value x, Value height, Value width,
                                    StringRef boundaryMode);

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

RGBPixel evalSobel(OpBuilder &builder, Location loc, PixelLoaderFn loader,
                   Value y, Value x, Value height, Value width,
                   StringRef dir, StringRef boundary);
RGBPixel evalSobel(OpBuilder &builder, Location loc, Value inputMemRef,
                   Value y, Value x, Value height, Value width,
                   StringRef dir, StringRef boundary);

RGBPixel evalPrewitt(OpBuilder &builder, Location loc, PixelLoaderFn loader,
                     Value y, Value x, Value height, Value width,
                     StringRef dir, StringRef boundary);
RGBPixel evalPrewitt(OpBuilder &builder, Location loc, Value inputMemRef,
                     Value y, Value x, Value height, Value width,
                     StringRef dir, StringRef boundary);

RGBPixel evalSharpen(OpBuilder &builder, Location loc, PixelLoaderFn loader,
                     Value y, Value x, Value height, Value width,
                     Value strength);
RGBPixel evalSharpen(OpBuilder &builder, Location loc, Value inputMemRef,
                     Value y, Value x, Value height, Value width,
                     Value strength);

RGBPixel evalLaplacian(OpBuilder &builder, Location loc, PixelLoaderFn loader,
                       Value y, Value x, Value height, Value width,
                       StringRef boundary);
RGBPixel evalLaplacian(OpBuilder &builder, Location loc, Value inputMemRef,
                       Value y, Value x, Value height, Value width,
                       StringRef boundary);

RGBPixel evalBlur(OpBuilder &builder, Location loc, PixelLoaderFn loader,
                  Value y, Value x, Value height, Value width,
                  Value kSizeI32, StringRef boundary);
RGBPixel evalBlur(OpBuilder &builder, Location loc, Value inputMemRef,
                  Value y, Value x, Value height, Value width,
                  Value kSizeI32, StringRef boundary);

RGBPixel evalConvolve(OpBuilder &builder, Location loc, PixelLoaderFn loader, Value kernelMemRef,
                      Value y, Value x, Value height, Value width,
                      StringRef boundary);
RGBPixel evalConvolve(OpBuilder &builder, Location loc, Value inputMemRef, Value kernelMemRef,
                      Value y, Value x, Value height, Value width,
                      StringRef boundary);

Value createGaussianKernelMemRef(OpBuilder &builder, Location loc, Value kValI32, Value sigmaF32);

RGBPixel evalMedianFilter(OpBuilder &builder, Location loc, PixelLoaderFn loader,
                          Value y, Value x, Value height, Value width,
                          Value kSizeI32, StringRef boundary,
                          Value bufR = Value(), Value bufG = Value(), Value bufB = Value());
RGBPixel evalMedianFilter(OpBuilder &builder, Location loc, Value inputMemRef,
                          Value y, Value x, Value height, Value width,
                          Value kSizeI32, StringRef boundary,
                          Value bufR = Value(), Value bufG = Value(), Value bufB = Value());

void populatePixelLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);
void populatePointwiseLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);
void populateGeometricLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);
void populateSpatialStencilLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);
void populateFusionLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);
void populateIOLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);

std::unique_ptr<mlir::Pass> createLowerImageFlowToStdPass();

}

#endif