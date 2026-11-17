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

namespace imageflow
{

    using namespace mlir;
    using namespace mlir::imageflow;

    struct RGBPixel
    {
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

    RGBPixel loadRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x);
    void storeRGBPixel(OpBuilder &builder, Location loc, Value imageMemRef, Value y, Value x, RGBPixel pixel);

    void populatePixelLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns);

}

#endif