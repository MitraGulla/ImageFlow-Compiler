#include "Common.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"

namespace imageflow {

// converts memref global type
struct MemRefGlobalOpLowering : public OpConversionPattern<memref::GlobalOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::GlobalOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type oldType = op.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (!newType || newType == oldType)
      return failure();
    rewriter.modifyOpInPlace(op, [&]() {
      op.setType(cast<MemRefType>(newType));
    });
    return success();
  }
};

// converts memref get_global type
struct MemRefGetGlobalOpLowering : public OpConversionPattern<memref::GetGlobalOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::GetGlobalOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type oldType = op.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (!newType || newType == oldType)
      return failure();
    rewriter.replaceOpWithNewOp<memref::GetGlobalOp>(op, cast<MemRefType>(newType), op.getName());
    return success();
  }
};

// converts memref load type
struct MemRefLoadOpLowering : public OpConversionPattern<memref::LoadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::LoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type oldType = op.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (!newType || newType == oldType)
      return failure();
    rewriter.replaceOpWithNewOp<memref::LoadOp>(op, newType, adaptor.getMemref(), adaptor.getIndices());
    return success();
  }
};

// converts memref store type
struct MemRefStoreOpLowering : public OpConversionPattern<memref::StoreOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::StoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value val = adaptor.getValue();
    Value mem = adaptor.getMemref();
    if (val.getType() == op.getValue().getType() && mem.getType() == op.getMemref().getType())
      return failure();
    rewriter.replaceOpWithNewOp<memref::StoreOp>(op, val, mem, adaptor.getIndices());
    return success();
  }
};

// converts memref alloca type
struct MemRefAllocaOpLowering : public OpConversionPattern<memref::AllocaOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::AllocaOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type oldType = op.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (!newType || newType == oldType)
      return failure();
    rewriter.replaceOpWithNewOp<memref::AllocaOp>(op, cast<MemRefType>(newType), adaptor.getDynamicSizes(), adaptor.getSymbolOperands());
    return success();
  }
};

// converts memref alloc type
struct MemRefAllocOpLowering : public OpConversionPattern<memref::AllocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::AllocOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type oldType = op.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (!newType || newType == oldType)
      return failure();
    rewriter.replaceOpWithNewOp<memref::AllocOp>(op, cast<MemRefType>(newType), adaptor.getDynamicSizes(), adaptor.getSymbolOperands());
    return success();
  }
};

// converts memref copy on domain element types
struct MemRefCopyOpLowering : public OpConversionPattern<memref::CopyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::CopyOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value src = adaptor.getSource();
    Value dst = adaptor.getTarget();
    if (src.getType() == op.getSource().getType() && dst.getType() == op.getTarget().getType())
      return failure();
    rewriter.replaceOpWithNewOp<memref::CopyOp>(op, src, dst);
    return success();
  }
};

// converts memref cast on domain element types
struct MemRefCastOpLowering : public OpConversionPattern<memref::CastOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::CastOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type oldType = op.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (!newType || (newType == oldType && adaptor.getSource().getType() == op.getSource().getType()))
      return failure();
    rewriter.replaceOpWithNewOp<memref::CastOp>(op, newType, adaptor.getSource());
    return success();
  }
};

// converts memref dim on domain element types
struct MemRefDimOpLowering : public OpConversionPattern<memref::DimOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::DimOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSource().getType() == op.getSource().getType())
      return failure();
    rewriter.replaceOpWithNewOp<memref::DimOp>(op, adaptor.getSource(), adaptor.getIndex());
    return success();
  }
};

// converts memref dealloc on domain element types
struct MemRefDeallocOpLowering : public OpConversionPattern<memref::DeallocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(memref::DeallocOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getMemref().getType() == op.getMemref().getType())
      return failure();
    rewriter.replaceOpWithNewOp<memref::DeallocOp>(op, adaptor.getMemref());
    return success();
  }
};

// converts arith select type
struct ArithSelectOpLowering : public OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(arith::SelectOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type oldType = op.getType();
    Type newType = getTypeConverter()->convertType(oldType);
    if (!newType || newType == oldType)
      return failure();
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, newType, adaptor.getCondition(),
                                                adaptor.getTrueValue(), adaptor.getFalseValue());
    return success();
  }
};

// pass converting imageflow dialect to standard dialects
struct LowerImageFlowToStdPass : public mlir::PassWrapper<LowerImageFlowToStdPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerImageFlowToStdPass)

  llvm::StringRef getArgument() const override { return "convert-imageflow-to-std"; }
  llvm::StringRef getDescription() const override {
    return "Lower ImageFlow dialect operations and types to standard MLIR dialects";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect,
                    scf::SCFDialect,
                    arith::ArithDialect,
                    math::MathDialect,
                    vector::VectorDialect,
                    func::FuncDialect>();
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    TypeConverter typeConverter;
    configureImageFlowTypeConverter(typeConverter);

    ConversionTarget target(*ctx);

    // standard dialects are legal targets
    target.addLegalDialect<scf::SCFDialect,
                           arith::ArithDialect,
                           math::MathDialect,
                           vector::VectorDialect>();

    target.addDynamicallyLegalDialect<memref::MemRefDialect>([&](Operation *op) {
      for (Type t : op->getResultTypes()) {
        if (!typeConverter.isLegal(t)) return false;
      }
      for (Type t : op->getOperandTypes()) {
        if (!typeConverter.isLegal(t)) return false;
      }
      if (auto globalOp = dyn_cast<memref::GlobalOp>(op)) {
        if (!typeConverter.isLegal(globalOp.getType())) return false;
      }
      return true;
    });

    target.addDynamicallyLegalOp<arith::SelectOp>([&](arith::SelectOp op) {
      return typeConverter.isLegal(op.getType());
    });

    // imageflow pipeline ops are illegal after lowering
    target.addIllegalOp<FuseOp,
                        MapOp,
                        PixelRGBOp,
                        PixelGrayOp,
                        PixelRGBFOp,
                        PixelGrayFOp,
                        ReadPixelOp,
                        WritePixelOp,
                        PixelExtractOp,
                        PixelInsertOp,
                        KernelConstantOp,
                        BlurOp,
                        GaussianBlurOp,
                        SobelOp,
                        PrewittOp,
                        SharpenOp,
                        LaplacianOp,
                        ConvolveOp,
                        MedianFilterOp,
                        CropOp,
                        RegionOp,
                        FlipOp,
                        RotateOp,
                        ResizeOp,
                        LoadOp,
                        SaveOp,
                        ClampOp,
                        CopyOp>();

    // pointwise ops are illegal on image or pixel types
    target.addDynamicallyLegalOp<AddOp, SubOp, MulOp, DivOp, AndOp, OrOp, XOrOp,
                                 ThresholdOp, GrayscaleOp>(
        [](Operation *op) {
          for (Type resultType : op->getResultTypes()) {
            if (isa<ImageType, PixelType>(resultType))
              return false;
          }
          for (Type operandType : op->getOperandTypes()) {
            if (isa<ImageType, PixelType>(operandType))
              return false;
          }
          return true;
        });

    // func dialect conversions
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
      return typeConverter.isLegal(op);
    });
    target.addDynamicallyLegalOp<func::CallOp>([&](func::CallOp op) {
      return typeConverter.isLegal(op);
    });

    RewritePatternSet patterns(ctx);

    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);

    scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter, patterns, target);

    populatePointwiseLoweringPatterns(typeConverter, patterns);
    populatePixelLoweringPatterns(typeConverter, patterns);
    populateSpatialStencilLoweringPatterns(typeConverter, patterns);
    populateFusionLoweringPatterns(typeConverter, patterns);
    populateGeometricLoweringPatterns(typeConverter, patterns);
    populateIOLoweringPatterns(typeConverter, patterns);

    patterns.add<MemRefGlobalOpLowering,
                 MemRefGetGlobalOpLowering,
                 MemRefLoadOpLowering,
                 MemRefStoreOpLowering,
                 MemRefAllocaOpLowering,
                 MemRefAllocOpLowering,
                 MemRefCopyOpLowering,
                 MemRefCastOpLowering,
                 MemRefDimOpLowering,
                 MemRefDeallocOpLowering,
                 ArithSelectOpLowering>(typeConverter, ctx);

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

// creates imageflow to std lowering pass
std::unique_ptr<mlir::Pass> createLowerImageFlowToStdPass() {
  return std::make_unique<LowerImageFlowToStdPass>();
}

}
