#include "Common.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace imageflow {

namespace {

static func::FuncOp getOrInsertRuntimeLoad(PatternRewriter &rewriter, ModuleOp module) {
  MLIRContext *ctx = rewriter.getContext();
  if (auto funcOp = module.lookupSymbol<func::FuncOp>("imageflow_runtime_load"))
    return funcOp;

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());

  auto i8MemRefType = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 8));
  auto outMemRefType = getImageMemRefType(ctx);
  auto funcType = FunctionType::get(ctx, {i8MemRefType}, {outMemRefType});

  auto funcOp = rewriter.create<func::FuncOp>(module.getLoc(), "imageflow_runtime_load", funcType);
  funcOp.setPrivate();
  funcOp->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
  return funcOp;
}

static func::FuncOp getOrInsertRuntimeSave(PatternRewriter &rewriter, ModuleOp module) {
  MLIRContext *ctx = rewriter.getContext();
  if (auto funcOp = module.lookupSymbol<func::FuncOp>("imageflow_runtime_save"))
    return funcOp;

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());

  auto i8MemRefType = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 8));
  auto imgMemRefType = getImageMemRefType(ctx);
  auto indexType = rewriter.getIndexType();
  auto funcType = FunctionType::get(ctx, {i8MemRefType, imgMemRefType, indexType, indexType}, {});

  auto funcOp = rewriter.create<func::FuncOp>(module.getLoc(), "imageflow_runtime_save", funcType);
  funcOp.setPrivate();
  funcOp->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
  return funcOp;
}

// load operation
struct LoadOpLowering : public OpConversionPattern<LoadOp> {
  using OpConversionPattern<LoadOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value filename = adaptor.getFilename();

    ModuleOp module = op->getParentOfType<ModuleOp>();
    if (!module)
      return failure();

    func::FuncOp loadFunc = getOrInsertRuntimeLoad(rewriter, module);

    auto i8MemRefType = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(rewriter.getContext(), 8));
    if (filename.getType() != i8MemRefType) {
      filename = rewriter.create<memref::CastOp>(loc, i8MemRefType, filename);
    }

    auto callOp = rewriter.create<func::CallOp>(loc, loadFunc, ValueRange{filename});
    rewriter.replaceOp(op, callOp.getResult(0));
    return success();
  }
};

// save operation
struct SaveOpLowering : public OpConversionPattern<SaveOp> {
  using OpConversionPattern<SaveOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(SaveOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inputMemRef = adaptor.getImage();
    Value filename = adaptor.getFilename();

    ModuleOp module = op->getParentOfType<ModuleOp>();
    if (!module)
      return failure();

    func::FuncOp saveFunc = getOrInsertRuntimeSave(rewriter, module);

    auto i8MemRefType = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(rewriter.getContext(), 8));
    if (filename.getType() != i8MemRefType) {
      filename = rewriter.create<memref::CastOp>(loc, i8MemRefType, filename);
    }

    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);

    rewriter.create<func::CallOp>(loc, saveFunc, ValueRange{filename, inputMemRef, width, height});
    rewriter.eraseOp(op);
    return success();
  }
};

}

// Register load and save patterns
void populateIOLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<LoadOpLowering, SaveOpLowering>(typeConverter, patterns.getContext());
}

}
