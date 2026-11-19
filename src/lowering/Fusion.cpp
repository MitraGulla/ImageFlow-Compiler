#include "Common.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

namespace {

// checks if an operation is a stencil
static bool isStencilOp(Operation *op) {
  return isa<SobelOp, PrewittOp, SharpenOp, LaplacianOp, BlurOp, GaussianBlurOp, ConvolveOp, MedianFilterOp>(op);
}

// fusion operation
struct FuseOpLowering : public OpConversionPattern<FuseOp> {
  using OpConversionPattern<FuseOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(FuseOp fuseOp, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = fuseOp.getLoc();
    if (adaptor.getInputs().empty())
      return failure();

    Value firstImage = adaptor.getInputs().front();
    Value height, width;
    getImageDimensions(rewriter, loc, firstImage, height, width);

    // check dimension equality across all input images in fusion
    if (adaptor.getInputs().size() > 1) {
      ModuleOp module = fuseOp->getParentOfType<ModuleOp>();
      if (!module.lookupSymbol<func::FuncOp>("imageflow_runtime_panic_bounds")) {
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(module.getBody());
        auto idxTy = rewriter.getIndexType();
        auto fnType = rewriter.getFunctionType({idxTy, idxTy, idxTy}, {});
        auto checkFn = rewriter.create<func::FuncOp>(loc, "imageflow_runtime_panic_bounds", fnType);
        checkFn.setPrivate();
      }
      Value ln = rewriter.create<arith::ConstantIndexOp>(loc, 0);

      for (size_t i = 1; i < adaptor.getInputs().size(); ++i) {
        Value nextImg = adaptor.getInputs()[i];
        Value nextH, nextW;
        getImageDimensions(rewriter, loc, nextImg, nextH, nextW);
        Value diffH = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, height, nextH);
        Value diffW = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, width, nextW);
        Value mismatch = rewriter.create<arith::OrIOp>(loc, diffH, diffW);

        rewriter.create<scf::IfOp>(loc, mismatch, [&](OpBuilder &thenB, Location thenLoc) {
          thenB.create<func::CallOp>(thenLoc, "imageflow_runtime_panic_bounds", TypeRange{},
                                     ValueRange{height, nextH, ln});
          thenB.create<scf::YieldOp>(thenLoc);
        });
      }
    }

    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    // pre-allocate scratch tap buffers for median filters
    llvm::DenseMap<Operation *, std::array<Value, 3>> medianBuffers;
    for (Operation &inOp : fuseOp.getBody().front().without_terminator()) {
      if (auto medOp = dyn_cast<MedianFilterOp>(&inOp)) {
        Value kValI32 = medOp.getKernelSize();
        Value kValIndex = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), kValI32);
        Value totalTaps = rewriter.create<arith::MulIOp>(loc, kValIndex, kValIndex);
        MemRefType tapBufType = MemRefType::get({ShapedType::kDynamic}, rewriter.getF32Type());
        Value bufR = rewriter.create<memref::AllocOp>(loc, tapBufType, ValueRange{totalTaps});
        Value bufG = rewriter.create<memref::AllocOp>(loc, tapBufType, ValueRange{totalTaps});
        Value bufB = rewriter.create<memref::AllocOp>(loc, tapBufType, ValueRange{totalTaps});
        medianBuffers[&inOp] = {bufR, bufG, bufB};
      }
    }

    // pre-allocate gaussian kernels once outside the 2D loop
    llvm::DenseMap<Operation *, Value> precomputedKernels;
    for (Operation &inOp : fuseOp.getBody().front().without_terminator()) {
      if (auto gblurOp = dyn_cast<GaussianBlurOp>(&inOp)) {
        Value kValI32 = gblurOp.getKernelSize();
        Value sigmaF32 = gblurOp.getSigma();
        Value kMem = createGaussianKernelMemRef(rewriter, loc, kValI32, sigmaF32);
        precomputedKernels[&inOp] = kMem;
      }
    }

    // validate that stencils inside fusion have a valid backward slice
    for (Operation &inOp : fuseOp.getBody().front().without_terminator()) {
      if (isStencilOp(&inOp)) {
        Value inVal = inOp.getOperand(0);
        if (!isa<BlockArgument>(inVal)) {
          llvm::SmallVector<Value, 4> worklist = {inVal};
          llvm::DenseSet<Value> visited;
          while (!worklist.empty()) {
            Value curr = worklist.pop_back_val();
            if (!visited.insert(curr).second) continue;
            if (isa<BlockArgument>(curr)) continue;
            Operation *defOp = curr.getDefiningOp();
            if (!defOp || defOp->getBlock() != &fuseOp.getBody().front()) continue;
            if (isStencilOp(defOp) || isa<MapOp>(defOp)) {
              return failure();
            }
            for (Value operand : defOp->getOperands()) {
              worklist.push_back(operand);
            }
          }
        }
      }
    }

    createImage2DLoop(rewriter, loc, height, width,
                      [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      llvm::DenseMap<Value, RGBPixel> pixelMap;
      Block &body = fuseOp.getBody().front();

      // initialize block arguments with pixels loaded from input images
      for (size_t i = 0; i < fuseOp.getInputs().size(); ++i) {
        Value inputMemRef = adaptor.getInputs()[i];
        BlockArgument arg = body.getArgument(i);
        pixelMap[arg] = loadRGBPixel(b, loopLoc, inputMemRef, y, x);
      }

      auto evalPointwiseOp = [&](OpBuilder &builder, Location pLoc, Operation *op,
                                 const llvm::DenseMap<Value, RGBPixel> &pMap) -> RGBPixel {
        auto getPixelForVal = [&](Value val) -> RGBPixel {
          auto it = pMap.find(val);
          if (it != pMap.end()) return it->second;

          if (isa<PixelType>(val.getType())) {
            if (auto rgbOp = val.getDefiningOp<PixelRGBOp>()) {
              return RGBPixel(getOrEmitF32(builder, pLoc, rgbOp.getR()),
                              getOrEmitF32(builder, pLoc, rgbOp.getG()),
                              getOrEmitF32(builder, pLoc, rgbOp.getB()));
            }
            if (auto grayOp = val.getDefiningOp<PixelGrayOp>()) {
              Value v = getOrEmitF32(builder, pLoc, grayOp.getVal());
              return RGBPixel(v, v, v);
            }
            if (auto rgbfOp = val.getDefiningOp<PixelRGBFOp>()) {
              Value c255 = createF32Constant(builder, pLoc, 255.0f);
              Value r = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, rgbfOp.getR()), c255);
              Value g = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, rgbfOp.getG()), c255);
              Value blue = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, rgbfOp.getB()), c255);
              return RGBPixel(r, g, blue);
            }
            if (auto grayfOp = val.getDefiningOp<PixelGrayFOp>()) {
              Value c255 = createF32Constant(builder, pLoc, 255.0f);
              Value v = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, grayfOp.getVal()), c255);
              return RGBPixel(v, v, v);
            }
            auto vecType = getPixelVectorType(builder.getContext());
            Value vec = builder.create<UnrealizedConversionCastOp>(pLoc, vecType, val).getResult(0);
            return RGBPixel::fromVector(builder, pLoc, vec);
          }

          if (isa<VectorType>(val.getType())) {
            return RGBPixel::fromVector(builder, pLoc, val);
          }
          Value s = getOrEmitF32(builder, pLoc, val);
          return RGBPixel(s, s, s);
        };

        auto isPixelOrImage = [&](Value v) -> bool {
          if (pMap.count(v)) return true;
          Type t = v.getType();
          return isa<PixelType, ImageType, VectorType, MemRefType>(t);
        };

        if (auto addOp = dyn_cast<AddOp>(op)) {
          return evalAdd(builder, pLoc, getPixelForVal(addOp.getLhs()), getPixelForVal(addOp.getRhs()));
        }
        else if (auto subOp = dyn_cast<SubOp>(op)) {
          return evalSub(builder, pLoc, getPixelForVal(subOp.getLhs()), getPixelForVal(subOp.getRhs()));
        }
        else if (auto mulOp = dyn_cast<MulOp>(op)) {
          bool isScalar = !isPixelOrImage(mulOp.getLhs()) || !isPixelOrImage(mulOp.getRhs());
          return evalMul(builder, pLoc, getPixelForVal(mulOp.getLhs()), getPixelForVal(mulOp.getRhs()), isScalar);
        }
        else if (auto divOp = dyn_cast<DivOp>(op)) {
          bool isScalar = !isPixelOrImage(divOp.getLhs()) || !isPixelOrImage(divOp.getRhs());
          return evalDiv(builder, pLoc, getPixelForVal(divOp.getLhs()), getPixelForVal(divOp.getRhs()), isScalar);
        }
        else if (auto andOp = dyn_cast<AndOp>(op)) {
          return evalBitwise(builder, pLoc, getPixelForVal(andOp.getLhs()), getPixelForVal(andOp.getRhs()), 0);
        }
        else if (auto orOp = dyn_cast<OrOp>(op)) {
          return evalBitwise(builder, pLoc, getPixelForVal(orOp.getLhs()), getPixelForVal(orOp.getRhs()), 1);
        }
        else if (auto xorOp = dyn_cast<XOrOp>(op)) {
          return evalBitwise(builder, pLoc, getPixelForVal(xorOp.getLhs()), getPixelForVal(xorOp.getRhs()), 2);
        }
        else if (auto clampOp = dyn_cast<ClampOp>(op)) {
          Value lo = getOrEmitF32(builder, pLoc, clampOp.getMinVal());
          Value hi = getOrEmitF32(builder, pLoc, clampOp.getMaxVal());
          return evalClamp(builder, pLoc, getPixelForVal(clampOp.getInput()), lo, hi);
        }
        else if (auto threshOp = dyn_cast<ThresholdOp>(op)) {
          Value thresh = getOrEmitF32(builder, pLoc, threshOp.getThreshold());
          Value wR = createF32Constant(builder, pLoc, 0.299f);
          Value wG = createF32Constant(builder, pLoc, 0.587f);
          Value wB = createF32Constant(builder, pLoc, 0.114f);
          Value c0 = createF32Constant(builder, pLoc, 0.0f);
          Value c255 = createF32Constant(builder, pLoc, 255.0f);
          return evalThreshold(builder, pLoc, getPixelForVal(threshOp.getInput()), thresh, wR, wG, wB, c0, c255);
        }
        else if (auto grayOp = dyn_cast<GrayscaleOp>(op)) {
          Value wR = createF32Constant(builder, pLoc, 0.299f);
          Value wG = createF32Constant(builder, pLoc, 0.587f);
          Value wB = createF32Constant(builder, pLoc, 0.114f);
          return evalGrayscale(builder, pLoc, getPixelForVal(grayOp.getInput()), wR, wG, wB);
        }
        else if (auto mapOp = dyn_cast<MapOp>(op)) {
          RGBPixel inPx = getPixelForVal(mapOp.getInput());
          Value inVec = inPx.toVector(builder, pLoc);
          VectorType pixelVecType = getPixelVectorType(builder.getContext());
          auto callOp = builder.create<func::CallOp>(pLoc, mapOp.getPixelFn(), pixelVecType, ValueRange{inVec});
          return RGBPixel::fromVector(builder, pLoc, callOp.getResult(0));
        }
        else if (auto rgbOp = dyn_cast<PixelRGBOp>(op)) {
          Value r = getOrEmitF32(builder, pLoc, rgbOp.getR());
          Value g = getOrEmitF32(builder, pLoc, rgbOp.getG());
          Value blue = getOrEmitF32(builder, pLoc, rgbOp.getB());
          return RGBPixel(r, g, blue);
        }
        else if (auto grayOp = dyn_cast<PixelGrayOp>(op)) {
          Value v = getOrEmitF32(builder, pLoc, grayOp.getVal());
          return RGBPixel(v, v, v);
        }
        else if (auto rgbfOp = dyn_cast<PixelRGBFOp>(op)) {
          Value c255 = createF32Constant(builder, pLoc, 255.0f);
          Value r = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, rgbfOp.getR()), c255);
          Value g = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, rgbfOp.getG()), c255);
          Value blue = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, rgbfOp.getB()), c255);
          return RGBPixel(r, g, blue);
        }
        else if (auto grayfOp = dyn_cast<PixelGrayFOp>(op)) {
          Value c255 = createF32Constant(builder, pLoc, 255.0f);
          Value v = builder.create<arith::MulFOp>(pLoc, getOrEmitF32(builder, pLoc, grayfOp.getVal()), c255);
          return RGBPixel(v, v, v);
        }
        return RGBPixel();
      };

      // evaluate operations in topological order
      for (Operation &op : body.without_terminator()) {
        RGBPixel resultPx;

        if (isStencilOp(&op)) {
          Value inputVal = op.getOperand(0);
          llvm::SmallVector<Operation *, 4> sliceOps;
          if (!isa<BlockArgument>(inputVal)) {
            llvm::DenseSet<Operation *> neededOps;
            llvm::SmallVector<Value, 4> worklist = {inputVal};
            while (!worklist.empty()) {
              Value v = worklist.pop_back_val();
              if (isa<BlockArgument>(v)) continue;
              Operation *defOp = v.getDefiningOp();
              if (!defOp || defOp->getBlock() != &body) continue;
              if (neededOps.insert(defOp).second) {
                for (Value operand : defOp->getOperands()) {
                  worklist.push_back(operand);
                }
              }
            }
            for (Operation &innerOp : body.without_terminator()) {
              if (neededOps.count(&innerOp)) {
                sliceOps.push_back(&innerOp);
              }
            }
          }

          auto loader = [&](OpBuilder &builder, Location l, Value sy, Value sx) -> RGBPixel {
            if (sliceOps.empty()) {
              size_t argIdx = 0;
              if (auto bArg = dyn_cast<BlockArgument>(inputVal)) {
                argIdx = bArg.getArgNumber();
              }
              Value inputMemRef = adaptor.getInputs()[argIdx];
              return loadRGBPixel(builder, l, inputMemRef, sy, sx);
            }

            llvm::DenseMap<Value, RGBPixel> sliceMap;
            for (size_t i = 0; i < fuseOp.getInputs().size(); ++i) {
              Value inputMemRef = adaptor.getInputs()[i];
              BlockArgument arg = body.getArgument(i);
              sliceMap[arg] = loadRGBPixel(builder, l, inputMemRef, sy, sx);
            }
            for (Operation *sliceOp : sliceOps) {
              sliceMap[sliceOp->getResult(0)] = evalPointwiseOp(builder, l, sliceOp, sliceMap);
            }
            return sliceMap[inputVal];
          };

          if (auto sobelOp = dyn_cast<SobelOp>(&op)) {
            resultPx = evalSobel(b, loopLoc, loader, y, x, height, width,
                                 sobelOp.getDirection(), sobelOp.getBoundary());
          }
          else if (auto prewittOp = dyn_cast<PrewittOp>(&op)) {
            resultPx = evalPrewitt(b, loopLoc, loader, y, x, height, width,
                                   prewittOp.getDirection(), prewittOp.getBoundary());
          }
          else if (auto sharpenOp = dyn_cast<SharpenOp>(&op)) {
            Value s = getOrEmitF32(b, loopLoc, sharpenOp.getStrength());
            resultPx = evalSharpen(b, loopLoc, loader, y, x, height, width, s);
          }
          else if (auto laplacianOp = dyn_cast<LaplacianOp>(&op)) {
            resultPx = evalLaplacian(b, loopLoc, loader, y, x, height, width, laplacianOp.getBoundary());
          }
          else if (auto blurOp = dyn_cast<BlurOp>(&op)) {
            resultPx = evalBlur(b, loopLoc, loader, y, x, height, width,
                                blurOp.getKernelSize(), blurOp.getBoundary());
          }
          else if (auto gblurOp = dyn_cast<GaussianBlurOp>(&op)) {
            Value kMem = precomputedKernels.lookup(&op);
            resultPx = evalConvolve(b, loopLoc, loader, kMem, y, x,
                                    height, width, gblurOp.getBoundary());
          }
          else if (auto convolveOp = dyn_cast<ConvolveOp>(&op)) {
            Value kMem = rewriter.getRemappedValue(convolveOp.getKernel());
            if (!kMem) kMem = convolveOp.getKernel();
            if (auto castOp = kMem.getDefiningOp<UnrealizedConversionCastOp>()) {
              kMem = castOp.getOperand(0);
            }
            resultPx = evalConvolve(b, loopLoc, loader, kMem, y, x,
                                    height, width, convolveOp.getBoundary());
          }
          else if (auto medianOp = dyn_cast<MedianFilterOp>(&op)) {
            auto bufs = medianBuffers.lookup(&op);
            resultPx = evalMedianFilter(b, loopLoc, loader, y, x, height, width,
                                        medianOp.getKernelSize(), medianOp.getBoundary(),
                                        bufs[0], bufs[1], bufs[2]);
          }
        }
        else {
          resultPx = evalPointwiseOp(b, loopLoc, &op, pixelMap);
        }

        if (op.getNumResults() > 0 && resultPx.r) {
          pixelMap[op.getResult(0)] = resultPx;
        }
      }

      auto yieldOp = cast<YieldOp>(body.getTerminator());
      auto getPixel = [&](Value val) -> RGBPixel {
        if (pixelMap.count(val)) return pixelMap[val];
        return evalPointwiseOp(b, loopLoc, val.getDefiningOp(), pixelMap);
      };
      RGBPixel finalPx = getPixel(yieldOp.getValue());
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, finalPx);
    });

    for (auto &entry : medianBuffers) {
      rewriter.create<memref::DeallocOp>(loc, entry.second[0]);
      rewriter.create<memref::DeallocOp>(loc, entry.second[1]);
      rewriter.create<memref::DeallocOp>(loc, entry.second[2]);
    }
    for (auto &entry : precomputedKernels) {
      rewriter.create<memref::DeallocOp>(loc, entry.second);
    }

    rewriter.replaceOp(fuseOp, outputMemRef);
    return success();
  }
};

}

// register fusion patterns
void populateFusionLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<FuseOpLowering>(typeConverter, patterns.getContext());
}

}