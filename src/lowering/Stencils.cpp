#include "Common.h"
#include "mlir/Transforms/DialectConversion.h"

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

// Evaluates sobel using a pixel loader
RGBPixel evalSobel(OpBuilder &b, Location loc, PixelLoaderFn loader,
                   Value y, Value x, Value H, Value W, StringRef dir, StringRef boundary){
  Neighborhood3x3 n = loadNeighborhood3x3(b, loc, loader, y, x, H, W, boundary);
  Value c2 = createF32Constant(b, loc, 2.0f);

  auto calcChannel = [&](Value v00, Value v01, Value v02,
                         Value v10,          Value v12,
                         Value v20, Value v21, Value v22) -> Value {
    Value dTop = b.create<arith::SubFOp>(loc, v02, v00);
    Value dMid = b.create<arith::MulFOp>(loc, b.create<arith::SubFOp>(loc, v12, v10), c2);
    Value dBot = b.create<arith::SubFOp>(loc, v22, v20);
    Value gx = b.create<arith::AddFOp>(loc, b.create<arith::AddFOp>(loc, dTop, dMid), dBot);

    Value dLeft = b.create<arith::SubFOp>(loc, v20, v00);
    Value dCenter = b.create<arith::MulFOp>(loc, b.create<arith::SubFOp>(loc, v21, v01), c2);
    Value dRight = b.create<arith::SubFOp>(loc, v22, v02);
    Value gy = b.create<arith::AddFOp>(loc, b.create<arith::AddFOp>(loc, dLeft, dCenter), dRight);

    if (dir == "X" || dir == "HORIZONTAL") return gx;
    if (dir == "Y" || dir == "VERTICAL") return gy;

    Value gx2 = b.create<arith::MulFOp>(loc, gx, gx);
    Value gy2 = b.create<arith::MulFOp>(loc, gy, gy);
    Value sumSq = b.create<arith::AddFOp>(loc, gx2, gy2);
    return b.create<math::SqrtOp>(loc, sumSq);
  };

  Value resR = calcChannel(n.p[0][0].r, n.p[0][1].r, n.p[0][2].r,
                           n.p[1][0].r,              n.p[1][2].r,
                           n.p[2][0].r, n.p[2][1].r, n.p[2][2].r);
  Value resG = calcChannel(n.p[0][0].g, n.p[0][1].g, n.p[0][2].g,
                           n.p[1][0].g,              n.p[1][2].g,
                           n.p[2][0].g, n.p[2][1].g, n.p[2][2].g);
  Value resB = calcChannel(n.p[0][0].b, n.p[0][1].b, n.p[0][2].b,
                           n.p[1][0].b,              n.p[1][2].b,
                           n.p[2][0].b, n.p[2][1].b, n.p[2][2].b);
  return RGBPixel(resR, resG, resB);
}

// Evaluates sobel from an image buffer
RGBPixel evalSobel(OpBuilder &b, Location loc, Value inputMemRef,
                   Value y, Value x, Value H, Value W, StringRef dir, StringRef boundary){
  return evalSobel(b, loc,
      [&](OpBuilder &builder, Location l, Value sy, Value sx) {
        return loadRGBPixel(builder, l, inputMemRef, sy, sx);
      },
      y, x, H, W, dir, boundary);
}

// Evaluates prewitt using a pixel loader
RGBPixel evalPrewitt(OpBuilder &b, Location loc, PixelLoaderFn loader,
                     Value y, Value x, Value H, Value W, StringRef dir, StringRef boundary){
  Neighborhood3x3 n = loadNeighborhood3x3(b, loc, loader, y, x, H, W, boundary);

  auto calcChannel = [&](Value v00, Value v01, Value v02,
                         Value v10,          Value v12,
                         Value v20, Value v21, Value v22) -> Value {
    Value dTop = b.create<arith::SubFOp>(loc, v02, v00);
    Value dMid = b.create<arith::SubFOp>(loc, v12, v10);
    Value dBot = b.create<arith::SubFOp>(loc, v22, v20);
    Value gx = b.create<arith::AddFOp>(loc, b.create<arith::AddFOp>(loc, dTop, dMid), dBot);

    Value dLeft = b.create<arith::SubFOp>(loc, v20, v00);
    Value dCenter = b.create<arith::SubFOp>(loc, v21, v01);
    Value dRight = b.create<arith::SubFOp>(loc, v22, v02);
    Value gy = b.create<arith::AddFOp>(loc, b.create<arith::AddFOp>(loc, dLeft, dCenter), dRight);

    if (dir == "X" || dir == "HORIZONTAL") return gx;
    if (dir == "Y" || dir == "VERTICAL") return gy;

    Value gx2 = b.create<arith::MulFOp>(loc, gx, gx);
    Value gy2 = b.create<arith::MulFOp>(loc, gy, gy);
    Value sumSq = b.create<arith::AddFOp>(loc, gx2, gy2);
    return b.create<math::SqrtOp>(loc, sumSq);
  };

  Value resR = calcChannel(n.p[0][0].r, n.p[0][1].r, n.p[0][2].r,
                           n.p[1][0].r,              n.p[1][2].r,
                           n.p[2][0].r, n.p[2][1].r, n.p[2][2].r);
  Value resG = calcChannel(n.p[0][0].g, n.p[0][1].g, n.p[0][2].g,
                           n.p[1][0].g,              n.p[1][2].g,
                           n.p[2][0].g, n.p[2][1].g, n.p[2][2].g);
  Value resB = calcChannel(n.p[0][0].b, n.p[0][1].b, n.p[0][2].b,
                           n.p[1][0].b,              n.p[1][2].b,
                           n.p[2][0].b, n.p[2][1].b, n.p[2][2].b);
  return RGBPixel(resR, resG, resB);
}

// Evaluates prewitt from an image buffer
RGBPixel evalPrewitt(OpBuilder &b, Location loc, Value inputMemRef,
                     Value y, Value x, Value H, Value W, StringRef dir, StringRef boundary){
  return evalPrewitt(b, loc,
      [&](OpBuilder &builder, Location l, Value sy, Value sx) {
        return loadRGBPixel(builder, l, inputMemRef, sy, sx);
      },
      y, x, H, W, dir, boundary);
}

// Evaluates sharpen using a pixel loader
RGBPixel evalSharpen(OpBuilder &b, Location loc, PixelLoaderFn loader,
                     Value y, Value x, Value H, Value W, Value strength) {
  Neighborhood3x3 n = loadNeighborhood3x3(b, loc, loader, y, x, H, W, "edge");
  Value c4 = createF32Constant(b, loc, 4.0f);

  auto applySharp = [&](Value cVal, Value tVal, Value bVal, Value lVal, Value rVal) -> Value {
    Value sumOrth = b.create<arith::AddFOp>(loc,
        b.create<arith::AddFOp>(loc, tVal, bVal),
        b.create<arith::AddFOp>(loc, lVal, rVal));
    Value center4 = b.create<arith::MulFOp>(loc, cVal, c4);
    Value diff = b.create<arith::SubFOp>(loc, center4, sumOrth);
    Value boost = b.create<arith::MulFOp>(loc, diff, strength);
    return b.create<arith::AddFOp>(loc, cVal, boost);
  };

  Value sharpR = applySharp(n.p[1][1].r, n.p[0][1].r, n.p[2][1].r, n.p[1][0].r, n.p[1][2].r);
  Value sharpG = applySharp(n.p[1][1].g, n.p[0][1].g, n.p[2][1].g, n.p[1][0].g, n.p[1][2].g);
  Value sharpB = applySharp(n.p[1][1].b, n.p[0][1].b, n.p[2][1].b, n.p[1][0].b, n.p[1][2].b);
  return RGBPixel(sharpR, sharpG, sharpB);
}

// Evaluates sharpen from an image buffer
RGBPixel evalSharpen(OpBuilder &b, Location loc, Value inputMemRef,
                     Value y, Value x, Value H, Value W, Value strength){
  return evalSharpen(b, loc,
      [&](OpBuilder &builder, Location l, Value sy, Value sx) {
        return loadRGBPixel(builder, l, inputMemRef, sy, sx);
      },
      y, x, H, W, strength);
}

// Evaluates laplacian using a pixel loader
RGBPixel evalLaplacian(OpBuilder &b, Location loc, PixelLoaderFn loader,
                       Value y, Value x, Value H, Value W, StringRef boundary){
  Neighborhood3x3 n = loadNeighborhood3x3(b, loc, loader, y, x, H, W, boundary);
  Value c4 = createF32Constant(b, loc, 4.0f);

  auto applyLap = [&](Value cVal, Value tVal, Value bVal, Value lVal, Value rVal) -> Value {
    Value sumOrth = b.create<arith::AddFOp>(loc,
        b.create<arith::AddFOp>(loc, tVal, bVal),
        b.create<arith::AddFOp>(loc, lVal, rVal));
    Value center4 = b.create<arith::MulFOp>(loc, cVal, c4);
    return b.create<arith::SubFOp>(loc, sumOrth, center4);
  };

  Value lapR = applyLap(n.p[1][1].r, n.p[0][1].r, n.p[2][1].r, n.p[1][0].r, n.p[1][2].r);
  Value lapG = applyLap(n.p[1][1].g, n.p[0][1].g, n.p[2][1].g, n.p[1][0].g, n.p[1][2].g);
  Value lapB = applyLap(n.p[1][1].b, n.p[0][1].b, n.p[2][1].b, n.p[1][0].b, n.p[1][2].b);
  return RGBPixel(lapR, lapG, lapB);
}

// Evaluates laplacian from an image buffer
RGBPixel evalLaplacian(OpBuilder &b, Location loc, Value inputMemRef,
                       Value y, Value x, Value H, Value W, StringRef boundary){
  return evalLaplacian(b, loc,
      [&](OpBuilder &builder, Location l, Value sy, Value sx) {
        return loadRGBPixel(builder, l, inputMemRef, sy, sx);
      },
      y, x, H, W, boundary);
}

// Evaluates box blur using a pixel loader
RGBPixel evalBlur(OpBuilder &b, Location loc, PixelLoaderFn loader,
                  Value y, Value x, Value H, Value W, Value kSizeI32, StringRef boundary){
  Value kValIndex = b.create<arith::IndexCastOp>(loc, b.getIndexType(), kSizeI32);
  Value two = b.create<arith::ConstantIndexOp>(loc, 2);
  Value radius = b.create<arith::DivSIOp>(loc, kValIndex, two);

  Value kFloat = b.create<arith::SIToFPOp>(loc, b.getF32Type(), kSizeI32);
  Value kSq = b.create<arith::MulFOp>(loc, kFloat, kFloat);
  Value oneF = createF32Constant(b, loc, 1.0f);
  Value weight = b.create<arith::DivFOp>(loc, oneF, kSq);

  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value zeroF = createF32Constant(b, loc, 0.0f);

  auto yLoop = b.create<scf::ForOp>(loc, zero, kValIndex, one, ValueRange{zeroF, zeroF, zeroF});
  OpBuilder yB = OpBuilder::atBlockBegin(yLoop.getBody());
  Value ky = yLoop.getInductionVar();
  Value dy = yB.create<arith::SubIOp>(loc, ky, radius);

  auto xLoop = yB.create<scf::ForOp>(loc, zero, kValIndex, one, yLoop.getRegionIterArgs());
  OpBuilder xB = OpBuilder::atBlockBegin(xLoop.getBody());
  Value kx = xLoop.getInductionVar();
  Value dx = xB.create<arith::SubIOp>(loc, kx, radius);

  RGBPixel sample = sampleWithBoundary(xB, loc, loader, y, x, H, W, dy, dx, boundary);
  Value accR = xB.create<arith::AddFOp>(loc, xLoop.getRegionIterArgs()[0], sample.r);
  Value accG = xB.create<arith::AddFOp>(loc, xLoop.getRegionIterArgs()[1], sample.g);
  Value accB = xB.create<arith::AddFOp>(loc, xLoop.getRegionIterArgs()[2], sample.b);
  xB.create<scf::YieldOp>(loc, ValueRange{accR, accG, accB});

  yB.create<scf::YieldOp>(loc, xLoop.getResults());

  Value sumR = yLoop.getResult(0);
  Value sumG = yLoop.getResult(1);
  Value sumB = yLoop.getResult(2);

  Value finalR = b.create<arith::MulFOp>(loc, sumR, weight);
  Value finalG = b.create<arith::MulFOp>(loc, sumG, weight);
  Value finalB = b.create<arith::MulFOp>(loc, sumB, weight);
  return RGBPixel(finalR, finalG, finalB);
}

// Evaluates box blur from an image buffer
RGBPixel evalBlur(OpBuilder &b, Location loc, Value inputMemRef,
                  Value y, Value x, Value H, Value W, Value kSizeI32, StringRef boundary) {
  return evalBlur(b, loc,
      [&](OpBuilder &builder, Location l, Value sy, Value sx) {
        return loadRGBPixel(builder, l, inputMemRef, sy, sx);
      },
      y, x, H, W, kSizeI32, boundary);
}

// Evaluates convolution using a pixel loader
RGBPixel evalConvolve(OpBuilder &b, Location loc, PixelLoaderFn loader, Value kernelMemRef,
                      Value y, Value x, Value H, Value W, StringRef boundary) {
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value two = b.create<arith::ConstantIndexOp>(loc, 2);

  Value kRows = b.create<memref::DimOp>(loc, kernelMemRef, zero);
  Value kCols = b.create<memref::DimOp>(loc, kernelMemRef, one);
  Value rH = b.create<arith::DivSIOp>(loc, kRows, two);
  Value rW = b.create<arith::DivSIOp>(loc, kCols, two);

  Value zeroF = createF32Constant(b, loc, 0.0f);

  auto yLoop = b.create<scf::ForOp>(loc, zero, kRows, one, ValueRange{zeroF, zeroF, zeroF});
  OpBuilder yB = OpBuilder::atBlockBegin(yLoop.getBody());
  Value ky = yLoop.getInductionVar();
  Value dy = yB.create<arith::SubIOp>(loc, ky, rH);

  auto xLoop = yB.create<scf::ForOp>(loc, zero, kCols, one, yLoop.getRegionIterArgs());
  OpBuilder xB = OpBuilder::atBlockBegin(xLoop.getBody());
  Value kx = xLoop.getInductionVar();
  Value dx = xB.create<arith::SubIOp>(loc, kx, rW);

  Value weight = xB.create<memref::LoadOp>(loc, kernelMemRef, ValueRange{ky, kx});
  RGBPixel sample = sampleWithBoundary(xB, loc, loader, y, x, H, W, dy, dx, boundary);

  Value weightedR = xB.create<arith::MulFOp>(loc, sample.r, weight);
  Value weightedG = xB.create<arith::MulFOp>(loc, sample.g, weight);
  Value weightedB = xB.create<arith::MulFOp>(loc, sample.b, weight);

  Value accR = xB.create<arith::AddFOp>(loc, xLoop.getRegionIterArgs()[0], weightedR);
  Value accG = xB.create<arith::AddFOp>(loc, xLoop.getRegionIterArgs()[1], weightedG);
  Value accB = xB.create<arith::AddFOp>(loc, xLoop.getRegionIterArgs()[2], weightedB);
  xB.create<scf::YieldOp>(loc, ValueRange{accR, accG, accB});

  yB.create<scf::YieldOp>(loc, xLoop.getResults());

  return RGBPixel(yLoop.getResult(0), yLoop.getResult(1), yLoop.getResult(2));
}

// Evaluates convolution from an image buffer
RGBPixel evalConvolve(OpBuilder &b, Location loc, Value inputMemRef, Value kernelMemRef,
                      Value y, Value x, Value H, Value W, StringRef boundary) {
  return evalConvolve(b, loc,
      [&](OpBuilder &builder, Location l, Value sy, Value sx) {
        return loadRGBPixel(builder, l, inputMemRef, sy, sx);
      },
      kernelMemRef, y, x, H, W, boundary);
}

// Generates normalized gaussian kernel weights
Value createGaussianKernelMemRef(OpBuilder &b, Location loc, Value kValI32, Value sigmaF32) {
  Value kValIndex = ensureIndex(b, loc, kValI32);
  MemRefType kernelType = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, b.getF32Type());
  Value kernelMemRef = b.create<memref::AllocOp>(loc, kernelType, ValueRange{kValIndex, kValIndex});

  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value two = b.create<arith::ConstantIndexOp>(loc, 2);
  Value zeroF = createF32Constant(b, loc, 0.0f);
  Value twoF = createF32Constant(b, loc, 2.0f);

  Value radius = b.create<arith::DivSIOp>(loc, kValIndex, two);
  Value sigmaF = getOrEmitF32(b, loc, sigmaF32);
  Value sigmaSq = b.create<arith::MulFOp>(loc, sigmaF, sigmaF);
  Value twoSigmaSq = b.create<arith::MulFOp>(loc, twoF, sigmaSq);

  auto yLoop = b.create<scf::ForOp>(loc, zero, kValIndex, one, ValueRange{zeroF});
  OpBuilder yB = OpBuilder::atBlockBegin(yLoop.getBody());
  Value ky = yLoop.getInductionVar();
  Value dyIdx = yB.create<arith::SubIOp>(loc, ky, radius);
  Value dyI32 = yB.create<arith::IndexCastOp>(loc, yB.getI32Type(), dyIdx);
  Value dyF32 = yB.create<arith::SIToFPOp>(loc, yB.getF32Type(), dyI32);
  Value dySq = yB.create<arith::MulFOp>(loc, dyF32, dyF32);

  auto xLoop = yB.create<scf::ForOp>(loc, zero, kValIndex, one, yLoop.getRegionIterArgs());
  OpBuilder xB = OpBuilder::atBlockBegin(xLoop.getBody());
  Value kx = xLoop.getInductionVar();
  Value dxIdx = xB.create<arith::SubIOp>(loc, kx, radius);
  Value dxI32 = xB.create<arith::IndexCastOp>(loc, xB.getI32Type(), dxIdx);
  Value dxF32 = xB.create<arith::SIToFPOp>(loc, xB.getF32Type(), dxI32);
  Value dxSq = xB.create<arith::MulFOp>(loc, dxF32, dxF32);

  Value distSq = xB.create<arith::AddFOp>(loc, dySq, dxSq);
  Value negDistSq = xB.create<arith::NegFOp>(loc, distSq);
  Value exponent = xB.create<arith::DivFOp>(loc, negDistSq, twoSigmaSq);
  Value weight = xB.create<math::ExpOp>(loc, exponent);

  xB.create<memref::StoreOp>(loc, weight, kernelMemRef, ValueRange{ky, kx});
  Value currentSum = xLoop.getRegionIterArgs()[0];
  Value nextSum = xB.create<arith::AddFOp>(loc, currentSum, weight);
  xB.create<scf::YieldOp>(loc, ValueRange{nextSum});

  yB.create<scf::YieldOp>(loc, xLoop.getResults());

  Value totalSum = yLoop.getResult(0);

  auto normY = b.create<scf::ForOp>(loc, zero, kValIndex, one);
  OpBuilder nyB = OpBuilder::atBlockBegin(normY.getBody());
  Value nky = normY.getInductionVar();

  auto normX = nyB.create<scf::ForOp>(loc, zero, kValIndex, one);
  OpBuilder nxB = OpBuilder::atBlockBegin(normX.getBody());
  Value nkx = normX.getInductionVar();

  Value rawW = nxB.create<memref::LoadOp>(loc, kernelMemRef, ValueRange{nky, nkx});
  Value normW = nxB.create<arith::DivFOp>(loc, rawW, totalSum);
  nxB.create<memref::StoreOp>(loc, normW, kernelMemRef, ValueRange{nky, nkx});

  return kernelMemRef;
}

// Evaluates median filter using a pixel loader
RGBPixel evalMedianFilter(OpBuilder &b, Location loc, PixelLoaderFn loader,
                          Value y, Value x, Value H, Value W, Value kSizeI32, 
                          StringRef boundary, Value bufR, Value bufG, Value bufB) {
  Value kValIndex = b.create<arith::IndexCastOp>(loc, b.getIndexType(), kSizeI32);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value two = b.create<arith::ConstantIndexOp>(loc, 2);

  Value radius = b.create<arith::DivSIOp>(loc, kValIndex, two);
  Value totalTaps = b.create<arith::MulIOp>(loc, kValIndex, kValIndex);
  Value midTap = b.create<arith::DivSIOp>(loc, totalTaps, two);
  Value sortSteps = b.create<arith::AddIOp>(loc, midTap, one);

  if (!bufR) {
    MemRefType tapBufType = MemRefType::get({ShapedType::kDynamic}, b.getF32Type());
    bufR = b.create<memref::AllocaOp>(loc, tapBufType, ValueRange{totalTaps});
    bufG = b.create<memref::AllocaOp>(loc, tapBufType, ValueRange{totalTaps});
    bufB = b.create<memref::AllocaOp>(loc, tapBufType, ValueRange{totalTaps});
  }

  auto ySample = b.create<scf::ForOp>(loc, zero, kValIndex, one);
  OpBuilder yB = OpBuilder::atBlockBegin(ySample.getBody());
  Value ky = ySample.getInductionVar();
  Value dy = yB.create<arith::SubIOp>(loc, ky, radius);
  Value rowOffset = yB.create<arith::MulIOp>(loc, ky, kValIndex);

  auto xSample = yB.create<scf::ForOp>(loc, zero, kValIndex, one);
  OpBuilder xB = OpBuilder::atBlockBegin(xSample.getBody());
  Value kx = xSample.getInductionVar();
  Value dx = xB.create<arith::SubIOp>(loc, kx, radius);
  Value tapIdx = xB.create<arith::AddIOp>(loc, rowOffset, kx);

  RGBPixel sample = sampleWithBoundary(xB, loc, loader, y, x, H, W, dy, dx, boundary);
  xB.create<memref::StoreOp>(loc, sample.r, bufR, ValueRange{tapIdx});
  xB.create<memref::StoreOp>(loc, sample.g, bufG, ValueRange{tapIdx});
  xB.create<memref::StoreOp>(loc, sample.b, bufB, ValueRange{tapIdx});

  auto sortBuffer = [&](Value buf) -> Value {
    auto outerSort = b.create<scf::ForOp>(loc, zero, sortSteps, one);
    OpBuilder sortB = OpBuilder::atBlockBegin(outerSort.getBody());
    Value i = outerSort.getInductionVar();
    Value iPlus1 = sortB.create<arith::AddIOp>(loc, i, one);
    Value curVal = sortB.create<memref::LoadOp>(loc, buf, ValueRange{i});

    auto innerMin = sortB.create<scf::ForOp>(loc, iPlus1, totalTaps, one, ValueRange{curVal, i});
    OpBuilder minB = OpBuilder::atBlockBegin(innerMin.getBody());
    Value j = innerMin.getInductionVar();
    Value minVal = innerMin.getRegionIterArgs()[0];
    Value minIdx = innerMin.getRegionIterArgs()[1];

    Value jVal = minB.create<memref::LoadOp>(loc, buf, ValueRange{j});
    Value isLess = minB.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, jVal, minVal);
    Value newMinVal = minB.create<arith::SelectOp>(loc, isLess, jVal, minVal);
    Value newMinIdx = minB.create<arith::SelectOp>(loc, isLess, j, minIdx);
    minB.create<scf::YieldOp>(loc, ValueRange{newMinVal, newMinIdx});

    Value foundMin = innerMin.getResult(0);
    Value foundIdx = innerMin.getResult(1);

    sortB.create<memref::StoreOp>(loc, foundMin, buf, ValueRange{i});
    sortB.create<memref::StoreOp>(loc, curVal, buf, ValueRange{foundIdx});

    return b.create<memref::LoadOp>(loc, buf, ValueRange{midTap});
  };

  Value medR = sortBuffer(bufR);
  Value medG = sortBuffer(bufG);
  Value medB = sortBuffer(bufB);
  return RGBPixel(medR, medG, medB);
}

// Evaluates median filter from an image buffer
RGBPixel evalMedianFilter(OpBuilder &b, Location loc, Value inputMemRef,
                          Value y, Value x, Value H, Value W, Value kSizeI32, StringRef boundary,
                          Value bufR, Value bufG, Value bufB) {
  return evalMedianFilter(b, loc,
      [&](OpBuilder &builder, Location l, Value sy, Value sx) {
        return loadRGBPixel(builder, l, inputMemRef, sy, sx);
      },
      y, x, H, W, kSizeI32, boundary, bufR, bufG, bufB);
}

namespace {

// kernel constant operation
struct KernelConstantOpLowering : public OpConversionPattern<KernelConstantOp> {
  using OpConversionPattern<KernelConstantOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(KernelConstantOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    int64_t rows = op.getRows();
    int64_t cols = op.getCols();

    Value cRows = rewriter.create<arith::ConstantIndexOp>(loc, rows);
    Value cCols = rewriter.create<arith::ConstantIndexOp>(loc, cols);
    MemRefType memrefType = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, rewriter.getF32Type());
    Value kMem = rewriter.create<memref::AllocOp>(loc, memrefType, ValueRange{cRows, cCols});

    ArrayAttr vals = op.getValues();
    for (int64_t r = 0; r < rows; ++r) {
      Value rIdx = rewriter.create<arith::ConstantIndexOp>(loc, r);
      for (int64_t c = 0; c < cols; ++c) {
        Value cIdx = rewriter.create<arith::ConstantIndexOp>(loc, c);
        float v = llvm::cast<FloatAttr>(vals[r * cols + c]).getValueAsDouble();
        Value vConst = createF32Constant(rewriter, loc, v);
        rewriter.create<memref::StoreOp>(loc, vConst, kMem, ValueRange{rIdx, cIdx});
      }
    }

    rewriter.replaceOp(op, kMem);
    return success();
  }
};

// blur operation
struct BlurOpLowering : public OpConversionPattern<BlurOp> {
  using OpConversionPattern<BlurOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(BlurOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    Value kValI32 = adaptor.getKernelSize();
    StringRef boundary = op.getBoundary();

    ModuleOp module = op->getParentOfType<ModuleOp>();
    emitValidKernelSizeCheck(rewriter, loc, module, kValI32);

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel p = evalBlur(b, loopLoc, inputMemRef, y, x, height, width, kValI32, boundary);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, p);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// sobel operation
struct SobelOpLowering : public OpConversionPattern<SobelOp> {
  using OpConversionPattern<SobelOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(SobelOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    StringRef boundary = op.getBoundary();
    StringRef dir = op.getDirection();

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel grad = evalSobel(b, loopLoc, inputMemRef, y, x, height, width, dir, boundary);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, grad);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// prewitt operation
struct PrewittOpLowering : public OpConversionPattern<PrewittOp> {
  using OpConversionPattern<PrewittOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(PrewittOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    StringRef boundary = op.getBoundary();
    StringRef dir = op.getDirection();

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel grad = evalPrewitt(b, loopLoc, inputMemRef, y, x, height, width, dir, boundary);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, grad);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// sharpen operation
struct SharpenOpLowering : public OpConversionPattern<SharpenOp> {
  using OpConversionPattern<SharpenOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(SharpenOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    Value strength = getOrEmitF32(rewriter, loc, adaptor.getStrength());

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel p = evalSharpen(b, loopLoc, inputMemRef, y, x, height, width, strength);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, p);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// laplacian operation
struct LaplacianOpLowering : public OpConversionPattern<LaplacianOp> {
  using OpConversionPattern<LaplacianOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LaplacianOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    StringRef boundary = op.getBoundary();

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel p = evalLaplacian(b, loopLoc, inputMemRef, y, x, height, width, boundary);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, p);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// convolve operation
struct ConvolveOpLowering : public OpConversionPattern<ConvolveOp> {
  using OpConversionPattern<ConvolveOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(ConvolveOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value kernelMemRef = adaptor.getKernel();

    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);
    StringRef boundary = op.getBoundary();

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel p = evalConvolve(b, loopLoc, inputMemRef, kernelMemRef, y, x, height, width, boundary);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, p);
    });

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// median filter operation
struct MedianFilterOpLowering : public OpConversionPattern<MedianFilterOp> {
  using OpConversionPattern<MedianFilterOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(MedianFilterOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    Value kValI32 = adaptor.getKernelSize();
    StringRef boundary = op.getBoundary();

    ModuleOp module = op->getParentOfType<ModuleOp>();
    emitValidKernelSizeCheck(rewriter, loc, module, kValI32);

    Value kValIndex = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), kValI32);
    Value totalTaps = rewriter.create<arith::MulIOp>(loc, kValIndex, kValIndex);
    MemRefType tapBufType = MemRefType::get({ShapedType::kDynamic}, rewriter.getF32Type());
    Value bufR = rewriter.create<memref::AllocOp>(loc, tapBufType, ValueRange{totalTaps});
    Value bufG = rewriter.create<memref::AllocOp>(loc, tapBufType, ValueRange{totalTaps});
    Value bufB = rewriter.create<memref::AllocOp>(loc, tapBufType, ValueRange{totalTaps});

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel p = evalMedianFilter(b, loopLoc, inputMemRef, y, x, height, width, kValI32, boundary,
                                    bufR, bufG, bufB);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, p);
    });

    rewriter.create<memref::DeallocOp>(loc, bufR);
    rewriter.create<memref::DeallocOp>(loc, bufG);
    rewriter.create<memref::DeallocOp>(loc, bufB);

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

// gaussian blur operation
struct GaussianBlurOpLowering : public OpConversionPattern<GaussianBlurOp> {
  using OpConversionPattern<GaussianBlurOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(GaussianBlurOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!isa<ImageType>(op.getType()))
      return failure();

    Value inputMemRef = adaptor.getInput();
    Value height, width;
    getImageDimensions(rewriter, loc, inputMemRef, height, width);
    Value outputMemRef = allocateImageBuffer(rewriter, loc, height, width);

    Value kValI32 = adaptor.getKernelSize();
    Value sigmaF32 = adaptor.getSigma();
    StringRef boundary = op.getBoundary();

    ModuleOp module = op->getParentOfType<ModuleOp>();
    emitValidKernelSizeCheck(rewriter, loc, module, kValI32);
    emitPositiveSigmaCheck(rewriter, loc, module, getOrEmitF32(rewriter, loc, sigmaF32));

    Value kernelMemRef = createGaussianKernelMemRef(rewriter, loc, kValI32, sigmaF32);

    createImage2DLoop(rewriter, loc, height, width, [&](OpBuilder &b, Location loopLoc, Value y, Value x) {
      RGBPixel p = evalConvolve(b, loopLoc, inputMemRef, kernelMemRef, y, x, height, width, boundary);
      storeRGBPixel(b, loopLoc, outputMemRef, y, x, p);
    });

    rewriter.create<memref::DeallocOp>(loc, kernelMemRef);

    rewriter.replaceOp(op, outputMemRef);
    return success();
  }
};

}

// Register stencil patterns
void populateSpatialStencilLoweringPatterns(TypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<KernelConstantOpLowering,
               BlurOpLowering,
               SobelOpLowering,
               PrewittOpLowering,
               SharpenOpLowering,
               LaplacianOpLowering,
               ConvolveOpLowering,
               MedianFilterOpLowering,
               GaussianBlurOpLowering>(typeConverter, patterns.getContext());
}

}