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

}