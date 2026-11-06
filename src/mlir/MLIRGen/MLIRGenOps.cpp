#include "MLIRGen.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/Dialect/ImageFlowOps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::imageflow {

static mlir::Value ensureF32(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value val) {
  if (val && val.getType().isInteger())
    return builder.create<mlir::arith::SIToFPOp>(loc, builder.getF32Type(), val);
  return val;
}

static mlir::Value ensureI32(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value val) {
  if (val && val.getType().isF32())
    return builder.create<mlir::arith::FPToSIOp>(loc, builder.getI32Type(), val);
  return val;
}

static std::string getBoundaryModeStr(MLIRGenImpl &gen, AstNode *arg, SourceLoc loc) {
  if (!arg)
    return "edge";

  if (arg->kind == AST_BOUNDARY) {
    switch (arg->as.boundary.mode) {
    case BOUNDARY_EDGE:
      return "edge";
    case BOUNDARY_ZERO:
      return "zero";
    case BOUNDARY_REFLECT:
      return "reflect";
    default:
      gen.emitError(loc, "Invalid boundary mode; only EDGE, ZERO, and REFLECT are supported.");
      return "edge";
    }
  }

  gen.emitError(loc, "Expected a valid boundary mode.");
  return "edge";
}

static std::string getDirectionStr(MLIRGenImpl &gen, AstNode *arg, SourceLoc loc){
  if(!arg || arg->kind != AST_DIRECTION){
    gen.emitError(loc, "Expected a valid direction constant.");
    return "HORIZONTAL";
  }

  switch(arg->as.direction.direction){
  case DIR_HORIZONTAL:
    return "HORIZONTAL";
  case DIR_VERTICAL:
    return "VERTICAL";
  case DIR_X:
    return "X";
  case DIR_Y:
    return "Y";
  case DIR_BOTH:
    return "BOTH";
  default:
    gen.emitError(loc, "Invalid direction constant.");
    return "HORIZONTAL";
  }
}

mlir::Value generateImageOp(MLIRGenImpl &gen, AstCall &call, SourceLoc loc){
  mlir::OpBuilder &builder = gen.getBuilder();
  auto mlirLoc = gen.getLoc(loc);
  auto imageType = builder.getType<mlir::imageflow::ImageType>();
  auto pixelType = builder.getType<mlir::imageflow::PixelType>();

  // Collect arguments into an indexed vector for O(1) access
  llvm::SmallVector<AstNode *, 6> args;
  for(AstNodeList *curr = call.args; curr; curr = curr->next){
    args.push_back(curr->node);
  }

  switch(call.kind){
  // load and save operations
  case CALL_LOAD: {
    if (args.empty())
      return nullptr;
    mlir::Value pathVal = gen.generateExpression(args[0]);
    if (!pathVal)
      return nullptr;
    return builder.create<mlir::imageflow::LoadOp>(mlirLoc, imageType, pathVal);
  }

  case CALL_SAVE: {
    if(args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if (!img)
      return nullptr;
    mlir::Value pathVal = gen.generateExpression(args[1]);
    if (!pathVal)
      return nullptr;
    builder.create<mlir::imageflow::SaveOp>(mlirLoc, img, pathVal);
    return nullptr;
  }

  // Geometric and  image transform operations
  case CALL_CROP: {
    if (args.size() < 5)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value x = gen.generateExpression(args[1]);
    mlir::Value y = gen.generateExpression(args[2]);
    mlir::Value w = gen.generateExpression(args[3]);
    mlir::Value h = gen.generateExpression(args[4]);
    if (!img || !x || !y || !w || !h)
      return nullptr;
    return builder.create<mlir::imageflow::CropOp>(mlirLoc, imageType, img, x, y, w, h);
  }

  case CALL_REGION: {
    if (args.size() < 5)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value x = gen.generateExpression(args[1]);
    mlir::Value y = gen.generateExpression(args[2]);
    mlir::Value w = gen.generateExpression(args[3]);
    mlir::Value h = gen.generateExpression(args[4]);
    if (!img || !x || !y || !w || !h)
      return nullptr;
    return builder.create<mlir::imageflow::RegionOp>(mlirLoc, imageType, img, x, y, w, h);
  }

  case CALL_RESIZE: {
    if (args.size() < 3)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value w = gen.generateExpression(args[1]);
    mlir::Value h = gen.generateExpression(args[2]);
    if (!img || !w || !h)
      return nullptr;
    return builder.create<mlir::imageflow::ResizeOp>(mlirLoc, imageType, img, w, h);
  }

  case CALL_ROTATE: {
    if (args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value angle = gen.generateExpression(args[1]);
    if (!img || !angle)
      return nullptr;
    return builder.create<mlir::imageflow::RotateOp>(mlirLoc, imageType, img, angle);
  }

  case CALL_FLIP: {
    if (args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if (!img)
      return nullptr;
    std::string dir = getDirectionStr(gen, args[1], loc);
    return builder.create<mlir::imageflow::FlipOp>(mlirLoc, imageType, img, builder.getStringAttr(dir));
  } 

  // Filtering and image enhancement operations
  case CALL_GRAYSCALE:{
    if(args.empty())
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if (!img)
      return nullptr;
    return builder.create<mlir::imageflow::GrayscaleOp>(mlirLoc, imageType, img);
  }

  case CALL_THRESHOLD: {
    if(args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value thresh = gen.generateExpression(args[1]);
    if (!img || !thresh)
      return nullptr;
    return builder.create<mlir::imageflow::ThresholdOp>(mlirLoc, imageType, img, thresh);
  }

  case CALL_BLUR: {
    if(args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value k = gen.generateExpression(args[1]);
    if (!img || !k)
      return nullptr;
    std::string boundary = (args.size() > 2) ? getBoundaryModeStr(gen, args[2], loc) : "edge";
    return builder.create<mlir::imageflow::BlurOp>(mlirLoc, imageType, img, k, builder.getStringAttr(boundary));
  }

  case CALL_GAUSSIAN_BLUR: {
    if(args.size() < 3)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value k = gen.generateExpression(args[1]);
    mlir::Value sigma = ensureF32(builder, mlirLoc, gen.generateExpression(args[2]));
    if(!img || !k || !sigma)
      return nullptr;
    std::string boundary = (args.size() > 3)? getBoundaryModeStr(gen, args[3], loc) : "edge";
    return builder.create<mlir::imageflow::GaussianBlurOp>(mlirLoc, imageType, img, k, sigma, builder.getStringAttr(boundary));
  }

  case CALL_SHARPEN: {
    if(args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value strength = ensureF32(builder, mlirLoc, gen.generateExpression(args[1]));
    if(!img || !strength)
      return nullptr;
    return builder.create<mlir::imageflow::SharpenOp>(mlirLoc, imageType, img, strength);
  }

  case CALL_MEDIAN_FILTER: {
    if(args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value k = gen.generateExpression(args[1]);
    if(!img || !k)
      return nullptr;
    std::string boundary = (args.size() > 2) ? getBoundaryModeStr(gen, args[2], loc) : "edge";
    return builder.create<mlir::imageflow::MedianFilterOp>(mlirLoc, imageType, img, k, 
                                                                builder.getStringAttr(boundary));
  }

  // Edge detection and convolution operations
  case CALL_SOBEL: {
    if(args.empty())
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if(!img)
      return nullptr;
    std::string dir = (args.size() > 1) ? getDirectionStr(gen, args[1], loc) : "BOTH";
    std::string boundary = (args.size() > 2) ? getBoundaryModeStr(gen, args[2], loc) : "edge";
    return builder.create<mlir::imageflow::SobelOp>(mlirLoc, imageType, img, 
                                builder.getStringAttr(dir), builder.getStringAttr(boundary));
  }

  case CALL_PREWITT:{
    if(args.empty())
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if(!img)
      return nullptr;
    std::string dir = (args.size() > 1) ? getDirectionStr(gen, args[1], loc) : "BOTH";
    std::string boundary = (args.size() > 2) ? getBoundaryModeStr(gen, args[2], loc) : "edge";
    return builder.create<mlir::imageflow::PrewittOp>(mlirLoc, imageType, img, 
                                builder.getStringAttr(dir), builder.getStringAttr(boundary));
  }

  case CALL_LAPLACIAN:{
    if(args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value k = gen.generateExpression(args[1]);
    if(!img || !k)
      return nullptr;
    std::string boundary = (args.size() > 2)? getBoundaryModeStr(gen, args[2], loc) : "edge";
    return builder.create<mlir::imageflow::LaplacianOp>(mlirLoc, imageType, img, k, builder.getStringAttr(boundary));
  }

  case CALL_CONVOLVE:{
    if(args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    mlir::Value kernel = gen.generateExpression(args[1]);
    if(!img || !kernel)
      return nullptr;
    std::string boundary = (args.size() > 2)? getBoundaryModeStr(gen, args[2], loc) : "edge";
    return builder.create<mlir::imageflow::ConvolveOp>(mlirLoc, imageType, img, kernel, builder.getStringAttr(boundary));
  }

   // mapping Operations
  case CALL_CLAMP: {
    if(args.size() < 3)
      return nullptr;
    mlir::Value val = gen.generateExpression(args[0]);
    mlir::Value lo = gen.generateExpression(args[1]);
    mlir::Value hi = gen.generateExpression(args[2]);
    if (!val || !lo || !hi)
      return nullptr;
    return builder.create<mlir::imageflow::ClampOp>(mlirLoc, val.getType(), val, lo, hi);
  }

  case CALL_MAP: {
    if (args.size() < 2)
      return nullptr;
    mlir::Value img = gen.generateExpression(args[0]);
    if (!img)
      return nullptr;
    llvm::StringRef fnName = "";
    if (args[1] && args[1]->kind == AST_LVALUE_ID && args[1]->as.lvalue_id.name)
      fnName = args[1]->as.lvalue_id.name;
    return builder.create<mlir::imageflow::MapOp>(mlirLoc, imageType, img, fnName);
  }

  // Pixel Constructors
  case CALL_GRAY: {
    if (args.empty())
      return nullptr;
    mlir::Value val = ensureI32(builder, mlirLoc, gen.generateExpression(args[0]));
    if (!val)
      return nullptr;
    return builder.create<mlir::imageflow::PixelGrayOp>(mlirLoc, pixelType, val);
  }

  case CALL_RGB: {
    if (args.size() < 3)
      return nullptr;
    mlir::Value r = ensureI32(builder, mlirLoc, gen.generateExpression(args[0]));
    mlir::Value g = ensureI32(builder, mlirLoc, gen.generateExpression(args[1]));
    mlir::Value b = ensureI32(builder, mlirLoc, gen.generateExpression(args[2]));
    if (!r || !g || !b)
      return nullptr;
    return builder.create<mlir::imageflow::PixelRGBOp>(mlirLoc, pixelType, r, g, b);
  }

  case CALL_GRAY_F: {
    if (args.empty())
      return nullptr;
    mlir::Value val = ensureF32(builder, mlirLoc, gen.generateExpression(args[0]));
    if (!val)
      return nullptr;
    return builder.create<mlir::imageflow::PixelGrayFOp>(mlirLoc, pixelType, val);
  }

  case CALL_RGB_F: {
    if (args.size() < 3)
      return nullptr;
    mlir::Value r = ensureF32(builder, mlirLoc, gen.generateExpression(args[0]));
    mlir::Value g = ensureF32(builder, mlirLoc, gen.generateExpression(args[1]));
    mlir::Value b = ensureF32(builder, mlirLoc, gen.generateExpression(args[2]));
    if (!r || !g || !b)
      return nullptr;
    return builder.create<mlir::imageflow::PixelRGBFOp>(mlirLoc, pixelType, r, g, b);
  }

  default:
    gen.emitError(loc, "Unsupported ImageFlow built-in operation: " + llvm::Twine(call.name ? call.name : "unknown"));
    return nullptr;
  }
}
}
