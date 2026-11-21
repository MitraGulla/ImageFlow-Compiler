#include "ImageFlowOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

namespace mlir {
namespace imageflow {

static LogicalResult verifyArithmeticOp(Operation *op, Type lhs, Type rhs, Type res) {
  bool lhsIsImg = llvm::isa<ImageType>(lhs);
  bool rhsIsImg = llvm::isa<ImageType>(rhs);
  bool lhsIsPx  = llvm::isa<PixelType>(lhs);
  bool rhsIsPx  = llvm::isa<PixelType>(rhs);

  // At least one operand must be a domain type - Image, Pixel
  // Pure scalar arithmetic belongs to standard arith dialect
  if (!lhsIsImg && !rhsIsImg && !lhsIsPx && !rhsIsPx)
    return op->emitOpError("at least one operand must be !imageflow.image or !imageflow.pixel");

  // Cannot mix Image and Pixel directly in arithmetic operations
  if ((lhsIsImg && rhsIsPx) || (lhsIsPx && rhsIsImg))
    return op->emitOpError("cannot mix !imageflow.image and !imageflow.pixel in arithmetic operation");

  // Check scalar compatibility when one operand is a scalar
  auto checkScalar = [](Type t) -> bool {
    return t.isInteger(32) || t.isF32();
  };

  if (!lhsIsImg && !lhsIsPx && !checkScalar(lhs))
    return op->emitOpError("scalar operand must be i32 or f32");
  if (!rhsIsImg && !rhsIsPx && !checkScalar(rhs))
    return op->emitOpError("scalar operand must be i32 or f32");

  // Result type check: If Image is present on either side then result must be Image
  // else result must be Pixel
  if (lhsIsImg || rhsIsImg) {
    if (!llvm::isa<ImageType>(res))
      return op->emitOpError("result type must be !imageflow.image");
  } else {
    if (!llvm::isa<PixelType>(res))
      return op->emitOpError("result type must be !imageflow.pixel");
  }

  return success();
}

static LogicalResult verifyBitwiseOp(Operation *op, Type lhs, Type rhs, Type res) {
  bool lhsIsImg = llvm::isa<ImageType>(lhs);
  bool rhsIsImg = llvm::isa<ImageType>(rhs);
  bool lhsIsPx  = llvm::isa<PixelType>(lhs);
  bool rhsIsPx  = llvm::isa<PixelType>(rhs);
  bool lhsIsI32 = lhs.isInteger(32);
  bool rhsIsI32 = rhs.isInteger(32);

  // At least one operand must be a domain type - Image, Pixel
  if (!lhsIsImg && !rhsIsImg && !lhsIsPx && !rhsIsPx)
    return op->emitOpError("at least one operand must be !imageflow.image or !imageflow.pixel");

  // Float operands are not allowed in bitwise operations
  if (lhs.isF32() || rhs.isF32())
    return op->emitOpError("bitwise operations do not support Float operands");

  if (!lhsIsImg && !lhsIsPx && !lhsIsI32)
    return op->emitOpError("scalar operand must be i32");
  if (!rhsIsImg && !rhsIsPx && !rhsIsI32)
    return op->emitOpError("scalar operand must be i32");

  // Valid combinations: Image-Image, Image-Pixel, Image-Int, Pixel-Pixel, Pixel-Int
  bool validPair = (lhsIsImg && (rhsIsImg || rhsIsPx || rhsIsI32)) ||
                   (rhsIsImg && (lhsIsImg || lhsIsPx || lhsIsI32)) ||
                   (lhsIsPx  && (rhsIsPx  || rhsIsI32)) ||
                   (rhsIsPx  && (lhsIsPx  || lhsIsI32));
  if (!validPair)
    return op->emitOpError("invalid operand combination for domain bitwise operation");

  // Result type check: If Image is present on either side then result must be Image
  // else result must be Pixel
  if (lhsIsImg || rhsIsImg) {
    if (!llvm::isa<ImageType>(res))
      return op->emitOpError("result type must be !imageflow.image");
  } else {
    if (!llvm::isa<PixelType>(res))
      return op->emitOpError("result type must be !imageflow.pixel");
  }

  return success();
}

LogicalResult AddOp::verify() {
  return verifyArithmeticOp(*this, getLhs().getType(), getRhs().getType(), getResult().getType());
}

LogicalResult SubOp::verify() {
  return verifyArithmeticOp(*this, getLhs().getType(), getRhs().getType(), getResult().getType());
}

LogicalResult MulOp::verify() {
  return verifyArithmeticOp(*this, getLhs().getType(), getRhs().getType(), getResult().getType());
}

LogicalResult DivOp::verify() {
  return verifyArithmeticOp(*this, getLhs().getType(), getRhs().getType(), getResult().getType());
}

LogicalResult AndOp::verify() {
  return verifyBitwiseOp(*this, getLhs().getType(), getRhs().getType(), getResult().getType());
}

LogicalResult OrOp::verify() {
  return verifyBitwiseOp(*this, getLhs().getType(), getRhs().getType(), getResult().getType());
}

LogicalResult XOrOp::verify() {
  return verifyBitwiseOp(*this, getLhs().getType(), getRhs().getType(), getResult().getType());
}

LogicalResult FuseOp::verify() {
  if (getBody().empty())
    return emitOpError("fuse body cannot be empty");
  Block &bodyBlock = getBody().front();
  for (Operation &op : bodyBlock.without_terminator()) {
    if (isa<SobelOp, PrewittOp, SharpenOp, LaplacianOp, BlurOp, GaussianBlurOp, ConvolveOp, MedianFilterOp>(&op)) {
      llvm::SmallVector<Value, 4> worklist = {op.getOperand(0)};
      llvm::DenseSet<Value> visited;
      while (!worklist.empty()) {
        Value curr = worklist.pop_back_val();
        if (!visited.insert(curr).second) continue;
        if (auto bArg = dyn_cast<BlockArgument>(curr)) {
          if (bArg.getOwner() != &bodyBlock)
            return emitOpError("stencil consumes block argument from outer block");
          continue;
        }
        Operation *defOp = curr.getDefiningOp();
        if (!defOp || defOp->getBlock() != &bodyBlock)
          continue;
        if (isa<MapOp>(defOp))
          return emitOpError("stencil cannot consume output of map inside fuse");
        if (isa<SobelOp, PrewittOp, SharpenOp, LaplacianOp, BlurOp, GaussianBlurOp, ConvolveOp, MedianFilterOp>(defOp))
          return emitOpError("stencil cannot consume output of another stencil inside fuse");
        if (!isa<AddOp, SubOp, MulOp, DivOp, ClampOp, ThresholdOp, GrayscaleOp, AndOp, OrOp, XOrOp,
                 PixelRGBOp, PixelGrayOp, PixelRGBFOp, PixelGrayFOp>(defOp)) {
          return emitOpError("stencil consumes unsupported in-block operation inside fuse");
        }
        for (Value operand : defOp->getOperands()) {
          worklist.push_back(operand);
        }
      }
    }
  }
  return success();
}

}
}

#define GET_OP_CLASSES
#include "ImageFlowOps.cpp.inc"
