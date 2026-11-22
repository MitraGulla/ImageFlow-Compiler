#ifndef IMAGEFLOW_FUSION_COMMON_H
#define IMAGEFLOW_FUSION_COMMON_H

#include "mlir/Dialect/ImageFlowOps.h"
#include "mlir/Dialect/ImageFlowDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/IRMapping.h"
#include <optional>

namespace imageflow {

using namespace mlir;
using namespace mlir::imageflow;

bool isPointwiseOp(Operation *op);
bool isStencilOp(Operation *op);
bool isImageOp(Operation *op);
bool isImageVal(Value v);

std::optional<int64_t> getConstantIntValue(Value val);
std::optional<double> getConstantFloatValue(Value val);
std::optional<int64_t> getStencilKernelSize(Operation *op);

bool isCheapPointwiseOp(Operation *op);
bool reachesStencil(Block &body, Value arg);
void collectReachedStencils(Block &body, Value arg, llvm::SmallVectorImpl<Operation *> &out);
Value cloneOpAsPixel(OpBuilder &b, Location loc, Operation *op, const IRMapping &map);
Value cloneStencilAsPixelOp(OpBuilder &b, Location loc, Operation *op, Value inputPixel);

void populateFuseOpCleanupPatterns(RewritePatternSet &patterns);
void populatePointwiseFusionPatterns(RewritePatternSet &patterns);
void populateStencilToPointwiseFusionPatterns(RewritePatternSet &patterns);
void populatePointwiseToStencilFusionPatterns(RewritePatternSet &patterns);
void populateStencilCascadeFusionPatterns(RewritePatternSet &patterns);

}

#endif