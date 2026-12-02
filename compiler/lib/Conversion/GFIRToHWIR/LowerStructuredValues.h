#ifndef PYCIRCUIT_CONVERSION_LOWERSTRUCTUREDVALUES_H
#define PYCIRCUIT_CONVERSION_LOWERSTRUCTUREDVALUES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir {
class IRMapping;
class OpBuilder;
} // namespace mlir

namespace acir::detail {

mlir::LogicalResult lowerStructuredValueOperation(
    mlir::Operation &operation, mlir::OpBuilder &builder,
    mlir::IRMapping &mapping, mlir::ModuleOp source, mlir::ModuleOp target);

} // namespace acir::detail

#endif // PYCIRCUIT_CONVERSION_LOWERSTRUCTUREDVALUES_H
