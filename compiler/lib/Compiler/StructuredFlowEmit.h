#ifndef PYCIRCUIT_STRUCTURED_FLOW_EMIT_H
#define PYCIRCUIT_STRUCTURED_FLOW_EMIT_H

#include "FinalCppSourceParts.h"
#include "pycircuit/Dialect/GFIR/GFIROps.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace acir::compiler {

// The closed, source-linked structured package used by the flow emitter. The
// definitions retain MLIR's declaration order (children precede parents).
struct StructuredProgram {
  mlir::ModuleOp package;
  gfir::RootOp root;
  llvm::SmallVector<gfir::ModuleOp> definitions;
  unsigned rootIndex = 0;
  // Engaged when the root carries the clocked_fixedpoint_v1 execution
  // profile: the root output that is the committed root state.
  std::optional<unsigned> fixedPoint;
};

// Validate the structured-package envelope and collect the selected module
// closure. This is deliberately independent of routed GFIR and ACIR lowering.
mlir::FailureOr<StructuredProgram>
analyzeStructuredProgram(mlir::ModuleOp package);

// Emit two-state gfsim::flow C++ from handwritten or linked Structured GFIR.
mlir::FailureOr<FinalCppSourceParts>
emitStructuredFlow(mlir::ModuleOp package, const StructuredProgram &program);

} // namespace acir::compiler

#endif // PYCIRCUIT_STRUCTURED_FLOW_EMIT_H
