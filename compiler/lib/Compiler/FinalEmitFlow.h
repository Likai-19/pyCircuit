#ifndef PYCIRCUIT_FINAL_EMIT_FLOW_H
#define PYCIRCUIT_FINAL_EMIT_FLOW_H
#include "FinalCppSourceParts.h"
#include "llvm/ADT/StringRef.h"
namespace acir::compiler {
// Emit the high-level C++ target from one verified routed package. Every
// routed module becomes a gfsim::flow::SimModule and one Work/Xfer step is
// one clock cycle over two-state values. The input must already have passed
// routed verification; a saved anchor supplies it through loadVerifiedAnchor.
mlir::FailureOr<FinalCppSourceParts>
emitFlowSourceParts(mlir::ModuleOp routed, ac::HardwareAnalysis &analysis);

// Shared two-state runtime text, also consumed by the Structured GFIR emitter.
llvm::StringRef flowSupportText();
llvm::StringRef flowSimulationMainText();
} // namespace acir::compiler
#endif
