#ifndef ACIR_LIB_COMPILER_STRUCTUREDSOURCE_H
#define ACIR_LIB_COMPILER_STRUCTUREDSOURCE_H

#include "SourceUnit.h"

namespace acir::compiler {

// Compile the same captured Python AST and binding plan, but emit Structured
// Source ACIR directly instead of producing and normalizing legacy source ACIR.
mlir::FailureOr<SourceUnitArtifacts> compileStructuredPythonSourceUnit(
    mlir::ModuleOp transport, mlir::DictionaryAttr sourceOwner,
    const SourceHeaderRegistry &headers, ac::detail::EmitError emitError);

} // namespace acir::compiler

#endif // ACIR_LIB_COMPILER_STRUCTUREDSOURCE_H
