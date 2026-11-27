#ifndef ACIR_LIB_COMPILER_FLOWEMITCONTEXT_H
#define ACIR_LIB_COMPILER_FLOWEMITCONTEXT_H

#include "FinalCppNames.h"
#include "HardwareEmitCommon.h"
#include "pycircuit/Dialect/ACIR/ACIROps.h"
#include "pycircuit/Dialect/GFIR/GFIROps.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace acir::compiler {

// Pure routed operations: they only compute values, so they may appear
// anywhere, including inside a Rule body or a state initializer.
bool isFlowValueOperation(mlir::Operation *op);

// One routed logical state, held as module-private Q with the candidate,
// intent, reset and initializer that Work() evaluates for Xfer().
struct FlowState {
  mlir::Operation *op; // gfir.state; ODS accessors are non-const
  std::string member; // pyc_state_<instance name>
  std::string type;
};

// One ordinary child module a definition owns and drives in its Work().
struct FlowChild {
  mlir::Operation *op;     // ac.instance
  mlir::Operation *callee; // ac.module
  std::string member; // pyc_instance_<instance name>
  std::string type;
  int64_t clockInput = -1;          // callee input ordinal of its clock
  uint64_t observationBase = 0;     // descriptor base of this child's subtree
};

// One routed FIFO whose committed queue is owned by this definition.
struct FlowQueue {
  mlir::Operation *op; // ac.instance
  std::string name, member, payload;
  uint64_t depth;
  bool downstreamPop;
};

// Facts of one routed definition that the flow target has admitted.
struct FlowDefinition {
  mlir::Operation *op; // ac.module
  std::string type; // qualified C++ class
  // Block arguments in signature order; the clock argument has no member.
  std::vector<std::string> inputMembers, inputTypes;
  std::vector<std::string> outputMembers, outputTypes; // yield results
  std::vector<FlowState> states;
  std::vector<FlowChild> children;
  std::vector<FlowQueue> queues;
  int64_t clockInput = -1, resetInput = -1; // ac.domain_inputs ordinals
};

// Emission context of the high-level `flow` target over one routed package.
class FlowEmitContext {
public:
  FlowEmitContext(mlir::ModuleOp routed, ac::HardwareAnalysis &analysis);

  // Admits the root's definition closure: it rejects what a two-state,
  // single-clock, cycle-level model cannot execute and caches per-definition
  // facts. Observation descriptors come from the plan shared with the
  // hardware emitter, so both targets publish events in the same order.
  mlir::LogicalResult prepare();

  const EmitNames &names(ac::ModuleOp definition) const {
    return names_.find(definition)->second;
  }
  const FlowDefinition &definition(ac::ModuleOp definition) const {
    return *definitions_.find(definition)->second;
  }
  // The root's definition closure, dependencies before their owners.
  llvm::ArrayRef<ac::ModuleOp> closure() const { return closure_; }
  const EmitNames &rootNames() const { return names(root); }
  const FlowDefinition &rootDefinition() const { return definition(root); }

  // Unsigned value of one canonical decimal string, in a 128-bit APInt.
  mlir::FailureOr<llvm::APInt> number(llvm::StringRef decimal,
                                      mlir::Operation *site) const;
  // Closed integer value of one static expression.
  mlir::FailureOr<llvm::APInt> integer(ac::StaticExprAttr expression,
                                       mlir::Operation *site) const;
  // The same value when it is a nonnegative integer that fits 64 bits.
  mlir::FailureOr<uint64_t> unsignedInteger(ac::StaticExprAttr expression,
                                            mlir::Operation *site) const;
  // Width of one Bits type; the flow target admits only concrete widths.
  mlir::FailureOr<std::string> width(mlir::Type bits,
                                     mlir::Operation *site) const;
  // Extents of one Table type, outermost axis first.
  mlir::FailureOr<llvm::SmallVector<uint64_t>>
  extents(ac::TableType table, mlir::Operation *site) const;
  // Resolved flow C++ spelling of one hardware value type.
  mlir::FailureOr<std::string> type(mlir::Type type,
                                    mlir::Operation *site) const;
  // C++ expression of one known Bits value of the given decimal width.
  mlir::FailureOr<std::string> bitsLiteral(llvm::StringRef width,
                                           const llvm::APInt &value,
                                           mlir::Operation *site) const;
  // `::<package>::<path>::<Name>` of one nominal declaration symbol.
  mlir::FailureOr<std::string> qualifiedName(mlir::StringRef symbol,
                                             mlir::Operation *site) const;

  mlir::ModuleOp package;
  ac::HardwareAnalysis &analysis;
  // Never prepared: it only hosts the observation plan, which is shared with
  // the hardware emitters and does not depend on final-stage verification.
  HardwareEmitContext hardware;
  ac::ModuleOp root;
  // Present only when the fixed-point root's state result is its committed Q.
  const FlowState *committedState = nullptr;
  std::optional<ObservationEmissionPlan> observations;

private:
  mlir::LogicalResult admit(ac::ModuleOp definition);
  mlir::LogicalResult admitOperation(mlir::Operation *op);
  mlir::LogicalResult admitQueue(ac::InstanceOp queue, FlowDefinition &facts,
                                 mlir::Block &block);
  mlir::LogicalResult collect(ac::ModuleOp definition,
                              llvm::SetVector<ac::ModuleOp> &visited,
                              llvm::SetVector<ac::ModuleOp> &active);

  llvm::DenseMap<mlir::Operation *, EmitNames> names_;
  llvm::DenseMap<mlir::Operation *, std::unique_ptr<FlowDefinition>>
      definitions_;
  llvm::SmallVector<ac::ModuleOp> closure_;
};

// One routed definition as a complete gfsim::flow module class.
mlir::LogicalResult emitHardwareFlowDefinition(FlowEmitContext &context,
                                               ac::ModuleOp definition,
                                               llvm::raw_ostream &out);

} // namespace acir::compiler

#endif // ACIR_LIB_COMPILER_FLOWEMITCONTEXT_H
