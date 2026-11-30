#include "SourceUnit.h"
#include "StructuredSource.h"

#include "PythonImportRecords.h"
#include "SourceRuleWrites.h"
#include "SourceMemoryBindings.h"
#include "pycircuit/Transforms/Passes.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace acir::compiler {
namespace {

struct SourceImportCapture {
  unsigned count = 0;
  std::optional<std::string> text;
};

class SourceImportInstrumentation final : public PassInstrumentation {
public:
  SourceImportInstrumentation(Pass *simplify, Operation *body,
                              SourceImportCapture &capture)
      : simplify(simplify), body(body), capture(capture) {}

  void runBeforePass(Pass *pass, Operation *operation) override {
    if (pass != simplify || operation != body)
      return;
    if (++capture.count != 1)
      return;
    capture.text.emplace();
    llvm::raw_string_ostream stream(*capture.text);
    operation->print(stream, OpPrintingFlags().enableDebugInfo());
    stream << '\n';
  }

private:
  Pass *simplify;
  Operation *body;
  SourceImportCapture &capture;
};

LogicalResult verifyStructuredSourceUnit(ModuleOp unit, bool interface,
                                         ac::detail::EmitError emitError) {
  auto kind = unit->getAttrOfType<StringAttr>("sac.unit_kind");
  auto stage = unit->getAttrOfType<StringAttr>("sac.stage");
  StringRef expected = interface ? "interface" : "implementation";
  if (!kind || kind.getValue() != expected || !stage ||
      stage.getValue() != "source" ||
      !unit->getAttrOfType<ArrayAttr>("sac.exports") ||
      !unit->getAttrOfType<ArrayAttr>("sac.imports"))
    return emitError() << "SAC unit requires a source stage, " << expected
                       << " kind, exports and imports";

  for (Operation &operation : unit.getBody()->getOperations()) {
    StringRef name = operation.getName().getStringRef();
    bool allowed = name == "ac.struct" || name == "ac.enum" ||
                   name == "ac.type_alias";
    allowed |= interface ? name == "sac.module.import"
                         : name == "sac.module" || name == "ac.constant" ||
                               name == "func.func";
    if (!allowed)
      return operation.emitError() << "operation is outside the SAC " << expected
                                   << " unit's closed top-level set";
  }

  static constexpr StringRef forbidden[] = {
      "ac.state",          "ac.state.read",   "ac.state.write",
      "ac.method",         "ac.method.call",  "ac.transaction",
      "ac.branch",         "ac.formal.write", "ac.expect",
      "ac.observe",        "ac.instance",     "ac.collection",
      "ac.rule",           "ac.system"};
  LogicalResult result = success();
  unit->walk([&](Operation *operation) {
    StringRef name = operation->getName().getStringRef();
    if (llvm::is_contained(forbidden, name) ||
        name.starts_with("ac.value.") || name.starts_with("ac.math.") ||
        name.starts_with("ac.source.")) {
      operation->emitError() << "legacy source/routed operation is forbidden in "
                                "a SAC unit";
      result = failure();
    }
  });
  return result;
}

OwningOpRef<ModuleOp> extractStructuredSourceInterface(ModuleOp body) {
  OwningOpRef<ModuleOp> interface(cast<ModuleOp>(body->clone()));
  (*interface)->setAttr("sac.unit_kind",
                        StringAttr::get(body.getContext(), "interface"));
  interface->getBody()->getOperations().clear();
  OpBuilder builder(body.getContext());
  builder.setInsertionPointToEnd(interface->getBody());
  for (Operation &operation : body.getBody()->getOperations()) {
    StringRef name = operation.getName().getStringRef();
    if (name == "ac.struct" || name == "ac.enum" || name == "ac.type_alias") {
      builder.insert(operation.clone());
      continue;
    }
    if (name != "sac.module")
      continue;
    bool clocked = false;
    operation.walk([&](Operation *nested) {
      StringRef nestedName = nested->getName().getStringRef();
      clocked |= nestedName == "sac.state" || nestedName == "sac.queue" ||
                 nestedName == "sac.memory" || nestedName == "sac.rule" ||
                 nestedName == "sac.method";
    });
    SmallVector<Attribute> methods;
    Region &region = operation.getRegion(0);
    if (!region.empty())
      for (Operation &nested : region.front()) {
        if (nested.getName().getStringRef() != "sac.method")
          continue;
        auto methodType = nested.getAttrOfType<TypeAttr>("function_type");
        auto methodName = nested.getAttrOfType<StringAttr>("sym_name");
        if (!methodType || !methodName)
          continue;
        auto argumentNames = nested.getAttrOfType<ArrayAttr>("argument_names");
        if (!argumentNames)
          argumentNames = builder.getArrayAttr({});
        methods.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("name", methodName),
             builder.getNamedAttr("type", methodType),
             builder.getNamedAttr("argument_names", argumentNames),
             builder.getNamedAttr(
                 "guard", builder.getBoolAttr(nested.getNumRegions() > 1 &&
                                              !nested.getRegion(1).empty()))}));
      }
    OperationState state(operation.getLoc(), "sac.module.import");
    state.addAttributes(
        {builder.getNamedAttr("sym_name",
                              operation.getAttrOfType<StringAttr>("sym_name")),
         builder.getNamedAttr(
             "function_type", operation.getAttrOfType<TypeAttr>("function_type")),
         builder.getNamedAttr(
             "input_names", operation.getAttrOfType<ArrayAttr>("input_names")),
         builder.getNamedAttr(
             "output_names", operation.getAttrOfType<ArrayAttr>("output_names")),
         builder.getNamedAttr("kind",
                              builder.getStringAttr(clocked ? "clocked" : "pure")),
         builder.getNamedAttr("methods", builder.getArrayAttr(methods))});
    builder.create(state);
  }
  return interface;
}

} // namespace

FailureOr<SourceUnitArtifacts>
compilePythonSourceUnit(ModuleOp transport, DictionaryAttr sourceOwner,
                        const SourceHeaderRegistry &headers,
                        ac::detail::EmitError emitError,
                        bool retainSourceImport) {
  if (failed(ac::detail::verifySourceOwner(sourceOwner, emitError)))
    return failure();
  OwningOpRef<ModuleOp> body(cast<ModuleOp>(transport->clone()));
  // Capture state outlives both the run and the manager's instrumentation.
  SourceImportCapture capture;
  PassManager lowering(transport.getContext());
  lowering.addPass(detail::createAnalyzeRuleWritesPass());
  lowering.addPass(detail::createInferSourceBindingsPass(sourceOwner, headers));
  lowering.addPass(detail::createLowerPythonSourcePass(sourceOwner, headers));
  lowering.addPass(acir::createNormalizeSourceControlFlowPass());
  lowering.addPass(acir::createAnalyzeSourceMethodSummariesPass());
  if (failed(lowering.run(*body)))
    return failure();
  bool transactions = false;
  body->walk([&](Operation *operation) {
    if (isa<ac::SourceStateOp, ac::SourceStateReadOp, ac::SourceStateWriteOp,
            ac::SourceMethodOp, ac::SourceMethodCallOp,
            ac::SourceTransactionOp>(operation))
      transactions = true;
    if (auto imported = dyn_cast<ac::ModuleImportOp>(operation))
      transactions |= imported.getSemanticKind() == "transactions";
  });
  if (transactions && retainSourceImport)
    return emitError()
           << "source-import diagnostic requires lowered hardware; "
              "source transaction effects are retained until link";
  if (!transactions) {
    PassManager hardware(transport.getContext());
    auto simplify = acir::createSimplifyRecordWiresPass();
    if (retainSourceImport)
      hardware.addInstrumentation(std::make_unique<SourceImportInstrumentation>(
          simplify.get(), body->getOperation(), capture));
    hardware.addPass(std::move(simplify));
    if (failed(hardware.run(*body)))
      return failure();
  }
  if (retainSourceImport && (capture.count != 1 || !capture.text))
    return emitError() << "source-import diagnostic boundary was not captured "
                          "exactly once";
  OwningOpRef<ModuleOp> interface(cast<ModuleOp>(body->clone()));
  PassManager pipeline(transport.getContext());
  pipeline.addPass(acir::createExtractSourceInterfacePass());
  if (failed(pipeline.run(*interface)) ||
      failed(headers.verifyBodySnapshots(*body, *interface, emitError)))
    return failure();
  return SourceUnitArtifacts{std::move(body), std::move(interface),
                             std::move(capture.text)};
}

FailureOr<SourceUnitArtifacts> compileStructuredPythonSourceUnit(
    ModuleOp transport, DictionaryAttr sourceOwner,
    const SourceHeaderRegistry &headers, ac::detail::EmitError emitError) {
  if (failed(ac::detail::verifySourceOwner(sourceOwner, emitError)))
    return failure();
  OwningOpRef<ModuleOp> body(cast<ModuleOp>(transport->clone()));
  // SourceMemoryBindingsAnalysis reads this marker when it constructs the same
  // Importer used by the legacy pipeline.  It is consumed by LowerPythonSource
  // and never appears in either published SAC artifact.
  (*body)->setAttr("sac.request", UnitAttr::get(transport.getContext()));
  PassManager lowering(transport.getContext());
  lowering.addPass(detail::createAnalyzeRuleWritesPass());
  lowering.addPass(detail::createInferSourceBindingsPass(sourceOwner, headers));
  lowering.addPass(detail::createLowerPythonSourcePass(sourceOwner, headers));
  if (failed(lowering.run(*body)) ||
      failed(verifyStructuredSourceUnit(*body, /*interface=*/false, emitError)))
    return failure();
  OwningOpRef<ModuleOp> interface = extractStructuredSourceInterface(*body);
  if (failed(verify(*interface)) ||
      failed(verifyStructuredSourceUnit(*interface, /*interface=*/true,
                                        emitError)))
    return failure();
  return SourceUnitArtifacts{std::move(body), std::move(interface),
                             std::nullopt};
}

} // namespace acir::compiler
