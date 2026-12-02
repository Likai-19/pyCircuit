#include "pycircuit/Conversion/GFIRToHWIR.h"

#include "Dialect/ACIR/ACIRSourceContracts.h"
#include "LowerStructuredValues.h"
#include "pycircuit/Dialect/ACIR/ACIRDialect.h"
#include "pycircuit/Dialect/ACIR/ACIROps.h"
#include "pycircuit/Dialect/ACIR/HWIRPackageValidation.h"
#include "pycircuit/Dialect/GFIR/GFIRDialect.h"
#include "pycircuit/Dialect/GFIR/GFIROps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace acir {
namespace {

constexpr StringLiteral fixedPointProfile = "clocked_fixedpoint_v1";
constexpr StringLiteral storageSymbol = "pycircuit.__builtins__.dffe";

ArrayAttr emptyArray(Builder &builder) { return builder.getArrayAttr({}); }

DictionaryAttr instanceOccurrence(Builder &builder, gfir::ModuleOp module,
                                  unsigned index) {
  auto pathElement = builder.getDictionaryAttr({
      builder.getNamedAttr("kind", builder.getStringAttr("index")),
      builder.getNamedAttr("value", builder.getI64IntegerAttr(index))});
  auto site = builder.getDictionaryAttr({
      builder.getNamedAttr("definition", FlatSymbolRefAttr::get(module.getSymNameAttr())),
      builder.getNamedAttr("ast_path", builder.getArrayAttr({pathElement}))});
  return builder.getDictionaryAttr({
      builder.getNamedAttr("site", site),
      builder.getNamedAttr("expansion", emptyArray(builder))});
}

Operation *createInstance(OpBuilder &builder, Operation *source,
                          DictionaryAttr occurrence, StringAttr name,
                          FlatSymbolRefAttr callee, ValueRange inputs,
                          TypeRange outputs, ArrayAttr typeArguments) {
  OperationState instance(source->getLoc(), ac::InstanceOp::getOperationName());
  instance.addOperands(inputs);
  instance.addTypes(outputs);
  instance.addAttribute("instance_name", name);
  instance.addAttribute("callee", callee);
  instance.addAttribute("parameters", emptyArray(builder));
  instance.addAttribute("type_arguments", typeArguments);
  instance.addAttribute("occurrence", occurrence);
  return builder.create(instance);
}

void addStorageImport(OpBuilder &builder, Location loc, Type bit) {
  auto name = builder.getStringAttr(storageSymbol);
  auto formal = ac::TypeParamType::get(builder.getContext(),
                                      FlatSymbolRefAttr::get(name),
                                      builder.getStringAttr("T"));
  auto owner = builder.getDictionaryAttr({
      builder.getNamedAttr("package", builder.getStringAttr("pycircuit")),
      builder.getNamedAttr("path", builder.getStringAttr("__builtins__.py"))});
  auto output = builder.getDictionaryAttr({
      builder.getNamedAttr("port", builder.getI64IntegerAttr(0)),
      builder.getNamedAttr("path", emptyArray(builder))});
  auto dependency = builder.getDictionaryAttr({
      builder.getNamedAttr("output", output),
      builder.getNamedAttr("inputs", emptyArray(builder))});
  OperationState import(loc, ac::ModuleImportOp::getOperationName());
  import.addAttribute("sym_name", name);
  import.addAttribute("source_owner", owner);
  import.addAttribute("semantic_kind", builder.getStringAttr("hardware"));
  import.addAttribute("primitive_kind", builder.getStringAttr("dffe"));
  import.addAttribute("function_type", TypeAttr::get(builder.getFunctionType(
                                          {bit, bit, bit, formal, formal}, {formal})));
  import.addAttribute("input_names", builder.getStrArrayAttr({"clk", "rst", "en", "d", "init"}));
  import.addAttribute("output_names", builder.getStrArrayAttr({"q"}));
  import.addAttribute("type_parameters", builder.getStrArrayAttr({"T"}));
  import.addAttribute("parameters", emptyArray(builder));
  import.addAttribute("dependency_summary", builder.getArrayAttr({dependency}));
  builder.create(import);
}

struct StateCell {
  Operation *storage;
  Value candidate;

  Value committed() const { return storage->getResult(0); }
};

// A structured graph can reference both Rule results and later graph wires.
// Build module-local SSA only after each ordinary input is available. State Q
// is available before its DFFE inputs, so feedback through state cuts cycles.
class ModuleLowering {
public:
  ModuleLowering(mlir::ModuleOp source, mlir::ModuleOp target,
                 OpBuilder &builder, gfir::ModuleOp module, Type bit,
                 std::pair<StringAttr, StringAttr> domainPorts)
      : source(source), target(target), builder(builder), module(module),
        bit(bit), domainPorts(domainPorts) {}

  LogicalResult run();

private:
  bool isReady(Operation &op) const;
  LogicalResult lowerGraphOp(Operation &op);
  LogicalResult lowerRule(gfir::RuleOp rule);

  mlir::ModuleOp source;
  mlir::ModuleOp target;
  OpBuilder &builder;
  gfir::ModuleOp module;
  Type bit;
  std::pair<StringAttr, StringAttr> domainPorts;
  IRMapping wires;
  Value clock;
  Value reset;
  DenseMap<Value, StateCell> cells;
  DenseMap<Operation *, unsigned> occurrenceOrdinals;
  DenseSet<Operation *> calledInstances;
  DenseMap<StringAttr, SmallVector<Value>> ruleResults;
};

bool ModuleLowering::isReady(Operation &op) const {
  if (auto result = dyn_cast<gfir::ResultOp>(op))
    return ruleResults.contains(result.getRuleAttr().getAttr());
  if (auto call = dyn_cast<gfir::CallOp>(op))
    return llvm::all_of(call.getInputs(), [&](Value input) { return wires.contains(input); });
  if (auto rule = dyn_cast<gfir::RuleOp>(op)) {
    auto arguments = rule.getBody().front().getArguments();
    for (auto [argument, capture] : llvm::zip(arguments, rule.getCaptures()))
      if (!argument.use_empty() && !wires.contains(capture) &&
          !cells.contains(capture))
        return false;
    return true;
  }
  return llvm::all_of(op.getOperands(), [&](Value operand) {
    return wires.contains(operand) || cells.contains(operand);
  });
}

LogicalResult ModuleLowering::lowerRule(gfir::RuleOp rule) {
  IRMapping values;
  DenseMap<Value, StateCell *> captured;
  DenseMap<StateCell *, Value> updates;
  auto &body = rule.getBody().front();
  for (auto [argument, capture] : llvm::zip(body.getArguments(), rule.getCaptures())) {
    // The structured linker can retain a receiver handle as an unused capture.
    // Only the Rule's used arguments need a physical wire or state identity.
    if (argument.use_empty())
      continue;
    if (auto state = cells.find(capture); state != cells.end())
      captured.try_emplace(argument, &state->second);
    else
      values.map(argument, wires.lookup(capture));
  }
  for (Operation &op : body.without_terminator()) {
    if (auto read = dyn_cast<gfir::ReadOp>(op)) {
      auto *state = captured.lookup(read.getState());
      if (!state || (read.getFieldsAttr() && !read.getFieldsAttr().empty()) ||
          !read.getIndices().empty())
        return read.emitOpError("expected a whole captured state read");
      auto candidate = updates.lookup(state);
      values.map(read.getValue(), candidate ? candidate : state->committed());
      continue;
    }
    if (auto write = dyn_cast<gfir::WriteOp>(op)) {
      auto *state = captured.lookup(write.getState());
      if (!state || (write.getFieldsAttr() && !write.getFieldsAttr().empty()) ||
          !write.getIndices().empty())
        return write.emitOpError("expected a whole captured state write");
      auto value = values.lookupOrNull(write.getValue());
      if (!value)
        return write.emitOpError("state update does not have a hardware value");
      updates[state] = value;
      continue;
    }
    if (failed(detail::lowerStructuredValueOperation(op, builder, values, source, target)))
      return failure();
  }
  SmallVector<Value> results;
  auto yield = cast<gfir::YieldOp>(body.getTerminator());
  for (Value value : yield.getValues()) {
    auto result = values.lookupOrNull(value);
    if (!result)
      return yield.emitOpError("Rule result does not have a hardware value");
    results.push_back(result);
  }
  if (!ruleResults.try_emplace(rule.getSymNameAttr(), std::move(results)).second)
    return rule.emitOpError("duplicate Rule name");
  for (auto [state, update] : updates) {
    if (state->candidate)
      return rule.emitOpError("multiple Rules write the same state cell");
    state->candidate = update;
  }
  return success();
}

LogicalResult ModuleLowering::lowerGraphOp(Operation &op) {
  if (auto read = dyn_cast<gfir::ReadOp>(op)) {
    auto state = cells.find(read.getState());
    if (state == cells.end() || (read.getFieldsAttr() && !read.getFieldsAttr().empty()) ||
        !read.getIndices().empty())
      return read.emitOpError("expected a whole local state read");
    wires.map(read.getValue(), state->second.committed());
    return success();
  }
  if (auto call = dyn_cast<gfir::CallOp>(op)) {
    auto receiver = call.getReceiver();
    auto instance = receiver ? receiver.getDefiningOp<gfir::InstanceOp>()
                             : gfir::InstanceOp{};
    if (call.getInterfaceAttr() || !instance || !instance.getParams().empty())
      return call.emitOpError("expected a local child-module evaluation with no instance parameters");
    auto child = dyn_cast_or_null<gfir::ModuleOp>(
        SymbolTable::lookupSymbolIn(source, instance.getCalleeAttr()));
    if (!child)
      return call.emitOpError("expected a local child definition");
    if (!calledInstances.insert(instance).second)
      return call.emitOpError("a physical child instance can only be evaluated once");
    SmallVector<Value> inputs;
    for (Value value : call.getInputs())
      inputs.push_back(wires.lookup(value));
    Operation *hardware = createInstance(
        builder, instance, instanceOccurrence(builder, module, occurrenceOrdinals.lookup(instance)),
        instance.getSymNameAttr(), instance.getCalleeAttr(), inputs,
        call.getResultTypes(), emptyArray(builder));
    wires.map(call.getOutputs(), hardware->getResults());
    return success();
  }
  if (auto rule = dyn_cast<gfir::RuleOp>(op))
    return lowerRule(rule);
  if (auto result = dyn_cast<gfir::ResultOp>(op)) {
    auto &results = ruleResults.find(result.getRuleAttr().getAttr())->second;
    if (result.getOrdinal() >= results.size())
      return result.emitOpError("out-of-range Rule result");
    wires.map(result.getValue(), results[result.getOrdinal()]);
    return success();
  }
  return detail::lowerStructuredValueOperation(op, builder, wires, source, target);
}

LogicalResult ModuleLowering::run() {
  OpBuilder::InsertionGuard insertion(builder);
  FunctionType signature = module.getFunctionType();
  SmallVector<Type> inputTypes(signature.getInputs());
  SmallVector<Attribute> inputNames(module.getInputNames().begin(), module.getInputNames().end());
  const bool clocked = static_cast<bool>(domainPorts.first);

  OperationState definition(module.getLoc(), ac::ModuleOp::getOperationName());
  definition.addAttribute("sym_name", module.getSymNameAttr());
  definition.addAttribute("source_owner", module.getSourceOwnerAttr());
  if (clocked) {
    unsigned clockIndex = inputTypes.size();
    definition.addAttribute("ac.domain_inputs", builder.getDictionaryAttr({
        builder.getNamedAttr("clock", builder.getI64IntegerAttr(clockIndex)),
        builder.getNamedAttr("reset", builder.getI64IntegerAttr(clockIndex + 1))}));
    inputTypes.append({bit, bit});
    inputNames.append({domainPorts.first, domainPorts.second});
  }
  if (auto model = module->getAttrOfType<DictionaryAttr>("execution_model"))
    definition.addAttribute("ac.execution_model", model);
  definition.addAttribute("function_type", TypeAttr::get(
      builder.getFunctionType(inputTypes, signature.getResults())));
  definition.addAttribute("input_names", builder.getArrayAttr(inputNames));
  definition.addAttribute("output_names", module.getOutputNamesAttr());
  definition.addAttribute("parameters", emptyArray(builder));
  definition.addAttribute("type_parameters", emptyArray(builder));
  auto &region = *definition.addRegion();
  auto body = std::make_unique<Block>();
  for (Type type : inputTypes)
    body->addArgument(type, module.getLoc());
  auto &block = *body;
  region.push_back(body.release());
  builder.create(definition);
  auto &original = module.getBody().front();
  wires.map(original.getArguments(), block.getArguments().take_front(signature.getNumInputs()));
  if (clocked) {
    clock = block.getArgument(signature.getNumInputs());
    reset = block.getArgument(signature.getNumInputs() + 1);
  }

  builder.setInsertionPointToEnd(&block);
  SmallVector<Operation *> pending;
  for (auto [index, op] : llvm::enumerate(original.without_terminator())) {
    if (auto var = dyn_cast<gfir::VarOp>(op)) {
      if (!clocked)
        return var.emitOpError("storage requires the root clock domain");
      Type type = var.getInitial().getType();
      auto *storage = createInstance(
          builder, var, instanceOccurrence(builder, module, index),
          var.getSymNameAttr(), FlatSymbolRefAttr::get(builder.getContext(), storageSymbol),
          {}, {type}, builder.getArrayAttr({TypeAttr::get(type)}));
      cells.try_emplace(var.getHandle(), StateCell{storage, {}});
    } else if (isa<gfir::InstanceOp>(op)) {
      occurrenceOrdinals.try_emplace(&op, index);
    } else {
      pending.push_back(&op);
    }
  }
  while (!pending.empty()) {
    SmallVector<Operation *> deferred;
    for (auto *op : pending) {
      if (!isReady(*op)) {
        deferred.push_back(op);
        continue;
      }
      if (failed(lowerGraphOp(*op)))
        return failure();
    }
    if (deferred.size() == pending.size())
      return deferred.front()->emitOpError("cannot resolve structured graph dependencies");
    pending = std::move(deferred);
  }
  for (auto instance : original.getOps<gfir::InstanceOp>())
    if (!calledInstances.contains(instance))
      return instance.emitOpError("a physical child instance requires a graph evaluation");

  for (auto var : original.getOps<gfir::VarOp>()) {
    auto &state = cells.find(var.getHandle())->second;
    auto initial = wires.lookupOrNull(var.getInitial());
    if (!initial)
      return var.emitOpError("state initializer does not have a hardware value");
    OperationState constant(var.getLoc(), ac::BitsConstant4Op::getOperationName());
    constant.addTypes(bit);
    constant.addAttribute("pattern", builder.getStringAttr(state.candidate ? "1" : "0"));
    auto enable = builder.create(constant)->getResult(0);
    state.storage->setOperands({clock, reset, enable,
                                state.candidate ? state.candidate : state.committed(), initial});
  }

  auto yield = cast<gfir::YieldOp>(original.getTerminator());
  OperationState outputs(yield.getLoc(), ac::YieldOp::getOperationName());
  for (Value value : yield.getValues()) {
    auto wire = wires.lookupOrNull(value);
    if (!wire)
      return yield.emitOpError("module result does not have a hardware value");
    outputs.addOperands(wire);
  }
  builder.create(outputs);
  // Branch and field lowering can leave record shells behind after their
  // individual fields have been forwarded. Keep storage and availability checks.
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(block)))
    if (op.use_empty() && !isa<ac::ValueRequireOp>(op) &&
        ac::detail::isCombinationalHardwareOperation(&op))
      op.erase();
  return success();
}

FailureOr<std::pair<StringAttr, StringAttr>> getDomainPorts(gfir::RootOp root) {
  auto domains = root->getAttrOfType<ArrayAttr>("domains");
  if (!domains || domains.empty())
    return std::pair<StringAttr, StringAttr>{};
  auto domain = dyn_cast<DictionaryAttr>(domains[0]);
  if (domains.size() != 1 || !domain ||
      domain.getAs<StringAttr>("name") != "default" ||
      domain.getAs<StringAttr>("edge") != "rising")
    return root.emitOpError("expected one rising-edge default clock domain");
  auto clock = domain.getAs<DictionaryAttr>("clock");
  auto reset = domain.getAs<DictionaryAttr>("reset");
  auto clockName = clock ? clock.getAs<StringAttr>("generated") : StringAttr{};
  auto resetName = reset ? reset.getAs<StringAttr>("generated") : StringAttr{};
  if (!clockName || !resetName)
    return root.emitOpError("the clock domain requires generated clock and reset ports");
  return std::make_pair(clockName, resetName);
}

FailureOr<OwningOpRef<mlir::ModuleOp>> materialize(mlir::ModuleOp source) {
  auto contract = source->getAttrOfType<IntegerAttr>("gfir.contract");
  auto dialectProfile = source->getAttrOfType<StringAttr>("gfir.profile");
  if (!contract || contract.getValue() != 1 ||
      dialectProfile != "pycircuit-v1")
    return source.emitOpError("expected the pycircuit-v1 structured GFIR contract");
  auto roots = source.getOps<gfir::RootOp>();
  if (!llvm::hasSingleElement(roots))
    return source.emitOpError("expected one structured GFIR root");
  auto root = *roots.begin();
  auto entry = dyn_cast_or_null<gfir::ModuleOp>(
      SymbolTable::lookupSymbolIn(source, root.getCalleeAttr()));
  if (!entry || root.getKind() != "module" || root.getSystemSamplesAttr())
    return root.emitOpError("expected a structured module entry");
  auto ports = getDomainPorts(root);
  if (failed(ports))
    return failure();

  OwningOpRef<mlir::ModuleOp> target = mlir::ModuleOp::create(source.getLoc());
  OpBuilder builder(source.getContext());
  target->getOperation()->setAttr("ac.stage", builder.getStringAttr("final"));
  if (auto units = source->getAttr("ac.source_units"))
    target->getOperation()->setAttr("ac.source_units", units);

  auto policy = root.getExecutionPolicyAttr();
  auto reset = policy ? policy.getAs<StringAttr>("reset") : StringAttr{};
  auto profile = policy ? policy.getAs<StringAttr>("profile") : StringAttr{};
  if (profile) {
    auto stateOutput = policy.getAs<IntegerAttr>("state_output");
    auto model = entry->getAttrOfType<DictionaryAttr>("execution_model");
    auto signature = entry.getFunctionType();
    if (profile.getValue() != fixedPointProfile || !ports->first ||
        signature.getNumInputs() != 1 || signature.getNumResults() != 2 ||
        !stateOutput || !stateOutput.getType().isSignlessInteger(64) ||
        stateOutput.getInt() < 0 || stateOutput.getInt() >= 2 ||
        !model || model.getAs<IntegerAttr>("state_output") != stateOutput ||
        model.getAs<StringAttr>("profile") != profile)
      return root.emitOpError("inconsistent clocked fixed-point execution policy");
    auto &body = entry.getBody().front();
    auto states = body.getOps<gfir::VarOp>();
    auto read = body.getTerminator()->getOperand(stateOutput.getInt())
                    .getDefiningOp<gfir::ReadOp>();
    if (!llvm::hasSingleElement(states) ||
        !read || read.getState() != (*states.begin()).getHandle() ||
        (read.getFieldsAttr() && !read.getFieldsAttr().empty()) ||
        !read.getIndices().empty())
      return entry.emitOpError("fixed-point state output must read the sole whole state cell");
    target->getOperation()->setAttr("ac.execution_protocol", profile);
    target->getOperation()->setAttr("ac.execution_selection", builder.getStringAttr("timing"));
    target->getOperation()->setAttr("ac.execution_state_output", stateOutput);
  }
  if (policy)
    for (NamedAttribute field : policy)
      if (field.getName() != "reset" && field.getName() != "profile" &&
          field.getName() != "state_output")
        return root.emitOpError("unsupported execution policy field ") << field.getName();

  builder.setInsertionPointToEnd(target->getBody());
  for (Operation &operation : *source.getBody()) {
    if (isa<ac::StructOp, ac::EnumOp>(operation))
      builder.clone(operation);
    else if (!isa<ac::TypeAliasOp, gfir::ModuleOp, gfir::RootOp, func::FuncOp>(operation))
      return operation.emitOpError("unsupported structured hardware declaration");
  }
  Type bit = ac::BitsType::get(source.getContext(), ac::MathIntAttr::get(
      source.getContext(), llvm::APSInt::getUnsigned(1)));
  if (!entry.getBody().front().getOps<gfir::VarOp>().empty())
    addStorageImport(builder, source.getLoc(), bit);
  for (auto definition : source.getOps<gfir::ModuleOp>()) {
    bool clocked = definition == entry && static_cast<bool>(ports->first);
    auto domains = definition.getDomainsAttr();
    // Stateless definitions can declare the inherited default domain without
    // needing physical clock/reset ports of their own.
    if (domains && !domains.empty() &&
        (domains.size() != 1 || domains[0] != builder.getStringAttr("default")))
      return definition.emitOpError("unsupported module clock domains");
    auto definitionPorts = clocked ? *ports : std::pair<StringAttr, StringAttr>{};
    if (failed(ModuleLowering(source, *target, builder, definition, bit, definitionPorts).run()))
      return failure();
  }

  OperationState system(root.getLoc(), ac::SystemOp::getOperationName());
  system.addAttribute("entry", builder.getDictionaryAttr({
      builder.getNamedAttr("callee", root.getCalleeAttr()),
      builder.getNamedAttr("parameters", emptyArray(builder)),
      builder.getNamedAttr("type_arguments", emptyArray(builder))}));
  system.addAttribute("domain", builder.getStringAttr("default"));
  if (reset)
    system.addAttribute("ac.execution_policy", builder.getDictionaryAttr({
        builder.getNamedAttr("reset", reset)}));
  builder.create(system);
  if (failed(verify(*target)) || failed(ac::verifyHardwarePackage(*target)))
    return failure();
  return target;
}

class LowerStructuredGFIRPass
    : public PassWrapper<LowerStructuredGFIRPass, OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerStructuredGFIRPass)

  StringRef getArgument() const final { return "gfir-to-hwir"; }
  StringRef getDescription() const final {
    return "Materialize structured GFIR as final hardware";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ac::ACIRDialect, gfir::GFIRDialect, func::FuncDialect>();
  }
  void runOnOperation() final {
    auto input = getOperation();
    auto hardware = materialize(input);
    if (failed(hardware)) {
      signalPassFailure();
      return;
    }
    input->setAttrs((**hardware)->getAttrs());
    input.getBodyRegion().takeBody((*hardware)->getBodyRegion());
  }
};

} // namespace

std::unique_ptr<Pass> createLowerStructuredGFIRPass() {
  return std::make_unique<LowerStructuredGFIRPass>();
}
} // namespace acir
