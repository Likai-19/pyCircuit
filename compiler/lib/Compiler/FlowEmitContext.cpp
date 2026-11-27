// Admission and shared facts of the high-level flow target.
//
// The target executes a routed package as a two-state, single-clock,
// cycle-level model. prepare() walks the root's definition closure and
// rejects whatever that model cannot reproduce; everything it admits is
// cached per definition for the emitter.
#include "FlowEmitContext.h"
#include "FinalCppNames.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include <limits>
#include <memory>
#include <string>
#include <utility>

using namespace mlir;
namespace acir::compiler {

bool isFlowValueOperation(Operation *op) {
  return isa<ac::BitsConstantOp, ac::BitsUnaryOp, ac::BitsBinaryOp,
             ac::BitsCompareOp, ac::BitsSelectOp, ac::BitsConcatOp,
             ac::BitsExtractOp, ac::BitsResizeOp, ac::StructCreateOp,
             ac::StructGetOp, ac::EnumCreateOp, ac::EnumToBitsOp,
             ac::EnumFromBitsOp, ac::TableCreateOp, ac::TableSplatOp,
             ac::TableMapOp, ac::TableViewOp, ac::TableReadOp, ac::TableGetOp,
             ac::ValueMergeOp, ac::ValueRequireOp>(op);
}

namespace {

FailureOr<std::string> legal(StringRef raw, Operation *site) {
  return legalizeIdentifier(raw, [&] { return site->emitOpError(); });
}

} // namespace

FlowEmitContext::FlowEmitContext(ModuleOp routed,
                                 ac::HardwareAnalysis &analysis)
    : package(routed), analysis(analysis), hardware(routed, analysis) {
  auto systems = package.getOps<ac::SystemOp>();
  if (!llvm::hasSingleElement(systems))
    return;
  auto callee = (*systems.begin()).getEntry().getAs<FlatSymbolRefAttr>("callee");
  root = dyn_cast_or_null<ac::ModuleOp>(
      callee ? analysis.lookupDefinition(callee.getValue()) : nullptr);
}

FailureOr<llvm::APInt>
FlowEmitContext::number(StringRef decimal, Operation *site) const {
  if (decimal.empty())
    return site->emitOpError() << "flow target requires an integer";
  llvm::APInt value(128, 0);
  for (char digit : decimal) {
    if (digit < '0' || digit > '9')
      return site->emitOpError()
             << "flow target requires an unsigned decimal";
    const llvm::APInt scaled = value * 10;
    if (scaled.udiv(10) != value)
      return site->emitOpError()
             << "flow target requires an integer of at most 128 bits";
    value = scaled + static_cast<uint64_t>(digit - '0');
  }
  return value;
}

FailureOr<llvm::APInt>
FlowEmitContext::integer(ac::StaticExprAttr expression,
                         Operation *site) const {
  ac::HardwareBindings bindings;
  auto value = analysis.evaluateStatic(expression, bindings, site);
  if (failed(value))
    return failure();
  auto literal = dyn_cast<ac::MathIntAttr>(*value);
  if (!literal)
    return site->emitOpError() << "flow target requires a closed integer";
  return number(literal.getCanonicalValue(), site);
}

FailureOr<uint64_t>
FlowEmitContext::unsignedInteger(ac::StaticExprAttr expression,
                                 Operation *site) const {
  auto value = integer(expression, site);
  if (failed(value))
    return failure();
  if (value->getHiBits(64).getZExtValue() != 0)
    return site->emitOpError()
           << "flow target requires a concrete nonnegative integer";
  return value->getLoBits(64).getZExtValue();
}

FailureOr<std::string> FlowEmitContext::width(mlir::Type bits,
                                              Operation *site) const {
  auto type = dyn_cast<ac::BitsType>(bits);
  if (!type)
    return site->emitOpError() << "flow target expected a Bits value";
  auto value = unsignedInteger(type.getWidth(), site);
  if (failed(value))
    return failure();
  if (*value == 0 || *value > std::numeric_limits<unsigned>::max())
    return site->emitOpError() << "flow target requires a concrete width";
  return std::to_string(*value);
}

FailureOr<llvm::SmallVector<uint64_t>>
FlowEmitContext::extents(ac::TableType table, Operation *site) const {
  llvm::SmallVector<uint64_t> result;
  for (Attribute raw : table.getShape()) {
    auto extent = unsignedInteger(cast<ac::StaticExprAttr>(raw), site);
    if (failed(extent))
      return failure();
    if (*extent == 0)
      return site->emitOpError() << "flow target requires a concrete extent";
    result.push_back(*extent);
  }
  return result;
}

FailureOr<std::string> FlowEmitContext::type(mlir::Type type,
                                             Operation *site) const {
  if (isa<ac::BitsType>(type)) {
    auto value = width(type, site);
    if (failed(value))
      return failure();
    return "gfsim::Bits<" + *value + ">";
  }
  if (auto table = dyn_cast<ac::TableType>(type)) {
    auto sizes = extents(table, site);
    auto element = this->type(table.getElementType(), site);
    if (failed(sizes) || failed(element))
      return failure();
    std::string result = *element;
    for (uint64_t extent : llvm::reverse(*sizes))
      result = "pyc_table<" + result + ", " + std::to_string(extent) + ">";
    return result;
  }
  if (auto record = dyn_cast<ac::StructType>(type)) {
    auto name = qualifiedName(record.getName().getValue(), site);
    if (failed(name))
      return failure();
    return "::" + *name;
  }
  if (auto enumeration = dyn_cast<ac::EnumType>(type)) {
    auto name = qualifiedName(enumeration.getName().getValue(), site);
    if (failed(name))
      return failure();
    return "::" + *name;
  }
  return site->emitOpError() << "type is not supported by the flow target";
}

FailureOr<std::string>
FlowEmitContext::bitsLiteral(StringRef widthValue, const llvm::APInt &value,
                             Operation *site) const {
  unsigned width = 0;
  if (widthValue.getAsInteger(10, width))
    return failure();
  const uint64_t low = value.getLoBits(64).getZExtValue();
  const uint64_t high = value.getHiBits(64).getZExtValue();
  const std::string lowText = std::to_string(low) + "ULL";
  if (width <= 64)
    return "pyc_bits<" + widthValue.str() + ">(" + lowText + ")";
  return "pyc_bits_wide<" + widthValue.str() + ">(" +
         std::to_string(high) + "ULL, " + lowText + ")";
}

FailureOr<std::string> FlowEmitContext::qualifiedName(StringRef symbol,
                                                      Operation *site) const {
  return qualifiedHardwareSymbol(symbol, "::", site);
}

LogicalResult FlowEmitContext::prepare() {
  if (!root)
    return package.emitOpError()
           << "flow target requires one resolved root module";
  auto samples = ac::getSystemSamples(root);
  if (failed(samples))
    return failure();
  if (!samples->empty())
    return root.emitOpError() << "flow target steps whole clock cycles and "
                                 "does not run explicit System samples";
  llvm::SetVector<ac::ModuleOp> visited, active;
  if (failed(collect(root, visited, active)))
    return failure();
  if (auto protocol = package->getAttrOfType<StringAttr>("ac.execution_protocol");
      protocol && protocol.getValue() == "clocked_fixedpoint_v1") {
    const auto &states = rootDefinition().states;
    auto ordinal =
        package->getAttrOfType<IntegerAttr>("ac.execution_state_output");
    auto yield = cast<ac::YieldOp>(root.getBody().front().getTerminator());
    if (!ordinal || ordinal.getValue().getActiveBits() > 64)
      return root.emitOpError("fixed-point flow requires a state output ordinal");
    uint64_t index = ordinal.getValue().getZExtValue();
    if (index >= yield.getValues().size() || states.size() != 1 ||
        yield.getValues()[index] != cast<gfir::StateOp>(states.front().op).getQ())
      return root.emitOpError(
          "fixed-point flow state output must be the sole root state Q");
    committedState = &states.front();
  }
  auto plan = observationEmissionPlan(hardware);
  if (failed(plan))
    return failure();
  observations = std::move(*plan);
  // A child's descriptors follow its parent's own sites and the earlier
  // children's subtrees, in the shared plan's child order.
  for (auto &entry : definitions_) {
    ac::ModuleOp owner = cast<ac::ModuleOp>(entry.first);
    auto children = observations->children.find(owner);
    auto bases = observations->childBaseUnits.find(owner);
    if (children == observations->children.end() ||
        bases == observations->childBaseUnits.end())
      continue;
    for (FlowChild &child : entry.second->children)
      for (auto [index, planned] : llvm::enumerate(children->second))
        if (planned.op == child.op && index < bases->second.size())
          child.observationBase = bases->second[index];
  }
  return success();
}

LogicalResult FlowEmitContext::collect(ac::ModuleOp definition,
                                       llvm::SetVector<ac::ModuleOp> &visited,
                                       llvm::SetVector<ac::ModuleOp> &active) {
  if (visited.contains(definition))
    return success();
  if (!active.insert(definition))
    return definition.emitOpError()
           << "flow target does not support recursive instantiation";
  for (Operation &op : definition.getBody().front()) {
    if (auto instance = dyn_cast<ac::InstanceOp>(op)) {
      auto *callee = analysis.resolveCallee(instance);
      if (!callee)
        return instance.emitOpError() << "unresolved instance callee";
      if (isa<ac::ModuleImportOp>(callee)) {
        if (ac::isQueueInstance(instance))
          continue;
        return instance.emitOpError()
               << "flow target supports ordinary module and FIFO instances only";
      }
      if (failed(collect(cast<ac::ModuleOp>(callee), visited, active)))
        return failure();
    }
  }
  active.remove(definition);
  if (failed(admit(definition)))
    return failure();
  visited.insert(definition);
  closure_.push_back(definition);
  return success();
}

LogicalResult FlowEmitContext::admit(ac::ModuleOp definition) {
  auto facts = std::make_unique<FlowDefinition>();
  facts->op = definition;
  if (!definition.getParameters().empty() ||
      !definition.getTypeParameters().empty())
    return definition.emitOpError()
           << "flow target requires concrete definitions";
  auto computed = computeEmitNames(analysis, definition);
  if (failed(computed))
    return failure();
  facts->type = computed->cppQualified;
  auto &block = definition.getBody().front();
  // A definition without state has no clock domain and an empty dictionary.
  if (auto domain =
          definition->getAttrOfType<DictionaryAttr>("ac.domain_inputs");
      domain && !domain.empty()) {
    auto clock = domain.getAs<IntegerAttr>("clock");
    auto reset = domain.getAs<IntegerAttr>("reset");
    if (!clock || !reset || clock.getValue().getSExtValue() < 0 ||
        reset.getValue().getSExtValue() < 0)
      return definition.emitOpError() << "ac.domain_inputs is invalid";
    facts->clockInput = clock.getValue().getSExtValue();
    facts->resetInput = reset.getValue().getSExtValue();
  }
  auto inputs = definition.getInputNames().getValue();
  if (inputs.size() != block.getArguments().size())
    return definition.emitOpError()
           << "input names do not match the signature";
  for (auto [index, argument] : llvm::enumerate(block.getArguments())) {
    auto argumentType = type(argument.getType(), definition);
    if (failed(argumentType))
      return failure();
    facts->inputTypes.push_back(*argumentType);
    if (static_cast<int64_t>(index) == facts->clockInput) {
      facts->inputMembers.emplace_back();
      continue;
    }
    auto member = legal(cast<StringAttr>(inputs[index]).getValue(), definition);
    if (failed(member))
      return failure();
    facts->inputMembers.push_back(std::move(*member));
  }
  auto *terminator = block.getTerminator();
  auto yield = dyn_cast_or_null<ac::YieldOp>(terminator);
  if (!yield)
    return definition.emitOpError() << "module body must end in ac.yield";
  auto outputs = definition.getOutputNames().getValue();
  if (outputs.size() != yield.getValues().size())
    return definition.emitOpError()
           << "output names do not match the signature";
  for (auto [value, raw] : llvm::zip(yield.getValues(), outputs)) {
    auto resultType = type(value.getType(), definition);
    auto member = legal(cast<StringAttr>(raw).getValue(), definition);
    if (failed(resultType) || failed(member))
      return failure();
    facts->outputTypes.push_back(std::move(*resultType));
    facts->outputMembers.push_back(std::move(*member));
  }
  for (Operation &op : block) {
    if (auto state = dyn_cast<gfir::StateOp>(op)) {
      auto clock = dyn_cast<BlockArgument>(state.getClk());
      if (!clock || clock.getOwner() != &block ||
          static_cast<int64_t>(clock.getArgNumber()) != facts->clockInput)
        return state.emitOpError()
               << "flow target supports one clock domain per module";
      auto payload = type(state.getQ().getType(), state);
      auto name = legal(
          state->getAttrOfType<StringAttr>("instance_name").getValue(), state);
      if (failed(payload) || failed(name))
        return failure();
      facts->states.push_back(
          {state, "pyc_state_" + *name, std::move(*payload)});
    } else if (auto instance = dyn_cast<ac::InstanceOp>(op)) {
      if (ac::isQueueInstance(instance)) {
        if (failed(admitQueue(instance, *facts, block)))
          return failure();
        continue;
      }
      auto callee = cast<ac::ModuleOp>(analysis.resolveCallee(instance));
      FlowChild child{instance, callee, {},
                      names(cast<ac::ModuleOp>(callee)).cppQualified};
      if (auto domain =
              callee->getAttrOfType<DictionaryAttr>("ac.domain_inputs"))
        if (auto clock = domain.getAs<IntegerAttr>("clock"))
          child.clockInput = clock.getValue().getSExtValue();
      auto name = legal(
          instance->getAttrOfType<StringAttr>("instance_name").getValue(),
          instance);
      if (failed(name))
        return failure();
      child.member = "pyc_instance_" + *name;
      facts->children.push_back(std::move(child));
    }
    if (failed(admitOperation(&op)))
      return failure();
  }
  names_[definition] = std::move(*computed);
  definitions_[definition] = std::move(facts);
  return success();
}

LogicalResult FlowEmitContext::admitQueue(ac::InstanceOp queue,
                                          FlowDefinition &facts,
                                          Block &block) {
  auto clock = dyn_cast<BlockArgument>(queue.getInputs()[0]);
  if (!clock || clock.getOwner() != &block ||
      static_cast<int64_t>(clock.getArgNumber()) != facts.clockInput)
    return queue.emitOpError()
           << "flow target supports one clock domain per module";
  auto config = ac::getQueueConfiguration(queue);
  if (failed(config))
    return failure();
  auto depth = unsignedInteger(config->getAs<ac::StaticExprAttr>("depth"), queue);
  auto latency = unsignedInteger(
      config->getAs<ac::StaticExprAttr>("availability_latency"), queue);
  auto payload = type(queue.getInputs()[3].getType(), queue);
  StringRef original = queue.getInstanceName();
  auto name = legal(original, queue);
  if (failed(depth) || failed(latency) || failed(payload) || failed(name))
    return failure();
  if (*depth == 0 || *depth > 512)
    return queue.emitOpError() << "flow FIFO depth must be in [1, 512]";
  if (*latency != 1)
    return queue.emitOpError() << "flow requires one-cycle FIFO latency";
  bool downstream =
      config->getAs<StringAttr>("ready_policy").getValue() == "downstream_pop";
  facts.queues.push_back({queue, original.str(), "pyc_queue_" + *name,
                          std::move(*payload), *depth, downstream});
  return success();
}

LogicalResult FlowEmitContext::admitOperation(Operation *op) {
  if (auto expect = dyn_cast<ac::SourceExpectOp>(op)) {
    StringRef kind = expect.getKind();
    if (kind != "assert" && kind != "range" && kind != "guard_known")
      return expect.emitOpError()
             << "check kind is not supported by the flow target";
    return success();
  }
  if (auto observe = dyn_cast<ac::SourceObserveOp>(op)) {
    if (observe.getKind() != "log" && observe.getKind() != "print")
      return observe.emitOpError()
             << "flow target publishes log and print observations only";
    for (mlir::Value observed : observe.getValues()) {
      auto observedWidth = width(observed.getType(), observe);
      if (failed(observedWidth))
        return failure();
      unsigned bits = 0;
      if (StringRef(*observedWidth).getAsInteger(10, bits) || bits > 64)
        return observe.emitOpError()
               << "flow target observes Bits of at most 64 bits";
    }
  }
  auto admitValueRegion = [&](Block &body) -> LogicalResult {
    for (Operation &nested : body.without_terminator()) {
      if (!isFlowValueOperation(&nested))
        return nested.emitOpError()
               << "operation is not supported inside a flow value region";
      if (failed(admitOperation(&nested)))
        return failure();
    }
    return success();
  };
  if (auto rule = dyn_cast<ac::RuleOp>(op))
    return admitValueRegion(rule.getBody().front());
  if (auto map = dyn_cast<ac::TableMapOp>(op))
    return admitValueRegion(map.getBody().front());
  if (auto binary = dyn_cast<ac::BitsBinaryOp>(op))
    if (binary.getOpcode() == "udiv" || binary.getOpcode() == "urem") {
      // A runtime divisor is X on zero in hardware; a two-state model has
      // no value for that result.
      auto divisor = binary.getRhs().getDefiningOp<ac::BitsConstantOp>();
      auto nonzero = divisor
                         ? unsignedInteger(divisor.getValue(), op)
                         : FailureOr<uint64_t>();
      if (!divisor || failed(nonzero) || *nonzero == 0)
        return binary.emitOpError()
               << "flow target divides only by a known nonzero literal";
    }
  if (auto view = dyn_cast<ac::TableViewOp>(op)) {
    auto input = extents(cast<ac::TableType>(view.getInput().getType()), op);
    auto result = extents(cast<ac::TableType>(view.getResult().getType()), op);
    if (failed(input) || failed(result))
      return failure();
    if (view.getKind() != "reshape" || *input != *result)
      return view.emitOpError()
             << "flow target supports identity Table views only";
  }
  if (auto merge = dyn_cast<ac::ValueMergeOp>(op))
    for (Attribute raw : merge.getPaths()) {
      auto path = cast<ArrayAttr>(raw);
      if (path.empty())
        continue;
      if (path.size() > 1 || !isa<ac::StructType>(merge.getBase().getType()))
        return merge.emitOpError()
               << "flow target merges whole values and top-level struct "
                  "fields only";
    }
  if (isa<gfir::StateOp, gfir::StateUpdateOp, ac::RuleOp, ac::InstanceOp,
          ac::YieldOp, ac::SourceExpectOp, ac::SourceObserveOp>(op) ||
      isFlowValueOperation(op))
    return success();
  return op->emitOpError()
         << "operation is not supported by the flow target";
}

} // namespace acir::compiler
