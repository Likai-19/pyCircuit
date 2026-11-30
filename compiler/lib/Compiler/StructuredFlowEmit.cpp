// Structured GFIR -> two-state gfsim::flow C++.
//
// The structured package already owns rules, state handles and effect
// identities. This emitter therefore does not run routed-GFIR analysis: rules
// become ordinary member functions and each state owns its transaction cell.
#include "StructuredFlowEmit.h"

#include "FinalCppNames.h"
#include "FinalEmitFlow.h"
#include "FinalSourceMap.h"
#include "HardwareEmitCommon.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <string>
#include <utility>

using namespace mlir;

namespace acir::compiler {
namespace {

FailureOr<std::string> legal(StringRef name, Operation *site) {
  return legalizeIdentifier(name, [&] { return site->emitOpError(); });
}

std::string quoted(StringRef text) {
  std::string result;
  llvm::raw_string_ostream out(result);
  out << '"';
  out.write_escaped(text, false);
  out << '"';
  return result;
}

struct StateFacts {
  gfir::VarOp op;
  std::string member;
  std::string type;
  SmallVector<gfir::RuleOp> writers;
};

struct ChildFacts {
  gfir::InstanceOp op;
  unsigned callee = 0;
  std::string member;
};

struct RuleFacts {
  gfir::RuleOp op;
  std::string function;
  SmallVector<StateFacts *> touched;
  SmallVector<gfir::EffectOp> observations;
  SmallVector<uint64_t> observationOffsets;
  SmallVector<StateFacts *> written;
  SmallVector<std::string> transactionCells;
};

struct MethodFacts {
  gfir::MethodOp op;
  std::string function;
  SmallVector<StateFacts *> touched;
  SmallVector<gfir::EffectOp> observations;
  SmallVector<uint64_t> observationOffsets;
};

struct DefinitionFacts {
  gfir::ModuleOp op;
  std::string type;
  SmallVector<std::string> inputMembers, inputTypes;
  SmallVector<std::string> outputMembers, outputTypes;
  SmallVector<StateFacts> states;
  SmallVector<RuleFacts, 0> rules;
  SmallVector<MethodFacts> methods;
  SmallVector<ChildFacts> children;
  DenseMap<Operation *, unsigned> stateIndices;
  DenseMap<Operation *, unsigned> ruleIndices;
  DenseMap<Operation *, unsigned> methodIndices;
  DenseMap<Operation *, unsigned> childIndices;
  DenseMap<Value, std::string> formalMembers;
  DenseMap<Value, std::string> inputExpressions;
};

class StructuredEmitter;

// Materialize one ordered rule body. SSA values become const locals on first
// use; guards and effects remain statements in their original program order.
class BodyEmitter {
public:
  BodyEmitter(StructuredEmitter &emitter, DefinitionFacts &definition,
              RuleFacts &rule, llvm::raw_ostream &out)
      : emitter(emitter), definition(definition), rule(&rule), out(out) {
    for (auto [index, pair] : llvm::enumerate(llvm::zip(
             rule.op.getBody().front().getArguments(), rule.op.getCaptures()))) {
      auto [argument, capture] = pair;
      captures_[argument] = capture;
      if (!isa<ac::StateType, ac::ModuleRefType, ac::QueueType,
               ac::PrimitiveType>(capture.getType()))
        expressions_[argument] = "pyc_capture_" + std::to_string(index);
    }
  }

  BodyEmitter(StructuredEmitter &emitter, DefinitionFacts &definition,
              MethodFacts &method, llvm::raw_ostream &out)
      : emitter(emitter), definition(definition), method(&method), out(out) {
    const unsigned explicitInputs = method.op.getFunctionType().getNumInputs();
    for (auto [index, argument] :
         llvm::enumerate(method.op.getBody().front().getArguments())) {
      if (index < explicitInputs) {
        expressions_[argument] = "pyc_argument_" + std::to_string(index);
        continue;
      }
      Value capture = method.op.getCaptures()[index - explicitInputs];
      captures_[argument] = capture;
      auto input = definition.inputExpressions.find(capture);
      if (input != definition.inputExpressions.end())
        expressions_[argument] = input->second;
    }
  }

  BodyEmitter(StructuredEmitter &emitter, DefinitionFacts &definition,
              llvm::raw_ostream &out)
      : emitter(emitter), definition(definition), rule(nullptr), out(out) {
    unsigned member = 0;
    for (Value argument : definition.op.getBody().front().getArguments()) {
      if (isa<ac::ModuleRefType>(argument.getType()))
        continue;
      expressions_[argument] = definition.inputMembers[member++];
    }
  }

  LogicalResult emit();
  FailureOr<std::string> value(Value value);

private:
  LogicalResult materialize(Operation *op);
  LogicalResult emitValue(Operation *op);
  LogicalResult emitRead(gfir::ReadOp read);
  LogicalResult emitWrite(gfir::WriteOp write);
  LogicalResult emitEffect(gfir::EffectOp effect);
  FailureOr<StateFacts *> state(Value handle);
  FailureOr<std::string> stateValue(StateFacts *state);
  SmallVector<gfir::EffectOp> &observations();
  SmallVector<uint64_t> &observationOffsets();
  void define(Value result, StringRef expression);
  void define(Value result, StringRef type, StringRef expression);

  StructuredEmitter &emitter;
  DefinitionFacts &definition;
  RuleFacts *rule = nullptr;
  MethodFacts *method = nullptr;
  llvm::raw_ostream &out;
  DenseMap<Value, Value> captures_;
  DenseMap<Value, std::string> expressions_;
  DenseSet<Operation *> done_;
  DenseSet<Operation *> active_;
  unsigned next_ = 0;
};

class StructuredEmitter {
public:
  StructuredEmitter(ModuleOp package, const StructuredProgram &program)
      : package(package), program(program), analysis(package) {}

  FailureOr<FinalCppSourceParts> run();

  FailureOr<std::string> type(Type type, Operation *site) {
    if (isa<ac::BitsType>(type)) {
      auto width = this->width(type, site);
      if (failed(width))
        return failure();
      return "gfsim::Bits<" + std::to_string(*width) + ">";
    }
    if (auto table = dyn_cast<ac::TableType>(type)) {
      auto element = this->type(table.getElementType(), site);
      if (failed(element))
        return failure();
      std::string result = *element;
      for (Attribute raw : llvm::reverse(table.getShape())) {
        auto extent = unsignedInteger(cast<ac::StaticExprAttr>(raw), site);
        if (failed(extent))
          return failure();
        if (*extent == 0)
          return site->emitOpError() << "table extent must be nonzero";
        result = "pyc_table<" + result + ", " + std::to_string(*extent) + ">";
      }
      return result;
    }
    if (isa<ac::StructType, ac::EnumType>(type))
      return site->emitOpError()
             << "structured flow does not yet emit nominal Struct/Enum declarations";
    return site->emitOpError() << "type is not supported by structured flow";
  }

  FailureOr<uint64_t> width(Type value, Operation *site) {
    auto bits = dyn_cast<ac::BitsType>(value);
    if (!bits)
      return site->emitOpError() << "expected a Bits value";
    return unsignedInteger(bits.getWidth(), site);
  }

  FailureOr<llvm::APInt> integer(ac::StaticExprAttr expression,
                                 Operation *site) {
    auto evaluated = analysis.evaluateStatic(expression, {}, site);
    if (failed(evaluated))
      return failure();
    auto literal = dyn_cast<ac::MathIntAttr>(*evaluated);
    if (!literal)
      return site->emitOpError() << "expected a closed integer";
    StringRef decimal = literal.getCanonicalValue();
    if (decimal.empty() ||
        !llvm::all_of(decimal, [](char digit) {
          return digit >= '0' && digit <= '9';
        }))
      return site->emitOpError() << "expected an unsigned decimal integer";
    llvm::APInt result(128, 0);
    for (char digit : decimal) {
      const llvm::APInt previous = result;
      result = result * 10 + static_cast<uint64_t>(digit - '0');
      if (result.udiv(10) != previous)
        return site->emitOpError() << "integer exceeds 128 bits";
    }
    return result;
  }

  FailureOr<uint64_t> unsignedInteger(ac::StaticExprAttr expression,
                                      Operation *site) {
    auto result = integer(expression, site);
    if (failed(result))
      return failure();
    if (result->getHiBits(64) != 0)
      return site->emitOpError() << "integer does not fit in 64 bits";
    return result->getLoBits(64).getZExtValue();
  }

  FailureOr<std::string> bitsLiteral(uint64_t width, const llvm::APInt &value,
                                     Operation *site) {
    if (width == 0 || width > 128)
      return site->emitOpError() << "flow literals support widths 1 through 128";
    const uint64_t low = value.getLoBits(64).getZExtValue();
    if (width <= 64)
      return "pyc_bits<" + std::to_string(width) + ">(" +
             std::to_string(low) + "ULL)";
    const uint64_t high = value.getHiBits(64).getZExtValue();
    return "pyc_bits_wide<" + std::to_string(width) + ">(" +
           std::to_string(high) + "ULL, " + std::to_string(low) + "ULL)";
  }

  FailureOr<std::string> initial(StateFacts &state) {
    Operation *op = state.op.getInitial().getDefiningOp();
    if (!op)
      return state.op.emitOpError() << "state initializer has no definition";
    if (auto constant = dyn_cast<ac::BitsConstant4Op>(op)) {
      StringRef pattern = constant.getPattern();
      if (!llvm::all_of(pattern, [](char bit) { return bit == '0' || bit == '1'; }))
        return constant.emitOpError() << "two-state flow rejects X/Z literals";
      llvm::APInt value(pattern.size(), pattern, 2);
      return bitsLiteral(pattern.size(), value, constant);
    }
    if (auto constant = dyn_cast<ac::BitsConstantOp>(op)) {
      auto value = integer(constant.getValue(), constant);
      auto width = this->width(constant.getResult().getType(), constant);
      if (failed(value) || failed(width))
        return failure();
      auto literal = bitsLiteral(*width, *value, constant);
      if (failed(literal))
        return failure();
      return *literal;
    }
    return op->emitOpError()
           << "structured flow currently requires a literal state initializer";
  }

  FailureOr<std::string> qualified(StringRef symbol, Operation *site,
                                   bool global = false) {
    auto result = qualifiedHardwareSymbol(symbol, "::", site);
    if (failed(result))
      return failure();
    return (global ? "::" : "") + *result;
  }

  FailureOr<StateFacts *> resolveState(DefinitionFacts &definition, Value handle,
                                       const DenseMap<Value, Value> &) {
    while (auto argument = dyn_cast<BlockArgument>(handle)) {
      Operation *owner = argument.getOwner()->getParentOp();
      if (auto rule = dyn_cast<gfir::RuleOp>(owner)) {
        unsigned index = argument.getArgNumber();
        if (index >= rule.getCaptures().size())
          break;
        handle = rule.getCaptures()[index];
        continue;
      }
      if (auto method = dyn_cast<gfir::MethodOp>(owner)) {
        unsigned index = argument.getArgNumber();
        unsigned explicitInputs = method.getFunctionType().getNumInputs();
        if (index < explicitInputs ||
            index - explicitInputs >= method.getCaptures().size())
          break;
        handle = method.getCaptures()[index - explicitInputs];
        continue;
      }
      break;
    }
    auto variable = handle.getDefiningOp<gfir::VarOp>();
    if (!variable) {
      StringRef region = "unknown";
      if (auto argument = dyn_cast<BlockArgument>(handle))
        region = argument.getOwner()->getParentOp()->getName().getStringRef();
      return emitError(handle.getLoc())
             << "state access does not resolve to a local gfir.var in "
             << definition.op.getSymName() << " (producer: "
             << (handle.getDefiningOp()
                     ? handle.getDefiningOp()->getName().getStringRef()
                     : StringRef("block argument"))
             << ", region: " << region << ")";
    }
    auto found = definition.stateIndices.find(variable);
    if (found == definition.stateIndices.end())
      return variable.emitOpError() << "state belongs to another definition";
    return &definition.states[found->second];
  }

  FailureOr<std::string> observationMetadata();
  DefinitionFacts &definition(unsigned index) { return definitions_[index]; }

  FailureOr<DefinitionFacts *> definitionForRef(Type reference, Operation *site) {
    auto ref = dyn_cast<ac::ModuleRefType>(reference);
    if (!ref)
      return site->emitOpError() << "method receiver must be a module_ref";
    auto found = definitionIndices_.find(
        SymbolTable::lookupSymbolIn(package, ref.getModule()));
    if (found == definitionIndices_.end())
      return site->emitOpError() << "method receiver definition is unresolved";
    return &definitions_[found->second];
  }

  FailureOr<std::string> receiverExpression(
      DefinitionFacts &owner, Value receiver,
      const DenseMap<Value, Value> &captures, StringRef object = {}) {
    while (auto argument = dyn_cast<BlockArgument>(receiver)) {
      auto captured = captures.find(argument);
      if (captured == captures.end())
        break;
      receiver = captured->second;
    }
    std::string expression;
    if (auto instance = receiver.getDefiningOp<gfir::InstanceOp>()) {
      auto found = owner.childIndices.find(instance);
      if (found == owner.childIndices.end())
        return instance.emitOpError() << "receiver instance is not local";
      expression = owner.children[found->second].member;
    } else {
      auto formal = owner.formalMembers.find(receiver);
      if (formal == owner.formalMembers.end())
        return emitError(receiver.getLoc())
               << "receiver is not a local instance or module formal";
      expression = formal->second;
      if (!object.empty())
        expression += "_ptr()";
    }
    return object.empty() ? expression : object.str() + "->" + expression;
  }

private:
  LogicalResult prepare();
  LogicalResult emitDefinition(DefinitionFacts &definition,
                               llvm::raw_ostream &out);
  LogicalResult emitRule(DefinitionFacts &definition, RuleFacts &rule,
                         llvm::raw_ostream &out);
  LogicalResult emitMethod(DefinitionFacts &definition, MethodFacts &method,
                           llvm::raw_ostream &out);
  LogicalResult emitDut(DefinitionFacts &root, llvm::raw_ostream &out);
  LogicalResult collectTransactionCells(
      DefinitionFacts &owner, Operation *ordered, StringRef object,
      DenseSet<Operation *> &active, SmallVectorImpl<std::string> &cells,
      SmallVectorImpl<StateFacts *> &writes);

  ModuleOp package;
  StructuredProgram program;
  ac::HardwareAnalysis analysis;
  SmallVector<DefinitionFacts, 0> definitions_;
  DenseMap<Operation *, unsigned> definitionIndices_;
  uint64_t observationCount_ = 0;
  uint64_t sourceCheckCount_ = 0;

  friend class BodyEmitter;
};

void BodyEmitter::define(Value result, StringRef expression) {
  expressions_[result] = expression.str();
}

void BodyEmitter::define(Value result, StringRef type, StringRef expression) {
  const std::string name = "pyc_v" + std::to_string(next_++);
  out << "    [[maybe_unused]] const " << type << ' ' << name << " = "
      << expression << ";\n";
  expressions_[result] = name;
}

FailureOr<StateFacts *> BodyEmitter::state(Value handle) {
  return emitter.resolveState(definition, handle, captures_);
}

FailureOr<std::string> BodyEmitter::stateValue(StateFacts *state) {
  if (!rule && !method)
    return state->member + ".q";
  return "(" + state->member + ".open ? " + state->member + ".cand : " +
         state->member + ".q)";
}

FailureOr<std::string> BodyEmitter::value(Value result) {
  auto found = expressions_.find(result);
  if (found != expressions_.end())
    return found->second;
  Operation *op = result.getDefiningOp();
  if (!op)
    return emitError(result.getLoc()) << "value is not available in this rule";
  if (failed(materialize(op)))
    return failure();
  found = expressions_.find(result);
  if (found == expressions_.end())
    return op->emitOpError() << "operation did not produce a flow value";
  return found->second;
}

LogicalResult BodyEmitter::materialize(Operation *op) {
  if (done_.contains(op))
    return success();
  if (!active_.insert(op).second)
    return op->emitOpError() << "combinational value cycle in structured flow";
  llvm::scope_exit clear([&] { active_.erase(op); });
  LogicalResult status = success();
  if (auto read = dyn_cast<gfir::ReadOp>(op))
    status = emitRead(read);
  else if (op->getNumResults() != 0 || isa<gfir::CallOp>(op))
    status = emitValue(op);
  else
    return op->emitOpError() << "statement cannot be used as a value";
  if (failed(status))
    return failure();
  done_.insert(op);
  return success();
}

LogicalResult BodyEmitter::emitRead(gfir::ReadOp read) {
  auto cell = state(read.getState());
  if (failed(cell))
    return failure();
  auto base = stateValue(*cell);
  if (failed(base))
    return failure();
  std::string expression = *base;
  if (auto fields = read.getFieldsAttr())
    for (Attribute raw : fields) {
      auto field = legal(cast<StringAttr>(raw).getValue(), read);
      if (failed(field))
        return failure();
      expression = "(" + expression + ")." + *field;
    }
  for (Value index : read.getIndices()) {
    auto subscript = value(index);
    if (failed(subscript))
      return failure();
    expression = "(" + expression + ")[(" + *subscript + ").value()]";
  }
  // A read is a statement-time SSA snapshot. Keep the simple, correct form:
  // later writes must not retroactively change an earlier read. Projection
  // fusion can be reintroduced only with a use/write-order proof.
  auto resultType = emitter.type(read.getValue().getType(), read);
  if (failed(resultType))
    return failure();
  define(read.getValue(), *resultType, expression);
  return success();
}

LogicalResult BodyEmitter::emitWrite(gfir::WriteOp write) {
  auto cell = state(write.getState());
  if (failed(cell))
    return failure();
  auto rhs = value(write.getValue());
  if (failed(rhs))
    return failure();
  if (rule && !llvm::is_contained(rule->touched, *cell))
    rule->touched.push_back(*cell);
  if (method && !llvm::is_contained(method->touched, *cell))
    method->touched.push_back(*cell);
  // Candidate initialization happens before the first projected update, so a
  // partial write retains every field/row not named by this statement.
  out << "    if (!" << (*cell)->member << ".open) " << (*cell)->member
      << ".cand = " << (*cell)->member << ".q;\n";
  std::string destination = (*cell)->member + ".cand";
  if (auto fields = write.getFieldsAttr())
    for (Attribute raw : fields) {
      auto field = legal(cast<StringAttr>(raw).getValue(), write);
      if (failed(field))
        return failure();
      destination += "." + *field;
    }
  for (Value index : write.getIndices()) {
    auto subscript = value(index);
    if (failed(subscript))
      return failure();
    destination += "[(" + *subscript + ").value()]";
  }
  out << "    " << destination << " = " << *rhs << ";\n    "
      << (*cell)->member << ".open = true;\n";
  return success();
}

SmallVector<gfir::EffectOp> &BodyEmitter::observations() {
  return rule ? rule->observations : method->observations;
}

SmallVector<uint64_t> &BodyEmitter::observationOffsets() {
  return rule ? rule->observationOffsets : method->observationOffsets;
}

LogicalResult BodyEmitter::emitEffect(gfir::EffectOp effect) {
  if (effect.getKind() == "assert") {
    auto condition = value(effect.getValues().front());
    if (failed(condition))
      return failure();
    auto check = effect->getAttrOfType<DictionaryAttr>("check_id");
    auto location = effect->getAttrOfType<DictionaryAttr>("location");
    if (!check || !location)
      return effect.emitOpError() << "assert requires check_id and location";
    auto checkJson = emissionMetadataJson(check, effect);
    auto sourceJson = emissionMetadataJson(location, effect);
    if (failed(checkJson) || failed(sourceJson))
      return failure();
    const std::string message = effect.getMessageAttr()
                                    ? effect.getMessageAttr().getValue().str()
                                    : "source assert check failed";
    out << "    if (!(" << *condition << ").toBool())\n      pyc_fail("
        << quoted(message) << ", " << quoted(*sourceJson) << ", "
        << quoted(*checkJson) << ");\n";
    return success();
  }
  if (effect.getKind() != "log" && effect.getKind() != "report")
    return effect.emitOpError() << "unknown structured effect";
  if (!rule && !method)
    return effect.emitOpError() << "effects are not allowed in a module graph";
  auto &sites = observations();
  auto &offsets = observationOffsets();
  for (auto [index, observed] : llvm::enumerate(effect.getValues())) {
    auto expression = value(observed);
    if (failed(expression))
      return failure();
    auto found = llvm::find_if(sites, [&](gfir::EffectOp candidate) {
      return candidate == effect;
    });
    if (found == sites.end())
      return effect.emitOpError() << "observation was not collected";
    const uint64_t observation = std::distance(sites.begin(), found);
    const uint64_t base = offsets[observation];
    out << "    pyc_stage_bits(pyc_observation_base_ + " << base << " + "
        << index << ", " << *expression << ", true);\n";
  }
  return success();
}

LogicalResult BodyEmitter::emitValue(Operation *op) {
  auto resultType = [&](unsigned index = 0) {
    return emitter.type(op->getResult(index).getType(), op);
  };
  if (auto result = dyn_cast<gfir::ResultOp>(op)) {
    if (rule || method)
      return result.emitOpError() << "gfir.result belongs in the module graph";
    auto *callee = SymbolTable::lookupSymbolIn(definition.op, result.getRuleAttr());
    auto found = definition.ruleIndices.find(callee);
    if (found == definition.ruleIndices.end())
      return result.emitOpError() << "Rule result references an unknown Rule";
    unsigned ordinal = result.getOrdinal();
    RuleFacts &source = definition.rules[found->second];
    if (ordinal >= source.op.getFunctionType().getNumResults())
      return result.emitOpError() << "Rule result ordinal is out of range";
    define(result.getValue(),
           source.function + "_result_" + std::to_string(ordinal));
    return success();
  }
  if (auto call = dyn_cast<gfir::CallOp>(op); call && !rule && !method &&
      !call.getInterfaceAttr()) {
    auto instance = call.getReceiver().getDefiningOp<gfir::InstanceOp>();
    if (!instance)
      return call.emitOpError() << "module evaluation requires a local instance";
    auto found = definition.childIndices.find(instance);
    if (found == definition.childIndices.end())
      return call.emitOpError() << "module evaluation receiver is not local";
    ChildFacts &child = definition.children[found->second];
    DefinitionFacts &callee = emitter.definition(child.callee);
    unsigned input = 0;
    for (Value operand : call.getInputs()) {
      auto expression = value(operand);
      if (failed(expression))
        return failure();
      out << "    " << child.member << "->" << callee.inputMembers[input++]
          << " = " << *expression << ";\n";
    }
    if (input != callee.inputMembers.size())
      return call.emitOpError() << "module evaluation input count mismatch";
    out << "    " << child.member << "->Work();\n";
    for (auto [index, output] : llvm::enumerate(call.getOutputs()))
      define(output, child.member + "->" + callee.outputMembers[index]);
    return success();
  }
  if (auto call = dyn_cast<gfir::CallOp>(op); call && (rule || method)) {
    if (!call.getInterfaceAttr())
      return call.emitOpError() << "module evaluation is only valid in the graph";
    DefinitionFacts *target = &definition;
    std::string receiver;
    if (!call.getSelfAttr()) {
      auto resolved = emitter.definitionForRef(call.getReceiver().getType(), call);
      if (failed(resolved))
        return failure();
      target = *resolved;
      auto expression = emitter.receiverExpression(
          definition, call.getReceiver(), captures_);
      if (failed(expression))
        return failure();
      receiver = *expression + "->";
    }
    auto *methodSymbol = SymbolTable::lookupSymbolIn(
        target->op, call.getInterfaceAttr());
    auto methodIndex = target->methodIndices.find(methodSymbol);
    if (methodIndex == target->methodIndices.end())
      return call.emitOpError() << "called method is not defined by the receiver";
    MethodFacts &callee = target->methods[methodIndex->second];
    SmallVector<std::string> arguments;
    for (Value input : call.getInputs()) {
      auto expression = value(input);
      if (failed(expression))
        return failure();
      arguments.push_back(*expression);
    }
    for (Value output : call.getOutputs()) {
      auto outputType = emitter.type(output.getType(), call);
      if (failed(outputType))
        return failure();
      const std::string name = "pyc_v" + std::to_string(next_++);
      out << "    " << *outputType << ' ' << name << "{};\n";
      expressions_[output] = name;
      arguments.push_back(name);
    }
    out << "    if (!" << receiver << callee.function << "(";
    llvm::interleaveComma(arguments, out);
    out << ")) return false;\n";
    return success();
  }
  if (auto constant = dyn_cast<ac::BitsConstant4Op>(op)) {
    StringRef pattern = constant.getPattern();
    if (!llvm::all_of(pattern, [](char bit) { return bit == '0' || bit == '1'; }))
      return constant.emitOpError() << "two-state flow rejects X/Z literals";
    llvm::APInt value(pattern.size(), pattern, 2);
    auto literal = emitter.bitsLiteral(pattern.size(), value, constant);
    if (failed(literal))
      return failure();
    define(constant.getResult(), *literal);
    return success();
  }
  if (auto constant = dyn_cast<ac::BitsConstantOp>(op)) {
    auto number = emitter.integer(constant.getValue(), constant);
    auto width = emitter.width(constant.getResult().getType(), constant);
    if (failed(number) || failed(width))
      return failure();
    auto literal = emitter.bitsLiteral(
        *width, *number, constant);
    if (failed(literal))
      return failure();
    define(constant.getResult(), *literal);
    return success();
  }
  if (auto unary = dyn_cast<ac::BitsUnaryOp>(op)) {
    auto input = value(unary.getInput());
    auto type = resultType();
    if (failed(input) || failed(type))
      return failure();
    define(unary.getResult(), *type, "~(" + *input + ")");
    return success();
  }
  if (auto binary = dyn_cast<ac::BitsBinaryOp>(op)) {
    auto lhs = value(binary.getLhs());
    auto rhs = value(binary.getRhs());
    auto type = resultType();
    if (failed(lhs) || failed(rhs) || failed(type))
      return failure();
    static const llvm::StringMap<StringRef> operators = {
        {"add", "+"}, {"sub", "-"}, {"mul", "*"},
        {"and", "&"}, {"or", "|"}, {"xor", "^"}};
    const StringRef opcode = binary.getOpcode();
    std::string expression;
    if (StringRef symbol = operators.lookup(opcode); !symbol.empty())
      expression = "(" + *lhs + " " + symbol.str() + " " + *rhs + ")";
    else if (opcode == "udiv" || opcode == "urem")
      expression = "gfsim::" + opcode.str() + "(" + *lhs + ", " + *rhs + ")";
    else
      expression = "pyc_" + opcode.str() + "(" + *lhs + ", " + *rhs + ")";
    define(binary.getResult(), *type, expression);
    return success();
  }
  if (auto compare = dyn_cast<ac::BitsCompareOp>(op)) {
    auto lhs = value(compare.getLhs());
    auto rhs = value(compare.getRhs());
    if (failed(lhs) || failed(rhs))
      return failure();
    static const llvm::StringMap<StringRef> helpers = {
        {"eq", "pyc_eq"}, {"case_eq", "pyc_eq"}, {"ne", "pyc_ne"},
        {"ult", "pyc_ult"}, {"ule", "pyc_ule"}, {"ugt", "pyc_ugt"},
        {"uge", "pyc_uge"}, {"slt", "pyc_slt"}, {"sle", "pyc_sle"},
        {"sgt", "pyc_sgt"}, {"sge", "pyc_sge"}};
    StringRef helper = helpers.lookup(compare.getPredicate());
    if (helper.empty())
      return compare.emitOpError() << "unsupported comparison predicate";
    define(compare.getResult(), "pyc_bit",
           helper.str() + "(" + *lhs + ", " + *rhs + ")");
    return success();
  }
  if (auto select = dyn_cast<ac::BitsSelectOp>(op)) {
    auto condition = value(select.getCondition());
    auto yes = value(select.getTrueValue());
    auto no = value(select.getFalseValue());
    auto type = resultType();
    if (failed(condition) || failed(yes) || failed(no) || failed(type))
      return failure();
    define(select.getResult(), *type,
           "pyc_choose(" + *condition + ", " + *yes + ", " + *no + ")");
    return success();
  }
  if (auto concat = dyn_cast<ac::BitsConcatOp>(op)) {
    auto type = resultType();
    if (failed(type))
      return failure();
    std::string expression;
    for (Value part : concat.getInputs()) {
      auto operand = value(part);
      if (failed(operand))
        return failure();
      expression = expression.empty()
                       ? *operand
                       : "gfsim::concat(" + expression + ", " + *operand + ")";
    }
    define(concat.getResult(), *type, expression);
    return success();
  }
  if (auto extract = dyn_cast<ac::BitsExtractOp>(op)) {
    auto input = value(extract.getInput());
    auto low = emitter.unsignedInteger(extract.getLow(), extract);
    auto resultWidth = emitter.width(extract.getResult().getType(), extract);
    if (failed(input) || failed(low) || failed(resultWidth))
      return failure();
    define(extract.getResult(), "gfsim::Bits<" + std::to_string(*resultWidth) + ">",
           "gfsim::extract<" + std::to_string(*resultWidth) + ">(" + *input +
               ", " + std::to_string(*low) + ")");
    return success();
  }
  if (auto resize = dyn_cast<ac::BitsResizeOp>(op)) {
    auto input = value(resize.getInput());
    auto resultWidth = emitter.width(resize.getResult().getType(), resize);
    if (failed(input) || failed(resultWidth))
      return failure();
    StringRef mode = resize.getMode();
    if (mode != "trunc" && mode != "zext" && mode != "sext")
      return resize.emitOpError() << "unsupported resize mode";
    define(resize.getResult(), "gfsim::Bits<" + std::to_string(*resultWidth) + ">",
           "gfsim::" + mode.str() + "<" + std::to_string(*resultWidth) + ">(" +
               *input + ")");
    return success();
  }
  if (auto create = dyn_cast<ac::StructCreateOp>(op)) {
    auto type = resultType();
    if (failed(type))
      return failure();
    std::string expression = *type + "{";
    for (auto [index, field] : llvm::enumerate(create.getValues())) {
      auto operand = value(field);
      if (failed(operand))
        return failure();
      if (index != 0)
        expression += ", ";
      expression += *operand;
    }
    define(create.getResult(), *type, expression + "}");
    return success();
  }
  if (auto get = dyn_cast<ac::StructGetOp>(op)) {
    auto record = value(get.getValue());
    auto type = resultType();
    auto field = legal(get.getField(), get);
    if (failed(record) || failed(type) || failed(field))
      return failure();
    define(get.getResult(), *type, "(" + *record + ")." + *field);
    return success();
  }
  if (auto set = dyn_cast<gfir::StructSetOp>(op)) {
    auto record = value(set.getRecord());
    auto replacement = value(set.getValue());
    auto type = resultType();
    if (failed(record) || failed(replacement) || failed(type))
      return failure();
    const std::string name = "pyc_v" + std::to_string(next_++);
    out << "    " << *type << ' ' << name << " = " << *record << ";\n";
    std::string destination = name;
    for (Attribute raw : set.getFields()) {
      auto field = legal(cast<StringAttr>(raw).getValue(), set);
      if (failed(field))
        return failure();
      destination += "." + *field;
    }
    out << "    " << destination << " = " << *replacement << ";\n";
    expressions_[set.getResult()] = name;
    return success();
  }
  return op->emitOpError() << "operation is not supported by structured flow";
}

LogicalResult BodyEmitter::emit() {
  if (!rule && !method) {
    for (Operation &op : definition.op.getBody().front()) {
      if (isa<gfir::VarOp, gfir::RuleOp, gfir::MethodOp, gfir::InstanceOp,
              gfir::YieldOp>(op))
        continue;
      if (op.getNumResults() != 0 || isa<gfir::CallOp>(op)) {
        if (failed(materialize(&op)))
          return failure();
        continue;
      }
      return op.emitOpError() << "module graph operation is not supported";
    }
    return success();
  }
  Block &orderedBody = rule ? rule->op.getBody().front()
                            : method->op.getBody().front();
  for (Operation &op : orderedBody) {
    if (auto yield = dyn_cast<gfir::YieldOp>(op)) {
      for (auto [index, result] : llvm::enumerate(yield.getValues())) {
        auto expression = value(result);
        if (failed(expression))
          return failure();
        out << "    "
            << (rule ? rule->function + "_result_" + std::to_string(index)
                     : "pyc_output_" + std::to_string(index))
            << " = " << *expression << ";\n";
      }
      continue;
    }
    if (auto write = dyn_cast<gfir::WriteOp>(op)) {
      if (failed(emitWrite(write)))
        return failure();
      continue;
    }
    if (auto effect = dyn_cast<gfir::EffectOp>(op)) {
      if (failed(emitEffect(effect)))
        return failure();
      continue;
    }
    if (auto guard = dyn_cast<gfir::GuardOp>(op)) {
      auto predicate = value(guard.getPredicate());
      if (failed(predicate))
        return failure();
      out << "    if (!(" << *predicate << ").toBool()) return false;\n";
      continue;
    }
    if (op.getNumResults() != 0 || isa<gfir::CallOp>(op)) {
      if (failed(materialize(&op)))
        return failure();
      continue;
    }
    return op.emitOpError() << "statement is not supported by structured flow";
  }
  return success();
}

LogicalResult StructuredEmitter::prepare() {
  for (gfir::ModuleOp module : program.definitions) {
    DefinitionFacts facts;
    facts.op = module;
    auto name = qualified(module.getSymName(), module, true);
    if (failed(name))
      return failure();
    facts.type = *name;
    auto inputNames = module.getInputNames();
    for (auto [index, argument] :
         llvm::enumerate(module.getBody().front().getArguments())) {
      if (isa<ac::ModuleRefType>(argument.getType())) {
        auto formal = legal(cast<StringAttr>(inputNames[index]).getValue(), module);
        if (failed(formal))
          return failure();
        facts.formalMembers[argument] = "pyc_formal_" + *formal;
        continue;
      }
      auto member = legal(cast<StringAttr>(inputNames[index]).getValue(), module);
      auto inputType = type(argument.getType(), module);
      if (failed(member) || failed(inputType))
        return failure();
      facts.inputMembers.push_back(*member);
      facts.inputTypes.push_back(*inputType);
      facts.inputExpressions[argument] = *member;
    }
    for (auto [index, result] :
         llvm::enumerate(module.getFunctionType().getResults())) {
      auto member = legal(
          cast<StringAttr>(module.getOutputNames()[index]).getValue(), module);
      auto outputType = type(result, module);
      if (failed(member) || failed(outputType))
        return failure();
      facts.outputMembers.push_back(*member);
      facts.outputTypes.push_back(*outputType);
    }
    definitionIndices_[module] = definitions_.size();
    for (Operation &op : module.getBody().front()) {
      if (auto variable = dyn_cast<gfir::VarOp>(op)) {
        auto member = legal(variable.getSymName(), variable);
        auto stateType = type(variable.getInitial().getType(), variable);
        if (failed(member) || failed(stateType))
          return failure();
        facts.stateIndices[variable] = facts.states.size();
        facts.states.push_back(
            {variable, "pyc_state_" + *member, *stateType, {}});
      } else if (auto rule = dyn_cast<gfir::RuleOp>(op)) {
        auto function = legal(rule.getSymName(), rule);
        if (failed(function))
          return failure();
        facts.ruleIndices[rule] = facts.rules.size();
        facts.rules.push_back({rule, "pyc_rule_" + *function, {}, {}, {}, {}, {}});
      } else if (auto instance = dyn_cast<gfir::InstanceOp>(op)) {
        auto found = definitionIndices_.find(
            SymbolTable::lookupSymbolIn(package, instance.getCalleeAttr()));
        if (found == definitionIndices_.end())
          return instance.emitOpError()
                 << "child definition must precede its instantiating module";
        auto member = legal(instance.getSymName(), instance);
        if (failed(member))
          return failure();
        facts.childIndices[instance] = facts.children.size();
        facts.children.push_back(
            {instance, found->second, "pyc_child_" + *member});
      } else if (auto method = dyn_cast<gfir::MethodOp>(op)) {
        auto function = legal(method.getSymName(), method);
        if (failed(function))
          return failure();
        facts.methodIndices[method] = facts.methods.size();
        facts.methods.push_back(
            {method, "pyc_method_" + *function, {}, {}, {}});
      } else if (isa<gfir::QueueOp, gfir::MemoryOp>(op)) {
        return op.emitOpError()
               << "structured flow has not implemented this module resource yet";
      }
    }
    definitions_.push_back(std::move(facts));
  }

  // Collect local writers and observations after all state indices exist.
  for (DefinitionFacts &definition : definitions_) {
    for (RuleFacts &rule : definition.rules) {
      uint64_t localObservationBase = 0;
      DenseMap<Value, Value> captures;
      for (auto [argument, capture] :
           llvm::zip(rule.op.getBody().front().getArguments(),
                     rule.op.getCaptures()))
        captures[argument] = capture;
      for (Value capture : rule.op.getCaptures()) {
        if (isa<ac::StateType, ac::ModuleRefType, ac::QueueType,
                ac::PrimitiveType>(capture.getType()) ||
            definition.inputExpressions.contains(capture) ||
            isa_and_nonnull<ac::BitsConstantOp, ac::BitsConstant4Op>(
                capture.getDefiningOp()))
          continue;
        // Rule result members are committed by the declaration-order scheduler
        // only after all Rules run. Until a dependency order exists, do not let
        // another Rule capture a computed result and observe a stale member.
        return rule.op.emitOpError()
               << "Rule captures currently require inputs/literals; cross-Rule result scheduling is not implemented";
      }
      for (Operation &op : rule.op.getBody().front()) {
        if (auto write = dyn_cast<gfir::WriteOp>(op)) {
          auto cell = resolveState(definition, write.getState(), captures);
          if (failed(cell))
            return failure();
          if (!llvm::is_contained((*cell)->writers, rule.op))
            (*cell)->writers.push_back(rule.op);
          if (!llvm::is_contained(rule.touched, *cell))
            rule.touched.push_back(*cell);
        } else if (auto effect = dyn_cast<gfir::EffectOp>(op)) {
          if (effect.getKind() == "assert") {
            ++sourceCheckCount_;
            continue;
          }
          if (!effect->getAttrOfType<DictionaryAttr>("observation_id") ||
              !effect.getSpecAttr())
            return effect.emitOpError()
                   << "observation requires observation_id and spec";
          for (Value observed : effect.getValues()) {
            auto observedWidth = width(observed.getType(), effect);
            if (failed(observedWidth))
              return failure();
            if (*observedWidth > 64)
              return effect.emitOpError()
                     << "flow observations carry at most 64 bits";
          }
          rule.observationOffsets.push_back(localObservationBase);
          rule.observations.push_back(effect);
          localObservationBase += std::max<size_t>(1, effect.getValues().size());
          observationCount_ += std::max<size_t>(1, effect.getValues().size());
        }
      }
    }
    for (MethodFacts &method : definition.methods) {
      DenseMap<Value, Value> captures;
      const unsigned explicitInputs = method.op.getFunctionType().getNumInputs();
      for (auto [argument, capture] : llvm::zip(
               method.op.getBody().front().getArguments().drop_front(explicitInputs),
               method.op.getCaptures()))
        captures[argument] = capture;
      for (Value capture : method.op.getCaptures()) {
        if (isa<ac::StateType, ac::ModuleRefType, ac::QueueType,
                ac::PrimitiveType>(capture.getType()) ||
            definition.inputExpressions.contains(capture) ||
            isa_and_nonnull<ac::BitsConstantOp, ac::BitsConstant4Op>(
                capture.getDefiningOp()))
          continue;
        return method.op.emitOpError()
               << "method captures currently support module inputs and literals";
      }
      for (Operation &op : method.op.getBody().front()) {
        if (auto write = dyn_cast<gfir::WriteOp>(op)) {
          auto cell = resolveState(definition, write.getState(), captures);
          if (failed(cell))
            return failure();
          if (!llvm::is_contained(method.touched, *cell))
            method.touched.push_back(*cell);
        } else if (isa<gfir::EffectOp>(op)) {
          return op.emitOpError()
                 << "effects inside methods are not implemented yet";
        }
      }
    }
    for (RuleFacts &rule : definition.rules) {
      DenseSet<Operation *> active;
      if (failed(collectTransactionCells(
              definition, rule.op, {}, active, rule.transactionCells,
              rule.written)))
        return failure();
      for (StateFacts *state : rule.written)
        if (!llvm::is_contained(state->writers, rule.op))
          state->writers.push_back(rule.op);
    }
  }
  for (DefinitionFacts &definition : definitions_) {
    if (definition.op != definitions_[program.rootIndex].op &&
        llvm::any_of(definition.rules, [](const RuleFacts &rule) {
          return !rule.observations.empty();
        }))
      return definition.op.emitOpError()
             << "observations on child occurrences are not implemented yet";
    for (StateFacts &state : definition.states)
      if (state.writers.size() > 1)
        return state.op.emitOpError()
               << "structured flow does not yet implement multi-writer state logs";
  }
  return success();
}

LogicalResult StructuredEmitter::collectTransactionCells(
    DefinitionFacts &owner, Operation *ordered, StringRef object,
    DenseSet<Operation *> &active, SmallVectorImpl<std::string> &cells,
    SmallVectorImpl<StateFacts *> &writes) {
  if (!active.insert(ordered).second)
    return ordered->emitOpError() << "recursive structured method call";
  llvm::scope_exit leave([&] { active.erase(ordered); });
  Block *body = nullptr;
  DenseMap<Value, Value> captures;
  if (auto rule = dyn_cast<gfir::RuleOp>(ordered)) {
    body = &rule.getBody().front();
    for (auto [argument, capture] :
         llvm::zip(body->getArguments(), rule.getCaptures()))
      captures[argument] = capture;
  } else if (auto method = dyn_cast<gfir::MethodOp>(ordered)) {
    body = &method.getBody().front();
    const unsigned explicitInputs = method.getFunctionType().getNumInputs();
    for (auto [argument, capture] : llvm::zip(
             body->getArguments().drop_front(explicitInputs), method.getCaptures()))
      captures[argument] = capture;
  } else {
    return ordered->emitOpError() << "expected a Rule or Method";
  }
  auto addState = [&](Value handle) -> LogicalResult {
    auto state = resolveState(owner, handle, captures);
    if (failed(state))
      return failure();
    StringRef suffix =
        StringRef((*state)->member).drop_front(StringRef("pyc_state_").size());
    std::string cell = object.empty()
                           ? (*state)->member
                           : object.str() + "->pyc_cell_" + suffix.str() + "()";
    if (!llvm::is_contained(cells, cell))
      cells.push_back(std::move(cell));
    return success();
  };
  for (Operation &op : *body) {
    if (auto read = dyn_cast<gfir::ReadOp>(op)) {
      if (failed(addState(read.getState())))
        return failure();
      continue;
    }
    if (auto write = dyn_cast<gfir::WriteOp>(op)) {
      if (failed(addState(write.getState())))
        return failure();
      auto state = resolveState(owner, write.getState(), captures);
      if (failed(state))
        return failure();
      if (!llvm::is_contained(writes, *state))
        writes.push_back(*state);
      continue;
    }
    auto call = dyn_cast<gfir::CallOp>(op);
    if (!call)
      continue;
    if (!call.getInterfaceAttr())
      return call.emitOpError() << "module evaluation is invalid in a transaction";
    DefinitionFacts *target = &owner;
    std::string receiver = object.str();
    if (!call.getSelfAttr()) {
      auto resolved = definitionForRef(call.getReceiver().getType(), call);
      if (failed(resolved))
        return failure();
      target = *resolved;
      auto expression = receiverExpression(
          owner, call.getReceiver(), captures, object);
      if (failed(expression))
        return failure();
      receiver = *expression;
    }
    auto *symbol = SymbolTable::lookupSymbolIn(target->op, call.getInterfaceAttr());
    auto found = target->methodIndices.find(symbol);
    if (found == target->methodIndices.end())
      return call.emitOpError() << "called method is not defined by the receiver";
    if (failed(collectTransactionCells(
            *target, target->methods[found->second].op, receiver, active, cells,
            writes)))
      return failure();
  }
  return success();
}

LogicalResult StructuredEmitter::emitRule(DefinitionFacts &definition,
                                          RuleFacts &rule,
                                          llvm::raw_ostream &out) {
  out << "  bool " << rule.function << "(";
  bool first = true;
  for (auto [index, capture] : llvm::enumerate(rule.op.getCaptures())) {
    if (isa<ac::StateType, ac::ModuleRefType, ac::QueueType, ac::PrimitiveType>(
            capture.getType()))
      continue;
    auto captureType = type(capture.getType(), rule.op);
    if (failed(captureType))
      return failure();
    if (!first)
      out << ", ";
    first = false;
    out << "const " << *captureType << " &pyc_capture_" << index;
  }
  out << ") {\n";
  for (unsigned index = 0; index < rule.op.getFunctionType().getNumResults();
       ++index)
    out << "    " << rule.function << "_result_" << index << " = {};\n";
  for (const std::string &cell : rule.transactionCells)
    out << "    " << cell << ".cand = " << cell << ".q;\n    " << cell
        << ".open = false;\n";
  out << "    const bool pyc_fired = [&]() -> bool {\n";
  {
    std::string text;
    llvm::raw_string_ostream body(text);
    BodyEmitter emitter(*this, definition, rule, body);
    if (failed(emitter.emit()))
      return failure();
    body.flush();
    out << text;
  }
  out << "    return true;\n    }();\n";
  for (const std::string &cell : rule.transactionCells)
    out << "    if (pyc_fired && " << cell << ".open) {\n      " << cell
        << ".pending = " << cell << ".cand;\n      " << cell
        << ".pendingOpen = true;\n    }\n    " << cell << ".open = false;\n";
  out << "    return pyc_fired;\n  }\n";
  return success();
}

LogicalResult StructuredEmitter::emitMethod(DefinitionFacts &definition,
                                            MethodFacts &method,
                                            llvm::raw_ostream &out) {
  out << "  bool " << method.function << "(";
  bool first = true;
  for (auto [index, input] :
       llvm::enumerate(method.op.getFunctionType().getInputs())) {
    auto inputType = type(input, method.op);
    if (failed(inputType))
      return failure();
    if (!first)
      out << ", ";
    first = false;
    out << "const " << *inputType << " &pyc_argument_" << index;
  }
  for (auto [index, result] :
       llvm::enumerate(method.op.getFunctionType().getResults())) {
    auto resultType = type(result, method.op);
    if (failed(resultType))
      return failure();
    if (!first)
      out << ", ";
    first = false;
    out << *resultType << " &pyc_output_" << index;
  }
  out << ") {\n";
  for (unsigned index = 0; index < method.op.getFunctionType().getNumResults();
       ++index)
    out << "    pyc_output_" << index << " = {};\n";
  {
    std::string text;
    llvm::raw_string_ostream body(text);
    BodyEmitter emitter(*this, definition, method, body);
    if (failed(emitter.emit()))
      return failure();
    body.flush();
    out << text;
  }
  out << "    return true;\n  }\n";
  return success();
}

LogicalResult StructuredEmitter::emitDefinition(DefinitionFacts &definition,
                                                llvm::raw_ostream &out) {
  gfir::ModuleOp module = definition.op;
  SmallVector<StringRef> components;
  StringRef(definition.type).drop_front(2).split(components, "::");
  for (StringRef component : ArrayRef<StringRef>(components).drop_back())
    out << "namespace " << component << " {\n";
  const StringRef name = components.back();
  out << "class " << name << " final : public pyc_flow_module {\npublic:\n"
      << "  explicit " << name
      << "(std::string name, gfsim::flow::SimSystem *system = nullptr)\n"
      << "      : pyc_flow_module(std::move(name), system) {}\n";
  for (auto [type, member] :
       llvm::zip(definition.inputTypes, definition.inputMembers))
    out << "  " << type << ' ' << member << "{};\n";
  for (auto [type, member] :
       llvm::zip(definition.outputTypes, definition.outputMembers))
    out << "  " << type << ' ' << member << "{};\n";
  for (Value argument : module.getBody().front().getArguments()) {
    auto ref = dyn_cast<ac::ModuleRefType>(argument.getType());
    if (!ref)
      continue;
    auto target = qualified(ref.getModule().getValue(), module, true);
    if (failed(target))
      return failure();
    const std::string &formal = definition.formalMembers.lookup(argument);
    StringRef suffix = StringRef(formal).drop_front(StringRef("pyc_formal_").size());
    out << "  void pyc_bind_" << suffix << "(" << *target << " &object) { "
        << formal << " = &object; }\n"
        << "  " << *target << " *" << formal << "_ptr() { return " << formal
        << "; }\n";
  }
  for (StateFacts &state : definition.states) {
    StringRef suffix = StringRef(state.member).drop_front(StringRef("pyc_state_").size());
    out << "  pyc_cell<" << state.type << "> &pyc_cell_" << suffix
        << "() { return " << state.member << "; }\n";
  }
  out << "  void pyc_clear_candidates() {\n";
  for (StateFacts &state : definition.states)
    out << "    " << state.member << ".open = false;\n    " << state.member
        << ".pendingOpen = false;\n";
  for (ChildFacts &child : definition.children)
    out << "    " << child.member << "->pyc_clear_candidates();\n";
  out << "  }\n";
  out << "  void Build() override {\n    SetObjectCapacity("
      << definition.children.size() << ");\n";
  for (ChildFacts &child : definition.children) {
    DefinitionFacts &callee = definitions_[child.callee];
    out << "    " << child.member << " = std::make_shared<" << callee.type
        << ">(" << quoted(child.op.getSymName()) << ", GetSim());\n"
        << "    AddSubmodule(" << child.member << ");\n"
        << "    " << child.member
        << "->pyc_bind(pyc_sink_, pyc_instance_ + \"/\" + "
        << child.member << "->Name(), 0);\n";
  }
  DenseMap<Value, Value> noCaptures;
  for (ChildFacts &child : definition.children) {
    DefinitionFacts &callee = definitions_[child.callee];
    unsigned parameter = 0;
    for (Value argument : callee.op.getBody().front().getArguments()) {
      if (!isa<ac::ModuleRefType>(argument.getType()))
        continue;
      if (parameter >= child.op.getParams().size())
        return child.op.emitOpError() << "missing instance formal binding";
      auto receiver = receiverExpression(
          definition, child.op.getParams()[parameter++], noCaptures);
      if (failed(receiver))
        return failure();
      const std::string &formal = callee.formalMembers.lookup(argument);
      StringRef suffix = StringRef(formal).drop_front(StringRef("pyc_formal_").size());
      out << "    " << child.member << "->pyc_bind_" << suffix << "(*"
          << *receiver << ");\n";
    }
    if (parameter != child.op.getParams().size())
      return child.op.emitOpError() << "too many instance formal bindings";
  }
  out << "    BuildInnerQueues();\n    BuildChildren();\n  }\n"
      << "  void Work() override {\n    if (static_cast<gfsim::flow::SimModule *>(this)->Parent() == nullptr) pyc_clear_candidates();\n"
      << "    pyc_begin_round();\n";
  BodyEmitter graph(*this, definition, out);
  for (RuleFacts &rule : definition.rules) {
    SmallVector<std::string> arguments;
    for (Value capture : rule.op.getCaptures()) {
      if (isa<ac::StateType, ac::ModuleRefType, ac::QueueType,
              ac::PrimitiveType>(capture.getType()))
        continue;
      auto expression = graph.value(capture);
      if (failed(expression))
        return failure();
      arguments.push_back(*expression);
    }
    out << "    (void)" << rule.function << "(";
    llvm::interleaveComma(arguments, out);
    out << ");\n";
  }
  if (failed(graph.emit()))
    return failure();
  auto yield = dyn_cast<gfir::YieldOp>(module.getBody().front().getTerminator());
  if (!yield)
    return module.emitOpError() << "module requires a gfir.yield terminator";
  for (auto [index, result] : llvm::enumerate(yield.getValues())) {
    auto expression = graph.value(result);
    if (failed(expression))
      return failure();
    out << "    " << definition.outputMembers[index] << " = " << *expression
        << ";\n";
  }
  // A child with autonomous Rules still needs Work even when its outputs are
  // not read through a module-evaluation call. Avoid double-running children
  // whose Work was already demanded by the graph.
  for (ChildFacts &child : definition.children) {
    bool evaluated = llvm::any_of(module.getBody().front(), [&](Operation &op) {
      auto call = dyn_cast<gfir::CallOp>(op);
      return call && !call.getInterfaceAttr() && call.getReceiver() &&
             call.getReceiver().getDefiningOp() == child.op;
    });
    if (!evaluated)
      out << "    " << child.member << "->Work();\n";
  }
  out << "  }\n"
      << "  void Xfer() override {\n    pyc_publish_failure();\n"
      << "    if (pyc_failed()) return;\n";
  for (StateFacts &state : definition.states)
    out << "    if (" << state.member << ".pendingOpen) " << state.member
        << ".q = " << state.member << ".pending;\n    " << state.member
        << ".pendingOpen = false;\n    " << state.member << ".open = false;\n";
  for (ChildFacts &child : definition.children)
    out << "    " << child.member << "->Xfer();\n";
  out << "    pyc_commit_events();\n  }\n"
      << "  void Reset() override {\n    pyc_begin_round();\n";
  for (StateFacts &state : definition.states) {
    auto initialValue = initial(state);
    if (failed(initialValue))
      return failure();
    out << "    " << state.member << ".q = " << *initialValue << ";\n    "
        << state.member << ".cand = " << state.member << ".q;\n    "
        << state.member << ".pending = " << state.member << ".q;\n    "
        << state.member << ".open = false;\n    " << state.member
        << ".pendingOpen = false;\n";
  }
  out << "    ResetChildren();\n  }\n"
      << "  void ReportStat() override { ReportChildren(); }\n";
  for (RuleFacts &rule : definition.rules)
    if (failed(emitRule(definition, rule, out)))
      return failure();
  for (MethodFacts &method : definition.methods)
    if (failed(emitMethod(definition, method, out)))
      return failure();
  out << "private:\n";
  for (RuleFacts &rule : definition.rules)
    for (auto [index, result] :
         llvm::enumerate(rule.op.getFunctionType().getResults())) {
      auto resultType = type(result, rule.op);
      if (failed(resultType))
        return failure();
      out << "  " << *resultType << ' ' << rule.function << "_result_" << index
          << "{};\n";
    }
  for (ChildFacts &child : definition.children)
    out << "  std::shared_ptr<" << definitions_[child.callee].type << "> "
        << child.member << ";\n";
  for (Value argument : module.getBody().front().getArguments()) {
    auto ref = dyn_cast<ac::ModuleRefType>(argument.getType());
    if (!ref)
      continue;
    auto target = qualified(ref.getModule().getValue(), module, true);
    if (failed(target))
      return failure();
    out << "  " << *target << " *" << definition.formalMembers.lookup(argument)
        << " = nullptr;\n";
  }
  for (StateFacts &state : definition.states)
    out << "  pyc_cell<" << state.type << "> " << state.member << ";\n";
  out << "};\n";
  for (size_t index = 1; index < components.size(); ++index)
    out << "} // namespace\n";
  return success();
}

FailureOr<std::string> StructuredEmitter::observationMetadata() {
  std::string text;
  llvm::raw_string_ostream out(text);
  out << "inline std::span<const pyc_flow_observation> "
         "pyc_observation_metadata() {\n";
  if (observationCount_ == 0) {
    out << "  return {};\n}\n";
    return text;
  }
  out << "  static const pyc_flow_observation entries[] = {\n";
  uint64_t ordinal = 0;
  for (DefinitionFacts &definition : definitions_) {
    for (RuleFacts &rule : definition.rules) {
      for (gfir::EffectOp effect : rule.observations) {
        auto identity = effect->getAttrOfType<DictionaryAttr>("observation_id");
        auto registration = emissionMetadataJson(identity.get("registration"), effect);
        auto spec = emissionMetadataJson(effect.getSpecAttr(), effect);
        Builder builder(effect.getContext());
        auto siteIdentity = builder.getDictionaryAttr(
            {builder.getNamedAttr("site", identity.get("site")),
             builder.getNamedAttr("invocation", identity.get("invocation")),
             builder.getNamedAttr("ordinal", identity.get("ordinal"))});
        auto site = emissionMetadataJson(siteIdentity, effect);
        if (failed(registration) || failed(site) || failed(spec))
          return failure();
        auto report = effect.getSpecAttr().getAs<StringAttr>("name");
        const size_t count = std::max<size_t>(1, effect.getValues().size());
        for (size_t lane = 0; lane < count; ++lane, ++ordinal)
          out << "    {" << ordinal << ", " << quoted(effect.getKind())
              << ", " << quoted("root") << ", " << quoted(*registration)
              << ", " << quoted(*site) << ", " << quoted(*spec) << ", "
              << (effect.getValues().empty() ? "false" : "true") << ", "
              << quoted(report ? report.getValue() : StringRef()) << ", "
              << lane << ", " << count << "},\n";
      }
    }
  }
  out << "  };\n  return entries;\n}\n";
  return text;
}

LogicalResult StructuredEmitter::emitDut(DefinitionFacts &root,
                                         llvm::raw_ostream &out) {
  auto policy = program.root.getExecutionPolicyAttr();
  StringRef reset = "strict";
  if (policy)
    if (auto attr = policy.getAs<StringAttr>("reset"))
      reset = attr.getValue();
  out << "inline constexpr std::string_view pyc_reset_semantics = "
      << quoted(reset) << ";\n"
      << "class pyc_dut final {\npublic:\n  struct Inputs {\n";
  for (auto [type, member] : llvm::zip(root.inputTypes, root.inputMembers))
    out << "    " << type << ' ' << member << "{};\n";
  out << "  };\n  struct Outputs {\n";
  for (auto [type, member] : llvm::zip(root.outputTypes, root.outputMembers))
    out << "    " << type << ' ' << member << "{};\n";
  out << "  };\n"
      << "  pyc_dut() : root_(std::make_shared<pyc_root>(\"root\", &system_)) {\n"
      << "    root_->pyc_bind(&sink_, \"root\", 0);\n"
      << "    system_.AddModule(root_);\n    system_.Build();\n  }\n"
      << "  pyc_dut(const pyc_dut &) = delete;\n"
      << "  pyc_dut &operator=(const pyc_dut &) = delete;\n"
      << "  void drive(const Inputs &inputs) {\n";
  for (StringRef member : root.inputMembers)
    out << "    root_->" << member << " = inputs." << member << ";\n";
  out << "  }\n  Outputs sample() const { return {";
  llvm::interleaveComma(root.outputMembers, out, [&](StringRef member) {
    out << "root_->" << member;
  });
  out << "}; }\n"
      << "  bool evaluate(bool check) {\n    root_->Work();\n"
      << "    if (check) root_->pyc_publish_failure();\n"
      << "    return !check || !failed();\n  }\n"
      << "  bool step() { system_.Step(); return !failed(); }\n"
      << "  bool failed() const { return sink_.failed; }\n"
      << "  const pyc_flow_failure &failure() const { return sink_.failure; }\n"
      << "  std::vector<pyc_flow_event> take_events() {\n"
      << "    return std::exchange(sink_.staged, {});\n  }\n"
      << "  gfsim::flow::SimSystem &system() { return system_; }\n"
      << "private:\n  gfsim::flow::SimSystem system_;\n"
      << "  pyc_flow_sink sink_;\n  std::shared_ptr<pyc_root> root_;\n};\n";
  return success();
}

FailureOr<FinalCppSourceParts> StructuredEmitter::run() {
  if (failed(prepare()))
    return failure();
  DefinitionFacts &root = definitions_[program.rootIndex];
  FinalCppSourceParts parts;
  parts.rootCppName = root.type;
  parts.sourceCheckCount = sourceCheckCount_;
  parts.simulationConfig =
      "{\"deadlock_window\":null,\"max_domain_cycles\":{},"
      "\"max_ticks\":9223372036854775807,"
      "\"schema\":\"pycircuit-model-config\",\"version\":\"1\"}\n";
  parts.supportHeader = flowSupportText().str();
  parts.supportHeader +=
      "\ntemplate <class T> struct pyc_cell {\n"
      "  T q{};\n  T cand{};\n  bool open = false;\n"
      "  T pending{};\n  bool pendingOpen = false;\n};\n";

  llvm::DenseSet<DictionaryAttr> owners;
  for (DefinitionFacts &definition : definitions_) {
    DictionaryAttr owner = definition.op.getSourceOwner();
    if (owners.contains(owner))
      continue;
    auto components = sourceOwnerComponents(
        owner, [&] { return definition.op.emitOpError(); });
    if (failed(components))
      return failure();
    auto header = sourcePathName(
        components->filePath, ".hpp", [&] { return definition.op.emitOpError(); });
    auto source = sourcePathName(
        components->filePath, ".cpp", [&] { return definition.op.emitOpError(); });
    if (failed(header) || failed(source))
      return failure();
    FinalCppSourceGroup group;
    group.sourceOwner = owner;
    group.headerPath = *header;
    group.sourcePath = *source;
    group.header = "#pragma once\n#include \"pycircuit_support.hpp\"\n";
    llvm::StringSet<> includes;
    auto includeOwner = [&](DictionaryAttr required,
                            Operation *site) -> LogicalResult {
      if (required == owner)
        return success();
      auto components = sourceOwnerComponents(
          required, [&] { return site->emitOpError(); });
      if (failed(components))
        return failure();
      auto requiredHeader = sourcePathName(
          components->filePath, ".hpp", [&] { return site->emitOpError(); });
      if (failed(requiredHeader))
        return failure();
      includes.insert(*requiredHeader);
      return success();
    };
    for (DefinitionFacts &candidate : definitions_) {
      if (candidate.op.getSourceOwner() != owner)
        continue;
      for (ChildFacts &child : candidate.children) {
        DefinitionFacts &callee = definitions_[child.callee];
        if (failed(includeOwner(callee.op.getSourceOwner(), child.op)))
          return failure();
      }
      // A formal's target type is referenced even when this definition owns no
      // local instance of it. Its declaration must reach this source group.
      for (Value argument : candidate.op.getBody().front().getArguments()) {
        auto ref = dyn_cast<ac::ModuleRefType>(argument.getType());
        if (!ref)
          continue;
        auto found = definitionIndices_.find(SymbolTable::lookupSymbolIn(
            package, ref.getModule().getValue()));
        if (found == definitionIndices_.end())
          return candidate.op.emitOpError()
                 << "formal target definition is not in the structured closure";
        if (failed(includeOwner(
                definitions_[found->second].op.getSourceOwner(), candidate.op)))
          return failure();
      }
    }
    for (const auto &include : includes)
      group.header += "#include \"" + include.getKey().str() + "\"\n";
    {
      llvm::raw_string_ostream out(group.header);
      for (DefinitionFacts &candidate : definitions_)
        if (candidate.op.getSourceOwner() == owner &&
            failed(emitDefinition(candidate, out)))
          return failure();
      out.flush();
    }
    group.source = "#include \"" + group.headerPath + "\"\n";
    owners.insert(owner);
    if (definition.op == root.op)
      parts.rootHeaderPath = group.headerPath;
    parts.sourceGroups.push_back(std::move(group));
  }
  for (const auto &group : parts.sourceGroups)
    if (group.sourceOwner == root.op.getSourceOwner())
      parts.rootHeaderPath = group.headerPath;
  parts.systemHeader = "#pragma once\n#include \"" + parts.rootHeaderPath +
                       "\"\nusing pyc_root = " + parts.rootCppName + ";\n";
  auto metadata = observationMetadata();
  if (failed(metadata))
    return failure();
  parts.systemHeader += *metadata;
  {
    llvm::raw_string_ostream out(parts.systemHeader);
    if (failed(emitDut(root, out)))
      return failure();
    out.flush();
  }
  if (program.root.getKind() == "system")
    parts.simulationMain = flowSimulationMainText().str();
  return parts;
}

} // namespace

FailureOr<StructuredProgram> analyzeStructuredProgram(ModuleOp package) {
  auto contract = package->getAttrOfType<IntegerAttr>("gfir.contract");
  auto profile = package->getAttrOfType<StringAttr>("gfir.profile");
  if (!contract || contract.getValue() != 1 || !profile ||
      profile.getValue() != "pycircuit-v1")
    return package.emitOpError()
           << "structured flow requires gfir.contract=1 and pycircuit-v1";
  StructuredProgram result;
  result.package = package;
  for (Operation &op : package.getBody()->getOperations()) {
    StringRef name = op.getName().getStringRef();
    if (name.starts_with("sac.") || name == "ac.module.import" ||
        name == "gfir.state" || name == "gfir.state.update")
      return op.emitOpError() << "operation is not part of a structured package";
    if (auto module = dyn_cast<gfir::ModuleOp>(op)) {
      if (module.getDomainsAttr() && module.getDomainsAttr().size() > 1)
        return module.emitOpError() << "structured flow accepts one clock domain";
      result.definitions.push_back(module);
    }
  }
  auto roots = package.getOps<gfir::RootOp>();
  if (!llvm::hasSingleElement(roots))
    return package.emitOpError() << "structured package requires exactly one root";
  result.root = *roots.begin();
  if (result.root.getSystemSamplesAttr())
    return result.root.emitOpError()
           << "structured flow does not yet execute explicit System samples";
  if (auto policy = result.root.getExecutionPolicyAttr();
      policy && (policy.get("profile") || policy.get("state_output")))
    return result.root.emitOpError()
           << "structured flow does not yet emit execution-profile adapters";
  SymbolTable symbols(package);
  auto root = dyn_cast_or_null<gfir::ModuleOp>(
      symbols.lookup(result.root.getCalleeAttr().getValue()));
  if (!root)
    return result.root.emitOpError() << "root callee is not a gfir.module";
  auto found = llvm::find(result.definitions, root);
  result.rootIndex = std::distance(result.definitions.begin(), found);
  if (root.getFunctionType().getNumInputs() != 0 &&
      result.root.getKind() == "system")
    return root.emitOpError() << "a closed System root cannot have inputs";
  WalkResult walk = package.walk([&](Operation *op) -> WalkResult {
    if (auto constant = dyn_cast<ac::BitsConstant4Op>(op)) {
      StringRef pattern = constant.getPattern();
      if (pattern.contains('x') || pattern.contains('z') ||
          pattern.contains('X') || pattern.contains('Z'))
        return constant.emitOpError("two-state flow rejects X/Z literals"),
               WalkResult::interrupt();
    }
    if (auto effect = dyn_cast<gfir::EffectOp>(op))
      if (!effect->getParentOfType<gfir::RuleOp>() &&
          !effect->getParentOfType<gfir::MethodOp>())
        return effect.emitOpError("effect must be in a Rule or Method"),
               WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  return result;
}

FailureOr<FinalCppSourceParts>
emitStructuredFlow(ModuleOp package, const StructuredProgram &program) {
  if (program.package != package)
    return package.emitOpError() << "structured analysis belongs to another package";
  if (program.definitions.empty() || program.rootIndex >= program.definitions.size())
    return package.emitOpError() << "structured analysis has no root definition";
  StructuredEmitter emitter(package, program);
  return emitter.run();
}

} // namespace acir::compiler
