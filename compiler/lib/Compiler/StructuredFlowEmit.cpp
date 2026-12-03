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
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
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
  uint64_t observationBase = 0;
};

struct QueueFacts {
  gfir::QueueOp op;
  std::string member;
};

struct MemoryFacts {
  gfir::MemoryOp op;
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

// True when a value is a pure view of the Module's own state and inputs:
// along its operands stand only state reads, combinational operations and
// the Module's inputs, never a call, a Rule result or a branch.
static bool isModuleView(Value value) {
  DenseSet<Operation *> visited;
  SmallVector<Value> work{value};
  while (!work.empty()) {
    Operation *op = work.pop_back_val().getDefiningOp();
    // A block argument is a Module input; a state read stops at its cell.
    if (!op || isa<gfir::ReadOp>(op))
      continue;
    if (!ac::detail::isCombinationalHardwareOperation(op))
      return false;
    if (visited.insert(op).second)
      llvm::append_range(work, op->getOperands());
  }
  return true;
}

struct MethodFacts {
  gfir::MethodOp op;
  std::string function;
  SmallVector<StateFacts *> touched;
  SmallVector<gfir::EffectOp> observations;
  SmallVector<uint64_t> observationOffsets;
  // Captures that are pure views of this Module's own state and inputs.
  // They reach the Method as trailing parameters, each computed by an
  // accessor of the Module when the caller invokes it.
  SmallVector<Value> views;
};

// The call of the accessor of a Method's view, named after the Method.
static std::string viewAccessor(const MethodFacts &method, size_t index) {
  return "pyc_view_" +
         StringRef(method.function).drop_front(StringRef("pyc_method_").size())
             .str() +
         "_" + std::to_string(index) + "()";
}

struct DefinitionFacts {
  gfir::ModuleOp op;
  std::string type;
  SmallVector<std::string> inputMembers, inputTypes;
  SmallVector<std::string> outputMembers, outputTypes;
  SmallVector<StateFacts> states;
  SmallVector<RuleFacts, 0> rules;
  SmallVector<MethodFacts, 0> methods;
  SmallVector<ChildFacts> children;
  SmallVector<QueueFacts> queues;
  DenseMap<Operation *, unsigned> queueIndices;
  SmallVector<MemoryFacts> memories;
  DenseMap<Operation *, unsigned> memoryIndices;
  DenseMap<Operation *, unsigned> stateIndices;
  DenseMap<Operation *, unsigned> ruleIndices;
  DenseMap<Operation *, unsigned> methodIndices;
  DenseMap<Operation *, unsigned> childIndices;
  DenseMap<Value, std::string> formalMembers;
  DenseMap<Value, std::string> inputExpressions;
  // True when the inputs are pointers to the parent's values rather than
  // copies: then inputExpressions dereference them.
  bool borrowedInputs = false;
  // Total observation slots this definition's own rules carry, followed by
  // the recursive total over its child instances.
  uint64_t ownObservations = 0;
  uint64_t totalObservations = 0;
  // Set when every output of the Module is one field of a single helper
  // call's result: that result is then the Module's output storage, and
  // outputFieldOf names the field of each output in it.
  Operation *outputCall = nullptr;
  SmallVector<std::string> outputFieldOf;
};

// One access to a memory port that the evaluation of a Rule may stage: the
// memory, the receiver keys from the Rule's definition to the definition
// that owns the memory, the branch arms on the way, and the access itself.
// A key is "self", a child's member or a formal's member.
struct PortAccess {
  gfir::MemoryOp memory;
  SmallVector<std::string> path;
  bool write = false;
  unsigned port = 0;
  // Iterations of the loops around the access.
  unsigned trip = 1;
  SmallVector<std::pair<Operation *, unsigned>> arms;
  Operation *op = nullptr;
  // The Methods entered from the Rule body to reach it, and the call of the
  // Rule body it descends from: one Method body serves every call site.
  SmallVector<StringRef> via;
  Operation *entry = nullptr;
};

// The memory port accesses of one Rule and the guards at its head.
struct RulePortAccesses {
  SmallVector<Value> guards;
  SmallVector<PortAccess> accesses;
};

// Where a Module's output lives: its own member, or a field of the result
// storage that the Module's helper writes.
static std::string outputAccess(const DefinitionFacts &definition,
                                unsigned index) {
  return definition.outputCall
             ? "pyc_outputs." + definition.outputFieldOf[index]
             : definition.outputMembers[index];
}

class StructuredEmitter;

// Materialize one ordered rule body. SSA values become locals on first use,
// or aliases of a field of a value that lives in storage of its own; guards
// and effects remain statements in their original program order.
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
              ac::PrimitiveType>(capture.getType())) {
        expressions_[argument] = "pyc_capture_" + std::to_string(index);
        addressable_.insert(argument);
      }
    }
  }

  BodyEmitter(StructuredEmitter &emitter, DefinitionFacts &definition,
              MethodFacts &method, llvm::raw_ostream &out)
      : emitter(emitter), definition(definition), method(&method), out(out) {
    const unsigned explicitInputs = method.op.getFunctionType().getNumInputs();
    for (auto [index, argument] :
         llvm::enumerate(method.op.getBody().front().getArguments())) {
      addressable_.insert(argument);
      if (index < explicitInputs) {
        expressions_[argument] = "pyc_argument_" + std::to_string(index);
        continue;
      }
      Value capture = method.op.getCaptures()[index - explicitInputs];
      captures_[argument] = capture;
      auto input = definition.inputExpressions.find(capture);
      if (input != definition.inputExpressions.end())
        expressions_[argument] = input->second;
      // A pure view arrives as its trailing parameter.
      if (llvm::is_contained(method.views, capture))
        expressions_[argument] =
            "pyc_view_" + std::to_string(
                             llvm::find(method.views, capture) -
                             method.views.begin());
    }
  }

  BodyEmitter(StructuredEmitter &emitter, DefinitionFacts &definition,
              func::FuncOp helper, llvm::raw_ostream &out)
      : emitter(emitter), definition(definition), helper(helper), out(out) {
    for (auto [index, argument] :
         llvm::enumerate(helper.getBody().front().getArguments())) {
      expressions_[argument] = "pyc_argument_" + std::to_string(index);
      addressable_.insert(argument);
    }
  }

  BodyEmitter(StructuredEmitter &emitter, DefinitionFacts &definition,
              llvm::raw_ostream &out)
      : emitter(emitter), definition(definition), rule(nullptr), out(out) {
    for (Value argument : definition.op.getBody().front().getArguments()) {
      if (isa<ac::ModuleRefType>(argument.getType()))
        continue;
      // A borrowed input is read through its pointer.
      expressions_[argument] = definition.inputExpressions.at(argument);
      addressable_.insert(argument);
    }
  }

  LogicalResult emit();
  FailureOr<std::string> value(Value value);
  // Store `value` into `destination`. A field update whose only reader is
  // this store lands in the destination itself: the base is stored, then
  // its field is written there, instead of building a temporary.
  LogicalResult store(StringRef destination, Value value);
  // Set for an accessor of a Module: state reads follow the transaction that
  // is current in the Module, like a Rule's or a Method's would.
  bool transactional = false;

private:
  // True for a record assembled or updated only to be stored, and read by
  // exactly one return, yield or step: the store of that value writes its
  // destination directly, so the value is left to that store instead of
  // being materialized as a temporary.
  bool deferredUpdate(Operation &op) const {
    if (op.getNumResults() != 1 ||
        !isa<gfir::StructSetOp, gfir::TableSetOp, ac::StructCreateOp>(&op) ||
        !op.getResult(0).hasOneUse())
      return false;
    return isa<func::ReturnOp, gfir::YieldOp, gfir::StepOp>(
        *op.getResult(0).getUsers().begin());
  }
  LogicalResult materialize(Operation *op);
  LogicalResult emitValue(Operation *op);
  LogicalResult emitRead(gfir::ReadOp read);
  LogicalResult emitWrite(gfir::WriteOp write);
  LogicalResult emitEffect(gfir::EffectOp effect);
  LogicalResult emitIf(gfir::IfOp branch);
  LogicalResult emitLoop(gfir::LoopOp loop);
  LogicalResult emitTableMap(ac::TableMapOp map);
  LogicalResult emitTableMatch(ac::TableMatchOp match);
  LogicalResult emitTableChoose(ac::TableChooseOp choose);
  FailureOr<StateFacts *> state(Value handle);
  FailureOr<std::string> stateValue(StateFacts *state);
  SmallVector<gfir::EffectOp> &observations();
  SmallVector<uint64_t> &observationOffsets();
  void define(Value result, StringRef expression);
  void define(Value result, StringRef type, StringRef expression);
  // Declare `result` in a writable variable of this body, copy-initialized
  // from `initializer` when one is given.
  std::string declareVariable(Value result, StringRef type,
                              StringRef initializer = {});
  // The variable that an update of `record` may rewrite in place, or empty
  // when the update needs a copy of its own.
  std::optional<std::string> ownedVariable(Value record);
  // An if whose both arms only update one value merges in place: the result
  // starts as a copy of that value and each arm writes its fields into it,
  // in program order. updateChain tells whether an arm's value is such a
  // chain; while the arm is emitted, chain_ holds its ops and paths_ maps
  // every value of the chain to where it lives inside the result.
  static Value updateBase(Value value);
  bool updateChain(Value result, Value root, DenseSet<Operation *> &ops);
  LogicalResult emitChainOp(Operation *op);
  // Where a value of the chain being emitted lives inside the result.
  FailureOr<std::string> place(Value record, Operation *site);
  const DenseSet<Operation *> *chain_ = nullptr;
  DenseMap<Value, std::string> paths_;
  // An expression that names storage for `value`, to bind a reference to:
  // its own when it lives in a variable, a parameter or a member, and a
  // fresh copy otherwise.
  FailureOr<std::string> lvalue(Value value, Operation *site);

  StructuredEmitter &emitter;
  DefinitionFacts &definition;
  RuleFacts *rule = nullptr;
  MethodFacts *method = nullptr;
  func::FuncOp helper;
  llvm::raw_ostream &out;
  DenseMap<Value, Value> captures_;
  DenseMap<Value, std::string> expressions_;
  // Values declared ahead and assigned at first use.
  DenseMap<Value, std::function<LogicalResult()>> pending_;
  // Values whose expression is a variable, a parameter or a member: storage
  // that stays valid, unlike a literal or a function result.
  DenseSet<Value> addressable_;
  // Values that live in a writable variable of this body, and the loop depth
  // at which each was declared.
  DenseSet<Value> locals_;
  DenseMap<Value, unsigned> depth_;
  unsigned loopDepth_ = 0;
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
    if (auto record = dyn_cast<ac::StructType>(type))
      return qualified(record.getName().getValue(), site, true);
    if (auto enumeration = dyn_cast<ac::EnumType>(type)) {
      auto declaration = analysis.lookupEnum(enumeration);
      if (!declaration)
        return site->emitOpError() << "enum declaration is unresolved";
      return qualified(declaration.getSymName(), site, true);
    }
    return site->emitOpError() << "type is not supported by structured flow";
  }

  FailureOr<uint64_t> width(Type value, Operation *site) {
    auto bits = dyn_cast<ac::BitsType>(value);
    if (!bits)
      return site->emitOpError() << "expected a Bits value";
    if (auto literal = bits.getLiteralWidth()) {
      uint64_t result;
      if (literal.getCanonicalValue().getAsInteger(10, result) || result == 0)
        return site->emitOpError() << "expected a positive 64-bit width";
      return result;
    }
    return unsignedInteger(bits.getWidth(), site);
  }

  FailureOr<SmallVector<uint64_t>> extents(ac::TableType table,
                                            Operation *site) {
    SmallVector<uint64_t> result;
    for (Attribute raw : table.getShape()) {
      auto extent = unsignedInteger(cast<ac::StaticExprAttr>(raw), site);
      if (failed(extent))
        return failure();
      if (*extent == 0)
        return site->emitOpError() << "table extent must be nonzero";
      result.push_back(*extent);
    }
    return result;
  }

  FailureOr<llvm::APInt> integer(Attribute expression,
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

  FailureOr<std::string> helperName(FlatSymbolRefAttr symbol, Operation *site) {
    Operation *callee = SymbolTable::lookupSymbolIn(package, symbol);
    auto found = helperNames_.find(callee);
    if (found == helperNames_.end())
      return site->emitOpError() << "func.call target is not a packaged helper";
    return found->second;
  }

private:
  LogicalResult prepare();
  LogicalResult emitHelper(func::FuncOp helper, DefinitionFacts &context,
                           llvm::raw_ostream &out, bool definition);
  LogicalResult emitDefinition(DefinitionFacts &definition,
                               llvm::raw_ostream &out);
  LogicalResult emitRule(DefinitionFacts &definition, RuleFacts &rule,
                         llvm::raw_ostream &out);
  LogicalResult emitMethod(DefinitionFacts &definition, MethodFacts &method,
                           llvm::raw_ostream &out);
  LogicalResult emitDut(DefinitionFacts &root, llvm::raw_ostream &out);
  FailureOr<std::string> portMap(DefinitionFacts &root);
  LogicalResult emitEnum(ac::EnumOp declaration, llvm::raw_ostream &out);
  LogicalResult emitRecord(ac::StructOp record, llvm::raw_ostream &out,
                           DenseSet<Operation *> &done);
  LogicalResult validateClosedInitial(Value value);
  LogicalResult collectTransactionCells(
      DefinitionFacts &owner, Operation *ordered, StringRef object,
      DenseSet<Operation *> &active, SmallVectorImpl<std::string> &cells,
      SmallVectorImpl<StateFacts *> &writes);
  // One physical memory port takes one request and one write per step. Two
  // accesses to one port of one instance are refused unless they are proved
  // apart: on different arms of one branch of a Rule, or under guards that
  // complement each other. An access inside a loop of several iterations is
  // refused on its own. Nothing is emitted for a refused design.
  LogicalResult checkMemoryPorts();
  LogicalResult collectPortAccesses(
      DefinitionFacts &owner, Block &body, ArrayRef<std::string> prefix,
      ArrayRef<std::pair<Operation *, unsigned>> arms, unsigned trip,
      ArrayRef<StringRef> via, Operation *entry,
      const DenseMap<Value, Value> &captures, RulePortAccesses &out);

  ModuleOp package;
  StructuredProgram program;
  ac::HardwareAnalysis analysis;
  SmallVector<DefinitionFacts, 0> definitions_;
  DenseMap<Operation *, unsigned> definitionIndices_;
  SmallVector<func::FuncOp> helpers_;
  DenseMap<Operation *, std::string> helperNames_;
  uint64_t observationCount_ = 0;
  uint64_t sourceCheckCount_ = 0;

  friend class BodyEmitter;
};

void BodyEmitter::define(Value result, StringRef expression) {
  expressions_[result] = expression.str();
}

void BodyEmitter::define(Value result, StringRef type, StringRef expression) {
  // An aggregate stays writable: a later field update that nothing else
  // reads rewrites this variable instead of copying the whole value.
  if (isa<ac::StructType, ac::TableType>(result.getType())) {
    declareVariable(result, type, expression);
    return;
  }
  const std::string name = "pyc_v" + std::to_string(next_++);
  out << "    [[maybe_unused]] const " << type << ' ' << name << " = "
      << expression << ";\n";
  expressions_[result] = name;
  addressable_.insert(result);
}

std::string BodyEmitter::declareVariable(Value result, StringRef type,
                                         StringRef initializer) {
  const std::string name = "pyc_v" + std::to_string(next_++);
  // A variable that a callee or both arms of an if always assign needs no
  // zero value first.
  const bool assigned = isa<ac::StructType, ac::TableType>(result.getType());
  out << "    " << type << ' ' << name
      << (initializer.empty() ? (assigned ? "" : "{}")
                              : " = " + initializer.str())
      << ";\n";
  expressions_[result] = name;
  locals_.insert(result);
  addressable_.insert(result);
  depth_[result] = loopDepth_;
  return name;
}

FailureOr<std::string> BodyEmitter::lvalue(Value value, Operation *site) {
  auto expression = BodyEmitter::value(value);
  if (failed(expression))
    return failure();
  if (addressable_.contains(value))
    return expression;
  auto valueType = emitter.type(value.getType(), site);
  if (failed(valueType))
    return failure();
  const std::string name = "pyc_v" + std::to_string(next_++);
  out << "    const " << *valueType << ' ' << name << " = " << *expression
      << ";\n";
  return name;
}

LogicalResult BodyEmitter::store(StringRef destination, Value result) {
  Operation *producer = result.getDefiningOp();
  if (auto create = dyn_cast_or_null<ac::StructCreateOp>(producer);
      create && !done_.contains(producer) && result.hasOneUse()) {
    // A record assembled only for this store is written field by field
    // into the destination: no temporary record is built. Its fields are
    // all read before the first one is written.
    auto declaration = emitter.analysis.lookupStruct(
        cast<ac::StructType>(result.getType()));
    if (!declaration)
      return producer->emitOpError() << "struct declaration is unresolved";
    SmallVector<std::string> fields, expressions;
    for (auto [raw, operand] : llvm::zip(declaration.getFields(), create.getValues())) {
      auto field = legal(cast<DictionaryAttr>(raw).getAs<StringAttr>("name").getValue(),
                         producer);
      auto expression = value(operand);
      if (failed(field) || failed(expression))
        return failure();
      fields.push_back(*field);
      expressions.push_back(*expression);
    }
    for (auto [field, expression] : llvm::zip(fields, expressions))
      out << "    " << destination << "." << field << " = " << expression << ";\n";
    done_.insert(producer);
    expressions_[result] = destination.str();
    return success();
  }
  Value base, replacement;
  if (auto set = dyn_cast_or_null<gfir::StructSetOp>(producer)) {
    base = set.getRecord();
    replacement = set.getValue();
  } else if (auto set = dyn_cast_or_null<gfir::TableSetOp>(producer)) {
    base = set.getTable();
    replacement = set.getValue();
  }
  if (!base || done_.contains(producer) || !result.hasOneUse()) {
    auto expression = BodyEmitter::value(result);
    if (failed(expression))
      return failure();
    out << "    " << destination << " = " << *expression << ";\n";
    return success();
  }
  // The update's own inputs are read before the destination is written.
  auto updated = value(replacement);
  if (failed(updated))
    return failure();
  std::string path = destination.str();
  if (auto set = dyn_cast<gfir::StructSetOp>(producer)) {
    for (Attribute raw : set.getFields()) {
      auto field = legal(cast<StringAttr>(raw).getValue(), producer);
      if (failed(field))
        return failure();
      path += "." + *field;
    }
  } else {
    for (Value index : cast<gfir::TableSetOp>(producer).getIndices()) {
      auto subscript = value(index);
      if (failed(subscript))
        return failure();
      path += "[(" + *subscript + ").value()]";
    }
  }
  if (failed(store(destination, base)))
    return failure();
  out << "    " << path << " = " << *updated << ";\n";
  done_.insert(producer);
  expressions_[result] = path;
  return success();
}

Value BodyEmitter::updateBase(Value value) {
  if (auto set = value.getDefiningOp<gfir::StructSetOp>())
    return set.getRecord();
  if (auto set = value.getDefiningOp<gfir::TableSetOp>())
    return set.getTable();
  return Value();
}

bool BodyEmitter::updateChain(Value result, Value root,
                              DenseSet<Operation *> &ops) {
  // True when `result` is `root` plus a chain of field or element writes,
  // each on the value the previous write produced. A written field may be
  // an update chain on the read of that same field, which makes one deeper
  // write path. Every op of the chain goes into `ops`.
  if (result == root)
    return true;
  Operation *op = result.getDefiningOp();
  if (!op || !ops.insert(op).second)
    return false;
  if (auto set = dyn_cast<gfir::StructSetOp>(op)) {
    if (!updateChain(set.getRecord(), root, ops))
      return false;
    if (set.getFields().size() != 1)
      return true;
    const StringRef written = cast<StringAttr>(set.getFields()[0]).getValue();
    for (Operation *user : set.getRecord().getUsers()) {
      auto read = dyn_cast<ac::StructGetOp>(user);
      if (!read || read.getField() != written)
        continue;
      DenseSet<Operation *> inner;
      if (updateChain(set.getValue(), read->getResult(0), inner)) {
        inner.insert(read);
        ops.insert(inner.begin(), inner.end());
        break;
      }
    }
    return true;
  }
  if (auto set = dyn_cast<gfir::TableSetOp>(op))
    return updateChain(set.getTable(), root, ops);
  return false;
}

FailureOr<std::string> BodyEmitter::place(Value record, Operation *site) {
  auto found = paths_.find(record);
  if (found == paths_.end())
    return site->emitOpError()
           << "update chain record is not a value of the merged record";
  return found->second;
}

LogicalResult BodyEmitter::emitChainOp(Operation *op) {
  // Every value of the chain lives where the updated record lives: the
  // result variable itself, or a path into it. A read of such a value is
  // taken where it is used, so it sees the writes made so far, as the
  // original value did.
  auto adopt = [&](Value value, const std::string &path) {
    paths_[value] = path;
    expressions_[value] = path;
    done_.insert(op);
  };
  if (auto read = dyn_cast<ac::StructGetOp>(op)) {
    auto field = legal(read.getField(), read);
    auto record = place(read.getValue(), read);
    if (failed(field) || failed(record))
      return failure();
    adopt(read->getResult(0), *record + "." + *field);
    return success();
  }
  if (auto set = dyn_cast<gfir::StructSetOp>(op)) {
    auto placed = place(set.getRecord(), set);
    if (failed(placed))
      return failure();
    const std::string record = *placed;
    // A field whose own update chain has written it in place already needs
    // no further store.
    if (!chain_->contains(set.getValue().getDefiningOp())) {
      std::string destination = record;
      for (Attribute raw : set.getFields()) {
        auto field = legal(cast<StringAttr>(raw).getValue(), set);
        if (failed(field))
          return failure();
        destination += "." + *field;
      }
      auto expression = value(set.getValue());
      if (failed(expression))
        return failure();
      out << "    " << destination << " = " << *expression << ";\n";
    }
    adopt(set.getResult(), record);
    return success();
  }
  auto set = cast<gfir::TableSetOp>(op);
  auto placed = place(set.getTable(), set);
  if (failed(placed))
    return failure();
  std::string destination = *placed;
  for (Value index : set.getIndices()) {
    auto subscript = value(index);
    if (failed(subscript))
      return failure();
    destination += "[(" + *subscript + ").value()]";
  }
  auto expression = value(set.getValue());
  if (failed(expression))
    return failure();
  out << "    " << destination << " = " << *expression << ";\n";
  adopt(set.getResult(), *placed);
  return success();
}

std::optional<std::string> BodyEmitter::ownedVariable(Value record) {
  // A value with exactly one reader, this update, lives in a variable that
  // nothing else observes. It must also be rebuilt on every pass of any
  // enclosing loop: a variable from before the loop would keep the field
  // this update wrote on the previous iteration.
  if (!locals_.contains(record) || !record.hasOneUse() ||
      depth_.lookup(record) != loopDepth_)
    return std::nullopt;
  auto found = expressions_.find(record);
  if (found == expressions_.end())
    return std::nullopt;
  return found->second;
}

FailureOr<StateFacts *> BodyEmitter::state(Value handle) {
  return emitter.resolveState(definition, handle, captures_);
}

FailureOr<std::string> BodyEmitter::stateValue(StateFacts *state) {
  if (!rule && !method && !transactional)
    return state->member + ".q";
  return "(" + state->member + ".open ? " + state->member + ".cand : " +
         state->member + ".q)";
}

FailureOr<std::string> BodyEmitter::value(Value result) {
  auto found = expressions_.find(result);
  if (found != expressions_.end())
    return found->second;
  // A value declared ahead is assigned here, at its first use.
  auto pending = pending_.find(result);
  if (pending != pending_.end()) {
    auto assign = std::move(pending->second);
    pending_.erase(pending);
    if (failed(assign()))
      return failure();
    found = expressions_.find(result);
    if (found != expressions_.end())
      return found->second;
  }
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
  else if (auto branch = dyn_cast<gfir::IfOp>(op))
    status = emitIf(branch);
  else if (auto loop = dyn_cast<gfir::LoopOp>(op))
    status = emitLoop(loop);
  else if (op->getNumResults() != 0 || isa<gfir::CallOp, func::CallOp>(op))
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
    if (!check)
      return effect.emitOpError() << "assert requires check_id";
    auto checkJson = emissionMetadataJson(check, effect);
    auto location = effect.getLocationAttr();
    auto sourceJson = location ? emissionMetadataJson(location, effect)
                               : FailureOr<std::string>(std::string("null"));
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
  if (auto queue = dyn_cast<gfir::QueueOp>(op)) {
    if (rule || method || helper)
      return queue.emitOpError()
             << "a queue declaration belongs in the module graph";
    auto found = definition.queueIndices.find(queue);
    if (found == definition.queueIndices.end())
      return queue.emitOpError() << "queue is not local to this module";
    define(queue.getHandle(), definition.queues[found->second].member);
    return success();
  }
  if (auto memory = dyn_cast<gfir::MemoryOp>(op)) {
    if (rule || method || helper)
      return memory.emitOpError()
             << "a memory declaration belongs in the module graph";
    auto found = definition.memoryIndices.find(memory);
    if (found == definition.memoryIndices.end())
      return memory.emitOpError() << "memory is not local to this module";
    define(memory.getHandle(), definition.memories[found->second].member);
    return success();
  }
  if (auto result = dyn_cast<gfir::ResultOp>(op)) {
    if (rule || method || helper)
      return result.emitOpError() << "gfir.result belongs in the module graph";
    auto callee = findRule(definition.op, result.getRuleAttr());
    auto found = definition.ruleIndices.find(callee.getOperation());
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
  if (auto call = dyn_cast<func::CallOp>(op)) {
    auto name = emitter.helperName(call.getCalleeAttr(), call);
    if (failed(name))
      return failure();
    SmallVector<std::string> arguments;
    for (Value input : call.getOperands()) {
      auto expression = value(input);
      if (failed(expression))
        return failure();
      arguments.push_back(*expression);
    }
    if (op == definition.outputCall) {
      // This result is the Module's output storage: write it in place.
      expressions_[call.getResult(0)] = "pyc_outputs";
      addressable_.insert(call.getResult(0));
      arguments.push_back("pyc_outputs");
    } else
      for (Value output : call.getResults()) {
        auto outputType = emitter.type(output.getType(), call);
        if (failed(outputType))
          return failure();
        arguments.push_back(declareVariable(output, *outputType));
      }
    out << "    " << *name << "(";
    llvm::interleaveComma(arguments, out);
    out << ");\n";
    return success();
  }
  if (auto call = dyn_cast<gfir::CallOp>(op); call && !rule && !method &&
      !helper && !call.getInterfaceAttr()) {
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
      auto expression = lvalue(operand, call);
      if (failed(expression))
        return failure();
      // A borrowed input refers to the parent's value for this evaluation.
      // The callee's own storage is not among those values: a result of its
      // that feeds back into it is copied first, so the evaluation rewrites
      // the result only after reading it.
      const std::string own = child.member + "->";
      if (callee.borrowedInputs && expression->rfind(own, 0) == 0) {
        const std::string copy = "pyc_v" + std::to_string(next_++);
        out << "    const " << callee.inputTypes[input] << ' ' << copy << " = "
            << *expression << ";\n";
        expression = copy;
      }
      out << "    " << child.member << "->" << callee.inputMembers[input++]
          << " = " << (callee.borrowedInputs ? "&" : "") << *expression
          << ";\n";
    }
    if (input != callee.inputMembers.size())
      return call.emitOpError() << "module evaluation input count mismatch";
    out << "    " << child.member << "->Work();\n";
    for (auto [index, output] : llvm::enumerate(call.getOutputs())) {
      define(output, child.member + "->" + outputAccess(callee, index));
      addressable_.insert(output);
    }
    return success();
  }
  if (auto call = dyn_cast<gfir::CallOp>(op); call && !rule && !method &&
      !helper && call.getInterfaceAttr() && !call.getSelfAttr() &&
      isa<ac::QueueType>(call.getReceiver().getType())) {
    StringRef interface = call.getInterfaceAttr().getValue();
    if (interface != "status")
      return call.emitOpError() << "queue " << interface
                               << " access requires an ordered body";
    auto queueOp =
        dyn_cast_or_null<gfir::QueueOp>(call.getReceiver().getDefiningOp());
    if (!queueOp)
      return call.emitOpError()
             << "queue access receiver is not a local queue";
    auto found = definition.queueIndices.find(queueOp);
    if (found == definition.queueIndices.end())
      return call.emitOpError() << "queue access receiver is not local";
    QueueFacts &queue = definition.queues[found->second];
    if (call.getOutputs().size() != 3)
      return call.emitOpError() << "queue status requires three results";
    if (!queueOp.getOutReady()) {
      define(call.getOutputs()[0], queue.member + ".ready(pyc_false)");
    } else {
      // The ready lane consults the output-side binding, which may be
      // computed through this very status: a child fed by the queue drives
      // the queue's ready. The lane takes its value at first use, so the
      // valid and data lanes do not wait for it.
      Value lane = call.getOutputs()[0];
      const std::string name = "pyc_v" + std::to_string(next_++);
      out << "    [[maybe_unused]] pyc_bit " << name << "{};\n";
      pending_[lane] = [this, queueOp, &queue, lane,
                        name]() mutable -> LogicalResult {
        auto expression = value(queueOp.getOutReady());
        if (failed(expression))
          return failure();
        out << "    " << name << " = " << queue.member << ".ready("
            << *expression << ");\n";
        expressions_[lane] = name;
        addressable_.insert(lane);
        return success();
      };
    }
    // These lanes read committed state throughout a Work pass. Reuse the
    // view between queue preparation, Rule captures, and output publication.
    auto defineCommittedLane = [&](Value lane, StringRef accessor) {
      const std::string expression = queue.member + "." + accessor.str() + "()";
      if (lane.use_empty() || lane.hasOneUse()) {
        define(lane, expression);
        return;
      }
      const std::string name = "pyc_v" + std::to_string(next_++);
      out << "    const auto &" << name << " = " << expression << ";\n";
      define(lane, name);
      addressable_.insert(lane);
    };
    defineCommittedLane(call.getOutputs()[1], "valid");
    defineCommittedLane(call.getOutputs()[2], "data");
    return success();
  }
  if (auto call = dyn_cast<gfir::CallOp>(op); call && (rule || method)) {
    if (!call.getInterfaceAttr())
      return call.emitOpError() << "module evaluation is only valid in the graph";
    // A memory receiver stages its access: one request or write per port,
    // and a result that needs a response or inhibits the Rule.
    if (!call.getSelfAttr() &&
        isa<ac::PrimitiveType>(call.getReceiver().getType())) {
      Value memoryReceiver = call.getReceiver();
      while (auto argument = dyn_cast<BlockArgument>(memoryReceiver)) {
        auto captured = captures_.find(argument);
        if (captured == captures_.end())
          break;
        memoryReceiver = captured->second;
      }
      auto memoryOp =
          dyn_cast_or_null<gfir::MemoryOp>(memoryReceiver.getDefiningOp());
      if (!memoryOp)
        return call.emitOpError()
               << "memory access receiver is not a local memory";
      auto memoryFound = definition.memoryIndices.find(memoryOp);
      if (memoryFound == definition.memoryIndices.end())
        return call.emitOpError() << "memory access receiver is not local";
      MemoryFacts &memory = definition.memories[memoryFound->second];
      StringRef interface = call.getInterfaceAttr().getValue();
      if (interface == "request" || interface == "write") {
        const size_t expected = interface == "request" ? 1 : 2;
        if (call.getInputs().size() != expected ||
            !call.getOutputs().empty())
          return call.emitOpError()
                 << "memory " << interface << " takes its address"
                 << (expected == 2 ? " and data" : "") << " only";
        SmallVector<std::string> actuals;
        for (Value input : call.getInputs()) {
          auto expression = value(input);
          if (failed(expression))
            return failure();
          // The address is an unsigned index; the data stays typed.
          actuals.push_back(actuals.empty() ? "(" + *expression + ").value()"
                                            : *expression);
        }
        out << "    if (" << memory.member << ".tx_" << interface << "_ok()) "
            << memory.member << ".stage_" << interface << "(";
        llvm::interleaveComma(actuals, out);
        out << ");\n"
            << "    else return false;\n";
        return success();
      }
      if (interface == "result") {
        if (call.getOutputs().size() != 1 || !call.getInputs().empty())
          return call.emitOpError()
                 << "memory result requires one result";
        auto resultType = emitter.type(call.getOutputs().front().getType(), call);
        if (failed(resultType))
          return failure();
        out << "    if (!" << memory.member
              << ".tx_result_ok()) return false;\n";
        define(call.getOutputs().front(), *resultType,
               memory.member + ".result()");
        return success();
      }
      return call.emitOpError() << "unknown memory interface '" << interface
                                << "'";
    }
    // A queue receiver inside an ordered body stages its transfer; the
    // transfer itself lands when the module commits the cycle. A self call
    // has no receiver.
    if (!call.getSelfAttr() &&
        isa<ac::QueueType>(call.getReceiver().getType())) {
      StringRef queueInterface = call.getInterfaceAttr().getValue();
      Value queueReceiver = call.getReceiver();
      while (auto argument = dyn_cast<BlockArgument>(queueReceiver)) {
        auto captured = captures_.find(argument);
        if (captured == captures_.end())
          break;
        queueReceiver = captured->second;
      }
      auto queueOp =
          dyn_cast_or_null<gfir::QueueOp>(queueReceiver.getDefiningOp());
      if (!queueOp)
        return call.emitOpError()
               << "queue access receiver is not a local queue";
      auto queueFound = definition.queueIndices.find(queueOp);
      if (queueFound == definition.queueIndices.end())
        return call.emitOpError() << "queue access receiver is not local";
      QueueFacts &queue = definition.queues[queueFound->second];
      if (queueInterface == "push") {
        if (call.getInputs().size() != 1)
          return call.emitOpError() << "queue push requires one input";
        auto expression = value(call.getInputs().front());
        if (failed(expression))
          return failure();
        out << "    if (" << queue.member << ".tx_push_ok()) " << queue.member
            << ".stage_push(" << *expression << ");\n"
            << "    else return false;\n";
        return success();
      }
      if (queueInterface == "pop" || queueInterface == "peek") {
        if (call.getOutputs().size() != 1)
          return call.emitOpError() << "queue " << queueInterface
                                    << " requires one result";
        if (queueInterface == "pop")
          out << "    if (" << queue.member << ".tx_pop_ok()) " << queue.member
              << ".stage_pop();\n"
              << "    else return false;\n";
        define(call.getOutputs().front(), queue.member + ".data()");
        return success();
      }
      if (queueInterface == "status") {
        std::string outReady = "pyc_false";
        if (queueOp.getOutReady()) {
          auto outer = definition.inputExpressions.find(queueOp.getOutReady());
          if (outer != definition.inputExpressions.end())
            outReady = outer->second;
          else {
            auto expression = value(queueOp.getOutReady());
            if (failed(expression))
              return failure();
            outReady = *expression;
          }
        }
        if (call.getOutputs().size() != 3)
          return call.emitOpError() << "queue status requires three results";
        define(call.getOutputs()[0],
               queue.member + ".ready(" + outReady + ")");
        define(call.getOutputs()[1], queue.member + ".valid()");
        define(call.getOutputs()[2], queue.member + ".data()");
        return success();
      }
      return call.emitOpError() << "unknown queue interface '"
                                << queueInterface << "'";
    }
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
    gfir::MethodOp methodSymbol =
        gfir::findMethod(target->op, call.getInterfaceAttr());
    auto methodIndex = target->methodIndices.find(methodSymbol.getOperation());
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
      arguments.push_back(declareVariable(output, *outputType));
    }
    // Each view of the callee is computed by its accessor on the receiver
    // at the call, in the transaction that is current there.
    for (size_t index = 0; index < callee.views.size(); ++index)
      arguments.push_back(receiver + viewAccessor(callee, index));
    out << "    if (!" << receiver << callee.function << "(";
    llvm::interleaveComma(arguments, out);
    out << ")) return false;\n";
    return success();
  }
  if (auto create = dyn_cast<ac::EnumCreateOp>(op)) {
    auto enumeration = emitter.analysis.lookupEnum(
        cast<ac::EnumType>(create.getResult().getType()));
    if (!enumeration)
      return create.emitOpError() << "enum declaration is unresolved";
    for (Attribute raw : enumeration.getMembers()) {
      auto member = cast<DictionaryAttr>(raw);
      if (member.getAs<StringAttr>("name").getValue() != create.getMember())
        continue;
      StringRef codeText =
          cast<ac::MathIntAttr>(member.get("code")).getCanonicalValue();
      llvm::APInt code(128, 0);
      for (char digit : codeText)
        code = code * 10 + static_cast<uint64_t>(digit - '0');
      uint64_t carrierWidth = 0;
      if (enumeration.getWidth().getCanonicalValue().getAsInteger(
              10, carrierWidth))
        return create.emitOpError() << "enum width is not a decimal integer";
      auto literal = emitter.bitsLiteral(carrierWidth, code, create);
      if (failed(literal))
        return failure();
      auto declared = emitter.type(create.getResult().getType(), create);
      if (failed(declared))
        return failure();
      define(create.getResult(), *declared + "{" + *literal + "}");
      return success();
    }
    return create.emitOpError() << "enum member is not declared";
  }
  if (auto toBits = dyn_cast<ac::EnumToBitsOp>(op)) {
    // The Bits carrier view of one enum value: the declared code itself.
    auto expression = value(toBits.getInput());
    if (failed(expression))
      return failure();
    auto bitsType = emitter.type(toBits.getResult().getType(), toBits);
    if (failed(bitsType))
      return failure();
    define(toBits.getResult(), *bitsType, "(" + *expression + ").code");
    return success();
  }
  if (auto fromBits = dyn_cast<ac::EnumFromBitsOp>(op)) {
    auto expression = value(fromBits.getInput());
    if (failed(expression))
      return failure();
    auto enumeration = emitter.analysis.lookupEnum(
        cast<ac::EnumType>(fromBits.getValue().getType()));
    if (!enumeration)
      return fromBits.emitOpError() << "enum declaration is unresolved";
    auto enumType = emitter.type(fromBits.getValue().getType(), fromBits);
    if (failed(enumType))
      return failure();
    define(fromBits.getValue(), *enumType, "{" + *expression + "}");
    // Membership: the input code equals one declared member code.
    uint64_t carrierWidth = 0;
    if (enumeration.getWidth().getCanonicalValue().getAsInteger(
            10, carrierWidth))
      return fromBits.emitOpError() << "enum width is not a decimal integer";
    std::string membership = "pyc_false";
    for (Attribute raw : enumeration.getMembers()) {
      auto member = cast<DictionaryAttr>(raw);
      StringRef codeText =
          cast<ac::MathIntAttr>(member.get("code")).getCanonicalValue();
      llvm::APInt code(128, 0);
      for (char digit : codeText)
        code = code * 10 + static_cast<uint64_t>(digit - '0');
      auto literal = emitter.bitsLiteral(carrierWidth, code, fromBits);
      if (failed(literal))
        return failure();
      membership += " | pyc_eq(" + *expression + ", " + *literal + ")";
    }
    auto memberType =
        emitter.type(fromBits.getMember().getType(), fromBits);
    if (failed(memberType))
      return failure();
    define(fromBits.getMember(), *memberType, membership);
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
    // A field of a value that lives in storage of its own is read through
    // that storage: no copy of a whole sub-struct. A value whose expression
    // is a literal or a function result keeps its snapshot variable.
    if (addressable_.contains(get.getValue()))
      define(get.getResult(), "(" + *record + ")." + *field);
    else
      define(get.getResult(), *type, "(" + *record + ")." + *field);
    addressable_.insert(get.getResult());
    return success();
  }
  if (auto set = dyn_cast<gfir::StructSetOp>(op)) {
    auto record = value(set.getRecord());
    auto replacement = value(set.getValue());
    auto type = resultType();
    if (failed(record) || failed(replacement) || failed(type))
      return failure();
    std::string name;
    if (auto owned = ownedVariable(set.getRecord()))
      name = *owned;
    else
      name = declareVariable(set.getResult(), *type, *record);
    std::string destination = name;
    for (Attribute raw : set.getFields()) {
      auto field = legal(cast<StringAttr>(raw).getValue(), set);
      if (failed(field))
        return failure();
      destination += "." + *field;
    }
    out << "    " << destination << " = " << *replacement << ";\n";
    expressions_[set.getResult()] = name;
    locals_.insert(set.getResult());
    depth_[set.getResult()] = loopDepth_;
    return success();
  }
  if (auto create = dyn_cast<ac::TableCreateOp>(op)) {
    auto type = resultType();
    if (failed(type))
      return failure();
    std::string expression = *type + "{";
    for (auto [index, element] : llvm::enumerate(create.getInputs())) {
      auto operand = value(element);
      if (failed(operand))
        return failure();
      if (index != 0)
        expression += ", ";
      expression += *operand;
    }
    define(create.getResult(), *type, expression + "}");
    return success();
  }
  if (auto splat = dyn_cast<ac::TableSplatOp>(op)) {
    auto type = resultType();
    auto input = value(splat.getInput());
    auto shape = emitter.extents(cast<ac::TableType>(splat.getResult().getType()), splat);
    if (failed(type) || failed(input) || failed(shape))
      return failure();
    if (shape->size() != 1)
      return splat.emitOpError() << "structured flow supports rank-one Tables";
    const std::string name = declareVariable(splat.getResult(), *type);
    out << "    " << name << ".fill(" << *input << ");\n";
    return success();
  }
  if (auto set = dyn_cast<gfir::TableSetOp>(op)) {
    auto table = value(set.getTable());
    auto replacement = value(set.getValue());
    auto type = resultType();
    if (failed(table) || failed(replacement) || failed(type))
      return failure();
    std::string name;
    if (auto owned = ownedVariable(set.getTable()))
      name = *owned;
    else
      name = declareVariable(set.getResult(), *type, *table);
    std::string destination = name;
    for (Value index : set.getIndices()) {
      auto subscript = value(index);
      if (failed(subscript))
        return failure();
      destination += "[(" + *subscript + ").value()]";
    }
    out << "    " << destination << " = " << *replacement << ";\n";
    expressions_[set.getResult()] = name;
    locals_.insert(set.getResult());
    depth_[set.getResult()] = loopDepth_;
    return success();
  }
  if (auto get = dyn_cast<ac::TableGetOp>(op)) {
    auto table = value(get.getInput());
    auto index = value(get.getIndex());
    auto elementType = emitter.type(get.getValue().getType(), get);
    auto indexBits = emitter.width(get.getIndex().getType(), get);
    auto shape = emitter.extents(cast<ac::TableType>(get.getInput().getType()), get);
    if (failed(table) || failed(index) || failed(elementType) ||
        failed(indexBits) || failed(shape))
      return failure();
    if (shape->size() != 1)
      return get.emitOpError() << "structured flow supports rank-one Tables";
    const std::string inRange = "pyc_v" + std::to_string(next_++);
    const std::string extent = std::to_string((*shape)[0]) + "ULL";
    const std::string comparison =
        *indexBits <= 64
            ? "gfsim::ult(gfsim::zext<64>(" + *index + "), pyc_bits<64>(" +
                  extent + "))"
            : "gfsim::ult(" + *index + ", gfsim::zext<" +
                  std::to_string(*indexBits) + ">(pyc_bits<64>(" + extent + ")))";
    out << "    const pyc_bit " << inRange << " = " << comparison << ";\n";
    define(get.getValue(), *elementType,
           inRange + ".toBool() ? (" + *table + ")[(" + *index +
               ").value()] : " + *elementType + "{}");
    expressions_[op->getResult(1)] = inRange;
    return success();
  }
  if (auto read = dyn_cast<ac::TableReadOp>(op)) {
    auto table = value(read.getInput());
    auto index = value(read.getIndex());
    auto elementType = emitter.type(read.getValue().getType(), read);
    if (failed(table) || failed(index) || failed(elementType))
      return failure();
    define(read.getValue(), *elementType,
           "(" + *table + ")[(" + *index + ").value()]");
    return success();
  }
  if (auto ordinal = dyn_cast<gfir::OrdinalBitsOp>(op)) {
    auto resultType = emitter.type(ordinal.getValue().getType(), ordinal);
    if (failed(resultType))
      return failure();
    auto index = value(ordinal.getOrdinal());
    if (failed(index))
      return failure();
    define(ordinal.getValue(), *resultType,
           *resultType + "(static_cast<std::uint64_t>(" + *index + "))");
    return success();
  }
  if (auto map = dyn_cast<ac::TableMapOp>(op))
    return emitTableMap(map);
  if (auto match = dyn_cast<ac::TableMatchOp>(op))
    return emitTableMatch(match);
  if (auto choose = dyn_cast<ac::TableChooseOp>(op))
    return emitTableChoose(choose);
  if (auto view = dyn_cast<ac::TableViewOp>(op)) {
    auto inputTable = cast<ac::TableType>(view.getInput().getType());
    auto resultTable = cast<ac::TableType>(view.getResult().getType());
    // The source emits identity Table views whose static extent exprs differ
    // only in provenance; compare element types exactly and extents by value.
    auto inputExtents = emitter.extents(inputTable, view);
    auto resultExtents = emitter.extents(resultTable, view);
    if (inputTable.getElementType() != resultTable.getElementType() ||
        failed(inputExtents) || failed(resultExtents) ||
        *inputExtents != *resultExtents)
      return view.emitOpError()
             << "structured flow supports identity Table views only";
    auto table = value(view.getInput());
    if (failed(table))
      return failure();
    define(view.getResult(), *table);
    return success();
  }
  return op->emitOpError() << "operation is not supported by structured flow";
}

LogicalResult BodyEmitter::emitIf(gfir::IfOp branch) {
  // An arm of a pure helper holds values only; a Rule or Method arm may also
  // write state, raise effects or guard.
  if (!rule && !method && !helper)
    return branch.emitOpError()
           << "gfir.if requires a Rule, Method or pure helper body";
  auto predicate = value(branch.getPredicate());
  if (failed(predicate))
    return failure();
  // A nested if restores the chain of the arm it is emitted in.
  const DenseSet<Operation *> *outerChain = chain_;
  DenseMap<Value, std::string> outerPaths = std::move(paths_);
  auto restore = llvm::scope_exit([&] {
    chain_ = outerChain;
    paths_ = std::move(outerPaths);
  });
  // Each result whose both arms only update one value starts as a copy of
  // that value, and each arm writes its updates into it in place. The
  // chains of all merged results of an if go into one set per arm.
  const unsigned count = branch.getResults().size();
  SmallVector<Value, 4> mergeRoots(count);
  DenseSet<Operation *> thenChain, elseChain;
  DenseSet<Operation *> *chains[2] = {&thenChain, &elseChain};
  gfir::YieldOp yields[2] = {
      dyn_cast_or_null<gfir::YieldOp>(branch.getThenBody().front().getTerminator()),
      dyn_cast_or_null<gfir::YieldOp>(branch.getElseBody().front().getTerminator())};
  const bool yielded = yields[0] && yields[1] &&
                       yields[0].getValues().size() == count &&
                       yields[1].getValues().size() == count;
  // Every value of a chain but the last is read by the chain alone, so no
  // reader sees a later write in place of the value it meant.
  auto confined = [&](const DenseSet<Operation *> &chain, Value yielded) {
    return llvm::all_of(chain, [&](Operation *op) {
      return op == yielded.getDefiningOp() ||
             llvm::all_of(op->getResults(), [&](Value value) {
               return llvm::all_of(value.getUsers(), [&](Operation *user) {
                 return chain.contains(user);
               });
             });
    });
  };
  for (unsigned index = 0; yielded && index < count; ++index) {
    if (!isa<ac::StructType, ac::TableType>(branch.getResult(index).getType()))
      continue;
    Value arms[2] = {yields[0].getValues()[index], yields[1].getValues()[index]};
    // The deepest value both arms update is where their updates start:
    // one arm may yield a value that is itself an update of an older one.
    // A value other readers keep cannot serve, so the search goes on to
    // the next older common value.
    DenseSet<Value> lineage;
    for (Value value = arms[0]; value; value = updateBase(value))
      lineage.insert(value);
    for (Value base = arms[1]; base && !mergeRoots[index]; base = updateBase(base)) {
      if (!lineage.contains(base))
        continue;
      DenseSet<Operation *> candidate[2];
      bool ok = true;
      for (unsigned arm = 0; ok && arm < 2; ++arm)
        ok = updateChain(arms[arm], base, candidate[arm]) &&
             confined(candidate[arm], arms[arm]);
      if (ok) {
        mergeRoots[index] = base;
        for (unsigned arm = 0; arm < 2; ++arm)
          chains[arm]->insert(candidate[arm].begin(), candidate[arm].end());
      }
    }
  }
  // A merged result whose base is a variable of this body that nothing
  // but this if's arms reads writes that variable itself: the ifs of a
  // chain then share one variable and no copy is made between them.
  SmallVector<bool, 4> shared(count, false);
  for (auto [index, result] : llvm::enumerate(branch.getResults())) {
    Value mergeRoot = mergeRoots[index];
    if (mergeRoot && locals_.contains(mergeRoot) &&
        depth_.lookup(mergeRoot) == loopDepth_)
      shared[index] = llvm::all_of(mergeRoot.getUsers(), [&](Operation *user) {
        return thenChain.contains(user) || elseChain.contains(user) ||
               user == yields[0].getOperation() ||
               user == yields[1].getOperation();
      });
    auto resultType = emitter.type(result.getType(), branch);
    if (failed(resultType))
      return failure();
    if (!mergeRoot) {
      declareVariable(result, *resultType);
    } else if (shared[index]) {
      expressions_[result] = expressions_.at(mergeRoot);
      locals_.insert(result);
      addressable_.insert(result);
      depth_[result] = depth_.lookup(mergeRoot);
    } else {
      auto base = value(mergeRoot);
      if (failed(base))
        return failure();
      declareVariable(result, *resultType, *base);
    }
  }
  auto emitArm = [&](Region &region, const DenseSet<Operation *> &chain) -> LogicalResult {
    chain_ = &chain;
    paths_.clear();
    for (auto [index, result] : llvm::enumerate(branch.getResults()))
      if (mergeRoots[index])
        paths_[mergeRoots[index]] = expressions_.at(result);
    for (Operation &op : region.front()) {
      if (chain.contains(&op)) {
        if (failed(emitChainOp(&op)))
          return failure();
        continue;
      }
      if (auto yield = dyn_cast<gfir::YieldOp>(op)) {
        // A merged result was written into place by its chain.
        for (auto [index, yieldedValue] : llvm::enumerate(yield.getValues()))
          if (!mergeRoots[index] &&
              failed(store(expressions_.at(branch.getResult(index)), yieldedValue)))
            return failure();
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
        auto condition = value(guard.getPredicate());
        if (failed(condition))
          return failure();
        out << "    if (!(" << *condition << ").toBool()) return false;\n";
        continue;
      }
      if (deferredUpdate(op))
        continue;
      if (op.getNumResults() != 0 ||
          isa<gfir::CallOp, func::CallOp, gfir::IfOp, gfir::LoopOp>(op)) {
        if (failed(materialize(&op)))
          return failure();
        continue;
      }
      return op.emitOpError() << "branch statement is not supported by structured flow";
    }
    return success();
  };
  out << "    if ((" << *predicate << ").toBool()) {\n";
  if (failed(emitArm(branch.getThenBody(), thenChain)))
    return failure();
  out << "    } else {\n";
  if (failed(emitArm(branch.getElseBody(), elseChain)))
    return failure();
  out << "    }\n";
  return success();
}

LogicalResult BodyEmitter::emitTableMap(ac::TableMapOp map) {
  auto shape = emitter.extents(cast<ac::TableType>(map.getResult(0).getType()), map);
  Block &body = map.getBody().front();
  auto ordinalWidth = emitter.width(body.getArgument(0).getType(), map);
  if (failed(shape) || failed(ordinalWidth))
    return failure();
  if (shape->size() != 1)
    return map.emitOpError() << "structured flow supports rank-one Tables";

  SmallVector<std::string> operands;
  SmallVector<bool> broadcast;
  for (auto [index, operand] : llvm::enumerate(map->getOperands())) {
    auto splat = index < map.getTables().size()
                     ? operand.getDefiningOp<ac::TableSplatOp>()
                     : ac::TableSplatOp();
    const bool scalarBroadcast =
        splat && operand.hasOneUse() &&
        !isa<ac::TableType>(splat.getInput().getType());
    if (scalarBroadcast)
      operand = splat.getInput();
    auto expression = value(operand);
    if (failed(expression))
      return failure();
    if (scalarBroadcast) {
      auto scalarType = emitter.type(operand.getType(), map);
      if (failed(scalarType))
        return failure();
      const std::string name = "pyc_v" + std::to_string(next_++);
      out << "    [[maybe_unused]] const " << *scalarType << ' ' << name << " = "
          << *expression << ";\n";
      *expression = name;
    }
    operands.push_back(*expression);
    broadcast.push_back(scalarBroadcast);
  }
  for (Value result : map.getResults()) {
    auto resultType = emitter.type(result.getType(), map);
    if (failed(resultType))
      return failure();
    const std::string name = "pyc_v" + std::to_string(next_++);
    out << "    " << *resultType << ' ' << name << "{};\n";
    expressions_[result] = name;
  }

  const std::string ordinal = "pyc_v" + std::to_string(next_++);
  const std::string index = "pyc_v" + std::to_string(next_++);
  out << "    std::uint64_t " << ordinal << " = 0;\n"
      << "    for (std::size_t " << index << " = 0; " << index << " < "
      << (*shape)[0] << "ULL; ++" << index << ") {\n";
  expressions_[body.getArgument(0)] =
      "pyc_bits<" + std::to_string(*ordinalWidth) + ">(" + ordinal + ")";
  for (auto [argumentIndex, argument] :
       llvm::enumerate(body.getArguments().drop_front())) {
    expressions_[argument] =
        argumentIndex < map.getTables().size() && !broadcast[argumentIndex]
            ? "(" + operands[argumentIndex] + ")[" + index + "]"
            : operands[argumentIndex];
  }
  auto yield = dyn_cast<ac::YieldOp>(body.getTerminator());
  if (!yield)
    return map.emitOpError() << "Table map body requires ac.yield";
  for (auto [result, element] : llvm::zip(map.getResults(), yield.getValues())) {
    auto expression = value(element);
    if (failed(expression))
      return failure();
    out << "    " << expressions_.lookup(result) << "[" << index << "] = "
        << *expression << ";\n";
  }
  out << "      ++" << ordinal << ";\n    }\n";
  return success();
}

// A match column packs into one bit per row: bit i is the body's verdict on
// row i. Wide masks span several 64-bit words.
LogicalResult BodyEmitter::emitTableMatch(ac::TableMatchOp match) {
  auto shape = emitter.extents(cast<ac::TableType>(match.getInput().getType()),
                              match);
  auto maskType = emitter.type(match.getResult().getType(), match);
  auto input = value(match.getInput());
  if (failed(shape) || failed(maskType) || failed(input))
    return failure();
  if (shape->size() != 1)
    return match.emitOpError() << "structured flow supports rank-one Tables";
  Block &body = match.getBody().front();
  auto yield = dyn_cast<ac::YieldOp>(body.getTerminator());
  if (!yield || yield.getValues().size() != 1 ||
      body.getNumArguments() != 1 + match.getCaptures().size())
    return match.emitOpError() << "Table match requires one verdict per row";
  for (auto [argument, capture] :
       llvm::zip(body.getArguments().drop_front(), match.getCaptures())) {
    auto expression = value(capture);
    if (failed(expression))
      return failure();
    expressions_[argument] = *expression;
  }
  const std::uint64_t rows = (*shape)[0];
  const unsigned words = static_cast<unsigned>((rows + 63) / 64);
  const std::string packed = "pyc_v" + std::to_string(next_++);
  const std::string index = "pyc_v" + std::to_string(next_++);
  out << "    std::uint64_t " << packed << "[" << words << "] = {};\n"
      << "    for (std::size_t " << index << " = 0; " << index << " < "
      << rows << "ULL; ++" << index << ") {\n";
  expressions_[body.getArgument(0)] = "(" + *input + ")[" + index + "]";
  auto verdict = value(yield.getValues()[0]);
  if (failed(verdict))
    return failure();
  out << "      if ((" << *verdict << ").toBool()) " << packed << "[" << index
      << " / 64] |= (std::uint64_t(1) << (" << index << " % 64));\n"
      << "    }\n";
  const std::string name = "pyc_v" + std::to_string(next_++);
  out << "    " << *maskType << " " << name << "{};\n";
  for (unsigned word = 0; word < words; ++word)
    out << "    " << name << ".setWord(" << word << ", " << packed << "["
        << word << "]);\n";
  expressions_[match.getResult()] = name;
  return success();
}

// A choose picks count rows out of the mask greedily: order low keeps the
// lowest set bit, high the highest, and each pick leaves the mask. The
// results are the picked indices, then their valid flags.
LogicalResult BodyEmitter::emitTableChoose(ac::TableChooseOp choose) {
  auto shape = emitter.extents(cast<ac::TableType>(choose.getInput().getType()),
                              choose);
  auto mask = value(choose.getMask());
  if (failed(shape) || failed(mask))
    return failure();
  if (shape->size() != 1)
    return choose.emitOpError() << "structured flow supports rank-one Tables";
  const std::uint64_t rows = (*shape)[0];
  const int64_t count = choose.getCount();
  if (count <= 0 ||
      static_cast<unsigned>(2 * count) != choose.getResults().size())
    return choose.emitOpError() << "Table choose requires its indices and "
                                  "valid flags";
  const unsigned words = static_cast<unsigned>((rows + 63) / 64);
  const std::string remaining = "pyc_v" + std::to_string(next_++);
  out << "    std::uint64_t " << remaining << "[" << words << "] = {};\n";
  for (unsigned word = 0; word < words; ++word)
    out << "    " << remaining << "[" << word << "] = (" << *mask
        << ").word(" << word << ");\n";
  SmallVector<std::string> indices, valids;
  for (int64_t rank = 0; rank < count; ++rank) {
    const std::string index = "pyc_v" + std::to_string(next_++);
    const std::string valid = "pyc_v" + std::to_string(next_++);
    out << "    std::uint64_t " << index << " = 0;\n"
        << "    bool " << valid << " = false;\n";
    // The last hit wins, so the scan runs against the wanted order.
    if (choose.getOrder() == "low")
      out << "    for (std::size_t pyc_bit = " << rows
          << "; pyc_bit-- > 0;) {\n";
    else
      out << "    for (std::size_t pyc_bit = 0; pyc_bit < " << rows
          << "; ++pyc_bit) {\n";
    out << "      const bool pyc_hit = ((" << remaining
        << "[pyc_bit / 64] >> (pyc_bit % 64)) & 1u) != 0;\n"
        << "      " << valid << " = " << valid << " || pyc_hit;\n"
        << "      if (pyc_hit) " << index << " = pyc_bit;\n"
        << "    }\n"
        << "    if (" << valid << ") " << remaining << "[" << index
        << " / 64] &= ~(std::uint64_t(1) << (" << index << " % 64));\n";
    indices.push_back(index);
    valids.push_back(valid);
  }
  for (auto [position, result] : llvm::enumerate(choose.getResults())) {
    auto resultType = emitter.type(result.getType(), choose);
    if (failed(resultType))
      return failure();
    if (static_cast<int64_t>(position) < count)
      define(result, *resultType, *resultType + "(" + indices[position] + ")");
    else
      define(result, *resultType,
             *resultType + "(" + valids[position - count] + " ? 1u : 0u)");
  }
  return success();
}

LogicalResult BodyEmitter::emit() {
  if (helper) {
    for (Operation &op : helper.getBody().front()) {
      if (auto returned = dyn_cast<func::ReturnOp>(op)) {
        for (auto [index, result] : llvm::enumerate(returned.getOperands()))
          if (failed(store("pyc_output_" + std::to_string(index), result)))
            return failure();
        continue;
      }
      if (deferredUpdate(op))
        continue;
      if (op.getNumResults() != 0 || isa<func::CallOp>(op)) {
        if (failed(materialize(&op)))
          return failure();
        continue;
      }
      return op.emitOpError() << "helper operation is not supported by structured flow";
    }
    return success();
  }
  if (!rule && !method) {
    // A value that only state initializers read is a reset value, which
    // Build() evaluates once; no step needs it. An unused operation keeps
    // its evaluation: a module evaluation runs its child for the effect.
    DenseSet<Operation *> initialOnly;
    std::function<bool(Operation *)> feedsOnlyInitials =
        [&](Operation *candidate) {
          if (initialOnly.contains(candidate))
            return true;
          if (candidate->use_empty())
            return false;
          for (Operation *user : candidate->getUsers())
            if (!isa<gfir::VarOp>(user) && !feedsOnlyInitials(user))
              return false;
          initialOnly.insert(candidate);
          return true;
        };
    for (Operation &op : definition.op.getBody().front()) {
      if (isa<gfir::VarOp, gfir::RuleOp, gfir::MethodOp, gfir::InstanceOp,
              gfir::YieldOp>(op))
        continue;
      if (feedsOnlyInitials(&op))
        continue;
      if (deferredUpdate(op))
        continue;
      if (op.getNumResults() != 0 || isa<gfir::CallOp, func::CallOp>(op)) {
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
      for (auto [index, result] : llvm::enumerate(yield.getValues()))
        if (failed(store(rule ? rule->function + "_result_" + std::to_string(index)
                             : "pyc_output_" + std::to_string(index),
                         result)))
          return failure();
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
    if (deferredUpdate(op))
      continue;
    if (op.getNumResults() != 0 ||
        isa<gfir::CallOp, func::CallOp, gfir::IfOp, gfir::LoopOp>(op)) {
      if (failed(materialize(&op)))
        return failure();
      continue;
    }
    return op.emitOpError() << "statement is not supported by structured flow";
  }
  return success();
}

LogicalResult StructuredEmitter::prepare() {
  for (func::FuncOp helper : package.getOps<func::FuncOp>()) {
    if (helper.isExternal())
      return helper.emitOpError() << "structured helpers require a body";
    auto name = qualifiedHardwareSymbol(helper.getSymName(), "_", helper);
    if (failed(name))
      return failure();
    helperNames_[helper] = "pyc_structured_helper_" + *name;
    helpers_.push_back(helper);
  }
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
    // A Module whose every output is one field of one helper call's result
    // keeps that result as its output storage: the helper writes the
    // outputs where the parent reads them.
    if (auto yield = dyn_cast<gfir::YieldOp>(
            module.getBody().front().getTerminator())) {
      Operation *call = nullptr;
      bool shaped = !yield.getValues().empty();
      SmallVector<Operation *> gets;
      SmallVector<std::string> fields;
      for (Value value : yield.getValues()) {
        auto get = value.getDefiningOp<ac::StructGetOp>();
        Operation *producer = get ? get.getValue().getDefiningOp() : nullptr;
        if (!get || !value.hasOneUse() || !producer ||
            !isa<func::CallOp>(producer) || producer->getNumResults() != 1 ||
            !isa<ac::StructType>(producer->getResult(0).getType()) ||
            (call && call != producer)) {
          shaped = false;
          break;
        }
        auto field = legal(get.getField(), get.getOperation());
        if (failed(field))
          return failure();
        call = producer;
        gets.push_back(get);
        fields.push_back(*field);
      }
      if (shaped)
        for (Operation *user : call->getResult(0).getUsers())
          if (!llvm::is_contained(gets, user)) {
            shaped = false;
            break;
          }
      if (shaped) {
        facts.outputCall = call;
        facts.outputFieldOf = std::move(fields);
      }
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
      } else if (auto queue = dyn_cast<gfir::QueueOp>(op)) {
        auto name = legal(queue.getSymName(), queue);
        if (failed(name))
          return failure();
        facts.queueIndices[queue] = facts.queues.size();
        facts.queues.push_back({queue, "pyc_queue_" + *name});
      } else if (auto memory = dyn_cast<gfir::MemoryOp>(op)) {
        auto name = legal(memory.getSymName(), memory);
        if (failed(name))
          return failure();
        if (memory.getKind() != "sync_mem" && memory.getKind() != "byte_mem")
          return memory.emitOpError()
                 << "structured flow supports sync_mem and byte_mem only";
        facts.memoryIndices[memory] = facts.memories.size();
        facts.memories.push_back({memory, "pyc_memory_" + *name});
      }
    }
    // A Module without Methods reads its inputs only in its own Work(), so
    // for that one evaluation they can refer to where the parent keeps its
    // values. The root is driven by the host, and a Method may read an input
    // after the evaluation that bound it; both keep copies.
    facts.borrowedInputs =
        module != program.definitions[program.rootIndex] && facts.methods.empty();
    // A Method's accessor may evaluate the call again, so only a Module
    // without Methods keeps its outputs in that call's result.
    if (!facts.methods.empty())
      facts.outputCall = nullptr;
    if (facts.borrowedInputs)
      for (auto &entry : facts.inputExpressions)
        entry.second = "*" + entry.second;
    definitions_.push_back(std::move(facts));
  }

  // Collect local writers and observations after all state indices exist.
  for (DefinitionFacts &definition : definitions_) {
    // Observation offsets are module-local and accumulate across rules, so
    // every instance of this definition writes to its own base plus these.
    uint64_t localObservationBase = 0;
    for (RuleFacts &rule : definition.rules) {
      for (Value capture : rule.op.getCaptures()) {
        if (isa<ac::StateType, ac::ModuleRefType, ac::QueueType,
                ac::PrimitiveType>(capture.getType()) ||
            definition.inputExpressions.contains(capture))
          continue;
        Operation *producer = capture.getDefiningOp();
        if (!producer || producer->getParentOp() != definition.op)
          return rule.op.emitOpError()
                 << "Rule value captures must come from the owning Module graph";
        if (isa<gfir::ResultOp>(producer))
          return rule.op.emitOpError()
                 << "cross-Rule result scheduling is not implemented";
      }
      WalkResult effects = rule.op.walk([&](gfir::EffectOp effect) -> WalkResult {
        if (effect.getKind() == "assert") {
          ++sourceCheckCount_;
          return WalkResult::advance();
        }
        if (!effect->getAttrOfType<DictionaryAttr>("observation_id") ||
            !effect.getSpecAttr()) {
          effect.emitOpError()
              << "observation requires observation_id and spec";
          return WalkResult::interrupt();
        }
        for (Value observed : effect.getValues()) {
          auto observedWidth = width(observed.getType(), effect);
          if (failed(observedWidth))
            return WalkResult::interrupt();
          if (*observedWidth > 64) {
            effect.emitOpError()
                << "flow observations carry at most 64 bits";
            return WalkResult::interrupt();
          }
        }
        rule.observationOffsets.push_back(localObservationBase);
        rule.observations.push_back(effect);
        localObservationBase += std::max<size_t>(1, effect.getValues().size());
        observationCount_ += std::max<size_t>(1, effect.getValues().size());
        return WalkResult::advance();
      });
      if (effects.wasInterrupted())
        return failure();
    }
    definition.ownObservations = localObservationBase;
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
        // A pure view of this Module's state and inputs travels as a
        // parameter, so a guarded Method may guard on a derived value.
        if (isModuleView(capture)) {
          method.views.push_back(capture);
          continue;
        }
        return method.op.emitOpError()
               << "method captures module inputs, literals and pure views "
                  "of this Module only";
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
  // Observation bases: each child instance writes its own observations into
  // a slice of its parent's space; the root's space covers the whole tree.
  std::function<uint64_t(DefinitionFacts &)> observationTotal =
      [&](DefinitionFacts &definition) -> uint64_t {
    if (definition.totalObservations)
      return definition.totalObservations;
    uint64_t total = definition.ownObservations;
    for (ChildFacts &child : definition.children)
      total += observationTotal(definitions_[child.callee]);
    definition.totalObservations = total;
    return total;
  };
  for (DefinitionFacts &definition : definitions_) {
    uint64_t cursor = definition.ownObservations;
    for (ChildFacts &child : definition.children) {
      child.observationBase = cursor;
      cursor += observationTotal(definitions_[child.callee]);
    }
  }
  observationCount_ = observationTotal(
      definitions_[program.rootIndex]);
  // No multi-writer restriction: like the routed flow, a cell's candidate
  // opens on the first write and later rules write the same cell in their
  // own sequential transactions.
  return checkMemoryPorts();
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
  std::function<LogicalResult(Block &)> visitBlock = [&](Block &block) {
    for (Operation &op : block) {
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
      if (auto branch = dyn_cast<gfir::IfOp>(op)) {
        if (failed(visitBlock(branch.getThenBody().front())) ||
            failed(visitBlock(branch.getElseBody().front())))
          return failure();
        continue;
      }
      if (auto loop = dyn_cast<gfir::LoopOp>(op)) {
        if (failed(visitBlock(loop.getBody().front())))
          return failure();
        continue;
      }
      auto call = dyn_cast<gfir::CallOp>(op);
      if (!call)
        continue;
      if (!call.getInterfaceAttr()) {
        call.emitOpError() << "module evaluation is invalid in a transaction";
        return failure();
      }
      // A queue or memory access stages its own transfer; the resource
      // commits it on the same edge and contributes no transaction cell.
      if (!call.getSelfAttr() &&
          (isa<ac::QueueType>(call.getReceiver().getType()) ||
           isa<ac::PrimitiveType>(call.getReceiver().getType())))
        continue;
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
      gfir::MethodOp symbol =
          gfir::findMethod(target->op, call.getInterfaceAttr());
      auto found = target->methodIndices.find(symbol.getOperation());
      if (found == target->methodIndices.end()) {
        call.emitOpError() << "called method is not defined by the receiver";
        return failure();
      }
      if (failed(collectTransactionCells(
              *target, target->methods[found->second].op, receiver, active, cells,
              writes)))
        return failure();
    }
    return success();
  };
  return visitBlock(*body);
}

// The accesses one block of an ordered body stages: `prefix` is the receiver
// keys from the Rule's definition outward, `arms` the branch arms on the way
// and `trip` the iterations of the loops around. A Method call contributes
// the accesses of its body behind its receiver key, under `via` and `entry`.
LogicalResult StructuredEmitter::collectPortAccesses(
    DefinitionFacts &owner, Block &body, ArrayRef<std::string> prefix,
    ArrayRef<std::pair<Operation *, unsigned>> arms, unsigned trip,
    ArrayRef<StringRef> via, Operation *entry,
    const DenseMap<Value, Value> &captures, RulePortAccesses &out) {
  for (Operation &op : body) {
    if (auto branch = dyn_cast<gfir::IfOp>(op)) {
      for (unsigned arm = 0; arm != 2; ++arm) {
        auto deeper = llvm::to_vector(arms);
        deeper.emplace_back(&op, arm);
        if (failed(collectPortAccesses(
                owner,
                arm == 0 ? branch.getThenBody().front()
                         : branch.getElseBody().front(),
                prefix, deeper, trip, via, entry, captures, out)))
          return failure();
      }
      continue;
    }
    if (auto loop = dyn_cast<gfir::LoopOp>(op)) {
      if (failed(collectPortAccesses(owner, loop.getBody().front(), prefix,
                                     arms, trip * loop.getTripCount(), via,
                                     entry, captures, out)))
        return failure();
      continue;
    }
    auto call = dyn_cast<gfir::CallOp>(op);
    if (!call || !call.getInterfaceAttr())
      continue;
    StringRef interface = call.getInterfaceAttr().getValue();
    if (!call.getSelfAttr() &&
        isa<ac::QueueType>(call.getReceiver().getType()))
      continue;
    if (!call.getSelfAttr() &&
        isa<ac::PrimitiveType>(call.getReceiver().getType())) {
      // A memory access; a result read claims no port.
      if (interface != "request" && interface != "write")
        continue;
      Value handle = call.getReceiver();
      while (auto argument = dyn_cast<BlockArgument>(handle)) {
        auto captured = captures.find(argument);
        if (captured == captures.end())
          break;
        handle = captured->second;
      }
      auto memory = handle.getDefiningOp<gfir::MemoryOp>();
      if (!memory || !owner.memoryIndices.count(memory))
        return call->emitOpError() << "memory access receiver is not local";
      PortAccess access;
      access.memory = memory;
      access.path.assign(prefix.begin(), prefix.end());
      access.write = interface == "write";
      if (auto port = call.getPortAttr())
        access.port = static_cast<unsigned>(port.getInt());
      access.trip = trip;
      access.arms.assign(arms.begin(), arms.end());
      access.via.assign(via.begin(), via.end());
      access.entry = entry ? entry : &op;
      access.op = &op;
      out.accesses.push_back(std::move(access));
      continue;
    }
    // A Method call: its accesses join the Rule's, behind the receiver.
    DefinitionFacts *target = &owner;
    auto deeper = llvm::to_vector(prefix);
    auto deeperVia = llvm::to_vector(via);
    deeperVia.push_back(interface);
    DenseMap<Value, Value> calleeCaptures;
    if (!call.getSelfAttr()) {
      auto resolved = definitionForRef(call.getReceiver().getType(), call);
      if (failed(resolved))
        return failure();
      target = *resolved;
      auto key = receiverExpression(owner, call.getReceiver(), captures);
      if (failed(key))
        return failure();
      deeper.push_back(*key);
    }
    gfir::MethodOp method =
        gfir::findMethod(target->op, call.getInterfaceAttr());
    auto found = target->methodIndices.find(method.getOperation());
    if (found == target->methodIndices.end())
      return call->emitOpError()
             << "called method is not defined by the receiver";
    const unsigned explicitInputs = method.getFunctionType().getNumInputs();
    for (auto [index, argument] :
         llvm::enumerate(method.getBody().front().getArguments()))
      if (index >= explicitInputs)
        calleeCaptures[argument] =
            method.getCaptures()[index - explicitInputs];
    if (failed(collectPortAccesses(*target, method.getBody().front(), deeper,
                                   arms, trip, deeperVia, &op, calleeCaptures,
                                   out)))
      return failure();
  }
  return success();
}

LogicalResult StructuredEmitter::checkMemoryPorts() {
  DenseMap<Operation *, RulePortAccesses> rules;
  for (DefinitionFacts &definition : definitions_)
    for (RuleFacts &rule : definition.rules) {
      Block &body = rule.op.getBody().front();
      RulePortAccesses &collected = rules[rule.op.getOperation()];
      DenseMap<Value, Value> captures;
      for (auto [argument, capture] :
           llvm::zip(body.getArguments(), rule.op.getCaptures()))
        captures[argument] = capture;
      // The reads and comparisons a guard is built from precede it in the
      // body, so this takes every guard rather than a leading run.
      for (Operation &op : body)
        if (auto guard = dyn_cast<gfir::GuardOp>(op))
          collected.guards.push_back(guard.getPredicate());
      if (failed(collectPortAccesses(definition, body, {}, {}, 1, {}, nullptr,
                                     captures, collected)))
        return failure();
    }
  if (llvm::none_of(rules, [](const auto &entry) {
        return !entry.second.accesses.empty();
      }))
    return success();

  // One instance of the root closure: its path of instance names and, per
  // formal, the instance bound to it.
  struct Instance {
    SmallVector<std::string> path;
    DefinitionFacts *definition = nullptr;
    std::map<std::string, SmallVector<std::string>> bindings;
  };
  std::vector<Instance> instances;
  std::map<std::string, unsigned> byPath;
  auto join = [](ArrayRef<std::string> path) {
    return llvm::join(path, "/");
  };
  // The instance path as the runtime names it in its records.
  auto display = [](const SmallVector<std::string> &path) -> std::string {
    return path.empty() ? std::string("root")
                        : "root/" + llvm::join(path, "/");
  };
  // The instance a receiver key names, seen from the instance at `path`.
  auto step = [&](const SmallVector<std::string> &path,
                  const std::string &key) -> SmallVector<std::string> {
    if (key.starts_with("pyc_formal_"))
      return instances[byPath[join(path)]].bindings.find(key)->second;
    auto child = path;
    child.push_back(key.substr(std::string("pyc_child_").size()));
    return child;
  };
  std::function<LogicalResult(DefinitionFacts &, SmallVector<std::string>,
                              std::map<std::string, SmallVector<std::string>>)>
      instantiate =
          [&](DefinitionFacts &definition, SmallVector<std::string> path,
              std::map<std::string, SmallVector<std::string>> bindings)
          -> LogicalResult {
    byPath[join(path)] = instances.size();
    instances.push_back({path, &definition, std::move(bindings)});
    for (ChildFacts &child : definition.children) {
      DefinitionFacts &callee = definitions_[child.callee];
      std::map<std::string, SmallVector<std::string>> childBindings;
      for (auto [index, argument] : llvm::enumerate(
               callee.op.getBody().front().getArguments())) {
        if (!isa<ac::ModuleRefType>(argument.getType()))
          continue;
        auto binding = receiverExpression(
            definition, child.op.getParams()[index], DenseMap<Value, Value>());
        if (failed(binding))
          return failure();
        childBindings[callee.formalMembers.at(argument)] = step(path, *binding);
      }
      auto childPath = path;
      childPath.push_back(std::string(child.op.getSymName()));
      if (failed(instantiate(callee, childPath, std::move(childBindings))))
        return failure();
    }
    return success();
  };
  if (failed(instantiate(definitions_[program.rootIndex], {}, {})))
    return failure();

  // Where an access of a Rule of one instance lands: the display path of the
  // memory instance it reaches, and the instance whose Rule stages it.
  struct Landing {
    std::string memory;
    std::string instance;
    RulePortAccesses *ruleAccesses = nullptr;
    Operation *rule = nullptr;
    PortAccess *access = nullptr;
  };
  std::map<std::string, SmallVector<Landing, 4>> ports;
  for (const Instance &instance : instances)
    for (RuleFacts &rule : instance.definition->rules) {
      // Every Rule is in the map since the collection, and find inserts
      // nothing, so the pointer a landing keeps stays valid.
      auto found = rules.find(rule.op.getOperation());
      if (found == rules.end())
        return rule.op.emitOpError() << "memory accesses were not collected";
      RulePortAccesses *collected = &found->second;
      for (PortAccess &access : collected->accesses) {
        auto owner = instance.path;
        for (const std::string &key : access.path)
          if (key != "self")
            owner = step(owner, key);
        Landing landing;
        landing.instance = display(instance.path);
        landing.memory = display(owner) + "/" +
                          std::string(access.memory.getSymName());
        landing.ruleAccesses = collected;
        landing.rule = rule.op.getOperation();
        landing.access = &access;
        std::string port = landing.memory + (access.write ? " write" : " read");
        if (!access.write)
          port += " " + std::to_string(access.port);
        ports[port].push_back(landing);
      }
    }

  // A guard predicate decomposed for complement checks. It is a value of the
  // owning Module's graph, its negation, or a one-bit value compared with a
  // constant: for a one-bit subject, two different constants exhaust it, so
  // the two comparisons are complementary.
  struct GuardTerm {
    Value value;
    bool negated = false;
    Value compared;
    uint64_t constant = 0;
    bool comparison = false;
  };
  auto normalized = [&](Value value) -> GuardTerm {
    // The same subject in two Rules of one instance: a capture, or a state
    // read, resolves to the one value of the owning Module's graph.
    auto unbound = [&](Value candidate) -> Value {
      while (true) {
        if (auto argument = dyn_cast<BlockArgument>(candidate)) {
          auto owner = dyn_cast<gfir::RuleOp>(
              argument.getOwner()->getParentOp());
          if (!owner || argument.getArgNumber() >= owner.getCaptures().size())
            return candidate;
          candidate = owner.getCaptures()[argument.getArgNumber()];
          continue;
        }
        auto read = dyn_cast_or_null<gfir::ReadOp>(candidate.getDefiningOp());
        if (!read)
          return candidate;
        candidate = read.getState();
      }
    };
    value = unbound(value);
    GuardTerm result;
    if (auto unary = value.getDefiningOp<ac::BitsUnaryOp>())
      if (unary.getOpcode() == "not") {
        result.value = unbound(unary.getInput());
        result.negated = true;
        return result;
      }
    auto compare = dyn_cast_or_null<ac::BitsCompareOp>(value.getDefiningOp());
    if (!compare || compare.getPredicate() != "eq")
      return result;
    Value subject = unbound(compare.getLhs());
    // The width comes from the compared value; the subject itself may
    // resolve to a state handle whose type is not Bits.
    Type subjectType = compare.getLhs().getType();
    Value literal = compare.getRhs();
    uint64_t low = 0;
    if (auto extract = dyn_cast_or_null<ac::BitsExtractOp>(
            literal.getDefiningOp())) {
      auto position = unsignedInteger(extract.getLow(), compare);
      if (failed(position))
        return result;
      low = *position;
      literal = extract.getInput();
    }
    auto bits = dyn_cast<ac::BitsType>(subjectType);
    auto constant =
        dyn_cast_or_null<ac::BitsConstantOp>(literal.getDefiningOp());
    if (!bits || !constant)
      return result;
    auto subjectWidth = width(bits, compare);
    auto number = integer(constant.getValue(), compare);
    if (failed(subjectWidth) || *subjectWidth != 1 || failed(number))
      return result;
    result.compared = subject;
    result.comparison = true;
    result.constant = number->lshr(low).getZExtValue() & 1;
    return result;
  };
  auto complementary = [](const GuardTerm &left, const GuardTerm &right) {
    if (left.comparison && right.comparison)
      return left.compared == right.compared &&
             left.constant != right.constant;
    return left.value == right.value && left.negated != right.negated;
  };
  auto describe = [](const PortAccess &access) -> std::string {
    return access.write ? std::string("write port")
                        : "read port " + std::to_string(access.port);
  };
  // The Rule an access belongs to, and the Methods it comes through.
  auto origin = [&](const Landing &landing) -> std::string {
    std::string text =
        "Rule '" + cast<gfir::RuleOp>(landing.rule).getSymName().str() +
        "' of instance '" + landing.instance + "'";
    if (!landing.access->via.empty())
      text += " through '" + llvm::join(landing.access->via, "'.'") + "'";
    return text;
  };
  for (auto &[port, landings] : ports)
    for (auto first = landings.begin(); first != landings.end(); ++first) {
      if (first->access->trip > 1)
        return first->access->entry->emitOpError()
               << "memory '" << first->memory << "': its "
               << describe(*first->access) << " is used inside a loop of "
               << first->access->trip << " iterations in " << origin(*first);
      for (auto second = std::next(first); second != landings.end(); ++second) {
        bool exclusive = false;
        if (first->instance == second->instance &&
            first->rule == second->rule) {
          // The same Rule evaluation: different arms of one branch.
          for (auto [x, y] :
               llvm::zip(first->access->arms, second->access->arms))
            if (x != y) {
              exclusive = true;
              break;
            }
        } else if (first->instance == second->instance) {
          // Two Rules of one instance: guards that negate each other.
          for (Value left : first->ruleAccesses->guards)
            for (Value right : second->ruleAccesses->guards) {
              auto lt = normalized(left);
              auto rt = normalized(right);
              if (complementary(lt, rt))
                exclusive = true;
            }
        }
        if (!exclusive)
          return second->access->entry->emitOpError()
                 << "memory '" << second->memory << "': its "
                 << describe(*second->access)
                 << " may be used twice in one step, here in "
                 << origin(*second) << " and at "
                 << first->access->entry->getLoc() << " in "
                 << origin(*first);
      }
    }
  return success();
}

// A fixed-range loop carries its locals as mutable variables. Each iteration
// reads the values it entered with, and its step assigns the next ones before
// an optional break. The results are the carried values and the natural flag.
LogicalResult BodyEmitter::emitLoop(gfir::LoopOp loop) {
  Block &body = loop.getBody().front();
  const unsigned carried =
      static_cast<unsigned>(loop.getInitial().size());
  if (body.getNumArguments() != carried + 1 || loop.getNumResults() != carried + 1)
    return loop.emitOpError() << "loop shape is not carried values and flag";
  SmallVector<std::string> variables;
  SmallVector<std::string> types;
  for (Value initial : loop.getInitial()) {
    auto type = emitter.type(initial.getType(), loop);
    auto expression = value(initial);
    if (failed(type) || failed(expression))
      return failure();
    const std::string name = "pyc_v" + std::to_string(next_++);
    out << "    " << *type << ' ' << name << " = " << *expression << ";\n";
    variables.push_back(name);
    types.push_back(*type);
  }
  const std::string natural = "pyc_v" + std::to_string(next_++);
  const std::string ordinal = "pyc_i" + std::to_string(next_++);
  out << "    bool " << natural << " = true;\n"
      << "    for (std::int64_t " << ordinal << " = 0; " << ordinal << " < "
      << loop.getTripCount() << "; ++" << ordinal << ") {\n";
  expressions_[body.getArgument(0)] = ordinal;
  // Everything declared from here on is rebuilt on every iteration.
  ++loopDepth_;
  for (unsigned index = 0; index < carried; ++index) {
    const std::string entry = "pyc_v" + std::to_string(next_++);
    out << "      " << types[index] << ' ' << entry << " = "
        << variables[index] << ";\n";
    expressions_[body.getArgument(index + 1)] = entry;
    locals_.insert(body.getArgument(index + 1));
    depth_[body.getArgument(index + 1)] = loopDepth_;
  }
  for (Operation &op : body) {
    if (auto step = dyn_cast<gfir::StepOp>(op)) {
      // Each carried value is stored as soon as it is read; none of them
      // reads the variables they are stored into.
      for (auto [index, carriedValue] : llvm::enumerate(step.getValues()))
        if (failed(store(variables[index], carriedValue)))
          return failure();
      if (Value stop = step.getBreakIf()) {
        auto expression = BodyEmitter::value(stop);
        if (failed(expression))
          return failure();
        out << "      " << natural << " = !((" << *expression
            << ").toBool());\n";
      }
      if (step.getBreakIf())
        out << "      if (!" << natural << ") break;\n";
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
      auto condition = value(guard.getPredicate());
      if (failed(condition))
        return failure();
        out << "      if (!(" << *condition << ").toBool()) return false;\n";
        continue;
      }
      if (deferredUpdate(op))
        continue;
      if (op.getNumResults() != 0 ||
          isa<gfir::CallOp, func::CallOp, gfir::IfOp, gfir::LoopOp>(op)) {
        if (failed(materialize(&op)))
          return failure();
        continue;
    }
    return op.emitOpError() << "loop statement is not supported by structured "
                               "flow";
  }
  --loopDepth_;
  out << "    }\n";
  for (auto [index, result] : llvm::enumerate(loop.getResults())) {
    auto resultType = emitter.type(result.getType(), loop);
    if (failed(resultType))
      return failure();
    if (index < carried)
      define(result, *resultType, variables[index]);
    else
      define(result, *resultType,
             *resultType + "(" + natural + " ? 1u : 0u)");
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
  // The Rule owns the queue transfers and memory accesses its body and the
  // Methods it calls stage, on any instance.
  out << "    pyc_flow_tx pyc_tx;\n";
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
  // A failed transaction restores every journal it touched, like the cell
  // candidates above; a fired one keeps its transfers.
  out << "    if (!pyc_fired) pyc_tx.rollback();\n";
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
  // The views follow the explicit arguments and the results.
  for (auto [index, view] : llvm::enumerate(method.views)) {
    auto viewType = type(view.getType(), method.op);
    if (failed(viewType))
      return failure();
    if (!first)
      out << ", ";
    first = false;
    out << "const " << *viewType << " &pyc_view_" << index;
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
       llvm::zip(definition.inputTypes, definition.inputMembers)) {
    // A borrowed input starts at a zero value: a child that no evaluation
    // calls, one kept only for its own Rules, never gets one from a parent.
    if (definition.borrowedInputs)
      out << "  const " << type << " *" << member << " = &pyc_zero<" << type
          << ">;\n";
    else
      out << "  " << type << ' ' << member << "{};\n";
  }
  if (definition.outputCall) {
    // The outputs are the fields of the stored result of one helper call.
    auto storage = type(definition.outputCall->getResult(0).getType(),
                        definition.outputCall);
    if (failed(storage))
      return failure();
    out << "  " << *storage << " pyc_outputs{};\n";
  } else
    for (auto [type, member] :
         llvm::zip(definition.outputTypes, definition.outputMembers))
      out << "  " << type << ' ' << member << "{};\n";
  // A fixed-point execution root has no physical clock or reset ports. The
  // host drives one reset bit per step instead, and the commit edge of every
  // state in the root closure honours it.
  if (program.fixedPoint)
    out << "  pyc_bit pyc_reset{};\n";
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
  if (program.fixedPoint && definition.op == program.definitions[program.rootIndex])
    out << "  const " << definition.states.front().type
        << " &pyc_committed_state() const { return "
        << definition.states.front().member << ".q; }\n";
  out << "  void pyc_clear_candidates() {\n";
  for (StateFacts &state : definition.states)
    out << "    " << state.member << ".open = false;\n    " << state.member
        << ".pendingOpen = false;\n";
  for (ChildFacts &child : definition.children)
    out << "    " << child.member << "->pyc_clear_candidates();\n";
  out << "  }\n";
  // Pass control of the step's queue transfers, over the whole subtree: a
  // new pass starts every staged access over.
  out << "  void pyc_tx_clear_journal() {\n";
  for (QueueFacts &queue : definition.queues)
    out << "    " << queue.member << ".tx_clear_journal();\n";
  for (MemoryFacts &memory : definition.memories)
    out << "    " << memory.member << ".tx_clear_journal();\n";
  for (ChildFacts &child : definition.children)
    out << "    " << child.member << "->pyc_tx_clear_journal();\n";
  out << "  }\n";
  // Pass control of the step's queue transfers, over the whole subtree.
  for (auto [query, method] :
       {std::pair{"pyc_tx_overflow", "tx_overflow"},
        std::pair{"pyc_tx_progress", "tx_progress"}}) {
    out << "  bool " << query << "() const {\n";
    for (QueueFacts &queue : definition.queues)
      out << "    if (" << queue.member << "." << method << "()) return true;\n";
    for (ChildFacts &child : definition.children)
      out << "    if (" << child.member << "->" << query << "()) return true;\n";
    out << "    return false;\n"
        << "  }\n";
  }
  for (auto [action, method] :
       {std::pair{"pyc_tx_credit_pops", "tx_credit_pops"},
        std::pair{"pyc_tx_drop_credits", "tx_drop_credits"}}) {
    out << "  void " << action << "() {\n";
    for (QueueFacts &queue : definition.queues)
      out << "    " << queue.member << "." << method << "();\n";
    for (ChildFacts &child : definition.children)
      out << "    " << child.member << "->" << action << "();\n";
    out << "  }\n";
  }
  if (program.fixedPoint) {
    out << "  void pyc_propagate_reset() {\n";
    for (ChildFacts &child : definition.children)
      out << "    " << child.member << "->pyc_reset = pyc_reset;\n    "
          << child.member << "->pyc_propagate_reset();\n";
    out << "  }\n";
  }
  out << "  void Build() override {\n    SetObjectCapacity("
      << definition.children.size() << ");\n";
  for (ChildFacts &child : definition.children) {
    DefinitionFacts &callee = definitions_[child.callee];
    out << "    " << child.member << " = std::make_shared<" << callee.type
        << ">(" << quoted(child.op.getSymName()) << ", GetSim());\n"
        << "    AddSubmodule(" << child.member << ");\n"
        << "    " << child.member
        << "->pyc_bind(pyc_sink_, pyc_instance_ + \"/\" + "
        << child.member << "->Name(), pyc_observation_base_ + "
        << child.observationBase << ");\n";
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
  // The reset value is closed, so one evaluation per instance serves every
  // commit edge and every Reset() of it.
  if (!definition.states.empty()) {
    BodyEmitter initialValues(*this, definition, out);
    for (StateFacts &state : definition.states) {
      if (failed(validateClosedInitial(state.op.getInitial())))
        return failure();
      auto initialValue = initialValues.value(state.op.getInitial());
      if (failed(initialValue))
        return failure();
      out << "    " << state.member << ".reset = " << *initialValue << ";\n";
    }
  }
  out << "    BuildInnerQueues();\n    BuildChildren();\n  }\n"
      // The root evaluates a step in passes. The first grants no pop credit;
      // each later one credits the pops the previous pass staged, so a push
      // that a later pop of the same pass makes room for is admitted next
      // time. The passes stop when no such pair is left, or without credit
      // when a credited pop did not stage again. Only the last pass counts.
      // A child runs once per pass of its parent.
      << "  void Work() override {\n"
      << "    bool pyc_settled = false;\n"
      << "    for (unsigned pyc_pass = 0;; ++pyc_pass) {\n"
      << "    if (static_cast<gfsim::flow::SimModule *>(this)->Parent() == nullptr) pyc_clear_candidates();\n"
      << "    pyc_begin_round();\n";
  BodyEmitter graph(*this, definition, out);
  for (QueueFacts &queue : definition.queues) {
    // The bound input side stages one transfer per cycle; unbound sides
    // stay idle and are driven inside transactions.
    auto payloadType = type(queue.op.getElement(), queue.op);
    if (failed(payloadType))
      return failure();
    std::string inValid = "pyc_false", outReady = "pyc_false";
    std::string inData = *payloadType + "{}";
    if (queue.op.getInValid()) {
      auto expression = graph.value(queue.op.getInValid());
      if (failed(expression))
        return failure();
      inValid = *expression;
    }
    if (queue.op.getInData()) {
      auto expression = graph.value(queue.op.getInData());
      if (failed(expression))
        return failure();
      inData = *expression;
    }
    if (queue.op.getOutReady()) {
      auto expression = graph.value(queue.op.getOutReady());
      if (failed(expression))
        return failure();
      outReady = *expression;
    }
    // A clocked module has no per-cycle reset wire: the queue resets only
    // through the module's Reset().  The fixed-point root propagates its
    // reset bit to every module of the closure.
    const char *resetArgument =
        program.fixedPoint ? "pyc_reset" : "pyc_false";
    out << "    " << queue.member << ".prepare(" << resetArgument << ", "
        << inValid << ", " << inData << ", " << outReady << ");\n";
  }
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
  // A stored result already holds the outputs that are its fields.
  const auto bare = [](std::string text) {
    text.erase(std::remove(text.begin(), text.end(), '('), text.end());
    text.erase(std::remove(text.begin(), text.end(), ')'), text.end());
    return text;
  };
  for (auto [index, result] : llvm::enumerate(yield.getValues())) {
    const std::string access = outputAccess(definition, index);
    if (definition.outputCall) {
      auto expression = graph.value(result);
      if (failed(expression))
        return failure();
      if (bare(*expression) == access)
        continue;
    }
    if (failed(graph.store(access, result)))
      return failure();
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
  out << "    if (static_cast<gfsim::flow::SimModule *>(this)->Parent() != nullptr || pyc_settled) break;\n"
      // A credited pop that did not stage again leaves a push without its
      // room: the pass overflows, and the step settles without credit.
      << "    if (pyc_pass != 0 && pyc_tx_overflow()) {\n"
      << "      pyc_tx_drop_credits();\n      pyc_tx_clear_journal();\n"
      << "      pyc_settled = true;\n      continue;\n    }\n"
      // A pop staged after a push of the same FIFO was refused makes room
      // for it only in the next pass. Without such a pair this pass stands.
      << "    if (!pyc_tx_progress()) break;\n"
      << "    pyc_tx_credit_pops();\n"
      << "    pyc_tx_clear_journal();\n"
      << "    }\n"
      << "  }\n"
      << "  void Xfer() override {\n    pyc_publish_failure();\n"
      << "    if (pyc_failed()) return;\n";
  for (StateFacts &state : definition.states) {
    if (program.fixedPoint) {
      // The synchronous reset wins over the transaction candidate, as it does
      // for a register with a reset term.
      if (failed(validateClosedInitial(state.op.getInitial())))
        return failure();
      out << "    if (pyc_reset.toBool()) {\n      " << state.member
          << ".q = " << state.member << ".reset;\n    } else if (" << state.member
          << ".pendingOpen) " << state.member << ".q = " << state.member
          << ".pending;\n";
    } else {
      out << "    if (" << state.member << ".pendingOpen) " << state.member
          << ".q = " << state.member << ".pending;\n";
    }
    out << "    " << state.member << ".pendingOpen = false;\n    "
        << state.member << ".open = false;\n";
  }
  for (QueueFacts &queue : definition.queues)
    out << "    " << queue.member << ".commit();\n";
  for (MemoryFacts &memory : definition.memories)
    out << "    " << memory.member << ".commit();\n";
  for (ChildFacts &child : definition.children)
    out << "    " << child.member << "->Xfer();\n";
  out << "    pyc_commit_events();\n  }\n"
      << "  void Reset() override {\n    pyc_begin_round();\n";
  for (StateFacts &state : definition.states)
    out << "    " << state.member << ".q = " << state.member
        << ".reset;\n    " << state.member << ".cand = " << state.member
        << ".q;\n    " << state.member << ".pending = " << state.member
        << ".q;\n    " << state.member << ".open = false;\n    " << state.member
        << ".pendingOpen = false;\n";
  for (QueueFacts &queue : definition.queues)
    out << "    " << queue.member << ".reset();\n";
  for (MemoryFacts &memory : definition.memories)
    out << "    " << memory.member << ".reset();\n";
  out << "    ResetChildren();\n  }\n"
      << "  void ReportStat() override { ReportChildren(); }\n";  for (RuleFacts &rule : definition.rules)
    if (failed(emitRule(definition, rule, out)))
      return failure();
  for (MethodFacts &method : definition.methods)
    if (failed(emitMethod(definition, method, out)))
      return failure();
  // One accessor per view of a Method: the value the view names, read in
  // the transaction that is current in this Module.
  for (MethodFacts &method : definition.methods)
    for (auto [index, view] : llvm::enumerate(method.views)) {
      auto viewType = type(view.getType(), method.op);
      if (failed(viewType))
        return failure();
      out << "  " << *viewType << " " << viewAccessor(method, index)
          << " {\n";
      BodyEmitter emitter(*this, definition, out);
      emitter.transactional = true;
      auto expression = emitter.value(view);
      if (failed(expression))
        return failure();
      out << "    return " << *expression << ";\n"
          << "  }\n";
    }
  // Child instance handles stay public: a parent's transaction cells reach
  // through them, like the public cell accessors.
  for (ChildFacts &child : definition.children)
    out << "  std::shared_ptr<" << definitions_[child.callee].type << "> "
        << child.member << ";\n";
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
  for (QueueFacts &queue : definition.queues) {
    auto payloadType = type(queue.op.getElement(), queue.op);
    if (failed(payloadType))
      return failure();
    out << "  pyc_flow_fifo<" << *payloadType << "> " << queue.member << "{"
        << quoted(queue.op.getSymName()) << ", "
        << queue.op.getDepthAttr().getInt() << "U, "
        << (queue.op.getPolicy() == "downstream_pop" ? "true" : "false")
        << "};\n";
  }
  for (MemoryFacts &memory : definition.memories) {
    auto elementType = type(memory.op.getElement(), memory.op);
    if (failed(elementType))
      return failure();
    out << "  pyc_flow_memory<" << *elementType << "> " << memory.member
        << "{" << quoted(memory.op.getSymName()) << ", "
        << memory.op.getDepthAttr().getInt() << "U};\n";
  }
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
  std::function<LogicalResult(DefinitionFacts &, uint64_t,
                              const std::string &)>
      emitEntries = [&](DefinitionFacts &definition, uint64_t instanceBase,
                        const std::string &path) -> LogicalResult {
    for (RuleFacts &rule : definition.rules)
      for (auto [observation, effect] :
           llvm::enumerate(rule.observations)) {
        auto identity =
            effect->getAttrOfType<DictionaryAttr>("observation_id");
        auto registration =
            emissionMetadataJson(identity.get("registration"), effect);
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
        const uint64_t base =
            instanceBase + rule.observationOffsets[observation];
        for (size_t lane = 0; lane < count; ++lane)
          out << "    {" << (base + lane) << ", " << quoted(effect.getKind())
              << ", " << quoted(path) << ", " << quoted(*registration) << ", "
              << quoted(*site) << ", " << quoted(*spec) << ", "
              << (effect.getValues().empty() ? "false" : "true") << ", "
              << quoted(report ? report.getValue() : StringRef()) << ", "
              << lane << ", " << count << "},\n";
      }
    for (ChildFacts &child : definition.children)
      if (failed(emitEntries(definitions_[child.callee],
                             instanceBase + child.observationBase,
                             path + "/" +
                                 child.op.getSymName().str())))
        return failure();
    return success();
  };
  if (failed(emitEntries(definitions_[program.rootIndex], 0, "root")))
    return failure();
  out << "  };\n  return entries;\n}\n";
  return text;
}

LogicalResult StructuredEmitter::emitHelper(func::FuncOp helper,
                                            DefinitionFacts &context,
                                            llvm::raw_ostream &out,
                                            bool definition) {
  out << "void " << helperNames_.lookup(helper) << "(";
  bool first = true;
  for (auto [index, input] :
       llvm::enumerate(helper.getFunctionType().getInputs())) {
    auto inputType = type(input, helper);
    if (failed(inputType))
      return failure();
    if (!first)
      out << ", ";
    first = false;
    out << "const " << *inputType << " &pyc_argument_" << index;
  }
  for (auto [index, result] :
       llvm::enumerate(helper.getFunctionType().getResults())) {
    auto resultType = type(result, helper);
    if (failed(resultType))
      return failure();
    if (!first)
      out << ", ";
    first = false;
    out << *resultType << " &pyc_output_" << index;
  }
  if (!definition) {
    out << ");\n";
    return success();
  }
  out << ") {\n";
  // The body's single return stores every result, so none is zeroed first.
  BodyEmitter body(*this, context, helper, out);
  if (failed(body.emit()))
    return failure();
  out << "  return;\n}\n";
  return success();
}

LogicalResult StructuredEmitter::validateClosedInitial(Value value) {
  Operation *op = value.getDefiningOp();
  if (!op)
    return emitError(value.getLoc()) << "state initializer has no definition";
  if (isa<ac::BitsConstantOp, ac::BitsConstant4Op>(op))
    return success();
  if (auto create = dyn_cast<ac::StructCreateOp>(op)) {
    for (Value field : create.getValues())
      if (failed(validateClosedInitial(field)))
        return failure();
    return success();
  }
  if (auto create = dyn_cast<ac::TableCreateOp>(op)) {
    for (Value element : create.getInputs())
      if (failed(validateClosedInitial(element)))
        return failure();
    return success();
  }
  if (auto splat = dyn_cast<ac::TableSplatOp>(op))
    return validateClosedInitial(splat.getInput());
  if (auto call = dyn_cast<func::CallOp>(op)) {
    // A packaged pure helper applied to closed arguments yields a closed
    // value; the unit verifier already keeps every helper body pure.
    Operation *callee = SymbolTable::lookupSymbolIn(package, call.getCalleeAttr());
    if (!helperNames_.contains(callee))
      return op->emitOpError()
             << "state initializer calls a helper outside the package";
    for (Value argument : call.getOperands())
      if (failed(validateClosedInitial(argument)))
        return failure();
    return success();
  }
  return op->emitOpError()
         << "structured flow requires a closed scalar/aggregate state initializer";
}

LogicalResult StructuredEmitter::emitEnum(ac::EnumOp declaration,
                                          llvm::raw_ostream &out) {
  auto name = qualified(declaration.getSymName(), declaration);
  if (failed(name))
    return failure();
  SmallVector<StringRef> parts;
  StringRef(*name).split(parts, "::");
  for (StringRef part : ArrayRef<StringRef>(parts).drop_back())
    out << "namespace " << part << " {\n";
  // A nominal enum is one Bits carrier with the declared member codes;
  // equality compares the code, matching the routed flow target.
  out << "struct " << parts.back() << " {\n  gfsim::Bits<"
      << declaration.getWidth().getCanonicalValue() << "> code{};\n"
      << "  bool operator==(const struct " << parts.back()
      << " &) const = default;\n};\n"
      << "template <class Visitor>\nvoid pyc_for_each_bits(" << parts.back()
      << " &value, Visitor &visit) { visit(value.code); }\n";
  // Member constants: one static function per declared code.
  uint64_t carrierWidth = 0;
  {
    StringRef widthText = declaration.getWidth().getCanonicalValue();
    if (widthText.getAsInteger(10, carrierWidth))
      return declaration.emitOpError() << "enum width is not a decimal integer";
  }
  for (Attribute raw : declaration.getMembers()) {
    auto member = cast<DictionaryAttr>(raw);
    auto memberName =
        legal(member.getAs<StringAttr>("name").getValue(), declaration);
    if (failed(memberName))
      return failure();
    StringRef codeText =
        cast<ac::MathIntAttr>(member.get("code")).getCanonicalValue();
    llvm::APInt code(128, 0);
    for (char digit : codeText)
      code = code * 10 + static_cast<uint64_t>(digit - '0');
    if (code.getHiBits(64) != 0)
      return declaration.emitOpError() << "enum member code is too large";
    auto literal = bitsLiteral(carrierWidth, code, declaration);
    if (failed(literal))
      return failure();
    out << "inline " << parts.back() << " " << *memberName << "() { return "
        << parts.back() << "{" << *literal << "}; }\n";
  }
  for (size_t index = 1; index < parts.size(); ++index)
    out << "} // namespace\n";
  return success();
}

LogicalResult StructuredEmitter::emitRecord(ac::StructOp record,
                                            llvm::raw_ostream &out,
                                            DenseSet<Operation *> &done) {
  if (done.contains(record))
    return success();
  for (Attribute raw : record.getFields()) {
    auto field = cast<DictionaryAttr>(raw);
    auto nested = dyn_cast<ac::StructType>(field.getAs<TypeAttr>("type").getValue());
    if (!nested)
      continue;
    auto declaration = analysis.lookupStruct(nested);
    if (!declaration || failed(emitRecord(declaration, out, done)))
      return record.emitOpError() << "nested Struct declaration is unresolved";
  }
  done.insert(record);
  auto name = qualified(record.getSymName(), record);
  if (failed(name))
    return failure();
  SmallVector<StringRef> parts;
  StringRef(*name).split(parts, "::");
  for (StringRef part : ArrayRef<StringRef>(parts).drop_back())
    out << "namespace " << part << " {\n";
  out << "struct " << parts.back() << " {\n";
  SmallVector<std::string> members;
  for (Attribute raw : record.getFields()) {
    auto field = cast<DictionaryAttr>(raw);
    auto fieldType = type(field.getAs<TypeAttr>("type").getValue(), record);
    auto member = legal(field.getAs<StringAttr>("name").getValue(), record);
    if (failed(fieldType) || failed(member))
      return failure();
    out << "  " << *fieldType << ' ' << *member << "{};\n";
    members.push_back(*member);
  }
  out << "  bool operator==(const struct " << parts.back()
      << " &) const = default;\n};\n"
      << "template <class Visitor>\nvoid pyc_for_each_bits(" << parts.back()
      << " &value, Visitor &visit) {\n  using ::pyc_for_each_bits;\n";
  for (const std::string &member : members)
    out << "  pyc_for_each_bits(value." << member << ", visit);\n";
  out << "}\n";
  for (size_t index = 1; index < parts.size(); ++index)
    out << "} // namespace\n";
  return success();
}

// The packed port layout the fixed-point host drives. It follows the legacy
// physical port list: source inputs, then the clock and reset of the single
// domain; the first field of a record occupies the high bits.
FailureOr<std::string> StructuredEmitter::portMap(DefinitionFacts &root) {
  gfir::ModuleOp module = root.op;
  ac::HardwareBindings bindings;
  bindings.owner = module;
  llvm::json::Array inputs, outputs;
  auto describe = [&](Type type, StringRef name,
                      unsigned ordinal) -> FailureOr<llvm::json::Object> {
    auto wire = legal(name, module);
    auto width = analysis.getPackedWidth(type, bindings, module);
    auto leaves = analysis.getLeaves(type, bindings, module);
    if (failed(wire) || failed(width) || failed(leaves))
      return failure();
    llvm::json::Array fields;
    for (const auto &leaf : *leaves) {
      llvm::json::Array path;
      for (auto part : leaf.path)
        path.emplace_back(part.getValue());
      fields.emplace_back(llvm::json::Object{
          {"path", std::move(path)}, {"low", leaf.low}, {"width", leaf.width}});
    }
    return llvm::json::Object{{"ordinal", ordinal},
                              {"name", name},
                              {"wire", *wire},
                              {"width", *width},
                              {"fields", std::move(fields)}};
  };
  unsigned ordinal = 0;
  for (auto [type, raw] :
       llvm::zip(module.getFunctionType().getInputs(), module.getInputNames())) {
    auto row = describe(type, cast<StringAttr>(raw).getValue(), ordinal++);
    if (failed(row))
      return failure();
    inputs.emplace_back(std::move(*row));
  }
  llvm::json::Object domains;
  for (auto [role, port] :
       {std::pair{StringRef("clock"), StringRef("pyc_clk")},
        std::pair{StringRef("reset"), StringRef("pyc_rst")}}) {
    std::string name = port.str();
    auto wire = legal(name, module);
    if (failed(wire))
      return failure();
    domains[role] = ordinal;
    llvm::json::Object leaf{{"path", llvm::json::Array{}},
                            {"low", 0},
                            {"width", 1}};
    llvm::json::Object pin{{"ordinal", ordinal++},
                           {"name", name},
                           {"wire", *wire},
                           {"width", 1}};
    pin["fields"] = llvm::json::Array{std::move(leaf)};
    inputs.emplace_back(std::move(pin));
  }
  ordinal = 0;
  for (auto [type, raw] : llvm::zip(module.getFunctionType().getResults(),
                                    module.getOutputNames())) {
    auto row = describe(type, cast<StringAttr>(raw).getValue(), ordinal++);
    if (failed(row))
      return failure();
    (*row)["availability"] = nullptr;
    outputs.emplace_back(std::move(*row));
  }
  llvm::json::Value map(llvm::json::Object{{"schema_version", 1},
                                           {"target", "cpp"},
                                           {"inputs", std::move(inputs)},
                                           {"outputs", std::move(outputs)},
                                           {"domains", std::move(domains)},
                                           {"controls", llvm::json::Array{}}});
  std::string text;
  llvm::raw_string_ostream stream(text);
  stream << map;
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
  // The fixed-point protocol names the reset wire like the legacy physical
  // port, so the same host bridge drives either target.
  std::string resetWire;
  if (program.fixedPoint) {
    auto wire = legal("pyc_rst", program.root.getOperation());
    if (failed(wire))
      return failure();
    resetWire = *wire;
    out << "    gfsim::Bits<1> " << resetWire << "{};\n";
  }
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
  if (program.fixedPoint)
    out << "    root_->pyc_reset = inputs." << resetWire << ";\n"
        << "    root_->pyc_propagate_reset();\n";
  out << "  }\n  Outputs sample() const { return {";
  for (unsigned index = 0; index < root.outputMembers.size(); ++index) {
    if (index)
      out << ", ";
    out << "root_->" << outputAccess(root, index);
  }
  out << "}; }\n";
  if (program.fixedPoint)
    out << "  const auto &committed_state() const {\n"
        << "    return root_->pyc_committed_state();\n  }\n";
  out << "  bool evaluate(bool check) {\n    root_->Work();\n"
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
      "  T pending{};\n  bool pendingOpen = false;\n"
      "  T reset{};\n};\n"
      // The value of an input that no evaluation has bound yet.
      "template <class T> inline const T pyc_zero{};\n";
  {
    llvm::raw_string_ostream out(parts.supportHeader);
    DenseSet<Operation *> records;
    for (ac::EnumOp declaration : package.getOps<ac::EnumOp>())
      if (failed(emitEnum(declaration, out)))
        return failure();
    for (ac::StructOp record : package.getOps<ac::StructOp>())
      if (failed(emitRecord(record, out, records)))
        return failure();
    for (func::FuncOp helper : helpers_)
      if (failed(emitHelper(helper, root, out, false)))
        return failure();
    for (func::FuncOp helper : helpers_)
      if (failed(emitHelper(helper, root, out, true)))
        return failure();
    out.flush();
  }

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
  if (program.fixedPoint) {
    auto map = portMap(root);
    if (failed(map))
      return failure();
    parts.portMap = *map;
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
  if (auto policy = result.root.getExecutionPolicyAttr()) {
    auto profile = policy.get("profile");
    auto stateOutput = policy.get("state_output");
    if (profile || stateOutput) {
      if (!profile || !stateOutput ||
          cast<StringAttr>(profile).getValue() != "clocked_fixedpoint_v1")
        return result.root.emitOpError()
               << "structured flow supports only the clocked_fixedpoint_v1 "
                  "execution profile";
      auto ordinal = dyn_cast<IntegerAttr>(stateOutput);
      if (!ordinal || ordinal.getValue().getZExtValue() > 1)
        return result.root.emitOpError()
               << "execution state_output must be 0 or 1";
      if (result.root.getKind() != "module")
        return result.root.emitOpError()
               << "a fixed-point execution root must be a module";
      result.fixedPoint = ordinal.getValue().getZExtValue();
    }
  }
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
  if (result.fixedPoint) {
    // The fixed-point protocol transfers one root state between the host and
    // the design. The root owns exactly one, and publishes its committed
    // value as the declared state output.
    gfir::VarOp sole;
    for (Operation &op : root.getBody().front())
      if (auto var = dyn_cast<gfir::VarOp>(op)) {
        if (sole)
          return var.emitOpError()
                 << "a fixed-point execution root owns exactly one state";
        sole = var;
      }
    auto yield =
        dyn_cast_or_null<gfir::YieldOp>(root.getBody().front().getTerminator());
    if (!sole)
      return root.emitOpError()
             << "a fixed-point execution root requires exactly one state";
    if (!yield || *result.fixedPoint >= yield.getNumOperands())
      return root.emitOpError()
             << "execution state_output names no root module output";
    auto read = yield->getOperand(*result.fixedPoint)
                    .getDefiningOp<gfir::ReadOp>();
    if (!read || read.getState().getDefiningOp<gfir::VarOp>() != sole)
      return root.emitOpError()
             << "fixed-point flow state output must be the committed read of "
                "the sole root state";
  }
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
