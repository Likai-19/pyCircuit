// Per-definition emission of the high-level flow target.
//
// One routed module becomes one gfsim::flow::SimModule. Its Work() evaluates
// the routed graph from committed Q and current inputs and stages state
// candidates, source checks and observations; its Xfer() commits them, so one
// gfsim::flow step is one clock cycle over two-state values.
#include "FlowEmitContext.h"
#include "FinalCppNames.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"
#include <string>
#include <utility>

using namespace mlir;
namespace acir::compiler {
namespace {

FailureOr<std::string> legal(StringRef raw, Operation *site) {
  return legalizeIdentifier(raw, [&] { return site->emitOpError(); });
}

// C++ string literal of one text value.
std::string quoted(StringRef value) {
  std::string text;
  llvm::raw_string_ostream out(text);
  out << '"';
  out.write_escaped(value, false);
  out << '"';
  return text;
}

// Emits Work() or Reset() of one definition. Routed SSA is materialized as
// C++ statements on first use, so a value is always defined before its
// consumer whatever the block order: routed packages hoist instances to the
// head of a block, ahead of the values that feed them.
class BodyEmitter {
public:
  // Statements go to `storage` so the caller can wrap them in a round loop.
  BodyEmitter(FlowEmitContext &context, Operation *definition,
              std::string &storage, bool reset)
      : context(context),
        facts(context.definition(cast<ac::ModuleOp>(definition))),
        block(cast<ac::ModuleOp>(definition).getBody().front()),
        out(storage), reset(reset) {
    for (auto [index, argument] : llvm::enumerate(block.getArguments()))
      // The commit edge samples the clock high; the flow model has no clock.
      expressions_[argument] =
          static_cast<int64_t>(index) == facts.clockInput
              ? std::string("pyc_true")
              : facts.inputMembers[index];
    for (const FlowState &state : facts.states)
      expressions_[cast<gfir::StateOp>(state.op).getQ()] = state.member + "_q";
  }

  // A child's input needed that child's own output: the body needs rounds.
  bool feedback() const { return feedback_; }
  void flush() { out.flush(); }
  // Statements go to this stream; the caller flushes it into the class.
  llvm::raw_ostream &stream() { return out; }

  // Work(): checks, observations and state updates in block order, then the
  // outputs, each state's reset and initializer, and any unread child.
  LogicalResult emitWork() {
    for (Operation &op : block) {
      if (auto check = dyn_cast<ac::SourceExpectOp>(op)) {
        // A guard is always known in a two-state model.
        if (check.getKind() != "guard_known" && failed(emitCheck(check)))
          return failure();
      } else if (auto observe = dyn_cast<ac::SourceObserveOp>(op)) {
        if (failed(emitObserve(observe)))
          return failure();
      } else if (auto update = dyn_cast<gfir::StateUpdateOp>(op)) {
        auto candidate = value(update.getCandidate());
        auto intent = value(update.getIntent());
        const FlowState *state = find(update.getState());
        if (!state || failed(candidate) || failed(intent))
          return failure();
        out << "    " << state->member << "_candidate = " << *candidate
            << ";\n    " << state->member << "_intent = " << *intent << ";\n";
      }
    }
    auto yield = cast<ac::YieldOp>(block.getTerminator());
    for (auto [result, member] :
         llvm::zip(yield.getValues(), facts.outputMembers)) {
      auto expression = value(result);
      if (failed(expression))
        return failure();
      out << "    " << member << " = " << *expression << ";\n";
    }
    for (const FlowState &state : facts.states) {
      auto source = cast<gfir::StateOp>(state.op);
      auto resetValue = value(source.getRst());
      auto initial = value(source.getInitial());
      if (failed(resetValue) || failed(initial))
        return failure();
      out << "    " << state.member << "_reset = " << *resetValue
          << ";\n    " << state.member << "_init = " << *initial << ";\n";
    }
    // A child advances its state every cycle, whether or not its outputs
    // are read.
    for (const FlowChild &child : facts.children)
      if (failed(materialize(child.op)))
        return failure();
    for (const FlowQueue &queue : facts.queues)
      if (failed(prepareQueue(queue)))
        return failure();
    return success();
  }

  FailureOr<std::string> value(mlir::Value result) {
    auto found = expressions_.find(result);
    if (found != expressions_.end())
      return found->second;
    if (auto argument = dyn_cast<BlockArgument>(result)) {
      if (auto rule = dyn_cast<ac::RuleOp>(argument.getOwner()->getParentOp())) {
        if (argument.getArgNumber() >= rule.getCaptures().size())
          return rule.emitOpError() << "Rule captures and arguments disagree";
        auto capture = value(rule.getCaptures()[argument.getArgNumber()]);
        if (failed(capture))
          return failure();
        expressions_[result] = std::move(*capture);
        return expressions_.lookup(result);
      }
    }
    auto *op = result.getDefiningOp();
    if (!op)
      return block.getParentOp()->emitOpError()
             << "flow target found a value without a definition";
    if (reset && !isFlowValueOperation(op))
      return op->emitOpError()
             << "flow target requires a constant state initializer";
    if (auto rule = dyn_cast<ac::RuleOp>(op))
      return emitRuleOutput(rule, cast<OpResult>(result));
    if (const FlowQueue *queue = queueOf(op))
      return emitQueueOutput(*queue, cast<OpResult>(result));
    LogicalResult status = materialize(op);
    found = expressions_.find(result);
    if (found != expressions_.end())
      // Also the outputs a deferred child published.
      return found->second;
    if (failed(status))
      return failure();
    return op->emitOpError() << "flow target left a result undefined";
  }

  LogicalResult materialize(Operation *op) {
    if (done_.contains(op))
      return success();
    if (active_.contains(op)) {
      if (auto instance = dyn_cast<ac::InstanceOp>(op)) {
        // A child's input needs that child's own output: a Method call feeds
        // a child's committed state back into it. The outputs are members
        // that can be read at any time; publish them now and let the rounds
        // settle.
        feedback_ = true;
        return publish(instance);
      }
      // A child waiting on an active expression runs in the trailing pass.
      if (instanceStack_.empty())
        return op->emitOpError()
               << "flow target found a combinational value cycle";
      return defer(cast<ac::InstanceOp>(instanceStack_.back()));
    }
    active_.insert(op);
    llvm::scope_exit clear([&] { active_.erase(op); });
    LogicalResult result = isFlowValueOperation(op) ? emitValue(op)
                                                    : emitStructure(op);
    if (failed(result))
      // A deferred child is not done: the trailing pass runs it.
      return failure();
    done_.insert(op);
    return result;
  }

private:
  const FlowState *find(mlir::Value q) const {
    for (const FlowState &state : facts.states)
      if (cast<gfir::StateOp>(state.op).getQ() == q)
        return &state;
    return nullptr;
  }

  // Names one result as a const local and returns its expression. A Rule
  // result that nothing reads is still a valid routed value.
  void define(Operation *op, unsigned index, StringRef type,
              StringRef expression) {
    define(op->getResult(index), type, expression);
  }
  void define(mlir::Value result, StringRef type, StringRef expression) {
    std::string name = "pyc_v" + std::to_string(next_++);
    out << "    [[maybe_unused]] const " << type << ' ' << name << " = "
        << expression << ";\n";
    expressions_[result] = std::move(name);
  }

  LogicalResult emitStructure(Operation *op) {
    if (auto instance = dyn_cast<ac::InstanceOp>(op))
      return emitInstance(instance);
    return op->emitOpError()
           << "operation is not supported by the flow target";
  }

  // Rule outputs have separate SSA dependencies. In particular a FIFO pop
  // can produce downstream credit while another result depends on that credit.
  FailureOr<std::string> emitRuleOutput(ac::RuleOp rule, OpResult result) {
    if (!activeRuleResults_.insert(result).second) {
      if (instanceStack_.empty())
        return rule.emitOpError() << "flow target found a combinational Rule cycle";
      return defer(cast<ac::InstanceOp>(instanceStack_.back()));
    }
    llvm::scope_exit clear([&] { activeRuleResults_.erase(result); });
    auto yield = dyn_cast_or_null<ac::YieldOp>(
        rule.getBody().front().getTerminator());
    if (!yield || yield.getValues().size() != rule.getResults().size())
      return rule.emitOpError() << "Rule body must yield its results";
    auto expression = value(yield.getValues()[result.getResultNumber()]);
    auto type = context.type(result.getType(), rule);
    if (failed(expression) || failed(type))
      return failure();
    define(result, *type, *expression);
    return expressions_.lookup(result);
  }

  const FlowChild *childOf(ac::InstanceOp instance) const {
    for (const FlowChild &candidate : facts.children)
      if (candidate.op == instance.getOperation())
        return &candidate;
    return nullptr;
  }

  // A child's outputs are members that can be read at any time.
  LogicalResult publish(ac::InstanceOp instance) {
    const FlowChild *child = childOf(instance);
    if (!child)
      return instance.emitOpError()
             << "instance is not owned by this definition";
    auto outputs =
        cast<ac::ModuleOp>(child->callee).getOutputNames().getValue();
    for (auto [index, result] : llvm::enumerate(instance.getOutputs())) {
      auto member =
          legal(cast<StringAttr>(outputs[index]).getValue(), instance);
      if (failed(member))
        return failure();
      expressions_[result] = child->member + "->" + *member;
    }
    return success();
  }

  // A child whose inputs wait on a Rule that is still being evaluated. Its
  // outputs are readable now; its Work() runs in the trailing pass.
  LogicalResult defer(ac::InstanceOp instance) {
    feedback_ = true;
    active_.erase(instance.getOperation());
    (void)publish(instance);
    // The child's caller can now read its published outputs. The expression
    // that triggered deferral still has no value until the child runs later.
    return failure();
  }

  // A child reads its pins in Work(); its outputs are readable afterwards.
  LogicalResult emitInstance(ac::InstanceOp instance) {
    const FlowChild *child = childOf(instance);
    if (!child)
      return instance.emitOpError()
             << "instance is not owned by this definition";
    auto callee = cast<ac::ModuleOp>(child->callee);
    llvm::SmallVector<std::string> operands;
    instanceStack_.push_back(instance.getOperation());
    llvm::scope_exit pop([&] { instanceStack_.pop_back(); });
    for (mlir::Value operand : instance.getInputs()) {
      auto expression = value(operand);
      if (failed(expression))
        // A real failure was diagnosed above; a deferred child waits for the
        // trailing pass.
        return failure();
      operands.push_back(std::move(*expression));
    }
    auto inputs = callee.getInputNames().getValue();
    for (auto [index, operand] : llvm::enumerate(operands)) {
      if (static_cast<int64_t>(index) == child->clockInput)
        continue;
      auto member = legal(cast<StringAttr>(inputs[index]).getValue(), instance);
      if (failed(member))
        return failure();
      out << "    " << child->member << "->" << *member << " = " << operand
          << ";\n";
    }
    out << "    " << child->member << "->Work();\n";
    return publish(instance);
  }

  const FlowQueue *queueOf(Operation *op) const {
    for (const FlowQueue &queue : facts.queues)
      if (queue.op == op)
        return &queue;
    return nullptr;
  }

  FailureOr<std::string> emitQueueOutput(const FlowQueue &queue,
                                        OpResult result) {
    // Valid, data and local capacity read committed state. Only the
    // downstream-pop variant's ready has an SSA input dependency.
    std::string access;
    StringRef type = "pyc_bit";
    switch (result.getResultNumber()) {
    case 0:
      if (queue.downstreamPop) {
        if (!active_.insert(queue.op).second)
          return queue.op->emitOpError()
                 << "flow target found a combinational FIFO ready cycle";
        llvm::scope_exit clear([&] { active_.erase(queue.op); });
        auto ready = value(queue.op->getOperand(4));
        if (failed(ready))
          return failure();
        access = ".ready(" + *ready + ")";
        break;
      }
      access = ".local_capacity()";
      break;
    case 1:
      access = ".valid()";
      break;
    case 2:
      type = queue.payload;
      access = ".data()";
      break;
    case 3:
      access = ".local_capacity()";
      break;
    default:
      return queue.op->emitOpError() << "flow target found an unknown FIFO output";
    }
    define(result, type, queue.member + access);
    return expressions_.lookup(result);
  }

  LogicalResult prepareQueue(const FlowQueue &queue) {
    // A flow Step already samples the declared clock. The other four
    // operands describe this round's proposal.
    llvm::SmallVector<std::string, 4> inputs;
    for (Value input : queue.op->getOperands().drop_front()) {
      auto expression = value(input);
      if (failed(expression))
        return failure();
      inputs.push_back(std::move(*expression));
    }
    out << "    " << queue.member << ".prepare(";
    llvm::interleaveComma(inputs, out);
    out << ");\n";
    return success();
  }

  // The same error expression as the hardware target: an active path
  // outside reset whose condition is false.
  LogicalResult emitCheck(ac::SourceExpectOp check) {
    auto condition = value(check.getCondition());
    auto path = value(check.getPath());
    if (failed(condition) || failed(path))
      return failure();
    std::string resetValue =
        facts.resetInput >= 0 ? facts.inputMembers[facts.resetInput]
                              : std::string("pyc_false");
    auto message = check->getAttrOfType<StringAttr>("ac.message");
    auto location = check->getAttrOfType<DictionaryAttr>("location");
    auto identifier = check->getAttr("ac.check_id");
    std::string text = message ? message.getValue().str()
                               : "source " + check.getKind().str() +
                                     " check failed";
    auto source = location ? emissionMetadataJson(location, check)
                           : FailureOr<std::string>(std::string("null"));
    auto checkId = identifier ? emissionMetadataJson(identifier, check)
                              : FailureOr<std::string>(std::string("null"));
    if (failed(source) || failed(checkId))
      return failure();
    out << "    if ((" << *path << ").toBool() && !(" << resetValue
        << ").toBool() && !(" << *condition
        << ").toBool())\n"
           "      pyc_fail("
        << quoted(text) << ", " << quoted(*source) << ", " << quoted(*checkId)
        << ");\n";
    return success();
  }

  // One staged event per descriptor, in the shared plan's site order.
  LogicalResult emitObserve(ac::SourceObserveOp observe) {
    auto sites = context.observations->definitions.find(facts.op);
    if (sites == context.observations->definitions.end())
      return observe.emitOpError()
             << "observation is missing from the emission plan";
    auto path = value(observe.getPath());
    if (failed(path))
      return failure();
    std::size_t index = 0;
    for (const auto &site : sites->second) {
      if (site.op != observe.getOperation()) {
        ++index;
        continue;
      }
      auto expression =
          site.carriesValue
              ? value(observe.getValues()[site.valueIndex])
              : FailureOr<std::string>(std::string("pyc_false"));
      if (failed(expression))
        return failure();
      out << "    pyc_stage_bits(pyc_observation_base_ + " << index << ", "
          << *expression << ", (" << *path << ").toBool());\n";
      ++index;
    }
    return success();
  }

  LogicalResult emitTableMap(ac::TableMapOp map) {
    auto shape = context.extents(
        cast<ac::TableType>(map.getResult(0).getType()), map);
    Block &body = map.getBody().front();
    auto ordinalWidth = context.width(body.getArgument(0).getType(), map);
    if (failed(shape) || failed(ordinalWidth))
      return failure();

    llvm::SmallVector<std::string> operands;
    llvm::SmallVector<bool> broadcast;
    for (auto [index, operand] : llvm::enumerate(map->getOperands())) {
      auto splat = index < map.getTables().size()
                       ? operand.getDefiningOp<ac::TableSplatOp>()
                       : ac::TableSplatOp();
      bool scalarBroadcast =
          splat && operand.hasOneUse() &&
          !isa<ac::TableType>(splat.getInput().getType());
      if (scalarBroadcast)
        operand = splat.getInput();
      auto expression = value(operand);
      if (failed(expression))
        return failure();
      if (scalarBroadcast) {
        // Capture the scalar at the original operand evaluation point.
        auto type = context.type(operand.getType(), map);
        if (failed(type))
          return failure();
        std::string name = "pyc_v" + std::to_string(next_++);
        out << "    [[maybe_unused]] const " << *type << ' ' << name << " = "
            << *expression << ";\n";
        *expression = std::move(name);
      }
      operands.push_back(std::move(*expression));
      broadcast.push_back(scalarBroadcast);
    }
    for (Value result : map.getResults()) {
      auto type = context.type(result.getType(), map);
      if (failed(type))
        return failure();
      std::string name = "pyc_v" + std::to_string(next_++);
      out << "    [[maybe_unused]] " << *type << ' ' << name << "{};\n";
      expressions_[result] = std::move(name);
    }

    std::string ordinal = "pyc_v" + std::to_string(next_++);
    out << "    std::uint64_t " << ordinal << " = 0;\n";
    std::string subscripts;
    for (uint64_t extent : *shape) {
      std::string index = "pyc_v" + std::to_string(next_++);
      out << "    for (std::size_t " << index << " = 0; " << index << " < "
          << extent << "ULL; ++" << index << ") {\n";
      subscripts += "[" + index + "]";
    }

    // The region's first argument is the row-major ordinal, followed by
    // one element from each input Table and then the unchanged captures.
    expressions_[body.getArgument(0)] =
        "pyc_bits<" + *ordinalWidth + ">(" + ordinal + ")";
    for (auto [index, argument] :
         llvm::enumerate(body.getArguments().drop_front())) {
      auto &expression = operands[index];
      expressions_[argument] =
          index < map.getTables().size() && !broadcast[index]
              ? "(" + expression + ")" + subscripts
              : std::move(expression);
    }
    auto yield = cast<ac::YieldOp>(body.getTerminator());
    for (auto [result, element] :
         llvm::zip(map.getResults(), yield.getValues())) {
      auto expression = value(element);
      if (failed(expression))
        return failure();
      out << "    " << expressions_.lookup(result) << subscripts << " = "
          << *expression << ";\n";
    }
    out << "    ++" << ordinal << ";\n";
    for (size_t axis = 0; axis < shape->size(); ++axis)
      out << "    }\n";
    return success();
  }

  LogicalResult emitValue(Operation *op) {
    auto resultType = [&](unsigned index) {
      return context.type(op->getResult(index).getType(), op);
    };
    auto resultWidth = [&](unsigned index) {
      return context.width(op->getResult(index).getType(), op);
    };
    if (auto constant = dyn_cast<ac::BitsConstantOp>(op)) {
      auto number = context.integer(constant.getValue(), op);
      auto width = resultWidth(0);
      auto literal = succeeded(number) && succeeded(width)
                         ? context.bitsLiteral(*width, *number, op)
                         : FailureOr<std::string>();
      if (failed(literal))
        return failure();
      expressions_[op->getResult(0)] = std::move(*literal);
      return success();
    }
    if (auto unary = dyn_cast<ac::BitsUnaryOp>(op)) {
      auto input = value(unary.getInput());
      auto type = resultType(0);
      if (failed(input) || failed(type))
        return failure();
      define(op, 0, *type, "~(" + *input + ")");
      return success();
    }
    if (auto binary = dyn_cast<ac::BitsBinaryOp>(op)) {
      auto lhs = value(binary.getLhs());
      auto rhs = value(binary.getRhs());
      auto type = resultType(0);
      if (failed(lhs) || failed(rhs) || failed(type))
        return failure();
      static const llvm::StringMap<StringRef> symbols = {
          {"add", "+"}, {"sub", "-"}, {"mul", "*"},
          {"and", "&"}, {"or", "|"},  {"xor", "^"}};
      StringRef opcode = binary.getOpcode();
      std::string expression;
      StringRef symbol = symbols.lookup(opcode);
      if (!symbol.empty())
        expression = "(" + *lhs + " " + symbol.str() + " " + *rhs + ")";
      else if (opcode == "udiv" || opcode == "urem")
        expression =
            "gfsim::" + opcode.str() + "(" + *lhs + ", " + *rhs + ")";
      else
        expression = "pyc_" + opcode.str() + "(" + *lhs + ", " + *rhs + ")";
      define(op, 0, *type, expression);
      return success();
    }
    if (auto compare = dyn_cast<ac::BitsCompareOp>(op)) {
      auto lhs = value(compare.getLhs());
      auto rhs = value(compare.getRhs());
      if (failed(lhs) || failed(rhs))
        return failure();
      // case_eq is equality between two-state values.
      static const llvm::StringMap<StringRef> helpers = {
          {"eq", "pyc_eq"},   {"case_eq", "pyc_eq"}, {"ne", "pyc_ne"},
          {"ult", "pyc_ult"}, {"ule", "pyc_ule"},    {"ugt", "pyc_ugt"},
          {"uge", "pyc_uge"}, {"slt", "pyc_slt"},    {"sle", "pyc_sle"},
          {"sgt", "pyc_sgt"}, {"sge", "pyc_sge"}};
      StringRef helper = helpers.lookup(compare.getPredicate());
      if (helper.empty())
        return compare.emitOpError()
               << "comparison predicate is not supported by the flow target";
      define(op, 0, "pyc_bit", helper.str() + "(" + *lhs + ", " + *rhs + ")");
      return success();
    }
    if (auto select = dyn_cast<ac::BitsSelectOp>(op)) {
      auto condition = value(select.getCondition());
      auto whenTrue = value(select.getTrueValue());
      auto whenFalse = value(select.getFalseValue());
      auto type = resultType(0);
      if (failed(condition) || failed(whenTrue) || failed(whenFalse) ||
          failed(type))
        return failure();
      define(op, 0, *type,
             "pyc_choose(" + *condition + ", " + *whenTrue + ", " +
                 *whenFalse + ")");
      return success();
    }
    if (auto require = dyn_cast<ac::ValueRequireOp>(op)) {
      // The payload is a source-use reference, not a value: the result is
      // the reached availability, one off the path.
      auto availability = value(require.getAvailability());
      auto path = value(require.getPath());
      if (failed(availability) || failed(path))
        return failure();
      define(op, 0, "pyc_bit",
             "pyc_choose(" + *path + ", " + *availability + ", pyc_true)");
      return success();
    }
    if (auto concat = dyn_cast<ac::BitsConcatOp>(op)) {
      auto type = resultType(0);
      if (failed(type))
        return failure();
      FailureOr<std::string> expression = std::string();
      for (mlir::Value part : concat.getInputs()) {
        auto operand = value(part);
        if (failed(operand))
          return failure();
        expression = expression->empty()
                         ? std::move(*operand)
                         : "gfsim::concat(" + *expression + ", " + *operand + ")";
      }
      define(op, 0, *type, *expression);
      return success();
    }
    if (auto extract = dyn_cast<ac::BitsExtractOp>(op)) {
      auto input = value(extract.getInput());
      auto low = context.unsignedInteger(extract.getLow(), op);
      auto width = resultWidth(0);
      if (failed(input) || failed(low) || failed(width))
        return failure();
      define(op, 0, "gfsim::Bits<" + *width + ">",
             "gfsim::extract<" + *width + ">(" + *input + ", " +
                 std::to_string(*low) + ")");
      return success();
    }
    if (auto resize = dyn_cast<ac::BitsResizeOp>(op)) {
      auto input = value(resize.getInput());
      auto width = resultWidth(0);
      if (failed(input) || failed(width))
        return failure();
      StringRef mode = resize.getMode();
      if (mode != "trunc" && mode != "zext" && mode != "sext")
        return resize.emitOpError()
               << "resize mode is not supported by the flow target";
      // The runtime spells truncation and both extensions like the IR.
      define(op, 0, "gfsim::Bits<" + *width + ">",
             "gfsim::" + mode.str() + "<" + *width + ">(" + *input + ")");
      return success();
    }
    if (auto create = dyn_cast<ac::StructCreateOp>(op)) {
      auto type = resultType(0);
      if (failed(type))
        return failure();
      std::string expression = *type + "{";
      bool first = true;
      for (mlir::Value field : create.getValues()) {
        auto operand = value(field);
        if (failed(operand))
          return failure();
        if (!first)
          expression += ", ";
        first = false;
        expression += *operand;
      }
      define(op, 0, *type, expression + "}");
      return success();
    }
    if (auto get = dyn_cast<ac::StructGetOp>(op)) {
      auto record = value(get.getValue());
      auto type = resultType(0);
      auto field = legal(get.getField(), op);
      if (failed(record) || failed(type) || failed(field))
        return failure();
      define(op, 0, *type, "(" + *record + ")." + *field);
      return success();
    }
    if (auto create = dyn_cast<ac::EnumCreateOp>(op)) {
      auto declaration = context.analysis.lookupEnum(
          cast<ac::EnumType>(create.getResult().getType()));
      auto type = resultType(0);
      if (!declaration || failed(type))
        return create.emitOpError() << "enum declaration is unresolved";
      std::string width(declaration.getWidth().getCanonicalValue());
      for (Attribute raw : declaration.getMembers()) {
        auto member = cast<DictionaryAttr>(raw);
        if (member.getAs<StringAttr>("name").getValue() != create.getMember())
          continue;
        auto code = context.number(
            cast<ac::MathIntAttr>(member.get("code")).getCanonicalValue(),
            op);
        auto literal = succeeded(code)
                           ? context.bitsLiteral(width, *code, op)
                           : FailureOr<std::string>();
        if (failed(literal))
          return failure();
        define(op, 0, *type, *type + "{" + *literal + "}");
        return success();
      }
      return create.emitOpError() << "enum member is not declared";
    }
    if (auto toBits = dyn_cast<ac::EnumToBitsOp>(op)) {
      auto input = value(toBits.getInput());
      auto type = resultType(0);
      if (failed(input) || failed(type))
        return failure();
      define(op, 0, *type, "(" + *input + ").code");
      return success();
    }
    if (auto fromBits = dyn_cast<ac::EnumFromBitsOp>(op)) {
      auto input = value(fromBits.getInput());
      auto type = resultType(0);
      if (failed(input) || failed(type))
        return failure();
      auto declaration = context.analysis.lookupEnum(
          cast<ac::EnumType>(fromBits.getValue().getType()));
      if (!declaration)
        return fromBits.emitOpError() << "enum declaration is unresolved";
      std::string width(declaration.getWidth().getCanonicalValue());
      std::string member;
      for (Attribute raw : declaration.getMembers()) {
        auto code = context.number(
            cast<ac::MathIntAttr>(cast<DictionaryAttr>(raw).get("code"))
                .getCanonicalValue(),
            op);
        auto literal = succeeded(code)
                           ? context.bitsLiteral(width, *code, op)
                           : FailureOr<std::string>();
        if (failed(literal))
          return failure();
        std::string equal = "pyc_eq(" + *input + ", " + *literal + ")";
        member = member.empty() ? std::move(equal)
                                : "pyc_or(" + member + ", " + equal + ")";
      }
      define(op, 0, *type, *type + "{" + *input + "}");
      define(op, 1, "pyc_bit", member);
      return success();
    }
    if (auto create = dyn_cast<ac::TableCreateOp>(op)) {
      auto type = resultType(0);
      if (failed(type))
        return failure();
      std::string expression = *type + "{";
      bool first = true;
      for (mlir::Value element : create.getInputs()) {
        auto operand = value(element);
        if (failed(operand))
          return failure();
        if (!first)
          expression += ", ";
        first = false;
        expression += *operand;
      }
      define(op, 0, *type, expression + "}");
      return success();
    }
    if (auto splat = dyn_cast<ac::TableSplatOp>(op)) {
      auto type = resultType(0);
      auto input = value(splat.getInput());
      if (failed(type) || failed(input))
        return failure();
      std::string name = "pyc_v" + std::to_string(next_++);
      out << "    " << *type << " " << name << "{};\n    " << name
          << ".fill(" << *input << ");\n";
      expressions_[op->getResult(0)] = std::move(name);
      return success();
    }
    if (auto map = dyn_cast<ac::TableMapOp>(op))
      return emitTableMap(map);
    if (isa<ac::TableViewOp>(op)) {
      // Admission accepted identity views only.
      auto input = value(op->getOperand(0));
      if (failed(input))
        return failure();
      expressions_[op->getResult(0)] = std::move(*input);
      return success();
    }
    if (auto get = dyn_cast<ac::TableGetOp>(op)) {
      auto table = value(get.getInput());
      auto index = value(get.getIndex());
      auto type = context.type(get.getValue().getType(), op);
      auto indexWidth = context.width(get.getIndex().getType(), op);
      auto indexBits = context.unsignedInteger(
          cast<ac::BitsType>(get.getIndex().getType()).getWidth(), op);
      auto count =
          context.extents(cast<ac::TableType>(get.getInput().getType()), op);
      if (failed(table) || failed(index) || failed(type) ||
          failed(indexWidth) || failed(indexBits) || failed(count))
        return failure();
      if (count->size() != 1)
        return get.emitOpError() << "flow target indexes rank-one Tables";
      // An out-of-range read is X in hardware; the two-state model reads zero.
      std::string inRange = "pyc_v" + std::to_string(next_++);
      const std::string extent = std::to_string((*count)[0]) + "ULL";
      // Compare where the extent fits: an index as wide as its table (three
      // bits into eight rows) would truncate the extent to zero.
      std::string comparison =
          *indexBits <= 64 ? "gfsim::ult(gfsim::zext<64>(" + *index +
                                   "), pyc_bits<64>(" + extent + "))"
                           : "gfsim::ult(" + *index + ", gfsim::zext<" +
                                 *indexWidth + ">(pyc_bits<64>(" + extent +
                                 ")))";
      out << "    const pyc_bit " << inRange << " = " << comparison << ";\n";
      define(op, 0, *type,
             inRange + ".toBool() ? (" + *table + ")[(" + *index +
                 ").value()] : " + *type + "{}");
      expressions_[op->getResult(1)] = std::move(inRange);
      return success();
    }
    if (auto read = dyn_cast<ac::TableReadOp>(op)) {
      auto table = value(read.getInput());
      auto index = value(read.getIndex());
      auto type = context.type(read.getValue().getType(), op);
      if (failed(table) || failed(index) || failed(type))
        return failure();
      define(op, 0, *type, "(" + *table + ")[(" + *index + ").value()]");
      return success();
    }
    if (auto merge = dyn_cast<ac::ValueMergeOp>(op)) {
      auto base = value(merge.getBase());
      auto type = resultType(0);
      if (failed(base) || failed(type))
        return failure();
      llvm::SmallVector<std::pair<std::string, std::string>> rows;
      std::string enabled = "pyc_false";
      for (auto [guard, candidate] :
           llvm::zip(merge.getGuards(), merge.getValues())) {
        auto guardText = value(guard);
        auto candidateText = value(candidate);
        if (failed(guardText) || failed(candidateText))
          return failure();
        rows.emplace_back(std::move(*guardText), std::move(*candidateText));
        enabled = "pyc_or(" + enabled + ", " + rows.back().first + ")";
      }
      define(op, 1, "pyc_bit", enabled);
      if (rows.empty()) {
        expressions_[op->getResult(0)] = std::move(*base);
        return success();
      }
      auto paths = merge.getPaths();
      auto record = dyn_cast<ac::StructType>(merge.getBase().getType());
      if (!record) {
        // Whole-value rows: the first row on a true path wins.
        std::string expression = *base;
        for (std::size_t row = rows.size(); row-- > 0;)
          expression = "pyc_choose(" + rows[row].first + ", " +
                       rows[row].second + ", " + expression + ")";
        define(op, 0, *type, expression);
        return success();
      }
      // Field rows replace their own field only.
      auto declaration = context.analysis.lookupStruct(record);
      if (!declaration)
        return merge.emitOpError() << "struct declaration is unresolved";
      std::string expression = *type + "{";
      bool first = true;
      for (Attribute raw : declaration.getFields()) {
        auto name = cast<DictionaryAttr>(raw).getAs<StringAttr>("name");
        auto field = legal(name.getValue(), op);
        if (failed(field))
          return failure();
        std::string selected = *base + "." + *field;
        for (auto [row, path] : llvm::enumerate(paths)) {
          auto names = cast<ArrayAttr>(path);
          if (!names.empty() &&
              cast<StringAttr>(names[0]).getValue() != name.getValue())
            continue;
          selected = "pyc_choose(" + rows[row].first + ", " +
                     rows[row].second +
                     (names.empty() ? "." + *field : "") + ", " + selected +
                     ")";
          break;
        }
        if (!first)
          expression += ", ";
        first = false;
        expression += selected;
      }
      define(op, 0, *type, expression + "}");
      return success();
    }
    return op->emitOpError()
           << "operation is not supported by the flow target";
  }

  FlowEmitContext &context;
  const FlowDefinition &facts;
  Block &block;
  llvm::raw_string_ostream out;
  bool reset;
  bool feedback_ = false;
  llvm::DenseMap<mlir::Value, std::string> expressions_;
  llvm::DenseSet<mlir::Value> activeRuleResults_;
  llvm::DenseSet<Operation *> done_, active_;
  // Children whose inputs are being evaluated, innermost last.
  llvm::SmallVector<Operation *> instanceStack_;
  unsigned next_ = 0;
};

} // namespace

LogicalResult emitHardwareFlowDefinition(FlowEmitContext &context,
                                         ac::ModuleOp definition,
                                         llvm::raw_ostream &out) {
  const FlowDefinition &facts = context.definition(definition);
  llvm::SmallVector<StringRef> parts;
  StringRef(context.names(definition).cppQualified)
      .drop_front(2)
      .split(parts, "::");
  for (std::size_t index = 0; index + 1 < parts.size(); ++index)
    out << "namespace " << parts[index] << " {\n";
  const StringRef name = parts.back();
  out << "// One routed module. Work() evaluates one clock cycle from committed\n"
      << "// state; Xfer() commits it unless a source check failed.\n"
      << "class " << name
      << " final : public pyc_flow_module {\npublic:\n"
      << "  explicit " << name
      << "(std::string name, gfsim::flow::SimSystem *system = nullptr)\n"
      << "      : pyc_flow_module(std::move(name), system) {}\n";
  for (auto [index, argument] :
       llvm::enumerate(definition.getBody().front().getArguments()))
    if (static_cast<int64_t>(index) != facts.clockInput)
      out << "  " << facts.inputTypes[index] << ' '
          << facts.inputMembers[index] << "{};\n";
  for (auto [type, member] : llvm::zip(facts.outputTypes, facts.outputMembers))
    out << "  " << type << ' ' << member << "{};\n";
  if (definition == context.root && context.committedState)
    out << "  const auto &pyc_committed_state() const { return "
        << context.committedState->member << "_q; }\n";

  out << "  void Build() override {\n    SetObjectCapacity("
      << facts.children.size() << ");\n";
  for (const FlowChild &child : facts.children)
    out << "    " << child.member << " = std::make_shared<" << child.type
        << ">("
        << quoted(
               child.op->getAttrOfType<StringAttr>("instance_name").getValue())
        << ", GetSim());\n"
        << "    AddSubmodule(" << child.member << ");\n";
  for (const FlowChild &child : facts.children)
    out << "    static_cast<pyc_flow_module &>(*" << child.member
        << ").pyc_bind(pyc_sink_, pyc_instance_ + \".\" + std::string("
        << child.member << "->Name()), pyc_observation_base_ + "
        << child.observationBase << ");\n";
  out << "    BuildInnerQueues();\n    BuildChildren();\n  }\n";

  out << "  void Work() override {\n";
  {
    std::string text;
    BodyEmitter body(context, definition, text, false);
    if (failed(body.emitWork()))
      return failure();
    body.flush();
    if (body.feedback())
      // A child reads its own state through this parent in one cycle. One
      // more round than children always settles every child's inputs.
      out << "    for (std::uint32_t pyc_round = 0; pyc_round <= "
          << facts.children.size() << "; ++pyc_round) {\n";
    out << "    pyc_begin_round();\n" << text;
    if (body.feedback())
      out << "    }\n";
  }
  out << "  }\n";
  out << "  // Nothing commits on a failed step, so state restarts cleanly.\n"
      << "  void Xfer() override {\n    pyc_publish_failure();\n"
         "    if (pyc_failed()) return;\n";
  for (const FlowState &state : facts.states)
    out << "    if (" << state.member << "_reset.toBool()) " << state.member
        << "_q = " << state.member << "_init;\n    else if ("
        << state.member << "_intent.toBool()) " << state.member
        << "_q = " << state.member << "_candidate;\n";
  for (const FlowQueue &queue : facts.queues)
    out << "    " << queue.member << ".commit();\n";
  for (const FlowChild &child : facts.children)
    out << "    " << child.member << "->Xfer();\n";
  out << "    pyc_commit_events();\n  }\n";

  // Host reset: every state takes its initializer.
  out << "  void Reset() override {\n    pyc_begin_round();\n";
  {
    std::string text;
    BodyEmitter body(context, definition, text, true);
    for (const FlowState &state : facts.states) {
      auto initial =
          body.value(cast<gfir::StateOp>(state.op).getInitial());
      if (failed(initial))
        return failure();
      body.stream() << "    " << state.member << "_q = " << *initial << ";\n";
    }
    body.flush();
    out << text;
  }
  for (const FlowQueue &queue : facts.queues)
    out << "    " << queue.member << ".reset();\n";
  for (const FlowChild &child : facts.children)
    out << "    " << child.member << "->Reset();\n";
  out << "  }\n";
  out << "  void ReportStat() override { ReportChildren(); }\n\nprivate:\n";
  for (const FlowChild &child : facts.children)
    out << "  std::shared_ptr<" << child.type << "> " << child.member
        << ";\n";
  for (const FlowQueue &queue : facts.queues)
    out << "  pyc_flow_fifo<" << queue.payload << "> " << queue.member
        << "{" << quoted(queue.name) << ", " << queue.depth << "U, "
        << (queue.downstreamPop ? "true" : "false") << "};\n";
  for (const FlowState &state : facts.states)
    out << "  " << state.type << ' ' << state.member << "_q{}, "
        << state.member << "_candidate{}, " << state.member << "_init{};\n"
        << "  pyc_bit " << state.member << "_intent{}, " << state.member
        << "_reset{};\n";
  out << "};\n";
  for (std::size_t index = 0; index + 1 < parts.size(); ++index)
    out << "} // namespace\n";
  out.flush();
  return success();
}

} // namespace acir::compiler
