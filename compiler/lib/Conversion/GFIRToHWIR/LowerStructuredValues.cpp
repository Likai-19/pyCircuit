#include "LowerStructuredValues.h"

#include "Dialect/ACIR/ACIRSourceContracts.h"
#include "pycircuit/Dialect/ACIR/ACIROps.h"
#include "pycircuit/Dialect/ACIR/HardwareAnalysis.h"
#include "pycircuit/Dialect/GFIR/GFIROps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

using namespace mlir;

namespace acir::detail {
namespace {

Operation *create(OpBuilder &builder, Location loc, StringRef name,
                  ValueRange operands, TypeRange results,
                  ArrayRef<NamedAttribute> attrs = {}, bool hasBody = false) {
  OperationState state(loc, name);
  state.addOperands(operands);
  state.addTypes(results);
  state.addAttributes(attrs);
  if (hasBody)
    state.addRegion();
  return builder.create(state);
}

ac::BitsType bitsType(MLIRContext *context, unsigned width) {
  return ac::BitsType::get(
      context, ac::MathIntAttr::get(context, llvm::APSInt::getUnsigned(width)));
}

Value select(OpBuilder &builder, Location loc, Value condition, Value onTrue,
             Value onFalse, Type type) {
  if (onTrue == onFalse)
    return onTrue;
  if (isa<ac::BitsType>(type))
    return create(builder, loc, ac::BitsSelectOp::getOperationName(),
                  {condition, onTrue, onFalse}, {type})
        ->getResult(0);
  return create(
             builder, loc, ac::ValueMergeOp::getOperationName(),
             {onFalse, condition, onTrue}, {type, condition.getType()},
             {builder.getNamedAttr(
                  "paths", builder.getArrayAttr({builder.getArrayAttr({})})),
              builder.getNamedAttr("operandSegmentSizes",
                                   builder.getDenseI32ArrayAttr({1, 1, 1}))})
      ->getResult(0);
}

class ValueLowering {
public:
  ValueLowering(ModuleOp source, ModuleOp target)
      : source(source), hardware(target) {}

  LogicalResult lower(Operation &operation, OpBuilder &builder,
                      IRMapping &mapping);

private:
  LogicalResult lowerIf(gfir::IfOp branch, OpBuilder &builder,
                        IRMapping &mapping);
  LogicalResult lowerCall(func::CallOp call, OpBuilder &builder,
                          IRMapping &mapping);
  FailureOr<SmallVector<Value>> lowerBlock(Block &body, OpBuilder &builder,
                                           IRMapping &mapping);
  Value projectField(OpBuilder &builder, Location loc, Value record,
                     unsigned ordinal, StringAttr name, Type type);
  FailureOr<Value> selectValue(Operation &site, OpBuilder &builder,
                               Value condition, Value onTrue, Value onFalse,
                               Type type);
  FailureOr<Value> setField(Operation &site, OpBuilder &builder, Value record,
                            Value replacement, ArrayRef<Attribute> path);
  LogicalResult lowerTableSet(gfir::TableSetOp update, OpBuilder &builder,
                              IRMapping &mapping);

  ModuleOp source;
  ac::HardwareAnalysis hardware;
  llvm::SmallPtrSet<Operation *, 4> activeHelpers;
  llvm::DenseMap<std::pair<Value, StringAttr>, Value> projections;
};

FailureOr<SmallVector<Value>> ValueLowering::lowerBlock(Block &body,
                                                       OpBuilder &builder,
                                                       IRMapping &mapping) {
  for (Operation &operation : body.without_terminator())
    if (failed(lower(operation, builder, mapping)))
      return failure();

  SmallVector<Value> outputs;
  Operation *terminator = body.getTerminator();
  for (Value value : terminator->getOperands()) {
    Value lowered = mapping.lookupOrNull(value);
    if (!lowered)
      return terminator->emitOpError("unresolved structured yield operand");
    outputs.push_back(lowered);
  }
  return outputs;
}

Value ValueLowering::projectField(OpBuilder &builder, Location loc, Value record,
                                  unsigned ordinal, StringAttr name,
                                  Type type) {
  if (auto create = record.getDefiningOp<ac::StructCreateOp>()) {
    Value field = create->getOperand(ordinal);
    if (field.getType() == type)
      return field;
  }
  auto [where, inserted] = projections.try_emplace({record, name});
  if (!inserted && where->second.getType() == type)
    return where->second;
  Value field = create(builder, loc, ac::StructGetOp::getOperationName(),
                       {record}, {type}, {builder.getNamedAttr("field", name)})
                    ->getResult(0);
  if (inserted)
    where->second = field;
  return field;
}

FailureOr<Value> ValueLowering::selectValue(Operation &site, OpBuilder &builder,
                                          Value condition, Value onTrue,
                                          Value onFalse, Type type) {
  auto structure = dyn_cast<ac::StructType>(type);
  // A fully opaque record can keep a compact whole-value selector. When either
  // arm has field wires, preserve shared fields through the join. In particular,
  // a branch that changes one field must not add control dependencies to its
  // untouched state and outputs.
  if (onTrue == onFalse || !structure ||
      (!onTrue.getDefiningOp<ac::StructCreateOp>() &&
       !onFalse.getDefiningOp<ac::StructCreateOp>()))
    return select(builder, site.getLoc(), condition, onTrue, onFalse, type);

  auto declaration = hardware.lookupStruct(structure);
  if (!declaration)
    return site.emitOpError("missing branch result struct declaration");
  SmallVector<Value> fields;
  for (auto [index, entry] : llvm::enumerate(declaration.getFields())) {
    auto field = cast<DictionaryAttr>(entry);
    auto fieldName = field.getAs<StringAttr>("name");
    Type fieldType = field.getAs<TypeAttr>("type").getValue();
    Value thenField = projectField(builder, site.getLoc(), onTrue, index,
                                   fieldName, fieldType);
    Value elseField = projectField(builder, site.getLoc(), onFalse, index,
                                   fieldName, fieldType);
    auto selected = selectValue(site, builder, condition, thenField, elseField,
                                fieldType);
    if (failed(selected))
      return failure();
    fields.push_back(*selected);
  }
  return create(builder, site.getLoc(), ac::StructCreateOp::getOperationName(),
                fields, {type})
      ->getResult(0);
}

LogicalResult ValueLowering::lowerIf(gfir::IfOp branch, OpBuilder &builder,
                                     IRMapping &mapping) {
  Region &thenBody = branch.getThenBody();
  Region &elseBody = branch.getElseBody();
  if (!llvm::hasSingleElement(thenBody) || !llvm::hasSingleElement(elseBody) ||
      !isa<gfir::YieldOp>(thenBody.front().getTerminator()) ||
      !isa<gfir::YieldOp>(elseBody.front().getTerminator()))
    return branch.emitOpError("expected two regions ending in gfir.yield");

  IRMapping thenMapping(mapping);
  auto onTrue = lowerBlock(thenBody.front(), builder, thenMapping);
  if (failed(onTrue))
    return failure();
  IRMapping elseMapping(mapping);
  auto onFalse = lowerBlock(elseBody.front(), builder, elseMapping);
  if (failed(onFalse))
    return failure();
  if (onTrue->size() != branch->getNumResults() ||
      onFalse->size() != branch->getNumResults())
    return branch.emitOpError("structured branch yield arity mismatch");

  Value condition = mapping.lookup(branch.getPredicate());
  for (auto [result, thenValue, elseValue] :
       llvm::zip_equal(branch->getResults(), *onTrue, *onFalse)) {
    Type type = result.getType();
    if (!ac::areEquivalentHardwareTypes(type, thenValue.getType()) ||
        !ac::areEquivalentHardwareTypes(type, elseValue.getType()))
      return branch.emitOpError("structured branch yield type mismatch");
    auto selected = selectValue(*branch, builder, condition, thenValue,
                                elseValue, type);
    if (failed(selected))
      return failure();
    mapping.map(result, *selected);
  }
  return success();
}

LogicalResult ValueLowering::lowerCall(func::CallOp call, OpBuilder &builder,
                                       IRMapping &mapping) {
  auto helper = dyn_cast_or_null<func::FuncOp>(
      SymbolTable::lookupSymbolIn(source, call.getCalleeAttr()));
  if (!helper || !llvm::hasSingleElement(helper.getBody()))
    return call.emitOpError("expected a defined single-block GFIR helper");
  Block &body = helper.getBody().front();
  if (!isa<func::ReturnOp>(body.getTerminator()) ||
      body.getNumArguments() != call->getNumOperands())
    return call.emitOpError("invalid GFIR helper signature");
  if (!activeHelpers.insert(helper.getOperation()).second)
    return call.emitOpError("cannot inline a recursive GFIR helper");
  llvm::scope_exit leave([&] { activeHelpers.erase(helper.getOperation()); });

  IRMapping local;
  for (auto [argument, operand] :
       llvm::zip_equal(body.getArguments(), call->getOperands())) {
    Value input = mapping.lookup(operand);
    if (!ac::areEquivalentHardwareTypes(input.getType(), argument.getType()))
      return call.emitOpError("GFIR helper operand type mismatch");
    local.map(argument, input);
  }
  auto results = lowerBlock(body, builder, local);
  if (failed(results))
    return failure();
  if (results->size() != call->getNumResults())
    return call.emitOpError("GFIR helper result arity mismatch");
  for (auto [result, value] : llvm::zip_equal(call->getResults(), *results)) {
    if (!ac::areEquivalentHardwareTypes(result.getType(), value.getType()))
      return call.emitOpError("GFIR helper result type mismatch");
    mapping.map(result, value);
  }
  return success();
}

FailureOr<Value> ValueLowering::setField(Operation &site, OpBuilder &builder,
                                        Value record, Value replacement,
                                        ArrayRef<Attribute> path) {
  if (path.empty()) {
    if (!ac::areEquivalentHardwareTypes(record.getType(), replacement.getType()))
      return site.emitOpError("structured field replacement type mismatch");
    return replacement;
  }
  auto type = dyn_cast<ac::StructType>(record.getType());
  auto declaration = type ? hardware.lookupStruct(type) : ac::StructOp{};
  if (!declaration)
    return site.emitOpError("missing structured field declaration");

  Location loc = site.getLoc();
  SmallVector<Value> fields;
  bool found = false;
  for (auto [index, entry] : llvm::enumerate(declaration.getFields())) {
    auto field = cast<DictionaryAttr>(entry);
    auto name = field.getAs<StringAttr>("name");
    Type fieldType = field.getAs<TypeAttr>("type").getValue();
    if (name == path.front() && path.size() == 1) {
      if (!ac::areEquivalentHardwareTypes(fieldType, replacement.getType()))
        return site.emitOpError("structured field replacement type mismatch");
      fields.push_back(replacement);
      found = true;
      continue;
    }
    Value value = projectField(builder, loc, record, index, name, fieldType);
    if (name == path.front()) {
      auto updated = setField(site, builder, value, replacement, path.drop_front());
      if (failed(updated))
        return failure();
      value = *updated;
      found = true;
    }
    fields.push_back(value);
  }
  if (!found)
    return site.emitOpError("unknown field in structured update path");
  return create(builder, loc, ac::StructCreateOp::getOperationName(), fields,
                {type})
      ->getResult(0);
}

LogicalResult ValueLowering::lowerTableSet(gfir::TableSetOp update,
                                          OpBuilder &builder,
                                          IRMapping &mapping) {
  Value table = mapping.lookup(update.getTable());
  auto type = cast<ac::TableType>(table.getType());
  auto shape = hardware.getTableShape(type, {}, update);
  if (failed(shape))
    return failure();
  if (shape->size() != 1 || update.getIndices().size() != 1)
    return update.emitOpError("expected a rank-one structured table update");
  Value index = mapping.lookup(update.getIndices().front());
  Value replacement = mapping.lookup(update.getValue());
  Type elementType = type.getElementType();
  if (!ac::areEquivalentHardwareTypes(elementType, replacement.getType()))
    return update.emitOpError("structured table replacement type mismatch");
  auto indexWidth = hardware.getPackedWidth(index.getType(), {}, update);
  if (failed(indexWidth))
    return failure();

  Location loc = update.getLoc();
  MLIRContext *context = builder.getContext();
  unsigned ordinalWidth = std::max(1u, llvm::Log2_64_Ceil(shape->front()));
  Type ordinalType = *indexWidth == ordinalWidth
      ? index.getType()
      : bitsType(context, ordinalWidth);
  auto splat = [&](Value value) {
    return create(builder, loc, ac::TableSplatOp::getOperationName(), {value},
                  {ac::TableType::get(context, type.getShape(), value.getType())},
                  {builder.getNamedAttr("shape", type.getShape())})
        ->getResult(0);
  };
  Operation *map = create(
      builder, loc, ac::TableMapOp::getOperationName(),
      {table, splat(index), splat(replacement)}, {type},
      {builder.getNamedAttr("shape", type.getShape()),
       builder.getNamedAttr("operandSegmentSizes",
                            builder.getDenseI32ArrayAttr({3, 0}))},
      /*hasBody=*/true);
  auto *body = new Block();
  map->getRegion(0).push_back(body);
  Value ordinal = body->addArgument(ordinalType, loc);
  Value previous = body->addArgument(elementType, loc);
  Value needle = body->addArgument(index.getType(), loc);
  Value next = body->addArgument(replacement.getType(), loc);
  OpBuilder nested = OpBuilder::atBlockEnd(body);
  auto extend = [&](Value value, Type extendedType) {
    return create(nested, loc, ac::BitsResizeOp::getOperationName(), {value},
                  {extendedType},
                  {nested.getNamedAttr("mode", nested.getStringAttr("zext"))})
        ->getResult(0);
  };
  if (*indexWidth > ordinalWidth)
    ordinal = extend(ordinal, needle.getType());
  else if (*indexWidth < ordinalWidth)
    needle = extend(needle, ordinal.getType());
  Value matches =
      create(nested, loc, ac::BitsCompareOp::getOperationName(), {ordinal, needle},
             {bitsType(context, 1)},
             {nested.getNamedAttr("predicate", nested.getStringAttr("eq"))})
          ->getResult(0);
  Value value = select(nested, loc, matches, next, previous, elementType);
  create(nested, loc, ac::YieldOp::getOperationName(), {value}, {});
  mapping.map(update.getResult(), map->getResult(0));
  return success();
}

LogicalResult ValueLowering::lower(Operation &operation, OpBuilder &builder,
                                   IRMapping &mapping) {
  for (Value operand : operation.getOperands())
    if (!mapping.contains(operand))
      return operation.emitOpError("unresolved structured operand");

  if (auto branch = dyn_cast<gfir::IfOp>(operation))
    return lowerIf(branch, builder, mapping);
  if (auto call = dyn_cast<func::CallOp>(operation))
    return lowerCall(call, builder, mapping);
  if (auto update = dyn_cast<gfir::StructSetOp>(operation)) {
    auto result = setField(operation, builder, mapping.lookup(update.getRecord()),
                           mapping.lookup(update.getValue()),
                           update.getFields().getValue());
    if (failed(result))
      return failure();
    mapping.map(update.getResult(), *result);
    return success();
  }
  if (auto update = dyn_cast<gfir::TableSetOp>(operation))
    return lowerTableSet(update, builder, mapping);
  if (auto get = dyn_cast<ac::StructGetOp>(operation)) {
    Value record = mapping.lookup(get.getValue());
    auto declaration = hardware.lookupStruct(get.getValue().getType());
    if (!declaration)
      return get.emitOpError("missing projected struct declaration");
    for (auto [index, entry] : llvm::enumerate(declaration.getFields())) {
      auto field = cast<DictionaryAttr>(entry).getAs<StringAttr>("name");
      if (field == get.getFieldAttr()) {
        mapping.map(get.getResult(),
                    projectField(builder, get.getLoc(), record, index, field,
                                 get.getResult().getType()));
        return success();
      }
    }
    return get.emitOpError("unknown projected struct field");
  }
  if (!ac::detail::isCombinationalHardwareOperation(&operation))
    return operation.emitOpError("unsupported structured GFIR value operation");

  builder.clone(operation, mapping);
  return success();
}

} // namespace

LogicalResult lowerStructuredValueOperation(Operation &operation,
                                            OpBuilder &builder,
                                            IRMapping &mapping,
                                            ModuleOp source,
                                            ModuleOp target) {
  return ValueLowering(source, target).lower(operation, builder, mapping);
}

} // namespace acir::detail
