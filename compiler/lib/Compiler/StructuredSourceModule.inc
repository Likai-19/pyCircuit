LogicalResult Importer::emitStructuredModule(ModuleDecl &decl) {
  // This is an alternate emission backend for the already prepared source
  // declaration.  All types, literal widths, binding boundaries and expression
  // operations come from the ordinary Importer; only structure and effects are
  // emitted differently.  In particular no legacy transaction or normalized
  // control-flow operation is created on this path.
  if (decl.references && !decl.references.empty())
    return error() << "SAC module-reference parameters are not implemented in "
                      "the initial frontend slice";

  auto signature = moduleSignatureAttrs(decl);
  if (failed(signature))
    return failure();
  b.setInsertionPointToEnd(body->getBody());
  SmallVector<NamedAttribute> moduleAttrs{
      b.getNamedAttr("sym_name", b.getStringAttr(decl.symbol.getValue())),
      b.getNamedAttr("source_owner", owner),
      b.getNamedAttr("parameters",
                     signature->getAs<ArrayAttr>("parameters")),
      b.getNamedAttr("function_type", TypeAttr::get(decl.type)),
      b.getNamedAttr("input_names", portNames(b, decl.inputs)),
      b.getNamedAttr("output_names", portNames(b, decl.outputs)),
      b.getNamedAttr("domains",
                     b.getArrayAttr({b.getStringAttr("default")})),
      b.getNamedAttr("root_kind",
                     b.getStringAttr(decl.system ? "system" : "module"))};
  if (decl.executionModel)
    moduleAttrs.push_back(
        b.getNamedAttr("execution_model", decl.executionModel));
  if (decl.systemSamples)
    moduleAttrs.push_back(
        b.getNamedAttr("system_samples", decl.systemSamples));
  Operation *module = createOp(
      b, decl.node.location(b.getContext(), source.path), "sac.module", {}, {},
      moduleAttrs, 1);
  Block *graph = new Block();
  module->getRegion(0).push_back(graph);
  OpBuilder at = OpBuilder::atBlockEnd(graph);

  llvm::StringMap<Value> moduleValues;
  for (const Port &input : decl.inputs) {
    Value value = graph->addArgument(input.type, input.node.location(
                                                   b.getContext(), source.path));
    moduleValues[input.name] = value;
    remember(value, input.sourceKind);
    if (input.fixedBits)
      fixedValues.insert(value);
  }
  llvm::StringMap<StateOwner> states;
  llvm::StringMap<Value> stateHandles;
  llvm::StringMap<Instance *> instances;
  auto *previousBehavioralDecl = activeBehavioralDecl;
  activeBehavioralDecl = &decl;
  auto restoreBehavioralDecl = llvm::scope_exit(
      [&] { activeBehavioralDecl = previousBehavioralDecl; });

  auto boundHardwareIdentity = [&](StringRef name) {
    return names.contains(name) || structs.contains(name) ||
           enums.contains(name) || behavioralRules.contains(name) ||
           sourceRules[decl.node.string("name")].contains(name) ||
           sourceMethods[decl.node.string("name")].contains(name);
  };

  // Structured operations are typed exactly. A Bits value that differs from
  // the declared type only by provenance is retyped with an identity, in the
  // block that the caller is emitting into.
  auto exactType = [&](Value value, Type type, const AstNode &node,
                       OpBuilder &builder) -> FailureOr<Value> {
    if (value.getType() == type)
      return value;
    if (isa<ac::BitsType>(value.getType()) && isa<ac::BitsType>(type) &&
        ac::areEquivalentHardwareTypes(value.getType(), type))
      return boundaryBitsIdentity(value, type, node, builder, decl.symbol);
    return error() << "structured module value changes the hardware type: "
                      "expected "
                   << type << ", got " << value.getType();
  };

  // State declarations are graph children.  Rule bodies capture their handles,
  // not clock/reset pins or a compiler-generated DFF/DFFE instance.
  for (size_t i = 0; i < decl.node.array("body").size(); ++i) {
    AstNode statement = decl.node.item("body", i);
    if (statement.kind() != "AnnAssign")
      continue;
    AstNode target = statement.child("target");
    AstNode initializer = statement.child("value");
    if (target.kind() != "Name" || !initializer)
      return error() << "SAC persistent state requires an annotated Name and "
                        "a complete initializer";
    StringRef name = target.string("id");
    if (states.contains(name) || moduleValues.contains(name) ||
        boundHardwareIdentity(name) || name == "pyc_clk" ||
        name == "pyc_rst")
      return error() << "persistent owner name is duplicated or protected";
    auto type = portType(statement.child("annotation"), decl.symbol);
    if (failed(type))
      return failure();
    Port contract{name.str(), *type, statement.child("annotation"),
                  annotationKind(statement.child("annotation")),
                  fixedAnnotation(statement.child("annotation"))};
    auto initial = stateInitializer(contract, initializer, statement, at,
                                    decl.symbol, moduleValues, instances,
                                    /*allowCapturedConstants=*/true);
    if (failed(initial))
      return failure();
    Value stateInitial = *initial;
    // The legacy unsigned boundary uses a fresh identity extract to transfer
    // fixed-Bits authority.  When that identity is directly around a literal,
    // SAC can retain the literal itself as the state initializer.  Besides
    // avoiding a redundant graph wire, this keeps reset initialization in its
    // simplest source-level form.  Fold only a proven zero-offset, type-exact
    // identity; all other initializer expressions retain their existing shape.
    if (auto extract = dyn_cast_or_null<ac::BitsExtractOp>(
            stateInitial.getDefiningOp())) {
      Value source = extract.getInput();
      if (source.getType() == stateInitial.getType() &&
          isa_and_nonnull<ac::BitsConstantOp>(source.getDefiningOp())) {
        ac::HardwareAnalysis analysis(*body);
        if (analysis.isStaticEvaluable(extract.getLow(), {})) {
          auto low = analysis.evaluateStatic(extract.getLow(), {}, extract);
          if (failed(low))
            return failure();
          auto integer = dyn_cast<ac::MathIntAttr>(*low);
          if (integer &&
              llvm::APSInt(integer.getCanonicalValue()).isZero()) {
            stateInitial = source;
            fixedValues.insert(source);
            if (extract->use_empty())
              extract->erase();
          }
        }
      }
    }
    // A helper call or another expression may carry a different Bits
    // provenance than the declared state type.
    auto exactInitial = exactType(stateInitial, *type, initializer, at);
    if (failed(exactInitial))
      return failure();
    Operation *state = createOp(
        at, statement.location(b.getContext(), source.path), "sac.state",
        {*exactInitial}, {ac::StateType::get(b.getContext(), *type)},
        {at.getNamedAttr("sym_name", at.getStringAttr(name)),
         at.getNamedAttr("source_kind", at.getStringAttr("nominal"))});
    states[name] = {name.str(), *type, *exactInitial, state, statement};
    stateHandles[name] = state->getResult(0);
  }

  // A module-scope read observes committed state.  Materialize each such read
  // at its first actual use and retain the binding as an ordinary SSA wire.
  llvm::StringMap<Value> committedReads;
  auto expressionValues = [&]() {
    llvm::StringMap<Value> values(moduleValues);
    for (const auto &entry : states) {
      StringRef name = entry.first();
      Value read = committedReads.lookup(name);
      if (!read) {
        read = createOp(at, entry.second.node.location(b.getContext(),
                                                      source.path),
                        "sac.load", {stateHandles.lookup(name)},
                        {entry.second.type}, {})
                   ->getResult(0);
        committedReads[name] = read;
        rememberState(read, entry.second);
      }
      values[name] = read;
    }
    return values;
  };

  auto &rules = sourceRules[decl.node.string("name")];

  // A child Module call is one sac.instance per call, named after the callee,
  // and one sac.call that evaluates it where its results are used. The callee
  // is a local Module or an imported sac.module.import of the registry; the
  // link stage resolves the symbol against the supplied closure.
  llvm::StringSet<> declaredNames;
  for (const auto &entry : states)
    declaredNames.insert(entry.first());
  auto structuredModuleCall = [&](const AstNode &call,
                                  llvm::StringMap<Value> &values)
      -> FailureOr<SmallVector<Value>> {
    AstNode function = call.child("func");
    auto binding = lookupBinding(function);
    if (!binding || binding->category != BindingCategory::Module)
      return error() << "structured module call requires a Module";
    FunctionType signature;
    SmallVector<StringRef> formals;
    bool parameters = false;
    if (auto found = local.find(function.string("id"));
        found != local.end()) {
      const ModuleDecl &provider = modules[found->second];
      signature = provider.type;
      parameters = !provider.parameters.empty();
      for (const Port &input : provider.inputs)
        formals.push_back(input.name);
    } else if (binding->declaration) {
      if (auto type = binding->declaration->getAttrOfType<TypeAttr>(
              "function_type"))
        signature = dyn_cast<FunctionType>(type.getValue());
      if (auto inputs =
              binding->declaration->getAttrOfType<ArrayAttr>("input_names"))
        for (Attribute raw : inputs)
          formals.push_back(cast<StringAttr>(raw).getValue());
      if (auto declared =
              binding->declaration->getAttrOfType<ArrayAttr>("parameters"))
        parameters = !declared.empty();
    }
    if (!signature || signature.getNumInputs() != formals.size())
      return error() << "structured module call requires the callee signature";
    if (parameters)
      return error() << "structured v1 does not admit integer module parameters";
    auto actuals = normalizeCallArguments(
        call, formals, error,
        "module call arguments differ from the callee declaration");
    if (failed(actuals))
      return failure();
    SmallVector<Value> inputs;
    for (auto [index, node] : llvm::enumerate(*actuals)) {
      auto value = expression(node, at, decl.symbol, values, instances,
                              signature.getInput(index));
      if (failed(value))
        return failure();
      auto converted = exactType(*value, signature.getInput(index), node, at);
      if (failed(converted))
        return failure();
      inputs.push_back(*converted);
    }
    StringRef calleeName =
        function.kind() == "Name" ? function.string("id") : binding->remote;
    std::string name = calleeName.str();
    for (unsigned suffix = 1; declaredNames.contains(name); ++suffix)
      name = (Twine(calleeName) + "__" + Twine(suffix)).str();
    declaredNames.insert(name);
    Location location = call.location(b.getContext(), source.path);
    Type handleType = ac::ModuleRefType::get(b.getContext(), binding->symbol);
    Operation *instance = createOp(
        at, location, "sac.instance", {}, {handleType},
        {at.getNamedAttr("sym_name", at.getStringAttr(name)),
         at.getNamedAttr("callee", binding->symbol)});
    SmallVector<Type> callInputs{handleType};
    llvm::append_range(callInputs, signature.getInputs());
    SmallVector<Value> operands{instance->getResult(0)};
    llvm::append_range(operands, inputs);
    Operation *evaluation = createOp(
        at, location, "sac.call", operands, signature.getResults(),
        {at.getNamedAttr(
             "function_type",
             TypeAttr::get(FunctionType::get(b.getContext(), callInputs,
                                             signature.getResults()))),
         at.getNamedAttr("operandSegmentSizes",
                         b.getDenseI32ArrayAttr(
                             {1, static_cast<int32_t>(inputs.size())}))});
    return llvm::map_to_vector(evaluation->getResults(),
                               [](Value value) { return value; });
  };

  // The source reads a Rule name as that Rule's value for this cycle. Each
  // declared Rule result is one sac.result in the module graph.
  auto ruleResults = [&](const AstNode &element) -> bool {
    return element.kind() == "Name" && rules.contains(element.string("id"));
  };
  auto lowerRuleResults = [&](const AstNode &element)
      -> FailureOr<SmallVector<Value>> {
    auto found = rules.find(element.string("id"));
    SmallVector<Value> results;
    for (auto [ordinal, type] : llvm::enumerate(found->second.results)) {
      Operation *read = createOp(
          at, element.location(b.getContext(), source.path), "sac.result", {},
          {type},
          {at.getNamedAttr("rule", FlatSymbolRefAttr::get(
                                        b.getContext(), found->first())),
           at.getNamedAttr("ordinal", b.getI64IntegerAttr(ordinal))});
      results.push_back(read->getResult(0));
    }
    return results;
  };
  auto lowerStructuredReturn = [&](AstNode node, llvm::StringMap<Value> &values)
      -> FailureOr<SmallVector<Value>> {
    SmallVector<Value> outputs;
    if (decl.returnShape == ReturnShape::None) {
      if (node && !(node.kind() == "Constant" &&
                    isa<UnitAttr>(node.get("value"))))
        return error() << "None Module cannot return an ordinary value";
      return outputs;
    }
    if (ruleResults(node)) {
      auto results = lowerRuleResults(node);
      if (failed(results))
        return failure();
      if (results->size() != decl.outputs.size())
        return error() << "Rule result arity differs from Module output signature";
      for (auto [result, output] : llvm::zip(*results, decl.outputs)) {
        auto converted = exactType(result, output.type, node, at);
        if (failed(converted))
          return failure();
        outputs.push_back(*converted);
      }
      return outputs;
    }
    SmallVector<AstNode> elements;
    if (decl.returnShape == ReturnShape::Tuple) {
      if (node.kind() != "Tuple" ||
          node.array("elts").size() != decl.outputs.size())
        return error() << "tuple module return requires an explicit Tuple "
                          "with matching arity";
      for (size_t index = 0; index < node.array("elts").size(); ++index)
        elements.push_back(node.item("elts", index));
    } else if (decl.returnShape == ReturnShape::Struct) {
      elements.push_back(node);
    } else {
      return error() << "named output mapping is not a SAC module return";
    }
    for (auto [element, output] : llvm::zip(elements, decl.outputs)) {
      FailureOr<Value> value = failure();
      if (ruleResults(element)) {
        auto results = lowerRuleResults(element);
        if (failed(results))
          return failure();
        if (results->size() != 1)
          return error() << "a Rule with several results cannot be one "
                            "element of a tuple module return";
        value = results->front();
      } else {
        value = expression(element, at, decl.symbol, values, instances,
                           output.type);
      }
      if (failed(value))
        return failure();
      auto converted = exactType(*value, output.type, element, at);
      if (failed(converted))
        return failure();
      outputs.push_back(*converted);
    }
    return outputs;
  };

  SmallVector<Value> moduleOutputs;
  bool moduleReturned = false;
  for (size_t i = 0; i < decl.node.array("body").size(); ++i) {
    AstNode statement = decl.node.item("body", i);
    if (docstring(statement) || statement.kind() == "Pass" ||
        statement.kind() == "FunctionDef" || statement.kind() == "AnnAssign")
      continue;
    if (moduleReturned)
      return error() << "SAC module return must be the final statement";
    if (statement.kind() == "Return") {
      moduleReturned = true;
      auto values = expressionValues();
      auto outputs = lowerStructuredReturn(statement.child("value"), values);
      if (failed(outputs))
        return failure();
      moduleOutputs.assign(outputs->begin(), outputs->end());
      continue;
    }
    if (statement.kind() == "Assign" &&
        statement.array("targets").size() == 1) {
      AstNode target = statement.item("targets", 0);
      SmallVector<AstNode> targets;
      if (target.kind() == "Tuple")
        for (size_t index = 0; index < target.array("elts").size(); ++index)
          targets.push_back(target.item("elts", index));
      else
        targets.push_back(target);
      for (AstNode leaf : targets)
        if (leaf.kind() != "Name")
          return error() << "SAC module locals require Name targets";
        else if (states.contains(leaf.string("id")) ||
                 moduleValues.contains(leaf.string("id")) ||
                 boundHardwareIdentity(leaf.string("id")))
          return error() << "SAC module locals require fresh immutable Names";
      auto values = expressionValues();
      AstNode rhs = statement.child("value");
      SmallVector<Value> results;
      if (moduleCall(rhs)) {
        auto call = structuredModuleCall(rhs, values);
        if (failed(call))
          return failure();
        results.assign(call->begin(), call->end());
      } else {
        auto value = expression(rhs, at, decl.symbol, values, instances);
        if (failed(value))
          return failure();
        results.push_back(*value);
      }
      if (targets.size() != results.size())
        return error() << "SAC module assignment targets differ in count "
                          "from the value results";
      for (auto [leaf, result] : llvm::zip(targets, results))
        moduleValues[leaf.string("id")] = result;
      continue;
    }
    if (statement.kind() == "Expr")
      return error() << "directly nested SAC Rules register automatically; "
                        "other module expression statements are not in the "
                        "initial frontend slice";
    return error() << "unsupported SAC module statement '" << statement.kind()
                   << "'";
  }
  if (!moduleReturned && !decl.outputs.empty())
    return error() << "SAC module requires a final return for declared outputs";
  if (decl.system && moduleReturned)
    return error() << "@system cannot return a value";

  auto &methods = sourceMethods[decl.node.string("name")];
  for (size_t i = 0; i < decl.node.array("body").size(); ++i) {
    AstNode declaration = decl.node.item("body", i);
    if (declaration.kind() != "FunctionDef")
      continue;
    if (hasDecorator(declaration, "method"))
      return error() << "SAC Method emission is outside the initial frontend "
                        "slice";
    if (!hasDecorator(declaration, "rule"))
      return error() << "SAC lexical helpers are outside the initial frontend "
                        "slice";
    auto found = rules.find(declaration.string("name"));
    if (found == rules.end() || !found->second.lexical)
      return error() << "nested Rule is absent from its prepared source binding";
    SourceCallableDecl &callable = found->second;
    if (!callable.inputs.empty())
      return error() << "the initial SAC slice supports nested Rules without "
                        "explicit parameters";

    SmallVector<std::pair<std::string, Value>> captures;
    SmallVector<StringRef> valueNames;
    for (const auto &entry : moduleValues)
      valueNames.push_back(entry.first());
    llvm::sort(valueNames);
    for (StringRef name : valueNames)
      captures.push_back({name.str(), moduleValues.lookup(name)});
    SmallVector<StringRef> stateNames;
    for (const auto &entry : stateHandles)
      stateNames.push_back(entry.first());
    llvm::sort(stateNames);
    for (StringRef name : stateNames)
      captures.push_back({name.str(), stateHandles.lookup(name)});
    SmallVector<Type> captureTypes;
    for (const auto &capture : captures)
      captureTypes.push_back(capture.second.getType());
    FunctionType ruleType =
        FunctionType::get(b.getContext(), captureTypes, callable.results);
    Operation *rule = createOp(
        at, declaration.location(b.getContext(), source.path), "sac.rule",
        llvm::map_to_vector(captures,
                            [](const auto &capture) { return capture.second; }),
        {},
        {at.getNamedAttr("sym_name",
                         at.getStringAttr(declaration.string("name"))),
         at.getNamedAttr("function_type", TypeAttr::get(ruleType)),
         at.getNamedAttr(
             "occurrence", sourceOccurrence(at, decl.symbol, declaration))},
        callable.syntax.guard ? 2 : 1);

    auto emitRegion = [&](Region &region, bool guard) -> LogicalResult {
      Block *block = new Block();
      region.push_back(block);
      llvm::StringMap<Value> values;
      llvm::StringSet<> locals;
      for (auto [index, capture] : llvm::enumerate(captures)) {
        Value argument = block->addArgument(
            capture.second.getType(), capture.second.getLoc());
        values[capture.first] = argument;
        if (!stateHandles.contains(capture.first)) {
          auto facts = valueInfo(capture.second);
          facts.value = argument;
          recordValueInfo(std::move(facts));
          if (fixedValues.contains(capture.second))
            fixedValues.insert(argument);
        }
      }
      OpBuilder inside = OpBuilder::atBlockEnd(block);
      SourceEffectContext context{&decl,   &callable, &states,
                                  &instances, &methods, guard};
      auto *previousEffects = activeSourceEffects;
      activeSourceEffects = &context;
      auto restoreEffects = llvm::scope_exit(
          [&] { activeSourceEffects = previousEffects; });

      if (guard) {
        AstNode predicateNode = callable.syntax.guard.child("body");
        auto value = expression(predicateNode, inside, decl.symbol, values,
                                instances);
        if (failed(value))
          return failure();
        auto predicate = predicateView(*value, predicateNode, decl.symbol);
        if (failed(predicate))
          return failure();
        createOp(inside, predicateNode.location(b.getContext(), source.path),
                 "sac.yield", {predicate->value}, {}, {});
        return success();
      }

      SmallVector<Value> yielded;
      bool returned = false;
      for (size_t statementIndex = 0;
           statementIndex < declaration.array("body").size();
           ++statementIndex) {
        AstNode statement = declaration.item("body", statementIndex);
        if (docstring(statement) || statement.kind() == "Pass")
          continue;
        if (returned)
          return error() << "SAC Rule return must be the final statement";
        if (statement.kind() == "Assert") {
          auto condition = expression(statement.child("test"), inside,
                                      decl.symbol, values, instances);
          if (failed(condition))
            return failure();
          auto predicate = predicateView(*condition, statement.child("test"),
                                         decl.symbol);
          auto message = sourceAssertMessage(statement);
          if (failed(predicate) || failed(message))
            return failure();
          SmallVector<NamedAttribute> attrs{
              inside.getNamedAttr("kind", inside.getStringAttr("assert")),
              inside.getNamedAttr(
                  "site", sourceOccurrence(inside, decl.symbol, statement)
                      .getAs<DictionaryAttr>("site")),
              inside.getNamedAttr(
                  "location", sourceSpan(inside, source.path, statement))};
          if (*message)
            attrs.push_back(inside.getNamedAttr("message", *message));
          createOp(inside, statement.location(b.getContext(), source.path),
                   "sac.effect", {predicate->value}, {}, attrs);
          continue;
        }
        if (statement.kind() == "Expr") {
          AstNode call = statement.child("value");
          if (call.kind() == "Call" &&
              (intrinsic(call.child("func"), "log") ||
               intrinsic(call.child("func"), "report"))) {
            SmallVector<AstNode, 4> items;
            DictionaryAttr spec;
            StringRef kind;
            if (failed(buildObservation(statement, items, spec, kind)))
              return failure();
            SmallVector<Value> observed;
            for (AstNode item : items) {
              auto value = lowerObservationValue(item, inside, decl.symbol,
                                                 values, instances);
              if (failed(value))
                return failure();
              observed.push_back(*value);
            }
            createOp(
                inside, statement.location(b.getContext(), source.path),
                "sac.effect", observed, {},
                {inside.getNamedAttr("kind", inside.getStringAttr(kind)),
                 inside.getNamedAttr("spec", spec),
                 inside.getNamedAttr(
                     "site", sourceOccurrence(inside, decl.symbol, statement)
                      .getAs<DictionaryAttr>("site")),
                 inside.getNamedAttr(
                     "location", sourceSpan(inside, source.path, statement))});
            continue;
          }
          return error() << "the initial SAC Rule slice accepts expression "
                            "statements only for log/report";
        }
        if (statement.kind() == "Return") {
          returned = true;
          AstNode valueNode = statement.child("value");
          if (callable.results.empty()) {
            if (valueNode &&
                !(valueNode.kind() == "Constant" &&
                  isa<UnitAttr>(valueNode.get("value"))))
              return error() << "None Rule cannot return a value";
            continue;
          }
          if (callable.results.size() != 1 ||
              callable.resultContracts.size() != 1)
            return error() << "the initial SAC Rule slice supports zero or one "
                              "declared result";
          auto value = lowerBoundExpression(
              valueNode, BindingBoundary{callable.resultContracts.front(), true},
              inside, decl.symbol, values, instances);
          if (failed(value))
            return failure();
          auto exact = exactType(*value, callable.results.front(), valueNode,
                                 inside);
          if (failed(exact))
            return failure();
          yielded.push_back(*exact);
          continue;
        }

        AstNode target, rhs;
        if (statement.kind() == "Assign" &&
            statement.array("targets").size() == 1) {
          target = statement.item("targets", 0);
          rhs = statement.child("value");
        } else if (statement.kind() == "AnnAssign") {
          target = statement.child("target");
          rhs = statement.child("value");
        } else {
          return error() << "unsupported SAC Rule statement '"
                         << statement.kind() << "'";
        }
        if (target.kind() != "Name" || !rhs)
          return error() << "the initial SAC Rule slice assigns ordinary Names";
        StringRef name = target.string("id");
        if (states.contains(name)) {
          if (statement.kind() == "AnnAssign")
            return error() << "persistent state cannot be redeclared in a Rule";
          auto converted = lowerBoundExpression(
              rhs, ownerBoundary(states.lookup(name)), inside, decl.symbol,
              values, instances);
          if (failed(converted))
            return failure();
          auto exact = exactType(*converted,
                                 ownerBoundary(states.lookup(name)).contract().type,
                                 rhs, inside);
          if (failed(exact))
            return failure();
          createOp(inside, statement.location(b.getContext(), source.path),
                   "sac.store", {values.lookup(name), *exact}, {}, {});
          continue;
        }
        if (!locals.contains(name) && values.contains(name))
          return error() << "Rule local cannot rebind a captured input";
        std::optional<BindingBoundary> declared;
        if (statement.kind() == "AnnAssign") {
          auto type = portType(statement.child("annotation"), decl.symbol);
          if (failed(type))
            return failure();
          declared = BindingBoundary{
              Port{name.str(), *type, statement.child("annotation"),
                   annotationKind(statement.child("annotation")),
                   fixedAnnotation(statement.child("annotation"))},
              true};
        }
        auto value = declared
                         ? lowerBoundExpression(rhs, *declared, inside,
                                                decl.symbol, values, instances)
                         : expression(rhs, inside, decl.symbol, values,
                                      instances);
        if (failed(value))
          return failure();
        if (locals.contains(name) &&
            values.lookup(name).getType() != value->getType())
          return error() << "sequential Rule local changed its hardware type";
        values[name] = *value;
        locals.insert(name);
      }
      if (yielded.size() != callable.results.size())
        return error() << "SAC Rule requires one final return for its declared "
                          "result";
      createOp(inside, declaration.location(b.getContext(), source.path),
               "sac.yield", yielded, {}, {});
      return success();
    };

    if (failed(emitRegion(rule->getRegion(0), /*guard=*/false)))
      return failure();
    if (callable.syntax.guard &&
        failed(emitRegion(rule->getRegion(1), /*guard=*/true)))
      return failure();
    if (auto *binding = nestedRuleBinding(declaration.string("name"))) {
      binding->registered = true;
      // Module-level reads of this Rule are sac.result operations in the
      // graph; the legacy result wires stay unused here.
      binding->results.clear();
    }
  }
  createOp(at, decl.node.location(b.getContext(), source.path), "sac.yield",
           moduleOutputs, {}, {});
  return success();
}
