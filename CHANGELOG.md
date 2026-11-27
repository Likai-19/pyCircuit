# Changelog

All notable user-facing changes to pyCircuit and the integrated Agentic Circuit
toolchain are recorded here. Release artifacts and immutable source tags are
published through the repository's release workflow.

## Unreleased

- Add a high-level `flow` target that executes a routed anchor as a two-state,
  cycle-level C++ model: one step per clock cycle, without sampling epochs or
  X/Z. `pycircuit emit <anchor> --target flow` and
  `pycircuit run <example> --target flow --cycles N` emit one
  `gfsim::flow::SimModule` per routed Module. The kernel is ported from
  `LinxISA/GFSIM` at `b9c2ec27` and ships as `pycircuit::pyc_flow_runtime` in
  the Runtime component and the wheel. Source checks, log observations and the
  failure report follow the hardware C++ target: flow cycle k holds the
  observations of hardware epochs 2k-1 and 2k. Memory and Table leaves,
  externs and explicit System samples are rejected before
  publication. See `docs/rfcs/contracts/high-level-flow-runtime.md`.
- Support pure `ac.table.map` regions in flow. Fixed-point Module roots can
  run in timing mode with the external word-memory adapter, including the
  RV32I Core example.
- In flow, feed single-use scalar broadcasts directly to Table maps and
  compare committed state directly in the fixed-point memory bridge.
- Run latency-one pyCircuit FIFOs through GFSIM SimQueue in flow, with
  ready-policy and whole-step commit semantics.
- Add `tests/system/test_flow_target.py` to the nightly API list. It compares
  the flow target with the hardware C++ target per cycle.

## 6.1.0 - 2026-09-21

- Ship exactly one wheel per platform. The `pycircuit-hisi` platform wheel now
  carries both frontends (`pycircuit`, `agentic_circuit`, `_pycircuit_semantics`)
  and both compilers (`pycc`, `acc`, and the `acc.py` capture driver) as console
  scripts, and no longer depends on a separately published
  `pycircuit-semantic-core`. The `pycircuit-semantic-core` and `agentic-circuit`
  universal wheels are retired as release artifacts.
- Hard-break Agentic Circuit onto the two-stage `acc.py`/native `acc` compiler
  flow. Remove content-derived identities, persistent JIT caching, retired
  ACSim interchange, and byte-bound SDK/RTL catalogs. Specializations now use
  the MLIR definition symbol plus typed static arguments; generated C++ names
  those arguments directly and retains NDF IDs and Python provenance
  (Decision 0267).
- Map Agentic lexical register reset onto `ac.var.decl init` and write enable
  onto `ac.var.assign when`, copy non-zero scalar images through storage
  selection and `SimTable` restore, dump one `.ac.mlir` per `ac.module`, and
  emit nominal type headers plus one out-of-line gfsim class `.h`/`.cpp` per
  specialization. Generated sources compile to separate objects and link with
  the root runtime unit (Decision 0264).
- Add a Pythonic frontend guide for coding agents, covering Cycle-Aware Signal,
  structural modules, Agentic rules, complex-design decomposition, maintained
  examples, failure modes, validation, and handoff evidence.
- Professionalize repository navigation and onboarding: separate pyCircuit
  tools from flow internals, retire completed migration pages and obsolete
  design docs, remove name-based ACIR-to-ACSim device inference, rename the
  active generated dispatch ABI, and refresh README/getting-started content.
- Consolidate FastFwd performance harnesses and design-space exploration under
  `benchmarks/fastfwd`, remove the ambiguous `contrib/fastfwd` root,
  and tighten repository layout checks for public examples and benchmarks
  (Decision 0157).
- Preserve rule, state, port, local, and project-relative source provenance in
  QueueGraph/GFSim output and render state transitions through reviewable named
  components without changing runtime behavior or ABI (Decision 0244, issue
  #106).
- Add typed pure ACPy helpers for rule and Queue expressions, including explicit
  `@ac.inline`, bounded conditional/local lowering, ordinary GFSim functions,
  and call-free PYC legalization (Decision 0243, issue #104).
- Classify every public pyCircuit example as a basic, feature, or application;
  gate all 28 examples; move large framework fixtures under integration tests;
  and separate benchmark sources from generated profiles.
- Reorganize documentation by audience and contract type.
- Close repository consistency gaps in the optimizer driver, source-resource
  discovery, CLI exit policy, examples, and verification coverage.

## 6.0.0 - 2026-09-10

- Establish Cycle-Aware Signal as the primary pyCircuit 6 authoring model.
- Unify structural and cycle-aware authoring on verified PYC semantics and the
  `libpyc6_runtime` C++/Verilog backend contract.
- Integrate Agentic Circuit as the separate ACPy/ACIR frontend and gfsim model
  runtime within the canonical PTO-ISA/pyCircuit repository.
- Add `pyc.concat` lowering for readable `{a, b, c}` packed concatenations in
  generated Verilog and C++.
- Improve generated identifier readability and traceability with scope and
  source-location name mangling.
- Add hierarchical instance input-change caching, including commit preservation
  for combinational-only callees and opt-out controls.
- Add simulator performance controls and optional SCC worklist scheduling.
- Add versioned input caching and unchanged-input/output fast paths for runtime
  memory and FIFO primitives.
