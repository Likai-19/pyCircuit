# High-level flow runtime: routed GFIR to cycle-level C++

Revision: A. Status: draft; implemented as a first vertical slice, not yet
approved. This adds a third consumer of the routed anchor. It does not change
C1-C3, the hardware C++/Verilog backends, or the routed and final verifiers.

## Scope and donor basis

Both current backends refine the routed anchor to final hardware and emit the
sampled four-state model: the runtime drives a clock waveform and reads two
sampling epochs per cycle over X/Z planes. The `flow` target consumes the
[routed anchor](../../architecture/routed-anchor.md) directly and executes it
as a two-state, single-clock, cycle-level model. One step is one clock cycle.
Clock pins, sampling epochs and four-state values do not appear in it.

Donor [`LinxISA/GFSIM`](https://github.com/LinxISA/GFSIM) at commit
`b9c2ec2704101d91f515a1a7ed69d2e3b02dbdfb`: its object model and the
`Build`/`Work`/`Xfer`/`Reset`/`ReportStat` lifecycle. The donor's kernel is
ported unchanged as `gfsim::flow` in `include/gfsim/flow/` and `runtime/flow/`
and ships in the Runtime CMake component as `pycircuit::pyc_flow_runtime`.
Flow models use the donor's `SimQueue` to hold committed tokens of admitted
pyCircuit FIFOs. The generated adapter preserves pyCircuit's ready and commit
contracts.

## Command surface

```bash
pycircuit link units/child units/top --top demo.top.Top --target anchor -o anchor
pycircuit emit anchor --target flow -o flow
pycircuit run examples/<design> --target flow --cycles N
pycircuit run designs/rv32i_core --target flow --execution timing \
  --model rv32i_core.core.Core --memory <program-dir>/simulation.json
```

`emit --target flow` loads a saved routed anchor through the existing loader
and verifier and does not refine it. It offers no `--format source` and no
`--rtl-mode`. A closed `@system` supplies its own stimulus. A Module root can
expose typed inputs and outputs through `pyc_dut`.

`run --target flow` links the anchor, emits, builds `pycircuit_sim` and runs it
for `--cycles N` cycles. `--workers` must be 1. `run-execution.json` records
`backend: "flow"` and one sampling epoch per requested cycle.

For a Module declaring `clocked_fixedpoint_v1`, the routed link validates
the declaration and retains its timing descriptor in the anchor. Flow
emits a port map with that descriptor. With `--memory`, the host drives
the Module through the declared blocking word-memory interface. Queries
evaluate Work without committing, and each tick advances one complete cycle.
The bridge reads the validated committed state directly and compares typed
snapshots across a tick.
The memory configuration supplies the cycle limit. Functional idle-cycle
skipping and typed request streams remain outside the flow execution model.

The emitted directory is a managed publication with the same roles as the
hardware C++ target: `generated.json`, `simulation_config.json`,
`simulation_verification.json`, `CMakeLists.txt`, one source group per source
unit with its source map, plus `pycircuit_support.hpp` and
`pycircuit_system.hpp`. A closed System also emits `simulation_main.cpp`.
`pycircuit_modules` links
`pycircuit::pyc_flow_runtime`; the model needs C++20.

## Execution model

Each routed Module becomes one class derived from `gfsim::flow::SimModule`.
Inputs and outputs are public members; the clock input is dropped.

| Routed construct | Generated model |
| --- | --- |
| `gfir.state` | Committed Q, candidate and initializer members, an intent bit and a reset bit. |
| `ac.rule` | Inlined into `Work()` where its results are first needed. |
| `gfir.state.update` | Stages the candidate and intent. |
| Ordinary `ac.instance` | A child built by `Build()`. Flow assigns the inputs before calling its `Work()`. |
| Latency-one FIFO `ac.instance` | A `SimQueue` owned by the enclosing generated module, with a staged push/pop. |
| `ac.expect` | Evaluated in `Work()`. |
| `ac.observe` | Staged in `Work()`, published by `Xfer()`. |
| `ac.yield` | Output members. |

`Work()` evaluates one cycle from committed Q and current inputs: checks,
observations, state candidates and outputs. `Xfer()` commits
`Q <- reset ? init : (intent ? candidate : Q)` for every state, lets every
child commit, then publishes the staged observations. A failed source check
commits nothing: no state and no observation, the cycle is not counted, and
the process exits nonzero.

A Method call can read one child's committed state while the same Rule feeds
that child's inputs. The child's outputs are members and are readable at any
time, so the emitter publishes them and runs the child's `Work()` at the end.
Such a module evaluates in rounds, one more than it has children. Each round
starts clean; the last round is what `Xfer()` commits.

Host reset gives every state its initializer.

### FIFO timing

Flow admits verified `fifo_local` and `fifo_downstream_pop` instances on the
owner's clock domain with latency 1 and depth 1–512. Work reads the old head and
capacity. A full downstream-pop FIFO can accept a replacement when its old head
will pop in the same cycle. A full local-occupancy FIFO accepts a new token after
capacity is available in committed state.

Work stages transfers without mutating the queue. After a successful whole-step
check, Xfer handles reset or applies the pop and push, then advances the queue
once. The new token is available to the next Work. Empty reads yield the
packed-zero carrier. See the [FIFO contract](../../reference/spec-queues.md).

## Values and operations

Values are `gfsim::Bits<N>`. A Struct becomes its C++ record, an Enum a record
with a `code` member and a Table a `std::array`. Literal widths and table
extents must be concrete.

| Operation | Two-state result |
| --- | --- |
| Bits arithmetic, compare, select, concat, extract, resize, shift | The runtime helpers. `case_eq` is equality; a shift count at or above the width saturates. |
| `udiv`, `urem` | Only a known nonzero literal divisor. |
| Struct and Enum create/get/convert | Field access and code comparison. |
| `table.create`, `table.splat`, identity `table.view`, `table.read` | Array construction and indexing. |
| `table.get` | A rank-one Table. An out-of-range index reads a zero value and returns a false in-range flag. |
| `table.map` | Evaluate the pure region once per row-major element, binding its ordinal, input elements and captures. A single-use scalar broadcast supplies the same captured value directly to each element. Each yield supplies one element of its corresponding result Table. |
| `value.merge` | Whole values, or one top-level Struct field per row. The first row on a true path wins. |
| `value.require` | `path ? availability : 1`. The payload is a source-use reference and is not evaluated. |

## Checks, observations and failure report

`assert` and `range` checks are evaluated with their path and the module reset:
an active path outside reset whose condition is false fails. `guard_known`
always holds in a two-state model and is not evaluated.

`log` and `print` observations carry `Bits` of at most 64 bits. Records use the
hardware runner's fields `kind`, `instance`, `registration`, `site`,
`spec` and `values`, with `evaluation_epoch` and `commit_epoch` in the
hardware numbering. Flow cycle k therefore holds the observations of hardware
epochs 2k-1 and 2k.

The result record names the first failing check as the hardware target does:
the module's own checks in order, then its children in instance order, and the
first failing check within a module. `error` carries `code`, `message`,
`phase`, `instance`, the check's source location and its check id.

## Rejected before publication

Emission diagnoses these on the anchor and publishes nothing:

- Primitive instances other than the admitted latency-one FIFOs, Memory or
  Table leaves, and externs.
- Recursive instantiation; definitions with parameters or type arguments.
- Explicit System samples; more than one clock domain per module, or a state
  whose clock is not the module clock.
- Check kinds other than `assert`, `range` and `guard_known`; observations
  other than `log` and `print`; observed values wider than 64 bits.
- Any operation inside a Rule or Table map that is not in the table above,
  including `ac.table.match`, `ac.table.choose`, `ac.table.fold` and
  `ac.table.index`.
- A non-identity Table view; `udiv`/`urem` by a runtime or zero divisor;
  `value.merge` paths below a top-level Struct field.
- Any other operation, and a true combinational value cycle.

Explicit execution-model selection remains a final-link option. Memory leaves
requiring a final idle carrier still fail at link to an anchor.

## Not provided

Memory and Table leaves, extern implementations and `ac.report`
remain separate work. The shared example verifier does not compare flow with
the other backends, and the
SDK capability catalog does not list this target.

## Verification

`tests/system/test_flow_target.py` is in the nightly API list. It compares flow
with the hardware C++ target per cycle on `struct_transform` and
`sibling_aliases`, checks that an injected design error and simultaneous
check failures produce the hardware target's report, and checks that a runtime
divisor is rejected before publication. The Queue Rule Pipeline runs on flow
against the expected per-cycle packet and committed-state sequence.
