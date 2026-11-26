# Queue-flow runtime (`gfsim::flow`)

`gfsim::flow` is the queue-wired, cycle-based simulation framework that the
high-level [`flow` target](../../../docs/rfcs/contracts/high-level-flow-runtime.md)
generates code against. It is separate from the four-state hardware runtime in
the parent directory: that runtime samples clock waveforms and carries X/Z
planes, while this one advances one `Work()`/`Xfer()` step per clock cycle over
plain C++ values.

## Provenance

Ported from [`LinxISA/GFSIM`](https://github.com/LinxISA/GFSIM) at commit
`b9c2ec2704101d91f515a1a7ed69d2e3b02dbdfb`. Each file differs from upstream
only in its `SPDX` line, its `gfsim/flow/...` include paths, its
`gfsim::flow` namespace and the one qualified call in `SimAssert.h`.

## Platform pieces

- `SimSystem` builds named objects, schedules Work and Xfer phases, checks
  termination and deadlock, and owns logging and reporting.
- `SimQueue<T>` carries small arithmetic/enum values directly and class/struct
  messages as `std::shared_ptr<T>`, with staged writes, visible reads, capacity
  up to 512, latency, and stall control.
- `RID` and `SimQueue::FlushIf()` remove selected packets from both queue phases
  while preserving staged delay alignment.
- `SimModule` owns nested modules and internal queues while exposing optional
  typed input and output ports.
- `Reporter` formats counters; `Logger` emits cycle-aware diagnostic lines.
- `SimMemory` maps guest addresses and loads ELF images; `SimTestbench` drives
  and checks models; `GFSIM_ASSERT` reports invariant failures.
- `SimTrace` records every registered queue's contents and depth by cycle, with
  optional module swimlane slices and flows.
- `SimSystem::SaveDot()` writes nested module and queue topology for Graphviz.

Each queue is owned by a parent module and connects exactly one output to one
input. Modules check all required inputs and output capacity before writing or
popping, and write outputs before consuming inputs.

## Use

The library ships in the Runtime CMake component:

```cmake
find_package(pycircuit CONFIG REQUIRED COMPONENTS Runtime)
target_link_libraries(model PRIVATE pycircuit::pyc_flow_runtime)
```

Include headers as `<gfsim/flow/SimModule.h>`. The CMake target is
`pyc_flow_runtime`.
