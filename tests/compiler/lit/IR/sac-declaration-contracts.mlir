// RUN: %pycircuit_opt %s --split-input-file --verify-diagnostics
// Structured (SAC) resource and module declarations reject malformed geometry
// and port metadata. The queue depth/latency checks used to be pinned by the
// native QueueContractsTest of the retired chain; the rest of the SAC
// verifiers had no direct negative test.

// A well-formed unit is the control.
!bit = !ac.bits<1>
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Queue() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    %queue = sac.queue @queue element !byte depth 2 latency 1 policy "local_occupancy"
    %memory = sac.memory @memory element !byte kind "sync_mem" depth 4
    sac.yield
  }
}

// sac.queue geometry

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Queue() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.queue' op depth must be positive and fit u64}}
    %queue = sac.queue @queue element !byte depth 0 latency 1 policy "local_occupancy"
    sac.yield
  }
}

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Queue() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.queue' op latency must be positive and fit u64}}
    %queue = sac.queue @queue element !byte depth 2 latency 0 policy "local_occupancy"
    sac.yield
  }
}

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Queue() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.queue' op policy must be local_occupancy or downstream_pop}}
    %queue = sac.queue @queue element !byte depth 2 latency 1 policy "eager"
    sac.yield
  }
}

// -----
!bit = !ac.bits<1>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Queue(%enable : !bit) -> ()
      attributes {input_names = ["enable"], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.queue' op in_valid and in_data must be bound together}}
    %queue = sac.queue @queue element !bit depth 2 latency 1 policy "local_occupancy" in(%enable : !bit)
    sac.yield
  }
}

// -----
!bit = !ac.bits<1>
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Queue(%enable : !bit, %data : !byte) -> ()
      attributes {input_names = ["enable", "data"], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.queue' op in_data must have the queue element type}}
    %queue = sac.queue @queue element !bit depth 2 latency 1 policy "local_occupancy" in(%enable : !bit, %data : !byte)
    sac.yield
  }
}

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Queue() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.queue' op declaration name 'queue' must be unique within the module}}
    %queue = sac.queue @queue element !byte depth 2 latency 1 policy "local_occupancy"
    %again = sac.queue @queue element !byte depth 4 latency 1 policy "downstream_pop"
    sac.yield
  }
}

// sac.memory geometry

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Memory() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.memory' op kind must be sync_mem, sync_mem_dp or byte_mem}}
    %memory = sac.memory @memory element !byte kind "dram" depth 4
    sac.yield
  }
}

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Memory() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.memory' op explicit access must be raw}}
    %memory = sac.memory @memory element !byte kind "sync_mem" depth 4 {access = "checked"}
    sac.yield
  }
}

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Memory() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    // expected-error@+1 {{'sac.memory' op declaration name 'memory' must be unique within the module}}
    %memory = sac.memory @memory element !byte kind "sync_mem" depth 4
    %again = sac.memory @memory element !byte kind "byte_mem" depth 4
    sac.yield
  }
}

// sac.state declarations

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Cell() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    %initial = "ac.bits.constant"() <{value = #ac.math_int<0>}> : () -> !byte
    // expected-error@+1 {{'sac.state' op source_kind must be nominal or table}}
    %cell = sac.state @cell init %initial {source_kind = "register"} : !byte
    sac.yield
  }
}

// -----
!byte = !ac.bits<8>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  sac.module @probe.Cell() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    %initial = "ac.bits.constant"() <{value = #ac.math_int<0>}> : () -> !byte
    // expected-error@+1 {{'sac.state' op declaration name 'cell' must be unique within the module}}
    %cell = sac.state @cell init %initial : !byte
    %again = sac.state @cell init %initial : !byte
    sac.yield
  }
}

// sac.module port metadata

// -----
!bit = !ac.bits<1>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  // expected-error@+1 {{'sac.module' op port name counts must match the function signature}}
  sac.module @probe.Ports(%enable : !bit) -> ()
      attributes {input_names = [], output_names = [], domains = ["default"]} {
    sac.yield
  }
}

// -----
!bit = !ac.bits<1>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  // expected-error@+1 {{'sac.module' op the physical clock and reset ports do not exist on structured modules}}
  sac.module @probe.Ports(%clock : !bit) -> ()
      attributes {input_names = ["pyc_clk"], output_names = [], domains = ["default"]} {
    sac.yield
  }
}

// -----
!bit = !ac.bits<1>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  // expected-error@+1 {{'sac.module' op port names must be nonempty and unique}}
  sac.module @probe.Ports(%first : !bit, %second : !bit) -> ()
      attributes {input_names = ["same", "same"], output_names = [], domains = ["default"]} {
    sac.yield
  }
}

// -----
!bit = !ac.bits<1>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  // expected-error@+1 {{'sac.module' op domains must not be empty when present}}
  sac.module @probe.Ports(%enable : !bit) -> ()
      attributes {input_names = ["enable"], output_names = [], domains = []} {
    sac.yield
  }
}

// -----
!bit = !ac.bits<1>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  // expected-error@+1 {{'sac.module' op v1 admits at most one clock domain}}
  sac.module @probe.Ports(%enable : !bit) -> ()
      attributes {input_names = ["enable"], output_names = [], domains = ["default", "sampled"]} {
    sac.yield
  }
}

// -----
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  // expected-error@+1 {{'sac.module' op root_kind must be module or system}}
  sac.module @probe.Root() -> ()
      attributes {input_names = [], output_names = [], domains = ["default"], root_kind = "component"} {
    sac.yield
  }
}

// -----
!bit = !ac.bits<1>
module attributes {ac.source_owner = {package = "probe", path = "probe.py"}, sac.unit_kind = "implementation", sac.stage = "source"} {
  // expected-error@+1 {{'sac.module' op a system definition takes no inputs, outputs or parameters}}
  sac.module @probe.Root(%enable : !bit) -> ()
      attributes {input_names = ["enable"], output_names = [], domains = ["default"], root_kind = "system"} {
    sac.yield
  }
}
