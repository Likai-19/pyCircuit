"""One memory port serves one access per step; two that could meet are refused.

A Rule stages its memory accesses in Work() and a memory holds one request
and one write per port, so two writes to one memory, or two requests of one
read port, that could both land in one step would race for the slot. The
structured flow refuses them when it emits, naming the memory, the port and
the two uses. Two uses on different arms of one branch, under guards that
complement each other, or on different ports link and run; a request reads
the old data when it meets a write to its address, and its response lives
for two idle edges.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.system
ROOT = Path(__file__).resolve().parents[2]

# cycle counts the cycles from 0 during Work; the Rule tick adds one at
# Xfer. one and two are the data the Rules write and log.
STORE = """import pycircuit as ac


@ac.module
def Store():
    memory = ac.sync_mem[ac.u8](depth=4)
    flag: ac.u1 = 0
    cycle: ac.u3 = 0
    one: ac.u8 = 1
    two: ac.u8 = 2

    @ac.method
    def put(address: ac.u8, value: ac.u8) -> None:
        memory.write(address, value)
RULES    @ac.rule
    def tick() -> None:
        cycle = cycle + 1
"""
WRITER = """import pycircuit as ac
from example_ports.store import Store


@ac.module
def Writer(target: Store):
    @ac.rule
    def through() -> None:
        target.put(0, 1)
"""
BENCH = """import pycircuit as ac
from example_ports.store import Store
IMPORT


@ac.system
def PortsSystem():
INSTANCES"""
ONE_STORE = "    a = Store()\n"
# A request of ADDRESS from cycle 2 on, and a reader of its response from
# cycle 3 on: the response of a request is visible at the next Work.
READBACK = """
    @ac.rule
    def ask() -> None:
        if cycle >= 2:
            memory.request(ADDRESS)

    @ac.rule
    def look() -> None:
        if cycle >= 3:
            value = memory.result()
            ac.log("info", "seen", value)
"""
LOOK_EACH_CYCLE = """
    @ac.rule
    def look() -> None:
        if cycle >= 1:
            value = memory.result()
            ac.log("info", "seen", value)
"""
CMAKE = """cmake_minimum_required(VERSION 3.25)
project(PycircuitPorts LANGUAGES CXX)

find_package(pycircuit CONFIG REQUIRED COMPONENTS Runtime)
include("${PYCIRCUIT_CMAKE_DIR}/PycircuitExamples.cmake")

pycircuit_add_example(ports
  PACKAGE example_ports
  TOP example_ports.bench.PortsSystem
  ENTRY_SOURCE bench
  SOURCES FILES
  CYCLES TICKS)
"""

TWICE = "may be used twice in one step"
# Each: the Rule bodies of Store and what the diagnostic must say.
REFUSED = {
    "two_writes": {
        "rules": """
    @ac.rule
    def first() -> None:
        memory.write(0, 1)

    @ac.rule
    def second() -> None:
        memory.write(1, 2)
""",
        "says": [
            f"memory 'root/Store/memory': its write port {TWICE}",
            "Rule 'second' of instance 'root/Store'",
            "Rule 'first' of instance 'root/Store'",
        ],
        "apart": True,
    },
    "two_requests": {
        "rules": """
    @ac.rule
    def both() -> None:
        memory.request(0)
        memory.request(1)
""",
        "says": ["its read port 0 may be used twice in one step"],
        "apart": True,
    },
    # One Method body serves both call sites: the diagnostic names the two
    # calls of the Rule, not the one write of the Method body.
    "method_twice": {
        "rules": """
    @ac.rule
    def twice() -> None:
        put(0, 1)
        put(1, 2)
""",
        "says": [
            "its write port may be used twice in one step",
            "Rule 'twice' of instance 'root/Store' through 'put'",
        ],
        "apart": True,
    },
    # The loop carries nothing: the ordinal alone addresses the memory.
    "in_loop": {
        "rules": """
    @ac.rule
    def looped() -> None:
        for i in range(2):
            memory.write(i, 1)
""",
        "says": [
            "memory 'root/Store/memory': its write port is used inside a "
            "loop of 2 iterations in Rule 'looped' of instance 'root/Store'"
        ],
        "apart": False,
    },
    "two_instances_one_target": {
        "rules": "\n",
        "instances": "    a = Store()\n    b = Writer(a)\n    c = Writer(a)\n",
        "imports": "from example_ports.writer import Writer\n",
        "sources": "store.py writer.py bench.py",
        "says": [
            f"memory 'root/Store/memory': its write port {TWICE}",
            "Rule 'through' of instance 'root/Writer' through 'put'",
            "Rule 'through' of instance 'root/Writer__1' through 'put'",
        ],
        "apart": False,
    },
}
# Each: the Rule bodies of Store, the instances and the logs per cycle,
# keyed by the cycle's index from 0.
LINKED = {
    # flag stays 0: when_set never fires, when_clear writes 2 into address 1
    # from the first cycle, which the request of cycle 2 reads back.
    "complementary_guards": {
        "rules": """
    @ac.rule(guard=lambda: flag == 1)
    def when_set() -> None:
        memory.write(0, one)

    @ac.rule(guard=lambda: flag == 0)
    def when_clear() -> None:
        memory.write(1, two)
        ac.log("info", "clear", two)
"""
        + READBACK.replace("ADDRESS", "1"),
        "cycles": 4,
        "logged": {
            0: ["clear 2"],
            1: ["clear 2"],
            2: ["clear 2"],
            3: ["clear 2", "seen 2"],
        },
    },
    # flag turns 1 in cycle 2: the else arm writes address 1 until then,
    # the then arm writes address 0 from cycle 3 on, and the request of
    # cycle 4 reads the 1 back at cycle 5.
    "two_arms": {
        "rules": """
    @ac.rule
    def either() -> None:
        if flag == 1:
            memory.write(0, one)
            ac.log("info", "then", one)
        else:
            memory.write(1, two)
            ac.log("info", "else", two)

    @ac.rule
    def flip() -> None:
        if cycle == 2:
            flag = 1
"""
        + READBACK.replace("ADDRESS", "0"),
        "cycles": 6,
        "logged": {
            0: ["else 2"],
            1: ["else 2"],
            2: ["else 2"],
            3: ["seen 0", "then 1"],
            4: ["seen 0", "then 1"],
            5: ["seen 1", "then 1"],
        },
    },
    # The request of cycle 0 meets the first write to its address: old data.
    "request_and_write": {
        "rules": """
    @ac.rule
    def read_write() -> None:
        memory.request(1)
        memory.write(1, 2)
"""
        + LOOK_EACH_CYCLE,
        "cycles": 4,
        "logged": {1: ["seen 0"], 2: ["seen 2"], 3: ["seen 2"]},
    },
    # A response lives for two idle edges: none before the request, and
    # none from the cycle after the second idle edge.
    "response_lifetime": {
        "rules": """
    @ac.rule
    def once() -> None:
        if cycle == 1:
            memory.request(0)
"""
        + LOOK_EACH_CYCLE,
        "cycles": 6,
        "logged": {2: ["seen 0"], 3: ["seen 0"]},
    },
    # The reader of the response snapshot claims no request port.
    "result_read": {
        "rules": """
    @ac.rule
    def ask() -> None:
        memory.request(0)
"""
        + """
    @ac.rule
    def look() -> None:
        if cycle >= 2:
            value = memory.result()
            ac.log("info", "seen", value)
""",
        "cycles": 4,
        "logged": {2: ["seen 0"], 3: ["seen 0"]},
    },
    # A literal address of more than one bit names that address: 5 goes into
    # address 3 at cycle 0, and every request from cycle 1 reads it.
    "literal_address": {
        "rules": """
    @ac.rule
    def fill() -> None:
        if cycle == 0:
            memory.write(3, 5)

    @ac.rule
    def ask() -> None:
        if cycle >= 1:
            memory.request(3)
"""
        + LOOK_EACH_CYCLE,
        "cycles": 6,
        "logged": {2: ["seen 5"], 3: ["seen 5"], 4: ["seen 5"], 5: ["seen 5"]},
    },
    # Two Store instances write their own memories.
    "own_memory": {
        "rules": """
    @ac.rule
    def mine() -> None:
        memory.write(0, 1)
""",
        "instances": "    a = Store()\n    b = Store()\n",
        "cycles": 4,
        "logged": {},
    },
}


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), env.get("PYTHONPATH", "")]
    )
    return env


def _cli(*arguments: str, timeout: int = 600):
    return subprocess.run(
        [sys.executable, "-m", "pycircuit.cli", *arguments],
        env=_environment(),
        text=True,
        capture_output=True,
        check=False,
        timeout=timeout,
    )


def _toolchain() -> Path:
    configured = os.environ.get("PYC_TOOLCHAIN_ROOT")
    assert configured, "set PYC_TOOLCHAIN_ROOT to this candidate's installed toolchain"
    prefix = Path(configured).resolve()
    assert (prefix / "share/pycircuit/cmake/pycircuitConfig.cmake").is_file()
    return prefix


def _run(tmp_path: Path, case: dict, cycles: int):
    example = tmp_path / "example"
    example.mkdir()
    (example / "store.py").write_text(STORE.replace("RULES", case["rules"]))
    if "writer.py" in case.get("sources", ""):
        (example / "writer.py").write_text(WRITER)
    (example / "bench.py").write_text(
        BENCH.replace("IMPORT", case.get("imports", "")).replace(
            "INSTANCES", case.get("instances", ONE_STORE)
        )
    )
    (example / "CMakeLists.txt").write_text(
        CMAKE.replace("FILES", case.get("sources", "store.py bench.py")).replace(
            "TICKS", str(cycles)
        )
    )
    return _cli(
        "run",
        str(example),
        "--target",
        "flow",
        "--cycles",
        str(cycles),
        "--build-dir",
        str(tmp_path / "flow"),
        "--toolchain",
        str(_toolchain()),
        "--timeout",
        "600",
        "--ir",
        "structured",
    )


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_memory_port_used_twice_in_one_step_is_refused(tmp_path: Path, name: str):
    case = REFUSED[name]
    result = _run(tmp_path, case, 4)
    text = result.stdout + result.stderr
    assert result.returncode != 0, text
    lines = [line for line in text.splitlines() if "error:" in line]
    assert len(lines) == 1, text
    for said in case["says"]:
        assert said in lines[0], lines[0]
    # Uses of two places of the Rule bodies: two places in the diagnostic.
    places = set(re.findall(r'loc\("[^"]*":\d+:\d+\)', lines[0]))
    assert len(places) == (2 if case["apart"] else 1), lines[0]


@pytest.mark.parametrize("name", sorted(LINKED))
def test_memory_port_uses_apart_link_and_run(tmp_path: Path, name: str):
    case = LINKED[name]
    cycles = case["cycles"]
    result = _run(tmp_path, case, cycles)
    assert result.returncode == 0, result.stdout + result.stderr
    records = [
        json.loads(line) for line in result.stdout.splitlines() if line[:1] == "{"
    ]
    assert records[-1]["status"] == "TERMINATED" and records[-1]["error"] is None
    logged = {}
    for row in records:
        if row.get("kind") != "log":
            continue
        logged.setdefault(int(row["commit_epoch"]) - 1, []).append(
            f'{row["spec"]["event"]} {row["values"][0]["value"]}'
        )
    logged = {cycle: sorted(values) for cycle, values in logged.items()}
    assert logged == case["logged"], logged
