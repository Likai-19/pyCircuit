"""A structured Rule branch that pops a queue in each arm runs from the selected side only.

The conditional-expression form of the same program is refused by the
frontend at the call (tests/compiler/lit/Source/structured-nested-call-purity
covers the SAC); here the public entry refuses it too, and the statement form
runs on the flow target: a tick whose selected side is empty leaves the other
side untouched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.system
ROOT = Path(__file__).resolve().parents[2]
CYCLES = 10

PICKER = '''import pycircuit as ac


@ac.module
def Picker():
    left = ac.queue[ac.u8](depth=2, latency=1)
    right = ac.queue[ac.u8](depth=2, latency=1)
    out = ac.queue[ac.u8](depth=4, latency=1)
    choose_left: ac.u1 = 0

    @ac.method
    def put_left(value: ac.u8) -> None:
        left.push(value)

    @ac.method
    def put_right(value: ac.u8) -> None:
        right.push(value)

    @ac.method
    def set_mode(mode: ac.u1) -> None:
        choose_left = mode

    @ac.method
    def take() -> ac.u8:
        return out.pop()

    @ac.rule
    def pick() -> None:
'''
STATEMENT = '''        if choose_left == 1:
            x = left.pop()
        else:
            x = right.pop()
        out.push(x)
'''
CONDITIONAL = """        x = left.pop() if choose_left == 1 else right.pop()
        out.push(x)
"""
BENCH = """import pycircuit as ac
from example_pick_statement.picker import Picker


@ac.system
def PickerSystem():
    picker = Picker()
    cycle: ac.u4 = 0

    @ac.rule
    def produce() -> None:
        if cycle == 0:
            picker.put_left(10)
            picker.put_right(30)
        if cycle == 1:
            picker.put_left(20)
        if cycle == 3:
            picker.set_mode(1)

    @ac.rule
    def consume() -> None:
        value = picker.take()
        ac.log("info", "picked", cycle, value)

    @ac.rule
    def tick() -> None:
        cycle = cycle + 1
"""
CMAKE = """cmake_minimum_required(VERSION 3.25)
project(PycircuitPickStatement LANGUAGES CXX)

find_package(pycircuit CONFIG REQUIRED COMPONENTS Runtime)
include("${PYCIRCUIT_CMAKE_DIR}/PycircuitExamples.cmake")

pycircuit_add_example(pick_statement
  PACKAGE example_pick_statement
  TOP example_pick_statement.bench.PickerSystem
  ENTRY_SOURCE bench
  SOURCES picker.py bench.py
  CYCLES 10)
"""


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


def _example(folder: Path, body: str) -> Path:
    folder.mkdir()
    (folder / "picker.py").write_text(PICKER + body)
    (folder / "bench.py").write_text(BENCH)
    (folder / "CMakeLists.txt").write_text(CMAKE)
    return folder


def _run(example: Path, build: Path):
    return _cli(
        "run",
        str(example),
        "--target",
        "flow",
        "--cycles",
        str(CYCLES),
        "--build-dir",
        str(build),
        "--toolchain",
        str(_toolchain()),
        "--timeout",
        "600",
        "--ir",
        "structured",
    )


def test_structured_flow_pops_from_the_selected_side_only(tmp_path: Path):
    result = _run(_example(tmp_path / "statement", STATEMENT), tmp_path / "flow")
    assert result.returncode == 0, result.stdout + result.stderr
    records = [json.loads(line) for line in result.stdout.splitlines() if line[:1] == "{"]
    assert records[-1]["status"] == "TERMINATED"
    assert records[-1]["error"] is None
    assert records[-1]["epoch_time"] == str(CYCLES)
    picked = [
        (int(row["values"][0]["value"]), int(row["values"][1]["value"]))
        for row in records
        if row.get("kind") == "log" and row["spec"]["event"] == "picked"
    ]
    # The right side gives its one value at cycle 2. Cycles 2 and 3 select the
    # empty right side and leave 10 and 20 on the left; from cycle 4 the left
    # side gives 10, then 20.
    assert picked == [(2, 30), (5, 10), (6, 20)], records


def test_structured_flow_refuses_a_pop_in_a_conditional_expression(tmp_path: Path):
    result = _run(_example(tmp_path / "conditional", CONDITIONAL), tmp_path / "flow")
    assert result.returncode != 0
    text = result.stdout + result.stderr
    source = PICKER + CONDITIONAL
    # The diagnostic sits on the first pop of the conditional expression.
    call = source.index("left.pop()")
    line = source.count("\n", 0, call) + 1
    column = call - source.rindex("\n", 0, call)
    assert (
        f'loc("picker.py":{line}:{column}): error: Method calls are forbidden '
        "in branch tests and conditional expressions" in text
    ), text
