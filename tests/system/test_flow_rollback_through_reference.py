"""A Rule that fails restores the transfers it staged on any instance, not only its own subtree.

Worker holds Target through a Module-typed formal, directly or through
Holder, and its Rule stages two pushes into Target's queue before it fails
on its own empty queue. Nothing may land in Target: the earlier Rule that
drains Target keeps its pop, the failing Rule's pushes are undone, and
once Worker's queue has an element the Rule fires and both pushes commit.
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
CYCLES = 8

TARGET = '''import pycircuit as ac


@ac.module
def Target():
    q = ac.queue[ac.u8](depth=2, latency=1)

    @ac.method
    def enqueue(value: ac.u8) -> None:
        q.push(value)

    @ac.method
    def take() -> ac.u8:
        return q.pop()
'''
HOLDER = '''import pycircuit as ac
from example_rollback.target import Target


@ac.module
def Holder(target: Target):
    @ac.method
    def relay(value: ac.u8) -> None:
        target.enqueue(value)
'''
WORKER = '''import pycircuit as ac
from example_rollback.target import Target
from example_rollback.holder import Holder


@ac.module
def Worker(FORMALS):
    local = ac.queue[ac.u8](depth=1, latency=1)

    @ac.method
    def feed(value: ac.u8) -> None:
        local.push(value)

    @ac.rule
    def transfer() -> None:
FIRST
SECOND
        x = local.pop()
        ac.log("info", "moved", x)
'''
BENCH = '''import pycircuit as ac
from example_rollback.target import Target
from example_rollback.holder import Holder
from example_rollback.worker import Worker


@ac.system
def RollbackSystem():
    target = Target()
    holder = Holder(target)
    worker = Worker(ACTUALS)
    cycle: ac.u3 = 0

    @ac.rule
    def produce() -> None:
        if cycle == 3:
            worker.feed(7)

    @ac.rule
    def drain() -> None:
        value = target.take()
        ac.log("info", "drained", value)

    @ac.rule
    def tick() -> None:
        cycle = cycle + 1
'''
CMAKE = '''cmake_minimum_required(VERSION 3.25)
project(PycircuitRollback LANGUAGES CXX)

find_package(pycircuit CONFIG REQUIRED COMPONENTS Runtime)
include("${PYCIRCUIT_CMAKE_DIR}/PycircuitExamples.cmake")

pycircuit_add_example(rollback
  PACKAGE example_rollback
  TOP example_rollback.bench.RollbackSystem
  ENTRY_SOURCE bench
  SOURCES target.py holder.py worker.py bench.py
  CYCLES 8)
'''

# Cycles 1 to 3: the Rule fails and Target stays empty. Cycle 4: the Rule
# fires with 7 from the local queue and Target receives 5 and 6. Cycles 5
# and 6: the drain keeps its pop while the Rule, failing again on its empty
# queue, has its pushes undone each time.
EXPECTED = {4: ["moved 7"], 5: ["drained 5"], 6: ["drained 6"]}
CASES = {
    # Target reached directly and again through Holder: the same queue.
    "direct": dict(
        formals="target: Target, holder: Holder", actuals="target, holder",
        first="        target.enqueue(5)", second="        holder.relay(6)",
    ),
    # Target reached only through Holder: a two-level Method call.
    "holder": dict(
        formals="holder: Holder", actuals="holder",
        first="        holder.relay(5)", second="        holder.relay(6)",
    ),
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


@pytest.mark.parametrize("name", sorted(CASES))
def test_failed_rule_restores_transfers_through_references(tmp_path: Path, name: str):
    case = CASES[name]
    example = tmp_path / name
    example.mkdir()
    (example / "target.py").write_text(TARGET)
    (example / "holder.py").write_text(HOLDER)
    (example / "worker.py").write_text(
        WORKER.replace("FORMALS", case["formals"])
        .replace("FIRST", case["first"])
        .replace("SECOND", case["second"])
    )
    (example / "bench.py").write_text(BENCH.replace("ACTUALS", case["actuals"]))
    (example / "CMakeLists.txt").write_text(CMAKE)
    result = _cli(
        "run",
        str(example),
        "--target",
        "flow",
        "--cycles",
        str(CYCLES),
        "--build-dir",
        str(tmp_path / "flow"),
        "--toolchain",
        str(_toolchain()),
        "--timeout",
        "600",
        "--ir",
        "structured",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = [json.loads(line) for line in result.stdout.splitlines() if line[:1] == "{"]
    assert records[-1]["status"] == "TERMINATED" and records[-1]["error"] is None
    logged = {}
    for row in records:
        if row.get("kind") != "log":
            continue
        logged.setdefault(int(row["commit_epoch"]) - 1, []).append(
            f'{row["spec"]["event"]} {row["values"][0]["value"]}'
        )
    assert logged == EXPECTED, logged
