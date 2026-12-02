"""Same-edge pop credit of the structured flow follows a chain of downstream_pop queues.

The root evaluates a step in passes. A push that a later pop of the same
pass makes room for is admitted in the next pass, so a chain of full
queues whose last stage drains empties one stage per Rule in that one
tick, across Module instances. A pop that does not survive its Rule
grants nothing, and local_occupancy queues keep their full-queue
admission.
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
CYCLES = 7

CHAIN = '''import pycircuit as ac


@ac.module
def Chain():
    q0 = ac.queue[ac.u8](depth=1, latency=1, ready_policy="POLICY")
    q1 = ac.queue[ac.u8](depth=1, latency=1, ready_policy="POLICY")
    q2 = ac.queue[ac.u8](depth=1, latency=1, ready_policy="POLICY")
EXTRA_STATE
    @ac.method
    def fill0(value: ac.u8) -> None:
        q0.push(value)

    @ac.method
    def fill1(value: ac.u8) -> None:
        q1.push(value)

    @ac.method
    def fill2(value: ac.u8) -> None:
        q2.push(value)
EXTRA_METHODS
    @ac.rule
    def r0() -> None:
        x = q0.pop()
        q1.push(x)
        ac.log("info", "r0", x)

    @ac.rule
    def r1() -> None:
        x = q1.pop()
        q2.push(x)
        ac.log("info", "r1", x)

    @ac.rule
    def r2() -> None:
LAST_RULE
'''

BENCH = '''import pycircuit as ac
from example_NAME.chain import Chain
EXTRA_IMPORT

@ac.system
def ChainSystem():
INSTANCES
    cycle: ac.u3 = 0

    @ac.rule
    def produce() -> None:
PRODUCE_FILL
EXTRA_PRODUCE
EXTRA_RULES
    @ac.rule
    def tick() -> None:
        cycle = cycle + 1
'''

HOP = '''import pycircuit as ac


@ac.module
def Hop():
    q = ac.queue[ac.u8](depth=1, latency=1, ready_policy="downstream_pop")

    @ac.method
    def fill(value: ac.u8) -> None:
        q.push(value)

    @ac.method
    def take() -> ac.u8:
        return q.pop()

    @ac.method
    def put(value: ac.u8) -> None:
        q.push(value)

    @ac.method
    def drain() -> ac.u8:
        return q.pop()
'''

CHAIN4_RULES = '''
    @ac.rule
    def r0() -> None:
        x = a.take()
        b.put(x)
        ac.log("info", "r0", x)

    @ac.rule
    def r1() -> None:
        x = b.take()
        c.put(x)
        ac.log("info", "r1", x)

    @ac.rule
    def r2() -> None:
        x = c.take()
        d.put(x)
        ac.log("info", "r2", x)

    @ac.rule
    def r3() -> None:
        y = d.drain()
        ac.log("info", "r3", y)
'''

PLAIN_LAST = '''        y = q2.pop()
        ac.log("info", "r2", y)
'''
# The pop lands in a branch that stays closed until cycle 3; the open arm
# fails on an empty queue, so the Rule never survives with its pop staged.
CLOSED_LAST = '''        if drain_enable == 1:
            y = q2.pop()
            ac.log("info", "r2", y)
        else:
            z = extra.pop()
'''
# The Rule stages its pop, then fails on another required transfer.
BLOCKED_LAST = '''        y = q2.pop()
        z = extra.pop()
        ac.log("info", "r2", y)
'''

CASES = {
    # Every Rule fires in the first tick: 111.
    "chain": dict(
        policy="downstream_pop",
        expected={1: ["r0 10", "r1 20", "r2 30"], 2: ["r1 10", "r2 20"], 3: ["r2 10"]},
    ),
    # No pop frees a slot on the same edge: one stage per tick.
    "local_occupancy": dict(
        policy="local_occupancy",
        expected={1: ["r2 30"], 2: ["r1 20"], 3: ["r0 10", "r2 20"], 4: ["r1 10"], 5: ["r2 10"]},
    ),
    # Four instances of one Module, each with a queue named q; the Rules
    # that move the values along live in the bench.
    "instances": dict(
        policy="downstream_pop",
        sources={"hop.py": HOP},
        instances="\n    a = Hop()\n    b = Hop()\n    c = Hop()\n    d = Hop()\n",
        import_extra="from example_instances.hop import Hop\n",
        produce_fill=(
            "        if cycle == 0:\n            a.fill(10)\n            b.fill(20)\n"
            "            c.fill(30)\n            d.fill(40)\n"
        ),
        rules=CHAIN4_RULES,
        expected={
            1: ["r0 10", "r1 20", "r2 30", "r3 40"],
            2: ["r1 10", "r2 20", "r3 30"],
            3: ["r2 10", "r3 20"],
            4: ["r3 10"],
        },
    ),
    "closed_branch": dict(
        policy="downstream_pop",
        last=CLOSED_LAST,
        extra_state="    drain_enable: ac.u1 = 0\n    extra = ac.queue[ac.u8](depth=1, latency=1)\n",
        extra_methods=(
            "    @ac.method\n    def enable() -> None:\n        drain_enable = 1\n"
        ),
        produce_extra="        if cycle == 2:\n            chain.enable()\n",
        expected={
            3: ["r0 10", "r1 20", "r2 30"],
            4: ["r1 10", "r2 20"],
            5: ["r2 10"],
        },
    ),
    "blocked_after_pop": dict(
        policy="downstream_pop",
        last=BLOCKED_LAST,
        extra_state="    extra = ac.queue[ac.u8](depth=1, latency=1)\n",
        extra_methods=(
            "    @ac.method\n    def fill_extra(value: ac.u8) -> None:\n"
            "        extra.push(value)\n"
        ),
        produce_extra="        if cycle == 2:\n            chain.fill_extra(7)\n",
        expected={3: ["r0 10", "r1 20", "r2 30"]},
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


def _replace(text: str, marker: str, replacement: str) -> str:
    assert marker in text, marker
    return text.replace(marker, replacement)


def _example(folder: Path, name: str, case: dict) -> Path:
    folder.mkdir()
    chain = _replace(CHAIN, "POLICY", case["policy"])
    chain = _replace(chain, "EXTRA_STATE\n", case.get("extra_state", ""))
    chain = _replace(chain, "EXTRA_METHODS\n", case.get("extra_methods", ""))
    chain = _replace(chain, "LAST_RULE\n", case.get("last", PLAIN_LAST))
    (folder / "chain.py").write_text(chain)
    bench = _replace(BENCH, "NAME", name)
    bench = _replace(bench, "EXTRA_IMPORT\n", case.get("import_extra", ""))
    bench = _replace(bench, "INSTANCES\n", case.get("instances", "    chain = Chain()\n"))
    bench = _replace(
        bench,
        "PRODUCE_FILL\n",
        case.get(
            "produce_fill",
            "        if cycle == 0:\n            chain.fill0(10)\n"
            "            chain.fill1(20)\n            chain.fill2(30)\n",
        ),
    )
    bench = _replace(bench, "EXTRA_PRODUCE\n", case.get("produce_extra", ""))
    bench = _replace(bench, "EXTRA_RULES\n", case.get("rules", ""))
    (folder / "bench.py").write_text(bench)
    for filename, text in case.get("sources", {}).items():
        (folder / filename).write_text(text)
    # The bench imports the other units, so it compiles after them.
    sources = " ".join(["chain.py", *case.get("sources", {}), "bench.py"])
    (folder / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.25)\n"
        f"project(PycircuitCredit LANGUAGES CXX)\n\n"
        "find_package(pycircuit CONFIG REQUIRED COMPONENTS Runtime)\n"
        'include("${PYCIRCUIT_CMAKE_DIR}/PycircuitExamples.cmake")\n\n'
        f"pycircuit_add_example({name}\n"
        f"  PACKAGE example_{name}\n"
        f"  TOP example_{name}.bench.ChainSystem\n"
        "  ENTRY_SOURCE bench\n"
        f"  SOURCES {sources}\n"
        f"  CYCLES {CYCLES})\n"
    )
    return folder


def _fired(folder: Path, name: str, case: dict, build: Path) -> dict[int, list[str]]:
    result = _cli(
        "run",
        str(_example(folder, name, case)),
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
    assert result.returncode == 0, result.stdout + result.stderr
    records = [json.loads(line) for line in result.stdout.splitlines() if line[:1] == "{"]
    assert records[-1]["status"] == "TERMINATED" and records[-1]["error"] is None
    fired = {}
    for row in records:
        if row.get("kind") != "log":
            continue
        values = " ".join(value["value"] for value in row["values"])
        fired.setdefault(int(row["commit_epoch"]) - 1, []).append(
            f'{row["spec"]["event"]} {values}'
        )
    return fired


@pytest.mark.parametrize("name", sorted(CASES))
def test_same_edge_pop_credit(tmp_path: Path, name: str):
    fired = _fired(tmp_path / name, name, CASES[name], tmp_path / "flow")
    assert fired == CASES[name]["expected"], fired
