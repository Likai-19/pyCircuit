"""The high-level flow target executes closed systems like the sampled ones.

One flow step is one clock cycle over two-state values. Its observations are
compared with the hardware C++ target, whose two sampling epochs per cycle
carry the same pre-commit state.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.system
ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/struct_transform"
CYCLES = 72

DIVIDER = """import pycircuit as ac


@ac.module
def Divider(  # noqa: N802 - hardware module definition
    value: ac.u8, by: ac.u8
) -> ac.u8:
    return value // by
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


def _run(
    target: str, source: Path, build: Path, cycles: int = CYCLES, *, ir: str | None = None
):
    result = _cli(
        "run",
        str(source),
        "--target",
        target,
        "--cycles",
        str(cycles),
        "--build-dir",
        str(build),
        "--toolchain",
        str(_toolchain()),
        "--timeout",
        "600",
        *(("--ir", ir) if ir else ()),
    )
    records = [
        json.loads(line) for line in result.stdout.splitlines() if line[:1] == "{"
    ]
    return result, records


def _observations(records):
    """Observation identities keyed by the epoch that committed them."""
    batches = {}
    for row in records:
        if not isinstance(row, dict) or row.get("kind") == "result":
            continue
        identity = tuple(
            json.dumps(row[field], sort_keys=True)
            for field in ("kind", "instance", "registration", "site", "spec", "values")
        )
        batches.setdefault(int(row["commit_epoch"]), []).append(identity)
    for batch in batches.values():
        batch.sort()
    return batches


def test_flow_observations_match_both_sampling_epochs_of_hardware(tmp_path: Path):
    flow, flow_records = _run("flow", EXAMPLE, tmp_path / "flow")
    assert flow.returncode == 0, flow.stderr
    hardware, hardware_records = _run("cpp", EXAMPLE, tmp_path / "cpp")
    assert hardware.returncode == 0, hardware.stderr
    flow_result, hardware_result = flow_records[-1], hardware_records[-1]
    assert flow_result["status"] == hardware_result["status"] == "TERMINATED"
    assert flow_result["error"] is None and hardware_result["error"] is None
    # One flow step is one clock cycle; the hardware target samples twice.
    assert flow_result["epoch_time"] == str(CYCLES)
    assert hardware_result["epoch_time"] == str(2 * CYCLES)

    flow_batches = _observations(flow_records)
    hardware_batches = _observations(hardware_records)
    assert len(flow_batches) == CYCLES
    for cycle, batch in flow_batches.items():
        for epoch in (2 * cycle - 1, 2 * cycle):
            assert hardware_batches[epoch] == batch, (cycle, epoch)

    receipt = json.loads((tmp_path / "flow/run-execution.json").read_text())
    assert receipt["status"] == "success"
    assert receipt["backend"] == "flow"
    assert receipt["sampling_epochs"] == CYCLES


def test_flow_source_check_fails_like_hardware(tmp_path: Path):
    example = tmp_path / "struct_transform"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns(".pycircuit_out"))
    dut = example / "struct_transform.py"
    text = dut.read_text()
    assert "word=state.word + op_wide + 1," in text
    dut.write_text(
        text.replace("word=state.word + op_wide + 1,", "word=state.word + op_wide + 2,")
    )
    failures = []
    for target in ("flow", "cpp"):
        result, records = _run(target, example, tmp_path / target)
        assert result.returncode != 0
        # A failed cycle commits nothing and is not counted.
        assert records[-1]["status"] == "FAILED"
        assert records[-1]["epoch_time"] == "0"
        failures.append(records[-1]["error"])
    assert failures[0] == failures[1]
    assert failures[0]["code"] == "source_check_failed"
    assert failures[0]["message"] == "struct_transform: word"


def test_structured_flow_publishes_compact_ir_and_preserves_checks(tmp_path: Path):
    example = tmp_path / "struct_transform"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns(".pycircuit_out"))
    dut = example / "struct_transform.py"
    source = dut.read_text()
    correct = "word=state.word + op_wide + 1,"
    assert correct in source
    dut.write_text(source.replace(correct, "word=state.word + op_wide + 2,"))

    build = tmp_path / "structured-flow"
    result, records = _run("flow", example, build, 12, ir="structured")
    assert result.returncode != 0
    assert records, result.stdout + result.stderr
    assert records[-1]["status"] == "FAILED"
    assert records[-1]["epoch_time"] == "0"
    error = records[-1]["error"]
    assert error["code"] == "source_check_failed"
    assert error["message"] == "struct_transform: word"
    assert error["check_id"]["check"]["site"]["ast_path"]
    assert error["source"] is None

    units = list((build / "units").rglob("*.sac"))
    assert any(unit.name.endswith(".interface.sac") for unit in units)
    assert any(not unit.name.endswith(".interface.sac") for unit in units)
    provenance = re.compile(r"\b(?:location|origin)\s*=|\bloc\(")
    artifacts = [*units, build / "structured/design.gfir.mlir"]
    texts = {artifact: artifact.read_text() for artifact in artifacts}
    assert any("#ac.static_expr" in text for text in texts.values())
    for artifact, text in texts.items():
        assert not provenance.search(text), artifact


def test_flow_reports_the_first_of_simultaneous_failures_like_hardware(
    tmp_path: Path,
):
    # Past its own eight cycles this bench fails three checks in one cycle.
    cycles = 10
    failures = []
    for target in ("flow", "cpp"):
        result, records = _run(
            target, ROOT / "examples/functional_float", tmp_path / target, cycles
        )
        assert result.returncode != 0
        # The ninth cycle commits nothing: flow counts 8, hardware 16 epochs.
        assert records[-1]["status"] == "FAILED"
        failures.append(records[-1])
    assert failures[0]["epoch_time"] == "8"
    assert failures[1]["epoch_time"] == "16"
    assert failures[0]["error"] == failures[1]["error"]
    # Every field sits in its own place: the check's message, location and id.
    assert failures[0]["error"]["message"] == "word commit value"
    assert failures[0]["error"]["instance"] == "root"
    assert failures[0]["error"]["source"]["path"] == "tracked_bit_bench.py"
    assert failures[0]["error"]["check_id"]["check"]["site"]["ast_path"]


def test_flow_settles_a_method_call_that_reads_and_updates_one_callee(
    tmp_path: Path,
):
    # One Rule reads a child's committed state and feeds that same child's
    # inputs twice in a row: first = count + 1, second = count + 2.
    example = ROOT / "examples/sibling_aliases"
    cycles = 12
    flow, flow_records = _run("flow", example, tmp_path / "flow", cycles)
    assert flow.returncode == 0, flow.stderr
    hardware, hardware_records = _run("cpp", example, tmp_path / "cpp", cycles)
    assert hardware.returncode == 0, hardware.stderr
    assert (
        flow_records[-1]["status"] == hardware_records[-1]["status"] == ("TERMINATED")
    )

    flow_batches = _observations(flow_records)
    assert len(flow_batches) == cycles
    hardware_batches = _observations(hardware_records)
    for cycle, batch in flow_batches.items():
        for epoch in (2 * cycle - 1, 2 * cycle):
            assert hardware_batches[epoch] == batch, (cycle, epoch)


def test_flow_queue_pipeline_preserves_backpressure_and_commit(tmp_path: Path):
    flow, records = _run(
        "flow", ROOT / "examples/queue_rule_pipeline", tmp_path / "flow", 12
    )
    assert flow.returncode == 0, flow.stdout + flow.stderr
    result = records[-1]
    assert result["kind"] == "result"
    assert result["status"] == "TERMINATED"
    assert result["epoch_time"] == "12"
    assert result["error"] is None

    def logged(event):
        return [
            (
                int(row["evaluation_epoch"]),
                tuple(int(value["value"]) for value in row["values"]),
            )
            for row in records
            if row["kind"] == "log" and row["spec"]["event"] == event
        ]

    assert logged("queue received") == [
        (6, (6, 0, 12)),
        (7, (7, 1, 25)),
        (8, (8, 2, 39)),
        (9, (9, 3, 54)),
    ]
    # sent, received, total, transferred at the start of each cycle.
    committed = [
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (2, 0, 12, 1),
        (2, 0, 12, 1),
        (2, 0, 12, 1),
        (2, 0, 12, 1),
        (2, 0, 12, 1),
        (3, 1, 25, 2),
        (4, 2, 39, 3),
        (4, 3, 54, 4),
        (4, 4, 54, 4),
        (4, 4, 54, 4),
    ]
    assert logged("queue committed") == [
        (cycle, (cycle, *state)) for cycle, state in enumerate(committed)
    ]
    assert logged("queue progress") == [
        (cycle, (state[-1],)) for cycle, state in enumerate(committed)
    ]


def test_flow_rejects_a_runtime_divisor_before_publication(tmp_path: Path):
    source = tmp_path / "divider"
    source.mkdir()
    (source / "divider.py").write_text(DIVIDER, encoding="utf-8")
    unit = tmp_path / "unit"
    compiled = _cli(
        "compile",
        "-c",
        str(source / "divider.py"),
        "--source-root",
        str(source),
        "--package-prefix",
        "checks",
        "-o",
        str(unit),
    )
    assert compiled.returncode == 0, compiled.stderr
    anchor = tmp_path / "anchor"
    linked = _cli(
        "link",
        str(unit),
        "--top",
        "checks.divider.Divider",
        "--target",
        "anchor",
        "-o",
        str(anchor),
    )
    assert linked.returncode == 0, linked.stderr
    output = tmp_path / "flow"
    emitted = _cli("emit", str(anchor), "--target", "flow", "-o", str(output))
    assert emitted.returncode != 0
    assert not output.exists()
    assert "divides only by a known nonzero literal" in emitted.stderr
