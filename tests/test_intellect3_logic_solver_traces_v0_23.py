import os
from pathlib import Path
import subprocess
import sys

import research_gym.benchmarks.intellect3_logic_solver_tranche_v0_23 as solver
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_23 import (
    arc_candidate_catalog,
    synthesize_arc,
    synthesize_arc_with_trace,
)


ROOT = Path(__file__).resolve().parents[1]
FLIP_PAIRS = [
    ([[1, 2, 3]], [[3, 2, 1]]),
    ([[4, 0, 5]], [[5, 0, 4]]),
]
COLOR_MAP_PAIRS = [
    (
        [[1, 2, 2], [1, 1, 2]],
        [[3, 4, 4], [3, 3, 4]],
    )
]


def test_traced_synthesis_is_non_breaking_for_direct_program() -> None:
    traced_program, trace = synthesize_arc_with_trace(FLIP_PAIRS)
    old_program = synthesize_arc(FLIP_PAIRS)
    transfer = [[6, 7, 8]]
    assert traced_program(transfer) == old_program(transfer) == [[8, 7, 6]]
    assert trace.program_id == trace.base_program_id
    assert not trace.used_color_map
    assert trace.demonstrations_exact
    assert trace.candidate_rank >= 0


def test_traced_synthesis_extends_id_for_learned_color_map() -> None:
    program, trace = synthesize_arc_with_trace(COLOR_MAP_PAIRS)
    source, target = COLOR_MAP_PAIRS[0]
    assert program(source) == target
    assert trace.used_color_map
    assert trace.program_id.startswith(trace.base_program_id + "|")
    assert "color_map@" in trace.program_id
    assert trace.demonstrations_exact


def test_candidate_catalog_ids_are_unique_and_descriptive() -> None:
    catalog = arc_candidate_catalog(COLOR_MAP_PAIRS[0])
    ids = [entry.program_id for entry in catalog]
    assert len(ids) == len(set(ids))
    assert all(entry.source_function for entry in catalog)
    assert all(entry.program_id.startswith("arc.v023/") for entry in catalog)
    assert any(entry.learned_from_demonstrations for entry in catalog)
    assert any(entry.preserve_colors for entry in catalog)


def test_program_ids_are_deterministic_across_processes() -> None:
    code = """
import dataclasses
import json
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_23 import arc_candidate_catalog, synthesize_arc_with_trace
pairs=[([[1,2,2],[1,1,2]],[[3,4,4],[3,3,4]])]
_, trace=synthesize_arc_with_trace(pairs)
catalog=arc_candidate_catalog(pairs[0])
print(json.dumps({'trace':dataclasses.asdict(trace),'catalog':[dataclasses.asdict(entry) for entry in catalog]},sort_keys=True,separators=(',',':')))
"""
    outputs = []
    for hash_seed in ("1", "999"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = hash_seed
        outputs.append(
            subprocess.check_output(
                [sys.executable, "-c", code],
                cwd=ROOT,
                env=environment,
                text=True,
            ).strip()
        )
    assert outputs[0] == outputs[1]


def test_tracing_never_loads_official_rows() -> None:
    original = solver.load_official_rows

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("trace API attempted official dataset access")

    solver.load_official_rows = forbidden
    try:
        program, trace = solver.synthesize_arc_with_trace(FLIP_PAIRS)
        assert program([[6, 7, 8]]) == [[8, 7, 6]]
        assert trace.demonstrations_exact
    finally:
        solver.load_official_rows = original
