import ast

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_5 import (
    _has_perfect_matching, solve_campsite,
)


def test_matching_requires_distinct_trees() -> None:
    assert _has_perfect_matching({(0, 1), (1, 0)}, {(0, 0), (1, 1)})
    assert not _has_perfect_matching({(0, 1), (0, 2)}, {(0, 0), (2, 2)})


def test_campsite_solves_visible_constraints() -> None:
    question = """2. Input:
X  T  X  X  T
X  X  X  X  X
T  X  X  X  T
X  X  X  X  X
X  T  X  X  X

row_constraints = [1, 1, 1, 1, 1]
col_constraints = [0, 1, 2, 0, 2]
4. Example Output Format:
[
    ['T', 'C', 'X', 'X']
]"""
    grid = ast.literal_eval(solve_campsite(question))
    assert [row.count("C") for row in grid] == [1, 1, 1, 1, 1]
    assert [sum(row[col] == "C" for row in grid) for col in range(5)] == [0, 1, 2, 0, 2]
    assert grid[0][1] == "T" and grid[0][4] == "T"
