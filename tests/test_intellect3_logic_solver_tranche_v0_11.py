import re

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_11 import solve_calcudoko


def test_calcudoko_solves_latin_grid_and_arithmetic_cages() -> None:
    question = r"""The size of the grid is 3x3.\n((1,1),(1,2)):1-\n((1,3),(2,3)):2-\n((2,1),(3,1)):2-\n((2,2),(3,2),(3,3)):6*"""
    response = solve_calcudoko(question)
    rows = [[int(value) for value in row.split()] for row in re.search(r"\[\[(.*?)\]\]", response).group(1).split(",")]
    required = {1, 2, 3}
    assert all(set(row) == required for row in rows)
    assert all({rows[row][col] for row in range(3)} == required for col in range(3))
    assert abs(rows[0][0] - rows[0][1]) == 1
    assert abs(rows[0][2] - rows[1][2]) == 2
    assert rows[1][1] * rows[2][1] * rows[2][2] == 6
