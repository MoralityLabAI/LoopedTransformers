import ast
import re

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_6 import solve_sudoku


def test_sudoku_solves_and_preserves_givens() -> None:
    question = """This is a standard 9x9 Sudoku:
X73X64519
624195873
51978X642
7653482X1
X3152X768
29X67XX35
3568X7X24
X8XX36157
14795X386
Please complete this Sudoku."""
    response = solve_sudoku(question)
    body = re.search(r"```python\s*(.*?)\s*```", response, re.DOTALL).group(1)
    grid = ast.literal_eval(body)
    required = set(range(1, 10))
    assert all(set(row) == required for row in grid)
    assert all({grid[row][col] for row in range(9)} == required for col in range(9))
    assert grid[0][1:3] == (7, 3)
