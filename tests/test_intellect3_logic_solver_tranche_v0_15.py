import ast
from collections import Counter

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_15 import solve_norinori


def test_norinori_covers_shadows_and_two_cells_per_region() -> None:
    question = """## Grid:
A  A  A  A  A
A  A  B  B  B
C  X  B  B  B
C  B  D  D  D
C  X  D  D  D
"""
    grid = [list("AAAAA"), list("AABBB"), list("CXBBB"), list("CBDDD"), list("CXDDD")]
    dominoes = ast.literal_eval(solve_norinori(question))
    covered = {(row - 1, col - 1) for domino in dominoes for row, col in domino}
    assert {(2, 1), (4, 1)} <= covered
    counts = Counter(grid[row][col] for row, col in covered if grid[row][col] != "X")
    assert counts == {"A": 2, "B": 2, "C": 2, "D": 2}
