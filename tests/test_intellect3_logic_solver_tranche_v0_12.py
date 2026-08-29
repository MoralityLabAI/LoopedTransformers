import json

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_12 import solve_numbrix


def test_numbrix_solves_non_serpentine_clue_path() -> None:
    question = """2. Input:
+---+---+---+
| 1 | X | 3 |
+---+---+---+
| X | 9 | X |
+---+---+---+
| 7 | X | 5 |
+---+---+---+"""
    grid = json.loads(solve_numbrix(question))
    positions = {value: (row, col) for row, values in enumerate(grid) for col, value in enumerate(values)}
    assert sorted(positions) == list(range(1, 10))
    assert all(sum(abs(a - b) for a, b in zip(positions[value], positions[value + 1])) == 1 for value in range(1, 9))
    assert grid[0][0] == 1 and grid[0][2] == 3 and grid[1][1] == 9
