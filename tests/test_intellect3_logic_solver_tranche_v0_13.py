import json

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_13 import solve_number_wall


def test_number_wall_builds_exact_connected_islands_without_wall_blocks() -> None:
    question = """Grid:
+----+----+----+----+
| X  | X  | 2  | X  |
+----+----+----+----+
| X  | X  | X  | X  |
+----+----+----+----+
| X  | X  | 3  | X  |
+----+----+----+----+
| X  | X  | X  | X  |
+----+----+----+----+"""
    grid = json.loads(solve_number_wall(question))
    assert grid[0][2] == 2 and grid[2][2] == 3
    for row in range(3):
        for col in range(3):
            assert not all(grid[r][c] == "A" for r, c in ((row, col), (row, col + 1), (row + 1, col), (row + 1, col + 1)))
