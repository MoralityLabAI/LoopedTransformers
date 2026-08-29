import json

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_8 import solve_kukurasu


def test_kukurasu_satisfies_weighted_rows_and_columns() -> None:
    question = """row_sums = [4, 2, 6, 4, 5]
col_sums = [3, 5, 3, 5, 5]"""
    grid = json.loads(solve_kukurasu(question))
    assert [sum(col + 1 for col, cell in enumerate(row) if cell == "1") for row in grid] == [4, 2, 6, 4, 5]
    assert [sum(row + 1 for row in range(5) if grid[row][col] == "1") for col in range(5)] == [3, 5, 3, 5, 5]
    assert all(cell in ("1", "X") for row in grid for cell in row)
