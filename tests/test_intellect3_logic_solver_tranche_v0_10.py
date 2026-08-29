import json
import re

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_10 import solve_survo


def test_survo_consumes_candidate_multiset_and_satisfies_sums() -> None:
    question = """Solve this 5*5 matrix puzzle:
[['X', 5, 'X', 5, 27], ['X', 9, 8, 'X', 28], [2, 8, 8, 'X', 25], [2, 2, 8, 'X', 15], [19, 24, 32, 20, 95]]
where X represents empty cells. You have the numbers [8, 7, 9, 3, 5, 6] to place."""
    body = re.search(r"```python\s*(.*?)\s*```", solve_survo(question), re.DOTALL).group(1)
    matrix = json.loads(body)
    assert [sum(row[:-1]) for row in matrix[:-1]] == [row[-1] for row in matrix[:-1]]
    assert [sum(matrix[row][col] for row in range(4)) for col in range(4)] == matrix[-1][:-1]
    filled = [matrix[0][0], matrix[0][2], matrix[1][0], matrix[1][3], matrix[2][3], matrix[3][3]]
    assert sorted(filled) == [3, 5, 6, 7, 8, 9]
