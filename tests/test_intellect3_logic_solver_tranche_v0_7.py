import re

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_7 import solve_futoshiki


def test_futoshiki_solves_visible_latin_inequality_constraints() -> None:
    question = """This is a 4x4 Futoshiki puzzle.
Current puzzle:
X X X 2
X X X X
X X X X
1 X X X

Inequality constraints:
(1,2) < (1,3)
(1,3) > (2,3)
Please solve it."""
    response = solve_futoshiki(question)
    rows = [[int(value) for value in row.split()] for row in re.findall(r"\[\[(.*?)\]\]", response)[0].split(",")]
    required = {1, 2, 3, 4}
    assert all(set(row) == required for row in rows)
    assert all({rows[row][col] for row in range(4)} == required for col in range(4))
    assert rows[0][3] == 2 and rows[3][0] == 1
    assert rows[0][1] < rows[0][2] and rows[0][2] > rows[1][2]
