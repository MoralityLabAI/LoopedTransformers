import ast

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_9 import solve_minesweeper


def test_minesweeper_reproduces_iterative_local_closure() -> None:
    question = """2. Input:
1  X  2
0  1  X
0  0  1
3. Task:"""
    mines = set(ast.literal_eval(solve_minesweeper(question)))
    assert mines == {(0, 1), (1, 2)}


def test_minesweeper_uses_zero_indexed_coordinates() -> None:
    question = """2. Input:
X  3
X  X
3. Task:"""
    mines = ast.literal_eval(solve_minesweeper(question))
    assert mines == [(0, 0), (1, 0), (1, 1)]
