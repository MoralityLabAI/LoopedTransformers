from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import SolverError
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_4 import solve_math_path


def _answer_value(response: str) -> bool:
    equation = response[2:-2].replace("=", "==")
    return bool(eval(equation))


def test_math_path_finds_expression_tree_witness() -> None:
    response = solve_math_path("Restore this operation expression: (? + ?) * ? = 12")
    assert response.startswith("[[") and response.endswith("]]" )
    assert _answer_value(response)


def test_math_path_preserves_fixed_digits_and_operator_order() -> None:
    response = solve_math_path("The hidden expression is (? - 1) % 2 = 0. Restore it.")
    assert _answer_value(response)
    body = response[2:-2]
    assert [x for x in body if x in "+-*/%"] == ["-", "%"]
    digits = [x for x in body.split("=")[0] if x.isdigit()]
    assert digits[1:] == ["1", "2"]


def test_math_path_rejects_unsatisfiable_target() -> None:
    try:
        solve_math_path("Operation expression ? + ? = 100")
    except SolverError:
        return
    raise AssertionError("expected an unsatisfiable expression to raise SolverError")
