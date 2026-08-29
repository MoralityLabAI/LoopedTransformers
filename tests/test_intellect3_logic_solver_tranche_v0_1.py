import re

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    ObjectCategoryLexicon,
    solve_boolean_expressions,
    solve_dyck_completion,
    solve_dyck_errors,
    solve_mathador,
    solve_object_counting,
    solve_word_sorting,
)


def test_boolean_interpreter_handles_facts_arithmetic_and_negation() -> None:
    question = """Evaluate:
A. not (False)
B. ((2 * 3) is equal to (7 - 1)) and (The capital of India is Mumbai.)
C. not (Humans have three lungs.)
Which options are true?
"""
    assert solve_boolean_expressions(question) == r"\boxed{A,C}"


def test_boolean_interpreter_short_circuits_unsafe_branch() -> None:
    question = "A. (True) or ((1 / 0) is equal to 4)\nB. (False) and ((1 / 0) is equal to 4)"
    assert solve_boolean_expressions(question) == r"\boxed{A}"


def test_dyck_heads_complete_and_locate_first_error() -> None:
    assert solve_dyck_completion("Complete:\n[<{\n\nExample:\n([])") == "[<{}>]"
    assert solve_dyck_errors("Bracket sequence: <[}>\n") == "3"
    assert solve_dyck_errors("Bracket sequence: <[]>\n") == "-1"
    assert solve_dyck_errors("Bracket sequence: <[[\n") == "4"


def test_mathador_uses_every_number_in_an_exact_expression() -> None:
    question = (
        "Given the numbers [5, 5, 6, 7, 9], apply the arithmetic operations "
        "['+', '-', '*', '/'] in a way that the outcome is 20."
    )
    response = solve_mathador(question)
    expression = response.replace("```python", "").replace("```", "").strip()
    assert abs(eval(expression) - 20) < 1e-10
    assert sorted(int(value) for value in re.findall(r"\d+", expression)) == [5, 5, 6, 7, 9]

    alternate = "Try to make 20 by performing arithmetic operations ['+', '-', '*', '/'] on the numbers [2, 4, 7, 9]."
    assert "```python" in solve_mathador(alternate)


def test_object_counter_uses_fitted_categories_and_first_person_only() -> None:
    lexicon = ObjectCategoryLexicon({"hats": "clothes", "chairs": "furniture", "苹果": "fruit"})
    english = (
        "My aunt has 99 hats. I have 4 hats. I also have 3 chairs. "
        "How many clothing items do I have in total?"
    )
    chinese = "我的阿姨有99个苹果。我有4个苹果。我总共有多少个水果？"
    assert solve_object_counting(english, lexicon) == r"\boxed{4}"
    assert solve_object_counting(chinese, lexicon) == r"\boxed{4}"


def test_modified_alphabet_sort_in_both_directions() -> None:
    increasing = (
        "Sort the following words according to the new alphabet order: increasing. "
        "The new alphabet has letters t and k at the beginning, followed by the remaining letters "
        "in their usual order. Words: apple,tree,kite. Present your answer in: \\boxed{}."
    )
    decreasing = "Reorder these words in decreasing based on a new alphabet arrangement where t and k come first: apple,tree,kite."
    appearing = "With a modified alphabet sequence where t,k and a appear first, please sort the following words in increasing: apple,tree,kite."
    assert solve_word_sorting(increasing) == r"\boxed{tree,kite,apple}"
    assert solve_word_sorting(decreasing) == r"\boxed{apple,kite,tree}"
    assert solve_word_sorting(appearing) == r"\boxed{tree,kite,apple}"
