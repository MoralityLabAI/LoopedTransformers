from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_2 import (
    solve_web_of_lies,
    solve_word_sorting_mistake,
)


def test_web_of_lies_compiles_name_and_location_parity_edges() -> None:
    question = (
        "In this puzzle, each person tells truth or lies. Given information: "
        "Alice is at the park. Bob is at the mall. Carol is at the cafe. "
        "the person at the park tells the truth. "
        "Alice says the person at the mall lies. "
        "the person at the mall says Carol tells the truth. "
        "Please answer: Does Bob tell the truth? Does the person at the cafe tell the truth?"
    )
    assert solve_web_of_lies(question) == "The answer is **no, no**."


def _sorting_prompt(thoughts: str) -> str:
    return "Task: Alphabetize the following words: dog cat\n" + thoughts


def test_word_sorting_trace_accepts_correct_replay() -> None:
    thoughts = (
        'Thought 1:I should start by looking at the first letter of the words in the list. '
        'The first letter: "dog": "d" (4). "cat": "c" (3). '
        'Thought 2: We now have: "cat" < "dog".'
        'I have now sorted all the words. The answer is "cat"<"dog".'
    )
    assert solve_word_sorting_mistake(_sorting_prompt(thoughts)) == r"\boxed{No}"


def test_word_sorting_trace_finds_observation_and_state_errors() -> None:
    bad_observation = (
        'Thought 1:I should start by looking at the first letter of the words in the list. '
        'The first letter: "dog": "g" (7). "cat": "c" (3). '
        'Thought 2: We now have: "cat" < "dog".'
    )
    bad_state = (
        'Thought 1:I should start by looking at the first letter of the words in the list. '
        'The first letter: "dog": "d" (4). "cat": "c" (3). '
        'Thought 2: We now have: "dog" < "cat".'
    )
    assert solve_word_sorting_mistake(_sorting_prompt(bad_observation)) == r"\boxed{1}"
    assert solve_word_sorting_mistake(_sorting_prompt(bad_state)) == r"\boxed{2}"
