from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_17 import solve_space_reasoning_tree


def test_space_reasoning_tree_subtracts_target_siblings_from_grandchildren() -> None:
    question = (
        "A tree. oak has 5 grandchildren: apple, pear, cup, mug, lamp. "
        "branch has 2 children: apple, pear. "
        "What is the cousin of the apple?"
    )
    assert solve_space_reasoning_tree(question) == r"\boxed{cup, lamp, mug}"
