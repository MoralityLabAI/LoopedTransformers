from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_21 import (
    UnderdeterminedObjectProperties,
    _solve_object_properties,
    solve_object_properties,
)


def _question(initial: str, special: str, transformations: str, query: str) -> str:
    return (
        "I had a collection of 2 weird items that went through a few changes. Initially, I had "
        + initial + ".The " + special + " of the items was respectively as follows: "
        "the first one was from French, the next one was from German."
        + transformations + " In my current collection, how many items have the following attributes: either "
        + query + '? If the exact number cannot be computed, the answer must be "unknown".'
    )


def test_object_properties_tracks_visible_mutation_and_union() -> None:
    question = _question(
        "a small red made of wood smelled like rose pen, a large blue made of steel smelled like coffee ball",
        "origin",
        "Then, for any item made of steel in my new collection, my aunt changed their color to red and changed their smell to rose. ",
        "color is red or size is medium",
    )
    assert _solve_object_properties(question) == 2
    assert solve_object_properties(question) == r"\boxed{2}"


def test_object_properties_tracks_duplication_and_loss() -> None:
    question = _question(
        "a small red made of wood smelled like rose pen, a large blue made of steel smelled like coffee ball",
        "origin",
        "Then, for every item with rose smell, I decided to add a twin item but with blue color instead. "
        "Then, I lost all of the large items in my collection. ",
        "color is blue",
    )
    assert _solve_object_properties(question) == 1


def test_object_properties_rejects_queried_hidden_trade_property() -> None:
    question = _question(
        "a small red made of wood smelled like rose pen, a large blue made of steel smelled like coffee ball",
        "origin",
        "Then, my neighbor traded me all items of French origin for the same number of items with medium size and gold material. ",
        "color is blue",
    )
    try:
        _solve_object_properties(question)
    except UnderdeterminedObjectProperties:
        pass
    else:
        raise AssertionError("hidden replacement color must not be guessed")


def test_object_properties_counts_trade_when_visible_property_dominates_union() -> None:
    question = _question(
        "a small red made of wood smelled like rose pen, a large blue made of steel smelled like coffee ball",
        "origin",
        "Then, my neighbor traded me all items of French origin for the same number of items with medium size and gold material. ",
        "material is gold",
    )
    assert _solve_object_properties(question) == 1
