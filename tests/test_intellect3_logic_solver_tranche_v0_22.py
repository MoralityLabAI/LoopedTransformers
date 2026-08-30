from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_22 import COLUMNS, _bug_kind, _condition, _query, _statistic

def test_buggy_tables_conditions() -> None:
    assert _condition(3.0, "between", (1.0, 3.0))
    assert _condition(3.0, "!=", 2.0)
    assert not _condition(None, ">", 0.0)

def test_buggy_tables_statistics_match_pandas_contract() -> None:
    assert _statistic([1.0, 2.0, 3.0], "mean") == 2.0
    assert _statistic([1.0, 2.0, 3.0], "variance") == 1.0
    assert _statistic([1.0], "stdev") is None

def test_buggy_tables_response_instructions_do_not_imply_error_corruption() -> None:
    suffix = 'Random values were appended to the end of each row.\nAvoid parsing errors.'
    assert _bug_kind("[date, 1]", suffix) == "add_end_row"
    assert _bug_kind("[date, ERROR]", suffix) == "error"
    assert _bug_kind("[date, 1]", "Each row's values were horizontally rotated.") == "rotate_rows"

def test_buggy_tables_compared_columns_can_precede_statistic() -> None:
    table = "[" + ", ".join(COLUMNS + ["0"] * len(COLUMNS)) + "]."
    question = (
        "A table with 1 rows: " + table + "\n"
        "Work out the absolute difference between columns num_tasks_completed and water_intake_ml "
        "for their stdev values, where the exercise_minutes was <= 56, "
        "the music_listening_minutes was >= 24."
    )
    statistic, first, second, conditions = _query(question)
    assert (statistic, first, second) == ("stdev", "num_tasks_completed", "water_intake_ml")
    assert len(conditions) == 2
