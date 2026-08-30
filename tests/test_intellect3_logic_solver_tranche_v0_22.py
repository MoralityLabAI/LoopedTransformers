from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_22 import _condition, _statistic

def test_buggy_tables_conditions() -> None:
    assert _condition(3.0, "between", (1.0, 3.0))
    assert _condition(3.0, "!=", 2.0)
    assert not _condition(None, ">", 0.0)

def test_buggy_tables_statistics_match_pandas_contract() -> None:
    assert _statistic([1.0, 2.0, 3.0], "mean") == 2.0
    assert _statistic([1.0, 2.0, 3.0], "variance") == 1.0
    assert _statistic([1.0], "stdev") is None
