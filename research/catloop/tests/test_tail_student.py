"""Tests for bounded alias-search qualification."""

import numpy as np
import pytest

from research.catloop import tail_gym as g
from research.catloop import tail_student as s


def test_train_only_label_replay():
    tasks = s.tasks("train")[:2]
    weights, receipt = s.fit(tasks)
    assert len(weights) == receipt["parameters"] == 9
    assert receipt["verified_pair_labels"] == 240
    with pytest.raises(ValueError, match="nontrain"):
        s.fit(s.tasks("dev")[:1])


def test_budget_and_exact_completion():
    weights = np.zeros(9)
    for task in s.tasks("test")[:6]:
        p = task["problem"]
        for policy in s.POLICIES:
            result = s.search(p, policy, 128, weights)
            assert result["transition_table_reads"] <= 128
            if result["proposal"] is not None:
                assert g.verify(task, result["proposal"])["passed"]
        assert s.score(task, s.search(p, "fifo", 100000, weights))["passed"]


def test_equal_pair_is_proved_without_search():
    p = {"pair": [0, 0], "observation": [0], "transitions": [[0]], "width": 1}
    result = s.search(p, "learned_value", 0, np.zeros(9))
    assert result["proposal"] == {"word": None}
    assert result["transition_table_reads"] == 0
