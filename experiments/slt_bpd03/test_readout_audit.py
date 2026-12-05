import pytest

from .readout_audit import answer_class, compare, finish_class


@pytest.mark.parametrize(("family", "text", "correct", "label"), [
    ("pointer", "", False, "missing_answer"),
    ("pointer", "Work only", False, "missing_answer"),
    ("pointer", "Answer: 4", False, "malformed_answer"),
    ("pointer", "ANSWER: 4\nANSWER: 6", False, "malformed_answer"),
    ("pointer", "ANSWER: 4\nTrailing explanation", False, "malformed_answer"),
    ("pointer", "ANSWER: 4", False, "wrong_parsed_answer"),
    ("lean", "ANSWER: 4 | by simp", False, "malformed_answer"),
    ("lean", "ANSWER: 4 | by decide", False, "wrong_parsed_answer"),
    ("bpd_nullspace", "ANSWER: b, d", True, "correct"),
    ("recurrent_stopping", "one two three four five six seven eight\n" * 5 + "ANSWER: 4", False,
     "repetition_rejected"),
])
def test_visible_answer_classes(family, text, correct, label):
    assert answer_class({"family": family, "text": text, "correct": correct}) == label


def test_cap_requires_both_length_reason_and_cap_token_count():
    assert finish_class({"stop_reason": "length", "completion_tokens": 2048}, 2048) == "cap"
    assert finish_class({"stop_reason": "stop", "completion_tokens": 22}, 2048) == "stop_below_cap"
    assert finish_class({"stop_reason": "stop", "completion_tokens": 2048}, 2048) == "other_or_inconsistent_stop"


def test_equal_totals_can_hide_paired_gains_and_losses():
    def row(correct, tokens, finish="stop_below_cap"):
        return {"correct": correct, "completion_tokens": tokens, "family": "affine", "finish": finish}

    paired = [(row(True, 20), row(False, 2048, "cap")), (row(False, 21), row(True, 600)),
              (row(True, 20), row(True, 650))]
    report = compare(paired)
    assert report["correctness"] == {"gain": 1, "loss": 1, "both_correct": 1, "both_wrong": 0}
    assert report["same_correct_roots"] is False
    assert report["both_stop_below_cap"] == {"roots": 2, "causal_tokens": 41, "control_tokens": 1250}
    assert compare([(row(True, 10), row(True, 20))])["same_correct_roots"] is True
