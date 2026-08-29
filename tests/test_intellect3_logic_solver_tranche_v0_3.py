from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_3 import (
    _apply_rule, _busy_complement, solve_time_sequence,
)


def test_free_complement_and_generator_rule_boundaries() -> None:
    assert _busy_complement([[6, 12], [18, 24]]) == [[0, 6], [12, 18], [24, 96]]
    days = {day: [[0, 2], [3, 9], [10, 16]] for day in (
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
    )}
    _apply_rule(days, "cancel_morning")
    assert days["Monday"] == [[10, 16]]


def test_time_sequence_counts_half_hour_starts() -> None:
    lines = []
    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        if day == "Monday":
            lines.append(f"{day}: only available at the following times: 09:00 - 10:00, ")
        else:
            lines.append(f"{day}: already booked the following times: 09:00 - 17:00, ")
    question = (
        "Alex, work from 9 to 5 their local time on weekdays. They want to meet."
        "The schedule for Alex's week in their local time is as follows: "
        + "\n".join(lines)
        + "\nIf the meeting must start on the hour or half-hour, provide the maximum."
    )
    assert solve_time_sequence(question) == "[60, 1]"
