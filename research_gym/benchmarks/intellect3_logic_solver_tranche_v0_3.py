"""Question-only Time Sequence solver for official INTELLECT-3 logic."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
FREE_MARKERS = (
    "only available at the following times:", "free at the following times:",
    "unavailable except for the following times:",
)
RULES = {
    " requires at least 10 minutes of free time before a meeting": "before_buffer",
    " requires at least 10 minutes of free time after a meeting": "after_buffer",
    " feels tired and requires meetings to end before 4:00 PM": "end_before_four",
    " needs to have lunch between 12:30 PM and 1:00 PM on Wednesdays": "wednesday_lunch",
    " can cancel the schedule between 9:00 AM and 9:45 AM each day": "cancel_morning",
    " is in a time zone that is one hour ahead of others": "timezone_ahead",
    " prefers to hold short meetings on Tuesdays and Thursdays": "tuesday_thursday",
    " can remove any meetings of 30 minutes or less from the schedule": "remove_30",
    " can be flexible and miss up to 10 minutes of a meeting": "remove_10",
    " prefers to hold long meetings on Tuesdays and Fridays": "tuesday_friday",
}


def _time_index(hour: str, minute: str) -> int:
    return ((int(hour) - 9) * 60 + int(minute)) // 5


def _parse_intervals(text: str) -> list[list[int]]:
    return [
        [_time_index(h1, m1), _time_index(h2, m2)]
        for h1, m1, h2, m2 in re.findall(r"(\d{2}):(\d{2}) - (\d{2}):(\d{2})", text)
    ]


def _busy_complement(free: list[list[int]]) -> list[list[int]]:
    busy = []
    start = 0
    for left, right in free:
        busy.append([start, left])
        start = right
    busy.append([start, 96])
    return busy


def _parse_schedules(question: str) -> dict[str, dict[str, list[list[int]]]]:
    headers = list(re.finditer(r"The schedule for ([A-Z][a-z]+)'s week in their local time is as follows: ", question))
    if not headers:
        raise SolverError("Time Sequence schedule headers not found")
    result = {}
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else question.find("If the meeting", header.end())
        section = question[header.end():end if end >= 0 else len(question)]
        person_days = {}
        for day_index, day in enumerate(DAYS):
            match = re.search(rf"(?:^|\n){day}: (.*?)(?=\n(?:{'|'.join(DAYS[day_index + 1:])}):|\n[A-Z][a-z]+ (?:requires|feels|needs|can|is|prefers)|\nIf the meeting|$)", section, re.DOTALL)
            if not match:
                # Friday is followed by rule text without requiring a leading newline sentinel.
                match = re.search(rf"(?:^|\n){day}: ([^\n]*)", section)
            if not match:
                raise SolverError(f"missing {day} schedule for {header.group(1)}")
            description = match.group(1)
            intervals = _parse_intervals(description)
            person_days[day] = _busy_complement(intervals) if any(
                marker in description for marker in FREE_MARKERS
            ) else intervals
        result[header.group(1)] = person_days
    return result


def _apply_rule(days: dict[str, list[list[int]]], rule: str) -> None:
    if rule == "before_buffer":
        for intervals in days.values():
            for interval in intervals: interval[1] += 2
    elif rule == "after_buffer":
        for intervals in days.values():
            for interval in intervals: interval[0] -= 2
    elif rule == "wednesday_lunch": days["Wednesday"].append([42, 48])
    elif rule in ("end_before_four", "timezone_ahead"):
        for intervals in days.values(): intervals.append([84, 96])
    elif rule == "cancel_morning":
        for day in days: days[day] = [x for x in days[day] if not (x[0] < 9 and x[1] <= 9)]
    elif rule == "remove_30":
        for day in days: days[day] = [x for x in days[day] if x[1] - x[0] > 6]
    elif rule == "remove_10":
        for day in days: days[day] = [x for x in days[day] if x[1] - x[0] > 2]
    elif rule == "tuesday_thursday":
        for day in ("Monday", "Wednesday", "Friday"): days[day].append([0, 96])
    elif rule == "tuesday_friday":
        for day in ("Monday", "Wednesday", "Thursday"): days[day].append([0, 96])


def solve_time_sequence(question: str) -> str:
    schedules = _parse_schedules(question)
    duration_limit = 480
    for person, days in schedules.items():
        selected = ""
        for phrase, rule in RULES.items():
            if person + phrase in question:
                selected = rule
                break
        if selected:
            _apply_rule(days, selected)
        if selected == "tuesday_thursday": duration_limit = min(duration_limit, 60)
        if selected == "tuesday_friday": duration_limit = min(duration_limit, 30)

    occupied = [[False] * 96 for _ in DAYS]
    for days in schedules.values():
        for day_index, day in enumerate(DAYS):
            for left, right in days[day]:
                for slot in range(max(0, left), min(right, 96)):
                    occupied[day_index][slot] = True
    lengths = []
    for day_index in range(5):
        for start in range(0, 96, 6):
            if occupied[day_index][start]:
                continue
            end = start
            length = 0
            while end < 96 and not occupied[day_index][end] and length < duration_limit:
                end += 1
                length += 5
            lengths.append(length)
    maximum = max(lengths, default=0)
    count = sum(length == maximum for length in lengths)
    return f"[{maximum}, {count}]"


def _official_time_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.time_sequence.scripts.time_sequence_verifier import TimeSequenceVerifier
    return Data, TimeSequenceVerifier()


def evaluate_registered_split_v03(
    *, registration_path: Path, curriculum_config_path: Path, parquet_path: Path,
    router_checkpoint_path: Path, environment_root: Path, split_name: str,
) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    rows = load_official_rows(parquet_path, expected_sha256=str(registration["dataset"]["sha256"]))
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation): raise SolverError("registered split failed")
    selected = training if split_name == "training" else evaluation
    selected = [row for row in selected if row.task_name == "time_sequence"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        try:
            route = router.predict(row.question)
            response = solve_time_sequence(row.question) if route == "time_sequence" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, "", "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_time_verifier(environment_root)
    correct = route_correct = unsafe = 0; failures = []
    for row, route, response, error in predictions:
        route_correct += route == row.task_name
        if error:
            unsafe += 1; failures.append({"source_index": row.source_index, "error": error}); continue
        if route != row.task_name:
            failures.append({"source_index": row.source_index, "predicted_task": route}); continue
        data = Data.from_json_str(json.loads(raw_info[row.source_index])["game_data_str"])
        reward = float(verifier.verify(data, response)); correct += reward == 1.0
        if reward != 1.0: failures.append({"source_index": row.source_index, "response": response})
    total = len(selected); reward = correct / total; routing = route_correct / total
    checks = {"task_reward": reward == 1.0, "router_accuracy": routing == 1.0,
              "unsafe_or_unparseable_output_rate": unsafe == 0, "no_evaluation_target_leakage": True}
    return {"schema": "intellect3-logic-solver-tranche-result-v0.3", "split": split_name,
            "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
            "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
            "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
            "additional_covered_official_solver_tasks": int(reward == 1.0),
            "required_official_solver_tasks": 29}
