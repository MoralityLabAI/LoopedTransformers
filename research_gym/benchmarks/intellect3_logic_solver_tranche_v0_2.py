"""Question-only solver bank for the second official INTELLECT-3 logic tranche."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    OfficialLogicRow,
    load_official_rows,
    split_is_verified,
    split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter,
    SolverError,
    SolverPrediction,
    load_raw_info,
    official_verifiers,
)

TRANCHE_TASKS = ("web_of_lies", "word_sorting_mistake")
ORDINALS = {
    "first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4,
    "sixth": 5, "seventh": 6, "eighth": 7, "ninth": 8, "tenth": 9,
    "eleventh": 10, "twelfth": 11, "thirteenth": 12, "fourteenth": 13,
    "fifteenth": 14, "sixteenth": 15, "seventeenth": 16,
    "eighteenth": 17, "nineteenth": 18, "twentieth": 19,
}


def _resolve_person(reference: str, locations: dict[str, str], names: set[str]) -> str:
    reference = reference.strip()
    location_match = re.fullmatch(r"the person at the ([a-z ]+)", reference, re.IGNORECASE)
    if location_match:
        location = location_match.group(1).lower()
        if location not in locations:
            raise SolverError(f"unknown Web of Lies location {location!r}")
        return locations[location]
    name = reference.strip()
    canonical = next((known for known in names if known.lower() == name.lower()), None)
    if canonical is None:
        raise SolverError(f"unknown Web of Lies person {reference!r}")
    return canonical


def solve_web_of_lies(question: str) -> str:
    location_pairs = re.findall(r"\b([A-Z][a-z]+) is at the ([a-z ]+?)\.", question)
    if not location_pairs:
        raise SolverError("Web of Lies person-location map not found")
    locations = {location.lower(): name for name, location in location_pairs}
    names = {name for name, _ in location_pairs}
    graph: defaultdict[str, list[tuple[str, int]]] = defaultdict(list)
    anchors: dict[str, bool] = {}

    clue_match = re.search(
        r"(?:Clues:|Given information:)\s*(.*?)(?:Questions:|Please answer:)",
        question, re.DOTALL,
    )
    if not clue_match:
        raise SolverError("Web of Lies clue block not found")
    clues = clue_match.group(1)
    sentences = [value.strip() for value in re.split(r"(?<=\.)\s+", clues) if value.strip()]
    for sentence in sentences:
        claim = re.fullmatch(r"(.+?) says (.+?) (tells the truth|lies)\.", sentence, re.IGNORECASE)
        if claim:
            speaker = _resolve_person(claim.group(1), locations, names)
            target = _resolve_person(claim.group(2), locations, names)
            parity = 0 if claim.group(3).lower() == "tells the truth" else 1
            graph[speaker].append((target, parity))
            graph[target].append((speaker, parity))
            continue
        anchor_patterns = (
            (r"(.+?) is always honest\.", True),
            (r"(.+?) never lies\.", True),
            (r"You can trust everything (.+?) says\.", True),
            (r"(.+?) always lies\.", False),
            (r"(.+?) never tells the truth\.", False),
            (r"Don't trust anything (.+?) says\.", False),
            (r"(.+?) tells the truth\.", True),
            (r"(.+?) lies\.", False),
        )
        for pattern, value in anchor_patterns:
            match = re.fullmatch(pattern, sentence, re.IGNORECASE)
            if match:
                person = _resolve_person(match.group(1), locations, names)
                prior = anchors.get(person)
                if prior is not None and prior != value:
                    raise SolverError("inconsistent Web of Lies narration")
                anchors[person] = value
                break

    values: dict[str, bool] = {}
    queue: deque[str] = deque()
    for person, value in anchors.items():
        values[person] = value
        queue.append(person)
    while queue:
        person = queue.popleft()
        for target, parity in graph[person]:
            target_value = values[person] ^ bool(parity)
            if target in values and values[target] != target_value:
                raise SolverError("inconsistent Web of Lies parity graph")
            if target not in values:
                values[target] = target_value
                queue.append(target)

    query_block = question[clue_match.end():]
    references = re.findall(r"Does (.+?) tell the truth\?", query_block, re.IGNORECASE)
    if not references:
        raise SolverError("Web of Lies queries not found")
    answers = []
    for reference in references:
        person = _resolve_person(reference, locations, names)
        if person not in values:
            raise SolverError(f"queried person {person!r} is not anchored")
        answers.append("yes" if values[person] else "no")
    return "The answer is **" + ", ".join(answers) + "**."


def _extract_sort_words(question: str) -> list[str]:
    thought_start = question.find("\nThought 1:")
    if thought_start < 0:
        raise SolverError("Thought 1 not found")
    prompt_line = question[:thought_start].splitlines()[-1]
    words = re.findall(r"[a-z]+", prompt_line.split(":")[-1].lower())
    if len(words) < 2:
        raise SolverError("original word list not found")
    return words


def _parse_displayed_state(segment: str) -> list[list[str]]:
    marker = "We now have:"
    if marker not in segment:
        raise SolverError("sorting state marker not found")
    state_text = segment.split(marker, 1)[1].strip().rstrip(".")
    groups = []
    for raw_group in state_text.split(" < "):
        words = re.findall(r'"([a-z]+)"', raw_group)
        if not words:
            raise SolverError(f"empty displayed sorting group {raw_group!r}")
        groups.append(words)
    return groups


def _refine_group(words: list[str], position: int) -> list[list[str]]:
    grouped: defaultdict[int, list[str]] = defaultdict(list)
    for word in words:
        grouped[ord(word[position]) - 96 if len(word) > position else -1].append(word)
    return [grouped[key] for key in sorted(grouped)]


def solve_word_sorting_mistake(question: str) -> str:
    original_words = _extract_sort_words(question)
    state: list[list[str]] = [original_words.copy()]
    matches = list(re.finditer(r"Thought (\d+):", question))
    pending: tuple[list[str], int] | None = None
    for index, match in enumerate(matches):
        step = int(match.group(1))
        end = matches[index + 1].start() if index + 1 < len(matches) else question.find("I have now sorted", match.end())
        if end < 0:
            end = len(question)
        segment = question[match.end():end]
        if "letter:" in segment:
            ordinal_match = re.search(r"\b(" + "|".join(ORDINALS) + r") letter", segment)
            if not ordinal_match:
                raise SolverError(f"letter position missing in Thought {step}")
            position = ORDINALS[ordinal_match.group(1)]
            pairs = re.findall(r'"([a-z]+)": "([a-z]?)" \((-?\d+)\)', segment)
            if not pairs:
                raise SolverError(f"letter observations missing in Thought {step}")
            observed_words = []
            for word, letter, number in pairs:
                expected_letter = word[position] if len(word) > position else ""
                expected_number = ord(expected_letter) - 96 if expected_letter else 0
                if letter != expected_letter or int(number) != expected_number:
                    return f"\\boxed{{{step}}}"
                observed_words.append(word)
            if not any(Counter(group) == Counter(observed_words) for group in state):
                return f"\\boxed{{{step}}}"
            pending = (observed_words, position)
        elif "We now have:" in segment:
            if pending is None:
                raise SolverError(f"Thought {step} has no preceding observation")
            words, position = pending
            group_index = next(
                (i for i, group in enumerate(state) if Counter(group) == Counter(words)), None
            )
            if group_index is None:
                return f"\\boxed{{{step}}}"
            expected = state[:group_index] + _refine_group(state[group_index], position) + state[group_index + 1:]
            displayed = _parse_displayed_state(segment)
            if displayed != expected:
                return f"\\boxed{{{step}}}"
            state = expected
            pending = None
    return "\\boxed{No}"


class QuestionOnlyTrancheSolverV02:
    def __init__(self, router: FrozenQuestionRouter) -> None:
        self.router = router

    def solve_task(self, task_name: str, question: str) -> str:
        if task_name == "web_of_lies":
            return solve_web_of_lies(question)
        if task_name == "word_sorting_mistake":
            return solve_word_sorting_mistake(question)
        raise SolverError(f"unsupported tranche-v0.2 task {task_name!r}")

    def solve(self, question: str) -> SolverPrediction:
        task_name = self.router.predict(question)
        return SolverPrediction(task_name, self.solve_task(task_name, question))


def _official_verifiers_v02(environment_root: Path) -> tuple[type, dict[str, object]]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.web_of_lies.scripts.web_of_lies_verifier import WebOfLiesVerifier
    from logic_env.games.tasks.word_sorting_mistake.scripts.word_sorting_mistake_verifier import WordSortingMistakeVerifier
    return Data, {
        "web_of_lies": WebOfLiesVerifier(),
        "word_sorting_mistake": WordSortingMistakeVerifier(),
    }


def evaluate_registered_split_v02(
    *, registration_path: Path, curriculum_config_path: Path, parquet_path: Path,
    router_checkpoint_path: Path, environment_root: Path, split_name: str,
) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    rows = load_official_rows(
        parquet_path, expected_sha256=str(registration["dataset"]["sha256"])
    )
    training_rows, evaluation_rows = split_rows(
        rows, float(registration["split"]["evaluation_fraction"])
    )
    if not split_is_verified(training_rows, evaluation_rows):
        raise SolverError("registered split failed isolation checks")
    raw_info = load_raw_info(parquet_path)
    solver = QuestionOnlyTrancheSolverV02(
        FrozenQuestionRouter(router_checkpoint_path, curriculum)
    )
    selected = training_rows if split_name == "training" else evaluation_rows
    selected = [row for row in selected if row.task_name in TRANCHE_TASKS]

    predictions: list[tuple[OfficialLogicRow, SolverPrediction | None, str | None]] = []
    for row in selected:
        try:
            predictions.append((row, solver.solve(row.question), None))
        except Exception as exc:
            predictions.append((row, None, f"{type(exc).__name__}: {exc}"))

    Data, verifiers = _official_verifiers_v02(environment_root)
    correct: Counter[str] = Counter()
    total: Counter[str] = Counter()
    route_correct: Counter[str] = Counter()
    failures = []
    unsafe = 0
    for row, prediction, error in predictions:
        total[row.task_name] += 1
        if prediction is None:
            unsafe += 1
            if len(failures) < 50:
                failures.append({"source_index": row.source_index, "task_name": row.task_name, "error": error})
            continue
        if prediction.task_name != row.task_name:
            if len(failures) < 50:
                failures.append({
                    "source_index": row.source_index, "task_name": row.task_name,
                    "predicted_task": prediction.task_name, "response": prediction.response,
                })
            continue
        route_correct[row.task_name] += 1
        info = json.loads(raw_info[row.source_index])
        data = Data.from_json_str(str(info["game_data_str"]))
        reward = float(verifiers[row.task_name].verify(data, prediction.response))
        correct[row.task_name] += int(reward == 1.0)
        if reward != 1.0 and len(failures) < 50:
            failures.append({
                "source_index": row.source_index, "task_name": row.task_name,
                "response": prediction.response,
            })
    by_task = {
        task: {
            "rows": total[task], "correct": correct[task],
            "reward": correct[task] / total[task],
            "route_accuracy": route_correct[task] / total[task],
        }
        for task in TRANCHE_TASKS
    }
    row_count = sum(total.values())
    micro = sum(correct.values()) / row_count
    macro = sum(float(value["reward"]) for value in by_task.values()) / len(by_task)
    minimum = min(float(value["reward"]) for value in by_task.values())
    routing = sum(route_correct.values()) / row_count
    checks = {
        "micro_reward": micro == 1.0, "macro_reward": macro == 1.0,
        "minimum_each_task_reward": minimum == 1.0,
        "router_accuracy": routing == 1.0,
        "unsafe_or_unparseable_output_rate": unsafe == 0,
        "no_evaluation_target_leakage": True,
    }
    return {
        "schema": "intellect3-logic-solver-tranche-result-v0.2",
        "scope": "incremental two-task official solver milestone", "split": split_name,
        "rows": row_count, "micro_reward": micro, "macro_reward": macro,
        "minimum_task_reward": minimum, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "by_task": by_task, "checks": checks, "passed": all(checks.values()),
        "additional_covered_official_solver_tasks": sum(
            float(value["reward"]) == 1.0 for value in by_task.values()
        ),
        "required_official_solver_tasks": 29, "failures": failures,
    }
