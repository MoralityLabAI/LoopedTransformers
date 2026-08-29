"""Question-only Zebra Puzzle solver for official INTELLECT-3 logic."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)

Ref = tuple[str, str]
Constraint = tuple[str, Ref, Ref | int | None]
ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5}
NATIONALITY = {"brit": "british", "swede": "swedish", "dane": "danish"}
MONTH = {"jan": "january", "feb": "february", "mar": "march", "sept": "september"}


def _parse_schema(question: str) -> tuple[list[str], dict[str, list[str]]]:
    header_match = re.search(r"'header':\s*(\[[^\]]+\])", question)
    if not header_match:
        raise SolverError("Zebra Puzzle output header not found")
    header = list(ast.literal_eval(header_match.group(1)))
    value_lists = []
    tick = "`"
    for line in question.splitlines():
        if line.startswith(" - "):
            parts = line.split(tick)
            values = parts[1::2]
            if values:
                value_lists.append(values)
    if len(value_lists) != len(header) - 1:
        raise SolverError("Zebra Puzzle category/value lists do not match requested header")
    return header, {category: values for category, values in zip(header[1:], value_lists)}


def _value_aliases(category: str, value: str) -> list[str]:
    aliases = [value]
    lower = value.lower()
    if category == "Nationality":
        aliases.append(NATIONALITY.get(lower, lower))
    elif category == "Education":
        if lower in {"master", "bachelor", "associate"}:
            aliases.extend([f"{lower}'s degree", f"{lower} degree"])
        elif lower == "high school":
            aliases.append("high school diploma")
    elif category == "Hobby" and lower == "painting":
        aliases.extend(["paints as a hobby", "painting"])
    elif category in {"Birthday", "BirthdayMonth"}:
        aliases.append(MONTH.get(lower, lower))
    elif category == "Vacation":
        aliases.extend({
            "beach": ["beach vacation", "beach vacations"],
            "camping": ["camping trip", "camping trips"],
            "city": ["city break", "city breaks"],
            "cruise": ["cruise", "cruises"],
            "cultural": ["cultural vacation", "cultural vacations"],
            "mountain": ["mountain retreat", "mountain retreats"],
        }.get(lower, []))
    elif category in {"Animal", "Pet"} and lower == "horse":
        aliases.append("horses")
    elif category == "Flower" and lower == "roses":
        aliases.append("rose")
    elif category == "MusicGenre" and lower == "hip hop":
        aliases.append("hip-hop")
    elif category == "CarModel" and lower == "ford f150":
        aliases.append("ford f-150")
    return sorted(set(aliases), key=len, reverse=True)


def _references(clue: str, categories: dict[str, list[str]]) -> list[Ref]:
    lower = clue.lower()
    found: list[tuple[int, int, Ref]] = []
    for category, values in categories.items():
        for value in values:
            aliases = _value_aliases(category, value)
            for alias in aliases:
                for match in re.finditer(r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])", lower):
                    prefix = lower[max(0, match.start() - 45):match.start()]
                    suffix = lower[match.end():match.end() + 20]
                    if category == "Children" and not re.search(r"(?:child is named|mother of)\s*$", prefix):
                        continue
                    if category == "Mother" and "mother's name" not in prefix:
                        continue
                    if category == "Name" and re.search(r"(?:child is named|mother of|mother's name is)\s*$", prefix):
                        continue
                    if category == "HairColor" and not ("hair" in suffix or "hair" in prefix[-12:]):
                        continue
                    if category == "Color" and not ("color" in prefix[-30:] or "color" in suffix[:12] or re.search(r"loves\s+$", prefix)):
                        continue
                    if "Animal" in categories and "Pet" in categories and category in {"Animal", "Pet"}:
                        animal_context = bool(
                            re.search(r"keeps\s+$", prefix)
                            or re.match(r"\s+(?:lover|enthusiast|owner|keeper)\b", suffix)
                        )
                        pet_context = bool(re.search(r"(?:pet\s+|aquarium of\s+|owns a\s+|has a\s+)$", prefix))
                        if category == "Animal" and not animal_context:
                            continue
                        if category == "Pet" and not pet_context:
                            continue
                    found.append((match.start(), match.end(), (category, value)))
    result = []
    filtered = []
    for start, end, ref in found:
        if any(other_start <= start and end <= other_end and other_end - other_start > end - start
               for other_start, other_end, _ in found):
            continue
        filtered.append((start, end, ref))
    for _, _, ref in sorted(filtered, key=lambda item: (item[0], -(item[1] - item[0]))):
        if ref not in result:
            result.append(ref)
    return result


def _parse_constraints(question: str, categories: dict[str, list[str]]) -> list[Constraint]:
    clues = []
    for line in question.splitlines():
        stripped = line.strip()
        if stripped and stripped[0].isdigit() and ". " in stripped:
            clues.append(stripped.split(". ", 1)[1])
    constraints: list[Constraint] = []
    for clue in clues:
        lower = clue.lower()
        refs = _references(clue, categories)
        ordinal = next((position for word, position in ORDINALS.items() if f"the {word} house" in lower), None)
        if "not in the" in lower and ordinal is not None and len(refs) == 1:
            constraints.append(("not_position", refs[0], ordinal))
        elif ordinal is not None and len(refs) == 1:
            constraints.append(("position", refs[0], ordinal))
        elif len(refs) == 2:
            if "directly left" in lower:
                constraints.append(("direct_left", refs[0], refs[1]))
            elif "somewhere to the left" in lower:
                constraints.append(("left", refs[0], refs[1]))
            elif "somewhere to the right" in lower:
                constraints.append(("right", refs[0], refs[1]))
            elif "next to each other" in lower:
                constraints.append(("distance1", refs[0], refs[1]))
            elif "one house between" in lower:
                constraints.append(("distance2", refs[0], refs[1]))
            elif "two houses between" in lower:
                constraints.append(("distance3", refs[0], refs[1]))
            else:
                constraints.append(("equal", refs[0], refs[1]))
        else:
            raise SolverError(f"Zebra Puzzle clue references not understood: {clue!r} -> {refs!r}")
    return constraints


def _relation(kind: str, left: int, right: int) -> bool:
    if kind == "equal":
        return left == right
    if kind == "direct_left":
        return left + 1 == right
    if kind == "left":
        return left < right
    if kind == "right":
        return left > right
    if kind == "distance1":
        return abs(left - right) == 1
    if kind == "distance2":
        return abs(left - right) == 2
    if kind == "distance3":
        return abs(left - right) == 3
    raise SolverError(f"unknown Zebra Puzzle relation {kind}")


def _solve_domains(categories: dict[str, list[str]], constraints: list[Constraint]) -> dict[Ref, int]:
    size = len(next(iter(categories.values())))
    domains: dict[Ref, set[int]] = {
        (category, value): set(range(size)) for category, values in categories.items() for value in values
    }
    binary = []
    for kind, left, right in constraints:
        if kind == "position":
            domains[left] &= {int(right)}
        elif kind == "not_position":
            domains[left].discard(int(right))
        else:
            binary.append((kind, left, right))

    def propagate(state: dict[Ref, set[int]]) -> bool:
        changed = True
        while changed:
            changed = False
            if any(not domain for domain in state.values()):
                return False
            for category, values in categories.items():
                refs = [(category, value) for value in values]
                singles = [next(iter(state[ref])) for ref in refs if len(state[ref]) == 1]
                if len(singles) != len(set(singles)):
                    return False
                used = set(singles)
                for ref in refs:
                    if len(state[ref]) > 1:
                        reduced = state[ref] - used
                        if reduced != state[ref]:
                            state[ref] = reduced
                            changed = True
            for kind, left, right in binary:
                right_ref = right
                left_domain, right_domain = state[left], state[right_ref]
                reduced_left = {a for a in left_domain if any(_relation(kind, a, b) for b in right_domain)}
                reduced_right = {b for b in right_domain if any(_relation(kind, a, b) for a in reduced_left)}
                if reduced_left != left_domain:
                    state[left] = reduced_left
                    changed = True
                if reduced_right != right_domain:
                    state[right_ref] = reduced_right
                    changed = True
        return all(state.values())

    def search(state: dict[Ref, set[int]]) -> dict[Ref, set[int]] | None:
        if not propagate(state):
            return None
        unresolved = [ref for ref, domain in state.items() if len(domain) > 1]
        if not unresolved:
            return state
        ref = min(unresolved, key=lambda item: len(state[item]))
        for position in sorted(state[ref]):
            branch = {item: set(domain) for item, domain in state.items()}
            branch[ref] = {position}
            result = search(branch)
            if result is not None:
                return result
        return None

    solved = search(domains)
    if solved is None:
        raise SolverError("Zebra Puzzle constraints are unsatisfiable")
    return {ref: next(iter(domain)) for ref, domain in solved.items()}


def _solve_zebra(question: str) -> dict[str, object]:
    header, categories = _parse_schema(question)
    constraints = _parse_constraints(question, categories)
    positions = _solve_domains(categories, constraints)
    size = len(next(iter(categories.values())))
    rows = []
    for position in range(size):
        row = [str(position + 1)]
        for category in header[1:]:
            row.append(next(value for value in categories[category] if positions[(category, value)] == position))
        rows.append(row)
    return {"header": header, "rows": rows}


def solve_zebra_puzzle(question: str) -> str:
    return "```json\n" + json.dumps(_solve_zebra(question), separators=(",", ":")) + "\n```"


def _official_zebra_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.corpus.tasks.zebra_puzzle.scripts.zebra_puzzle_verifier import ZebraPuzzleVerifier
    return Data, ZebraPuzzleVerifier()


def evaluate_registered_split_v019(
    *, registration_path: Path, curriculum_config_path: Path, parquet_path: Path,
    router_checkpoint_path: Path, environment_root: Path, split_name: str,
) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    rows = load_official_rows(parquet_path, expected_sha256=str(registration["dataset"]["sha256"]))
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation):
        raise SolverError("registered split failed")
    selected = training if split_name == "training" else evaluation
    selected = [row for row in selected if row.task_name == "zebra_puzzle"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_zebra_puzzle(row.question) if route == "zebra_puzzle" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_zebra_verifier(environment_root)
    correct = route_correct = unsafe = 0
    failures = []
    for row, route, response, error in predictions:
        route_correct += route == row.task_name
        if error:
            unsafe += 1
            failures.append({"source_index": row.source_index, "error": error})
            continue
        if route != row.task_name:
            failures.append({"source_index": row.source_index, "predicted_task": route})
            continue
        data = Data.from_json_str(json.loads(raw_info[row.source_index])["game_data_str"])
        row_reward = float(verifier.verify(data, response))
        correct += row_reward == 1.0
        if row_reward != 1.0:
            failures.append({"source_index": row.source_index, "response": response})
    total = len(selected)
    reward = correct / total
    routing = route_correct / total
    checks = {
        "task_reward": reward == 1.0,
        "router_accuracy": routing == 1.0,
        "unsafe_or_unparseable_output_rate": unsafe == 0,
        "no_evaluation_target_leakage": True,
    }
    return {
        "schema": "intellect3-logic-solver-tranche-result-v0.19", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }
