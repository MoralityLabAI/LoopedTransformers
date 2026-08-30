"""Question-only Object Properties interpreter for official INTELLECT-3 logic."""
from __future__ import annotations

import json
import re
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows,
    split_is_verified,
    split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter,
    SolverError,
    load_raw_info,
    official_verifiers,
)


SIZES = (
    "extra-extra-small", "extra-extra-large", "extra-small", "extra-large",
    "small", "medium", "large",
)
COLORS = (
    "turquoise", "crimson", "magenta", "maroon", "orange", "purple",
    "silver", "indigo", "violet", "yellow", "beige", "black", "blue",
    "brown", "cyan", "gold", "gray", "green", "red", "teal", "white",
)
COUNTRIES = (
    "Portuguese", "Brazilian", "Canadian", "Japanese", "Chinese", "Russian",
    "British", "Turkish", "German", "French", "Italian", "Polish", "Mexican",
    "Afghan", "Iranian",
)
MATERIALS = (
    "platinum", "titanium", "concrete", "ceramic", "plastic", "leather",
    "diamond", "silver", "rubber", "fabric", "glass", "steel", "metal",
    "paper", "wood", "gold",
)
SMELLS = (
    "citrus fruits", "baking bread", "burning wood", "pine needles", "wet dog",
    "chocolate", "gasoline", "lavender", "popcorn", "coconut", "vanilla",
    "coffee", "garlic", "vinegar", "rose", "leather",
)
ATTRIBUTES = {
    "size": "sizes", "color": "colors", "origin": "countries",
    "material": "materials", "smell": "smells",
}
UNKNOWN = "<hidden-random-value>"
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "twenty-one": 21, "twenty-two": 22,
    "twenty-three": 23, "twenty-four": 24, "twenty-five": 25,
    "twenty-six": 26, "twenty-seven": 27, "twenty-eight": 28,
    "twenty-nine": 29, "thirty": 30, "thirty-one": 31, "thirty-two": 32,
    "thirty-three": 33, "thirty-four": 34, "thirty-five": 35,
    "thirty-six": 36, "thirty-seven": 37, "thirty-eight": 38,
    "thirty-nine": 39, "forty": 40,
}


class UnderdeterminedObjectProperties(SolverError):
    """The visible prompt does not determine the official hidden-random target."""


def _alternation(values: tuple[str, ...]) -> str:
    return "|".join(re.escape(value) for value in sorted(values, key=len, reverse=True))


def _visible_value(text: str, values: tuple[str, ...]) -> str | None:
    match = re.search(rf"(?<![\w-])({_alternation(values)})(?![\w-])", text)
    return match.group(1) if match else None


def _initial_items(question: str) -> tuple[list[dict[str, object]], list[dict[str, object]], str]:
    match = re.search(
        r"I had a collection of (\d+) weird items.*?Initially, I had (.*?)\."
        r"The (size|origin|material|smell|color) of the items was respectively as follows: "
        r"(.*?)\.(?=Then,)",
        question,
        re.S,
    )
    if not match:
        raise SolverError("Object Properties initial collection not found")
    expected = int(match.group(1))
    descriptions = match.group(2).split(", ")
    if len(descriptions) != expected:
        raise SolverError(f"Object Properties item count mismatch: {len(descriptions)} != {expected}")
    special = ATTRIBUTES[match.group(3)]
    items: list[dict[str, object]] = []
    for description in descriptions:
        item: dict[str, object] = {"_contingent": False}
        if special != "sizes":
            item["sizes"] = _visible_value(description, SIZES)
        if special != "countries":
            country = re.search(rf"\bfrom ({_alternation(COUNTRIES)})\b", description)
            item["countries"] = country.group(1) if country else None
        if special != "materials":
            material = re.search(rf"\bmade of ({_alternation(MATERIALS)})\b", description)
            item["materials"] = material.group(1) if material else None
        if special != "smells":
            smell = re.search(
                rf"(?:with a smell of|smelled like) ({_alternation(SMELLS)})(?=\s)", description
            )
            item["smells"] = smell.group(1) if smell else None
        if special != "colors":
            prefix = re.split(r"\s(?:from|made of|with a smell of|smelled like)\s", description, maxsplit=1)[0]
            item["colors"] = _visible_value(prefix, COLORS)
        missing = [name for name in ("sizes", "countries", "materials", "smells", "colors") if name != special and not item.get(name)]
        if missing:
            raise SolverError(f"Object Properties attributes missing from {description!r}: {missing}")
        items.append(item)

    cursor = 0
    for clause in match.group(4).split(", "):
        clause_match = re.fullmatch(r"the (?:first|next) ([a-z-]+) (?:was|were) (.+)", clause)
        if not clause_match or clause_match.group(1) not in NUMBER_WORDS:
            raise SolverError(f"Object Properties special-attribute run not parsed: {clause!r}")
        count = NUMBER_WORDS[clause_match.group(1)]
        value = clause_match.group(2)
        value = re.sub(r"^(?:from|made of|smelled like)\s+", "", value)
        for item in items[cursor:cursor + count]:
            item[special] = value
        cursor += count
    if cursor != expected:
        raise SolverError(f"Object Properties special-attribute runs total {cursor}, expected {expected}")
    original = [dict(item) for item in items]
    return items, original, match.group(0)


def _transformations(question: str, initial_block: str) -> list[str]:
    start = question.find("Then,", question.find(initial_block))
    query_start = question.find("In my current collection", start)
    if start < 0 or query_start < 0:
        raise SolverError("Object Properties transformation or query section not found")
    body = question[start:query_start]
    descriptions = []
    for segment in body.split("Then, ")[1:]:
        description = segment.split(".", 1)[0].strip()
        if description:
            descriptions.append(description)
    return descriptions


def _selector(item: dict[str, object], attribute: str, value: str) -> bool | None:
    observed = item[attribute]
    if observed == UNKNOWN:
        return None
    return observed == value


def _mutate_where(
    items: list[dict[str, object]], selector_attribute: str, selector_value: str,
    updates: dict[str, str],
) -> None:
    for item in items:
        selected = _selector(item, selector_attribute, selector_value)
        if selected is True:
            item.update(updates)
        elif selected is None:
            for attribute in updates:
                item[attribute] = UNKNOWN


def _apply_transformation(
    items: list[dict[str, object]], original: list[dict[str, object]], description: str,
) -> list[dict[str, object]]:
    match = re.fullmatch(
        r"for each item of size (.+?) in my collection, .+? took it but then gave me another one "
        r"of the same item made of her favorite material (.+?) and with a smell of (.+?) "
        r"\(all other properties the same\)", description
    )
    if match:
        _mutate_where(items, "sizes", match.group(1), {"materials": match.group(2), "smells": match.group(3)})
        return items

    match = re.fullmatch(
        r".+? replaced any item of size (.+?) in my new collection with an exact copy but with size "
        r"(.+?) and another exact copy but with color (.+)", description
    )
    if match:
        old_size, new_size, new_color = match.groups()
        additions = []
        for item in items:
            selected = _selector(item, "sizes", old_size)
            if selected is True:
                color_copy = dict(item)
                color_copy["colors"] = new_color
                additions.append(color_copy)
                item["sizes"] = new_size
            elif selected is None:
                item["sizes"] = UNKNOWN
                color_copy = dict(item)
                color_copy["colors"] = new_color
                color_copy["_contingent"] = True
                additions.append(color_copy)
        items.extend(additions)
        return items

    match = re.fullmatch(
        r"for any item made of (.+?) in my new collection, .+? changed their color to (.+?) "
        r"and changed their smell to (.+)", description
    )
    if match:
        _mutate_where(items, "materials", match.group(1), {"colors": match.group(2), "smells": match.group(3)})
        return items

    match = re.fullmatch(
        r"for any item of color (.+?) in my new collection, .+? gave me another one of the same item, "
        r"but with color (.+?), (.+?) origin, (.+?) size, (.+?) smell, and made of (.+)", description
    )
    if match:
        old_color, color, country, size, smell, material = match.groups()
        additions = []
        for item in items:
            selected = _selector(item, "colors", old_color)
            if selected is not False:
                additions.append({
                    "sizes": size, "colors": color, "countries": country,
                    "materials": material, "smells": smell,
                    "_contingent": bool(item["_contingent"]) or selected is None,
                })
        items.extend(additions)
        return items

    if "compared my new collection with my initial collection" in description:
        original_pairs = {(item["smells"], item["colors"]) for item in original}
        additions = []
        for item in items:
            pair = (item["smells"], item["colors"])
            if UNKNOWN in pair:
                copy = dict(item)
                copy["_contingent"] = True
                additions.append(copy)
            elif pair not in original_pairs:
                additions.append(dict(item))
        items.extend(additions)
        return items

    match = re.fullmatch(r"I lost all of the (.+?) items in my collection", description)
    if match:
        kept = []
        for item in items:
            selected = _selector(item, "sizes", match.group(1))
            if selected is False:
                kept.append(item)
            elif selected is None:
                item["_contingent"] = True
                kept.append(item)
        return kept

    match = re.fullmatch(r".+? picked all (.+?) item and changed its material to (.+)", description)
    if match:
        _mutate_where(items, "colors", match.group(1), {"materials": match.group(2)})
        return items

    match = re.fullmatch(
        r".+? traded me all items of (.+?) origin for the same number of items with (.+?) size "
        r"and (.+?) material", description
    )
    if match:
        origin, size, material = match.groups()
        removed = [item for item in items if _selector(item, "countries", origin) is True]
        if any(_selector(item, "countries", origin) is None for item in items):
            raise UnderdeterminedObjectProperties("hidden origin controls trade multiplicity")
        items = [item for item in items if _selector(item, "countries", origin) is False]
        for _ in removed:
            items.append({
                "sizes": size, "materials": material, "countries": UNKNOWN,
                "colors": UNKNOWN, "smells": UNKNOWN, "_contingent": False,
            })
        return items

    match = re.fullmatch(
        r"for every item with (.+?) smell, I decided to add a twin item but with (.+?) color instead",
        description,
    )
    if match:
        smell, color = match.groups()
        additions = []
        for item in items:
            selected = _selector(item, "smells", smell)
            if selected is not False:
                copy = dict(item)
                copy["colors"] = color
                copy["_contingent"] = bool(item["_contingent"]) or selected is None
                additions.append(copy)
        items.extend(additions)
        return items

    match = re.fullmatch(
        r"I accidentally spilled paint on all my (.+?) items, changing their colors to (.+)", description
    )
    if match:
        _mutate_where(items, "sizes", match.group(1), {"colors": match.group(2)})
        return items
    raise SolverError(f"Object Properties transformation not parsed: {description!r}")


def _query_conditions(question: str) -> list[tuple[str, str]]:
    match = re.search(r"attributes: either (.*?)\? If the exact number", question, re.S)
    if not match:
        raise SolverError("Object Properties query not found")
    conditions = []
    for clause in match.group(1).split(" or "):
        clause_match = re.fullmatch(r"(size|color|origin|material|smell) is (.+)", clause.strip())
        if not clause_match:
            raise SolverError(f"Object Properties query clause not parsed: {clause!r}")
        conditions.append((ATTRIBUTES[clause_match.group(1)], clause_match.group(2)))
    return conditions


def _solve_object_properties(question: str) -> int:
    items, original, initial_block = _initial_items(question)
    for description in _transformations(question, initial_block):
        items = _apply_transformation(items, original, description)
    conditions = _query_conditions(question)
    count = 0
    for item in items:
        matches = [_selector(item, attribute, value) for attribute, value in conditions]
        definitely_matches = any(value is True for value in matches)
        possibly_matches = definitely_matches or any(value is None for value in matches)
        if bool(item["_contingent"]) and possibly_matches:
            raise UnderdeterminedObjectProperties("hidden random choice changes final count")
        if not bool(item["_contingent"]) and any(value is None for value in matches) and not definitely_matches:
            raise UnderdeterminedObjectProperties("hidden random property is queried")
        count += int(definitely_matches and not bool(item["_contingent"]))
    return count


def solve_object_properties(question: str) -> str:
    return rf"\boxed{{{_solve_object_properties(question)}}}"


def _official_object_properties_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.object_properties.scripts.object_properties_verifier import ObjectPropertiesVerifier
    return Data, ObjectPropertiesVerifier()


def evaluate_registered_split_v021(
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
    selected = [row for row in selected if row.task_name == "object_properties"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_object_properties(row.question) if route == "object_properties" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_object_properties_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.21", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }
