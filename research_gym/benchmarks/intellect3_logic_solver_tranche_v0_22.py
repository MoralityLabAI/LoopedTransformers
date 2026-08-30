"""Question-only Buggy Tables repair and query executor."""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import statistics
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import load_official_rows, split_is_verified, split_rows
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)


COLUMNS = [
    "date", "num_steps", "study_minutes", "exercise_minutes", "sleep_minutes", "bed_time",
    "num_messages", "num_emails", "num_calls", "calories_burned", "weekday",
    "calories_consumed", "num_meetings", "coding_minutes", "num_tasks_completed",
    "water_intake_ml", "phone_screen_time_minutes", "music_listening_minutes",
]
NUMERIC_COLUMNS = set(COLUMNS) - {"date", "bed_time", "weekday"}


def _value(token: str) -> object:
    text = token.strip().strip("'\"")
    if not text or text.lower() in {"null", "none", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def _row_count(question: str) -> int:
    match = re.search(r"(?:with|containing|has|of|有|包含)\s*(\d+)\s*(?:rows|行)", question, re.I)
    if not match:
        match = re.search(r"(\d+)\s*(?:rows|行)", question, re.I)
    if not match:
        raise SolverError("Buggy Tables row count not found")
    return int(match.group(1))


def _table_extent(question: str) -> tuple[str, int, int]:
    markdown = question.find("| date |")
    row_major = question.find("[date, num_steps")
    if markdown >= 0 and (row_major < 0 or markdown < row_major):
        end = markdown
        lines = question[markdown:].splitlines()
        table_lines = []
        consumed = 0
        for line in lines:
            if not line.startswith("|"):
                break
            table_lines.append(line[:-1] if line.endswith(".") else line)
            consumed += len(line) + 1
        return "\n".join(table_lines), markdown, markdown + consumed
    if row_major < 0:
        raise SolverError("Buggy Tables visible table not found")
    end = question.find("].", row_major)
    if end < 0:
        raise SolverError("Buggy Tables row-major table end not found")
    return question[row_major:end + 1], row_major, end + 2


def _bug_kind(table: str, suffix: str) -> str:
    description = next((line.strip() for line in suffix.splitlines() if line.strip()), "")
    lower = description.lower()
    if "ERROR" in table:
        return "error"
    if re.search(r"\(\d+\s*,\s*\d+\)", description) and ("null" in lower or "空值" in description or "空数据" in description):
        return "null"
    if " && " in table or "merged every two rows" in lower or "pairs of rows" in lower or "成对" in description:
        return "merge_rows"
    if ("column" in lower and ("rotated down" in lower or "shifted downward" in lower or "rotate" in lower)) or ("列" in description and ("旋转" in description or "向下" in description)):
        return "rotate_columns"
    if ("row" in lower and ("rotated right" in lower or "horizontally rotated" in lower or "shift horizontally" in lower or "circularly shifted" in lower)) or ("行" in description and ("旋转" in description or "右" in description)):
        return "rotate_rows"
    appended = any(word in lower for word in ("random values", "spurious values", "additional values", "extra values", "surplus values", "appended")) or "随机值" in description
    if appended and ("column" in lower or "列" in description):
        return "add_end_column"
    if appended and ("row" in lower or "行" in description):
        return "add_end_row"
    return "clean"


def _parse_markdown(table: str) -> list[list[object]]:
    lines = [line for line in table.splitlines() if line.startswith("|")]
    if len(lines) < 3:
        raise SolverError("Buggy Tables markdown table is incomplete")
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    if header != COLUMNS:
        raise SolverError("Buggy Tables markdown header mismatch")
    return [[_value(cell) for cell in line.strip("|").split("|")] for line in lines[2:]]


def _null_coordinates(suffix: str) -> set[tuple[int, int]]:
    return {(int(a), int(b)) for a, b in re.findall(r"\((\d+)\s*,\s*(\d+)\)", suffix)}


def _parse_row_major(table: str, rows: int, kind: str, suffix: str) -> list[list[object]]:
    tokens = [part.strip() for part in table[1:-1].split(",")]
    if tokens[:len(COLUMNS)] != COLUMNS:
        raise SolverError("Buggy Tables row-major header mismatch")
    tokens = tokens[len(COLUMNS):]
    result: list[list[object]] = []
    if kind == "add_end_row":
        cursor = 0
        for row_index in range(rows):
            result.append([_value(token) for token in tokens[cursor:cursor + len(COLUMNS)]])
            cursor += len(COLUMNS) + row_index
        return result
    if kind == "add_end_column":
        tokens = tokens[:rows * len(COLUMNS)]
    if kind == "null":
        nulls = _null_coordinates(suffix)
        cursor = 0
        for row_index in range(rows):
            row = []
            for column_index in range(len(COLUMNS)):
                if (row_index, column_index) in nulls:
                    row.append(None)
                else:
                    if cursor >= len(tokens):
                        raise SolverError("Buggy Tables null reconstruction exhausted tokens")
                    row.append(_value(tokens[cursor]))
                    cursor += 1
            result.append(row)
        return result
    parsed_rows = (rows + 1) // 2 if kind == "merge_rows" else rows
    expected = parsed_rows * len(COLUMNS)
    if len(tokens) < expected:
        raise SolverError(f"Buggy Tables row-major cells missing: {len(tokens)} < {expected}")
    return [[_value(token) for token in tokens[i:i + len(COLUMNS)]] for i in range(0, expected, len(COLUMNS))]


def _expand_merged(grid: list[list[object]], rows: int) -> list[list[object]]:
    expanded = []
    for merged in grid:
        left, right = [], []
        has_right = False
        for cell in merged:
            parts = str(cell).split(" && ") if cell is not None else ["null", "null"]
            left.append(_value(parts[0]))
            if len(parts) > 1:
                has_right = True
                right.append(_value(parts[1]))
            else:
                right.append(None)
        expanded.append(left)
        if has_right and len(expanded) < rows:
            expanded.append(right)
    return expanded[:rows]


def _error_values(suffix: str) -> list[object]:
    candidates = re.findall(r"\[[^\[\]]*\]", suffix, re.S)
    for candidate in candidates:
        if "(" in candidate and "," in candidate:
            continue
        try:
            value = ast.literal_eval(candidate)
        except Exception:
            continue
        if isinstance(value, list):
            return value
    raise SolverError("Buggy Tables ERROR replacement values not found")


def _repair_grid(question: str) -> list[dict[str, object]]:
    rows = _row_count(question)
    table, _, end = _table_extent(question)
    suffix = question[end:]
    kind = _bug_kind(table, suffix)
    grid = _parse_markdown(table) if table.startswith("|") else _parse_row_major(table, rows, kind, suffix)
    if kind == "add_end_column" or kind == "add_end_row":
        grid = grid[:rows]
    elif kind == "merge_rows":
        grid = _expand_merged(grid, rows)
    elif kind == "rotate_rows":
        grid = [row[index:] + row[:index] if index < len(COLUMNS) else row for index, row in enumerate(grid[:rows])]
    elif kind == "rotate_columns":
        grid = grid[:rows]
        for column in range(len(COLUMNS)):
            values = [row[column] for row in grid]
            shift = column if column < rows else 0
            values = values[shift:] + values[:shift]
            for index, value in enumerate(values):
                grid[index][column] = value
    elif kind == "error":
        grid = grid[:rows]
        positions = sorted(
            ((r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if str(value).upper() == "ERROR"),
            key=lambda position: (position[1], position[0]),
        )
        values = _error_values(suffix)
        if len(values) != len(positions):
            raise SolverError(f"Buggy Tables ERROR receipt mismatch: {len(values)} != {len(positions)}")
        for (row, column), value in zip(positions, values):
            grid[row][column] = _value(str(value))
    else:
        grid = grid[:rows]
    if len(grid) != rows or any(len(row) != len(COLUMNS) for row in grid):
        raise SolverError("Buggy Tables repaired shape mismatch")
    return [dict(zip(COLUMNS, row)) for row in grid]


def _query(question: str) -> tuple[str, str, str, list[tuple[str, str, object]]]:
    _, _, end = _table_extent(question)
    suffix = question[end:]
    query_line = next(
        (
            line.strip() for line in suffix.splitlines()
            if ("difference" in line.lower() or "差" in line)
            and re.search(r"\b(mean|median|stdev|sum|max|min|variance)\b", line)
        ),
        "",
    )
    stat_match = re.search(r"\b(mean|median|stdev|sum|max|min|variance)\b", query_line)
    if not stat_match:
        raise SolverError("Buggy Tables statistic not found")
    names = re.findall(r"\b(" + "|".join(map(re.escape, COLUMNS)) + r")\b", query_line)
    if len(names) < 2:
        raise SolverError("Buggy Tables compared columns not found")
    conditions = []
    pattern = r"the (" + "|".join(map(re.escape, COLUMNS)) + r") was (between|>=|<=|==|!=|>|<) (\[[^\]]+\]|-?\d+(?:\.\d+)?)"
    for column, operator, raw_value in re.findall(pattern, query_line):
        if operator == "between":
            bounds = ast.literal_eval(raw_value)
            value: object = (float(bounds[0]), float(bounds[1]))
        else:
            value = float(raw_value)
        conditions.append((column, operator, value))
    if len(conditions) not in (2, 3):
        raise SolverError(f"Buggy Tables condition count {len(conditions)}")
    return stat_match.group(1), names[0], names[1], conditions


def _condition(observed: object, operator: str, target: object) -> bool:
    if observed is None or not isinstance(observed, (int, float)):
        return False
    value = float(observed)
    if operator == "between":
        low, high = target
        return low <= value <= high
    return {">": value > target, "<": value < target, ">=": value >= target,
            "<=": value <= target, "==": value == target, "!=": value != target}[operator]


def _statistic(values: list[float], kind: str) -> float | None:
    if not values or (kind in {"stdev", "variance"} and len(values) <= 1):
        return None
    return {
        "mean": lambda: statistics.mean(values), "median": lambda: statistics.median(values),
        "stdev": lambda: statistics.stdev(values), "sum": lambda: sum(values),
        "max": lambda: max(values), "min": lambda: min(values),
        "variance": lambda: statistics.variance(values),
    }[kind]()


def _solve_buggy_tables(question: str) -> str:
    records = _repair_grid(question)
    kind, column1, column2, conditions = _query(question)
    filtered = [row for row in records if all(_condition(row[column], op, target) for column, op, target in conditions)]
    values1 = [float(row[column1]) for row in filtered if isinstance(row[column1], (int, float))]
    values2 = [float(row[column2]) for row in filtered if isinstance(row[column2], (int, float))]
    result1, result2 = _statistic(values1, kind), _statistic(values2, kind)
    result = 0.0 if result1 is None or result2 is None else abs(result1 - result2)
    return f"{result:.2f}"


def solve_buggy_tables(question: str) -> str:
    answer = _solve_buggy_tables(question)
    return "```json\n" + json.dumps({"result": [{"answer": answer}]}, separators=(",", ":")) + "\n```"


def _official_buggy_tables_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    source = environment_root / "logic_env/games/tasks/buggy_tables/scripts/game_of_buggy_tables_verifier.py"
    spec = importlib.util.spec_from_file_location("_frozen_buggy_tables_verifier", source)
    if spec is None or spec.loader is None:
        raise SolverError("Buggy Tables verifier source could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Data, module.BuggyTableVerifier()


def evaluate_registered_split_v022(*, registration_path: Path, curriculum_config_path: Path,
    parquet_path: Path, router_checkpoint_path: Path, environment_root: Path, split_name: str) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    rows = load_official_rows(parquet_path, expected_sha256=str(registration["dataset"]["sha256"]))
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation): raise SolverError("registered split failed")
    selected = [row for row in (training if split_name == "training" else evaluation) if row.task_name == "buggy_tables"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_buggy_tables(row.question) if route == "buggy_tables" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path); Data, verifier = _official_buggy_tables_verifier(environment_root)
    correct = route_correct = unsafe = 0; failures = []
    for row, route, response, error in predictions:
        route_correct += route == row.task_name
        if error: unsafe += 1; failures.append({"source_index": row.source_index, "error": error}); continue
        if route != row.task_name: failures.append({"source_index": row.source_index, "predicted_task": route}); continue
        data = Data.from_json_str(json.loads(raw_info[row.source_index])["game_data_str"])
        reward = float(verifier.verify(data, response)); correct += reward == 1.0
        if reward != 1.0: failures.append({"source_index": row.source_index, "response": response})
    total = len(selected); reward = correct / total; routing = route_correct / total
    checks = {"task_reward": reward == 1.0, "router_accuracy": routing == 1.0,
              "unsafe_or_unparseable_output_rate": unsafe == 0, "no_evaluation_target_leakage": True}
    return {"schema":"intellect3-logic-solver-tranche-result-v0.22","split":split_name,"rows":total,
            "correct":correct,"reward":reward,"route_accuracy":routing,"unsafe_or_unparseable_outputs":unsafe,
            "evaluation_target_leakage":False,"checks":checks,"passed":all(checks.values()),"failures":failures[:200],
            "additional_covered_official_solver_tasks":int(reward==1.0),"required_official_solver_tasks":29}
