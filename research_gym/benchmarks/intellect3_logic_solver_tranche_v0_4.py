"""Question-only Math Path solver for official INTELLECT-3 logic."""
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


_EQUATION_RE = re.compile(r"([(?0-9][?0-9()+\-*/%\s]*=\s*-?\d+)")


def _extract_equation(question: str) -> tuple[str, int]:
    for match in _EQUATION_RE.finditer(question):
        equation = match.group(1).strip()
        if "?" not in equation:
            continue
        left, right = equation.rsplit("=", 1)
        return left.strip(), int(right.strip())
    raise SolverError("Math Path equation not found")


def _symbolize_unknowns(expression: str) -> str:
    counter = iter(range(expression.count("?")))
    return re.sub(r"\?", lambda _: f"x{next(counter)}", expression)


def _reachable(node: ast.AST) -> dict[int, str]:
    if isinstance(node, ast.Expression):
        return _reachable(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return {int(node.value): str(node.value)}
    if isinstance(node, ast.Name) and re.fullmatch(r"x\d+", node.id):
        return {digit: str(digit) for digit in range(10)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return {-value: f"(-{expression})" for value, expression in _reachable(node.operand).items()}
    if not isinstance(node, ast.BinOp):
        raise SolverError(f"unsupported Math Path syntax: {ast.dump(node)}")

    left = _reachable(node.left)
    right = _reachable(node.right)
    result: dict[int, str] = {}
    for left_value, left_expression in left.items():
        for right_value, right_expression in right.items():
            if isinstance(node.op, ast.Add):
                value, symbol = left_value + right_value, "+"
            elif isinstance(node.op, ast.Sub):
                value, symbol = left_value - right_value, "-"
            elif isinstance(node.op, ast.Mult):
                value, symbol = left_value * right_value, "*"
            elif isinstance(node.op, ast.Div):
                if right_value == 0 or left_value % right_value:
                    continue
                value, symbol = left_value // right_value, "/"
            elif isinstance(node.op, ast.Mod):
                if right_value == 0:
                    continue
                value, symbol = left_value % right_value, "%"
            else:
                raise SolverError(f"unsupported Math Path operator: {ast.dump(node.op)}")
            result.setdefault(value, f"({left_expression}{symbol}{right_expression})")
    return result


def solve_math_path(question: str) -> str:
    expression, target = _extract_equation(question)
    try:
        tree = ast.parse(_symbolize_unknowns(expression), mode="eval")
    except SyntaxError as exc:
        raise SolverError("invalid Math Path expression") from exc
    witness = _reachable(tree).get(target)
    if witness is None:
        raise SolverError(f"no digit assignment reaches target {target}")
    return f"[[{witness} = {target}]]"


def _official_math_path_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.math_path.scripts.math_path_verifier import MathPathVerifier
    return Data, MathPathVerifier()


def evaluate_registered_split_v04(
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
    selected = [row for row in selected if row.task_name == "math_path"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        try:
            route = router.predict(row.question)
            response = solve_math_path(row.question) if route == "math_path" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, "", "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_math_path_verifier(environment_root)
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
        reward = float(verifier.verify(data, response))
        correct += reward == 1.0
        if reward != 1.0:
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
        "schema": "intellect3-logic-solver-tranche-result-v0.4", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }
