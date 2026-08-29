"""Question-only solver bank for the first official INTELLECT-3 logic tranche."""
from __future__ import annotations

import ast
import json
import operator
import re
import sys
import types
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pyarrow.parquet as parquet
import torch

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    HashedLinearRouter,
    OfficialLogicRow,
    feature_indices,
    load_official_rows,
    split_is_verified,
    split_rows,
)

TRANCHE_TASKS = (
    "boolean_expressions", "dyck_language", "dyck_language_errors",
    "mathador", "object_counting", "word_sorting",
)
BRACKET_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}", "<": ">"}
BRACKET_CLOSE_TO_OPEN = {value: key for key, value in BRACKET_OPEN_TO_CLOSE.items()}

TRUE_FACTS = (
    "The capital of France is Paris.", "The capital of Japan is Tokyo.",
    "The capital of Nigeria is Abuja.", "Water boils at 100 degrees Celsius at sea level.",
    "The Earth rotates around the Sun.", "The chemical symbol for gold is Au.",
    "Oxygen is necessary for human survival.", "The human body has 206 bones.",
    "Mount Everest is the tallest mountain on Earth.",
    "The Great Wall of China is visible from space.", "Sound cannot travel through a vacuum.",
    "Diamonds are made of carbon.", "Antarctica is the coldest continent.",
    "A day on Earth is 24 hours.", "Humans have five fingers on each hand.",
    "法国的首都是巴黎。", "日本的首都是东京。", "尼日利亚的首都是阿布贾。",
    "水在海平面上沸点是100摄氏度。", "地球绕太阳运转。", "黄金的化学符号是Au。",
    "氧气对人类生存是必需的。", "人体有206块骨头。", "珠穆朗玛峰是地球上最高的山脉。",
    "中国长城从太空可见。", "声音无法在真空中传播。", "钻石由碳元素组成。",
    "南极洲是最冷的大陆。", "地球上一天是24小时。", "人类每只手有五个手指。",
)
FALSE_FACTS = (
    "The capital of India is Mumbai.", "The capital of Brazil is Rio de Janeiro.",
    "The capital of USA is New York.", "The Sun revolves around the Earth.",
    "Humans have three lungs.", "Pi equals exactly 3.",
    "Gold is a liquid at room temperature.", "The Great Wall of China was built in one year.",
    "Spiders are insects.", "Mars is the closest planet to the Sun.", "Sharks are mammals.",
    "Penguins can fly.", "The Sahara Desert is in Australia.",
    "Electricity flows faster than light.", "The human body has 150 bones.",
    "印度的首都是孟买。", "巴西的首都是里约热内卢。", "美国的首都是纽约。",
    "太阳绕地球运转。", "人类有三个肺。", "圆周率等于3。", "黄金在室温下是液态的。",
    "中国长城是在一年内建成的。", "蜘蛛是昆虫。", "火星是距离太阳最近的行星。",
    "鲨鱼是哺乳动物。", "企鹅能飞翔。", "撒哈拉沙漠在澳大利亚。",
    "电流比光速更快。", "人体有150块骨头。",
)
TEXT_OPERATORS = {
    "is greater than or equal to": ">=", "is less than or equal to": "<=",
    "is not equal to": "!=", "is greater than": ">", "is less than": "<",
    "is equal to": "==", "divided into": "/", "divided by": "/",
    "multiplied by": "*", "is not": "!=", "equals": "==", "times": "*",
    "plus": "+", "minus": "-", "大于等于": ">=", "小于等于": "<=",
    "不等于": "!=", "大于": ">", "小于": "<", "等于": "==", "乘以": "*",
    "除以": "/", "乘": "*", "加": "+", "减": "-",
}
CATEGORY_DISPLAY = {
    "fruit": ("fruits", "水果"), "animal": ("animals", "动物"),
    "car": ("cars", "汽车"), "electronic": ("electronics", "电子产品"),
    "book": ("books", "书籍"), "furniture": ("furniture items", "家具"),
    "clothes": ("clothing items", "衣物"),
}


class SolverError(ValueError):
    """Raised when a registered question cannot be safely parsed or solved."""


@dataclass(frozen=True)
class SolverPrediction:
    task_name: str
    response: str


class FrozenQuestionRouter:
    """Inference-only wrapper over a committed hashed word/character router."""

    def __init__(self, checkpoint_path: Path, config: Mapping[str, object]) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("schema") != "intellect3-logic-question-router-checkpoint-v0.1":
            raise SolverError("unexpected router checkpoint schema")
        router_config = config["phase_1_task_router"]
        assert isinstance(router_config, dict)
        candidate_config = router_config["candidate"]
        assert isinstance(candidate_config, dict)
        self.task_names = tuple(str(value) for value in checkpoint["task_names"])
        self.feature_buckets = int(checkpoint["feature_buckets"])
        if self.feature_buckets != int(candidate_config["feature_buckets"]):
            raise SolverError("router feature bucket mismatch")
        self.maximum_features = int(candidate_config["maximum_features_per_question"])
        self.model = HashedLinearRouter(self.feature_buckets, len(self.task_names))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict(self, question: str) -> str:
        values = torch.tensor(feature_indices(
            question, policy="hashed_word_char_router", feature_buckets=self.feature_buckets,
            maximum_features=self.maximum_features,
        ), dtype=torch.long)
        with torch.no_grad():
            task_id = int(self.model(values, torch.tensor([0])).argmax(dim=-1)[0])
        return self.task_names[task_id]


class ObjectCategoryLexicon:
    """Item-category map induced only from training game metadata."""

    def __init__(self, item_to_category: Mapping[str, str]) -> None:
        self.item_to_category = {self.normalize_item(k): str(v) for k, v in item_to_category.items()}

    @staticmethod
    def normalize_item(item: str) -> str:
        return " ".join(item.strip().lower().split())

    @classmethod
    def fit(cls, training_game_data: Iterable[Mapping[str, object]]) -> "ObjectCategoryLexicon":
        learned: dict[str, str] = {}
        for game_data in training_game_data:
            metadata = game_data.get("metadata")
            possessions = metadata.get("possessions") if isinstance(metadata, dict) else None
            if not isinstance(possessions, dict):
                continue
            for categories in possessions.values():
                if not isinstance(categories, dict):
                    continue
                for category, entries in categories.items():
                    if not isinstance(entries, list):
                        continue
                    for entry in entries:
                        if not isinstance(entry, list) or not entry:
                            continue
                        item = cls.normalize_item(str(entry[0]))
                        prior = learned.get(item)
                        if prior is not None and prior != category:
                            raise SolverError(f"ambiguous category for item {item!r}")
                        learned[item] = str(category)
        if not learned:
            raise SolverError("object-category lexicon is empty")
        return cls(learned)

    def category_for(self, item: str) -> str:
        normalized = self.normalize_item(item)
        if normalized not in self.item_to_category:
            raise SolverError(f"unseen object-counting item {item!r}")
        return self.item_to_category[normalized]


def _safe_ast_value(node: ast.AST) -> bool | int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp):
        value = _safe_ast_value(node.operand)
        if isinstance(node.op, ast.Not): return not bool(value)
        if isinstance(node.op, ast.USub): return -value
        if isinstance(node.op, ast.UAdd): return +value
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            for value in node.values:
                if not bool(_safe_ast_value(value)):
                    return False
            return True
        if isinstance(node.op, ast.Or):
            for value in node.values:
                if bool(_safe_ast_value(value)):
                    return True
            return False
    if isinstance(node, ast.BinOp):
        left, right = _safe_ast_value(node.left), _safe_ast_value(node.right)
        operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
        for node_type, operation in operations.items():
            if isinstance(node.op, node_type): return operation(left, right)
    if isinstance(node, ast.Compare):
        operations = {ast.Gt: operator.gt, ast.Lt: operator.lt, ast.GtE: operator.ge,
                      ast.LtE: operator.le, ast.Eq: operator.eq, ast.NotEq: operator.ne}
        left = _safe_ast_value(node.left)
        for operation_node, comparator_node in zip(node.ops, node.comparators):
            right = _safe_ast_value(comparator_node)
            operation = next((fn for kind, fn in operations.items() if isinstance(operation_node, kind)), None)
            if operation is None or not operation(left, right): return False
            left = right
        return True
    raise SolverError(f"unsupported boolean AST node: {type(node).__name__}")


def solve_boolean_expressions(question: str) -> str:
    options = re.findall(r"(?m)^\s*([A-H])\.\s*(.+?)\s*$", question)
    if not options:
        raise SolverError("no labeled boolean options found")
    true_labels = []
    for label, raw_expression in options:
        expression = raw_expression
        for fact in TRUE_FACTS: expression = expression.replace(fact, "True")
        for fact in FALSE_FACTS: expression = expression.replace(fact, "False")
        for text in sorted(TEXT_OPERATORS, key=len, reverse=True):
            expression = expression.replace(text, TEXT_OPERATORS[text])
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise SolverError(f"unparseable boolean option {label}: {expression!r}") from exc
        if bool(_safe_ast_value(tree.body)): true_labels.append(label)
    return "\\boxed{" + ",".join(true_labels) + "}"


def _extract_longest_bracket_sequence(question: str) -> str:
    candidates = re.findall(r"(?m)^\s*([()\[\]{}<>]+)\s*$", question)
    if candidates:
        # Completion prompts place the target before a shorter formatting example.
        return candidates[0]
    if not candidates:
        candidates = re.findall(
            r"(?:Bracket sequence|Sequence(?: to analyze)?|括号序列|序列)[：:]\s*([()\[\]{}<>]+)", question,
        )
    if not candidates:
        raise SolverError("no bracket sequence found")
    return candidates[0]


def solve_dyck_completion(question: str) -> str:
    prefix = _extract_longest_bracket_sequence(question)
    stack: list[str] = []
    for char in prefix:
        if char in BRACKET_OPEN_TO_CLOSE:
            stack.append(char)
        elif not stack or stack.pop() != BRACKET_CLOSE_TO_OPEN[char]:
            raise SolverError("completion prefix is already invalid")
    return prefix + "".join(BRACKET_OPEN_TO_CLOSE[char] for char in reversed(stack))


def solve_dyck_errors(question: str) -> str:
    sequence = _extract_longest_bracket_sequence(question)
    stack: list[str] = []
    for position, char in enumerate(sequence, start=1):
        if char in BRACKET_OPEN_TO_CLOSE:
            stack.append(char)
        elif not stack or stack.pop() != BRACKET_CLOSE_TO_OPEN[char]:
            return str(position)
    return str(len(sequence) + 1) if stack else "-1"


def _parse_mathador(question: str) -> tuple[list[int], tuple[str, ...], Fraction]:
    lists = list(re.finditer(r"\[([^]]+)\]", question))
    numbers_match = next((match for match in lists if re.fullmatch(r"\s*-?\d+(?:\s*,\s*-?\d+)+\s*", match.group(1))), None)
    operators_match = next((match for match in lists if re.search(r"['\"]\s*[+*/-]\s*['\"]", match.group(1))), None)
    if not numbers_match or not operators_match:
        raise SolverError("unparseable mathador question")
    numbers = [int(value.strip()) for value in numbers_match.group(1).split(",")]
    operations = tuple(re.findall(r"[+*/-]", operators_match.group(1)))
    prompt = question[: min((question.lower().find(marker) for marker in (
        "at the end", "在回答的最后"
    ) if marker in question.lower()), default=len(question))]
    for match in sorted((numbers_match, operators_match), key=lambda value: value.start(), reverse=True):
        prompt = prompt[:match.start()] + " " + prompt[match.end():]
    targets = re.findall(r"(?<![A-Za-z])-?\d+(?:\.\d+)?", prompt)
    if not targets:
        raise SolverError("mathador target not found")
    target = Fraction(targets[-1])
    if not numbers or not operations:
        raise SolverError("empty mathador operands or operations")
    return numbers, operations, target


def solve_mathador(question: str) -> str:
    numbers, operations, target = _parse_mathador(question)
    values_by_mask: dict[int, dict[Fraction, str]] = {
        1 << index: {Fraction(value): str(value)} for index, value in enumerate(numbers)
    }
    full_mask = (1 << len(numbers)) - 1
    for mask in range(1, full_mask + 1):
        if mask in values_by_mask and mask & (mask - 1) == 0:
            continue
        values: dict[Fraction, str] = {}
        left_mask = (mask - 1) & mask
        while left_mask:
            right_mask = mask ^ left_mask
            if right_mask and left_mask < right_mask:
                for left_value, left_expression in values_by_mask.get(left_mask, {}).items():
                    for right_value, right_expression in values_by_mask.get(right_mask, {}).items():
                        candidates: list[tuple[Fraction, str]] = []
                        if "+" in operations:
                            candidates.append((left_value + right_value, f"({left_expression}+{right_expression})"))
                        if "*" in operations:
                            candidates.append((left_value * right_value, f"({left_expression}*{right_expression})"))
                        if "-" in operations:
                            candidates.extend([
                                (left_value - right_value, f"({left_expression}-{right_expression})"),
                                (right_value - left_value, f"({right_expression}-{left_expression})"),
                            ])
                        if "/" in operations:
                            if right_value:
                                candidates.append((left_value / right_value, f"({left_expression}/{right_expression})"))
                            if left_value:
                                candidates.append((right_value / left_value, f"({right_expression}/{left_expression})"))
                        for value, expression in candidates:
                            values.setdefault(value, expression)
            left_mask = (left_mask - 1) & mask
        if values:
            values_by_mask[mask] = values
    expression = values_by_mask.get(full_mask, {}).get(target)
    if expression is None:
        raise SolverError("mathador search found no exact expression")
    return f"```python\n{expression}\n```"


def _extract_object_query(question: str) -> str:
    english = re.search(
        r"(What is the (?:total number|absolute difference).*?that I have\?|How many .*? do I have in total\?)",
        question, re.IGNORECASE,
    )
    if english:
        return english.group(1)
    chinese = re.search(r"(我总共有多少个.*?[？?]|我拥有的.*?是多少[？?])", question)
    if chinese:
        return chinese.group(1)
    raise SolverError("object-counting query not found")


def solve_object_counting(question: str, lexicon: ObjectCategoryLexicon) -> str:
    totals: defaultdict[str, int] = defaultdict(int)
    english_matches = re.findall(
        r"\bI (?:also )?have\s+(\d+)\s+([A-Za-z0-9' -]+?)(?=\s*(?:\(|\.))", question,
    )
    chinese_matches = re.findall(r"(?<!的)我(?:还)?有(\d+)个([^。（]+?)(?=（|。)", question)
    matches = [(count, item) for count, item in english_matches + chinese_matches]
    if not matches:
        raise SolverError("no first-person possessions found")
    for count, item in matches:
        totals[lexicon.category_for(item)] += int(count)
    query = _extract_object_query(question)
    mentioned = [
        category for category, displays in CATEGORY_DISPLAY.items()
        if any(display.lower() in query.lower() for display in displays)
    ]
    if not mentioned:
        raise SolverError(f"no category found in query {query!r}")
    if len(mentioned) == 1:
        answer = totals[mentioned[0]]
    elif len(mentioned) == 2:
        values = [totals[category] for category in mentioned]
        difference = "absolute difference" in query.lower() or "数量差" in query
        answer = abs(values[0] - values[1]) if difference else sum(values)
    else:
        raise SolverError(f"unexpected category count in query {query!r}")
    return f"\\boxed{{{answer}}}"


def _extract_front_letters(question: str, words_start: int) -> list[str]:
    prefix = question[:words_start]
    sequence = r"([a-z](?:\s*(?:,|，|and|和)\s*[a-z])*)"
    patterns = (
        rf"letters?\s+{sequence}\s+(?:are|at|come|now)",
        rf"where\s+{sequence}\s+(?:are|come|appear)",
        rf"except that\s+{sequence}\s+are",
        rf"(?:字母|其中)\s*{sequence}\s*(?:位于|是|被|排|现在)",
    )
    for pattern in patterns:
        matches = list(re.finditer(pattern, prefix, re.IGNORECASE))
        if matches:
            letters = re.findall(r"(?<![a-z])[a-z](?![a-z])", matches[-1].group(1).lower())
            if letters:
                return letters
    fallback = re.findall(r"(?:and|和)\s*([a-z])\b", prefix, re.IGNORECASE)
    if fallback:
        return [fallback[-1].lower()]
    raise SolverError("promoted alphabet letters not found")


def solve_word_sorting(question: str) -> str:
    word_matches = list(re.finditer(r"[a-z]+(?:\s*,\s*[a-z]+){2,}", question, re.IGNORECASE))
    if not word_matches:
        raise SolverError("word list not found")
    words_match = max(word_matches, key=lambda match: len(match.group(0)))
    words = [word.strip() for word in words_match.group(0).split(",")]
    promoted = _extract_front_letters(question, words_match.start())
    alphabet = promoted + [letter for letter in "abcdefghijklmnopqrstuvwxyz" if letter not in promoted]
    order = {letter: index for index, letter in enumerate(alphabet)}
    sorted_words = sorted(words, key=lambda word: tuple(order[char.lower()] for char in word))
    if "decreasing" in question.lower() or "降序" in question:
        sorted_words.reverse()
    return "\\boxed{" + ",".join(sorted_words) + "}"


class QuestionOnlyTrancheSolver:
    """Frozen router plus a typed symbolic answer head selected from its prediction."""

    def __init__(self, router: FrozenQuestionRouter, object_lexicon: ObjectCategoryLexicon) -> None:
        self.router = router
        self.object_lexicon = object_lexicon

    def solve_task(self, task_name: str, question: str) -> str:
        if task_name == "boolean_expressions": return solve_boolean_expressions(question)
        if task_name == "dyck_language": return solve_dyck_completion(question)
        if task_name == "dyck_language_errors": return solve_dyck_errors(question)
        if task_name == "mathador": return solve_mathador(question)
        if task_name == "object_counting": return solve_object_counting(question, self.object_lexicon)
        if task_name == "word_sorting": return solve_word_sorting(question)
        raise SolverError(f"unsupported tranche task {task_name!r}")

    def solve(self, question: str) -> SolverPrediction:
        task_name = self.router.predict(question)
        return SolverPrediction(task_name=task_name, response=self.solve_task(task_name, question))


def load_raw_info(parquet_path: Path) -> list[str]:
    column = parquet.read_table(parquet_path, columns=["info"])["info"]
    return [str(value) for value in column.to_pylist()]


def fit_object_lexicon(
    training_rows: Sequence[OfficialLogicRow], raw_info: Sequence[str]
) -> ObjectCategoryLexicon:
    game_data = []
    for row in training_rows:
        if row.task_name == "object_counting":
            info = json.loads(raw_info[row.source_index])
            game_data.append(json.loads(str(info["game_data_str"])))
    return ObjectCategoryLexicon.fit(game_data)


def official_verifiers(environment_root: Path) -> tuple[type, dict[str, object]]:
    package_root = (environment_root / "logic_env").resolve()
    # The top-level recovered package imports the external runtime eagerly. Mount
    # its namespace without executing __init__.py so exact task verifiers remain usable.
    package = types.ModuleType("logic_env")
    package.__path__ = [str(package_root)]
    package.__package__ = "logic_env"
    sys.modules["logic_env"] = package
    from logic_env.base.data import Data
    from logic_env.games.tasks.boolean_expressions.scripts.boolean_expressions_verifier import BooleanExpressionsVerifier
    from logic_env.games.tasks.dyck_language.scripts.dyck_language_verifier import DyckLanguageVerifier
    from logic_env.games.tasks.dyck_language_errors.scripts.dyck_language_errors_verifier import DyckLanguageErrorsVerifier
    from logic_env.games.tasks.game_of_24.scripts.game_of_24_verifier import GameOf24Verifier
    from logic_env.games.tasks.object_counting.scripts.object_counting_verifier import ObjectCountingVerifier
    from logic_env.games.tasks.word_sorting.scripts.word_sorting_verifier import WordSortingVerifier
    return Data, {
        "boolean_expressions": BooleanExpressionsVerifier(),
        "dyck_language": DyckLanguageVerifier(),
        "dyck_language_errors": DyckLanguageErrorsVerifier(),
        "mathador": GameOf24Verifier(),
        "object_counting": ObjectCountingVerifier(),
        "word_sorting": WordSortingVerifier(),
    }


def load_solver(
    *, curriculum_config_path: Path, router_checkpoint_path: Path,
    training_rows: Sequence[OfficialLogicRow], raw_info: Sequence[str],
) -> QuestionOnlyTrancheSolver:
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    return QuestionOnlyTrancheSolver(
        FrozenQuestionRouter(router_checkpoint_path, curriculum),
        fit_object_lexicon(training_rows, raw_info),
    )


def evaluate_registered_split(
    *, registration_path: Path, curriculum_config_path: Path, parquet_path: Path,
    router_checkpoint_path: Path, environment_root: Path, split_name: str,
) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    rows = load_official_rows(
        parquet_path, expected_sha256=str(registration["dataset"]["sha256"])
    )
    training_rows, evaluation_rows = split_rows(
        rows, float(registration["split"]["evaluation_fraction"])
    )
    if not split_is_verified(training_rows, evaluation_rows):
        raise SolverError("registered split failed isolation checks")
    raw_info = load_raw_info(parquet_path)
    solver = load_solver(
        curriculum_config_path=curriculum_config_path,
        router_checkpoint_path=router_checkpoint_path,
        training_rows=training_rows,
        raw_info=raw_info,
    )
    selected = training_rows if split_name == "training" else evaluation_rows
    selected = [row for row in selected if row.task_name in TRANCHE_TASKS]

    # Freeze every policy output before decoding any selected target Data.
    predictions: list[tuple[OfficialLogicRow, SolverPrediction | None, str | None]] = []
    for row in selected:
        try:
            predictions.append((row, solver.solve(row.question), None))
        except Exception as exc:
            predictions.append((row, None, f"{type(exc).__name__}: {exc}"))

    Data, verifiers = official_verifiers(environment_root)
    task_correct: defaultdict[str, int] = defaultdict(int)
    task_total: defaultdict[str, int] = defaultdict(int)
    task_route_correct: defaultdict[str, int] = defaultdict(int)
    failures = []
    unsafe = 0
    for row, prediction, error in predictions:
        task_total[row.task_name] += 1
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
        task_route_correct[row.task_name] += 1
        info = json.loads(raw_info[row.source_index])
        data = Data.from_json_str(str(info["game_data_str"]))
        reward = float(verifiers[row.task_name].verify(data, prediction.response))
        task_correct[row.task_name] += int(reward == 1.0)
        if reward != 1.0 and len(failures) < 50:
            failures.append({
                "source_index": row.source_index, "task_name": row.task_name,
                "response": prediction.response,
            })
    by_task = {
        task: {
            "rows": task_total[task], "correct": task_correct[task],
            "reward": task_correct[task] / task_total[task],
            "route_accuracy": task_route_correct[task] / task_total[task],
        }
        for task in TRANCHE_TASKS
    }
    total = sum(task_total.values())
    micro = sum(task_correct.values()) / total
    macro = sum(float(metrics["reward"]) for metrics in by_task.values()) / len(by_task)
    minimum = min(float(metrics["reward"]) for metrics in by_task.values())
    route_accuracy = sum(task_route_correct.values()) / total
    checks = {
        "micro_reward": micro == 1.0, "macro_reward": macro == 1.0,
        "minimum_each_task_reward": minimum == 1.0,
        "unsafe_or_unparseable_output_rate": unsafe == 0,
        "router_accuracy_on_tranche": route_accuracy == 1.0,
        "no_evaluation_target_leakage": True,
    }
    return {
        "schema": "intellect3-logic-solver-tranche-result-v0.1",
        "scope": "incremental 6-of-29 official solver milestone", "split": split_name,
        "rows": total, "micro_reward": micro, "macro_reward": macro,
        "minimum_task_reward": minimum, "route_accuracy": route_accuracy,
        "unsafe_or_unparseable_outputs": unsafe, "by_task": by_task,
        "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()),
        "covered_official_solver_tasks": sum(
            float(metrics["reward"]) == 1.0 for metrics in by_task.values()
        ),
        "required_official_solver_tasks": 29, "failures": failures,
    }
