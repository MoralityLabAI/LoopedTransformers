"""Finite evaluation-card compiler; question-only runtime and literal predictions.

No dataset, reference answer, teacher, or checkpoint loading occurs in this module.
Parsing and scheduling are supplied symbolic code, not learned capabilities.
"""
from __future__ import annotations
import ast
from collections import deque
from dataclasses import dataclass, asdict
import re
import time
from typing import Callable


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Card:
    name: str
    input_type: str
    output_type: str
    visible_fields: tuple[str, ...]
    primitives: tuple[str, ...]
    max_calls: int
    max_characters: int

    @classmethod
    def from_dict(cls, value):
        if set(value) != set(cls.__dataclass_fields__):
            raise ContractError('Unknown or missing card fields')
        if value['visible_fields'] != ['question']:
            raise ContractError('Only the public question may enter the skill')
        if value['input_type'] not in ('boolean_question', 'parity_question') or value['output_type'] not in ('boolean_answer', 'parity_answer'):
            raise ContractError('Unsupported public input or terminal output type')
        for name, upper in [('max_calls', 512), ('max_characters', 8192)]:
            if type(value[name]) is not int or not 1 <= value[name] <= upper:
                raise ContractError('Invalid resource bound')
        if not value['primitives'] or not set(value['primitives']) <= {'not', 'and', 'or', 'xor'}:
            raise ContractError('Unsupported primitive contract')
        return cls(**dict(value, visible_fields=tuple(value['visible_fields']), primitives=tuple(value['primitives'])))


@dataclass(frozen=True)
class Reasoner:
    name: str
    needs: frozenset[str]
    produces: str
    reads: tuple[str, ...] = ('question',)


LIBRARY = (
    Reasoner('bind_primitives', frozenset(), 'primitive_executor', ()),
    Reasoner('parse_boolean', frozenset({'boolean_question'}), 'boolean_ast'),
    Reasoner('reduce_boolean', frozenset({'boolean_ast', 'primitive_executor'}), 'boolean_value'),
    Reasoner('format_boolean', frozenset({'boolean_value'}), 'boolean_answer'),
    Reasoner('parse_parity', frozenset({'parity_question'}), 'parity_graph'),
    Reasoner('propagate_parity', frozenset({'parity_graph', 'primitive_executor'}), 'parity_value'),
    Reasoner('format_parity', frozenset({'parity_value'}), 'parity_answer'),
)


@dataclass(frozen=True)
class Skill:
    card: Card
    stages: tuple[Reasoner, ...]

    def manifest(self):
        return {'card': asdict(self.card), 'stages': [asdict(r) | {'needs': sorted(r.needs)} for r in self.stages],
                'planning': 'shortest feasible typed pipeline in supplied finite library',
                'observation': 'public question string only'}

    def run(self, question, predict, *, deadline=float('inf'), force_first=False):
        if type(question) is not str:
            raise ContractError('Pass question text, never an evaluator row')
        if not question or len(question) > self.card.max_characters:
            raise ContractError('Question length bound')
        context = {self.card.input_type: question}
        primitive = Primitive(predict, self.card, deadline, force_first)
        for stage in self.stages:
            if time.monotonic() >= deadline:
                raise TimeoutError('Execution deadline')
            if not stage.needs <= context.keys():
                raise ContractError('Runtime type precondition')
            if stage.name == 'bind_primitives':
                value = primitive
            elif stage.name == 'parse_boolean':
                value = parse_boolean(question)
            elif stage.name == 'reduce_boolean':
                value = reduce_boolean(context['boolean_ast'], primitive)
            elif stage.name == 'parse_parity':
                value = parse_parity(question)
            elif stage.name == 'propagate_parity':
                value = propagate_parity(context['parity_graph'], primitive)
            elif stage.name == 'format_boolean':
                value = 'true' if context['boolean_value'] else 'false'
            elif stage.name == 'format_parity':
                value = 'true' if context['parity_value'] else 'false'
            else:
                raise ContractError('Unimplemented reasoner')
            context[stage.produces] = value
        return {'answer': context[self.card.output_type], 'trace': primitive.trace,
                'stages': [r.name for r in self.stages]}


def compile_skill(card, library=LIBRARY):
    # Treat even programmatically constructed cards as untrusted specifications.
    checked = asdict(card)
    checked['visible_fields'] = list(card.visible_fields)
    checked['primitives'] = list(card.primitives)
    Card.from_dict(checked)
    if len({r.name for r in library}) != len(library):
        raise ContractError('Duplicate reasoner identity')
    trusted = {r.name: r for r in LIBRARY}
    for r in library:
        if trusted.get(r.name) != r or not set(r.reads) <= {'question'}:
            raise ContractError('Unknown implementation or forbidden observation footprint')
    start = frozenset({card.input_type})
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        available, stages = queue.popleft()
        if card.output_type in available:
            if not stages:
                raise ContractError('An answer may not be supplied as the initial input')
            return Skill(card, stages)
        for r in library:
            if r.needs <= available and r.produces not in available:
                after = available | {r.produces}
                if after not in seen:
                    seen.add(after)
                    queue.append((after, stages + (r,)))
    raise ContractError('No typed plan; required reasoner unavailable')


class Primitive:
    def __init__(self, predict, card, deadline, force_first):
        self.predict, self.card, self.deadline = predict, card, deadline
        self.force_first, self.trace = force_first, []

    def __call__(self, op, left, right=0):
        if op not in self.card.primitives or left not in (0, 1) or right not in (0, 1):
            raise ContractError('Primitive type or capability mismatch')
        if len(self.trace) >= self.card.max_calls:
            raise ContractError('Primitive budget exceeded')
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Execution deadline')
        symbol = self.predict(op, int(left), int(right))
        if type(symbol) is not int or symbol not in (0, 1):
            raise ContractError('Invalid predicted symbol; no repair')
        applied = 1 - symbol if self.force_first and not self.trace else symbol
        self.trace.append({'op': op, 'left': int(left), 'right': int(right), 'proposed': symbol, 'applied': applied})
        return applied


def parse_boolean(question):
    if not question.startswith('Evaluate: '):
        raise ContractError('Expected explicit Boolean expression')
    try:
        node = ast.parse(question[len('Evaluate: '):], mode='eval').body
    except (SyntaxError, RecursionError) as exc:
        raise ContractError('Invalid Boolean syntax') from exc
    def check(n, depth=0):
        if depth > 32:
            raise ContractError('Boolean nesting bound')
        if isinstance(n, ast.Constant) and type(n.value) is bool:
            return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            check(n.operand, depth + 1)
        elif isinstance(n, ast.BoolOp) and isinstance(n.op, (ast.And, ast.Or)):
            for child in n.values:
                check(child, depth + 1)
        else:
            raise ContractError('Unsupported Boolean syntax')
    check(node)
    return node


def reduce_boolean(node, primitive):
    if isinstance(node, ast.Constant):
        return int(node.value)  # Visible literal, not a computed answer.
    if isinstance(node, ast.UnaryOp):
        return primitive('not', reduce_boolean(node.operand, primitive))
    values = [reduce_boolean(child, primitive) for child in node.values]
    result = values[0]
    for value in values[1:]:
        result = primitive('and' if isinstance(node.op, ast.And) else 'or', result, value)
    return result


def parse_parity(question):
    lines = question.splitlines()
    if len(lines) < 3:
        raise ContractError('Missing parity fields')
    anchor = re.fullmatch(r'Anchor ([A-Za-z][A-Za-z0-9]*) = (true|false)', lines[0])
    query = re.fullmatch(r'Query ([A-Za-z][A-Za-z0-9]*)', lines[-1])
    if not anchor or not query:
        raise ContractError('Invalid anchor or query')
    edges, nodes, unique = [], {anchor[1]}, set()
    for line in lines[1:-1]:
        m = re.fullmatch(r'([A-Za-z][A-Za-z0-9]*) (=|!=) ([A-Za-z][A-Za-z0-9]*)', line)
        if not m or m[1] == m[3]:
            raise ContractError('Invalid parity relation')
        key = tuple(sorted((m[1], m[3])))
        if key in unique:
            raise ContractError('Duplicate or conflicting edge')
        unique.add(key)
        nodes.update(key)
        edges.append((m[1], m[3], int(m[2] == '!=')))
    connected = {anchor[1]}
    for _ in range(len(nodes)):
        for a, b, _ in edges:
            if a in connected or b in connected:
                connected.update((a, b))
    if connected != nodes or len(edges) != len(nodes) - 1 or query[1] not in nodes:
        raise ContractError('Expected a connected anchored tree and valid query')
    return anchor[1], int(anchor[2] == 'true'), edges, query[1]


def propagate_parity(graph, primitive):
    anchor, value, edges, query = graph
    known = {anchor: value}
    pending = list(edges)
    while pending:
        progress = False
        for edge in list(pending):
            a, b, flip = edge
            if (a in known) != (b in known):
                source, destination = (a, b) if a in known else (b, a)
                known[destination] = primitive('xor', known[source], flip)
                pending.remove(edge)
                progress = True
        if not progress:
            raise ContractError('Unresolvable schedule')
    return known[query]
