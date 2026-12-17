"""A small typed tensor IR with an inspectable reverse-program transform.

The derivative compiler emits straight-line tensor instructions. Its NumPy
executor has no dependency on an autodiff runtime. Automating this transform
is source-transformation automatic differentiation. Shapes are concrete, all
matmul operands are matrices, and values use float32 or float64. Randomness is
an explicit input, so a replay uses exactly the same realized mask.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TensorType:
    shape: tuple[int, ...]
    dtype: str = "float64"

    def __post_init__(self) -> None:
        shape = tuple(self.shape)
        if any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError("tensor dimensions must be positive integers")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("only float32 and float64 are supported")
        object.__setattr__(self, "shape", shape)

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * np.dtype(self.dtype).itemsize

    def to_dict(self) -> dict[str, Any]:
        return {"shape": list(self.shape), "dtype": self.dtype}


def _attrs_copy(attrs: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(
        {k: tuple(v) if isinstance(v, list) else v for k, v in attrs.items()}
    )


@dataclass(frozen=True)
class Node:
    name: str
    op: str
    inputs: tuple[str, ...]
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name.startswith("@"):
            raise ValueError("node names must be nonempty and may not start with @")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "attrs", _attrs_copy(self.attrs))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op,
            "inputs": list(self.inputs),
            "attrs": dict(self.attrs),
        }


def _axes(axis: Any, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    raw = (axis,) if isinstance(axis, int) else tuple(axis)
    if any(type(a) is not int or not -ndim <= a < ndim for a in raw):
        raise ValueError("reduction axis is out of bounds")
    axes = tuple(a % ndim for a in raw)
    if len(set(axes)) != len(axes):
        raise ValueError("duplicate reduction axes")
    return axes


def _infer(node: Node, types: Mapping[str, TensorType]) -> TensorType:
    arities = {
        "add": 2,
        "multiply": 2,
        "matmul": 2,
        "tanh": 1,
        "relu": 1,
        "softmax": 1,
        "transpose": 1,
        "sum": 1,
        "scale": 1,
        "reshape": 1,
        "identity": 1,
    }
    if node.op not in arities:
        raise ValueError(f"unsupported primitive {node.op!r}")
    if len(node.inputs) != arities[node.op]:
        raise ValueError(f"wrong arity for {node.op}")
    if any(name not in types for name in node.inputs):
        raise ValueError(f"unknown or forward-referenced input in {node.name}")
    args = [types[name] for name in node.inputs]
    if any(t.dtype != args[0].dtype for t in args):
        raise TypeError(
            "mixed primitive dtypes require an explicit conversion outside this IR"
        )
    dtype, shape = args[0].dtype, args[0].shape
    allowed_attrs = {
        "softmax": {"axis"},
        "transpose": {"axes"},
        "sum": {"axis", "keepdims"},
        "scale": {"factor"},
        "reshape": {"shape"},
    }.get(node.op, set())
    if set(node.attrs) - allowed_attrs:
        raise ValueError(f"unknown attributes for {node.op}")
    if node.op in {"add", "multiply"}:
        shape = np.broadcast_shapes(args[0].shape, args[1].shape)
    elif node.op == "matmul":
        a, b = args
        if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
            raise ValueError("matmul requires compatible rank-two operands")
        shape = (a.shape[0], b.shape[1])
    elif node.op == "transpose":
        axes = tuple(node.attrs.get("axes", tuple(reversed(range(len(shape))))))
        if any(type(a) is not int for a in axes) or sorted(axes) != list(
            range(len(shape))
        ):
            raise ValueError("transpose axes must be a permutation")
        shape = tuple(shape[a] for a in axes)
    elif node.op == "sum":
        axes = _axes(node.attrs.get("axis"), len(shape))
        keepdims = node.attrs.get("keepdims", False)
        if type(keepdims) is not bool:
            raise TypeError("keepdims must be a bool")
        shape = (
            tuple(1 if i in axes else d for i, d in enumerate(shape))
            if keepdims
            else tuple(d for i, d in enumerate(shape) if i not in axes)
        )
    elif node.op == "softmax":
        axis = node.attrs.get("axis", -1)
        if type(axis) is not int or not -len(shape) <= axis < len(shape):
            raise ValueError("softmax requires a valid non-scalar axis")
    elif node.op == "scale":
        factor = node.attrs.get("factor")
        if not isinstance(factor, (int, float)) or not math.isfinite(factor):
            raise ValueError("scale requires a finite numeric factor")
    elif node.op == "reshape":
        target = TensorType(tuple(node.attrs.get("shape", ())), dtype)
        if math.prod(shape) != math.prod(target.shape):
            raise ValueError("reshape must preserve the number of elements")
        shape = target.shape
    return TensorType(tuple(shape), dtype)


@dataclass(frozen=True)
class Program:
    inputs: Mapping[str, TensorType]
    nodes: tuple[Node, ...]
    output: str

    def __post_init__(self) -> None:
        inputs = dict(self.inputs)
        if any(not isinstance(k, str) or not k or k.startswith("@") for k in inputs):
            raise ValueError("input names must be nonempty and may not start with @")
        if any(not isinstance(t, TensorType) for t in inputs.values()):
            raise TypeError("every input must have a TensorType")
        object.__setattr__(self, "inputs", MappingProxyType(inputs))
        object.__setattr__(self, "nodes", tuple(self.nodes))
        types = dict(inputs)
        for node in self.nodes:
            if node.name in types:
                raise ValueError(f"duplicate value name {node.name!r}")
            types[node.name] = _infer(node, types)
        if self.output not in types:
            raise ValueError("program output is undefined")
        object.__setattr__(self, "_types", MappingProxyType(types))

    @property
    def types(self) -> Mapping[str, TensorType]:
        return self._types

    @property
    def output_type(self) -> TensorType:
        return self.types[self.output]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "catloop.ir.v1",
            "inputs": {k: v.to_dict() for k, v in self.inputs.items()},
            "nodes": [n.to_dict() for n in self.nodes],
            "output": self.output,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Program:
        if (
            set(data) != {"schema", "inputs", "nodes", "output"}
            or data["schema"] != "catloop.ir.v1"
        ):
            raise ValueError("invalid IR schema")
        inputs = {
            k: TensorType(tuple(v["shape"]), v["dtype"])
            for k, v in data["inputs"].items()
        }
        nodes = tuple(
            Node(n["name"], n["op"], tuple(n["inputs"]), n.get("attrs", {}))
            for n in data["nodes"]
        )
        return cls(inputs, nodes, data["output"])

    @property
    def sha256(self) -> str:
        raw = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(raw.encode()).hexdigest()


class Builder:
    """Construct a graph while checking each primitive's concrete tensor type."""

    def __init__(self) -> None:
        self.inputs: dict[str, TensorType] = {}
        self.nodes: list[Node] = []
        self.types: dict[str, TensorType] = {}

    def input(self, name: str, shape: Sequence[int], dtype: str = "float64") -> str:
        if name in self.types or not name or name.startswith("@"):
            raise ValueError("invalid or duplicate input name")
        spec = TensorType(tuple(shape), dtype)
        self.inputs[name] = self.types[name] = spec
        return name

    def op(self, op: str, *inputs: str, name: str | None = None, **attrs: Any) -> str:
        name = f"n{len(self.nodes)}" if name is None else name
        if name in self.types:
            raise ValueError("duplicate value name")
        node = Node(name, op, tuple(inputs), attrs)
        self.types[name] = _infer(node, self.types)
        self.nodes.append(node)
        return name

    def finish(self, output: str) -> Program:
        return Program(self.inputs, tuple(self.nodes), output)


def _checked(value: Any, spec: TensorType, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != spec.shape:
        raise ValueError(f"{name}: expected shape {spec.shape}, got {array.shape}")
    if array.dtype != np.dtype(spec.dtype):
        raise TypeError(f"{name}: expected {spec.dtype}, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: non-finite values")
    return array


def _primitive(op: str, args: list[np.ndarray], attrs: Mapping[str, Any]) -> np.ndarray:
    a = args[0]
    if op == "add":
        result = a + args[1]
    elif op == "multiply":
        result = a * args[1]
    elif op == "matmul":
        result = a @ args[1]
    elif op == "tanh":
        result = np.tanh(a)
    elif op == "relu":
        result = np.maximum(a, 0)
    elif op == "transpose":
        result = np.transpose(a, attrs.get("axes"))
    elif op == "sum":
        axis = attrs.get("axis")
        result = np.sum(
            a,
            axis=tuple(axis) if isinstance(axis, list) else axis,
            keepdims=attrs.get("keepdims", False),
        )
    elif op == "softmax":
        axis = attrs.get("axis", -1)
        z = np.exp(a - np.max(a, axis=axis, keepdims=True))
        result = z / np.sum(z, axis=axis, keepdims=True)
    elif op == "scale":
        result = a * attrs["factor"]
    elif op == "reshape":
        result = np.reshape(a, attrs["shape"])
    elif op == "identity":
        result = a
    elif op == "sum_to_shape":
        target = tuple(attrs["shape"])
        axes = tuple(range(a.ndim - len(target))) + tuple(
            a.ndim - len(target) + i
            for i, d in enumerate(target)
            if d == 1 and a.shape[a.ndim - len(target) + i] != 1
        )
        result = np.sum(a, axis=axes, keepdims=True).reshape(target)
    elif op == "broadcast_to":
        result = np.broadcast_to(a, attrs["shape"])
    elif op == "one_minus_square":
        result = 1 - a * a
    elif op == "positive_mask":
        result = (a > 0).astype(a.dtype)
    else:
        raise ValueError(f"unsupported executor instruction {op!r}")
    return np.asarray(result)


def _execute(
    program: Program, feeds: Mapping[str, Any], save: set[str]
) -> dict[str, np.ndarray]:
    if set(feeds) != set(program.inputs):
        raise ValueError(f"feed keys mismatch; expected {sorted(program.inputs)}")
    values = {
        name: _checked(feeds[name], spec, name) for name, spec in program.inputs.items()
    }
    uses = Counter(name for node in program.nodes for name in node.inputs)
    for node in program.nodes:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _primitive(node.op, [values[k] for k in node.inputs], node.attrs)
        values[node.name] = _checked(result, program.types[node.name], node.name)
        for key in node.inputs:
            uses[key] -= 1
            if uses[key] == 0 and key not in save:
                values.pop(key, None)
        if uses[node.name] == 0 and node.name not in save:
            values.pop(node.name, None)
    return {name: values[name] for name in save}


def evaluate(program: Program, feeds: Mapping[str, Any]) -> np.ndarray:
    """Evaluate with forward liveness cleanup; return the output tensor."""
    return _execute(program, feeds, {program.output})[program.output]


@dataclass(frozen=True)
class ReverseInstruction:
    name: str
    op: str
    inputs: tuple[str, ...]
    type: TensorType
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "attrs", _attrs_copy(self.attrs))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op,
            "inputs": list(self.inputs),
            "type": self.type.to_dict(),
            "attrs": dict(self.attrs),
        }


@dataclass(frozen=True)
class ReverseProgram:
    primal: Program
    instructions: tuple[ReverseInstruction, ...]
    gradients: Mapping[str, str | None]
    saved_primals: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "catloop.reverse.v1",
            "primal_sha256": self.primal.sha256,
            "seed": "@seed",
            "saved_primals": list(self.saved_primals),
            "instructions": [i.to_dict() for i in self.instructions],
            "gradients": dict(self.gradients),
        }

    @property
    def tape_nbytes(self) -> int:
        """Logical saved tensors; includes input references and excludes executor scratch."""
        return sum(self.primal.types[name].nbytes for name in self.saved_primals)

    def run(self, feeds: Mapping[str, Any], seed: Any) -> dict[str, np.ndarray]:
        seed_array = _checked(seed, self.primal.output_type, "cotangent seed")
        tape = _execute(self.primal, feeds, set(self.saved_primals))
        return self.run_with_tape(tape, seed_array)

    def run_with_tape(
        self, tape: Mapping[str, Any], seed: Any
    ) -> dict[str, np.ndarray]:
        """Run a compiled pullback on an unchanged tape from evaluate_with_tape.

        The caller owns snapshot/replay discipline. This method validates types
        and finiteness, but cannot prove a supplied tape belongs to its primal.
        """
        if set(tape) != set(self.saved_primals):
            raise ValueError("reverse tape keys do not match the compiled plan")
        values = {"@seed": _checked(seed, self.primal.output_type, "cotangent seed")}
        values.update(
            {
                f"@p:{name}": _checked(value, self.primal.types[name], f"tape:{name}")
                for name, value in tape.items()
            }
        )
        uses = Counter(
            k for instruction in self.instructions for k in instruction.inputs
        )
        retained = {k for k in self.gradients.values() if k is not None}
        for instruction in self.instructions:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                result = _primitive(
                    instruction.op,
                    [values[k] for k in instruction.inputs],
                    instruction.attrs,
                )
            values[instruction.name] = _checked(
                result, instruction.type, instruction.name
            )
            for key in instruction.inputs:
                uses[key] -= 1
                if uses[key] == 0 and key not in retained:
                    values.pop(key, None)
        return {
            name: np.zeros(spec.shape, dtype=spec.dtype)
            if self.gradients[name] is None
            else values[self.gradients[name]].copy()
            for name, spec in self.primal.inputs.items()
        }


def compile_reverse(program: Program) -> ReverseProgram:
    """Compile tensor VJP rules and explicit additive fanout accumulation.

    Each saved primal has an @p: reference. Reverse temporaries have @r names.
    Repeated uses of one parameter generate add instructions before its result
    is returned. ReLU uses derivative zero at the nondifferentiable origin.
    """
    instructions: list[ReverseInstruction] = []
    bars: dict[str, str] = {program.output: "@seed"}
    saved: set[str] = set()

    def primal(name: str) -> str:
        saved.add(name)
        return f"@p:{name}"

    def emit(op: str, args: tuple[str, ...], spec: TensorType, **attrs: Any) -> str:
        name = f"@r{len(instructions)}"
        instructions.append(ReverseInstruction(name, op, args, spec, attrs))
        return name

    def accum(name: str, term: str) -> None:
        bars[name] = (
            emit("add", (bars[name], term), program.types[name])
            if name in bars
            else term
        )

    for node in reversed(program.nodes):
        if node.name not in bars:
            continue
        g = bars[node.name]
        specs = [program.types[name] for name in node.inputs]
        outspec = program.types[node.name]
        if node.op in {"add", "multiply"}:
            for index, name in enumerate(node.inputs):
                term = (
                    g
                    if node.op == "add"
                    else emit("multiply", (g, primal(node.inputs[1 - index])), outspec)
                )
                if specs[index].shape != outspec.shape:
                    term = emit(
                        "sum_to_shape", (term,), specs[index], shape=specs[index].shape
                    )
                accum(name, term)
        elif node.op == "matmul":
            left, right = node.inputs
            lt = emit(
                "transpose",
                (primal(left),),
                TensorType(tuple(reversed(specs[0].shape)), specs[0].dtype),
            )
            rt = emit(
                "transpose",
                (primal(right),),
                TensorType(tuple(reversed(specs[1].shape)), specs[1].dtype),
            )
            accum(left, emit("matmul", (g, rt), specs[0]))
            accum(right, emit("matmul", (lt, g), specs[1]))
        elif node.op in {"tanh", "relu"}:
            reference = primal(node.name if node.op == "tanh" else node.inputs[0])
            factor = emit(
                "one_minus_square" if node.op == "tanh" else "positive_mask",
                (reference,),
                outspec,
            )
            accum(node.inputs[0], emit("multiply", (g, factor), specs[0]))
        elif node.op == "softmax":
            axis = node.attrs.get("axis", -1) % len(outspec.shape)
            y = primal(node.name)
            gy = emit("multiply", (g, y), outspec)
            rshape = tuple(1 if i == axis else d for i, d in enumerate(outspec.shape))
            rspec = TensorType(rshape, outspec.dtype)
            dot = emit("sum", (gy,), rspec, axis=axis, keepdims=True)
            neg = emit("scale", (dot,), rspec, factor=-1)
            centered = emit("add", (g, neg), outspec)
            accum(node.inputs[0], emit("multiply", (y, centered), specs[0]))
        elif node.op == "transpose":
            axes = tuple(
                node.attrs.get("axes", tuple(reversed(range(len(specs[0].shape)))))
            )
            inverse = tuple(axes.index(i) for i in range(len(axes)))
            accum(node.inputs[0], emit("transpose", (g,), specs[0], axes=inverse))
        elif node.op == "sum":
            axes = _axes(node.attrs.get("axis"), len(specs[0].shape))
            expanded_shape = tuple(
                1 if i in axes else d for i, d in enumerate(specs[0].shape)
            )
            expanded = emit(
                "reshape",
                (g,),
                TensorType(expanded_shape, outspec.dtype),
                shape=expanded_shape,
            )
            accum(
                node.inputs[0],
                emit("broadcast_to", (expanded,), specs[0], shape=specs[0].shape),
            )
        elif node.op == "scale":
            accum(
                node.inputs[0],
                emit("scale", (g,), specs[0], factor=node.attrs["factor"]),
            )
        elif node.op == "reshape":
            accum(node.inputs[0], emit("reshape", (g,), specs[0], shape=specs[0].shape))
        elif node.op == "identity":
            accum(node.inputs[0], g)
        else:  # Program construction already excludes unknown primitives.
            raise ValueError(f"missing reverse rule for {node.op}")
    return ReverseProgram(
        program,
        tuple(instructions),
        MappingProxyType({k: bars.get(k) for k in program.inputs}),
        tuple(sorted(saved)),
    )


def evaluate_with_tape(
    program: Program, feeds: Mapping[str, Any]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate once and copy only primals required by the compiled pullback.

    Copies make this tape robust to later mutation of caller-owned input arrays.
    Returned tape bytes omit reverse scratch and external inputs.
    """
    plan = compile_reverse(program)
    values = _execute(program, feeds, set(plan.saved_primals) | {program.output})
    return values[program.output].copy(), {
        name: values[name].copy() for name in plan.saved_primals
    }


def vjp(program: Program, feeds: Mapping[str, Any], seed: Any) -> dict[str, np.ndarray]:
    """Return J(program)^T seed for every input, using the compiled reverse IR."""
    return compile_reverse(program).run(feeds, seed)
