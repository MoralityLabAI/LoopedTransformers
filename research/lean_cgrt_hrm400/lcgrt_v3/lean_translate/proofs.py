"""Emit checked Lean obligations for all distinct signed and typed readings."""

from itertools import product

from lcgrt_v3.lean_profile.api import compile_requests, fmt

from .routing import interpret, slots


def reachable(question, pairs, target):
    """Separate each side to avoid a Cartesian product across independent lists."""
    if question[0] != target[0] or len(pairs) != len(slots(question)):
        return False
    offset = 0
    for parts, want in zip(question[1:], target[1:], strict=True):
        end = offset + len(parts)
        probe = [question[0], parts, ["placeholder", "identity"]]
        if not any(
            interpret(probe, [*labels, "math", "keep"])[1] == want for labels in product(*pairs[offset:end])
        ):
            return False
        offset = end
    return True


def typed(question, labels):
    items = slots(question)
    q = interpret(question, labels)
    offset = 0
    result = []
    for side, w in zip(question[1:], q[1:], strict=True):
        end = offset + len(side)
        direction = "true" if labels[offset] == "time" else "false"
        steps = ", ".join(f"(.{labels[i]}, {items[i][1]})" for i in range(offset + 1, end))
        # Operator names have already passed the fixed-vocabulary and level checks.
        result.append((f"{direction} [{steps}]", fmt(w)))
        offset = end
    return result


def statements(requests, bindings):
    source = compile_requests(requests, "import Reader")
    source += "\nnamespace Race.Reader\nset_option maxRecDepth 8192\n"
    for i, (phrase, word) in enumerate(bindings):
        source += (
            f"theorem slot{i} (X : Type) (D : Chain X) (s : Set X) :\n"
            f"    D.act s {word} = read D {phrase} s := by\n"
            f"  have h : compile {phrase} = {word} := rfl\n"
            f"  rw [← h, correct]\n#print axioms slot{i}\n"
        )
    return source + "end Race.Reader\n"
