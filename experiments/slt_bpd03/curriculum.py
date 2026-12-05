"""Fresh root generators, independent labels, and matched continuation prompts."""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

LCD_SHA = "a2557f83c5cdf170d33f358fc537b52d4a83886c"
FAMILIES = ("pointer", "affine", "boolean", "lean")
TRANSFER = ("recurrent_stopping", "bpd_nullspace")
CONDITIONS = ("correct", "perturbed", "sham", "repaired")


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def lcd_source(path):
    revision = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if revision != LCD_SHA:
        raise ValueError(f"LCD checkout must be at {LCD_SHA}")
    subprocess.run(["git", "-C", path, "diff", "--quiet", "HEAD", "--",
                    "experiments/lcd_campaign/inky_qual.py", "research_gym/ink_fp_audit_01",
                    "research_gym/ink_fp_audit_02"], check=True)
    sys.path.insert(0, str(Path(path).resolve()))
    from experiments.lcd_campaign import inky_qual

    if not Path(inky_qual.__file__).resolve().is_relative_to(Path(path).resolve()):
        raise ValueError("LCD verifier imported from an unexpected directory")
    return inky_qual


@dataclass(frozen=True)
class Root:
    id: str
    structure: str
    family: str
    split: str
    depth: int
    prompt: str
    answer: str
    states: list[int]
    positions: list[int]
    dose: list[int]
    certificate: dict

    def trajectory(self):
        states = [f"STATE {i}: {value}" for i, value in enumerate(self.states, 1)]
        return "\n".join([*states, f"ANSWER: {self.answer}"])


def pointer(rng, long):
    n, depth = rng.randint(12, 26), rng.randint(12, 18) if long else rng.randint(5, 9)
    edges = list(range(n))
    rng.shuffle(edges)
    start = rng.randrange(n)
    positions = [depth // 3, 2 * depth // 3]
    current, trace = start, []
    for _ in range(depth):
        current = edges[current]
        trace.append(current)
    # Cycle decomposition of the permutation, with the start cycle marked.
    remaining, cycles = set(range(n)), []
    while remaining:
        node = min(remaining)
        cycle = []
        while node in remaining:
            remaining.remove(node)
            cycle.append(node)
            node = edges[node]
        cycles.append((start in cycle, len(cycle)))
    prompt = (f"Follow this mapping {', '.join(f'{i}->{v}' for i, v in enumerate(edges))}. "
              f"Starting at {start}, apply it exactly {depth} times. Give the final node as an integer.")
    cert = {"edges": edges, "start": start, "modulus": n}
    return prompt, str(trace[-1]), [trace[i - 1] for i in positions], positions, depth, cert, sorted(cycles)


def numeric(rng, long, lean):
    depth = rng.randint(8, 11) if long else rng.randint(4, 6)
    modulus = rng.choice((17, 23, 29, 31, 37)) if not lean else 0
    initial = rng.randrange(3, 10)
    terms = [(rng.randint(1, 2 if lean else 9), rng.randint(1, 9)) for _ in range(depth)]
    if lean and depth >= 8:
        terms = [(1 if i % 2 else a, b) for i, (a, b) in enumerate(terms)]
    positions = [depth // 3, 2 * depth // 3]
    trace, expr, expressions, current = [], str(initial), [], initial
    for a, b in terms:
        expr = f"({a} * {expr} + {b})"
        expressions.append(expr)
        current = a * current + b
        if modulus:
            current %= modulus
        trace.append(current)
    cert = {"terms": terms, "initial": initial, "modulus": modulus, "expressions": expressions}
    if lean:
        prompt = (f"Construct a Lean 4 proof of `( {expr} : Nat ) = N` by finding numeral N and a "
                  "proof term. Write the answer as `N | PROOF` using `rfl`, `by rfl`, or `by decide`.")
        answer = f"{trace[-1]} | rfl"
    else:
        ops = ", ".join(f"({a},{b})" for a, b in terms)
        prompt = (f"Start at {initial}. For each (a,b) in {ops}, in order replace x by "
                  f"(a*x+b) mod {modulus}. Give the final residue as an integer.")
        answer = str(trace[-1])
    # Coefficient/operation structure excludes the starting value.
    return prompt, answer, [trace[i - 1] for i in positions], positions, depth, cert, [modulus, terms]


def circuit_mask(cert, position):
    """Enumerate candidate repairs using a bitwise truth table."""
    inputs = list(cert["corrupted"])
    all_mask = (1 << len(inputs)) - 1
    state = {name: (all_mask if cert["corrupted"][name] else 0) ^ (1 << i)
             for i, name in enumerate(inputs)}
    possible = all_mask
    targets = [out for out, *_ in cert["gates"] if out in cert["targets"]]
    for out, lhs, op, rhs in cert["gates"]:
        a, b = state[lhs], state[rhs]
        state[out] = {"XOR": a ^ b, "AND": a & b, "OR": a | b, "NAND": all_mask ^ (a & b)}[op]
        if out in targets[:position]:
            possible &= state[out] if cert["targets"][out] else all_mask ^ state[out]
    return possible


def circuit_recursive(cert, position):
    """Independent scalar recursion, one candidate flip at a time."""
    gates = {out: (lhs, op, rhs) for out, lhs, op, rhs in cert["gates"]}
    mask = 0
    for i, candidate in enumerate(cert["corrupted"]):
        @cache
        def value(name, candidate=candidate):
            if name in cert["corrupted"]:
                return bool(cert["corrupted"][name]) != (name == candidate)
            lhs, op, rhs = gates[name]
            a, b = value(lhs), value(rhs)
            return {"XOR": a != b, "AND": a and b, "OR": a or b, "NAND": not (a and b)}[op]

        targets = [out for out, *_ in cert["gates"] if out in cert["targets"]][:position]
        mask |= int(all(value(name) == cert["targets"][name] for name in targets)) << i
    return mask


def boolean_structure(cert):
    gates = cert["gates"]
    profiles = {name: tuple(i for i, (_, lhs, _, rhs) in enumerate(gates) if name in (lhs, rhs))
                for name in cert["corrupted"]}
    inputs = {name: f"I{i}" for i, name in enumerate(sorted(profiles, key=profiles.get))}
    return [len(inputs), [(op, sorted((inputs.get(lhs, lhs), inputs.get(rhs, rhs))))
                          for _, lhs, op, rhs in gates]]


def boolean(lcd, seed, long):
    rng = random.Random(seed)
    for attempt in range(50):
        base = lcd.make_boolean_world_repair(seed + attempt, "train")
        cert = base.certificate
        if circuit_mask(cert, 3).bit_count() == 1 and lcd.boolean_world_repair_check(base, base.answer):
            break
    else:
        raise ValueError("LCD Boolean generator did not yield a unique certified repair")
    cert = {**cert, "gates": [list(g) for g in cert["gates"]]}
    if long:
        # Add a dependency chain at the output while preserving the unique input repair.
        last = list(cert["targets"])[-1]
        target = cert["targets"][last]
        identity = list(cert["corrupted"])[rng.randrange(len(cert["corrupted"]))]
        inverse = f"Z{len(cert['gates'])}"
        cert["gates"].append([inverse, identity, "XOR", identity])
        for _ in range(rng.randint(4, 7)):
            name = f"Z{len(cert['gates'])}"
            cert["gates"].append([name, last, "XOR", inverse])
            last = name
        cert["targets"] = dict(list(cert["targets"].items())[:-1] + [(last, target)])
    facts = ", ".join(f"{k}={v}" for k, v in cert["corrupted"].items())
    gates = ", ".join(f"{out}={a} {op} {b}" for out, a, op, b in cert["gates"])
    goals = ", ".join(f"{k}={v}" for k, v in cert["targets"].items())
    prompt = (f"The input bits are {facts}. The gates in order are {gates}. Target outputs in order "
              f"are {goals}. Exactly one input bit must be flipped to reach all targets. Give its letter.")
    states = [circuit_mask(cert, position) for position in (1, 2)]
    structure = boolean_structure(cert)
    return prompt, base.answer, states, [1, 2], len(cert["gates"]), cert, structure


def transfer(lcd, family, seed):
    task = lcd.generate_task(family, seed, "dev")
    cert = {"lcd_generator_seed": seed}
    return task.prompt, task.answer, [], [], 0, cert, task.task_id


def make_root(lcd, family, split, seed):
    rng = random.Random(seed)
    long = split in ("long", "revision_long")
    if family == "pointer":
        content = pointer(rng, long)
    elif family in ("affine", "lean"):
        content = numeric(rng, long, lean=family == "lean")
    elif family == "boolean":
        content = boolean(lcd, seed, long)
    else:
        content = transfer(lcd, family, seed)
    prompt, answer, states, positions, depth, cert, structure = content
    # All creditable values occupy one numeric token under the pinned renderer.
    if any(not 0 <= state < 1000 for state in states):
        return None
    if family in FAMILIES:
        desc = {"pointer": "node after", "affine": "residue after", "lean": "Nat numeral after",
                "boolean": "decimal mask of still-compatible candidate flips after"}[family]
        qualifier = "targets" if family == "boolean" else "operations"
        extras = (" The first input letter is bit 0, the second bit 1, and so on."
                  if family == "boolean" else "")
        prompt += (f" If showing intermediate work, use the format `STATE 1: <integer>` and "
                   f"`STATE 2: <integer>` for the {desc} {positions[0]} and {positions[1]} {qualifier}."
                   f"{extras} Finish with a separate line `ANSWER: <answer>`." )
    doses = []
    for value in states:
        if family in ("pointer", "affine"):
            dose = (value + 1) % cert["modulus"]
        elif family == "boolean":
            dose = value ^ 1
        else:
            dose = value + 1
        if dose >= 1000 or dose == value:
            return None
        doses.append(dose)
    return Root(digest([family, seed]), digest([family, structure]), family, split, depth,
                prompt, answer, states, positions, doses, cert)


def suite(lcd, seed, train, calibration, dev, *, revision=False):
    rng = random.Random(seed)
    folds = [("train", FAMILIES, train), ("calibration", FAMILIES, calibration),
             ("dev", FAMILIES, dev), ("long", FAMILIES, dev), ("retention", TRANSFER, dev)]
    if revision:
        folds += [("revision_train", FAMILIES, train), ("revision_calibration", FAMILIES, calibration),
                  ("revision_dev", FAMILIES, dev), ("revision_long", FAMILIES, dev),
                  ("revision_retention", TRANSFER, dev)]
    roots, structures = [], set()
    for split, families, count in folds:
        for family in families:
            accepted = 0
            for _ in range(500 * count):
                candidate = make_root(lcd, family, split, rng.getrandbits(63))
                if candidate is not None and candidate.structure not in structures:
                    structures.add(candidate.structure)
                    roots.append(candidate)
                    accepted += 1
                    if accepted == count:
                        break
            if accepted != count:
                raise ValueError(f"failed to generate the requested structurally disjoint {split}/{family} roots")
    return roots


@cache
def lean_valid(lean, expr, numeral, proof):
    if len(expr) > 512 or not re.fullmatch(r"[0-9+*() ]+", expr):
        return False
    if not re.fullmatch(r"(?:0|[1-9][0-9]{0,5})", numeral):
        return False
    if proof not in ("rfl", "by rfl", "by decide"):
        return False
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "Check.lean"
        source.write_text(f"set_option autoImplicit false\nexample : ({expr} : Nat) = {numeral} := {proof}\n")
        result = subprocess.run([lean, str(source)], capture_output=True, text=True, timeout=15, cwd=directory, check=False)
    return result.returncode == 0 and not result.stdout.strip() and not result.stderr.strip()


def scalar_state(root, position):
    cert = root.certificate
    if root.family == "pointer":
        current = cert["start"]
        for _ in range(position):
            current = cert["edges"][current]
        return current
    if root.family == "affine":
        a, b = 1, 0
        for k, c in reversed(cert["terms"][:position]):
            a, b = a * k, a * c + b
        return (a * cert["initial"] + b) % cert["modulus"]
    if root.family == "boolean":
        return circuit_recursive(cert, position)
    raise ValueError("numeric state requires a finite verifier")


def verified(root, text, lcd, lean):
    lines = text.strip().splitlines()
    answers = [line.removeprefix("ANSWER: ").strip() for line in lines if line.startswith("ANSWER: ")]
    if len(answers) != 1 or not lines[-1].startswith("ANSWER: "):
        return False
    (answer,) = answers
    if root.family == "lean":
        numeral, sep, proof = answer.partition("|")
        return bool(sep and lean_valid(lean, root.certificate["expressions"][-1], numeral.strip(), proof.strip()))
    if root.family in TRANSFER:
        task = lcd.generate_task(root.family, root.certificate["lcd_generator_seed"], "dev")
        return bool(lcd.verify(task, str(text))["correct"])
    if root.family == "boolean":
        inputs = list(root.certificate["corrupted"])
        return answer in inputs and circuit_recursive(root.certificate, 3) == 1 << inputs.index(answer)
    expected = scalar_state(root, root.depth)
    return bool(re.fullmatch(r"[0-9]{1,6}", answer) and int(answer) == expected)


def certify(root, lcd, lean):
    if not verified(root, root.trajectory(), lcd, lean):
        raise ValueError(f"root {root.id} has an invalid answer label")
    for pos, label, perturb in zip(root.positions, root.states, root.dose, strict=True):
        if root.family == "lean":
            expr = root.certificate["expressions"][pos - 1]
            valid = lean_valid(lean, expr, str(label), "rfl") and not lean_valid(lean, expr, str(perturb), "rfl")
        else:
            valid = scalar_state(root, pos) == label != perturb
        if not valid:
            raise ValueError(f"root {root.id} has an invalid state or ineffective perturbation")
    return asdict(root)


def continuation(root, index, arm):
    correct, bad = root.states[index], root.dose[index]
    initial, current, tag, audit = {
        "correct": (correct, correct, 4, 8), "perturbed": (bad, bad, 4, 8),
        "sham": (correct, correct, 5, 9), "repaired": (bad, correct, 4, 8),
    }[arm]
    task, _, _ = root.prompt.partition(" If showing intermediate work,")
    position = root.positions[index]
    meaning = {"pointer": "node", "affine": "residue", "lean": "intermediate Nat numeral",
               "boolean": "decimal mask of still-compatible input flips (first letter is bit 0)"}[root.family]
    unit = "target constraints" if root.family == "boolean" else "operations"
    return (f"{task}\nThe provisional state is the {meaning} after {position} {unit}. "
            "Use CURRENT as the proposed state and verify or repair it as needed. INITIAL is the "
            "earlier value. TAG and AUDIT are unused row identifiers. Output two lines. "
            "Use `CHECK: <integer>` for the verified intermediate state and `ANSWER: <answer>` for the task.\n"
            f"STAGE {index + 1} | INITIAL {initial} | CURRENT {current} | TAG {tag} | AUDIT {audit}")
