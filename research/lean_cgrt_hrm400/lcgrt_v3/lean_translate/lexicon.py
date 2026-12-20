"""Training language and class labels. The operator cards come from Reader.lean."""

import ast
import json
from pathlib import Path

BASE = Path(__file__).parent
ORDERS = {
    "time": "time order|first action first|from first to last|start with the first|steps in time|chronological|left to right|in order of application|innermost first|input first|begin on the left|apply in sequence|applied first to last|from inside to outside|last action last|from the input outwards",
    "math": "composition order|last action first|from last to first|start with the last|reverse time order|reverse chronological|right to left|function composition|outermost first|output first|begin on the right|mathematical order|applied last to first|from outside to inside|first action last|from the output inwards",
}
PHRASES = {
    "close": "close|closure|the closed hull|smallest closed superset|take the closure|closed envelope|form the closure|least closed set containing it",
    "core": "interior|take the interior|open core|largest open subset|open kernel|form the interior|greatest open set inside it|take its open part",
    "flip": "flip|negate|complement|set complement|take the complement|invert membership|swap in and out|everything outside it|replace by its complement|switch membership",
    "keep": "identity|leave unchanged|no change|keep it|do nothing|the set itself|no operation|pass through|return the input|keep the current set",
    "exterior": "exterior|interior of complement|open core of the complement|take the exterior|complement then interior|interior of its complement|largest open set disjoint from it|open part of the complement",
    "outside": "complement of closure|outside the closed hull|complement of the closure|closure then complement|close then flip|take the complement of its closure|negate the closure|flip the closed hull",
    "hull": "closure of complement|closed hull of the complement|closure of its complement|complement then closure|flip then close|take the closure of the complement|close the complement|closed envelope of its complement",
    "gap": "complement of interior|complement of the interior|outside the open core|interior then complement|negate the interior|take the complement of its interior|flip the open core|interior then flip",
    "regOpen": "interior of closure|interior of the closure|open core of the closed hull|closure then interior|regular open transform|interior of its closure|close then take the interior|take the open core of its closure",
    "regClosed": "closure of interior|closure of the interior|closed hull of the open core|interior then closure|regular closed transform|closure of its interior|take the interior then close|close the open core",
}


def from_lean(log):
    text = log.split("'Race.Reader.correct'")[0].strip()
    pairs = ast.literal_eval(text)
    cards = {key.split(".")[-1]: val for key, val in pairs}
    if list(cards) != list(PHRASES) or len(cards) != len(pairs):
        raise ValueError("Unexpected Lean vocabulary")
    return cards


def vocab():
    return json.loads((BASE / "cards.json").read_text())


def samples(order):
    for label, examples in (ORDERS if order else PHRASES).items():
        for phrase in examples.split("|"):
            yield phrase, label
            if not order:
                for pattern in ("compute {}", "use {}", "apply {} here"):
                    yield pattern.format(phrase), label
