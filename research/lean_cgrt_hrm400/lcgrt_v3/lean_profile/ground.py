"""Conservative, deterministic second reader for a limited mathematical vocabulary.

This is a post-trial diagnostic. Unknown wording and unsupported nesting abstain.
Always preserve the first planner request and surface disagreements.
"""

import re

NUMBERS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ]
    )
}
NUMBERS["one hundred"] = 100
NUMBER = r"(?:[1-9][0-9]{0,5}|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + ")"
COUNT = re.compile(r"\b(" + NUMBER + r")\s+(?:(?:nested|comparable)\s+)?(?:levels?|topolog(?:y|ies))\b")
OPERAND = re.compile(
    r"(?:(?:the|just)\s+)*(?:([ci])([1-9][0-9]*)|complement|identity|"
    r"(coarsest|finest|level [1-9][0-9]*) (interior|closure))"
)
GAP = re.compile(r"\s*(,?\s*then|after|of|,)?\s*")


def operand(m, n):
    letter, num, level, op = m.groups()
    if letter:
        value = int(num)
        if value > n:
            raise ValueError("Operator level out of range")
        return value if letter == "c" else -value
    if level:
        value = {"coarsest": n, "finest": 1}.get(level)
        if value is None:
            value = int(level.split()[1])
        if value > n:
            raise ValueError("Operator level out of range")
        return value if op == "closure" else -value
    return None if m[0].endswith("identity") else 0


def side(text, n, mode=None):
    text = text.strip()
    first = re.match(r"^(?:applying\s+)?first\s+", text)
    if first:
        text = text[first.end() :]
        mode = "time"
    tokens = []
    order = set()
    if mode:
        order.add(mode)
    pos = 0
    last_symbol = False
    for m in OPERAND.finditer(text):
        sep = GAP.fullmatch(text[pos : m.start()])
        if not sep or not tokens and sep[1]:
            raise ValueError("Unrecognized syntax")
        if tokens:
            join = (sep[1] or "").strip()
            if "then" in join:
                order.add("time")
            elif join in ("after", "of"):
                order.add("math")
            elif join == "," and mode == "time":
                pass
            elif not (last_symbol and m[1] and not join):
                raise ValueError("Missing composition direction")
        tokens.append((m[0], operand(m, n)))
        last_symbol = bool(m[1])
        pos = m.end()
    if not tokens or pos != len(text) or len(order) > 1:
        raise ValueError("Incomplete or conflicting composition")
    if len(tokens) > 1 and any(k is None for _, k in tokens):
        raise ValueError("Use identity by itself")
    values = [x for _, x in tokens if x is not None]
    if order == {"time"}:
        values.reverse()
    return values, {"mentions": tokens, "order": "time" if order == {"time"} else "math"}


def read(question):
    q = " ".join(question.lower().strip(" \n?.").split())
    q = re.sub(r"^in a chain of (" + NUMBER + r"),", r"in a chain of \1 levels,", q)
    counts = list(COUNT.finditer(q))
    if len(counts) != 1:
        return None
    m = counts[0]
    n = NUMBERS.get(m[1]) or (int(m[1]) if m[1].isdigit() else 0)
    if not n:
        return None
    if (
        "orbit" in q
        and re.search(r"\b(full|maximum|largest|orbit bound)\b", q)
        and re.search(r"\b(smallest|least|necessary and sufficient)\b", q)
        and not re.search(r"\b(not|except|infinite|distinct starting|hausdorff|separation|strictly)\b", q)
        and not OPERAND.search(q)
        and not re.search(r"\d", q[: m.start()] + q[m.end() :])
    ):
        return [n], []
    header = q[: m.start()].strip()
    if header not in ("for", "use", "in a chain of", "with", "at"):
        return None
    text = q[m.end() :].lstrip(",. ")
    mode = None
    if text.startswith("in composition order "):
        mode = "math"
        text = text[len("in composition order ") :]
    text = re.sub(r"^(compare|test|is)\s+", "", text)
    text = re.sub(r"\. here c means closure and i means interior$", "", text)
    halves = re.split(r"\s+(?:versus|against|equivalent to|with|always)\s+", text)
    if len(halves) != 2:
        return None
    left, right = halves
    if left.endswith(" in time order"):
        if mode:
            return None
        mode = "time"
        left = left.removesuffix(" in time order")
    try:
        a, l = side(left, n, mode)
        if right == "the reverse order":
            b, r = a[::-1], {"order": "reverse of left"}
        else:
            b, r = side(right, n, mode if mode == "math" else None)
    except ValueError:
        return None
    return [n, a, b], [l, r]


def compare(question, proposal):
    result = read(question)
    if result is None:
        return {"status": "unparsed", "proposal": proposal}
    request, spans = result
    return {
        "status": "agree" if proposal == request else "disagree",
        "proposal": proposal,
        "reading": request,
        "evidence": spans,
    }
