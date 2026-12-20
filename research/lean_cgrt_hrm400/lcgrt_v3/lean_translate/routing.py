"""Typed domains are exact. Rankings only affect the soft shortlist."""

import re

from research_gym.core import (
    CandidateState,
    HybridProposal,
    MembranePolicy,
    SoundnessType,
    certify_and_apply,
    exact_mechanics_verifier,
)

from lcgrt_v3.lean_profile.service import reply

from .lexicon import ORDERS, vocab

CARDS = vocab()
POLICY = MembranePolicy(provenance_verifier=exact_mechanics_verifier)
LEVEL = re.compile(r"\b(?:level ([1-9][0-9]{0,5})|finest|coarsest)\b")
TITLES = {
    "time": "apply first chunk first",
    "math": "outermost chunk first",
    "close": "closure",
    "core": "interior",
    "flip": "complement",
    "keep": "identity",
    "exterior": "interior of complement",
    "outside": "complement of closure",
    "hull": "closure of complement",
    "gap": "complement of interior",
    "regOpen": "interior of closure",
    "regClosed": "closure of interior",
}


def clean(phrase):
    if not isinstance(phrase, str) or not re.fullmatch("[a-zA-Z0-9 ]{1,95}", phrase):
        raise ValueError("One plain phrase per slot")
    text = " ".join(phrase.lower().split())
    if not text or re.search(r"\b(or|either|unspecified|unknown|maybe)\b", text):
        raise ValueError("Missing or ambiguous phrase")
    return text


def strip_level(phrase, n):
    text = clean(phrase)
    matches = list(LEVEL.finditer(text))
    if len(matches) > 1:
        raise ValueError("Multiple levels in a chunk")
    k = 0
    if matches:
        m = matches[0]
        k = int(m[1]) if m[1] else 1 if m[0] == "finest" else n
        if k > n:
            raise ValueError("Level out of range")
        text = text[: m.start()] + " " + text[m.end() :]
    if re.search(r"[0-9]|\blevels?\b", text):
        raise ValueError("Unrecognized level")
    return clean(re.sub(r"\s+(?:at|in|on|for|under|using)(?: the)?\s*$", "", text)), k


def slots(question):
    if not isinstance(question, list) or len(question) != 3:
        raise ValueError("Expected [n, left, right]")
    n = question[0]
    if type(n) is not int or not 1 <= n <= 999999:
        raise ValueError("Invalid level count")
    result = []
    for side in question[1:]:
        if not isinstance(side, list) or not 2 <= len(side) <= 13:
            raise ValueError("Give an order and 1 to 12 chunks per side")
        heading = clean(side[0])
        if LEVEL.search(heading) or re.search("[0-9]", heading):
            raise ValueError("Unexpected level on heading")
        result.append((heading, None))
        result.extend(strip_level(s, n) for s in side[1:])
    return result


def admissible(k):
    if k is None:
        return frozenset(ORDERS)
    return frozenset(name for name, template in CARDS.items() if bool(k) == any("k" in t for t in template))


def domains(items):
    start = CandidateState({i: frozenset(ORDERS if k is None else CARDS) for i, (_, k) in enumerate(items)})
    proposed = CandidateState({i: admissible(k) for i, (_, k) in enumerate(items)})

    def verify(p):
        return p.proposed_state.domains == {
            i: (
                frozenset(ORDERS)
                if k is None
                else frozenset({"flip", "keep"})
                if k == 0
                else frozenset(CARDS) - {"flip", "keep"}
            )
            for i, (_, k) in enumerate(items)
        }

    decision = certify_and_apply(
        start, HybridProposal(proposed, SoundnessType.UNKNOWN), policy=POLICY, verifier_context=verify
    )
    if not decision.accepted or decision.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
        raise ValueError("Unverified projection")
    return decision.after.domains


def rank(question, models, kind="double", typed=True):
    items = slots(question)
    valid = domains(items) if typed else None
    return [
        [a for a in models.rank(text, k is None, kind) if valid is None or a in valid[i]]
        for i, (text, k) in enumerate(items)
    ]


def expand(name, k):
    if name not in admissible(k) or k is None:
        raise ValueError("Operator and level disagree")
    return [{"k": k, "-k": -k, "0": 0}[token] for token in CARDS[name]]


def interpret(question, labels):
    items = slots(question)
    if len(labels) != len(items):
        raise ValueError("Wrong number of chunks")
    result = [question[0]]
    cursor = 0
    for side in question[1:]:
        direction = labels[cursor]
        if direction not in ORDERS:
            raise ValueError("Unrecognized direction")
        chunks = [expand(labels[i], items[i][1]) for i in range(cursor + 1, cursor + len(side))]
        if direction == "time":
            chunks.reverse()
        result.append([x for chunk in chunks for x in chunk])
        cursor += len(side)
    return result


def cards(question, models, kind="double"):
    rankings = rank(question, models, kind)
    return [[a, b] for a, b, *_ in rankings]


def select(question, pairs, raw):
    if not isinstance(raw, str) or len(raw) > 128:
        return None
    raw = "".join(raw.split())
    if len(raw) != len(pairs) or not re.fullmatch("[12]+", raw):
        return None
    return interpret(question, [pair[int(k) - 1] for pair, k in zip(pairs, raw, strict=True)])


def review(question, models, chosen, confirmed):
    """Require an independently specified signed request before returning a proof."""
    reading = select(question, cards(question, models), chosen)
    return confirm(reading, confirmed)


def confirm(reading, confirmed):
    if (
        not reading
        or not isinstance(confirmed, list)
        or len(confirmed) != 3
        or type(confirmed[0]) is not int
        or any(not isinstance(w, list) or any(type(k) is not int for k in w) for w in confirmed[1:])
        or reading != confirmed
    ):
        return {"reading": reading, "answer": None}
    return {"reading": reading, "answer": reply(reading)}
