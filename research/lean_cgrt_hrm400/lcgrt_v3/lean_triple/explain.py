"""A short second lower-bound argument. The Lean proof uses the actual worker choices."""

from .order import GO, INDEX, WORDS, bits, entails
from .space import validate

# P Q T denotes P(S) minus Q(S), with T an operator witnessing nonemptiness.
# * is S, I the identity, and - a missing operand at an endpoint.
ROWS = """a - -
aCa * a
bCa aCa I
aBa Ca a
bBa bCaBa I
aAa Ba a
bAa bBaAa I
cCbAa bAa I
cBbAa cCbAa I
cAa cBbAa I
CcAa cAa I
BcAa CcAa I
Aa BcAa I
aCb Aa A
aBb AaCb A
aAb AaBb A
b AaAb A
aAbCc Ab a
aAbBc AbCc a
aAc AbBc a
c AbAc A
aAcC Ac a
aAcB AcC a
aA AcB a
* AcA A
- A -"""
DOUBLES = {14, 15, 16, 18, 19, 20, 22, 23, 24}


def rows(case):
    v = validate(case)
    a, A = INDEX["a"], INDEX["A"]
    prior = []
    out = []
    used = 0
    full = (1 << len(case[0])) - 1
    for i, line in enumerate(ROWS.splitlines(), 1):
        p, q, t = line.split()
        x, y = [None if w == "-" else INDEX[w.replace("*", "")] for w in (p, q)]
        if any(not entails(u, y) for u in prior):
            raise ValueError("Insufficient separation")
        if t == "-":
            if (x, y) not in ((a, None), (None, A)):
                raise ValueError("Unknown endpoint")
            # a at the bottom and A at the top would collapse a and Aa or A and aA.
            if GO["A"][a] == a or GO["a"][A] == A:
                raise ValueError("Invalid endpoint inference")
            h = k = None
        else:
            u, w = (x, y) if t == "I" else (GO[t][x], GO[t][y])
            if u == w or not entails(w, u):
                raise ValueError("Strict inclusion required")
            h, k = [WORDS[r] or "*" for r in (u, w)]
        mask = (v[x] if x is not None else full) & ~(v[y] if y is not None else 0)
        if i in DOUBLES:
            if not (GO["a"][x] == x and GO["A"][y] == y and entails(x, A) and entails(a, y)):
                raise ValueError("Region must be open and inside the boundary")
            if not (case[-1] & mask and ~case[-1] & mask):
                raise ValueError("Witness colors missing")
        if mask & used or mask.bit_count() != 1 + int(i in DOUBLES):
            raise ValueError("Example does not realize the indicated sizes")
        used |= mask
        prior.append(x)
        out.append({"row": i, "p": p, "q": q, "t": t, "tp": h, "tq": k, "points": list(bits(mask))})
    if used != full or len(out) != 26:
        raise ValueError("Missing example points")
    return out
