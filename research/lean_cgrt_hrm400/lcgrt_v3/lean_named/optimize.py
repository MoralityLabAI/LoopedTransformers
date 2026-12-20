"""Optional global minimization by hitting sets and disjoint counterexamples.

The search may stop short. Only a width-matched disjoint packing or the
shortest-variable bound justifies a minimum. Neither depends on search history.
"""

from functools import lru_cache

from lcgrt_v3.lean_order.emit import TAIL, word
from lcgrt_v3.lean_order.graph import Task

from .emit import packet, rating
from .solve import positions, restrict, solve


def hitting(cuts, k, tick):
    """Return one hitting set of size at most k, or None if none exists."""
    tick()
    if not cuts:
        return 0
    if not k:
        return None
    used = 0
    n = 0
    for c in cuts:
        if not used & c:
            used |= c
            n += 1
    if n > k:
        return None
    for j in positions(cuts[0]):
        bit = 1 << j
        sub = hitting([c for c in cuts if not c & bit], k - 1, tick)
        if sub is not None:
            return bit | sub
    return None


def disjoint(cuts, tick):
    @lru_cache(None)
    def pack(todo):
        tick()
        if not todo:
            return ()
        x = todo[0]
        a = pack(tuple(y for y in todo[1:] if not x & y)) + (x,)
        b = pack(todo[1:])
        return a if len(a) > len(b) else b

    return pack(tuple(cuts))


def improve(t, upper):
    r = rating(t)
    k = r[t.dst]
    cuts = [
        sum(1 << i for i, (x, _, y, _) in enumerate(t.facts) if r[x] == j and r[y] == j + 1) for j in range(k)
    ]
    universe = (1 << len(t.facts)) - 1
    nodes = 0

    def tick():
        nonlocal nodes
        nodes += 1
        if nodes > 100000:
            raise TimeoutError

    @lru_cache(None)
    def sufficient(mask):
        if sufficient.cache_info().misses > 512:
            raise TimeoutError
        return solve(restrict(t, list(positions(mask)))).proved

    try:
        for _ in range(32):
            if k == len(upper):
                break
            b = hitting(sorted(cuts, key=int.bit_count), k, tick)
            if b is None:
                k += 1
                continue
            if sufficient(b):
                upper = list(positions(b))
                break
            # Enlarge the refuted subset. Any sufficient set must meet its complement.
            for j in positions(universe ^ b):
                if not sufficient(b | 1 << j):
                    b |= 1 << j
            cuts.append(universe ^ b)
        pack = disjoint(cuts, tick)
    except TimeoutError:
        pack = ()
    return upper, pack


def packing_script(t, blocks):
    colors = [len(blocks)] * len(t.facts)
    models = []
    for j, block in enumerate(blocks):
        for i in block:
            if colors[i] != len(blocks):
                raise ValueError("Expected disjoint groups")
            colors[i] = j
        r = solve(restrict(t, [i for i in range(len(t.facts)) if i not in block]))
        cap, cs, os, vs = r.model()
        models.append(f"({j},⟨{cap},{cs},{os},{vs}⟩)")
    tags = (
        "["
        + ",".join(
            f"({c},({word(u)},{x}),({word(v)},{y}))" for c, (x, u, y, v) in zip(colors, t.facts, strict=True)
        )
        + "]"
    )
    a, b = f"({word(t.start)},{t.src})", f"({word(t.end)},{t.dst})"
    return (
        f"theorem price0 : Named.AtLeast (List.map Prod.snd ({tags} : Named.Tagged)) {a} {b} {len(blocks)} :=\n"
        f"  Named.packing {t.n} _ _ _ _ [{','.join(models)}] (by decide +kernel)\n#print axioms price0\n"
    )


def optimize(task, base):
    t = Task.read(task)
    if base["status"] != "proved" or base["minimum_certified"] or len(t.facts) > 40:
        return base
    ids, pack = improve(t, base["indices"])
    out = packet(t, ids)
    if out["status"] != "proved" or out["indices"] != ids:
        raise ArithmeticError("Improved proof failed replay")
    if len(pack) == len(ids) and not out["minimum_certified"]:
        blocks = [list(positions(mask)) for mask in pack]
        extra = packing_script(t, blocks)
        out.update(
            blocks=blocks,
            minimum_certified=True,
            lower_bound=len(ids),
            lean=out["lean"].replace("import PremiseBound", "import ColorBound").removesuffix(TAIL)
            + extra
            + TAIL,
        )
    return {**base, **out}
