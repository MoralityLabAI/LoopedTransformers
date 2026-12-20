"""Freeze the cohort without loading any model or producing any rank."""
from collections import defaultdict, deque
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from index import encode, read

COUNT = 600
PINS = {
    "sites.jsonl": "d0f03308544524db2d46c55897772a3dc82a239929d6c626845cbef75ec881ac",
    "scores.json": "60e759de8128d6061ce95a17c5e651db5aefd6338ae0a51ebceda82766c07823",
    "ldt.pt": "7ad2c133a1aae9fdaa3b9bf27f16ba3c4c528352dae8cb3859823c3a18c398a6",
    "scaffold.pt": "e47a9f77d9c3313e2be9461e8d04f5d456f0e088e790f64209e42dc22495c786",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def public(s):
    return {k: s[k] for k in ("universes", "args", "facts")}


def select(pool, old, modules, count=COUNT):
    used = {s[k] for s in old for k in ("caller", "label")}
    shapes = {encode(public(s)) for s in old}
    buckets = defaultdict(deque)
    for s in sorted(pool, key=lambda s: sha256(s["caller"].encode()).digest()):
        if s["source"] not in modules:
            raise ValueError("unregistered source")
        buckets[s["source"]].append(s)
    result = []
    while len(result) < count:
        before = len(result)
        for mod in modules:
            while buckets[mod]:
                s = buckets[mod].popleft()
                shape = encode(public(s))
                if s["caller"] in used or s["label"] in used or shape in shapes:
                    continue
                used.update([s["caller"], s["label"]])
                shapes.add(shape)
                result.append(s)
                break
            if len(result) == count:
                return result
        if len(result) == before:
            raise ValueError(f"only {before} fresh calls")
    return result


def freeze(base, out):
    if digest(base/"sites.jsonl") != PINS["sites.jsonl"]:
        raise ValueError("wrong exclusion set")
    modules = (HERE/"modules.txt").read_text().splitlines()
    old_modules = (HERE.parent.parent/"modules.txt").read_text().splitlines()
    if len(set(modules)) != 100 or set(modules).intersection(old_modules):
        raise ValueError("source split changed")
    rows = select(read(out/"pool.jsonl"), list(read(base/"sites.jsonl")), modules)
    path = out/"sites.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as f:
        for s in rows:
            f.write(encode(s)+"\n")
    print(len(rows), len({s["source"] for s in rows}), digest(path))


if __name__ == "__main__":
    freeze(*map(Path, sys.argv[1:]))
