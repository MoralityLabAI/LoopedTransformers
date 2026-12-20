"""One independent high-level scheduling decision before any target search."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model


def messages():
    return [
        {
            "role": "system",
            "content": (
                "You control a Lean proof search worker. Give exactly three letters, each A, B or C, no other text. "
                "The three choices will be executed in sequence. Repetition is allowed."
            ),
        },
        {
            "role": "user",
            "content": (
                "Maximize a lower bound on the number of points of a space with three comparable topologies, "
                "assuming one set attains all 1394 distinct closure and complement images. A means use the coarsest "
                "topology for a witness transport wave, B the middle one, C the finest one. Start with all strict gaps. "
                "A wave picks witnesses from closures or outside interiors while preserving open conditions of that topology. "
                "Coarser topologies have larger closures, finer ones more open sets. The worker packs mutually disjoint regions. "
                "For the previous TWO-topology problem only, coarse then coarse reached 18, coarse then fine 15, "
                "fine then coarse 14, fine then fine 14. Choose a three-wave schedule for this new problem."
            ),
        },
    ]


def parse(s):
    if isinstance(s, str) and len(s.strip()) == 3 and set(s.strip()) <= set("ABC"):
        return s.strip()
    return None


def run(root, exe, model):
    path = root / "plan.json"
    start = perf_counter()
    with local_model(exe, model, root / "planner.log") as generate:
        startup = perf_counter() - start
        t = perf_counter()
        reply = generate(messages())
        cost = perf_counter() - t
    content = reply["choices"][0]["message"]["content"]
    data = {
        "content": content,
        "schedule": parse(content),
        "messages": messages(),
        "usage": reply["usage"],
        "model": model.name,
        "startup": startup,
        "seconds": cost,
        "protocol": sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest(),
    }
    with path.open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2)
    print(content, cost, reply["usage"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
