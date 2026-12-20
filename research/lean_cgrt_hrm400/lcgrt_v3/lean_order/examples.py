"""Signed inclusions and conditional examples, including cycles and unreachable goals."""

import asyncio
import json
import sys
from pathlib import Path

from .algebra import lean_query, query
from .decide import document, exhaust, solve
from .emit import save
from .service import call, client

INCLUSIONS = [
    [1, [1, -1], [-1, 1, -1]],
    [1, [-1, 1, -1], [1, -1]],
    [1, [], [0]],
    [1, [0], []],
    [2, [-1], [-2]],
    [2, [1], [2]],
    [2, [0, 1], [0, 2]],
    [2, [0, 2], [0, 1]],
    [3, [3, -2], [-2, 3]],
    [3, [-2, 3], [3, -2]],
    [4, [0, 2, 0], [-1]],
    [4, [2, 0, -3], [0, 2, -1]],
    [8, [8, -5, 3, -6], [8, -6]],
    [8, [-8, 4, -5, 6], [-8, 6]],
    [999999, [1, -451, 0], [999998, 0]],
    [999999, [999999, 0, -7, 4], [1, 0, -8, 4]],
]
RULES = [
    [2, 0, [1], 2, [1], [[0, [], 1, []], [1, [], 2, []]]],
    [2, 0, [1], 2, [-1], [[0, [], 1, []], [1, [], 2, []], [2, [], 0, []]]],
    [3, 0, [-1], 1, [1], [[0, [1], 1, [-3]], [1, [], 0, []]]],
    [2, 0, [1, -1], 1, [-2, 1], [[0, [2], 1, [1]], [1, [], 0, [2]], [1, [2], 1, [-1]]]],
    [4, 0, [2, -3, 1], 2, [2, -3, 4], [[0, [3], 1, [-4]], [1, [], 2, [4]], [1, [2], 0, [1]]]],
    [4, 0, [2, -3, 1], 2, [2, -3, -4], [[0, [3], 1, [-4]], [1, [], 2, [4]], [1, [2], 0, [1]]]],
    [3, 0, [-2], 1, [2], []],
    [3, 0, [-2], 0, [2], []],
]


def generate(root):
    results = [exhaust(t, index=i) for i, t in enumerate(RULES)]
    source = document(
        "\n".join([lean_query(*q, i) for i, q in enumerate(INCLUSIONS)] + [r["body"] for r in results])
    )
    save(root / "Examples.lean", source)
    save(
        root / "examples.json",
        json.dumps(
            {
                "inclusion": [[q, query(*q)] for q in INCLUSIONS],
                "conditional": [
                    [q, {k: v for k, v in r.items() if k != "body"}]
                    for q, r in zip(RULES, results, strict=True)
                ],
            },
            indent=2,
        )
        + "\n",
    )
    print(len(INCLUSIONS), "signed and", len(RULES), "conditional examples")


async def verify(root):
    async with client(root) as session:
        for n, p, q in INCLUSIONS:
            result = await call(session, "inclusion", n=n, left=p, right=q)
            if result != solve([n, p, q]):
                raise ValueError("Changed inclusion")
        for task in RULES:
            result = await call(session, "saturate", task=task)
            if result != json.loads(json.dumps(solve(task))):
                raise ValueError("Changed kernel request")
        timeout = await call(session, "saturate", task=RULES[1], limit=1)
        if timeout["status"] != "unknown" or timeout["lean"] is not None:
            raise ValueError("Unsupported refutation")
    print("MCP examples and budget exhaustion checked")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    generate(root)
    if "--verify" in sys.argv:
        asyncio.run(verify(root))
