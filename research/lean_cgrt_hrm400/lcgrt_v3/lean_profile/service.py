"""Bounded local MCP delivery, verification and replay of topology queries."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from .api import certificate, compile_requests, identity, minimum
from .ground import compare
from .tasks import TASKS, parse, prompts, protocol


def reply(q):
    if not isinstance(q, list) or len(q) not in (1, 3) or type(q[0]) is not int or not 1 <= q[0] <= 999999:
        raise ValueError("Bad topology request")
    if any(not isinstance(w, list) or len(w) > 48 for w in q[1:]):
        raise ValueError("One word has more than 48 operators")
    result = {"minimum": minimum(*q)} if len(q) == 1 else identity(*q)
    return {"request": q, "result": result, "lean": certificate(q)}


def reviewed(question, proposal):
    """Return no proof when the translation is unsupported or disputed."""
    if not isinstance(question, str) or len(question) > 1024:
        raise ValueError("Question length")
    request = parse(proposal)
    if request is None:
        return {"translation": {"status": "invalid"}, "answer": None}
    result = compare(question, request)
    return {"translation": result, "answer": reply(request) if result["status"] == "agree" else None}


def server():
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("Finite topology proofs", log_level="WARNING")

    @app.tool()
    def minimum_points(n: int) -> dict[str, Any]:
        """Smallest finite carrier for a maximum one-set orbit of n comparable topologies."""
        return reply([n])

    @app.tool()
    def identity_test(n: int, left: list[int], right: list[int]) -> dict[str, Any]:
        """Check equality from right to left. Positive means closure, negative interior, 0 complement.
        Level 1 is finest. The counterexample uses integer membership masks and edges [source,target,first level]."""
        return reply([n, left, right])

    @app.tool()
    def review_translation(question: str, proposal: str) -> dict[str, Any]:
        """Compare a source question and an M or E translation. Only agreement yields a certificate."""
        return reviewed(question, proposal)

    return app


async def audit(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __package__ + ".service", "serve"],
        env={k: os.environ[k] for k in ("PYTHONPATH", "PYTHONUTF8") if k in os.environ},
    )
    records = [json.loads(line) for line in (root / "director.jsonl").read_text(encoding="utf8").splitlines()]
    results = []
    requests = []
    async with stdio_client(params) as pipe, ClientSession(*pipe) as session:
        await session.initialize()

        async def ask(q):
            if len(q) == 1:
                result = await session.call_tool("minimum_points", arguments={"n": q[0]})
            else:
                result = await session.call_tool(
                    "identity_test", arguments={"n": q[0], "left": q[1], "right": q[2]}
                )
            if result.isError or result.structuredContent != reply(q):
                raise ValueError("Inconsistent worker reply")
            if q not in requests:
                requests.append(q)
            return result.structuredContent

        for (query, target), row in zip(TASKS, records, strict=True):
            parsed = parse(row["reply"])
            if (
                row["protocol"] != protocol()
                or row["prompt"] != prompts(query)
                or parsed != row["parsed"]
                or (parsed == target) != row["matched"]
            ):
                raise ValueError("Director transcript mismatch")
            control = await ask(target)
            trial = await ask(parsed) if parsed is not None else None
            report = compare(query, parsed)
            if isinstance(row["reply"], str):
                mode = await session.call_tool(
                    "review_translation", arguments={"question": query, "proposal": row["reply"]}
                )
                local = json.loads(json.dumps(reviewed(query, row["reply"])))
                if mode.isError or mode.structuredContent != local:
                    raise ValueError("Translation review mismatch")
                if (local["answer"] is None) != (report["status"] != "agree"):
                    raise ValueError("Disputed proof was not withheld")
            results.append(
                {
                    "target": control,
                    "planner": trial,
                    "translation": report,
                    "matched": target == parsed,
                    "reader_matched": report.get("reading") == target,
                }
            )
        denial = await session.call_tool("identity_test", arguments={"n": 3, "left": [4], "right": []})
        if not denial.isError:
            raise ValueError("Required range check missing")
    report = json.loads(json.dumps(results))
    out = root / "audit.json"
    if out.exists():
        if json.loads(out.read_text(encoding="utf8")) != report:
            raise ValueError("Audit results changed")
    else:
        with out.open("x", encoding="utf8") as stream:
            json.dump(report, stream, indent=2)
    proof = compile_requests(requests, "import LeanProfile").encode()
    f = root / "Requests.lean"
    if f.exists() and f.read_bytes() != proof:
        raise ValueError("Generated statements changed")
    if not f.exists():
        f.write_bytes(proof)
    print(
        len(records),
        "questions",
        sum(x["matched"] for x in report),
        "exact translations",
        sum(x["reader_matched"] for x in report),
        "second-reader matches",
        len(requests),
        "unique theorems",
    )


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        server().run(transport="stdio")
    else:
        asyncio.run(audit(Path(sys.argv[1])))
